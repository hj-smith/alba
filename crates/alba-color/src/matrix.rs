//! DNG 三原色参考相机模型。输入为行主序，内部使用列向量。
use alba_model::{AlbaError, RawInfo, Result};
use glam::{Mat3, Vec3, vec3};
/// 从行主序矩阵构造线性变换。
pub fn rows(a: [f32; 9]) -> Mat3 {
    Mat3::from_cols_array(&a).transpose()
}
/// ITU-R BT.2020 D65 → XYZ。
pub fn xyz() -> Mat3 {
    rows([
        0.63695806,
        0.1446169,
        0.16888098,
        0.2627002,
        0.67799807,
        0.059301715,
        0.,
        0.028072694,
        1.0609851,
    ])
}
/// 线性 BT.2020 → 线性 sRGB。
pub fn srgb() -> Mat3 {
    rows([
        1.660491,
        -0.5876411,
        -0.07284986,
        -0.12455048,
        1.1328999,
        -0.008349423,
        -0.018150764,
        -0.1005789,
        1.1187297,
    ])
}
/// 线性 BT.2020 → 线性 Adobe RGB。
pub fn adobe() -> Mat3 {
    rows([
        0.7151627, 0.2848373, 0., 0., 1., 0., 0., 0.0411705, 0.9588295,
    ]) * srgb()
}
/// 倒色温插值权重，允许光源逆序。
pub fn weight(t: f32, a: f32, b: f32) -> f32 {
    if a == b {
        0.
    } else {
        ((t.recip() - a.recip()) / (b.recip() - a.recip())).clamp(0., 1.)
    }
}
pub fn kelvin(id: u16) -> f32 {
    match id {
        17 | 3 => 2856.,
        18 => 4874.,
        19 => 6774.,
        20 => 5503.,
        21 | 10 => 6504.,
        22 => 7504.,
        23 => 5003.,
        24 => 3200.,
        11 => 7500.,
        _ => 5500.,
    }
}
fn adapt(white: Vec3) -> Mat3 {
    let brad = rows([
        0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296,
    ]);
    brad.inverse() * Mat3::from_diagonal((brad * (xyz() * Vec3::ONE)) / (brad * white)) * brad
}
/// 把选定色温和绿品调整转换为相机中性点。色温采用日光轨迹，低色温用黑体轨迹近似。
pub fn selected_neutral(
    info: &RawInfo,
    temperature: Option<f32>,
    tint: Option<f32>,
    shot: Vec3,
) -> Vec3 {
    let mut v = shot;
    if let Some(t) = temperature {
        let t = t.clamp(1667., 25000.);
        let q = 1000. / t;
        let (x, y) = if t < 4000. {
            let x = -0.2661239 * q * q * q - 0.2343589 * q * q + 0.8776956 * q + 0.17991;
            let y = if t < 2222. {
                -1.1063814 * x * x * x - 1.3481102 * x * x + 2.1855583 * x - 0.20219684
            } else {
                -0.9549476 * x * x * x - 1.3741859 * x * x + 2.09137 * x - 0.16748866
            };
            (x, y)
        } else {
            let x = if t <= 7000. {
                -4.607 * q * q * q + 2.9678 * q * q + 0.09911 * q + 0.244063
            } else {
                -2.0064 * q * q * q + 1.9018 * q * q + 0.24748 * q + 0.23704
            };
            (x, -3. * x * x + 2.87 * x - 0.275)
        };
        let a = info.color_matrix_1.or(info.color_matrix_2);
        if let Some(a) = a {
            let mix = weight(
                t,
                kelvin(info.calibration_illuminant_1.unwrap_or(17)),
                kelvin(info.calibration_illuminant_2.unwrap_or(21)),
            );
            let cm = rows(a) * (1. - mix) + rows(info.color_matrix_2.unwrap_or(a)) * mix;
            v = cm * vec3(x / y, 1., (1. - x - y) / y);
        }
    }
    v.y *= 2f32.powf(tint.unwrap_or(0.) / 300.);
    v / v.y
}
/// 返回白平衡增益和用于白平衡之后的矩阵。假设相机校准及模拟增益已并入元数据。
pub fn camera(info: &RawInfo, t: f32, neutral: Vec3) -> Result<(Vec3, Mat3)> {
    let mix = weight(
        t,
        kelvin(info.calibration_illuminant_1.unwrap_or(17)),
        kelvin(info.calibration_illuminant_2.unwrap_or(21)),
    );
    let interpolate = |a: Option<[f32; 9]>, b: Option<[f32; 9]>| match (a, b) {
        (Some(a), Some(b)) => Some(rows(a) * (1. - mix) + rows(b) * mix),
        (Some(a), _) | (_, Some(a)) => Some(rows(a)),
        _ => None,
    };
    let wb = Vec3::splat(neutral.y) / neutral;
    let m = if let Some(forward) = interpolate(info.forward_matrix_1, info.forward_matrix_2) {
        adapt(vec3(0.96422, 1., 0.82521)) * forward
    } else {
        let cm = interpolate(info.color_matrix_1, info.color_matrix_2)
            .ok_or_else(|| AlbaError::Decode("缺少相机颜色矩阵".into()))?;
        let unbalanced = cm.inverse() * Mat3::from_diagonal(wb.recip());
        adapt(unbalanced * Vec3::ONE) * unbalanced
    };
    if !m.is_finite() || !wb.is_finite() {
        return Err(AlbaError::Decode("相机矩阵或中性点无效".into()));
    }
    Ok((wb, xyz().inverse() * m))
}
pub fn lms() -> Mat3 {
    rows([
        0.8190224,
        0.36190626,
        -0.12887378,
        0.032983653,
        0.92928684,
        0.036144666,
        0.04817719,
        0.26423952,
        0.63354784,
    ])
}
fn lab() -> Mat3 {
    rows([
        0.21045426,
        0.7936178,
        -0.004072047,
        1.9779985,
        -2.4285922,
        0.4505937,
        0.025904037,
        0.78277177,
        -0.80867577,
    ])
}
/// XYZ D65 → OkLab，负分量使用实立方根。
pub fn xyz_to_lab(v: Vec3) -> Vec3 {
    lab() * (lms() * v).map(f32::cbrt)
}
/// OkLab → XYZ D65。
pub fn lab_to_xyz(v: Vec3) -> Vec3 {
    let a = lab().inverse() * v;
    lms().inverse() * (a * a * a)
}
/// OkLab → OkLCh，h 为弧度。
pub fn polar(v: Vec3) -> Vec3 {
    vec3(v.x, v.y.hypot(v.z), v.z.atan2(v.y))
}
/// OkLCh → OkLab。
pub fn cartesian(v: Vec3) -> Vec3 {
    vec3(v.x, v.y * v.z.cos(), v.y * v.z.sin())
}
