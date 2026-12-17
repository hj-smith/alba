//! 场景线性 Rec.2020 与 DNG 标定空间（线性 ProPhoto D50）之间的变换。
use alba_color::{matrix, tonemap};
use alba_model::{DcpTable, RawInfo, Result};
use glam::{Vec3, vec3};

#[derive(Default)]
pub(super) struct Calibration {
    pub maps: [DcpTable; 2],
    pub lens: [f32; 2],
}

impl Calibration {
    pub fn read(info: &RawInfo, t: f32, correct_lens: bool) -> Result<Self> {
        let table = |k: &str| -> Result<DcpTable> {
            Ok(match info.extra.get(k) {
                Some(value) => serde_json::from_value(value.clone())?,
                None => DcpTable::default(),
            })
        };
        let mut map = table("dcp_hsm1")?;
        let other = table("dcp_hsm2")?;
        if !map.valid() {
            map = other;
        } else if other.valid() && other.dims == map.dims {
            let [a, b] = info
                .extra
                .get("dcp_illuminants")
                .map(|v| serde_json::from_value(v.clone()))
                .transpose()?
                .unwrap_or([17, 21]);
            let w = matrix::weight(t, matrix::kelvin(a), matrix::kelvin(b));
            for (p, q) in map.data.iter_mut().zip(other.data) {
                *p = Vec3::from(*p).lerp(Vec3::from(q), w).to_array();
            }
        }
        let lens = if correct_lens { falloff(info) } else { [0.; 2] };
        Ok(Self {
            maps: [map, table("dcp_look")?],
            lens,
        })
    }
    pub fn append(&self, buf: &mut Vec<f32>) -> [[f32; 4]; 2] {
        self.maps.each_ref().map(|m| {
            if !m.valid() {
                return [0.; 4];
            }
            let offset = buf.len() as f32;
            buf.extend(m.data.iter().flatten());
            let [h, s, v] = m.dims;
            [
                h as f32,
                s as f32,
                v as f32,
                if m.srgb { -offset } else { offset },
            ]
        })
    }
    pub fn apply(&self, rgb: Vec3, i: usize, w: usize, h: usize, profile: &super::Profile) -> Vec3 {
        let [k1, k2] = self.lens;
        let mut v = rgb;
        if k1 > 0. {
            let dx = (i % w) as f32 + 0.5 - w as f32 * 0.5;
            let dy = (i / w) as f32 + 0.5 - h as f32 * 0.5;
            let r2 = 4. * (dx * dx + dy * dy) / (w * w + h * h) as f32;

            v *= 1. + r2 * (k1 + k2 * r2);
        }
        if profile.curve.is_empty() && !self.maps.iter().any(DcpTable::valid) {
            return v;
        }
        let mut c = matrix::rows([
            0.8352062,
            0.04879131,
            0.11600249,
            0.05401918,
            0.92892325,
            0.01705757,
            -0.00233835,
            0.0363207,
            0.96601766,
        ]) * v;
        for m in &self.maps {
            if m.valid() {
                c = map_hsv(m, c);
            }
        }
        let result = matrix::rows([
            1.200625,
            -0.05746481,
            -0.1431602,
            -0.06992096,
            1.0806055,
            -0.01068459,
            0.00553516,
            -0.04076812,
            1.035233,
        ]) * profile.tone(c);
        if profile.camera_render {
            working_light(result)
        } else {
            result
        }
    }
}

/// Z 24–120/4 S 在全画幅上的径向逆变换（归一化半对角线）。
/// 用同焦段的 RAW/机内 JPEG 匹配点标定，焦距之间按视场插值。
/// 由调用端在没有内嵌几何指令时选用。
pub fn nikon_zoom_warp(info: &RawInfo) -> Option<alba_color::geometry::Opcode> {
    use alba_color::geometry::{Opcode, WarpRectilinear};
    let focal = info.focal_length_mm?;
    if info.model != "NIKON Z 7_2"
        || !info.lens.as_deref()?.contains("Z 24-120mm f/4 S")
        || info.width < 8000
    {
        return None;
    }
    // 24 mm 的边缘畸变需要保留到 r^6；低阶近似在画面上缘残留弯曲。
    let wide = glam::vec4(1.0275326, -0.1285333, 0.0292556, 0.0295232);
    let mid = glam::vec4(1.013, -0.078, 0.040, 0.);
    let tele = glam::vec4(0.926, 0.053, 0., 0.);
    let interpolate = |a: f32, b: f32| ((1. / focal - 1. / a) / (1. / b - 1. / a)).clamp(0., 1.);
    let [a, b, k, l] = if focal < 28.5 {
        wide.lerp(mid, interpolate(24., 28.5))
    } else {
        mid.lerp(tele, interpolate(28.5, 120.))
    }
    .to_array();
    Some(Opcode::Warp(WarpRectilinear {
        center: glam::Vec2::splat(0.5),
        coefficients: vec![[a, b, k, l, 0., 0.]],
    }))
}

fn falloff(info: &RawInfo) -> [f32; 2] {
    let Some(focal) = info.focal_length_mm else {
        return [0.; 2];
    };
    let lens = info.lens.as_deref().unwrap_or("");
    let wide = ((65. - focal) / 41.).clamp(0., 1.);
    let aperture = (4. / info.f_number.unwrap_or(4.).max(1.)).clamp(0.2, 1.25);
    let amount = if lens.contains("24-120") && info.model.contains("NIKON Z") {
        // 广角和长焦两端均有明显失光；长焦的入瞳遮挡不能沿用中焦的衰减量。
        let tele = ((focal - 65.) / 55.).clamp(0., 1.);
        0.525 * (0.55 + 0.25 * wide + tele)
    } else if lens.contains('-')
        && (info.model.contains("NIKON Z")
            || ["FE ", "RF", "E ", "LUMIX"]
                .iter()
                .any(|m| lens.starts_with(m)))
    {
        0.32 + 0.36 * wide
    } else {
        0.
    };
    [0.32 * amount * aperture, 0.68 * amount * aperture]
}

fn map_hsv(m: &DcpTable, rgb: Vec3) -> Vec3 {
    let v = rgb.max_element();
    let d = v - rgb.min_element();
    if v <= 0. || d <= 1e-7 {
        return rgb;
    }
    let [r, g, b] = rgb.to_array();
    let hue = if r == v {
        (g - b) / d
    } else if g == v {
        2. + (b - r) / d
    } else {
        4. + (r - g) / d
    };
    let s = (d / v).min(1.);
    let [nh, ns, nv] = m.dims;
    let value = if m.srgb {
        if v < 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1. / 2.4) - 0.055
        }
    } else {
        v
    };
    let x = hue.rem_euclid(6.) * (nh as f32 / 6.);
    let y = s * (ns - 1) as f32;
    let z = value.clamp(0., 1.) * (nv - 1) as f32;
    let a = x as usize % nh;
    let b = (a + 1) % nh;
    let layer = |k: usize| {
        let col = |j: usize| {
            let i = (k * nh + j) * ns;
            Vec3::from(m.data[i + y as usize]).lerp(
                Vec3::from(m.data[i + (y as usize + 1).min(ns - 1)]),
                y.fract(),
            )
        };
        col(a).lerp(col(b), x.fract())
    };
    let shift = layer(z as usize).lerp(layer((z as usize + 1).min(nv - 1)), z.fract());
    let h = hue + shift.x / 60.;
    let val = value * shift.z;
    let val = if m.srgb {
        if val < 0.04045 {
            val / 12.92
        } else {
            ((val + 0.055) / 1.055).powf(2.4)
        }
    } else {
        val
    };
    let ramp =
        (vec3(h, h + 4., h + 2.).map(|x| x.rem_euclid(6.)) - Vec3::splat(3.)).abs() - Vec3::ONE;
    Vec3::ONE.lerp(
        ramp.clamp(Vec3::ZERO, Vec3::ONE),
        (s * shift.y).clamp(0., 1.),
    ) * val
}

impl super::Profile {
    // DNG ProfileToneCurve 在 ProPhoto 内映射最小、最大分量，中间分量保持色相。
    fn tone(&self, c: Vec3) -> Vec3 {
        if self.curve.is_empty() {
            return c;
        }
        let curve = |x: f32| {
            let i = self.curve.partition_point(|p| p[0] <= x);
            if i == 0 || i == self.curve.len() {
                let [a, b] = self.curve[i.saturating_sub(1)];
                return x + (b - a);
            }
            let [a, b] = self.curve[i - 1];
            let [d, e] = self.curve[i];
            b + (e - b) * ((x - a) / (d - a))
        };
        let lo = c.min_element();
        let hi = c.max_element();
        let a = curve(lo);
        Vec3::splat(a) + (c - Vec3::splat(lo)) * ((curve(hi) - a) / (hi - lo).max(1e-8))
    }
}

// 匹配配置已经带显示曲线。逆变换到 Alba 默认工作域，避免末段再压一次对比度。
// 将 sRGB 白点附近的硬裁剪改为连续肩部，按共同增益保留色相。
fn working_light(mut v: Vec3) -> Vec3 {
    // 在按 D65 归一化的 XYZ 中扩大 X-Y 和 Z-Y，保持 Y 和灰轴。
    v = matrix::rows([
        1.0981479,
        -0.1075178,
        0.0093699,
        -0.03646216,
        1.0458641,
        -0.009402,
        -0.0179108,
        -0.04807714,
        1.065988,
    ]) * v;
    let peak = (matrix::srgb() * v).max_element();
    if peak > 0.93 {
        v *= (0.93 + 0.04 * (peak - 0.93) / (peak - 0.89)) / peak;
    }
    let [low, high, gray, power] = tonemap::AGX;
    let coded = tonemap::outset().inverse() * v;
    tonemap::inset().inverse()
        * coded.map(|x| {
            let delta = x.clamp(0., 1.).powf(1. / power) - gray;
            let limit = if delta < 0. { low } else { high };
            let d = delta / (1. - (delta.abs() / limit).powf(1.5)).powf(2. / 3.);
            (d * (16.5 / power) - 2.47393).exp2()
        })
}
