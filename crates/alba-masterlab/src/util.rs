//! 模块间共用的色彩换算、平面模糊、统计与插值工具。

use alba_color::matrix;
use alba_model::{AlbaError, ColorDomain, ImageF32, Result};
use glam::{Mat3, Vec3};
use rayon::prelude::*;

/// Rec.2020 亮度系数（即 BT.2020→XYZ 第二行）。
pub(crate) const Y2020: Vec3 = Vec3::new(0.262_700_2, 0.677_998_07, 0.059_301_715);
/// Rec.709 / sRGB 亮度系数。
pub(crate) const Y709: Vec3 = Vec3::new(0.212_639, 0.715_168_7, 0.072_192_3);

/// 要求场景线性 Rec.2020 且像素数与尺寸一致。
pub(crate) fn expect_linear(img: &ImageF32, what: &str) -> Result<()> {
    if img.domain != ColorDomain::LinearRec2020 {
        return Err(AlbaError::Unsupported(format!(
            "{what} 需要场景线性 Rec.2020 输入，收到 {:?}",
            img.domain
        )));
    }
    check_len(img)
}

pub(crate) fn check_len(img: &ImageF32) -> Result<()> {
    let want = img.width as usize * img.height as usize * 3;
    if img.data.len() != want {
        return Err(AlbaError::Decode(format!(
            "像素数 {} 与尺寸 {}×{} 不符",
            img.data.len() / 3,
            img.width,
            img.height
        )));
    }
    Ok(())
}

#[inline]
pub(crate) fn px(data: &[f32], i: usize) -> Vec3 {
    Vec3::new(data[3 * i], data[3 * i + 1], data[3 * i + 2])
}

/// 场景线性 Rec.2020 ⇄ OkLab（矩阵全部取自 `alba-color`）。
#[derive(Debug, Clone, Copy)]
pub(crate) struct OkLab {
    to_lms: Mat3,
    from_lms: Mat3,
    lab: Mat3,
    inv_lab: Mat3,
}

impl OkLab {
    pub(crate) fn new() -> Self {
        let lms = matrix::lms();
        let lms_inv = lms.inverse();
        // 由公开函数还原 OkLab 第二级矩阵：xyz_to_lab(lms⁻¹·u) = lab·cbrt(u)。
        // u 各分量都取 O(1)，避免立方根把矩阵往返的 1e-8 残差放大成 1e-3。
        let cubes = [
            Vec3::ONE,
            Vec3::new(8.0, 1.0, 1.0),
            Vec3::new(1.0, 8.0, 1.0),
        ];
        let roots = Mat3::from_cols(
            Vec3::ONE,
            Vec3::new(2.0, 1.0, 1.0),
            Vec3::new(1.0, 2.0, 1.0),
        );
        let labs = cubes.map(|u| matrix::xyz_to_lab(lms_inv * u));
        let lab = Mat3::from_cols(labs[0], labs[1], labs[2]) * roots.inverse();
        let to_lms = lms * matrix::xyz();
        Self {
            to_lms,
            from_lms: to_lms.inverse(),
            lab,
            inv_lab: lab.inverse(),
        }
    }

    #[inline]
    pub(crate) fn lab_of(&self, rgb: Vec3) -> Vec3 {
        self.lab * (self.to_lms * rgb).map(f32::cbrt)
    }

    #[inline]
    pub(crate) fn rgb_of(&self, lab: Vec3) -> Vec3 {
        let l = self.inv_lab * lab;
        self.from_lms * (l * l * l)
    }
}

pub(crate) fn srgb_decode(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

pub(crate) fn srgb_encode(v: f32) -> f32 {
    let v = v.max(0.0);
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// 由三原色与白点色度算 RGB→XYZ 归一化主矩阵。
pub(crate) fn npm(prim: [[f32; 2]; 3], white: [f32; 2]) -> Mat3 {
    let col = |[x, y]: [f32; 2]| Vec3::new(x / y, 1.0, (1.0 - x - y) / y);
    let p = Mat3::from_cols(col(prim[0]), col(prim[1]), col(prim[2]));
    let s = p.inverse() * col(white);
    p * Mat3::from_diagonal(s)
}

/// 线性 Rec.2020 → 线性 Display P3（D65）。
pub(crate) fn rec2020_to_p3() -> Mat3 {
    npm(
        [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]],
        [0.3127, 0.3290],
    )
    .inverse()
        * matrix::xyz()
}

/// 把 sRGB / Rec.709 / Display P3 / Adobe RGB 编码图或线性 Rec.2020 统一转为线性 Rec.2020。
pub(crate) fn to_linear_rec2020(img: &ImageF32) -> Result<ImageF32> {
    check_len(img)?;
    let (decode, m): (fn(f32) -> f32, Mat3) = match img.domain {
        ColorDomain::LinearRec2020 => return Ok(img.clone()),
        ColorDomain::Srgb | ColorDomain::Rec709 => (srgb_decode, matrix::srgb().inverse()),
        ColorDomain::DisplayP3 => (srgb_decode, rec2020_to_p3().inverse()),
        ColorDomain::AdobeRgb => (
            |v: f32| v.max(0.0).powf(563.0 / 256.0),
            matrix::adobe().inverse(),
        ),
        ref other => {
            return Err(AlbaError::Unsupported(format!(
                "参考图色彩域 {other:?} 暂不能换到线性 Rec.2020"
            )));
        }
    };
    let mut out = ImageF32::new(img.width, img.height, ColorDomain::LinearRec2020);
    out.data
        .par_chunks_mut(3)
        .zip(img.data.par_chunks(3))
        .for_each(|(o, s)| {
            let v = m * Vec3::new(decode(s[0]), decode(s[1]), decode(s[2]));
            o.copy_from_slice(&v.to_array());
        });
    Ok(out)
}

/// 平面转置（w×h → h×w）。
pub(crate) fn transpose(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0; w * h];
    out.par_chunks_mut(h).enumerate().for_each(|(x, col)| {
        for (y, v) in col.iter_mut().enumerate() {
            *v = src[y * w + x];
        }
    });
    out
}

/// 每行半径 r 的方框均值（边缘外延），f64 累加防漂移。
pub(crate) fn box_rows(src: &[f32], w: usize, r: usize) -> Vec<f32> {
    if r == 0 {
        return src.to_vec();
    }
    let mut out = vec![0.0; src.len()];
    out.par_chunks_mut(w)
        .zip(src.par_chunks(w))
        .for_each(|(o, s)| {
            let last = w as isize - 1;
            let at = |i: isize| s[i.clamp(0, last) as usize] as f64;
            let ri = r as isize;
            let norm = 1.0 / (2 * r + 1) as f64;
            let mut acc: f64 = (-ri..=ri).map(at).sum();
            for x in 0..w {
                o[x] = (acc * norm) as f32;
                let xi = x as isize;
                acc += at(xi + ri + 1) - at(xi - ri);
            }
        });
    out
}

/// 水平半径 rx、垂直半径 ry 的多次方框模糊（三次即近似高斯）。
pub(crate) fn blur_plane(
    src: &[f32],
    w: usize,
    h: usize,
    rx: usize,
    ry: usize,
    passes: usize,
) -> Vec<f32> {
    let mut a = src.to_vec();
    if rx > 0 {
        for _ in 0..passes {
            a = box_rows(&a, w, rx);
        }
    }
    if ry > 0 {
        let mut t = transpose(&a, w, h);
        for _ in 0..passes {
            t = box_rows(&t, h, ry);
        }
        a = transpose(&t, h, w);
    }
    a
}

/// 分位数（0…1），原地部分排序。
pub(crate) fn percentile(v: &mut [f32], q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let k = ((v.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    *v.select_nth_unstable_by(k, f32::total_cmp).1
}

/// 整数格点哈希 → [-1, 1]。
#[inline]
pub(crate) fn hash_unit(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ seed.wrapping_mul(0xcb1a_b31f).wrapping_add(0x9e37_79b9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h as f32 / u32::MAX as f32) * 2.0 - 1.0
}

/// 胞元尺寸为 `cell` 像素的平滑值噪声，均值 0、标准差约 0.5。
#[inline]
pub(crate) fn value_noise(x: f32, y: f32, cell: f32, seed: u32) -> f32 {
    let fx = x / cell;
    let fy = y / cell;
    let (ix, iy) = (fx.floor(), fy.floor());
    let (tx, ty) = (fx - ix, fy - iy);
    let (ix, iy) = (ix as i32, iy as i32);
    let s = |dx: i32, dy: i32| hash_unit(ix + dx, iy + dy, seed);
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);
    let a = s(0, 0) + (s(1, 0) - s(0, 0)) * sx;
    let b = s(0, 1) + (s(1, 1) - s(0, 1)) * sx;
    a + (b - a) * sy
}

/// Fritsch–Carlson 单调三次样条，端外按端点切线线性外推。
#[derive(Debug, Clone)]
pub(crate) struct MonoCurve {
    xs: Vec<f32>,
    ys: Vec<f32>,
    ms: Vec<f32>,
}

impl MonoCurve {
    pub(crate) fn new(points: &[[f32; 2]]) -> Option<Self> {
        let mut p: Vec<[f32; 2]> = points
            .iter()
            .copied()
            .filter(|q| q[0].is_finite() && q[1].is_finite())
            .collect();
        p.sort_by(|a, b| a[0].total_cmp(&b[0]));
        p.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6);
        if p.len() < 2 {
            return None;
        }
        let n = p.len();
        let xs: Vec<f32> = p.iter().map(|q| q[0]).collect();
        let ys: Vec<f32> = p.iter().map(|q| q[1]).collect();
        let d: Vec<f32> = (0..n - 1)
            .map(|i| (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]))
            .collect();
        let mut ms = vec![0.0; n];
        ms[0] = d[0];
        ms[n - 1] = d[n - 2];
        for i in 1..n - 1 {
            ms[i] = if d[i - 1] * d[i] <= 0.0 {
                0.0
            } else {
                (d[i - 1] + d[i]) / 2.0
            };
        }
        for i in 0..n - 1 {
            if d[i] == 0.0 {
                ms[i] = 0.0;
                ms[i + 1] = 0.0;
            } else {
                let a = ms[i] / d[i];
                let b = ms[i + 1] / d[i];
                let s = a * a + b * b;
                if s > 9.0 {
                    let t = 3.0 / s.sqrt();
                    ms[i] = t * a * d[i];
                    ms[i + 1] = t * b * d[i];
                }
            }
        }
        Some(Self { xs, ys, ms })
    }

    pub(crate) fn eval(&self, x: f32) -> f32 {
        let n = self.xs.len();
        if x <= self.xs[0] {
            return self.ys[0] + (x - self.xs[0]) * self.ms[0];
        }
        if x >= self.xs[n - 1] {
            return self.ys[n - 1] + (x - self.xs[n - 1]) * self.ms[n - 1];
        }
        let i = self.xs.partition_point(|&v| v <= x) - 1;
        let h = self.xs[i + 1] - self.xs[i];
        let t = (x - self.xs[i]) / h;
        let (t2, t3) = (t * t, t * t * t);
        (2.0 * t3 - 3.0 * t2 + 1.0) * self.ys[i]
            + (t3 - 2.0 * t2 + t) * h * self.ms[i]
            + (-2.0 * t3 + 3.0 * t2) * self.ys[i + 1]
            + (t3 - t2) * h * self.ms[i + 1]
    }
}

/// 面积平均重采样到 w×h（放大时退化为最近邻）。
pub(crate) fn resample_area(img: &ImageF32, w: u32, h: u32) -> ImageF32 {
    if img.width == w && img.height == h {
        return img.clone();
    }
    let (sw, sh) = (img.width as usize, img.height as usize);
    let (w, h) = (w.max(1), h.max(1));
    let mut out = ImageF32::new(w, h, img.domain.clone());
    out.data
        .par_chunks_mut(w as usize * 3)
        .enumerate()
        .for_each(|(oy, row)| {
            let y0 = oy * sh / h as usize;
            let y1 = ((oy + 1) * sh / h as usize).max(y0 + 1).min(sh);
            for ox in 0..w as usize {
                let x0 = ox * sw / w as usize;
                let x1 = ((ox + 1) * sw / w as usize).max(x0 + 1).min(sw);
                let mut acc = Vec3::ZERO;
                for y in y0..y1 {
                    for x in x0..x1 {
                        acc += px(&img.data, y * sw + x);
                    }
                }
                let v = acc / ((y1 - y0) * (x1 - x0)) as f32;
                row[ox * 3..ox * 3 + 3].copy_from_slice(&v.to_array());
            }
        });
    out
}

/// 长边不超过 `max_edge` 的分析代理图。
pub(crate) fn proxy(img: &ImageF32, max_edge: u32) -> ImageF32 {
    let long = img.width.max(img.height);
    if long <= max_edge {
        return img.clone();
    }
    let s = max_edge as f32 / long as f32;
    resample_area(
        img,
        ((img.width as f32 * s).round() as u32).max(1),
        ((img.height as f32 * s).round() as u32).max(1),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oklab_roundtrip_and_white() {
        let ok = OkLab::new();
        let white = ok.lab_of(Vec3::ONE);
        assert!((white.x - 1.0).abs() < 1e-3 && white.y.abs() < 1e-3 && white.z.abs() < 1e-3);
        let v = Vec3::new(0.3, 0.05, 0.7);
        assert!((ok.rgb_of(ok.lab_of(v)) - v).abs().max_element() < 1e-4);
    }

    #[test]
    fn mono_curve_is_monotone() {
        let c = MonoCurve::new(&[[0.0, 0.05], [0.3, 0.2], [0.5, 0.55], [1.0, 0.95]]).unwrap();
        let mut last = -1.0;
        for i in 0..=1000 {
            let y = c.eval(i as f32 / 1000.0);
            assert!(y >= last - 1e-6);
            last = y;
        }
    }
}
