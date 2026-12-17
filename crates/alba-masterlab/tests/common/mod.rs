#![allow(dead_code)]

use alba_model::{ColorDomain, ImageF32};

fn hsv(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h = h.rem_euclid(1.0) * 6.0;
    let i = h.floor();
    let f = h - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    match i as i32 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// 合成测试卡（线性 Rec.2020）：上 3/4 为色相 × 明度 × 饱和度扫描，下 1/4 为中性灰阶。
pub fn chart(w: u32, h: u32) -> ImageF32 {
    let mut img = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    for y in 0..h {
        let fy = y as f32 / (h - 1) as f32;
        for x in 0..w {
            let fx = x as f32 / (w - 1) as f32;
            let rgb = if fy < 0.75 {
                let t = fy / 0.75;
                let sat = 0.2 + 0.6 * ((y % 6) as f32 / 5.0);
                let val = 0.01 + 0.85 * t * t;
                hsv(fx, sat, val)
            } else {
                let v = 0.001 + fx.powf(2.2);
                [v, v, v]
            };
            img.set_pixel(x, y, rgb);
        }
    }
    img
}

/// 平均 OkLab 距离 ×100（两图均为线性 Rec.2020）。
pub fn mean_delta_e(a: &ImageF32, b: &ImageF32) -> f32 {
    let m = alba_color::matrix::xyz();
    let lab = |c: &[f32]| alba_color::matrix::xyz_to_lab(m * glam::Vec3::new(c[0], c[1], c[2]));
    let mut s = 0.0f64;
    for (p, q) in a.data.chunks(3).zip(b.data.chunks(3)) {
        s += (lab(p) - lab(q)).length() as f64;
    }
    (s / (a.data.len() / 3) as f64 * 100.0) as f32
}

pub fn lum(c: [f32; 3]) -> f32 {
    0.262_700_2 * c[0] + 0.677_998_07 * c[1] + 0.059_301_715 * c[2]
}
