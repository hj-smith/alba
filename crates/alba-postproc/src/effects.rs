//! 在最终裁切画布上计算暗角与颗粒。
use crate::{ImageF32, luma, smooth};
use rayon::prelude::*;

/// 成片暗角。
#[derive(Debug, Clone, Copy)]
pub struct Vignette {
    /// −100…100，负值压暗，正值提亮。
    pub amount: f32,
    /// 过渡位置 0…100。
    pub midpoint: f32,
    /// −100…100，圆角矩形到正圆。
    pub roundness: f32,
    /// 过渡宽度 0…100。
    pub feather: f32,
    /// 压暗时保留高光 0…100。
    pub highlight_protection: f32,
}
impl Default for Vignette {
    fn default() -> Self {
        Self {
            amount: 0.,
            midpoint: 50.,
            roundness: 0.,
            feather: 50.,
            highlight_protection: 0.,
        }
    }
}

/// 以成片中心为原点，按曝光档数衰减。
pub fn vignette(img: &mut ImageF32, p: &Vignette) {
    if p.amount == 0. {
        return;
    }
    let (w, h) = (img.width as usize, img.height as usize);
    let (cx, cy) = ((w as f32 - 1.) * 0.5, (h as f32 - 1.) * 0.5);
    let r = p.roundness * 0.01;
    let short = cx.min(cy);
    let ax = (cx + (short - cx) * r.max(0.)).max(0.5);
    let ay = (cy + (short - cy) * r.max(0.)).max(0.5);
    let mid = 0.3 + 0.007 * p.midpoint;
    let half = (0.005 * p.feather).max(0.0001);
    img.data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(i, v)| {
            let x = ((i % w) as f32 - cx).abs() / ax;
            let y = ((i / w) as f32 - cy).abs() / ay;
            let ellipse = ((x * x + y * y) * 0.5).sqrt();
            let d = ellipse + (-r).max(0.) * (x.max(y) - ellipse);
            let protection = if p.amount < 0. {
                1. - p.highlight_protection * 0.01 * smooth((luma(v) - 0.38) / 0.57)
            } else {
                1.
            };
            let k = (p.amount * 0.02 * protection * smooth((d - mid + half) / (2. * half))).exp2();
            v.iter_mut().for_each(|c| *c *= k);
        });
}

/// 单色银盐颗粒，三项均为 0…100。
#[derive(Debug, Clone, Copy, Default)]
pub struct FilmGrain {
    /// 颗粒强度。
    pub amount: f32,
    /// 颗粒直径。
    pub size: f32,
    /// 高频占比。
    pub roughness: f32,
}
fn noise(x: u32, y: u32, seed: u32) -> f32 {
    let mut z = x.wrapping_mul(0x9e3779b9) ^ y.wrapping_mul(0x85ebca6b) ^ seed;
    z = (z ^ (z >> 16)).wrapping_mul(0x7feb352d);
    z = (z ^ (z >> 15)).wrapping_mul(0x846ca68b);
    ((z ^ (z >> 16)) >> 8) as f32 * (2. / 16777216.) - 1.
}
fn octave(x: f32, y: f32, seed: u32) -> f32 {
    let (u, v) = (x as u32, y as u32);
    let (a, b) = (smooth(x.fract()), smooth(y.fract()));
    let row = |j| noise(u, j, seed) * (1. - a) + noise(u + 1, j, seed) * a;
    row(v) * (1. - b) + row(v + 1) * b
}
/// 确定性多频颗粒。以线性亮度加权，黑、白及更亮高光不加颗粒。
pub fn film_grain(img: &mut ImageF32, p: &FilmGrain) {
    if p.amount == 0. {
        return;
    }
    let w = img.width as usize;
    let f = 1. / (1. + p.size * 0.045);
    let k = 0.1 + 0.008 * p.roughness;
    img.data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(i, v)| {
            let l = luma(v).clamp(0., 1.);
            let x = (i % w) as f32 * f;
            let y = (i / w) as f32 * f;
            let n = octave(x, y, 17)
                + k * octave(2. * x, 2. * y, 31)
                + k * k * octave(4. * x, 4. * y, 71);
            let d = p.amount * 0.00055 * n * (4. * l * (1. - l));
            v.iter_mut().for_each(|c| *c += d);
        });
}
