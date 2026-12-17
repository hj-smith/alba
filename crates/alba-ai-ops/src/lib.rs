#![forbid(unsafe_code)]
//! 场景线性 Rec.2020 D65 的可编程后期。坐标左上为零，右下为一。
pub mod color_manifold;
pub mod frequency;
pub mod generative_bridge;
pub mod hetero_batch;
pub mod pixel_vm;
pub mod relight;
use alba_color::matrix;
use alba_model::{AlbaError, ColorDomain, Extra, ImageF32, Result};
pub use color_manifold::*;
pub use frequency::*;
pub use generative_bridge::*;
use glam::{Vec3, vec3};
pub use hetero_batch::*;
pub use pixel_vm::*;
use rayon::prelude::*;
pub use relight::*;
use serde::{Deserialize, Serialize};

/// 顺序固定的无损配方，缺省阶段不分配缓冲。
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AiProgram {
    pub repair: Option<PatchInpaint>,
    pub layer: Option<GenerativeLayerSpec>,
    pub transfer: Option<OptimalTransportTransfer>,
    pub warp: Option<RbfColorWarp>,
    pub field: Option<SpatialColorField>,
    pub rig: Option<VirtualLightRig>,
    pub optics: Option<AtmosphereAndOptics>,
    pub sculpt: Option<WaveletSculpt>,
    pub pixels: Option<PixelProgram>,
    #[serde(flatten)]
    pub extra: Extra,
}
impl AiProgram {
    /// 当全部程序化算子均未设置时返回 `true`，允许显影管线零开销跳过。
    pub fn is_empty(&self) -> bool {
        self.repair.is_none()
            && self.layer.is_none()
            && self.transfer.is_none()
            && self.warp.is_none()
            && self.field.is_none()
            && self.rig.is_none()
            && self.optics.is_none()
            && self.sculpt.is_none()
            && self.pixels.is_none()
    }
}

/// 就地执行并交还原缓冲。空程序不扫描像素。
pub fn apply_ai_program(mut img: ImageF32, program: &AiProgram) -> Result<ImageF32> {
    macro_rules! run {
        ($($name:ident),*) => {
            $(
                if let Some(op) = &program.$name {
                    check(&img)?;
                    op.apply(&mut img)?;
                }
            )*
        };
    }
    run!(
        repair, layer, transfer, warp, field, rig, optics, sculpt, pixels
    );
    Ok(img)
}
fn err(s: &str) -> AlbaError {
    AlbaError::Render(s.into())
}
fn check(i: &ImageF32) -> Result<()> {
    if i.domain != ColorDomain::WORKING
        || i.width == 0
        || i.height == 0
        || (i.width as usize * i.height as usize).checked_mul(3) != Some(i.data.len())
    {
        return Err(err("需要非空、交错 RGB 的场景线性 Rec.2020 图像"));
    }
    Ok(())
}
fn px(i: &ImageF32, k: usize) -> Vec3 {
    Vec3::from_slice(&i.data[k * 3..])
}
fn dims(i: &ImageF32) -> (usize, usize) {
    (i.width as usize, i.height as usize)
}
fn uv(k: usize, w: usize, h: usize) -> (f32, f32) {
    (
        (k % w) as f32 / (w - 1).max(1) as f32,
        (k / w) as f32 / (h - 1).max(1) as f32,
    )
}
fn edit(i: &mut ImageF32, f: impl Fn(usize, Vec3) -> Vec3 + Sync) {
    let w = i.width as usize;
    i.data
        .par_chunks_mut(3 * w)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, p) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let v = f(y * w + x, Vec3::from_slice(p));
                p.copy_from_slice(&v.to_array());
            }
        })
}
/// 场景线性 Rec.2020 转 OkLab，保留负值和超白。
pub fn to_lab(v: Vec3) -> Vec3 {
    matrix::xyz_to_lab(matrix::xyz() * v)
}
/// OkLab 转工作域 RGB。
pub fn from_lab(v: Vec3) -> Vec3 {
    matrix::xyz().inverse() * matrix::lab_to_xyz(v)
}
fn lum(v: Vec3) -> f32 {
    v.dot(vec3(0.2627002, 0.67799807, 0.059301715))
}
fn lumas(i: &ImageF32) -> Vec<f32> {
    i.data
        .par_chunks_exact(3)
        .map(|p| lum(Vec3::from_slice(p)))
        .collect()
}
fn smooth(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}
fn offset(k: usize, w: usize, h: usize, dx: isize, dy: isize) -> usize {
    (k / w).saturating_add_signed(dy).min(h - 1) * w + (k % w).saturating_add_signed(dx).min(w - 1)
}
fn grad(a: &[f32], k: usize, w: usize, h: usize) -> (f32, f32) {
    let at = |x, y| a[offset(k, w, h, x, y)];
    ((at(1, 0) - at(-1, 0)) * 0.5, (at(0, 1) - at(0, -1)) * 0.5)
}
// 可分离高斯，截断到 ±3σ，边缘复制。
fn blur(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0. {
        return src.to_vec();
    }
    let r = (sigma * 3.).ceil().min(w.max(h) as f32) as isize;
    let mut weights: Vec<_> = (-r..=r)
        .map(|d| (-0.5 * (d as f32 / sigma).powi(2)).exp())
        .collect();
    let sum = weights.iter().sum::<f32>();
    weights.iter_mut().for_each(|x| *x /= sum);
    let pass = |src: &[f32], horizontal: bool| {
        let mut out = vec![0.; src.len()];
        out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (d, &a) in (-r..=r).zip(&weights) {
                let yy = if horizontal {
                    y
                } else {
                    y.saturating_add_signed(d).min(h - 1)
                };
                let line = &src[yy * w..(yy + 1) * w];
                if horizontal {
                    let shift = d.unsigned_abs().min(w);
                    let (start, end, base) = if d >= 0 {
                        (0, w - shift, shift)
                    } else {
                        (shift, w, 0)
                    };
                    for v in &mut row[..start] {
                        *v += line[0] * a
                    }
                    for (v, p) in row[start..end].iter_mut().zip(&line[base..]) {
                        *v += p * a
                    }
                    for v in &mut row[end..] {
                        *v += line[w - 1] * a
                    }
                } else {
                    for (v, p) in row.iter_mut().zip(line) {
                        *v += p * a
                    }
                }
            }
        });
        out
    };
    pass(&pass(src, true), false)
}
