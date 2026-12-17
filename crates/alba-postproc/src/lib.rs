//! 晨曦的 CPU 后期管线。输入为场景线性 Rec.2020 D65，保留浮点高光和广色域负分量。
//! 所有参数为运行时控制量，无持久化格式。坐标从左上到右下，归一化端点落在角像素中心。
#![forbid(unsafe_code)]
pub mod detail;
pub mod effects;
mod filter;
pub mod geometry;
pub mod heal;
pub mod masks;
use alba_color::matrix;
pub use alba_model::ImageF32;
pub use detail::*;
pub use effects::*;
pub use geometry::*;
use glam::Vec3;
pub use heal::*;
pub use masks::*;

#[inline]
fn lab(p: &[f32]) -> Vec3 {
    matrix::xyz_to_lab(matrix::xyz() * Vec3::from_slice(p))
}
#[inline]
fn rgb(v: Vec3) -> Vec3 {
    matrix::xyz().inverse() * matrix::lab_to_xyz(v)
}
#[inline]
fn smooth(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}
fn falloff(distance: f32, edge: f32, feather: f32) -> f32 {
    if feather <= 0. {
        return f32::from(distance <= edge);
    }
    smooth((edge - distance) / feather)
}
fn luma(p: &[f32]) -> f32 {
    p[0] * 0.2627002 + p[1] * 0.67799807 + p[2] * 0.059301715
}

/// 运行时参数。百分制滑块默认关闭，几何默认恒等。
#[derive(Debug, Clone, Default)]
pub struct PostProcParams {
    /// 按绘制顺序修复。
    pub spots: Vec<Spot>,
    /// 亮度降噪，0…100。
    pub luminance_denoise: f32,
    /// 色度降噪，0…100。
    pub color_denoise: f32,
    /// 去雾，−100…100。
    pub dehaze: f32,
    /// 中尺度局部反差，−100…100。
    pub clarity: f32,
    /// 微反差，−100…100。
    pub texture: f32,
    /// 原图坐标下的局部调整。
    pub local_masks: Vec<LocalMaskLayer>,
    /// 明度锐化。
    pub sharpening: Sharpening,
    /// 构图和透视。
    pub geometry: GeometryParams,
    /// 成片暗角。
    pub vignette: Vignette,
    /// 成片颗粒。
    pub grain: FilmGrain,
}

/// 从修复至颗粒按显影顺序执行，几何阶段可能改变尺寸。
pub fn apply_postproc(mut img: ImageF32, params: &PostProcParams) -> ImageF32 {
    if params.is_identity() {
        return img;
    }
    apply_spots(&mut img, &params.spots);
    denoise(&mut img, params.luminance_denoise, params.color_denoise);
    dehaze(&mut img, params.dehaze);
    clarity(&mut img, params.clarity);
    texture(&mut img, params.texture);
    apply_local_masks(&mut img, &params.local_masks);
    sharpen(&mut img, &params.sharpening);
    img = apply_geometry(img, &params.geometry);
    vignette(&mut img, &params.vignette);
    film_grain(&mut img, &params.grain);
    img
}

impl PostProcParams {
    /// 当全部后期算子均为默认中性值时返回 `true`，允许管线零开销跳过。
    pub fn is_identity(&self) -> bool {
        self.spots.is_empty()
            && self.luminance_denoise == 0.0
            && self.color_denoise == 0.0
            && self.dehaze == 0.0
            && self.clarity == 0.0
            && self.texture == 0.0
            && self.local_masks.is_empty()
            && self.sharpening.amount == 0.0
            && self.geometry == GeometryParams::default()
            && self.vignette.amount == 0.0
            && self.grain.amount == 0.0
    }
}
