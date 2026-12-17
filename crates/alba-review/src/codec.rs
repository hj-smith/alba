//! 编解码与缩放：JPEG（可调质量）、无损 WebP、读图、Lanczos3 缩放、线性 f32 → 显示 sRGB 8 位。

use std::path::Path;

use alba_model::{AlbaError, ColorDomain, ImageF32, Result};
use fast_image_resize::{self as fr, PixelType, ResizeAlg, ResizeOptions, Resizer, images::Image};
use image::RgbImage;

/// 编码 JPEG（质量 1…100；image 自带纯 Rust 编码器，MIT/Apache）。
pub fn encode_jpeg(img: &RgbImage, quality: u8) -> Result<Vec<u8>> {
    let (w, h) = dims_u16(img)?;
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality.clamp(1, 100))
        .encode(
            img.as_raw(),
            w.into(),
            h.into(),
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|e| AlbaError::Render(format!("JPEG 编码失败：{e}")))?;
    Ok(out)
}

/// 编码无损 WebP（像素逐一保留）。
pub fn encode_webp_lossless(img: &RgbImage) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    image_webp::WebPEncoder::new(&mut out)
        .encode(
            img.as_raw(),
            img.width(),
            img.height(),
            image_webp::ColorType::Rgb8,
        )
        .map_err(|e| AlbaError::Render(format!("WebP 编码失败：{e}")))?;
    Ok(out)
}

/// 解出任意常见格式（JPEG / PNG / TIFF / WebP）为 RGB 8 位。
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage> {
    image::load_from_memory(bytes)
        .map(|i| i.to_rgb8())
        .map_err(|e| AlbaError::Decode(format!("读图失败：{e}")))
}

/// 从文件读图（只读）。
pub fn load_image(path: &Path) -> Result<RgbImage> {
    let bytes = std::fs::read(path).map_err(|e| AlbaError::io(path, e))?;
    decode_image(&bytes)
}

fn dims_u16(img: &RgbImage) -> Result<(u16, u16)> {
    let w = u16::try_from(img.width())
        .map_err(|_| AlbaError::Unsupported(format!("JPEG 宽度超过 65535：{}", img.width())))?;
    let h = u16::try_from(img.height())
        .map_err(|_| AlbaError::Unsupported(format!("JPEG 高度超过 65535：{}", img.height())))?;
    Ok((w, h))
}

/// 等比缩放到放得进 `max_w × max_h` 的最大尺寸（Lanczos3）；本来就放得下则原样返回，不放大。
pub fn fit_within(img: &RgbImage, max_w: u32, max_h: u32) -> Result<RgbImage> {
    let (w, h) = (img.width(), img.height());
    if w <= max_w && h <= max_h {
        return Ok(img.clone());
    }
    let s = (max_w as f64 / w as f64).min(max_h as f64 / h as f64);
    let tw = ((w as f64 * s).round() as u32).clamp(1, max_w);
    let th = ((h as f64 * s).round() as u32).clamp(1, max_h);
    resize_exact(img, tw, th)
}

/// 缩放到精确尺寸（Lanczos3）。
pub fn resize_exact(img: &RgbImage, tw: u32, th: u32) -> Result<RgbImage> {
    let src = Image::from_vec_u8(
        img.width(),
        img.height(),
        img.as_raw().clone(),
        PixelType::U8x3,
    )
    .map_err(|e| AlbaError::Render(format!("缩放输入：{e}")))?;
    let mut dst = Image::new(tw, th, PixelType::U8x3);
    Resizer::new()
        .resize(
            &src,
            &mut dst,
            &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(fr::FilterType::Lanczos3)),
        )
        .map_err(|e| AlbaError::Render(format!("缩放失败：{e}")))?;
    RgbImage::from_raw(tw, th, dst.into_vec())
        .ok_or_else(|| AlbaError::Render("缩放输出尺寸不符".into()))
}

/// 长边缩到 `max_edge_px` 再编 JPEG（中/高档预览用）。
pub fn preview_jpeg(img: &RgbImage, max_edge_px: u32, quality: u8) -> Result<(Vec<u8>, u32, u32)> {
    let small = fit_within(img, max_edge_px, max_edge_px)?;
    let bytes = encode_jpeg(&small, quality)?;
    Ok((bytes, small.width(), small.height()))
}

fn srgb_oetf(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// `ImageF32` → 8 位显示图：线性域先套 sRGB 传递函数（预览用，不做色域变换），显示域直接取值；越界裁到 0…255。
pub fn to_display_srgb8(img: &ImageF32) -> RgbImage {
    let linear = matches!(
        img.domain,
        ColorDomain::LinearRec2020 | ColorDomain::CameraNative
    );
    let data: Vec<u8> = img
        .data
        .iter()
        .map(|&v| {
            let v = if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let e = if linear { srgb_oetf(v) } else { v };
            (e * 255.0 + 0.5) as u8
        })
        .collect();
    RgbImage::from_raw(img.width, img.height, data).expect("ImageF32 的数据长度恒为 宽×高×3")
}
