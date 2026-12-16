//! 显影后的 RGB 输出、原子发布与有界批处理。
mod queue;
use alba_model::{AlbaError, ColorDomain, ImageF32, Result};
use fast_image_resize::{
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image, ImageRef},
};
use image::{
    ExtendedColorType, ImageEncoder,
    codecs::{jpeg::JpegEncoder, png::PngEncoder, tiff::TiffEncoder, webp::WebPEncoder},
};
use little_exif::metadata::Metadata;
pub use queue::*;
use std::{
    borrow::Cow,
    fs,
    io::{Cursor, ErrorKind, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

/// 输出文件类型。后三种交由外部编码器。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    /// 八位 JPEG。
    Jpeg,
    /// 十六位 TIFF。
    Tiff16,
    /// 十六位 PNG。
    Png,
    /// 无损 VP8L。
    WebpLossless,
    /// 有损 VP8。
    WebpLossy,
    /// AVIF 插件。
    Avif,
    /// JPEG XL 插件。
    Jxl,
    /// 十六位 Photoshop 插件。
    Psd16,
}
impl ExportFormat {
    /// 不带点的文件扩展名。
    pub fn extension(self) -> &'static str {
        match self {
            Self::Jpeg => "jpg",
            Self::Tiff16 => "tif",
            Self::Png => "png",
            Self::WebpLossless | Self::WebpLossy => "webp",
            Self::Avif => "avif",
            Self::Jxl => "jxl",
            Self::Psd16 => "psd",
        }
    }
}

/// 输入 RGB 的解释方式。
#[derive(Clone, Copy, Debug)]
pub enum Encoding {
    /// 已经做过输出转换，直接保留码值，所附 ICC 应匹配这些码值。
    Display,
    /// 线性 sRGB，应用 sRGB 传递函数。
    LinearSrgb,
    /// 场景线性 Rec.2020 D65，转换到 sRGB 后截断到显示范围。
    LinearRec2020,
}
/// 交错 RGB，浮点按 0 至 1，整数按完整 u16 范围。
#[derive(Clone, Copy)]
pub enum Samples<'a> {
    /// 每通道十六位。
    U16(&'a [u16]),
    /// 每通道浮点。
    Float(&'a [f32]),
}
/// 原始图像的借用视图。
#[derive(Clone, Copy)]
pub struct RgbInput<'a> {
    /// 宽度，像素。
    pub width: u32,
    /// 高度，像素。
    pub height: u32,
    /// 像素编码方式。
    pub encoding: Encoding,
    /// 行优先缓冲区。
    pub samples: Samples<'a>,
}
impl<'a> TryFrom<&'a ImageF32> for RgbInput<'a> {
    type Error = AlbaError;
    fn try_from(img: &'a ImageF32) -> Result<Self> {
        let encoding = match img.domain {
            ColorDomain::LinearRec2020 => Encoding::LinearRec2020,
            ColorDomain::Srgb
            | ColorDomain::DisplayP3
            | ColorDomain::AdobeRgb
            | ColorDomain::Rec709
            | ColorDomain::ProPhotoRgb => Encoding::Display,
            _ => {
                return Err(AlbaError::Unsupported(format!(
                    "需要先转换色彩域 {:?}",
                    img.domain
                )));
            }
        };
        Ok(Self {
            width: img.width,
            height: img.height,
            samples: Samples::Float(&img.data),
            encoding,
        })
    }
}

/// 编码与输出参数，默认保留原尺寸、质量 94。
pub struct ExportOptions {
    /// 文件格式。
    pub format: ExportFormat,
    /// 有损质量，1 至 100。
    pub quality: u8,
    /// 长边像素上限，不放大。
    pub long_edge_px: Option<u32>,
    /// 输出锐化强度，0 关闭。
    pub sharpen: f32,
    /// 与输出 RGB 对应的 ICC 原文。
    pub icc: Option<Vec<u8>>,
    /// 调用方选定的 EXIF，适用于 JPEG、PNG、WebP。
    pub exif: Option<Metadata>,
}
impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            format: ExportFormat::Jpeg,
            quality: 94,
            long_edge_px: None,
            sharpen: 0.,
            icc: None,
            exif: None,
        }
    }
}

/// 交给内置或插件编码器的十六位显示 RGB。
pub struct PreparedRgb<'a> {
    /// 宽度，像素。
    pub width: u32,
    /// 高度，像素。
    pub height: u32,
    /// RGB 交错。
    pub pixels: Cow<'a, [u16]>,
}
/// 插件用文件类型选择编码方法，返回完整文件字节。
pub trait FormatEncoder: Send + Sync {
    /// 将已缩放、锐化的像素编码成文件。
    fn encode(&self, img: &PreparedRgb<'_>, options: &ExportOptions) -> Result<Vec<u8>>;
}
/// 内置 JPEG、PNG、TIFF 与 WebP 编码器。
pub struct BuiltinEncoder;

fn render(e: impl std::fmt::Display) -> AlbaError {
    AlbaError::Render(e.to_string())
}
fn srgb(x: f32) -> f32 {
    if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1. / 2.4) - 0.055
    }
}
fn convert([r, g, b]: [f32; 3], encoding: Encoding) -> [u16; 3] {
    let rgb = match encoding {
        Encoding::Display => [r, g, b],
        Encoding::LinearSrgb => [r, g, b].map(srgb),
        Encoding::LinearRec2020 => [
            1.660_491 * r - 0.587_641 * g - 0.072_850 * b,
            -0.124_550 * r + 1.132_9 * g - 0.008_349 * b,
            -0.018_151 * r - 0.100_579 * g + 1.118_73 * b,
        ]
        .map(srgb),
    };
    rgb.map(|x| (x * 65535.).round() as u16)
}

fn prepare<'a>(input: RgbInput<'a>, opt: &ExportOptions) -> Result<PreparedRgb<'a>> {
    let (mut w, mut h) = (input.width, input.height);
    let n = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| render("像素数溢出"))?;
    let len = match input.samples {
        Samples::U16(v) => v.len(),
        Samples::Float(v) => v.len(),
    };
    if n == 0 || n != len {
        return Err(render(format!("RGB 尺寸 {w}×{h} 与样本数 {len} 不符")));
    }
    let mut pixels = match input.samples {
        Samples::U16(v) if matches!(input.encoding, Encoding::Display) => Cow::Borrowed(v),
        src => {
            let mut buf = Vec::with_capacity(n);
            for i in (0..n).step_by(3) {
                let rgb = std::array::from_fn(|j| match src {
                    Samples::U16(v) => v[i + j] as f32 / 65535.,
                    Samples::Float(v) => v[i + j],
                });
                buf.extend(convert(rgb, input.encoding));
            }
            Cow::Owned(buf)
        }
    };
    if let Some(edge) = opt.long_edge_px
        && edge < w.max(h)
    {
        if edge == 0 {
            return Err(render("长边为 0 像素"));
        }
        let long = w.max(h) as u64;
        let scale = |v: u32| ((v as u64 * edge as u64 + long / 2) / long).max(1) as u32;
        let src =
            ImageRef::new(w, h, bytemuck::cast_slice(&pixels), PixelType::U16x3).map_err(render)?;
        (w, h) = (scale(w), scale(h));
        let mut buf = vec![0u16; w as usize * h as usize * 3];
        let mut dst =
            Image::from_slice_u8(w, h, bytemuck::cast_slice_mut(&mut buf), PixelType::U16x3)
                .map_err(render)?;
        let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3));
        Resizer::new()
            .resize(&src, &mut dst, &opts)
            .map_err(render)?;
        pixels = Cow::Owned(buf);
    }
    if opt.sharpen > 0. {
        // 四邻域高通，边界向外复制。只保留上一原始扫描行。
        let stride = w as usize * 3;
        let mut previous = pixels[..stride].to_vec();
        let v = pixels.to_mut();
        for y in 0..h as usize {
            let mut left = [0u16; 3];
            for x in 0..stride {
                let i = y * stride + x;
                let p = v[i];
                let l = if x < 3 { p } else { left[x % 3] };
                let r = if x + 3 >= stride { p } else { v[i + 3] };
                let down = if i + stride < v.len() {
                    v[i + stride]
                } else {
                    p
                };
                let avg = (l as f32 + r as f32 + previous[x] as f32 + down as f32) * 0.25;
                v[i] = (p as f32 + opt.sharpen * (p as f32 - avg)).round() as u16;
                previous[x] = p;
                left[x % 3] = p;
            }
        }
    }
    Ok(PreparedRgb {
        width: w,
        height: h,
        pixels,
    })
}

fn metadata(enc: &mut impl ImageEncoder, opt: &ExportOptions) -> Result<()> {
    if let Some(icc) = &opt.icc {
        enc.set_icc_profile(icc.clone()).map_err(render)?
    }
    if let Some(exif) = &opt.exif {
        let data = exif.encode().map_err(render)?;
        if opt.format == ExportFormat::Jpeg && data.len() > 65527 {
            return Err(render("EXIF 超过 JPEG APP1 长度上限"));
        }
        enc.set_exif_metadata(data).map_err(render)?;
    }
    Ok(())
}
impl FormatEncoder for BuiltinEncoder {
    fn encode(&self, img: &PreparedRgb<'_>, opt: &ExportOptions) -> Result<Vec<u8>> {
        let (w, h) = (img.width, img.height);
        let mut bytes = Vec::new();
        let rgb8 = || {
            img.pixels
                .iter()
                .map(|&x| ((x as u32 + 128) / 257) as u8)
                .collect::<Vec<_>>()
        };
        let rgb16 = bytemuck::cast_slice(&img.pixels);
        let quality = opt.quality.clamp(1, 100);
        match opt.format {
            ExportFormat::Jpeg => {
                if w > 65535 || h > 65535 {
                    return Err(render("JPEG 尺寸超过 65535 像素"));
                }
                let mut enc = JpegEncoder::new_with_quality(&mut bytes, quality);
                metadata(&mut enc, opt)?;
                enc.write_image(&rgb8(), w, h, ExtendedColorType::Rgb8)
                    .map_err(render)?;
            }
            ExportFormat::Png => {
                let mut enc = PngEncoder::new(&mut bytes);
                metadata(&mut enc, opt)?;
                enc.write_image(rgb16, w, h, ExtendedColorType::Rgb16)
                    .map_err(render)?;
            }
            ExportFormat::Tiff16 => {
                let mut enc = TiffEncoder::new(Cursor::new(&mut bytes));
                metadata(&mut enc, opt)?;
                enc.write_image(rgb16, w, h, ExtendedColorType::Rgb16)
                    .map_err(render)?;
            }
            ExportFormat::WebpLossless => {
                let mut enc = WebPEncoder::new_lossless(&mut bytes);
                metadata(&mut enc, opt)?;
                enc.write_image(&rgb8(), w, h, ExtendedColorType::Rgb8)
                    .map_err(render)?;
            }
            ExportFormat::WebpLossy => {
                let mut enc = webp_lossy::Encoder::new(webp_lossy::Config::new(quality as f32));
                if let Some(icc) = &opt.icc {
                    enc.set_icc_profile(icc.clone())
                }
                if let Some(exif) = &opt.exif {
                    enc.set_exif(exif.encode().map_err(render)?)
                }
                bytes = enc.encode_rgb(w, h, &rgb8()).map_err(render)?;
            }
            other => {
                return Err(AlbaError::Unsupported(format!(
                    "{other:?} 需要 FormatEncoder 插件"
                )));
            }
        }
        Ok(bytes)
    }
}

/// 使用指定编码器生成文件字节。
pub fn encode(
    input: RgbInput<'_>,
    opt: &ExportOptions,
    encoder: &dyn FormatEncoder,
) -> Result<Vec<u8>> {
    encoder.encode(&prepare(input, opt)?, opt)
}

/// 同名处理策略，不覆盖已有文件。
#[derive(Clone, Copy, Debug)]
pub enum Collision {
    /// 从 -1 起递增。
    Number,
    /// 直接返回已存在错误。
    Fail,
}

/// 展开文件名模板，支持 {stem}、{seq}、{ext}，缺扩展名时自动追加。
pub fn destination(
    dir: &Path,
    template: &str,
    stem: &str,
    seq: usize,
    format: ExportFormat,
) -> PathBuf {
    let mut name = template
        .replace("{seq}", &seq.to_string())
        .replace("{ext}", format.extension())
        .replace("{stem}", stem);
    if !template.contains("{ext}") {
        name.push('.');
        name.push_str(format.extension())
    }
    dir.join(name.replace(['/', '\\', ':'], "_"))
}
fn temp(path: &Path, data: &[u8]) -> Result<NamedTempFile> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let io = |e| AlbaError::io(path, e);
    fs::create_dir_all(parent).map_err(io)?;
    let mut file = NamedTempFile::new_in(parent).map_err(io)?;
    file.write_all(data).map_err(io)?;
    file.as_file().sync_all().map_err(io)?;
    Ok(file)
}
/// 同目录临时文件刷盘后无覆盖发布，返回实际路径。
pub fn export(
    path: &Path,
    input: RgbInput<'_>,
    opt: &ExportOptions,
    encoder: &dyn FormatEncoder,
    policy: Collision,
) -> Result<PathBuf> {
    let mut file = temp(path, &encode(input, opt, encoder)?)?;
    let mut target = path.to_owned();
    let mut seq = 0u64;
    loop {
        match file.persist_noclobber(&target) {
            Ok(_) => return Ok(target),
            Err(e)
                if e.error.kind() == ErrorKind::AlreadyExists
                    && matches!(policy, Collision::Number) =>
            {
                file = e.file;
                seq += 1;
                let mut name = path.file_stem().unwrap_or_default().to_os_string();
                name.push(format!("-{seq}"));
                if let Some(ext) = path.extension() {
                    name.push(".");
                    name.push(ext)
                }
                target = path.with_file_name(name);
            }
            Err(e) => return Err(AlbaError::io(target, e.error)),
        }
    }
}

#[cfg(test)]
mod tests;
