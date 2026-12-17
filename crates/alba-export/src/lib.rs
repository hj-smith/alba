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
use little_exif::{exif_tag::ExifTag, metadata::Metadata, rational::uR64};
pub use queue::*;
use serde::{Deserialize, Serialize};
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

/// 导出时写进文件的相机拍摄参数（标准 EXIF 标签，回读可见机型与参数）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportExif {
    /// 相机厂商（Make）。
    pub make: Option<String>,
    /// 机型（Model），如 `NIKON Z 7_2`。
    pub model: Option<String>,
    /// 镜头型号（LensModel）。
    pub lens: Option<String>,
    /// 感光度。
    pub iso: Option<u32>,
    /// 快门时间（秒）。
    pub exposure_time_s: Option<f64>,
    /// 光圈 f 值。
    pub f_number: Option<f32>,
    /// 焦距（毫米）。
    pub focal_length_mm: Option<f32>,
    /// 拍摄时间，`YYYY:MM:DD HH:MM:SS` 或 ISO 8601（`2026-12-16T08:30:00`）。
    pub captured_at: Option<String>,
    /// 处理软件。
    pub software: Option<String>,
}

fn rational(v: f64) -> uR64 {
    if v <= 0.0 || !v.is_finite() {
        return uR64 {
            nominator: 0,
            denominator: 1,
        };
    }
    // 短于 1 秒的快门写成 1/N，其余保留 1/1000 精度
    if v < 1.0 && ((1.0 / v) - (1.0 / v).round()).abs() < 0.02 {
        return uR64 {
            nominator: 1,
            denominator: (1.0 / v).round() as u32,
        };
    }
    uR64 {
        nominator: (v * 1000.0).round().min(u32::MAX as f64) as u32,
        denominator: 1000,
    }
}

fn exif_datetime(s: &str) -> String {
    let t: String = s.trim().chars().take(19).collect();
    let b = t.as_bytes();
    if b.len() == 19 && (b[4] == b'-' || b[4] == b':') {
        let mut out = t.into_bytes();
        out[4] = b':';
        out[7] = b':';
        out[10] = b' ';
        String::from_utf8(out).unwrap_or_default()
    } else {
        t
    }
}

impl ExportExif {
    /// 把拍摄参数写进一份 EXIF（在已有标签上覆盖同名标签）。
    pub fn apply_to(&self, meta: &mut Metadata) {
        meta.set_tag(ExifTag::Orientation(vec![1]));
        let text = |v: &Option<String>| {
            v.as_ref()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        };
        if let Some(v) = text(&self.make) {
            meta.set_tag(ExifTag::Make(v));
        }
        if let Some(v) = text(&self.model) {
            meta.set_tag(ExifTag::Model(v));
        }
        if let Some(v) = text(&self.lens) {
            meta.set_tag(ExifTag::LensModel(v));
        }
        if let Some(v) = self.iso {
            meta.set_tag(ExifTag::ISO(vec![v.min(u16::MAX as u32) as u16]));
        }
        if let Some(v) = self.exposure_time_s {
            meta.set_tag(ExifTag::ExposureTime(vec![rational(v)]));
        }
        if let Some(v) = self.f_number {
            meta.set_tag(ExifTag::FNumber(vec![rational(v as f64)]));
        }
        if let Some(v) = self.focal_length_mm {
            meta.set_tag(ExifTag::FocalLength(vec![rational(v as f64)]));
        }
        if let Some(v) = text(&self.captured_at) {
            meta.set_tag(ExifTag::DateTimeOriginal(exif_datetime(&v)));
        }
        if let Some(v) = text(&self.software) {
            meta.set_tag(ExifTag::Software(v));
        }
    }
}

// ---- TIFF 内嵌 EXIF：把 EXIF 目录追加到文件尾并重写 IFD0，像素条带原样不动 ----

enum TiffVal {
    /// 原文件 IFD0 的 4 字节值域（越界数据的偏移仍指向原位置）
    Raw([u8; 4]),
    /// 小端字节的完整值
    Data(Vec<u8>),
    /// 子目录（Exif / GPS / Interop 指针）
    Sub(Vec<TiffEntry>),
}

struct TiffEntry {
    tag: u16,
    typ: u16,
    count: u32,
    val: TiffVal,
}

fn tiff_unit(typ: u16) -> usize {
    match typ {
        3 | 8 => 2,
        4 | 5 | 9 | 10 | 11 | 13 => 4,
        12 => 8,
        _ => 1,
    }
}

fn tiff_len(typ: u16, count: u32) -> usize {
    tiff_unit(typ) * if matches!(typ, 5 | 10) { 2 } else { 1 } * count as usize
}

fn rd16(b: &[u8], o: usize, be: bool) -> u16 {
    let v = [b[o], b[o + 1]];
    if be {
        u16::from_be_bytes(v)
    } else {
        u16::from_le_bytes(v)
    }
}

fn rd32(b: &[u8], o: usize, be: bool) -> u32 {
    let v = [b[o], b[o + 1], b[o + 2], b[o + 3]];
    if be {
        u32::from_be_bytes(v)
    } else {
        u32::from_le_bytes(v)
    }
}

/// 读 EXIF 块里的一个目录（任意字节序），值统一转成小端。
fn read_exif_ifd(blob: &[u8], off: usize, be: bool) -> Vec<TiffEntry> {
    let n = rd16(blob, off, be) as usize;
    (0..n)
        .map(|i| {
            let e = off + 2 + i * 12;
            let (tag, typ, count) = (
                rd16(blob, e, be),
                rd16(blob, e + 2, be),
                rd32(blob, e + 4, be),
            );
            let len = tiff_len(typ, count);
            let at = if len > 4 {
                rd32(blob, e + 8, be) as usize
            } else {
                e + 8
            };
            let val = if matches!(tag, 0x8769 | 0x8825 | 0xA005) {
                TiffVal::Sub(read_exif_ifd(blob, rd32(blob, e + 8, be) as usize, be))
            } else {
                let mut d = blob[at..at + len].to_vec();
                if be {
                    let u = tiff_unit(typ);
                    if u > 1 {
                        d.chunks_mut(u).for_each(|c| c.reverse());
                    }
                }
                TiffVal::Data(d)
            };
            TiffEntry {
                tag,
                typ,
                count,
                val,
            }
        })
        .collect()
}

/// 把一个目录（连同它的大值与子目录）写到 `out` 尾部，返回目录偏移。
fn write_tiff_ifd(out: &mut Vec<u8>, mut entries: Vec<TiffEntry>) -> u32 {
    entries.sort_by_key(|e| e.tag);
    let mut fields = Vec::with_capacity(entries.len());
    for e in entries {
        let value: [u8; 4] = match e.val {
            TiffVal::Raw(v) => v,
            TiffVal::Sub(sub) => write_tiff_ifd(out, sub).to_le_bytes(),
            TiffVal::Data(d) if d.len() > 4 => {
                if out.len() % 2 == 1 {
                    out.push(0)
                }
                let at = out.len() as u32;
                out.extend_from_slice(&d);
                at.to_le_bytes()
            }
            TiffVal::Data(d) => {
                let mut v = [0u8; 4];
                v[..d.len()].copy_from_slice(&d);
                v
            }
        };
        fields.push((e.tag, e.typ, e.count, value));
    }
    if out.len() % 2 == 1 {
        out.push(0)
    }
    let at = out.len() as u32;
    out.extend_from_slice(&(fields.len() as u16).to_le_bytes());
    for (tag, typ, count, value) in fields {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&typ.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&value);
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    at
}

/// 给图像库写出的小端 TIFF 加上 EXIF：EXIF 块的 IFD0 标签（相机厂商、机型、软件…）并入文件 IFD0，
/// Exif/GPS 子目录整体追加；文件原有的图像结构标签优先。
fn graft_tiff_exif(tiff: &mut Vec<u8>, exif: &[u8]) {
    let blob = exif.strip_prefix(b"Exif\0\0").unwrap_or(exif);
    let be = blob[..2] == *b"MM";
    let ifd0 = rd32(tiff, 4, false) as usize;
    let n = rd16(tiff, ifd0, false) as usize;
    let mut entries: Vec<TiffEntry> = (0..n)
        .map(|i| {
            let e = ifd0 + 2 + i * 12;
            TiffEntry {
                tag: rd16(tiff, e, false),
                typ: rd16(tiff, e + 2, false),
                count: rd32(tiff, e + 4, false),
                val: TiffVal::Raw(tiff[e + 8..e + 12].try_into().unwrap()),
            }
        })
        .collect();
    for e in read_exif_ifd(blob, rd32(blob, 4, be) as usize, be) {
        if !entries.iter().any(|x| x.tag == e.tag) {
            entries.push(e);
        }
    }
    let at = write_tiff_ifd(tiff, entries);
    tiff[4..8].copy_from_slice(&at.to_le_bytes());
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
    /// 相机拍摄参数，写入 JPEG、TIFF、PNG、WebP 的标准 EXIF。
    pub exif: Option<ExportExif>,
    /// 调用方自备的其它 EXIF 标签（与 `exif` 合并，`exif` 的同名标签优先）。
    pub exif_metadata: Option<Metadata>,
}

impl ExportOptions {
    /// 合并后的完整 EXIF；两者都没有时为 `None`。
    pub fn merged_exif(&self) -> Option<Metadata> {
        if self.exif.is_none() && self.exif_metadata.is_none() {
            return None;
        }
        let mut meta = self.exif_metadata.clone().unwrap_or_default();
        if let Some(e) = &self.exif {
            e.apply_to(&mut meta);
        }
        Some(meta)
    }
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
            exif_metadata: None,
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

/// 以完整 8×8 MCU 行为单位并行编码，重启标记同步各段的 DC 预测器。
/// 每条带使用与单线程相同的 4:4:4 量化表，首段保留完整 ICC 与 EXIF。
pub fn encode_jpeg_rgb8(rgb: &[u8], w: u32, h: u32, opt: &ExportOptions) -> Result<Vec<u8>> {
    use rayon::prelude::*;
    if w == 0 || h == 0 || w > 65535 || h > 65535 || rgb.len() != w as usize * h as usize * 3 {
        return Err(render("JPEG 长宽或 RGB8 缓冲无效"));
    }
    let cols = w.div_ceil(8);
    let rows = (65535 / cols).min(12) * 8;
    let bands = rgb
        .par_chunks(w as usize * 3 * rows as usize)
        .enumerate()
        .map(|(i, band)| {
            let mut bytes = Vec::new();
            let mut enc = JpegEncoder::new_with_quality(&mut bytes, opt.quality.clamp(1, 100));
            if i == 0 {
                metadata(&mut enc, opt)?;
            }
            enc.write_image(
                band,
                w,
                band.len() as u32 / (3 * w),
                ExtendedColorType::Rgb8,
            )
            .map_err(render)?;
            Ok(bytes)
        })
        .collect::<Result<Vec<_>>>()?;
    if bands.len() == 1 {
        return Ok(bands.into_iter().next().unwrap());
    }
    let mut out = Vec::with_capacity(bands.iter().map(Vec::len).sum());
    for (i, band) in bands.iter().enumerate() {
        let mut pos = 2;
        loop {
            let marker = band[pos + 1];
            let len = u16::from_be_bytes([band[pos + 2], band[pos + 3]]) as usize;
            if marker == 0xda {
                if i == 0 {
                    out.extend_from_slice(&band[..pos]);
                    out.extend_from_slice(&[0xff, 0xdd, 0, 4]);
                    out.extend_from_slice(&((cols * rows / 8) as u16).to_be_bytes());
                    out.extend_from_slice(&band[pos..pos + 2 + len]);
                } else {
                    out.extend_from_slice(&[0xff, 0xd0 + ((i - 1) % 8) as u8]);
                }
                out.extend_from_slice(&band[pos + 2 + len..band.len() - 2]);
                break;
            }
            pos += 2 + len;
        }
    }
    // SOF0 高度是完整图像高度，APP 段中的缩略图不得改写。
    let mut pos = 2;
    while out[pos + 1] != 0xc0 {
        pos += 2 + u16::from_be_bytes([out[pos + 2], out[pos + 3]]) as usize;
    }
    out[pos + 5..pos + 7].copy_from_slice(&(h as u16).to_be_bytes());
    out.extend_from_slice(&[0xff, 0xd9]);
    Ok(out)
}

fn metadata(enc: &mut impl ImageEncoder, opt: &ExportOptions) -> Result<()> {
    if let Some(icc) = &opt.icc {
        enc.set_icc_profile(icc.clone()).map_err(render)?
    }
    // TIFF 的 EXIF 在编码完成后整体写入（图像库的 TIFF 编码器不收 EXIF）
    if opt.format == ExportFormat::Tiff16 {
        return Ok(());
    }
    if let Some(exif) = opt.merged_exif() {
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
                bytes = encode_jpeg_rgb8(&rgb8(), w, h, opt)?;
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
                if let Some(exif) = opt.merged_exif() {
                    graft_tiff_exif(&mut bytes, &exif.encode().map_err(render)?);
                }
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
                if let Some(exif) = opt.merged_exif() {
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
/// 把字节写到 `requested`：同目录临时文件 → `sync_all` 刷盘 → 操作系统原子不覆盖改名；
/// 同名已存在（包括并发写同一个名字）就依次换成 `名-1`、`名-2`……，返回实际写入的路径。
/// 半截文件永远不会以目标名出现。全仓导出（PSD / AVIF / EXR / Ultra HDR …）共用。
pub fn write_bytes_noclobber(requested: &Path, bytes: &[u8]) -> Result<PathBuf> {
    persist(requested, temp(requested, bytes)?, Collision::Number)
}

/// 同 [`write_bytes_noclobber`]，可选同名时直接报错。
pub fn write_bytes_with(requested: &Path, bytes: &[u8], policy: Collision) -> Result<PathBuf> {
    persist(requested, temp(requested, bytes)?, policy)
}

fn persist(path: &Path, mut file: NamedTempFile, policy: Collision) -> Result<PathBuf> {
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

/// 同目录临时文件刷盘后无覆盖发布，返回实际路径。
pub fn export(
    path: &Path,
    input: RgbInput<'_>,
    opt: &ExportOptions,
    encoder: &dyn FormatEncoder,
    policy: Collision,
) -> Result<PathBuf> {
    write_bytes_with(path, &encode(input, opt, encoder)?, policy)
}

#[cfg(test)]
mod tests;
