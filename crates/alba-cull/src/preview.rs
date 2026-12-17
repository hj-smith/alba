//! 极速零 RAW 解码预览抽取与 EXIF 读取。
//!
//! 采用纯 Rust 分段 Range-Read 扫描 TIFF/IFD/SubIFD 结构，
//! 只读取文件头与内嵌 JPEG 字节区间，绝不把上百 MB 的完整 RAW 读入内存。

use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::Path;

use alba_model::{AlbaError, EmbeddedPreview, Result};
use fast_image_resize as fir;
use fast_image_resize::images::{Image, ImageRef};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

/// 内嵌预览挑选策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewPreference {
    /// 选片推荐档：优先选择长边落在 `[min_long_edge, max_long_edge]` 内的最大预览，
    /// 若无命中则退回全文件最大内嵌预览（兼顾速度与锐度精度）。
    Balanced {
        min_long_edge: u32,
        max_long_edge: u32,
    },
    /// 始终选择字节数/分辨率最大的内嵌预览。
    Largest,
}

impl Default for PreviewPreference {
    fn default() -> Self {
        Self::Balanced {
            min_long_edge: 800,
            max_long_edge: 2600,
        }
    }
}

/// 从 EXIF 中读取的选片关键拍摄参数。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExifSummary {
    pub make: Option<String>,
    pub model: Option<String>,
    /// 拍摄时间（EXIF `DateTimeOriginal` 解析为本地相对 Unix 秒，用于计算连拍间隔）
    pub capture_time_s: Option<f64>,
    pub capture_time_raw: Option<String>,
    pub focal_length_mm: Option<f32>,
    pub f_number: Option<f32>,
    pub exposure_time_s: Option<f32>,
    pub iso: Option<f32>,
    /// EXIF 方向 1–8，默认 1
    pub orientation: u8,
}

/// 已解码为 8-bit 交错 RGB 的预览图像。
#[derive(Debug, Clone)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    /// 行优先交错 RGB，长度 = `width * height * 3`
    pub rgb: Vec<u8>,
}

#[derive(Debug, Clone, Copy)]
struct JpegCandidate {
    offset: u64,
    length: u64,
    width: u32,
    height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn u16(self, b: &[u8]) -> u16 {
        match self {
            Self::Little => u16::from_le_bytes([b[0], b[1]]),
            Self::Big => u16::from_be_bytes([b[0], b[1]]),
        }
    }

    fn u32(self, b: &[u8]) -> u32 {
        match self {
            Self::Little => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Self::Big => u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
        }
    }

    fn u64(self, b: &[u8]) -> u64 {
        match self {
            Self::Little => u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            Self::Big => u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        }
    }
}

// 目录扫描、EXIF 与标识使用同一份头部，避免每个 TIFF 项都走一次 SMB。
struct PreviewReader {
    file: File,
    head: Vec<u8>,
    len: u64,
}

impl PreviewReader {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).map_err(|e| AlbaError::io(path, e))?;
        let len = file.metadata().map_err(|e| AlbaError::io(path, e))?.len();
        let mut head = vec![0; len.min(512 * 1024) as usize];
        file.read_exact(&mut head)
            .map_err(|e| AlbaError::io(path, e))?;
        Ok(Self { file, head, len })
    }
}

fn read_exact_at(file: &mut PreviewReader, offset: u64, buf: &mut [u8], path: &Path) -> Result<()> {
    let start = offset as usize;
    let cached = buf.len().min(file.head.len().saturating_sub(start));
    if cached > 0 {
        buf[..cached].copy_from_slice(&file.head[start..start + cached]);
    }
    if cached < buf.len() {
        file.file
            .seek(SeekFrom::Start(offset + cached as u64))
            .and_then(|_| file.file.read_exact(&mut buf[cached..]))
            .map_err(|e| AlbaError::io(path, e))?;
    }
    Ok(())
}

fn type_size(ty: u16) -> u64 {
    match ty {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 | 16 | 17 | 18 => 8,
        _ => 1,
    }
}

struct TiffCtx<'a> {
    file: &'a mut PreviewReader,
    endian: Endian,
    bigtiff: bool,
    file_len: u64,
    path: &'a Path,
}

fn read_u64_values(ctx: &mut TiffCtx<'_>, ty: u16, count: u64, inline_bytes: &[u8]) -> Vec<u64> {
    let elem_sz = type_size(ty);
    let inline_cap = if ctx.bigtiff { 8 } else { 4 };
    let total = elem_sz.saturating_mul(count);
    let mut raw = Vec::new();
    let slice: &[u8] = if total <= inline_cap {
        &inline_bytes[..total as usize]
    } else {
        let offset = if ctx.bigtiff {
            ctx.endian.u64(&inline_bytes[..8])
        } else {
            u64::from(ctx.endian.u32(&inline_bytes[..4]))
        };
        if offset.saturating_add(total) > ctx.file_len || total > 65_536 {
            return Vec::new();
        }
        raw.resize(total as usize, 0);
        if read_exact_at(ctx.file, offset, &mut raw, ctx.path).is_err() {
            return Vec::new();
        }
        &raw
    };

    let mut out = Vec::with_capacity(count.min(128) as usize);
    for i in 0..(count.min(128) as usize) {
        let base = i * elem_sz as usize;
        if base + elem_sz as usize > slice.len() {
            break;
        }
        let v = match ty {
            1 | 7 => u64::from(slice[base]),
            3 => u64::from(ctx.endian.u16(&slice[base..base + 2])),
            4 | 13 => u64::from(ctx.endian.u32(&slice[base..base + 4])),
            16 | 18 => ctx.endian.u64(&slice[base..base + 8]),
            _ => continue,
        };
        out.push(v);
    }
    out
}

/// 快速扫描 JPEG 头部 SOF 标记解析真实宽高（不解码像素）。
fn probe_jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut i = 2;
    while i + 4 <= bytes.len() {
        if bytes[i] != 0xFF {
            i += 1;
            continue;
        }
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let marker = bytes[i];
        i += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if matches!(marker, 0x01 | 0xD0..=0xD8) {
            continue;
        }
        if i + 2 > bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > bytes.len() {
            break;
        }
        if matches!(
            marker,
            0xC0 | 0xC1
                | 0xC2
                | 0xC3
                | 0xC5
                | 0xC6
                | 0xC7
                | 0xC9
                | 0xCA
                | 0xCB
                | 0xCD
                | 0xCE
                | 0xCF
        ) && seg_len >= 7
        {
            let h = u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]) as u32;
            let w = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
            if w > 0 && h > 0 {
                return Some((w, h));
            }
        }
        i += seg_len;
    }
    None
}

fn probe_jpeg_dims_from_file(
    file: &mut PreviewReader,
    offset: u64,
    length: u64,
    path: &Path,
) -> Option<(u32, u32)> {
    let head_len = length.min(65_536) as usize;
    if head_len < 16 {
        return None;
    }
    let mut buf = vec![0u8; head_len];
    if read_exact_at(file, offset, &mut buf, path).is_err() {
        return None;
    }
    if buf[0] != 0xFF || buf[1] != 0xD8 {
        return None;
    }
    probe_jpeg_dimensions(&buf)
}

fn scan_tiff_ifds(
    file: &mut PreviewReader,
    file_len: u64,
    path: &Path,
) -> Result<Vec<JpegCandidate>> {
    if file_len < 16 {
        return Err(AlbaError::Decode(format!(
            "文件过小，不是合法 TIFF/RAW：{}",
            path.display()
        )));
    }
    let mut header = [0u8; 16];
    read_exact_at(file, 0, &mut header, path)?;

    let endian = match &header[0..2] {
        b"II" => Endian::Little,
        b"MM" => Endian::Big,
        _ => {
            return Err(AlbaError::Decode(format!(
                "非 TIFF 魔数头（无法扫描 IFD）：{}",
                path.display()
            )));
        }
    };
    let magic = endian.u16(&header[2..4]);
    let (bigtiff, first_ifd) = match magic {
        42 => (false, u64::from(endian.u32(&header[4..8]))),
        43 => (true, endian.u64(&header[8..16])),
        _ => {
            return Err(AlbaError::Decode(format!(
                "不支持的 TIFF 版本魔数 {magic}：{}",
                path.display()
            )));
        }
    };

    let mut queue = vec![first_ifd];
    let mut visited = Vec::new();
    let mut candidates = Vec::new();

    while let Some(ifd_off) = queue.pop() {
        if ifd_off == 0 || ifd_off >= file_len || visited.contains(&ifd_off) || visited.len() >= 64
        {
            continue;
        }
        visited.push(ifd_off);

        let (entry_count, entry_size, entries_off) = if bigtiff {
            if ifd_off + 8 > file_len {
                continue;
            }
            let mut b = [0u8; 8];
            if read_exact_at(file, ifd_off, &mut b, path).is_err() {
                continue;
            }
            (endian.u64(&b), 20u64, ifd_off + 8)
        } else {
            if ifd_off + 2 > file_len {
                continue;
            }
            let mut b = [0u8; 2];
            if read_exact_at(file, ifd_off, &mut b, path).is_err() {
                continue;
            }
            (u64::from(endian.u16(&b)), 12u64, ifd_off + 2)
        };

        if entry_count == 0 || entry_count > 512 {
            continue;
        }
        let next_ptr_size = if bigtiff { 8u64 } else { 4u64 };
        let block_len = entry_count * entry_size + next_ptr_size;
        if entries_off + block_len > file_len {
            continue;
        }
        let mut block = vec![0u8; block_len as usize];
        if read_exact_at(file, entries_off, &mut block, path).is_err() {
            continue;
        }

        let mut width: u32 = 0;
        let mut height: u32 = 0;
        let mut compression: u16 = 0;
        let mut jpeg_off: Option<u64> = None;
        let mut jpeg_len: Option<u64> = None;
        let mut strip_off: Option<u64> = None;
        let mut strip_len: Option<u64> = None;
        let mut strip_count: u64 = 0;

        let mut ctx = TiffCtx {
            file,
            endian,
            bigtiff,
            file_len,
            path,
        };

        for idx in 0..(entry_count as usize) {
            let e = &block[idx * entry_size as usize..(idx + 1) * entry_size as usize];
            let tag = endian.u16(&e[0..2]);
            let ty = endian.u16(&e[2..4]);
            let (count, val_bytes) = if bigtiff {
                (endian.u64(&e[4..12]), &e[12..20])
            } else {
                (u64::from(endian.u32(&e[4..8])), &e[8..12])
            };

            match tag {
                0x0100 => {
                    if let Some(&v) = read_u64_values(&mut ctx, ty, count, val_bytes).first() {
                        width = v as u32;
                    }
                }
                0x0101 => {
                    if let Some(&v) = read_u64_values(&mut ctx, ty, count, val_bytes).first() {
                        height = v as u32;
                    }
                }
                0x0103 => {
                    if let Some(&v) = read_u64_values(&mut ctx, ty, count, val_bytes).first() {
                        compression = v as u16;
                    }
                }
                0x0111 => {
                    strip_count = count;
                    if count == 1
                        && let Some(&v) = read_u64_values(&mut ctx, ty, count, val_bytes).first()
                    {
                        strip_off = Some(v);
                    }
                }
                0x0117 => {
                    if count == 1
                        && let Some(&v) = read_u64_values(&mut ctx, ty, count, val_bytes).first()
                    {
                        strip_len = Some(v);
                    }
                }
                0x014A => {
                    // SubIFDs：Nikon NEF 与 DJI DNG 的内嵌预览均挂在 SubIFD 上
                    let subs = read_u64_values(&mut ctx, ty, count, val_bytes);
                    for sub in subs {
                        queue.push(sub);
                    }
                }
                0x0201 => {
                    if let Some(&v) = read_u64_values(&mut ctx, ty, count, val_bytes).first() {
                        jpeg_off = Some(v);
                    }
                }
                0x0202 => {
                    if let Some(&v) = read_u64_values(&mut ctx, ty, count, val_bytes).first() {
                        jpeg_len = Some(v);
                    }
                }
                _ => {}
            }
        }

        let next_slice = &block[(entry_count * entry_size) as usize..];
        let next_ifd = if bigtiff {
            endian.u64(next_slice)
        } else {
            u64::from(endian.u32(next_slice))
        };
        if next_ifd != 0 {
            queue.push(next_ifd);
        }

        if let (Some(off), Some(len)) = (jpeg_off, jpeg_len)
            && len >= 1024
            && off.saturating_add(len) <= file_len
        {
            candidates.push(JpegCandidate {
                offset: off,
                length: len,
                width,
                height,
            });
        } else if matches!(compression, 6 | 7)
            && strip_count == 1
            && let (Some(off), Some(len)) = (strip_off, strip_len)
            && len >= 1024
            && off.saturating_add(len) <= file_len
        {
            candidates.push(JpegCandidate {
                offset: off,
                length: len,
                width,
                height,
            });
        }
    }

    Ok(candidates)
}

/// 从 RAW（NEF / DNG / TIFF）中零 RAW 解码直接抽取内嵌 JPEG 预览。
///
/// 原片严格只读，仅按 IFD 定位后范围读取目标预览字节。
pub fn extract_embedded_preview(
    path: &Path,
    preference: PreviewPreference,
) -> Result<EmbeddedPreview> {
    extract(&mut PreviewReader::open(path)?, path, preference)
}

pub(crate) fn analysis_input(
    path: &Path,
    preference: PreviewPreference,
) -> Result<(EmbeddedPreview, ExifSummary, alba_model::AssetId)> {
    let mut reader = PreviewReader::open(path)?;
    let preview = extract(&mut reader, path, preference)?;
    let mut hash = blake3::Hasher::new();
    hash.update(&reader.len.to_le_bytes());
    hash.update(&reader.head[..reader.head.len().min(64 * 1024)]);
    Ok((
        preview,
        parse_exif(reader.head, path),
        alba_model::AssetId::from_hash(hash.finalize()),
    ))
}

fn extract(
    file: &mut PreviewReader,
    path: &Path,
    preference: PreviewPreference,
) -> Result<EmbeddedPreview> {
    let file_len = file.len;
    // 若本身就是 JPEG，直接读入（方便单测或混合目录）
    if file_len >= 4 {
        let mut sig = [0u8; 2];
        read_exact_at(file, 0, &mut sig, path)?;
        if sig == [0xFF, 0xD8] {
            let mut jpeg = vec![0u8; file_len as usize];
            read_exact_at(file, 0, &mut jpeg, path)?;
            let (w, h) = probe_jpeg_dimensions(&jpeg).unwrap_or((0, 0));
            return Ok(EmbeddedPreview {
                width: w,
                height: h,
                jpeg,
            });
        }
    }

    let mut candidates = scan_tiff_ifds(file, file_len, path)?;
    if candidates.is_empty() {
        return Err(AlbaError::Decode(format!(
            "未在 TIFF/IFD 中找到内嵌 JPEG 预览：{}",
            path.display()
        )));
    }

    // 校验 JPEG 魔数并补全真实宽高
    let mut valid = Vec::with_capacity(candidates.len());
    for c in &mut candidates {
        if let Some((jw, jh)) = probe_jpeg_dims_from_file(file, c.offset, c.length, path) {
            c.width = jw;
            c.height = jh;
            valid.push(*c);
        }
    }
    if valid.is_empty() {
        return Err(AlbaError::Decode(format!(
            "IFD 候选条目均不含有效 JPEG 帧：{}",
            path.display()
        )));
    }

    let chosen = match preference {
        PreviewPreference::Largest => *valid
            .iter()
            .max_by_key(|c| (u64::from(c.width) * u64::from(c.height), c.length))
            .expect("valid 非空"),
        PreviewPreference::Balanced {
            min_long_edge,
            max_long_edge,
        } => {
            let in_band = valid
                .iter()
                .filter(|c| {
                    let long_edge = c.width.max(c.height);
                    long_edge >= min_long_edge && long_edge <= max_long_edge
                })
                .max_by_key(|c| (u64::from(c.width) * u64::from(c.height), c.length));

            if let Some(&c) = in_band {
                c
            } else {
                // 优先选 >= min_long_edge 中最小的（减少不必要的大图解包），否则选最大
                let above = valid
                    .iter()
                    .filter(|c| c.width.max(c.height) >= min_long_edge)
                    .min_by_key(|c| (u64::from(c.width) * u64::from(c.height), c.length));
                if let Some(&c) = above {
                    c
                } else {
                    *valid
                        .iter()
                        .max_by_key(|c| (u64::from(c.width) * u64::from(c.height), c.length))
                        .expect("valid 非空")
                }
            }
        }
    };

    let mut jpeg = vec![0u8; chosen.length as usize];
    read_exact_at(file, chosen.offset, &mut jpeg, path)?;
    Ok(EmbeddedPreview {
        width: chosen.width,
        height: chosen.height,
        jpeg,
    })
}

/// 解析 EXIF `YYYY:MM:DD HH:MM:SS` 为相对 Unix 秒（用于同批照片拍摄间隔计算）。
pub fn parse_exif_datetime_s(raw: &str) -> Option<f64> {
    let trimmed = raw.trim().trim_matches('"');
    let mut parts = trimmed.split([' ', 'T']).filter(|s| !s.is_empty());
    let date = parts.next()?;
    let time = parts.next()?;
    let d: Vec<i64> = date
        .split([':', '-'])
        .filter_map(|s| s.parse().ok())
        .collect();
    let t: Vec<f64> = time.split(':').filter_map(|s| s.parse().ok()).collect();
    if d.len() != 3 || t.len() != 3 {
        return None;
    }
    let days = days_from_civil(d[0], d[1] as u32, d[2] as u32);
    Some(days as f64 * 86_400. + t[0] * 3600. + t[1] * 60. + t[2])
}

/// Howard Hinnant 公历转 Unix 天数算法。
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + u64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

/// 使用 `kamadak-exif` 从 RAW 头部小窗口（默认 512 KiB，绝不全读上百 MB 原片）读取关键 EXIF 信息。
pub fn read_exif_summary(path: &Path) -> ExifSummary {
    match PreviewReader::open(path) {
        Ok(reader) => parse_exif(reader.head, path),
        Err(_) => ExifSummary {
            orientation: 1,
            ..Default::default()
        },
    }
}

fn parse_exif(head: Vec<u8>, path: &Path) -> ExifSummary {
    let mut summary = parse_exif_head(head);
    if summary.capture_time_s.is_none() {
        summary.capture_time_s = path
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|m| m.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64());
    }
    summary
}
fn parse_exif_head(head: Vec<u8>) -> ExifSummary {
    let mut summary = ExifSummary {
        orientation: 1,
        ..Default::default()
    };
    let reader = exif::Reader::new();
    let parsed = if head.starts_with(&[0xFF, 0xD8]) {
        reader.read_from_container(&mut Cursor::new(&head)).ok()
    } else {
        reader.read_raw(head).ok()
    };

    let Some(exif_data) = parsed else {
        return summary;
    };

    if let Some(f) = exif_data.get_field(exif::Tag::Make, exif::In::PRIMARY) {
        summary.make = Some(f.display_value().to_string().trim_matches('"').to_string());
    }
    if let Some(f) = exif_data.get_field(exif::Tag::Model, exif::In::PRIMARY) {
        summary.model = Some(f.display_value().to_string().trim_matches('"').to_string());
    }
    if let Some(f) = exif_data.get_field(exif::Tag::DateTimeOriginal, exif::In::PRIMARY) {
        let mut raw = f.display_value().to_string().trim_matches('"').to_string();
        if let Some(sub) = exif_data.get_field(exif::Tag::SubSecTimeOriginal, exif::In::PRIMARY)
            && let exif::Value::Ascii(parts) = &sub.value
            && let Some(digits) = parts
                .first()
                .and_then(|b| std::str::from_utf8(b).ok())
                .map(str::trim)
            && !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
        {
            raw.push('.');
            raw.push_str(digits);
        }
        summary.capture_time_s = parse_exif_datetime_s(&raw);
        summary.capture_time_raw = Some(raw);
    }
    if let Some(f) = exif_data.get_field(exif::Tag::FocalLength, exif::In::PRIMARY)
        && let exif::Value::Rational(ref v) = f.value
        && let Some(r) = v.first()
        && r.denom != 0
    {
        summary.focal_length_mm = Some(r.to_f64() as f32);
    }
    if let Some(f) = exif_data.get_field(exif::Tag::FNumber, exif::In::PRIMARY)
        && let exif::Value::Rational(ref v) = f.value
        && let Some(r) = v.first()
        && r.denom != 0
    {
        summary.f_number = Some(r.to_f64() as f32);
    }
    if let Some(f) = exif_data.get_field(exif::Tag::ExposureTime, exif::In::PRIMARY)
        && let exif::Value::Rational(ref v) = f.value
        && let Some(r) = v.first()
        && r.denom != 0
    {
        summary.exposure_time_s = Some(r.to_f64() as f32);
    }
    if let Some(f) = exif_data.get_field(exif::Tag::PhotographicSensitivity, exif::In::PRIMARY)
        && let Some(v) = f.value.get_uint(0)
    {
        summary.iso = Some(v as f32);
    }
    if let Some(f) = exif_data.get_field(exif::Tag::Orientation, exif::In::PRIMARY)
        && let Some(v) = f.value.get_uint(0)
        && (1..=8).contains(&v)
    {
        summary.orientation = v as u8;
    }

    summary
}

/// 用 `zune-jpeg` 极速解码 JPEG，并在超过 `max_long_edge` 时经 `fast_image_resize`（AVX2/SIMD）缩放到分析分辨率。
pub fn decode_jpeg_to_rgb(jpeg: &[u8], max_long_edge: u32) -> Result<RgbFrame> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(jpeg, options);
    let pixels = decoder
        .decode()
        .map_err(|e| AlbaError::Decode(format!("zune-jpeg 解码失败：{e:?}")))?;
    let info = decoder
        .info()
        .ok_or_else(|| AlbaError::Decode("zune-jpeg 未返回图像尺寸信息".into()))?;
    let w = u32::from(info.width);
    let h = u32::from(info.height);

    let rgb = match pixels.len() {
        n if n == (w as usize) * (h as usize) * 3 => pixels,
        n if n == (w as usize) * (h as usize) => {
            let mut out = Vec::with_capacity(n * 3);
            for y in pixels {
                out.extend_from_slice(&[y, y, y]);
            }
            out
        }
        other => {
            return Err(AlbaError::Decode(format!(
                "解码后像素字节数异常：{other}（期望 {}×{}×3）",
                w, h
            )));
        }
    };

    let long_edge = w.max(h);
    if max_long_edge == 0 || long_edge <= max_long_edge {
        return Ok(RgbFrame {
            width: w,
            height: h,
            rgb,
        });
    }

    let scale = max_long_edge as f64 / long_edge as f64;
    let dst_w = ((w as f64 * scale).round() as u32).max(1);
    let dst_h = ((h as f64 * scale).round() as u32).max(1);

    resize_rgb(
        &RgbFrame {
            width: w,
            height: h,
            rgb,
        },
        dst_w,
        dst_h,
    )
}

/// 使用 `fast_image_resize` 对交错 RGB8 图像做 SIMD 缩放。
pub fn resize_rgb(frame: &RgbFrame, dst_w: u32, dst_h: u32) -> Result<RgbFrame> {
    let src_image = ImageRef::new(frame.width, frame.height, &frame.rgb, fir::PixelType::U8x3)
        .map_err(|e| AlbaError::Render(format!("构建源图像失败：{e}")))?;

    let mut dst_image = Image::new(dst_w, dst_h, fir::PixelType::U8x3);
    let mut resizer = fir::Resizer::new();
    let options = fir::ResizeOptions::new()
        .resize_alg(fir::ResizeAlg::Convolution(fir::FilterType::Bilinear));
    resizer
        .resize(&src_image, &mut dst_image, Some(&options))
        .map_err(|e| AlbaError::Render(format!("fast_image_resize 缩放失败：{e}")))?;

    Ok(RgbFrame {
        width: dst_w,
        height: dst_h,
        rgb: dst_image.into_vec(),
    })
}
