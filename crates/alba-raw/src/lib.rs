//! FlashRaw 的只读适配层，所有像素与坐标都保持传感器原方向。
mod opcode;
use alba_model::{
    AlbaError, EmbeddedPreview, RawDecoder, RawInfo, Result, SensorFrame, SensorLayout,
};
use flashraw::{
    ColorMatrix, DecodeOptions, FlashRaw, OutputFormat, PreviewEncoding, PreviewInfo, RawFormat,
    low_level::core::image::PixelData,
};
mod ranges;
pub use opcode::*;
use rayon::prelude::*;
use serde_json::json;
use std::{fs::File, path::Path};

/// 无状态，允许目录扫描和显影共用。
#[derive(Default, Debug, Clone, Copy)]
pub struct FlashRawDecoder;

fn open<T>(path: &Path, f: impl FnOnce(&FlashRaw<'_>) -> Result<T>) -> Result<T> {
    let bytes = std::fs::read(path).map_err(|e| AlbaError::io(path, e))?;
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("nef"))
    {
        use flashraw::low_level::core::tiff::{Tiff, tags};
        // 某些 Nikon 压缩解码器在短读时会补零，先核对 TIFF 声明的载荷边界。
        let tiff =
            Tiff::parse(&bytes).map_err(|e| AlbaError::Decode(format!("NEF 目录解码失败：{e}")))?;
        for ifd in tiff.all_ifds() {
            if let (Some(offsets), Some(counts)) = (
                ifd.get(tags::STRIP_OFFSETS),
                ifd.get(tags::STRIP_BYTE_COUNTS),
            ) {
                let (offsets, counts) = (offsets.u32s(), counts.u32s());
                if offsets.len() != counts.len()
                    || offsets
                        .iter()
                        .zip(counts)
                        .any(|(&start, n)| u64::from(start) + u64::from(n) > bytes.len() as u64)
                {
                    return Err(AlbaError::Decode(
                        "NEF 文件已截断，像素条带超出文件长度".into(),
                    ));
                }
            }
        }
    }
    let raw = FlashRaw::open(bytes).map_err(decode_error)?;
    f(&raw)
}
fn decode_error(e: flashraw::Error) -> AlbaError {
    AlbaError::Decode(e.to_string())
}
fn jpeg<'a>(raw: &'a FlashRaw<'_>) -> Option<&'a PreviewInfo> {
    raw.previews()
        .iter()
        .filter(|p| p.encoding == PreviewEncoding::Jpeg)
        .max_by_key(|p| (p.width as u64 * p.height as u64, p.length))
}
fn matrix(m: &ColorMatrix) -> Option<[f32; 9]> {
    m.values.as_slice().try_into().ok()
}

fn describe(raw: &FlashRaw<'_>) -> Result<RawInfo> {
    let m = raw.metadata();
    let f = raw.frame_info();
    let (layout, black_level) = if let Some(c) = f.cfa {
        (
            SensorLayout::Cfa {
                width: c.width() as u8,
                height: c.height() as u8,
                colors: c.colors().into_iter().map(|x| x as u8).collect(),
            },
            std::array::from_fn(|i| f.black_level.at(i % 2, i / 2, 0)),
        )
    } else {
        (
            SensorLayout::Linear {
                channels: f.cpp as u8,
            },
            std::array::from_fn(|i| f.black_level.at(0, 0, i)),
        )
    };
    let a = f.active_area;
    let c = f.crop;
    let cm = &f.color_matrices;
    let e = &m.exposure;
    let neutral = m
        .dng
        .as_ref()
        .and_then(|d| d.as_shot_neutral.as_ref())
        .and_then(|v| Some([*v.first()? as f32, *v.get(1)? as f32, *v.get(2)? as f32]))
        .or_else(|| {
            f.white_balance
                .as_ref()
                .map(|w| std::array::from_fn(|i| w.coeffs[i].recip()))
        });
    let mut info = RawInfo {
        make: m.make.clone(),
        model: m.model.clone(),
        lens: m.lens.model.clone(),
        width: f.width,
        height: f.height,
        active_area: Some([a.y, a.x, a.bottom(), a.right()]),
        bits_per_sample: f.bits_per_sample,
        layout,
        black_level,
        white_level: std::array::from_fn(|i| f.white_level.at(i) as f32),
        as_shot_neutral: neutral,
        color_matrix_1: cm.color.first().and_then(matrix),
        color_matrix_2: cm.color.get(1).and_then(matrix),
        forward_matrix_1: cm.forward.first().and_then(matrix),
        forward_matrix_2: cm.forward.get(1).and_then(matrix),
        calibration_illuminant_1: cm.color.first().map(|x| x.illuminant.0),
        calibration_illuminant_2: cm.color.get(1).map(|x| x.illuminant.0),
        orientation: f.orientation.exif() as u8,
        iso: e.iso.map(|x| x as f32),
        exposure_time_s: e.exposure_time.map(|x| x as f32),
        f_number: e.f_number,
        focal_length_mm: e.focal_length,
        capture_time: m.capture_time.clone(),
        ..Default::default()
    };
    info.extra.insert(
        "default_crop_xywh".into(),
        json!([c.x, c.y, c.width, c.height]),
    );
    if let Ok(tiff) = flashraw::low_level::core::tiff::Tiff::parse(raw.bytes()) {
        let tag = |id| {
            tiff.find_entry(id)
                .map(|e| e.string().trim_matches(['\0', ' ']).to_owned())
                .filter(|s| !s.is_empty())
        };
        if let Some(model) = tag(42036) {
            info.lens = Some(model);
        }
        if let Some(dt) = tag(36867) {
            info.capture_time = Some(dt);
        }
        if let Some(offset) = tag(36881) {
            info.extra
                .insert("offset_time_original".into(), json!(offset));
        }
        if let Some(time) = &mut info.capture_time
            && time.len() >= 19
            && !time.contains('.')
            && let Some(digits) = tag(37521)
            && digits.bytes().all(|b| b.is_ascii_digit())
        {
            time.insert_str(19, &format!(".{digits}"));
        }
    }
    if let Some(dng) = &m.dng {
        if let Some(ev) = dng.baseline_exposure {
            info.extra.insert("baseline_exposure_ev".into(), json!(ev));
        }
        if let Some(ev) = dng.profile.baseline_exposure_offset {
            info.extra
                .insert("dcp_baseline_exposure_ev".into(), json!(ev));
        }
    }
    if let Some(p) = jpeg(raw) {
        info.extra.insert("preview_offset".into(), json!(p.offset));
        info.extra.insert("preview_length".into(), json!(p.length));
    }
    if let Some(o) = &f.opcodes
        && !o.lists[2].is_empty()
    {
        let ops = parse_opcode_list3(&o.lists[2])?;
        info.has_warp_rectilinear = ops
            .iter()
            .any(|op| matches!(op.operation, Operation::WarpRectilinear { .. }));
        info.extra
            .insert("opcode_list3".into(), serde_json::to_value(ops)?);
    }
    Ok(info)
}

/// 按存储顺序读出操作参数，缺失列表视为空。
pub fn opcode_list3(info: &RawInfo) -> Result<Vec<Opcode>> {
    match info.extra.get("opcode_list3") {
        Some(v) => Ok(serde_json::from_value(v.clone())?),
        None => Ok(vec![]),
    }
}

/// 首个进入高光掩码的整数码值，旧元数据沿用白电平。
pub fn highlight_mask_threshold(info: &RawInfo) -> u16 {
    info.extra
        .get("highlight_mask_threshold")
        .and_then(|v| v.as_u64())
        .map_or(info.white_level[0] as u16, |v| v as u16)
}

// 每个分片只累计最高 10% 与左侧 64 桶，避免全幅二次拷贝。
fn peak(data: &[u16], bits: u8) -> Option<u16> {
    let limit = (1usize << bits.min(16)) - 1;
    let low = (limit * 9 / 10).checked_sub(64)?;
    let mut hist = vec![0u32; limit - low + 1];
    let parts: Vec<_> = data
        .par_chunks(1 << 20)
        .map(|part| {
            let mut bins = vec![0u32; hist.len()];
            let add = |x: u16, bins: &mut [u32]| {
                let i = (x as usize).wrapping_sub(low);
                if i < bins.len() {
                    bins[i] += 1
                }
            };
            let (blocks, tail) = part.as_chunks::<32>();
            for block in blocks {
                if block.iter().copied().max().expect("固定长度块") >= low as u16 {
                    for &x in block {
                        add(x, &mut bins)
                    }
                }
            }
            for &x in tail {
                add(x, &mut bins)
            }
            bins
        })
        .collect();
    for part in parts {
        for (x, y) in hist.iter_mut().zip(part) {
            *x += y
        }
    }
    let floor = 64.max(data.len().div_ceil(1_000_000) as u32);
    let mut above = 0;
    for k in (64..hist.len()).rev() {
        let count = hist[k];
        if count >= floor && above <= count / 20 && hist[k - 64..k].iter().all(|&n| n <= count / 8)
        {
            return Some((k + low) as u16);
        }
        above += count;
    }
    None
}

impl FlashRawDecoder {
    /// 提取未经改写的 51022 标签，供 alba_color::geometry::parse 等字节接口使用。
    pub fn opcode_list3_bytes(&self, path: &Path) -> Result<Option<Vec<u8>>> {
        ranges::inspect(path, |raw, _| {
            Ok(raw
                .frame_info()
                .opcodes
                .as_ref()
                .map(|o| &o.lists[2])
                .filter(|v| !v.is_empty())
                .cloned())
        })
    }

    /// 取最大内嵌 JPEG，不启动 CFA 解码。
    pub fn extract_preview(&self, path: &Path) -> Result<Option<EmbeddedPreview>> {
        ranges::inspect(path, |raw, file| {
            jpeg(raw)
                .map(|p| {
                    Ok(EmbeddedPreview {
                        width: p.width,
                        height: p.height,
                        jpeg: ranges::preview(file, path, p)?,
                    })
                })
                .transpose()
        })
    }
}
impl RawDecoder for FlashRawDecoder {
    fn name(&self) -> &str {
        "flashraw 0.7.0"
    }
    fn probe(&self, path: &Path) -> Result<RawInfo> {
        ranges::inspect(path, |raw, _| describe(raw))
    }
    fn embedded_preview(&self, path: &Path) -> Result<Option<EmbeddedPreview>> {
        self.extract_preview(path)
    }
    fn decode(&self, path: &Path) -> Result<SensorFrame> {
        open(path, |raw| {
            let mut info = describe(raw)?;
            let image = raw
                .decode_raw_image(&DecodeOptions::new(OutputFormat::RawU16))
                .map_err(decode_error)?;
            let PixelData::U16(data) = image.data else {
                return Err(AlbaError::Unsupported("RAW 像素非 u16".into()));
            };
            if data.len() != info.width as usize * info.height as usize
                || data.iter().all(|&v| v == 0)
            {
                return Err(AlbaError::Decode(
                    "RAW 像素数据不完整或全零，文件可能已截断".into(),
                ));
            }
            let p = peak(&data, info.bits_per_sample);
            let m = raw.metadata();
            if let Some(v) = p
                && m.format != Some(RawFormat::Dng)
                && m.dng_version.is_none()
                && m.model != "NIKON Z 7_2"
            {
                info.white_level = [v as f32; 4];
            }
            let white = info.white_level[0] as u16;
            let threshold = p.map_or(white, |v| {
                white.min((u32::from(v) * 995).div_ceil(1000) as u16)
            });
            info.extra.insert("saturation_peak".into(), json!(p));
            info.extra
                .insert("highlight_mask_threshold".into(), json!(threshold));
            Ok(SensorFrame { info, data })
        })
    }
}

#[test]
fn distinguish_peak_from_shoulder_and_hot_pixels() {
    let mut samples = vec![16000; 80];
    samples.push(16383);
    assert_eq!(peak(&samples, 14), Some(16000));
    samples.extend([15998; 11]);
    assert_eq!(peak(&samples, 14), None);
    assert_eq!(peak(&[65535; 63], 16), None);
}
