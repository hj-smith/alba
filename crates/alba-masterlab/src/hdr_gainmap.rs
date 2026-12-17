//! Ultra HDR 增益图 JPEG（Adobe hdrgm XMP + ISO 21496-1 + CIPA MPF 双图封装）与印刷软打样。
//!
//! 文件布局（与 Android Ultra HDR v1 / libultrahdr 相同）：
//! ```text
//! 主图 SOI [APP0] APP1(XMP: Container 目录 + hdrgm:Version) APP2(ISO 21496-1 版本) APP2(MPF) … EOI
//! 增益图 SOI [APP0] APP1(XMP: hdrgm 参数) APP2(ISO 21496-1 参数) … EOI
//! ```
//! 不认识增益图的解码器只读到第一幅 JPEG，即完整的 SDR 主图。

use alba_color::matrix;
use alba_model::{AlbaError, ColorDomain, Extra, ImageF32, Result};
use glam::{Mat3, Vec3};
use image::ExtendedColorType as ColorType;
use image::codecs::jpeg::JpegEncoder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::util::{
    OkLab, Y709, Y2020, check_len, expect_linear, px, rec2020_to_p3, srgb_decode, srgb_encode,
};

const XMP_NS: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const ISO_NS: &[u8] = b"urn:iso:std:iso:ts:21496:-1\0";
const ISO_DENOM: u32 = 1_000_000;

/// Ultra HDR 编码参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UltraHdrConfig {
    /// SDR 主图 JPEG 质量 1…100
    pub base_quality: u8,
    /// 增益图 JPEG 质量 1…100
    pub gainmap_quality: u8,
    /// 增益图下采样倍数（1 = 全分辨率）
    pub gainmap_scale: u32,
    /// 增益图编码伽马
    pub gamma: f32,
    pub offset_sdr: f32,
    pub offset_hdr: f32,
    /// 指定最小内容增益（线性倍数）；空 = 取数据实际值
    pub min_content_boost: Option<f32>,
    /// 指定最大内容增益（线性倍数）；空 = 取数据实际值
    pub max_content_boost: Option<f32>,
    /// 同时写 ISO 21496-1 二进制元数据
    pub write_iso21496: bool,
    /// HDR 头部空间（相对 SDR 白的倍数，取 2.0…4.0）：
    /// 中间调以下不动，高光按对数平滑展开，使画面最亮的 0.1% 落在这个倍数上。
    /// 空 = 原样使用输入的场景线性值（输入 >1 的部分就是 HDR 余量）
    pub hdr_headroom: Option<f32>,
    /// 主图嵌入 sRGB ICC（APP2 ICC_PROFILE）
    pub embed_srgb_icc: bool,
    /// 主图 EXIF（TIFF 结构，可带或不带 `Exif\0\0` 头），如 little_exif `Metadata::encode()` 的输出
    #[serde(skip)]
    pub exif_tiff: Option<Vec<u8>>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for UltraHdrConfig {
    fn default() -> Self {
        Self {
            base_quality: 95,
            gainmap_quality: 95,
            gainmap_scale: 1,
            gamma: 1.0,
            offset_sdr: 1.0 / 64.0,
            offset_hdr: 1.0 / 64.0,
            min_content_boost: None,
            max_content_boost: None,
            write_iso21496: true,
            hdr_headroom: Some(3.0),
            embed_srgb_icc: true,
            exif_tiff: None,
            extra: Extra::new(),
        }
    }
}

/// 增益图元数据（log2 口径，与 hdrgm XMP 相同）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GainMapMetadata {
    pub version: String,
    pub gain_map_min_log2: f32,
    pub gain_map_max_log2: f32,
    pub gamma: f32,
    pub offset_sdr: f32,
    pub offset_hdr: f32,
    pub hdr_capacity_min_log2: f32,
    pub hdr_capacity_max_log2: f32,
    pub base_rendition_is_hdr: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for GainMapMetadata {
    fn default() -> Self {
        Self {
            version: "1.0".into(),
            gain_map_min_log2: 0.0,
            gain_map_max_log2: 0.0,
            gamma: 1.0,
            offset_sdr: 1.0 / 64.0,
            offset_hdr: 1.0 / 64.0,
            hdr_capacity_min_log2: 0.0,
            hdr_capacity_max_log2: 0.0,
            base_rendition_is_hdr: false,
            extra: Extra::new(),
        }
    }
}

/// 编码结果。
#[derive(Debug, Clone, PartialEq)]
pub struct UltraHdrOutput {
    /// 完整 Ultra HDR JPEG 字节
    pub jpeg: Vec<u8>,
    pub metadata: GainMapMetadata,
    /// 主图（含插入的 APP 段）字节数；增益图紧随其后
    pub primary_len: usize,
    pub gainmap_len: usize,
    pub gainmap_width: u32,
    pub gainmap_height: u32,
    /// 输入 HDR 的峰值亮度（线性，SDR 白 = 1）
    pub peak_hdr_luminance: f32,
}

/// 逆向解码重建结果。
#[derive(Debug, Clone, PartialEq)]
pub struct ReconstructedHdr {
    /// SDR 主图（线性 Rec.2020）
    pub sdr: ImageF32,
    /// 重建 HDR（线性 Rec.2020，SDR 白 = 1）
    pub hdr: ImageF32,
    /// 来自 hdrgm XMP 的元数据
    pub metadata: GainMapMetadata,
    /// 来自 ISO 21496-1 二进制段的元数据（若有）
    pub iso_metadata: Option<GainMapMetadata>,
    /// 按显示余量计算的增益权重 0…1
    pub weight: f32,
    pub gainmap_width: u32,
    pub gainmap_height: u32,
    pub peak_hdr_luminance: f32,
}

fn jpeg_err(e: impl std::fmt::Display) -> AlbaError {
    AlbaError::Render(format!("JPEG 编码失败：{e}"))
}

fn encode_jpeg(
    data: &[u8],
    w: u32,
    h: u32,
    color: ColorType,
    q: u8,
    icc: Option<Vec<u8>>,
    exif: Option<Vec<u8>>,
) -> Result<Vec<u8>> {
    use image::ImageEncoder;
    if w > u16::MAX as u32 || h > u16::MAX as u32 {
        return Err(AlbaError::Unsupported(format!(
            "JPEG 尺寸 {w}×{h} 超过 65535"
        )));
    }
    let mut out = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut out, q.clamp(1, 100));
    if let Some(icc) = icc {
        enc.set_icc_profile(icc).map_err(jpeg_err)?;
    }
    if let Some(exif) = exif {
        enc.set_exif_metadata(exif).map_err(jpeg_err)?;
    }
    enc.encode(data, w, h, color).map_err(jpeg_err)?;
    Ok(out)
}

fn app_segment(marker: u8, parts: &[&[u8]]) -> Result<Vec<u8>> {
    let len: usize = parts.iter().map(|p| p.len()).sum::<usize>() + 2;
    if len > u16::MAX as usize {
        return Err(AlbaError::Render(format!(
            "APP{} 段 {len} 字节超过 65535",
            marker - 0xE0
        )));
    }
    let mut s = vec![0xFF, marker, (len >> 8) as u8, len as u8];
    for p in parts {
        s.extend_from_slice(p);
    }
    Ok(s)
}

/// SOI 及紧随其后的 JFIF APP0 / Exif APP1 / ICC APP2 之后的插入位置。
fn insert_pos(jpeg: &[u8]) -> Result<usize> {
    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return Err(AlbaError::Decode("不是 JPEG（缺 SOI）".into()));
    }
    let mut p = 2;
    while p + 4 <= jpeg.len() && jpeg[p] == 0xFF {
        let len = u16::from_be_bytes([jpeg[p + 2], jpeg[p + 3]]) as usize;
        let body = &jpeg[p + 4..(p + 2 + len).min(jpeg.len())];
        let keep = match jpeg[p + 1] {
            0xE0 => true,
            0xE1 => body.starts_with(b"Exif\0\0"),
            0xE2 => body.starts_with(b"ICC_PROFILE\0"),
            _ => false,
        };
        if !keep {
            break;
        }
        p += 2 + len;
    }
    Ok(p)
}

/// HDR 头部空间展开：亮度 ≤ 膝点 0.5 不动；以上在 log 域按幂 p 展开，使参考高光 r 落到 headroom。
fn expand_headroom(img: &ImageF32, headroom: f32) -> ImageF32 {
    let head = headroom.clamp(2.0, 4.0);
    let knee = 0.5f32;
    let mut lums: Vec<f32> = img
        .data
        .par_chunks_exact(3)
        .map(|c| Y2020.dot(Vec3::new(c[0], c[1], c[2])))
        .collect();
    let n = lums.len();
    let k = ((n as f32 * 0.999) as usize).min(n - 1);
    lums.select_nth_unstable_by(k, f32::total_cmp);
    let r = lums[k].max(1.0);
    let pw = (head / knee).ln() / (r / knee).ln();
    let mut out = img.clone();
    out.data.par_chunks_exact_mut(3).for_each(|c| {
        let y = Y2020.dot(Vec3::new(c[0], c[1], c[2]));
        if y > knee {
            let g = (y / knee).powf(pw) * knee / y;
            c.iter_mut().for_each(|v| *v *= g);
        }
    });
    out
}

fn primary_xmp(gainmap_len: usize) -> String {
    format!(
        r#"<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Alba MasterLab">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about="" xmlns:Container="http://ns.google.com/photos/1.0/container/" xmlns:Item="http://ns.google.com/photos/1.0/container/item/" xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0">
      <Container:Directory>
        <rdf:Seq>
          <rdf:li rdf:parseType="Resource">
            <Container:Item Item:Semantic="Primary" Item:Mime="image/jpeg"/>
          </rdf:li>
          <rdf:li rdf:parseType="Resource">
            <Container:Item Item:Semantic="GainMap" Item:Mime="image/jpeg" Item:Length="{gainmap_len}"/>
          </rdf:li>
        </rdf:Seq>
      </Container:Directory>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>"#
    )
}

fn gainmap_xmp(m: &GainMapMetadata) -> String {
    format!(
        r#"<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Alba MasterLab">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about="" xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="{}" hdrgm:GainMapMin="{:.6}" hdrgm:GainMapMax="{:.6}" hdrgm:Gamma="{:.6}" hdrgm:OffsetSDR="{:.6}" hdrgm:OffsetHDR="{:.6}" hdrgm:HDRCapacityMin="{:.6}" hdrgm:HDRCapacityMax="{:.6}" hdrgm:BaseRenditionIsHDR="{}"/>
  </rdf:RDF>
</x:xmpmeta>"#,
        m.version,
        m.gain_map_min_log2,
        m.gain_map_max_log2,
        m.gamma,
        m.offset_sdr,
        m.offset_hdr,
        m.hdr_capacity_min_log2,
        m.hdr_capacity_max_log2,
        if m.base_rendition_is_hdr {
            "True"
        } else {
            "False"
        }
    )
}

fn frac_i(v: f32) -> [u8; 4] {
    ((v as f64 * ISO_DENOM as f64).round() as i32).to_be_bytes()
}

fn frac_u(v: f32) -> [u8; 4] {
    ((v.max(0.0) as f64 * ISO_DENOM as f64).round() as u32).to_be_bytes()
}

/// ISO 21496-1 增益图元数据（单通道、公共分母、用基础图色彩空间）。
fn iso_payload(m: &GainMapMetadata) -> Vec<u8> {
    let mut b = vec![0, 0, 0, 0];
    b.push(0x40 | 0x08);
    b.extend_from_slice(&ISO_DENOM.to_be_bytes());
    b.extend_from_slice(&frac_u(m.hdr_capacity_min_log2));
    b.extend_from_slice(&frac_u(m.hdr_capacity_max_log2));
    b.extend_from_slice(&frac_i(m.gain_map_min_log2));
    b.extend_from_slice(&frac_i(m.gain_map_max_log2));
    b.extend_from_slice(&frac_u(m.gamma));
    b.extend_from_slice(&frac_i(m.offset_sdr));
    b.extend_from_slice(&frac_i(m.offset_hdr));
    b
}

fn parse_iso(p: &[u8]) -> Option<GainMapMetadata> {
    let be32 = |o: usize| p.get(o..o + 4).map(|s| [s[0], s[1], s[2], s[3]]);
    let flags = *p.get(4)?;
    if flags & 0x08 == 0 || flags & 0x80 != 0 {
        return None;
    }
    let d = u32::from_be_bytes(be32(5)?) as f32;
    let u = |o: usize| be32(o).map(|s| u32::from_be_bytes(s) as f32 / d);
    let i = |o: usize| be32(o).map(|s| i32::from_be_bytes(s) as f32 / d);
    Some(GainMapMetadata {
        hdr_capacity_min_log2: u(9)?,
        hdr_capacity_max_log2: u(13)?,
        gain_map_min_log2: i(17)?,
        gain_map_max_log2: i(21)?,
        gamma: u(25)?,
        offset_sdr: i(29)?,
        offset_hdr: i(33)?,
        base_rendition_is_hdr: flags & 0x04 != 0,
        ..Default::default()
    })
}

/// CIPA DC-007 MPF 段负载（大端 TIFF，2 幅：主图 + 增益图）。
fn mpf_payload(primary_len: u32, gainmap_len: u32, gainmap_offset: u32) -> Vec<u8> {
    let mut b = Vec::with_capacity(86);
    b.extend_from_slice(b"MPF\0");
    b.extend_from_slice(b"MM\0\x2A");
    b.extend_from_slice(&8u32.to_be_bytes());
    b.extend_from_slice(&3u16.to_be_bytes());
    // MPFVersion
    b.extend_from_slice(&0xB000u16.to_be_bytes());
    b.extend_from_slice(&7u16.to_be_bytes());
    b.extend_from_slice(&4u32.to_be_bytes());
    b.extend_from_slice(b"0100");
    // NumberOfImages
    b.extend_from_slice(&0xB001u16.to_be_bytes());
    b.extend_from_slice(&4u16.to_be_bytes());
    b.extend_from_slice(&1u32.to_be_bytes());
    b.extend_from_slice(&2u32.to_be_bytes());
    // MPEntry：偏移相对 TIFF 头
    b.extend_from_slice(&0xB002u16.to_be_bytes());
    b.extend_from_slice(&7u16.to_be_bytes());
    b.extend_from_slice(&32u32.to_be_bytes());
    b.extend_from_slice(&50u32.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes());
    // 主图：JPEG 格式 + 基线 MP 主图类型
    b.extend_from_slice(&0x0003_0000u32.to_be_bytes());
    b.extend_from_slice(&primary_len.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&[0, 0, 0, 0]);
    // 增益图
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&gainmap_len.to_be_bytes());
    b.extend_from_slice(&gainmap_offset.to_be_bytes());
    b.extend_from_slice(&[0, 0, 0, 0]);
    b
}

/// 由场景线性 Rec.2020 HDR 与 sRGB 8 位 SDR 主图生成 Ultra HDR JPEG。
///
/// HDR 以 SDR 白 = 1.0 计；增益 = log2((Y_hdr + offset_hdr)/(Y_sdr + offset_sdr))，亮度单通道。
pub fn encode_ultra_hdr_jpeg(
    linear_rec2020: &ImageF32,
    sdr_srgb_rgb8: &[u8],
    cfg: &UltraHdrConfig,
) -> Result<UltraHdrOutput> {
    expect_linear(linear_rec2020, "Ultra HDR 编码")?;
    let expanded = cfg
        .hdr_headroom
        .map(|hr| expand_headroom(linear_rec2020, hr));
    let linear_rec2020 = expanded.as_ref().unwrap_or(linear_rec2020);
    let (w, h) = (
        linear_rec2020.width as usize,
        linear_rec2020.height as usize,
    );
    if sdr_srgb_rgb8.len() != w * h * 3 {
        return Err(AlbaError::Decode(format!(
            "SDR 主图 {} 字节，HDR 为 {w}×{h}（应为 {} 字节）",
            sdr_srgb_rgb8.len(),
            w * h * 3
        )));
    }
    let lut: Vec<f32> = (0..256).map(|v| srgb_decode(v as f32 / 255.0)).collect();
    let log_gain: Vec<f32> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let yh = Y2020.dot(px(&linear_rec2020.data, i)).max(0.0);
            let s = &sdr_srgb_rgb8[i * 3..i * 3 + 3];
            let ys = Y709.dot(Vec3::new(
                lut[s[0] as usize],
                lut[s[1] as usize],
                lut[s[2] as usize],
            ));
            ((yh + cfg.offset_hdr) / (ys + cfg.offset_sdr)).log2()
        })
        .collect();
    let s = cfg.gainmap_scale.max(1) as usize;
    let (gw, gh) = (w.div_ceil(s), h.div_ceil(s));
    let gm_log: Vec<f32> = (0..gw * gh)
        .into_par_iter()
        .map(|k| {
            let (gx, gy) = (k % gw, k / gw);
            let (x1, y1) = (((gx + 1) * s).min(w), ((gy + 1) * s).min(h));
            let mut acc = 0.0f64;
            for y in gy * s..y1 {
                for x in gx * s..x1 {
                    acc += log_gain[y * w + x] as f64;
                }
            }
            (acc / ((x1 - gx * s) * (y1 - gy * s)) as f64) as f32
        })
        .collect();
    let data_min = gm_log.iter().copied().fold(f32::INFINITY, f32::min);
    let data_max = gm_log.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lo = cfg
        .min_content_boost
        .map_or(data_min, |b| b.max(1e-6).log2());
    let mut hi = cfg
        .max_content_boost
        .map_or(data_max, |b| b.max(1e-6).log2());
    if hi - lo < 1e-3 {
        hi = lo + 1e-3;
    }
    let gamma = cfg.gamma.max(1e-3);
    let gm8: Vec<u8> = gm_log
        .par_iter()
        .map(|&g| {
            let r = ((g - lo) / (hi - lo)).clamp(0.0, 1.0).powf(gamma);
            (r * 255.0).round() as u8
        })
        .collect();
    let meta = GainMapMetadata {
        gain_map_min_log2: lo,
        gain_map_max_log2: hi,
        gamma,
        offset_sdr: cfg.offset_sdr,
        offset_hdr: cfg.offset_hdr,
        hdr_capacity_min_log2: 0.0,
        hdr_capacity_max_log2: hi.max(1e-3),
        ..Default::default()
    };
    // 增益图 JPEG
    let gm_raw = encode_jpeg(
        &gm8,
        gw as u32,
        gh as u32,
        ColorType::L8,
        cfg.gainmap_quality,
        None,
        None,
    )?;
    let gp = insert_pos(&gm_raw)?;
    let mut gm_segs = app_segment(0xE1, &[XMP_NS, gainmap_xmp(&meta).as_bytes()])?;
    if cfg.write_iso21496 {
        gm_segs.extend(app_segment(0xE2, &[ISO_NS, &iso_payload(&meta)])?);
    }
    let mut gainmap = Vec::with_capacity(gm_raw.len() + gm_segs.len());
    gainmap.extend_from_slice(&gm_raw[..gp]);
    gainmap.extend_from_slice(&gm_segs);
    gainmap.extend_from_slice(&gm_raw[gp..]);
    // 主图 JPEG
    let base = encode_jpeg(
        sdr_srgb_rgb8,
        w as u32,
        h as u32,
        ColorType::Rgb8,
        cfg.base_quality,
        cfg.embed_srgb_icc
            .then(|| alba_color::icc::profile(alba_model::ColorDomain::Srgb))
            .transpose()?
            .map(|p| p.encode().map_err(|e| AlbaError::Render(e.to_string())))
            .transpose()?,
        cfg.exif_tiff
            .as_ref()
            .map(|e| e.strip_prefix(b"Exif\0\0".as_slice()).unwrap_or(e).to_vec()),
    )?;
    let bp = insert_pos(&base)?;
    let mut segs = app_segment(0xE1, &[XMP_NS, primary_xmp(gainmap.len()).as_bytes()])?;
    if cfg.write_iso21496 {
        segs.extend(app_segment(0xE2, &[ISO_NS, &[0, 0, 0, 0]])?);
    }
    let mpf_start = bp + segs.len();
    let mpf_len = 4 + 86;
    let primary_len = base.len() + segs.len() + mpf_len;
    let tiff_pos = mpf_start + 8;
    let mpf = app_segment(
        0xE2,
        &[&mpf_payload(
            primary_len as u32,
            gainmap.len() as u32,
            (primary_len - tiff_pos) as u32,
        )[..]],
    )?;
    debug_assert_eq!(mpf.len(), mpf_len);
    let mut jpeg = Vec::with_capacity(primary_len + gainmap.len());
    jpeg.extend_from_slice(&base[..bp]);
    jpeg.extend_from_slice(&segs);
    jpeg.extend_from_slice(&mpf);
    jpeg.extend_from_slice(&base[bp..]);
    jpeg.extend_from_slice(&gainmap);
    let peak = (0..w * h)
        .into_par_iter()
        .map(|i| Y2020.dot(px(&linear_rec2020.data, i)))
        .reduce(|| 0.0, f32::max);
    Ok(UltraHdrOutput {
        primary_len,
        gainmap_len: gainmap.len(),
        jpeg,
        metadata: meta,
        gainmap_width: gw as u32,
        gainmap_height: gh as u32,
        peak_hdr_luminance: peak,
    })
}

/// 由线性 Rec.2020 生成 sRGB 8 位 SDR 主图：转 sRGB 原色、色度保持地把 >1 压回 1、sRGB 编码。
pub fn render_sdr_base(linear_rec2020: &ImageF32) -> Result<Vec<u8>> {
    expect_linear(linear_rec2020, "SDR 主图")?;
    let m = matrix::srgb();
    Ok(linear_rec2020
        .data
        .par_chunks(3)
        .flat_map_iter(|c| {
            let v = if c[0] == c[1] && c[1] == c[2] {
                Vec3::splat(c[0].max(0.))
            } else {
                (m * Vec3::new(c[0], c[1], c[2])).max(Vec3::ZERO)
            };
            let peak = v.max_element();
            let v = if peak > 1.0 { v / peak } else { v };
            v.to_array()
                .map(|x| (srgb_encode(x) * 255.0).round().clamp(0.0, 255.0) as u8)
        })
        .collect())
}

/// 遍历 JPEG 头部 APP 段（到 SOS 为止）。
fn segments(jpeg: &[u8]) -> Vec<(u8, &[u8], usize)> {
    let mut out = Vec::new();
    let mut pos = 2;
    while pos + 4 <= jpeg.len() && jpeg[pos] == 0xFF {
        let m = jpeg[pos + 1];
        if m == 0xDA || m == 0xD9 {
            break;
        }
        if (0xD0..=0xD7).contains(&m) || m == 0x01 || m == 0xFF {
            pos += if m == 0xFF { 1 } else { 2 };
            continue;
        }
        let len = u16::from_be_bytes([jpeg[pos + 2], jpeg[pos + 3]]) as usize;
        let end = (pos + 2 + len).min(jpeg.len());
        out.push((m, &jpeg[pos + 4..end], pos));
        pos += 2 + len;
    }
    out
}

/// 从 MPF 段得到（主图范围，增益图范围）。
fn locate_mpf(jpeg: &[u8]) -> Result<(std::ops::Range<usize>, std::ops::Range<usize>)> {
    for (m, p, pos) in segments(jpeg) {
        if m != 0xE2 || !p.starts_with(b"MPF\0") {
            continue;
        }
        let t = &p[4..];
        let tiff_abs = pos + 8;
        let le = t.starts_with(b"II");
        let r16 = |o: usize| -> Option<u32> {
            let s = t.get(o..o + 2)?;
            Some(if le {
                u16::from_le_bytes([s[0], s[1]])
            } else {
                u16::from_be_bytes([s[0], s[1]])
            } as u32)
        };
        let r32 = |o: usize| -> Option<u32> {
            let s = t.get(o..o + 4)?;
            Some(if le {
                u32::from_le_bytes([s[0], s[1], s[2], s[3]])
            } else {
                u32::from_be_bytes([s[0], s[1], s[2], s[3]])
            })
        };
        let bad = || AlbaError::Decode("MPF 段损坏".into());
        let ifd = r32(4).ok_or_else(bad)? as usize;
        let n = r16(ifd).ok_or_else(bad)? as usize;
        for e in 0..n {
            let o = ifd + 2 + e * 12;
            if r16(o) != Some(0xB002) {
                continue;
            }
            let count = r32(o + 4).ok_or_else(bad)? as usize;
            let off = r32(o + 8).ok_or_else(bad)? as usize;
            if count < 32 {
                return Err(AlbaError::Decode("MPF 只登记了一幅图".into()));
            }
            let size0 = r32(off + 4).ok_or_else(bad)? as usize;
            let size1 = r32(off + 20).ok_or_else(bad)? as usize;
            let off1 = r32(off + 24).ok_or_else(bad)? as usize;
            let start = tiff_abs + off1;
            if start + size1 > jpeg.len() {
                return Err(AlbaError::Decode(format!(
                    "MPF 指向的增益图越界：{start}+{size1} > {}",
                    jpeg.len()
                )));
            }
            return Ok((0..size0.min(jpeg.len()), start..start + size1));
        }
    }
    Err(AlbaError::NotFound(
        "没有 MPF 段，不是 Ultra HDR JPEG".into(),
    ))
}

fn xmp_attr(xmp: &str, name: &str) -> Option<String> {
    let key = format!("{name}=\"");
    let i = xmp.find(&key)? + key.len();
    let j = xmp[i..].find('"')? + i;
    Some(xmp[i..j].to_string())
}

fn parse_gainmap_meta(gm: &[u8]) -> Result<(GainMapMetadata, Option<GainMapMetadata>)> {
    let mut xmp_meta = None;
    let mut iso = None;
    for (m, p, _) in segments(gm) {
        if m == 0xE1 && p.starts_with(XMP_NS) {
            let x = String::from_utf8_lossy(&p[XMP_NS.len()..]).into_owned();
            let f = |n: &str| xmp_attr(&x, n).and_then(|v| v.trim().parse::<f32>().ok());
            if let (Some(lo), Some(hi)) = (f("hdrgm:GainMapMin"), f("hdrgm:GainMapMax")) {
                xmp_meta = Some(GainMapMetadata {
                    version: xmp_attr(&x, "hdrgm:Version").unwrap_or_else(|| "1.0".into()),
                    gain_map_min_log2: lo,
                    gain_map_max_log2: hi,
                    gamma: f("hdrgm:Gamma").unwrap_or(1.0),
                    offset_sdr: f("hdrgm:OffsetSDR").unwrap_or(1.0 / 64.0),
                    offset_hdr: f("hdrgm:OffsetHDR").unwrap_or(1.0 / 64.0),
                    hdr_capacity_min_log2: f("hdrgm:HDRCapacityMin").unwrap_or(0.0),
                    hdr_capacity_max_log2: f("hdrgm:HDRCapacityMax").unwrap_or(hi),
                    base_rendition_is_hdr: xmp_attr(&x, "hdrgm:BaseRenditionIsHDR")
                        .is_some_and(|v| v.eq_ignore_ascii_case("true")),
                    extra: Extra::new(),
                });
            }
        }
        if m == 0xE2 && p.starts_with(ISO_NS) {
            iso = parse_iso(&p[ISO_NS.len()..]);
        }
    }
    match (xmp_meta, iso) {
        (Some(x), i) => Ok((x, i)),
        (None, Some(i)) => Ok((i.clone(), Some(i))),
        (None, None) => Err(AlbaError::NotFound(
            "增益图缺 hdrgm XMP 与 ISO 21496-1 元数据".into(),
        )),
    }
}

fn decode_jpeg(bytes: &[u8], cs: ColorSpace) -> Result<(Vec<u8>, usize, usize)> {
    let opts = DecoderOptions::default().jpeg_set_out_colorspace(cs);
    let mut d = zune_jpeg::JpegDecoder::new_with_options(bytes, opts);
    let px = d
        .decode()
        .map_err(|e| AlbaError::Decode(format!("JPEG 解码失败：{e:?}")))?;
    let (w, h) = d
        .dimensions()
        .ok_or_else(|| AlbaError::Decode("JPEG 无尺寸".into()))?;
    Ok((px, w, h))
}

/// 解析 Ultra HDR JPEG 并按显示余量 `display_boost`（线性倍数，如 8 = 3 档）重建 HDR。
pub fn decode_and_reconstruct_hdr(
    jpeg_bytes: &[u8],
    display_boost: f32,
) -> Result<ReconstructedHdr> {
    let (primary, gm_range) = locate_mpf(jpeg_bytes)?;
    let gm_bytes = &jpeg_bytes[gm_range];
    let (meta, iso) = parse_gainmap_meta(gm_bytes)?;
    let (sdr8, w, h) = decode_jpeg(&jpeg_bytes[primary], ColorSpace::RGB)?;
    let (gm8, gw, gh) = decode_jpeg(gm_bytes, ColorSpace::Luma)?;
    let cap = (meta.hdr_capacity_max_log2 - meta.hdr_capacity_min_log2).max(1e-6);
    let weight =
        ((display_boost.max(1.0).log2() - meta.hdr_capacity_min_log2) / cap).clamp(0.0, 1.0);
    let lut: Vec<f32> = (0..256).map(|v| srgb_decode(v as f32 / 255.0)).collect();
    let inv_gamma = 1.0 / meta.gamma.max(1e-3);
    let gm_log: Vec<f32> = gm8
        .iter()
        .map(|&v| {
            let r = (v as f32 / 255.0).powf(inv_gamma);
            meta.gain_map_min_log2 * (1.0 - r) + meta.gain_map_max_log2 * r
        })
        .collect();
    let to2020 = matrix::srgb().inverse();
    let mut sdr = ImageF32::new(w as u32, h as u32, ColorDomain::LinearRec2020);
    let mut hdr = ImageF32::new(w as u32, h as u32, ColorDomain::LinearRec2020);
    sdr.data
        .par_chunks_mut(w * 3)
        .zip(hdr.data.par_chunks_mut(w * 3))
        .enumerate()
        .for_each(|(y, (srow, hrow))| {
            let fy = ((y as f32 + 0.5) * gh as f32 / h as f32 - 0.5).clamp(0.0, (gh - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(gh - 1);
            let ty = fy - y0 as f32;
            for x in 0..w {
                let fx =
                    ((x as f32 + 0.5) * gw as f32 / w as f32 - 0.5).clamp(0.0, (gw - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(gw - 1);
                let tx = fx - x0 as f32;
                let g = |xx: usize, yy: usize| gm_log[yy * gw + xx];
                let top = g(x0, y0) + (g(x1, y0) - g(x0, y0)) * tx;
                let bot = g(x0, y1) + (g(x1, y1) - g(x0, y1)) * tx;
                let lg = top + (bot - top) * ty;
                let s = &sdr8[(y * w + x) * 3..(y * w + x) * 3 + 3];
                let lin = Vec3::new(lut[s[0] as usize], lut[s[1] as usize], lut[s[2] as usize]);
                let boost = 2f32.powf(lg * weight);
                let hv =
                    (lin + Vec3::splat(meta.offset_sdr)) * boost - Vec3::splat(meta.offset_hdr);
                srow[x * 3..x * 3 + 3].copy_from_slice(&(to2020 * lin).to_array());
                hrow[x * 3..x * 3 + 3].copy_from_slice(&(to2020 * hv).to_array());
            }
        });
    let peak = hdr
        .data
        .par_chunks(3)
        .map(|c| Y2020.dot(Vec3::new(c[0], c[1], c[2])))
        .reduce(|| 0.0, f32::max);
    Ok(ReconstructedHdr {
        sdr,
        hdr,
        metadata: meta,
        iso_metadata: iso,
        weight,
        gainmap_width: gw as u32,
        gainmap_height: gh as u32,
        peak_hdr_luminance: peak,
    })
}

// ───────────────────────────── 软打样 ─────────────────────────────

/// 印刷条件：可印色域按容器色域向白点收缩，纸白与纸黑模拟。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PrintCondition {
    pub name: String,
    /// 可印色度占 sRGB 容器的比例（0…1）
    pub gamut_scale: f32,
    /// 纸白（线性 sRGB 相对值）
    pub paper_white: [f32; 3],
    /// 纸黑亮度（线性；Dmax 1.9 ≈ 0.0126）
    pub paper_black_y: f32,
    /// 黑点补偿：把图像黑映射到纸黑而不是剪切
    pub black_point_compensation: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for PrintCondition {
    fn default() -> Self {
        Self {
            name: "铜版纸 FOGRA39 近似".into(),
            gamut_scale: 0.82,
            paper_white: [0.95, 0.94, 0.89],
            paper_black_y: 0.0126,
            black_point_compensation: true,
            extra: Extra::new(),
        }
    }
}

/// 软打样目标。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProofTarget {
    #[default]
    Srgb,
    DisplayP3,
    AdobeRgb,
    Print(PrintCondition),
}

/// 软打样引擎。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SoftProofEngine {
    pub target: ProofTarget,
    /// 超限判定容差（线性）
    pub tolerance: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for SoftProofEngine {
    fn default() -> Self {
        Self {
            target: ProofTarget::Srgb,
            tolerance: 1e-3,
            extra: Extra::new(),
        }
    }
}

/// 软打样结果。
#[derive(Debug, Clone, PartialEq)]
pub struct SoftProofResult {
    /// 模拟输出（线性 Rec.2020，可直接显示）
    pub proof: ImageF32,
    /// 超色域掩码：255 = 超出
    pub gamut_mask: Vec<u8>,
    pub out_of_gamut_pixels: usize,
    pub out_of_gamut_ratio: f32,
    /// 色域映射造成的最大 / 超限像素平均 OkLab 距离 ×100
    pub max_delta_e: f32,
    pub mean_delta_e_oog: f32,
    /// 无黑点补偿时被纸黑剪切的像素占比
    pub black_clipped_ratio: f32,
}

impl SoftProofEngine {
    pub fn new(target: ProofTarget) -> Self {
        Self {
            target,
            ..Default::default()
        }
    }

    fn container(&self) -> Mat3 {
        match &self.target {
            ProofTarget::Srgb | ProofTarget::Print(_) => matrix::srgb(),
            ProofTarget::DisplayP3 => rec2020_to_p3(),
            ProofTarget::AdobeRgb => matrix::adobe(),
        }
    }

    /// 输入为显示参考的线性 Rec.2020（白 = 1）。
    pub fn proof(&self, img: &ImageF32) -> Result<SoftProofResult> {
        expect_linear(img, "软打样")?;
        check_len(img)?;
        let m = self.container();
        let inv = m.inverse();
        let ok = OkLab::new();
        let scale = match &self.target {
            ProofTarget::Print(p) => p.gamut_scale.clamp(0.05, 1.0),
            _ => 1.0,
        };
        let lum = match &self.target {
            ProofTarget::DisplayP3 => {
                // P3 亮度系数 = P3→XYZ 第二行
                let x = alba_color::matrix::xyz() * inv;
                Vec3::new(x.x_axis.y, x.y_axis.y, x.z_axis.y)
            }
            ProofTarget::AdobeRgb => {
                let x = alba_color::matrix::xyz() * inv;
                Vec3::new(x.x_axis.y, x.y_axis.y, x.z_axis.y)
            }
            _ => Y709,
        };
        let tol = self.tolerance;
        let inside = |v: Vec3| {
            let y = lum.dot(v);
            let c = Vec3::splat(y) + (v - Vec3::splat(y)) / scale;
            c.min_element() >= -tol && c.max_element() <= 1.0 + tol
        };
        let n = img.width as usize * img.height as usize;
        let res: Vec<(Vec3, bool, f32, bool)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let rgb = px(&img.data, i);
                let v = m * rgb;
                if inside(v) {
                    return (v.clamp(Vec3::ZERO, Vec3::ONE), false, 0.0, false);
                }
                // OkLCh 保色相保明度压色度（亮度过 1 先压到白）
                let lab0 = ok.lab_of(rgb);
                let l = lab0.x.clamp(0.0, 1.0);
                let (mut lo, mut hi) = (0.0f32, 1.0f32);
                for _ in 0..16 {
                    let t = 0.5 * (lo + hi);
                    let cand = m * ok.rgb_of(Vec3::new(l, lab0.y * t, lab0.z * t));
                    if inside(cand) {
                        lo = t;
                    } else {
                        hi = t;
                    }
                }
                let mapped = Vec3::new(l, lab0.y * lo, lab0.z * lo);
                let v2 = (m * ok.rgb_of(mapped)).clamp(Vec3::ZERO, Vec3::ONE);
                let de = (ok.lab_of(inv * v2) - lab0).length() * 100.0;
                (v2, true, de, false)
            })
            .map(|(v, oog, de, _)| match &self.target {
                ProofTarget::Print(p) => {
                    let white = Vec3::from(p.paper_white);
                    let black = Vec3::splat(p.paper_black_y);
                    if p.black_point_compensation {
                        (black + (white - black) * v, oog, de, false)
                    } else {
                        let o = v * white;
                        let clipped = Y709.dot(o) < p.paper_black_y;
                        (o.max(black), oog, de, clipped)
                    }
                }
                _ => (v, oog, de, false),
            })
            .collect();
        let mut proof = ImageF32::new(img.width, img.height, ColorDomain::LinearRec2020);
        let mut mask = vec![0u8; n];
        let (mut count, mut sum_de, mut max_de, mut clipped) = (0usize, 0.0f64, 0.0f32, 0usize);
        for (i, (v, oog, de, cl)) in res.into_iter().enumerate() {
            proof.data[i * 3..i * 3 + 3].copy_from_slice(&(inv * v).to_array());
            if oog {
                mask[i] = 255;
                count += 1;
                sum_de += de as f64;
                max_de = max_de.max(de);
            }
            clipped += cl as usize;
        }
        Ok(SoftProofResult {
            proof,
            gamut_mask: mask,
            out_of_gamut_pixels: count,
            out_of_gamut_ratio: count as f32 / n.max(1) as f32,
            max_delta_e: max_de,
            mean_delta_e_oog: if count > 0 {
                (sum_de / count as f64) as f32
            } else {
                0.0
            },
            black_clipped_ratio: clipped as f32 / n.max(1) as f32,
        })
    }
}
