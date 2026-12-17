//! AVIF 导出：rav1e（纯 Rust AV1 编码，关闭 asm）+ avif-serialize（HEIF 容器）。
//!
//! ravif 是同一套引擎的封装，但它把色彩描述写死成 sRGB / BT.709；这里直接驱动底层两个 crate，
//! 才能输出 Display P3 与 BT.2020 PQ / HLG 的真高动态 AVIF，并写 nclx 与 CLLI（MaxCLL / MaxFALL）。
//! 质量—量化器映射与静态图速度调优沿用 ravif（BSD-3-Clause）的经验值。
//!
//! [`inspect_avif`] 是独立的结构检查器：解析 ISOBMFF 盒子（ftyp / meta / iloc / ipco / colr…）
//! 与 AV1 OBU 序列头，测试用它核对容器与码流一致。
use crate::{check_size, display_encode16, write_bytes, write_bytes_atomic};
use alba_model::{AlbaError, ColorDomain, ImageF32, Result};
use avif_serialize::constants as cs;
use rav1e::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AvifColor {
    /// sRGB（BT.709 原色 + sRGB 曲线），兼容性最好。
    Srgb,
    /// Display P3（P3 原色 + sRGB 曲线），苹果设备与新浏览器的广色域。
    DisplayP3,
    /// BT.2020 + PQ（SMPTE ST 2084）高动态。场景线性 1.0（漫反射白）映射为 `white_nits` 尼特，
    /// 超过 1.0 的高光按比例保留，最高 10000 尼特。ITU-R BT.2408 建议参考白 203 尼特。
    Rec2020Pq { white_nits: f32 },
    /// BT.2020 + HLG 高动态。场景线性 1.0 映射到 HLG 信号 75%（BT.2408 参考白），约 3.8 倍以上的高光才截断。
    Rec2020Hlg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AvifBitDepth {
    Eight,
    Ten,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AvifOptions {
    pub color: AvifColor,
    /// 8 位或 10 位；高动态（PQ / HLG）必须 10 位。
    pub depth: AvifBitDepth,
    /// 质量 1–100（≈ JPEG 质量感受；100 接近无损）。
    pub quality: f32,
    /// 速度 1（最慢最小）–10（最快）；默认 8：多 tile 并行，24 MP 照片几秒内完成，PSNR 仍在 44 dB 以上。
    pub speed: u8,
    /// 编码线程数；None = 全部核心。
    pub threads: Option<usize>,
}

impl Default for AvifOptions {
    fn default() -> Self {
        Self {
            color: AvifColor::Srgb,
            depth: AvifBitDepth::Ten,
            quality: 82.0,
            speed: 8,
            threads: None,
        }
    }
}

// ------------------------------------------------------------------ 传递函数

/// SMPTE ST 2084（PQ）反 EOTF：输入绝对亮度 / 10000 尼特。
fn pq(l: f32) -> f32 {
    let (m1, m2) = (0.159_301_76_f32, 78.84375_f32);
    let (c1, c2, c3) = (0.835_937_5_f32, 18.851_563_f32, 18.6875_f32);
    let y = l.clamp(0.0, 1.0).powf(m1);
    ((c1 + c2 * y) / (1.0 + c3 * y)).powf(m2)
}

/// ITU-R BT.2100 HLG OETF：输入归一化场景光 [0, 1]。
fn hlg(e: f32) -> f32 {
    let (a, b, c) = (0.178_832_77_f32, 0.284_668_92_f32, 0.559_910_7_f32);
    let e = e.clamp(0.0, 1.0);
    if e <= 1.0 / 12.0 {
        (3.0 * e).sqrt()
    } else {
        a * (12.0 * e - b).ln() + c
    }
}

/// 场景线性 1.0 对应 HLG 信号 0.75 所需的缩放（解 hlg(k) = 0.75）。
const HLG_WHITE: f32 = 0.264_962_4;

// ------------------------------------------------------------------ 编码

struct Plan {
    depth: usize,
    primaries: (ColorPrimaries, cs::ColorPrimaries),
    transfer: (TransferCharacteristics, cs::TransferCharacteristics),
    matrix: (MatrixCoefficients, cs::MatrixCoefficients),
    /// 亮度系数 (Kr, Kb)
    k: (f32, f32),
}

fn quality_to_quantizer(quality: f32) -> u8 {
    let q = quality.clamp(1.0, 100.0) / 100.0;
    let x = if q >= 0.82 {
        (1.0 - q) * 2.6
    } else if q > 0.25 {
        q.mul_add(-0.5, 1.0 - 0.125)
    } else {
        1.0 - q
    };
    (x * 255.0).round() as u8
}

/// 静态图速度调优（沿用 ravif 的经验值）。
fn speed_settings(speed: u8, quantizer: u8) -> SpeedSettings {
    let low_q = quantizer < quality_to_quantizer(55.0);
    let high_q = quantizer > quality_to_quantizer(80.0);
    let max_block = if high_q { 16 } else { 64 };
    let mut s = SpeedSettings::from_preset(speed);
    s.multiref = false;
    s.rdo_lookahead_frames = 1;
    s.scene_detection_mode = SceneDetectionSpeed::None;
    s.motion.include_near_mvs = false;
    s.motion.use_satd_subpel = false;
    s.partition.encode_bottomup = speed <= 2;
    s.transform.rdo_tx_decision = speed <= 4 && !high_q;
    s.transform.reduced_tx_set = speed == 4 || speed >= 9;
    s.transform.enable_inter_tx_split = speed >= 9;
    s.transform.tx_domain_rate = speed >= 10;
    s.prediction.fine_directional_intra = speed <= 6;
    s.prediction.prediction_modes = if speed <= 1 {
        PredictionModesSetting::ComplexAll
    } else {
        PredictionModesSetting::Simple
    };
    s.fast_deblock = speed >= 7 && !high_q;
    s.lrf = low_q && speed <= 8;
    s.cdef = low_q && speed <= 9;
    s.sgr_complexity = if speed <= 2 {
        SGRComplexityLevel::Full
    } else {
        SGRComplexityLevel::Reduced
    };
    let bs = |v: u32| match v {
        4 => BlockSize::BLOCK_4X4,
        8 => BlockSize::BLOCK_8X8,
        16 => BlockSize::BLOCK_16X16,
        32 => BlockSize::BLOCK_32X32,
        _ => BlockSize::BLOCK_64X64,
    };
    let (lo, hi) = match speed {
        0 => (4, 64.min(max_block)),
        1 if low_q => (4, 64.min(max_block)),
        2 if low_q => (4, 32.min(max_block)),
        1..=4 => (4, 16),
        5..=8 => (8, 16),
        _ => (16, 16),
    };
    s.partition.partition_range = PartitionRange::new(bs(lo), bs(hi));
    s
}

trait FromU16: rav1e::Pixel {
    fn from_u16(v: u16) -> Self;
    fn to_u16(self) -> u16;
}
impl FromU16 for u8 {
    fn from_u16(v: u16) -> Self {
        v as u8
    }
    fn to_u16(self) -> u16 {
        self as u16
    }
}
impl FromU16 for u16 {
    fn from_u16(v: u16) -> Self {
        v
    }
    fn to_u16(self) -> u16 {
        self
    }
}

/// 一次 AVIF 编码的实测数据：编码器自己的重建帧对比输入 YCbCr 平面算出的 PSNR，
/// 以及实际用到的 tile 数、线程数和耗时。
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AvifEncodeStats {
    /// 亮度平面 PSNR（dB）。
    pub psnr_y_db: f64,
    /// 三个平面合计的 PSNR（dB）。
    pub psnr_db: f64,
    pub tiles: usize,
    pub threads: usize,
    pub speed: u8,
    pub encode_ms: f64,
}

fn encode_av1<P: FromU16>(
    w: usize,
    h: usize,
    planes: &[Vec<u16>; 3],
    plan: &Plan,
    opts: &AvifOptions,
    clli: Option<(u16, u16)>,
) -> Result<(Vec<u8>, AvifEncodeStats)> {
    let t0 = Instant::now();
    let quantizer = quality_to_quantizer(opts.quality);
    let speed = opts.speed.clamp(1, 10);
    let min_tile = match speed {
        1 => 2048usize,
        2 => 1024,
        3 => 512,
        4 => 256,
        _ => 128,
    } * if quantizer > quality_to_quantizer(80.0) {
        2
    } else {
        1
    };
    let threads = opts
        .threads
        .unwrap_or_else(rayon::current_num_threads)
        .max(1);
    // 最多 8 个 tile：再多压缩率明显下降，8 个已能吃满常见桌面 CPU
    let tiles = threads.min(8).min((w * h) / (min_tile * min_tile)).max(1);
    let cfg = Config::new()
        .with_encoder_config(EncoderConfig {
            width: w,
            height: h,
            time_base: Rational::new(1, 1),
            sample_aspect_ratio: Rational::new(1, 1),
            bit_depth: plan.depth,
            chroma_sampling: ChromaSampling::Cs444,
            chroma_sample_position: ChromaSamplePosition::Unknown,
            pixel_range: PixelRange::Full,
            color_description: Some(ColorDescription {
                color_primaries: plan.primaries.0,
                transfer_characteristics: plan.transfer.0,
                matrix_coefficients: plan.matrix.0,
            }),
            mastering_display: None,
            content_light: clli.map(|(cll, fall)| ContentLight {
                max_content_light_level: cll,
                max_frame_average_light_level: fall,
            }),
            enable_timing_info: false,
            still_picture: true,
            error_resilient: false,
            switch_frame_interval: 0,
            min_key_frame_interval: 0,
            max_key_frame_interval: 0,
            reservoir_frame_delay: None,
            low_latency: false,
            quantizer: quantizer as usize,
            min_quantizer: quantizer,
            bitrate: 0,
            tune: Tune::Psychovisual,
            tile_cols: 0,
            tile_rows: 0,
            tiles,
            film_grain_params: None,
            level_idx: None,
            speed_settings: speed_settings(speed, quantizer),
        })
        .with_threads(threads);
    let err = |e: &dyn std::fmt::Display| AlbaError::Render(format!("AV1 编码失败：{e}"));
    let mut ctx: Context<P> = cfg.new_context().map_err(|e| err(&e))?;
    let mut frame = ctx.new_frame();
    for (pi, plane) in frame.planes.iter_mut().enumerate() {
        let stride = plane.cfg.stride;
        let xo = plane.cfg.xorigin;
        let yo = plane.cfg.yorigin;
        for y in 0..h {
            let row = &mut plane.data[(yo + y) * stride + xo..(yo + y) * stride + xo + w];
            for (x, d) in row.iter_mut().enumerate() {
                *d = P::from_u16(planes[pi][y * w + x]);
            }
        }
    }
    ctx.send_frame(frame).map_err(|e| err(&e))?;
    ctx.flush();
    let mut out = Vec::new();
    let maxv = ((1u32 << plan.depth) - 1) as f64;
    let mut stats = AvifEncodeStats {
        tiles,
        threads,
        speed,
        ..Default::default()
    };
    loop {
        match ctx.receive_packet() {
            Ok(mut p) => {
                if p.frame_type == FrameType::KEY {
                    out.append(&mut p.data);
                    if let Some(rec) = &p.rec {
                        let mut sse = [0f64; 3];
                        for (pi, plane) in rec.planes.iter().enumerate() {
                            let (stride, xo, yo) =
                                (plane.cfg.stride, plane.cfg.xorigin, plane.cfg.yorigin);
                            sse[pi] = (0..h)
                                .into_par_iter()
                                .map(|y| {
                                    let row = &plane.data[(yo + y) * stride + xo..][..w];
                                    row.iter()
                                        .zip(&planes[pi][y * w..(y + 1) * w])
                                        .map(|(&a, &b)| {
                                            let d = a.to_u16() as f64 - b as f64;
                                            d * d
                                        })
                                        .sum::<f64>()
                                })
                                .sum();
                        }
                        let n = (w * h) as f64;
                        let psnr = |mse: f64| 10.0 * (maxv * maxv / mse.max(1e-12)).log10();
                        stats.psnr_y_db = psnr(sse[0] / n);
                        stats.psnr_db = psnr(sse.iter().sum::<f64>() / (3.0 * n));
                    }
                }
            }
            Err(EncoderStatus::Encoded) => continue,
            Err(EncoderStatus::LimitReached) => break,
            Err(e) => return Err(err(&e)),
        }
    }
    stats.encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((out, stats))
}

/// 编码 AVIF。
pub fn encode_avif(img: &ImageF32, opts: &AvifOptions) -> Result<Vec<u8>> {
    Ok(encode_avif_with_stats(img, opts)?.0)
}

/// 编码 AVIF，同时给出实测 PSNR、tile 数与耗时。
pub fn encode_avif_with_stats(
    img: &ImageF32,
    opts: &AvifOptions,
) -> Result<(Vec<u8>, AvifEncodeStats)> {
    encode_avif_metadata(img, opts, None)
}
pub fn write_avif_atomic_with_exif(
    path: impl AsRef<Path>,
    img: &ImageF32,
    opts: &AvifOptions,
    exif: Vec<u8>,
) -> Result<PathBuf> {
    write_bytes_atomic(
        path.as_ref(),
        &encode_avif_metadata(img, opts, Some(exif))?.0,
    )
}
fn encode_avif_metadata(
    img: &ImageF32,
    opts: &AvifOptions,
    exif: Option<Vec<u8>>,
) -> Result<(Vec<u8>, AvifEncodeStats)> {
    check_size(img, "AVIF")?;
    let hdr = matches!(
        opts.color,
        AvifColor::Rec2020Pq { .. } | AvifColor::Rec2020Hlg
    );
    if hdr && opts.depth == AvifBitDepth::Eight {
        return Err(AlbaError::Unsupported(
            "高动态 AVIF（PQ / HLG）需要 10 位".into(),
        ));
    }
    let (bt709, bt2020) = ((0.2126f32, 0.0722f32), (0.2627f32, 0.0593f32));
    let plan = match opts.color {
        AvifColor::Srgb => Plan {
            depth: 8,
            primaries: (ColorPrimaries::BT709, cs::ColorPrimaries::Bt709),
            transfer: (
                TransferCharacteristics::SRGB,
                cs::TransferCharacteristics::Srgb,
            ),
            matrix: (MatrixCoefficients::BT709, cs::MatrixCoefficients::Bt709),
            k: bt709,
        },
        AvifColor::DisplayP3 => Plan {
            depth: 8,
            primaries: (ColorPrimaries::SMPTE432, cs::ColorPrimaries::DisplayP3),
            transfer: (
                TransferCharacteristics::SRGB,
                cs::TransferCharacteristics::Srgb,
            ),
            matrix: (MatrixCoefficients::BT709, cs::MatrixCoefficients::Bt709),
            k: bt709,
        },
        AvifColor::Rec2020Pq { .. } => Plan {
            depth: 10,
            primaries: (ColorPrimaries::BT2020, cs::ColorPrimaries::Bt2020),
            transfer: (
                TransferCharacteristics::SMPTE2084,
                cs::TransferCharacteristics::Smpte2084,
            ),
            matrix: (
                MatrixCoefficients::BT2020NCL,
                cs::MatrixCoefficients::Bt2020Ncl,
            ),
            k: bt2020,
        },
        AvifColor::Rec2020Hlg => Plan {
            depth: 10,
            primaries: (ColorPrimaries::BT2020, cs::ColorPrimaries::Bt2020),
            transfer: (
                TransferCharacteristics::HLG,
                cs::TransferCharacteristics::Hlg,
            ),
            matrix: (
                MatrixCoefficients::BT2020NCL,
                cs::MatrixCoefficients::Bt2020Ncl,
            ),
            k: bt2020,
        },
    };
    let plan = Plan {
        depth: if opts.depth == AvifBitDepth::Ten {
            10
        } else {
            plan.depth
        },
        ..plan
    };
    let (w, h) = (img.width as usize, img.height as usize);

    // 非线性 R'G'B'（0–1）
    let mut clli = None;
    let rgb: Vec<f32> = match opts.color {
        AvifColor::Srgb | AvifColor::DisplayP3 => {
            let domain = if opts.color == AvifColor::Srgb {
                ColorDomain::Srgb
            } else {
                ColorDomain::DisplayP3
            };
            display_encode16(img, &domain)?
                .0
                .into_par_iter()
                .map(|v| v as f32 / 65535.0)
                .collect()
        }
        AvifColor::Rec2020Pq { .. } | AvifColor::Rec2020Hlg => {
            if img.domain != ColorDomain::LinearRec2020 {
                return Err(AlbaError::Unsupported(format!(
                    "高动态 AVIF 需要场景线性 Rec.2020 输入（收到 {:?}）",
                    img.domain
                )));
            }
            let nits = match opts.color {
                AvifColor::Rec2020Pq { white_nits } => white_nits,
                _ => 203.0,
            };
            if let AvifColor::Rec2020Pq { white_nits } = opts.color {
                // CLLI：每像素最大通道的尼特值，取最大与全图平均
                let (mx, sum) = img
                    .data
                    .par_chunks_exact(3)
                    .map(|p| (p[0].max(p[1]).max(p[2]).max(0.0) * white_nits).min(10000.0) as f64)
                    .fold(|| (0.0f64, 0.0f64), |a, v| (a.0.max(v), a.1 + v))
                    .reduce(|| (0.0, 0.0), |a, b| (a.0.max(b.0), a.1 + b.1));
                clli = Some((mx.round() as u16, (sum / (w * h) as f64).round() as u16));
            }
            img.data
                .par_iter()
                .map(|&v| match opts.color {
                    AvifColor::Rec2020Hlg => hlg(v * HLG_WHITE),
                    _ => pq(v.max(0.0) * nits / 10000.0),
                })
                .collect()
        }
    };
    // R'G'B' → 全范围 Y'CbCr（4:4:4）
    let maxv = ((1u32 << plan.depth) - 1) as f32;
    let (kr, kb) = plan.k;
    let kg = 1.0 - kr - kb;
    let mut planes = [vec![0u16; w * h], vec![0u16; w * h], vec![0u16; w * h]];
    {
        let [py, pu, pv] = &mut planes;
        py.par_iter_mut()
            .zip(pu.par_iter_mut())
            .zip(pv.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((y, u), v))| {
                let (r, g, b) = (rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]);
                if (r - g).abs() <= 1e-6 && (g - b).abs() <= 1e-6 {
                    *y = (g * maxv).round().clamp(0., maxv) as u16;
                    *u = 1 << (plan.depth - 1);
                    *v = *u;
                    return;
                }
                let yy = kr * r + kg * g + kb * b;
                let cb = (b - yy) / (2.0 * (1.0 - kb)) + 0.5;
                let cr = (r - yy) / (2.0 * (1.0 - kr)) + 0.5;
                let q = |x: f32| (x * maxv).round().clamp(0.0, maxv) as u16;
                *y = q(yy);
                *u = q(cb);
                *v = q(cr);
            });
    }
    let (av1, stats) = if plan.depth == 8 {
        encode_av1::<u8>(w, h, &planes, &plan, opts, clli)?
    } else {
        encode_av1::<u16>(w, h, &planes, &plan, opts, clli)?
    };
    let mut a = avif_serialize::Aviffy::new();
    if let Some(exif) = exif {
        // HEIF Exif item = 大端 TIFF 偏移量 + TIFF，一次传入使 iloc 只有一个 extent。
        let mut item = Vec::with_capacity(4 + exif.len());
        item.extend_from_slice(&0u32.to_be_bytes());
        item.extend_from_slice(&exif);
        a.set_exif(item);
    }
    a.set_color_primaries(plan.primaries.1)
        .set_transfer_characteristics(plan.transfer.1)
        .set_matrix_coefficients(plan.matrix.1)
        .set_full_color_range(true);
    if let Some((cll, fall)) = clli {
        a.set_content_light_level(cll, fall);
    }
    Ok((
        a.to_vec(&av1, None, img.width, img.height, plan.depth as u8),
        stats,
    ))
}

/// 写 AVIF 文件（临时文件刷盘后原子替换，不会留下半截文件），返回字节数。
pub fn write_avif(path: impl AsRef<Path>, img: &ImageF32, opts: &AvifOptions) -> Result<u64> {
    write_bytes(path.as_ref(), &encode_avif(img, opts)?)
}

/// 写 AVIF 文件，绝不覆盖已有文件：同名时自动编号（`名-1.avif`…），返回实际路径。
pub fn write_avif_atomic(
    path: impl AsRef<Path>,
    img: &ImageF32,
    opts: &AvifOptions,
) -> Result<PathBuf> {
    write_bytes_atomic(path.as_ref(), &encode_avif(img, opts)?)
}

// ------------------------------------------------------------------ 检查器

/// AVIF 容器与 AV1 码流的结构摘要。
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AvifSummary {
    pub major_brand: String,
    pub compatible_brands: Vec<String>,
    pub handler: String,
    /// ispe
    pub width: u32,
    pub height: u32,
    /// pixi 每通道位深
    pub pixi_depths: Vec<u8>,
    /// colr nclx：(原色, 传递, 矩阵, 全范围)
    pub nclx: Option<(u16, u16, u16, bool)>,
    /// clli：(MaxCLL, MaxFALL)
    pub clli: Option<(u16, u16)>,
    /// av1C：(seq_profile, high_bitdepth, twelve_bit, monochrome, subsampling_x, subsampling_y)
    pub av1c: (u8, bool, bool, bool, bool, bool),
    /// 主图像数据长度（字节）与各 OBU 类型
    pub payload_len: usize,
    pub obu_types: Vec<u8>,
    pub seq: SequenceHeader,
}

/// AV1 序列头里与图像相关的字段。
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SequenceHeader {
    pub profile: u8,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    pub max_width: u32,
    pub max_height: u32,
    pub bit_depth: u8,
    pub monochrome: bool,
    pub color_primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    pub full_range: bool,
    pub subsampling: (bool, bool),
}

fn derr(m: impl Into<String>) -> AlbaError {
    AlbaError::Decode(m.into())
}

fn be(b: &[u8]) -> u64 {
    b.iter().fold(0u64, |a, &x| (a << 8) | x as u64)
}

/// 遍历盒子：返回 (类型, 内容起点, 内容终点)。
fn boxes(b: &[u8], start: usize, end: usize) -> Result<Vec<([u8; 4], usize, usize)>> {
    let mut out = Vec::new();
    let mut p = start;
    while p + 8 <= end {
        let size = be(&b[p..p + 4]) as usize;
        let ty: [u8; 4] = b[p + 4..p + 8].try_into().unwrap();
        let (hdr, size) = match size {
            1 => (
                16,
                be(b.get(p + 8..p + 16).ok_or_else(|| derr("largesize 越界"))?) as usize,
            ),
            0 => (8, end - p),
            s => (8, s),
        };
        if size < hdr || p + size > end {
            return Err(derr(format!(
                "盒子 {} 尺寸 {size} 越界",
                String::from_utf8_lossy(&ty)
            )));
        }
        out.push((ty, p + hdr, p + size));
        p += size;
    }
    if p != end {
        return Err(derr("盒子没有恰好铺满父盒"));
    }
    Ok(out)
}

struct Bits<'a> {
    b: &'a [u8],
    p: usize,
}
impl Bits<'_> {
    fn f(&mut self, n: usize) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = *self.b.get(self.p / 8).ok_or_else(|| derr("序列头越界"))?;
            v = (v << 1) | ((byte >> (7 - self.p % 8)) & 1) as u32;
            self.p += 1;
        }
        Ok(v)
    }
    fn flag(&mut self) -> Result<bool> {
        Ok(self.f(1)? == 1)
    }
}

fn leb128(b: &[u8], p: &mut usize) -> Result<usize> {
    let mut v = 0usize;
    for i in 0..8 {
        let byte = *b.get(*p).ok_or_else(|| derr("leb128 越界"))?;
        *p += 1;
        v |= ((byte & 0x7f) as usize) << (7 * i);
        if byte & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err(derr("leb128 过长"))
}

/// 解析 AV1 序列头 OBU（AV1 规范 5.5）。
fn parse_sequence_header(b: &[u8]) -> Result<SequenceHeader> {
    let mut r = Bits { b, p: 0 };
    let profile = r.f(3)? as u8;
    let still_picture = r.flag()?;
    let reduced = r.flag()?;
    if reduced {
        r.f(5)?; // seq_level_idx[0]
    } else {
        if r.flag()? {
            return Err(AlbaError::Unsupported(
                "序列头含 timing_info，检查器未实现".into(),
            ));
        }
        let initial_display_delay = r.flag()?;
        let ops = r.f(5)? + 1;
        for _ in 0..ops {
            r.f(12)?;
            if r.f(5)? > 7 {
                r.f(1)?;
            }
            if initial_display_delay && r.flag()? {
                r.f(4)?;
            }
        }
    }
    let wb = r.f(4)? as usize + 1;
    let hb = r.f(4)? as usize + 1;
    let max_width = r.f(wb)? + 1;
    let max_height = r.f(hb)? + 1;
    if !reduced && r.flag()? {
        r.f(4)?;
        r.f(3)?;
    }
    r.f(3)?; // use_128x128_superblock, enable_filter_intra, enable_intra_edge_filter
    if !reduced {
        r.f(4)?; // interintra, masked compound, warped motion, dual filter
        let order_hint = r.flag()?;
        if order_hint {
            r.f(2)?; // jnt_comp, ref_frame_mvs
        }
        let force_sct = if r.flag()? { 2 } else { r.f(1)? };
        if force_sct > 0 && !r.flag()? {
            r.f(1)?;
        }
        if order_hint {
            r.f(3)?;
        }
    }
    r.f(3)?; // superres, cdef, restoration
    let high = r.flag()?;
    let bit_depth = if profile == 2 && high {
        if r.flag()? { 12 } else { 10 }
    } else if high {
        10
    } else {
        8
    };
    let monochrome = if profile == 1 { false } else { r.flag()? };
    let (cp, tc, mc) = if r.flag()? {
        (r.f(8)? as u8, r.f(8)? as u8, r.f(8)? as u8)
    } else {
        (2, 2, 2)
    };
    let (full_range, subsampling) = if monochrome {
        (r.flag()?, (true, true))
    } else if cp == 1 && tc == 13 && mc == 0 {
        (true, (false, false))
    } else {
        let fr = r.flag()?;
        let ss = match profile {
            0 => (true, true),
            1 => (false, false),
            _ if bit_depth == 12 => {
                let x = r.flag()?;
                (x, if x { r.flag()? } else { false })
            }
            _ => (true, false),
        };
        (fr, ss)
    };
    Ok(SequenceHeader {
        profile,
        still_picture,
        reduced_still_picture_header: reduced,
        max_width,
        max_height,
        bit_depth,
        monochrome,
        color_primaries: cp,
        transfer: tc,
        matrix: mc,
        full_range,
        subsampling,
    })
}

/// 解析 AVIF：盒子结构、主图像属性与 AV1 序列头。
pub fn inspect_avif(b: &[u8]) -> Result<AvifSummary> {
    let top = boxes(b, 0, b.len())?;
    let find =
        |list: &[([u8; 4], usize, usize)], t: &[u8; 4]| list.iter().find(|x| &x.0 == t).copied();
    let mut s = AvifSummary::default();
    let (_, fs, fe) = find(&top, b"ftyp").ok_or_else(|| derr("缺少 ftyp"))?;
    s.major_brand = String::from_utf8_lossy(&b[fs..fs + 4]).into();
    s.compatible_brands = b[fs + 8..fe]
        .chunks(4)
        .map(|c| String::from_utf8_lossy(c).into())
        .collect();
    let (_, ms, me) = find(&top, b"meta").ok_or_else(|| derr("缺少 meta"))?;
    find(&top, b"mdat").ok_or_else(|| derr("缺少 mdat"))?;
    let meta = boxes(b, ms + 4, me)?;
    let (_, hs, _) = find(&meta, b"hdlr").ok_or_else(|| derr("缺少 hdlr"))?;
    s.handler = String::from_utf8_lossy(&b[hs + 8..hs + 12]).into();
    let (_, ps, _) = find(&meta, b"pitm").ok_or_else(|| derr("缺少 pitm"))?;
    let primary = if b[ps] == 0 {
        be(&b[ps + 4..ps + 6])
    } else {
        be(&b[ps + 4..ps + 8])
    } as u32;

    // iloc：主图像的 (偏移, 长度)
    let (_, ls, _) = find(&meta, b"iloc").ok_or_else(|| derr("缺少 iloc"))?;
    let ver = b[ls];
    let mut p = ls + 4;
    let (osz, lsz) = ((b[p] >> 4) as usize, (b[p] & 15) as usize);
    let (bsz, isz) = (
        (b[p + 1] >> 4) as usize,
        if ver >= 1 {
            (b[p + 1] & 15) as usize
        } else {
            0
        },
    );
    p += 2;
    let rd = |p: &mut usize, n: usize| {
        let v = be(&b[*p..*p + n]);
        *p += n;
        v
    };
    let items = if ver < 2 {
        rd(&mut p, 2)
    } else {
        rd(&mut p, 4)
    };
    let mut extent = None;
    for _ in 0..items {
        let id = if ver < 2 {
            rd(&mut p, 2)
        } else {
            rd(&mut p, 4)
        } as u32;
        if ver >= 1 {
            rd(&mut p, 2);
        }
        rd(&mut p, 2);
        let base = rd(&mut p, bsz) as usize;
        let n = rd(&mut p, 2);
        for _ in 0..n {
            if isz > 0 {
                rd(&mut p, isz);
            }
            let off = rd(&mut p, osz) as usize;
            let len = rd(&mut p, lsz) as usize;
            if id == primary {
                extent = Some((base + off, len));
            }
        }
    }
    let (off, len) = extent.ok_or_else(|| derr("iloc 里没有主图像"))?;
    let data = b
        .get(off..off + len)
        .ok_or_else(|| derr("主图像数据越界"))?;
    s.payload_len = len;

    // ipco 属性
    let (_, is, ie) = find(&meta, b"iprp").ok_or_else(|| derr("缺少 iprp"))?;
    let iprp = boxes(b, is, ie)?;
    let (_, cs_, ce) = find(&iprp, b"ipco").ok_or_else(|| derr("缺少 ipco"))?;
    for (t, a, e) in boxes(b, cs_, ce)? {
        match &t {
            b"ispe" => {
                s.width = be(&b[a + 4..a + 8]) as u32;
                s.height = be(&b[a + 8..a + 12]) as u32;
            }
            b"pixi" => s.pixi_depths = b[a + 5..a + 5 + b[a + 4] as usize].to_vec(),
            b"colr" if &b[a..a + 4] == b"nclx" => {
                s.nclx = Some((
                    be(&b[a + 4..a + 6]) as u16,
                    be(&b[a + 6..a + 8]) as u16,
                    be(&b[a + 8..a + 10]) as u16,
                    b[a + 10] & 0x80 != 0,
                ));
            }
            b"clli" => s.clli = Some((be(&b[a..a + 2]) as u16, be(&b[a + 2..a + 4]) as u16)),
            b"av1C" => {
                if e - a < 4 || b[a] != 0x81 {
                    return Err(derr("av1C 标记 / 版本错误"));
                }
                let c = b[a + 2];
                s.av1c = (
                    b[a + 1] >> 5,
                    c & 0x40 != 0,
                    c & 0x20 != 0,
                    c & 0x10 != 0,
                    c & 0x08 != 0,
                    c & 0x04 != 0,
                );
            }
            _ => {}
        }
    }

    // OBU 流
    let mut p = 0;
    let mut seq = None;
    while p < data.len() {
        let h = data[p];
        if h & 0x80 != 0 {
            return Err(derr("OBU forbidden bit 置位"));
        }
        let ty = (h >> 3) & 15;
        let ext = h & 4 != 0;
        let has_size = h & 2 != 0;
        p += 1 + ext as usize;
        let size = if has_size {
            leb128(data, &mut p)?
        } else {
            data.len() - p
        };
        let body = data.get(p..p + size).ok_or_else(|| derr("OBU 长度越界"))?;
        if ty == 1 {
            seq = Some(parse_sequence_header(body)?);
        }
        s.obu_types.push(ty);
        p += size;
    }
    s.seq = seq.ok_or_else(|| derr("码流里没有序列头 OBU"))?;
    if !s.obu_types.iter().any(|&t| t == 6 || t == 3) {
        return Err(derr("码流里没有帧 OBU"));
    }
    Ok(s)
}

#[test]
fn diffuse_white_and_specular_pq_codes() {
    // 与线性 RGB 共用绝对尼特换算。参考白、两倍白和五倍白须占用不同编码。
    for (linear, expected) in [(1., 0.58069), (2., 0.65417), (5., 0.75345)] {
        let code = pq(linear * 203. / 10000.);
        assert!((code - expected).abs() < 0.0003, "{linear}: {code}");
    }
}
