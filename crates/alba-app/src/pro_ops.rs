//! Alba（晨曦）L4 专业多帧计算摄影、专业出版/VFX 导出与「千图千面」高速异质化批处理编排中枢。
//!
//! 将 L3 `alba-merge`、`alba-pro-export`、`alba-ai-ops` 统一串联到真实 RAW 显影管线，供桌面端、CLI 与 MCP 共用。

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::engine::develop_raw_to_edited_linear;
use alba_ai_ops::{
    AiProgram, HeterogeneousStylePlanner, PhotoFingerprint, TasteBias, run_heterogeneous_stream,
};
use alba_export::ExportFormat;
use alba_merge::{
    HdrOptions, PanoOptions, StackMode, StackOptions, merge_hdr, stack as merge_stack,
    stitch as merge_stitch,
};
use alba_model::RawDecoder;
use alba_model::{
    AlbaEditRecipe, AlbaError, AssetId, ColorDomain, ImageF32, RecipeId, Result, ToneMapper,
};
use alba_pipeline::finish::Finish;
use alba_pro_export::{
    AvifBitDepth, AvifColor, AvifOptions, ExrCompression, ExrOptions, ExrPrecision, ExrPrimaries,
    PsdCompression, PsdDepth, PsdOptions, write_avif_atomic, write_exr_atomic, write_psd_atomic,
};
use image::codecs::jpeg::JpegEncoder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::engine::{
    DevelopOptions, develop_raw_to_linear, develop_raw_to_photo, export_developed_photo,
    is_raw_file, write_sidecar_atomic,
};

/// 冲突自动编号（永不覆盖已有成片或原片）。
pub fn reserve_non_clobber_path(requested: &Path) -> Result<PathBuf> {
    if let Some(parent) = requested.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| AlbaError::io(parent, e))?;
    }
    if !requested.exists() {
        return Ok(requested.to_path_buf());
    }
    let dir = requested
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = requested
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("alba_output");
    let ext = requested.extension().and_then(|s| s.to_str());
    for seq in 1u32..100_000 {
        let candidate = match ext {
            Some(e) => dir.join(format!("{stem}_{seq}.{e}")),
            None => dir.join(format!("{stem}_{seq}")),
        };
        if !candidate.exists() {
            return Ok(candidate);
        }
    }
    Err(AlbaError::Render("无法分配不冲突的输出文件名".into()))
}

/// 统一专业格式导出：覆盖 JPEG / TIFF16 / PNG16 / WebP / 16-bit PSD / 8·10-bit AVIF(sRGB·P3·PQ·HLG) / OpenEXR 16F·32F。
#[allow(clippy::too_many_arguments)]
pub fn export_raw_pro(
    raw_path: &Path,
    recipe: &AlbaEditRecipe,
    output_path: &Path,
    dev_opts: &DevelopOptions,
    format_name: &str,
    quality: u8,
    long_edge_px: Option<u32>,
) -> Result<(PathBuf, u32, u32, f64)> {
    let t0 = Instant::now();
    let format = normalize_format(format_name)?;
    let mut opts = dev_opts.clone();
    if long_edge_px == Some(0) || opts.max_long_edge == Some(0) {
        return Err(AlbaError::Unsupported("长边必须大于零".into()));
    }
    if let Some(edge) = long_edge_px {
        opts.max_long_edge = Some(opts.max_long_edge.map_or(edge, |m| m.min(edge)));
    }
    if format.starts_with("avif")
        && !matches!(
            opts.output_domain,
            ColorDomain::Srgb | ColorDomain::DisplayP3
        )
    {
        return Err(AlbaError::Unsupported(
            "AVIF 仅支持 sRGB、Display P3 或 PQ/HLG 的 Rec.2020，不能嵌入指定色域".into(),
        ));
    }
    if format == "avif-p3" {
        opts.output_domain = ColorDomain::DisplayP3;
    }
    if format == "jpeg"
        && let Some((dst, w, h)) =
            crate::engine::direct_jpeg(raw_path, recipe, output_path, &opts, quality)?
    {
        return Ok((dst, w, h, t0.elapsed().as_secs_f64() * 1000.));
    }
    let avif =
        |img: &ImageF32, options: &AvifOptions, info: &alba_model::RawInfo| -> Result<PathBuf> {
            let meta = alba_export::ExportOptions {
                exif: Some(crate::engine::export_exif(info)),
                ..Default::default()
            }
            .merged_exif()
            .unwrap();
            let tiff = meta
                .encode()
                .map_err(|e| AlbaError::Render(e.to_string()))?;
            alba_pro_export::avif::write_avif_atomic_with_exif(output_path, img, options, tiff)
        };
    let (written, w, h) = match format {
        "ultrahdr" => {
            let (p, w, h, _, _) = crate::masterlab_ops::export_ultra_hdr_raw(
                raw_path,
                recipe,
                output_path,
                &opts,
                quality,
                opts.max_long_edge,
            )?;
            (p, w, h)
        }
        "exr16" | "exr32" | "avif-pq" | "avif-hlg" => {
            let img = develop_raw_to_edited_linear(raw_path, recipe, &opts)?;
            let p = if format.starts_with("exr") {
                write_exr_atomic(
                    output_path,
                    &img,
                    &ExrOptions {
                        precision: if format == "exr32" {
                            ExrPrecision::Float
                        } else {
                            ExrPrecision::Half
                        },
                        compression: ExrCompression::Zip,
                        primaries: ExrPrimaries::Rec2020,
                    },
                )?
            } else {
                avif(
                    &img,
                    &AvifOptions {
                        color: if format == "avif-hlg" {
                            AvifColor::Rec2020Hlg
                        } else {
                            AvifColor::Rec2020Pq { white_nits: 203. }
                        },
                        quality: quality.clamp(1, 100) as f32,
                        depth: AvifBitDepth::Ten,
                        ..Default::default()
                    },
                    &if is_raw_file(raw_path) {
                        alba_raw::FlashRawDecoder.probe(raw_path)?
                    } else {
                        Default::default()
                    },
                )?
            };
            (p, img.width, img.height)
        }
        _ => {
            let mut dev = develop_raw_to_photo(raw_path, recipe, &opts)?;
            // Leica 黑白 LUT 内置微蓝调，超出表域的 RGB 另有残差。与 HDR 一致，在量化前落回中性轴。
            if format.starts_with("avif")
                && (recipe.global.saturation <= -100.
                    || recipe
                        .luts
                        .iter()
                        .rev()
                        .find(|l| {
                            l.enabled
                                && l.strength > 0.
                                && !l.source.is_empty()
                                && l.source != "none"
                        })
                        .is_some_and(|l| l.source == "leica-mono" && l.strength >= 1.))
            {
                dev.image.data.par_chunks_exact_mut(3).for_each(|p| {
                    let y = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                    p.fill(y);
                });
            }
            let img = &dev.image;
            let p = match format {
                "psd16" => write_psd_atomic(
                    output_path,
                    img,
                    &PsdOptions {
                        domain: img.domain.clone(),
                        depth: PsdDepth::Sixteen,
                        compression: PsdCompression::Auto,
                        dpi: 300.,
                    },
                )?,
                "avif8" | "avif10" | "avif-p3" => avif(
                    img,
                    &AvifOptions {
                        color: if img.domain == ColorDomain::DisplayP3 {
                            AvifColor::DisplayP3
                        } else {
                            AvifColor::Srgb
                        },
                        depth: if format == "avif8" {
                            AvifBitDepth::Eight
                        } else {
                            AvifBitDepth::Ten
                        },
                        quality: quality.clamp(1, 100) as f32,
                        ..Default::default()
                    },
                    &dev.raw_info,
                )?,
                _ => {
                    let fmt = match format {
                        "jpeg" => ExportFormat::Jpeg,
                        "tiff16" => ExportFormat::Tiff16,
                        "png16" => ExportFormat::Png,
                        "webp" => ExportFormat::WebpLossy,
                        _ => return Err(AlbaError::Unsupported(format!("未知导出格式 {format}"))),
                    };
                    export_developed_photo(&dev, output_path, fmt, quality, None)?
                }
            };
            (p, img.width, img.height)
        }
    };
    Ok((written, w, h, t0.elapsed().as_secs_f64() * 1000.))
}

pub const EXPORT_FORMAT_NAMES: &[&str] = &[
    "jpg",
    "jpeg",
    "tiff",
    "tiff16",
    "tif",
    "png",
    "png16",
    "webp",
    "psd",
    "psd16",
    "avif",
    "avif10",
    "avif-p3",
    "avif10_p3",
    "avif10-p3",
    "avif8",
    "avif-pq",
    "avif10_pq",
    "avif10-pq",
    "avif-hlg",
    "avif10_hlg",
    "avif10-hlg",
    "exr",
    "exr16",
    "exr32",
    "ultrahdr",
    "uhdr",
    "gainmap",
];

pub fn normalize_format(name: &str) -> Result<&'static str> {
    Ok(match name.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => "jpeg",
        "tiff" | "tiff16" | "tif" => "tiff16",
        "png" | "png16" => "png16",
        "webp" => "webp",
        "psd" | "psd16" => "psd16",
        "avif" | "avif10" => "avif10",
        "avif-p3" | "avif10_p3" | "avif10-p3" => "avif-p3",
        "avif8" => "avif8",
        "avif-pq" | "avif10_pq" | "avif10-pq" => "avif-pq",
        "avif-hlg" | "avif10_hlg" | "avif10-hlg" => "avif-hlg",
        "exr" | "exr16" => "exr16",
        "exr32" => "exr32",
        "ultrahdr" | "uhdr" | "gainmap" => "ultrahdr",
        _ => return Err(AlbaError::Unsupported(format!("未知导出格式 {name}"))),
    })
}

pub fn export_extension(name: &str) -> Result<&'static str> {
    Ok(match normalize_format(name)? {
        "tiff16" => "tif",
        "png16" => "png",
        "webp" => "webp",
        "psd16" => "psd",
        "exr16" | "exr32" => "exr",
        "jpeg" | "ultrahdr" => "jpg",
        _ => "avif",
    })
}

/// 多帧计算摄影合成输出摘要。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComputationalMergeOutput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ghost_preview: Option<alba_merge::hdr::GhostPreview>,
    #[serde(default)]
    pub aligned_ev: Vec<f32>,
    pub output_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub summary: String,
    pub preview_jpeg: Vec<u8>,
}

fn finish_linear_to_srgb_rgb8(linear: &ImageF32) -> Vec<u8> {
    let g = alba_model::GlobalWhiteboxParams {
        tone_mapper: ToneMapper::Agx,
        ..Default::default()
    };
    finish_rgb8(linear, &g)
}

fn finish_rgb8(linear: &ImageF32, g: &alba_model::GlobalWhiteboxParams) -> Vec<u8> {
    let rgba: Vec<[f32; 4]> = linear
        .data
        .par_chunks_exact(3)
        .map(|p| [p[0], p[1], p[2], 1.0])
        .collect();
    let out = Finish::new(g).cpu(&rgba);
    let mut rgb8 = vec![0u8; out.len() * 3];
    rgb8.par_chunks_exact_mut(3)
        .zip(out.par_iter())
        .for_each(|(dst, px)| {
            dst[0] = (px[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[1] = (px[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[2] = (px[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        });
    rgb8
}

fn encode_rgb8_jpeg(rgb8: &[u8], width: u32, height: u32, quality: u8) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut buf, quality.clamp(50, 98));
    enc.encode(rgb8, width, height, image::ExtendedColorType::Rgb8)
        .map_err(|e| AlbaError::Render(format!("JPEG 编码失败：{e}")))?;
    Ok(buf)
}

fn save_linear_merge_result(linear: &ImageF32, output_path: &Path) -> Result<(PathBuf, Vec<u8>)> {
    let target = output_path;
    let ext = target
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("jpg")
        .to_ascii_lowercase();
    let rgb8 = finish_linear_to_srgb_rgb8(linear);
    let preview_jpeg = encode_rgb8_jpeg(&rgb8, linear.width, linear.height, 88)?;
    let target = match ext.as_str() {
        "exr" => write_exr_atomic(target, linear, &ExrOptions::default())?,
        "psd" => write_psd_atomic(
            target,
            linear,
            &PsdOptions {
                domain: ColorDomain::Srgb,
                ..Default::default()
            },
        )?,
        "avif" => write_avif_atomic(
            target,
            linear,
            &AvifOptions {
                color: AvifColor::Rec2020Pq { white_nits: 203. },
                depth: AvifBitDepth::Ten,
                quality: 86.,
                ..Default::default()
            },
        )?,
        "jpg" | "jpeg" => alba_export::write_bytes_noclobber(target, &preview_jpeg)?,
        _ => return Err(AlbaError::Unsupported(format!("未知合成导出格式 {ext}"))),
    };
    Ok((target, preview_jpeg))
}

fn load_linear_frames(paths: &[PathBuf], max_edge: Option<u32>) -> Result<Vec<ImageF32>> {
    if paths.len() < 2 {
        return Err(AlbaError::Unsupported("多帧合成至少需要 2 张原片".into()));
    }
    let neutral = AlbaEditRecipe::new(AssetId::new("merge"), RecipeId::new("merge_lin"));
    let opts = DevelopOptions {
        max_long_edge: max_edge,
        prefer_gpu: true,
        ..DevelopOptions::default()
    };
    paths
        .par_iter()
        .map(|p| develop_raw_to_linear(p, &neutral, &opts))
        .collect()
}

/// 真实 RAW 多帧包围曝光 HDR 合成（自动 EV 估计 + 亚像素对齐 + 去鬼影，支持直出 32F/16F EXR 或 AgX 预览）。
pub fn merge_raws_hdr(
    paths: &[PathBuf],
    output_path: &Path,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    let frames = load_linear_frames(paths, max_edge)?;
    let evs: Option<Vec<f32>> = paths
        .iter()
        .map(|path| {
            let i = alba_raw::FlashRawDecoder.probe(path).ok()?;
            let ev = (i.exposure_time_s? * i.iso? / i.f_number?.powi(2)).log2();
            ev.is_finite().then_some(ev)
        })
        .collect();
    let exposure = evs.map_or(alba_merge::ExposureHint::Auto, |mut evs| {
        let base = evs[0];
        for ev in &mut evs {
            *ev -= base;
        }
        alba_merge::ExposureHint::ExifPrior(evs)
    });
    let res = merge_hdr(
        &frames,
        &HdrOptions {
            exposure,
            ..Default::default()
        },
    )?;
    let (written, preview_jpeg) = save_linear_merge_result(&res.image, output_path)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let summary = format!(
        "HDR 合成完成（{} 帧，动态范围 {:.2} EV，鬼影修复区 {:.1}%，{}×{}）",
        frames.len(),
        res.dynamic_range_stops,
        res.ghost_fraction * 100.0,
        res.image.width,
        res.image.height
    );
    Ok(ComputationalMergeOutput {
        ghost_preview: res.ghost_preview,
        aligned_ev: res.ev,
        output_path: written,
        width: res.image.width,
        height: res.image.height,
        elapsed_ms,
        summary,
        preview_jpeg,
    })
}

/// 真实 RAW 多帧广角全景接片（特征匹配 + RANSAC + 曝光增益补偿 + 多频金字塔融合 + 自动裁边）。
pub fn stitch_raws_panorama(
    paths: &[PathBuf],
    output_path: &Path,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    let frames = load_linear_frames(paths, max_edge)?;
    let res = merge_stitch(&frames, &PanoOptions::default())?;
    let (written, preview_jpeg) = save_linear_merge_result(&res.image, output_path)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let summary = format!(
        "全景接片完成（{} 帧无缝融合，输出 {}×{}）",
        frames.len(),
        res.image.width,
        res.image.height
    );
    Ok(ComputationalMergeOutput {
        ghost_preview: None,
        aligned_ev: Vec::new(),
        output_path: written,
        width: res.image.width,
        height: res.image.height,
        elapsed_ms,
        summary,
        preview_jpeg,
    })
}

/// 真实 RAW 多帧连拍堆栈降噪（默认 Sigma 剔除均值：降噪同时剔除飞鸟/飞机轨迹与热像素）。
pub fn stack_raws_denoise(
    paths: &[PathBuf],
    output_path: &Path,
    mode: StackMode,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    let frames = load_linear_frames(paths, max_edge)?;
    let opts = StackOptions {
        mode,
        ..StackOptions::default()
    };
    let res = merge_stack(&frames, &opts)?;
    let (written, preview_jpeg) = save_linear_merge_result(&res.image, output_path)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let summary = format!(
        "多帧堆栈降噪完成（{} 帧，模式 {:?}，输出 {}×{}，位移 {:?}）",
        frames.len(),
        mode,
        res.image.width,
        res.image.height,
        res.shifts
    );
    Ok(ComputationalMergeOutput {
        ghost_preview: None,
        aligned_ev: Vec::new(),
        output_path: written,
        width: res.image.width,
        height: res.image.height,
        elapsed_ms,
        summary,
        preview_jpeg,
    })
}

/// 「千图千面」高速异质化批处理结果条目。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeteroItemSummary {
    pub raw_path: PathBuf,
    pub output_path: Option<PathBuf>,
    pub intent: String,
    pub elapsed_ms: f64,
    pub error: Option<String>,
}

/// 「千图千面」整批执行报告。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeteroBatchSummary {
    #[serde(default)]
    pub discovered_count: usize,
    pub total: usize,
    pub succeeded: usize,
    pub failed: usize,
    #[serde(default)]
    pub sidecar_errors: usize,
    pub style_spread_rms: f32,
    pub total_ms: f64,
    pub items: Vec<HeteroItemSummary>,
}

/// 对整个目录的真实 RAW 执行「千图千面」超人类 AI 程序化异质化高速并行批修：
/// 自动提取每张图光学指纹 → 规划专属不重样 `AiProgram` → Rayon 并行渲染 → 原子落盘 `.alba.json` 与成片 JPEG。
#[allow(clippy::too_many_arguments)]
pub fn run_hetero_batch_raws(
    folder: &Path,
    out_dir: &Path,
    taste: TasteBias,
    diversity: f32,
    max_edge: u32,
    limit: Option<usize>,
    save_sidecar: bool,
) -> Result<HeteroBatchSummary> {
    let raws = discover_batch(folder)?;
    run_batch_files(
        raws,
        out_dir,
        taste,
        diversity,
        max_edge,
        limit,
        save_sidecar,
    )
}
pub(crate) fn discover_batch(folder: &Path) -> Result<Vec<PathBuf>> {
    let mut raws: Vec<PathBuf> = std::fs::read_dir(folder)
        .map_err(|e| AlbaError::io(folder, e))?
        .collect::<std::io::Result<Vec<_>>>()
        .map_err(|e| AlbaError::io(folder, e))?
        .into_iter()
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_raw_file(p))
        .collect();
    raws.sort();
    Ok(raws)
}
pub(crate) fn run_batch_files(
    mut raws: Vec<PathBuf>,
    out_dir: &Path,
    taste: TasteBias,
    diversity: f32,
    max_edge: u32,
    limit: Option<usize>,
    save_sidecar: bool,
) -> Result<HeteroBatchSummary> {
    let t0 = Instant::now();
    let discovered_count = raws.len();
    if let Some(n) = limit.filter(|n| *n != 0) {
        raws.truncate(n);
    }
    if raws.is_empty() {
        return Ok(HeteroBatchSummary {
            discovered_count,
            total: 0,
            succeeded: 0,
            failed: 0,
            sidecar_errors: 0,
            style_spread_rms: 0.0,
            total_ms: 0.0,
            items: Vec::new(),
        });
    }

    std::fs::create_dir_all(out_dir).map_err(|e| AlbaError::io(out_dir, e))?;
    let mut opts = DevelopOptions {
        task_class: crate::TaskClass::Background,
        max_long_edge: Some(max_edge.clamp(1, 4096)),
        ..Default::default()
    };
    let budget = alba_hostshare::evaluate_budget(&opts.host_share);
    opts.prefer_gpu = budget.allow_gpu_batch;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(budget.recommended_cpu_threads.max(1))
        .build()
        .map_err(|e| AlbaError::Render(e.to_string()))?;
    // 仅留指纹和小配方，内嵌预览缺失时才解 RAW。
    let fps: Vec<_> = raws
        .iter()
        .map(|p| {
            pool.install(|| {
                let mut fp = PhotoFingerprint::extract(&photo_proxy(p)?)?;
                fp.capture_hour = alba_cull::read_exif_summary(p)
                    .capture_time_raw
                    .and_then(|dt| dt.get(11..13)?.parse().ok());
                Ok::<_, AlbaError>(fp)
            })
        })
        .collect();
    let planner = HeterogeneousStylePlanner { taste, diversity };
    let mut history = Vec::new();
    let plans: Vec<_> = fps
        .into_iter()
        .enumerate()
        .map(|(i, f)| {
            f.map(|fp| {
                let plan = planner.plan_single(i, &fp, &history);
                history.push(plan.archetype);
                let mut recipe =
                    AlbaEditRecipe::new(AssetId::default(), crate::new_recipe_id("hetero"));
                recipe.global = plan.global;
                recipe.label = format!("千图千面 · {}", plan.intent);
                recipe.provenance.author = alba_model::EditAuthor::AiSystem2;
                (recipe, plan.program, plan.intent)
            })
        })
        .collect();
    let mut items = Vec::with_capacity(raws.len());
    let mut sidecar_errors = 0;
    // 只保留一帧在途 RAW，行级并行使用资源管家给出的 CPU 预算。
    let report = run_heterogeneous_stream(
        &raws,
        1,
        |idx, path| {
            pool.install(|| {
                let (recipe, program, _) = plans[idx]
                    .as_ref()
                    .map_err(|e| AlbaError::Decode(e.to_string()))?;
                let image = crate::develop_raw_to_linear(path, recipe, &opts)?;
                Ok((image, program.clone()))
            })
        },
        |idx, img, rep| {
            let raw = &raws[idx];
            let mut item = HeteroItemSummary {
                raw_path: raw.clone(),
                output_path: None,
                intent: String::new(),
                elapsed_ms: rep.elapsed_ms,
                error: rep.error.clone(),
            };
            if let Ok((recipe, program, intent)) = &plans[idx] {
                item.intent = intent.clone();
                if let Some(linear) = img {
                    let start = Instant::now();
                    let result = pool.install(|| -> Result<PathBuf> {
                        let stem = raw.file_stem().unwrap_or_default().to_string_lossy();
                        let dst = out_dir.join(format!("{stem}_alba_ai.jpg"));
                        let rgb = finish_rgb8(&linear, &recipe.global);
                        let jpeg = encode_rgb8_jpeg(&rgb, linear.width, linear.height, 92)?;
                        alba_export::write_bytes_noclobber(&dst, &jpeg)
                    });
                    match result {
                        Err(e) => item.error = Some(e.to_string()),
                        Ok(p) => {
                            item.output_path = Some(p);
                            if save_sidecar {
                                let mut r = recipe.clone();
                                let saved = serde_json::to_value(program)
                                    .map_err(AlbaError::from)
                                    .and_then(|v| {
                                        r.extra.insert("ai_program".into(), v);
                                        write_sidecar_atomic(raw, &r)
                                    });
                                if let Err(e) = saved {
                                    sidecar_errors += 1;
                                    item.error = Some(format!("侧车保存失败：{e}"));
                                }
                            }
                        }
                    }
                    item.elapsed_ms += start.elapsed().as_secs_f64() * 1000.;
                }
            }
            items.push(item);
        },
    )?;
    let succeeded = items
        .iter()
        .filter(|i| i.error.is_none() && i.output_path.is_some())
        .count();
    Ok(HeteroBatchSummary {
        discovered_count,
        total: items.len(),
        succeeded,
        failed: items.len() - succeeded,
        sidecar_errors,
        style_spread_rms: report.spread,
        total_ms: t0.elapsed().as_secs_f64() * 1000.,
        items,
    })
}

pub(crate) fn photo_proxy(path: &Path) -> Result<ImageF32> {
    if is_raw_file(path)
        && let Some(preview) = alba_raw::FlashRawDecoder.embedded_preview(path)?
        && let Ok(img) = image::load_from_memory(&preview.jpeg)
    {
        return Ok(alba_hypercompose::from_srgb_rgb8(
            &img.thumbnail(384, 384).into_rgb8(),
        ));
    }
    develop_raw_to_linear(
        path,
        &AlbaEditRecipe::default(),
        &DevelopOptions {
            max_long_edge: Some(384),
            prefer_gpu: false,
            ..Default::default()
        },
    )
}

/// 统计 `AiProgram` 中启用的超人类程序化算子阶段数。
pub fn count_ai_program_stages(p: &AiProgram) -> usize {
    usize::from(p.repair.is_some())
        + usize::from(p.layer.is_some())
        + usize::from(p.transfer.is_some())
        + usize::from(p.warp.is_some())
        + usize::from(p.field.is_some())
        + usize::from(p.rig.is_some())
        + usize::from(p.optics.is_some())
        + usize::from(p.sculpt.is_some())
        + usize::from(p.pixels.is_some())
}

/// 超人类 AI 程序化算子单图执行输出。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiProgramRunOutput {
    pub width: u32,
    pub height: u32,
    pub active_stages: usize,
    pub elapsed_ms: f64,
    pub output_path: Option<PathBuf>,
    pub sidecar_saved: bool,
    pub preview_jpeg: Vec<u8>,
}

/// 对任意 RAW 或位图执行超人类 `AiProgram`（自动衔接 AgX/配方显影、可选无覆盖落盘与 `.alba.json` 持久化）。
pub fn apply_ai_program_to_file(
    path: &Path,
    base_recipe: &AlbaEditRecipe,
    program: &AiProgram,
    max_edge: Option<u32>,
    output_path: Option<&Path>,
    save_sidecar: bool,
) -> Result<AiProgramRunOutput> {
    let t0 = Instant::now();
    let mut recipe = base_recipe.clone();
    let val = serde_json::to_value(program)
        .map_err(|e| AlbaError::Render(format!("序列化 AiProgram 失败：{e}")))?;
    recipe.extra.insert("ai_program".into(), val);

    let (preview_jpeg, width, height) = {
        let opts = DevelopOptions {
            max_long_edge: max_edge,
            prefer_gpu: true,
            ..DevelopOptions::default()
        };
        let dev = develop_raw_to_photo(path, &recipe, &opts)?;
        let edge = max_edge.unwrap_or(dev.image.width.max(dev.image.height));
        let jpeg = crate::engine::encode_jpeg_preview(&dev, edge, 90)?;
        (jpeg, dev.image.width, dev.image.height)
    };
    let written = if let Some(out) = output_path {
        let dst = alba_export::write_bytes_noclobber(out, &preview_jpeg)?;
        Some(dst)
    } else {
        None
    };

    let sidecar_saved = if save_sidecar && is_raw_file(path) {
        write_sidecar_atomic(path, &recipe)?;
        true
    } else {
        false
    };

    Ok(AiProgramRunOutput {
        width,
        height,
        active_stages: count_ai_program_stages(program),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        output_path: written,
        sidecar_saved,
        preview_jpeg,
    })
}
