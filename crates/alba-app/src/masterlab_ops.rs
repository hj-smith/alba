//! Alba（晨曦）L4 MasterLab 次世代光学物理、深度逆向调色、组图策展、Ultra HDR 增益图与联机暗房编排层。
//!
//! 将 L3 `alba-masterlab` 的五大纯 Rust 核心引擎统一接到真实 RAW/位图管线，供桌面端、CLI、MCP 与移动端共用。

use std::path::{Path, PathBuf};
use std::time::Instant;

use alba_color::matrix;
use alba_masterlab::{
    AnamorphicFlare, BokehKernel, ContinuityCorrection, CrossbreedWeights, CuratedStory,
    DeepReverseGrade, DepthSource, FilmPreset, FlareTint, FrameStats, LookCrossbreeder,
    LookVariant, PhotoMeta, PrintCondition, ProofTarget, ReversedGradeReport,
    SeriesColorContinuity, SeriesReference, SoftProofEngine, SpectralFilmLab, StoryAutoCurator,
    SyntheticApertureBokeh, UltraHdrConfig, WatchConfig, WatchFolderEngine, WatchHandle,
    encode_ultra_hdr_jpeg, generate_six_look_variants, render_sdr_base,
};
use alba_model::{AlbaEditRecipe, AlbaError, Extra, ImageF32, RawDecoder, Result};
use glam::Vec3;
use image::codecs::jpeg::JpegEncoder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::engine::{
    DevelopOptions, develop_raw_to_edited_linear, is_raw_file, write_sidecar_atomic,
};
use crate::hypercompose_ops::load_photo_linear_with_exif;
use alba_export::write_bytes_noclobber;

// ============================================================================
// 1. 光学物理与三层银盐化学胶片实验室（支持非破坏性持久化在 recipe.extra["optical_lab"]）
// ============================================================================

/// 光学物理与三层胶片化学实验配置（可存入 `.alba.json` / `.alba-flow.json` 跨端复现）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct OpticalLabConfig {
    /// 启用三层卤化银胶片显影
    #[serde(alias = "enabled", alias = "film_enabled")]
    pub film_enabled: bool,
    /// `"portra400"` / `"velvia50"` / `"cinestill800t"` / `"hp5"` / `"alba_dawn200"`
    #[serde(alias = "filmStock", alias = "film_preset")]
    pub film_preset: String,
    /// 胶片放印反差系数（0.5..=2.0）
    pub print_contrast: f32,
    /// 启用 DIR 层间色彩抑制矩阵
    pub dir_enabled: bool,
    #[serde(alias = "dir_matrix_strength")]
    pub dir_matrix_strength: f32,
    #[serde(alias = "layer_tone")]
    pub layer_tone: [alba_masterlab::LayerTone; 3],
    #[serde(alias = "focus_point_xy")]
    pub focus_point_xy: Option<[f32; 2]>,
    #[serde(alias = "focus_depth")]
    pub focus_depth: f32,
    #[serde(alias = "focus_band")]
    pub focus_band: f32,
    /// 颗粒倍增（0.0 = 无颗粒，1.0 = 经典原味，2.0 = 粗颗粒）
    pub grain_scale: f32,
    /// 启用胶片红橙防晕层光晕
    pub halation_enabled: bool,
    pub halation_strength: f32,

    /// 启用物理线性合成光圈散景
    pub bokeh_enabled: bool,
    /// `"circular"` / `"polygon"` / `"swirl"` / `"soap_bubble"`
    pub bokeh_kernel: String,
    /// 多边形叶片数（5..=11）
    pub bokeh_blades: u8,
    /// 最大弥散圆半径（像素，2..=28）
    pub bokeh_max_radius_px: f32,
    /// 合焦主体中心（归一化 `[x, y]`）
    pub bokeh_focus_center: [f32; 2],
    /// 合焦清晰半径（归一化 `0.08..=0.6`）
    pub bokeh_focus_radius: f32,

    /// 启用 2× 变形宽银幕镜头水平拉丝炫光
    pub flare_enabled: bool,
    /// `"blue_cyan"` / `"warm_amber"`
    pub flare_tint: String,
    pub flare_threshold: f32,
    pub flare_strength: f32,
    pub flare_length_rel: f32,

    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for OpticalLabConfig {
    fn default() -> Self {
        Self {
            film_enabled: false,
            film_preset: "alba_dawn200".into(),
            print_contrast: 1.0,
            dir_enabled: true,
            dir_matrix_strength: 1.,
            layer_tone: Default::default(),
            focus_point_xy: None,
            focus_depth: 0.,
            focus_band: 0.08,
            grain_scale: 1.0,
            halation_enabled: false,
            halation_strength: 0.68,
            bokeh_enabled: false,
            bokeh_kernel: "circular".into(),
            bokeh_blades: 7,
            bokeh_max_radius_px: 10.0,
            bokeh_focus_center: [0.5, 0.5],
            bokeh_focus_radius: 0.24,
            flare_enabled: false,
            flare_tint: "blue_cyan".into(),
            flare_threshold: 0.85,
            flare_strength: 0.48,
            flare_length_rel: 0.24,
            extra: Extra::new(),
        }
    }
}

impl OpticalLabConfig {
    pub fn is_empty(&self) -> bool {
        !self.film_enabled && !self.bokeh_enabled && !self.flare_enabled
    }
}

/// 在场景线性 Rec.2020 空间依次执行：线性光圈散景 → 2× 变形拉丝炫光 → 三层银盐胶片显影。
pub fn apply_optical_lab_linear(img: &ImageF32, cfg: &OpticalLabConfig) -> Result<ImageF32> {
    apply_optical_lab_with_depth(img, cfg, None)
}
/// 有深度图时按像素深度渲染，否则明确使用径向模拟景深。
pub fn apply_optical_lab_with_depth(
    img: &ImageF32,
    cfg: &OpticalLabConfig,
    depth_map: Option<&[f32]>,
) -> Result<ImageF32> {
    if cfg.is_empty() {
        return Ok(img.clone());
    }
    let mut cur = img.clone();

    if cfg.bokeh_enabled {
        let w = cur.width as usize;
        let h = cur.height as usize;
        let cx = cfg.bokeh_focus_center[0].clamp(0.0, 1.0);
        let cy = cfg.bokeh_focus_center[1].clamp(0.0, 1.0);
        let fr = cfg.bokeh_focus_radius.clamp(0.05, 0.85);
        // 构造独立于焦平面的归一化深度图
        let radial;
        let depth = if let Some(d) = depth_map {
            d
        } else {
            let mut mask = vec![0.0f32; w * h];
            mask.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                let v = y as f32 / (h.max(2) - 1) as f32;
                for (x, dst) in row.iter_mut().enumerate() {
                    let u = x as f32 / (w.max(2) - 1) as f32;
                    let d = ((u - cx).powi(2) + (v - cy).powi(2)).sqrt();
                    let t = ((d - fr) / (fr * 0.9 + 0.08)).clamp(0.0, 1.0);
                    // 主体处为 0，远景深度为 1
                    *dst = t * t * (3.0 - 2.0 * t);
                }
            });
            radial = mask;
            &radial
        };
        let kernel = match cfg.bokeh_kernel.to_ascii_lowercase().as_str() {
            "polygon" => BokehKernel::Polygon {
                blades: cfg.bokeh_blades.clamp(5, 11),
            },
            "swirl" | "petzval" | "swirl_petzval" => BokehKernel::SwirlPetzval { swirl: 0.65 },
            "soap_bubble" | "bubble" => BokehKernel::SoapBubbleRing { rim: 0.75 },
            _ => BokehKernel::Circular,
        };
        let bokeh = SyntheticApertureBokeh {
            kernel,
            focus_depth: cfg.focus_depth.clamp(0., 1.),
            focus_band: cfg.focus_band.clamp(0., 1.),
            focus_point_xy: cfg.focus_point_xy,
            blur_px_per_depth: cfg.bokeh_max_radius_px.clamp(2.0, 28.0) * 1.4,
            max_radius_px: cfg.bokeh_max_radius_px.clamp(2.0, 28.0),
            occlusion: true,
            ..Default::default()
        };
        cur = bokeh.render(&cur, DepthSource::DepthMap(depth))?;
    }

    if cfg.flare_enabled {
        let tint = match cfg.flare_tint.to_ascii_lowercase().as_str() {
            "warm" | "amber" | "warm_amber" => FlareTint::WarmAmber,
            _ => FlareTint::BlueCyan,
        };
        let flare = AnamorphicFlare {
            threshold: cfg.flare_threshold.clamp(0.15, 2.5),
            streak_strength: cfg.flare_strength.clamp(0.0, 1.5),
            streak_length_rel: cfg.flare_length_rel.clamp(0.05, 0.7),
            tint,
            ..Default::default()
        };
        cur = flare.apply(&cur)?;
    }

    if cfg.film_enabled {
        let mut lab = SpectralFilmLab::from_preset(
            FilmPreset::from_name(&cfg.film_preset).unwrap_or(FilmPreset::AlbaDawn200Chem),
        );
        lab.dir_enabled = cfg.dir_enabled;
        lab.layer_tone = cfg.layer_tone;
        lab.dir_matrix_strength = cfg.dir_matrix_strength.clamp(0., 1.);
        lab.grain_enabled = cfg.grain_scale > 0.01;
        lab.chemistry.print_contrast =
            (lab.chemistry.print_contrast * cfg.print_contrast.clamp(0.5, 2.0)).clamp(0.4, 2.5);
        for g in &mut lab.chemistry.grain {
            g.amount *= cfg.grain_scale.clamp(0.0, 3.0);
        }
        if cfg.halation_enabled {
            lab.chemistry.halation.enabled = true;
            lab.chemistry.halation.strength = cfg.halation_strength.clamp(0.0, 1.5);
        } else if lab
            .chemistry
            .extra
            .get("print_split")
            .and_then(|v| v.as_str())
            != Some("tungsten")
        {
            lab.chemistry.halation.enabled = false;
        }
        cur = lab.develop(&cur)?;
    }

    Ok(cur)
}

fn encode_proof_jpeg(linear: &ImageF32, quality: u8) -> Result<Vec<u8>> {
    let rgb8 = alba_hypercompose::to_srgb_rgb8(linear).into_raw();
    let mut buf = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut buf, quality.clamp(55, 98));
    enc.encode(
        &rgb8,
        linear.width,
        linear.height,
        image::ExtendedColorType::Rgb8,
    )
    .map_err(|e| AlbaError::Render(format!("JPEG 编码失败：{e}")))?;
    Ok(buf)
}

/// 光学实验预览/落盘结果。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpticalPreviewOutput {
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub output_path: Option<PathBuf>,
    pub sidecar_saved: bool,
    pub preview_jpeg: Vec<u8>,
    pub summary: String,
}

/// 在真实 RAW 或常规位图上执行光学物理实验（三层胶片 / 线性散景 / 变形炫光）并可选持久化至 `.alba.json`。
pub fn run_optical_lab_file(
    path: &Path,
    base_recipe: &AlbaEditRecipe,
    cfg: &OpticalLabConfig,
    max_edge: Option<u32>,
    output_path: Option<&Path>,
    save_sidecar: bool,
) -> Result<OpticalPreviewOutput> {
    let t0 = Instant::now();
    let mut r = base_recipe.clone();
    r.extra
        .insert("optical_lab".into(), serde_json::to_value(cfg)?);
    let photo = crate::develop_raw_to_photo(
        path,
        &r,
        &DevelopOptions {
            max_long_edge: max_edge,
            ..Default::default()
        },
    )?;
    let preview_jpeg = crate::encode_jpeg_preview(&photo, 0, 92)?;
    let processed = &photo.image;
    let written = output_path
        .map(|out| write_bytes_noclobber(out, &preview_jpeg))
        .transpose()?;
    let sidecar_saved = if save_sidecar && is_raw_file(path) {
        write_sidecar_atomic(path, &r)?;
        true
    } else {
        false
    };

    let mut active = Vec::new();
    if cfg.film_enabled {
        active.push(format!("胶片({})", cfg.film_preset));
    }
    if cfg.bokeh_enabled {
        active.push(format!(
            "径向模拟散景({} {:.0}px)",
            cfg.bokeh_kernel, cfg.bokeh_max_radius_px
        ));
    }
    if cfg.flare_enabled {
        active.push(format!("2×变形炫光({})", cfg.flare_tint));
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let summary = format!(
        "光学物理实验室完成 [{}]（{}×{}，{:.0} ms{}）",
        if active.is_empty() {
            "直通".into()
        } else {
            active.join(" + ")
        },
        processed.width,
        processed.height,
        elapsed_ms,
        if sidecar_saved {
            "，已写入 .alba.json"
        } else {
            ""
        }
    );

    Ok(OpticalPreviewOutput {
        width: processed.width,
        height: processed.height,
        elapsed_ms,
        output_path: written,
        sidecar_saved,
        preview_jpeg,
        summary,
    })
}

// ============================================================================
// 2. 深度白盒逆向调色（DeepReverseGrade）+ 基因杂交 + 6 流派光桌
// ============================================================================

/// 从磁盘任意参考图（以及可选的成对源图）反演完整可编辑白盒 `AlbaEditRecipe`。
pub fn reverse_grade_from_path(
    reference_path: &Path,
    source_hint_path: Option<&Path>,
) -> Result<ReversedGradeReport> {
    let (ref_lin, _) = load_photo_linear_with_exif(reference_path, Some(1024))?;
    let src_lin = match source_hint_path {
        Some(p) => Some(load_photo_linear_with_exif(p, Some(1024))?.0),
        None => None,
    };
    DeepReverseGrade::analyze(&ref_lin, src_lin.as_ref())
}

/// 直接从内存图片字节反演白盒配方（专供手机端分享灵感入库时毫秒级自动拆解白盒基因！）。
pub fn reverse_grade_from_bytes(image_bytes: &[u8]) -> Result<ReversedGradeReport> {
    let mut dyn_img = image::load_from_memory(image_bytes)
        .map_err(|e| AlbaError::Decode(format!("逆向调色解码参考图失败：{e}")))?;
    if dyn_img.width().max(dyn_img.height()) > 768 {
        dyn_img = dyn_img.thumbnail(768, 768);
    }
    let rgb = dyn_img.to_rgb8();
    let lin = alba_hypercompose::from_srgb_rgb8(&rgb);
    DeepReverseGrade::analyze(&lin, None)
}

/// 将 `ReversedGradeReport` 提炼为供移动端/桌面卡片展示与一键套用的紧凑白盒摘要 JSON。
pub fn reversed_report_to_compact_json(rep: &ReversedGradeReport) -> serde_json::Value {
    let g = &rep.recipe.global;
    json!({
        "exposure_ev": (g.exposure_ev * 100.0).round() / 100.0,
        "contrast": g.contrast.round(),
        "highlights": g.highlights.round(),
        "shadows": g.shadows.round(),
        "whites": g.whites.round(),
        "blacks": g.blacks.round(),
        "temperature_k": g.temperature_k.unwrap_or(5500.0).round(),
        "tint": g.tint.unwrap_or(0.0).round(),
        "vibrance": g.vibrance.round(),
        "saturation": g.saturation.round(),
        "black_lift_pct": (rep.tone.black_lift_pct * 10.0).round() / 10.0,
        "clarity": rep.detail.clarity.round(),
        "grain_amount": rep.detail.grain_amount.round(),
        "shadow_hue": rep.color_grading.shadows.hue_deg.round(),
        "shadow_chroma": rep.color_grading.shadows.chroma.round(),
        "highlight_hue": rep.color_grading.highlights.hue_deg.round(),
        "highlight_chroma": rep.color_grading.highlights.chroma.round(),
        "summary": rep.summary,
        "paired": rep.paired,
        "fit_delta_e": rep.fit_delta_e,
        "residual_delta_e":rep.residual_delta_e,"residual_ciede2000":rep.residual_ciede2000,
        "palette_hex":rep.palette_hex,"palette_share":rep.palette_share,
        "global":g,"tone_curve":g.tone_curve,"hsl":g.hsl,"color_grading":g.color_grading,"recipe":rep.recipe,
    })
}

/// 2–4 份白盒配方三轴独立基因杂交（Tone / Color / Detail）。
pub fn crossbreed_recipes(
    parents: &[AlbaEditRecipe],
    tone_weights: Vec<f32>,
    color_weights: Vec<f32>,
    detail_weights: Vec<f32>,
    label: &str,
) -> Result<AlbaEditRecipe> {
    let mut child = LookCrossbreeder::default().crossbreed(
        parents,
        &CrossbreedWeights {
            tone_weights,
            color_weights,
            detail_weights,
            extra: Extra::new(),
        },
    )?;
    if !label.trim().is_empty() {
        child.label = label.to_owned();
    }
    Ok(child)
}

/// 一键派生 6 大美学流派变体。
pub fn six_look_variants(base: &AlbaEditRecipe) -> Vec<LookVariant> {
    generate_six_look_variants(base)
}

// ============================================================================
// 3. 跨机位组图光影连续性统一 & 叙事自动策展
// ============================================================================

/// 单张组图光影统一补偿摘要。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeriesFrameCorrectionItem {
    pub path: PathBuf,
    pub exposure_ev: f32,
    pub temperature_mired_delta: f32,
    pub tint_shift: f32,
    pub contrast_delta: f32,
    pub blacks_delta: f32,
    pub sidecar_written: bool,
}

/// 跨机位系列组图光影统一报告。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeriesContinuityReport {
    pub total: usize,
    pub elapsed_ms: f64,
    pub items: Vec<SeriesFrameCorrectionItem>,
    pub summary: String,
}

/// 对一组真实 RAW / 照片并行提取鲁棒统计，计算每张的曝光/白平衡/反差/黑位补偿，并可选自动写入 `.alba.json`。
pub fn harmonize_series_files(
    paths: &[PathBuf],
    reference_index: Option<usize>,
    write_sidecars: bool,
) -> Result<SeriesContinuityReport> {
    let t0 = Instant::now();
    if paths.len() < 2 {
        return Err(AlbaError::Unsupported(
            "组图连续性对齐至少需要 2 张照片".into(),
        ));
    }
    let stats: Result<Vec<FrameStats>> = paths
        .par_iter()
        .map(|p| {
            let (lin, _) = load_photo_linear_with_exif(p, Some(512))?;
            FrameStats::from_image(p.display().to_string(), &lin)
        })
        .collect();
    let stats = stats?;

    let engine = SeriesColorContinuity {
        reference: match reference_index {
            Some(index) => SeriesReference::Frame { index },
            None => SeriesReference::GroupRobust,
        },
        ..Default::default()
    };
    let corrections: Vec<ContinuityCorrection> = engine.compute(&stats)?;
    let mut items = Vec::with_capacity(paths.len());
    for (p, c) in paths.iter().zip(&corrections) {
        let mut sidecar_written = false;
        if write_sidecars && is_raw_file(p) {
            let mut r = crate::engine::branch_from_head(p, "series")?;
            r.label = "组图光影连续性统一".into();
            c.apply_to_recipe(&mut r, 5500.0);
            write_sidecar_atomic(p, &r)?;
            sidecar_written = true;
        }
        items.push(SeriesFrameCorrectionItem {
            path: p.clone(),
            exposure_ev: c.exposure_ev,
            temperature_mired_delta: c.temperature_shift_mired,
            tint_shift: c.tint_shift,
            contrast_delta: c.recipe_contrast_delta,
            blacks_delta: c.recipe_blacks_delta,
            sidecar_written,
        });
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let max_ev = items
        .iter()
        .map(|i| i.exposure_ev.abs())
        .fold(0.0f32, f32::max);
    let summary = format!(
        "已完成 {} 张跨机位组图光影统一（最大曝光校正 {:.2} EV，耗时 {:.0} ms）",
        items.len(),
        max_ev,
        elapsed_ms
    );
    Ok(SeriesContinuityReport {
        total: items.len(),
        elapsed_ms,
        items,
        summary,
    })
}

/// 从真实图像提取 `StoryAutoCurator` 所需的清晰度、边缘密度、OkLab 9 桶色彩直方图与拍摄时间戳。
fn extract_photo_meta_for_curator(path: &Path) -> Result<PhotoMeta> {
    let lin = crate::pro_ops::photo_proxy(path)?;
    let w = lin.width as usize;
    let h = lin.height as usize;
    let m_xyz = matrix::xyz();
    let mut hist = vec![0.0f32; 9];
    let mut grad_sum = 0.0f64;
    let mut edge_cnt = 0usize;
    let mut lumas = vec![0.0f32; w * h];
    for (luma_dst, p) in lumas.iter_mut().zip(lin.data.as_chunks::<3>().0) {
        let v = Vec3::new(p[0].max(0.0), p[1].max(0.0), p[2].max(0.0));
        *luma_dst = 0.2627 * v.x + 0.6780 * v.y + 0.0593 * v.z;
        let lab = matrix::xyz_to_lab(m_xyz * v);
        let c = (lab.y * lab.y + lab.z * lab.z).sqrt();
        if c < 0.03 {
            hist[0] += 1.0;
        } else {
            let deg = lab.z.atan2(lab.y).to_degrees().rem_euclid(360.0);
            let bin = ((deg / 45.0).floor() as usize).min(7);
            hist[1 + bin] += 1.0;
        }
    }
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let gx = (lumas[y * w + x + 1] - lumas[y * w + x - 1]).abs();
            let gy = (lumas[(y + 1) * w + x] - lumas[(y - 1) * w + x]).abs();
            let g = (gx * gx + gy * gy).sqrt();
            grad_sum += g as f64;
            if g > 0.04 {
                edge_cnt += 1;
            }
        }
    }
    let inner = (w.saturating_sub(2) * h.saturating_sub(2)).max(1) as f64;
    let sharpness = ((grad_sum / inner) * 14.0).clamp(0.0, 1.0) as f32;
    let edge_density = (edge_cnt as f64 / inner).clamp(0.0, 1.0) as f32;
    let timestamp_ms = alba_masterlab::read_capture_time_ms(path).unwrap_or(0);
    Ok(PhotoMeta {
        id: path.display().to_string(),
        timestamp_ms,
        sharpness,
        burst_group: None,
        oklab_hist: hist,
        edge_density,
        extra: Extra::new(),
    })
}

/// 叙事自动策展（连拍去重 + 开篇大景 → 细节过渡 → 色彩高潮 → 静谧收尾）。
pub fn curate_story_files(paths: &[PathBuf], target_count: usize) -> Result<CuratedStory> {
    if paths.is_empty() {
        return Err(AlbaError::Unsupported("策展输入文件列表为空".into()));
    }
    let metas: Result<Vec<PhotoMeta>> = paths
        .par_iter()
        .map(|p| extract_photo_meta_for_curator(p))
        .collect();
    let mut metas = metas?;
    let raws: Vec<_> = paths.iter().filter(|p| is_raw_file(p)).cloned().collect();
    if !raws.is_empty() {
        let batch = alba_cull::cull_raw_batch(&raws, &Default::default())?;
        for (meta, item) in metas
            .iter_mut()
            .zip(paths)
            .filter(|(_, p)| is_raw_file(p))
            .map(|(m, _)| m)
            .zip(batch.items)
        {
            meta.burst_group = item.report.burst_group;
        }
    }
    StoryAutoCurator::default().curate(&metas, target_count.clamp(1, paths.len()))
}

// ============================================================================
// 4. Ultra HDR Gain Map（ISO 21496-1 / XMP MPF）& 实时印刷软打样
// ============================================================================

/// 导出真正的 ISO 21496-1 / XMP MPF Ultra HDR Gain Map JPEG（高光峰值在 HDR 屏点亮，SDR 屏 100% 兼容）。
pub fn export_ultra_hdr_raw(
    raw_path: &Path,
    recipe: &AlbaEditRecipe,
    output_path: &Path,
    dev_opts: &DevelopOptions,
    quality: u8,
    long_edge_px: Option<u32>,
) -> Result<(PathBuf, u32, u32, f32, f64)> {
    let t0 = Instant::now();
    let mut opts = dev_opts.clone();
    if let Some(edge) = long_edge_px {
        opts.max_long_edge = Some(edge);
    }
    let linear = develop_raw_to_edited_linear(raw_path, recipe, &opts)?;
    let info = if is_raw_file(raw_path) {
        alba_raw::FlashRawDecoder.probe(raw_path)?
    } else {
        Default::default()
    };
    let metadata = alba_export::ExportOptions {
        exif: Some(crate::engine::export_exif(&info)),
        ..Default::default()
    }
    .merged_exif();
    let exif_tiff = metadata
        .map(|m| m.encode())
        .transpose()
        .map_err(|e| AlbaError::Render(e.to_string()))?;
    let sdr_rgb8 = render_sdr_base(&linear)?;
    let cfg = UltraHdrConfig {
        base_quality: quality.clamp(65, 98),
        gainmap_quality: quality.clamp(70, 96),
        gainmap_scale: if linear.width.max(linear.height) > 3000 {
            2
        } else {
            1
        },
        write_iso21496: true,
        exif_tiff,
        embed_srgb_icc: true,
        hdr_headroom: Some(
            recipe
                .extra
                .get("hdr_headroom")
                .and_then(|v| v.as_f64())
                .unwrap_or(3.)
                .clamp(2., 4.) as f32,
        ),
        ..Default::default()
    };
    let out = encode_ultra_hdr_jpeg(&linear, &sdr_rgb8, &cfg)?;
    let target = write_bytes_noclobber(output_path, &out.jpeg)?;
    Ok((
        target,
        linear.width,
        linear.height,
        out.peak_hdr_luminance,
        t0.elapsed().as_secs_f64() * 1000.0,
    ))
}

/// 软打样与超色域警告输出。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoftProofPreviewOutput {
    pub target: String,
    pub width: u32,
    pub height: u32,
    pub out_of_gamut_pixels: usize,
    pub out_of_gamut_ratio: f32,
    pub max_delta_e: f32,
    pub mean_delta_e_oog: f32,
    pub black_clipped_ratio: f32,
    pub elapsed_ms: f64,
    pub proof_jpeg: Vec<u8>,
    pub warning_overlay_jpeg: Vec<u8>,
}

/// 实时计算目标色域/印刷纸软打样与超色域洋红警告图。
pub fn soft_proof_file(
    path: &Path,
    recipe: &AlbaEditRecipe,
    target_name: &str,
    max_edge: Option<u32>,
) -> Result<SoftProofPreviewOutput> {
    let target = match target_name.to_ascii_lowercase().as_str() {
        "display-p3" | "display_p3" | "p3" => ProofTarget::DisplayP3,
        "adobe-rgb" | "adobe_rgb" | "adobergb" => ProofTarget::AdobeRgb,
        "print" | "fine-art" | "cmyk" | "paper" => ProofTarget::Print(PrintCondition::default()),
        "srgb" => ProofTarget::Srgb,
        _ => {
            return Err(AlbaError::Unsupported(format!(
                "未知目标色域 {target_name}"
            )));
        }
    };
    proof_with_target(path, recipe, target, target_name, max_edge)
}
pub type OpticalLabParams = OpticalLabConfig;
pub type SoftProofSpace = ProofTarget;
pub type SoftProofOutput = SoftProofPreviewOutput;
pub fn compute_soft_proof_with_layers(
    path: &Path,
    recipe: &AlbaEditRecipe,
    optical_lab: Option<&OpticalLabParams>,
    ai_program: Option<&alba_ai_ops::AiProgram>,
    target_space: SoftProofSpace,
    max_edge: u32,
) -> Result<SoftProofOutput> {
    let mut recipe = recipe.clone();
    if let Some(cfg) = optical_lab {
        recipe
            .extra
            .insert("optical_lab".into(), serde_json::to_value(cfg)?);
    }
    if let Some(program) = ai_program {
        recipe
            .extra
            .insert("ai_program".into(), serde_json::to_value(program)?);
    }
    let name = match target_space {
        ProofTarget::Srgb => "srgb",
        ProofTarget::DisplayP3 => "display-p3",
        ProofTarget::AdobeRgb => "adobe-rgb",
        ProofTarget::Print(_) => "print",
    };
    proof_with_target(path, &recipe, target_space, name, Some(max_edge))
}
fn proof_with_target(
    path: &Path,
    recipe: &AlbaEditRecipe,
    target: ProofTarget,
    target_name: &str,
    max_edge: Option<u32>,
) -> Result<SoftProofPreviewOutput> {
    let t0 = Instant::now();
    let lin = crate::engine::proof_input(
        path,
        recipe,
        &DevelopOptions {
            max_long_edge: max_edge.or(Some(1440)),
            ..Default::default()
        },
    )?;
    let engine = SoftProofEngine::new(target);
    let res = engine.proof(&lin)?;
    let proof_jpeg = encode_proof_jpeg(&res.proof, 90)?;

    // 生成叠加半透明洋红超色域警示的预览图
    let mut overlay = res.proof.clone();
    overlay
        .data
        .par_chunks_exact_mut(3)
        .zip(res.gamut_mask.par_iter())
        .for_each(|(px, &m)| {
            if m > 0 {
                px[0] = px[0] * 0.35 + 0.92 * 0.65;
                px[1] = px[1] * 0.35 + 0.08 * 0.65;
                px[2] = px[2] * 0.35 + 0.62 * 0.65;
            }
        });
    let warning_overlay_jpeg = encode_proof_jpeg(&overlay, 90)?;

    Ok(SoftProofPreviewOutput {
        target: target_name.to_owned(),
        width: res.proof.width,
        height: res.proof.height,
        out_of_gamut_pixels: res.out_of_gamut_pixels,
        out_of_gamut_ratio: res.out_of_gamut_ratio,
        max_delta_e: res.max_delta_e,
        mean_delta_e_oog: res.mean_delta_e_oog,
        black_clipped_ratio: res.black_clipped_ratio,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        proof_jpeg,
        warning_overlay_jpeg,
    })
}

// ============================================================================
// 5. 联机拍摄与热文件夹全自动暗房引擎
// ============================================================================

pub fn validate_watch_export_format(format: &str) -> Result<()> {
    crate::pro_ops::export_extension(format).map(|_| ())
}
/// 启动非阻塞联机热文件夹全自动暗房（自动对新稳定 RAW 套用统一工作流并落盘成片与 `.alba.json`）。
pub fn start_watch_folder_darkroom(
    input_dir: PathBuf,
    output_dir: PathBuf,
    workflow: crate::workflow::AlbaWorkflow,
    poll_interval_ms: u64,
    ignore_existing: bool,
) -> Result<WatchHandle> {
    validate_watch_export_format(workflow.export_format.as_deref().unwrap_or("jpeg"))?;
    if !input_dir.is_dir() {
        return Err(AlbaError::NotFound(format!(
            "热文件夹不存在：{}",
            input_dir.display()
        )));
    }
    std::fs::create_dir_all(&output_dir).map_err(|e| AlbaError::io(&output_dir, e))?;
    let engine = WatchFolderEngine::new(WatchConfig {
        dir: input_dir,
        poll_interval_ms: poll_interval_ms.clamp(100, 10_000),
        stable_checks: 2,
        extensions: vec![
            "nef".into(),
            "dng".into(),
            "arw".into(),
            "cr2".into(),
            "cr3".into(),
            "raf".into(),
            "orf".into(),
            "rw2".into(),
            "jpg".into(),
            "jpeg".into(),
            "png".into(),
            "tif".into(),
            "tiff".into(),
            "webp".into(),
        ],
        ignore_existing,
        extra: Extra::new(),
    })
    .with_output_dir(&output_dir);
    let output_dir = engine.delivery_dir().unwrap_or(output_dir);
    let file_ext =
        crate::pro_ops::export_extension(workflow.export_format.as_deref().unwrap_or("jpeg"))?;
    engine.start_with_outputs(move |job| {
        let stem = job
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("tethered");
        let out = output_dir.join(format!("{stem}_alba.{file_ext}"));
        let run =
            crate::workflow::run_workflow_on_file(&workflow, &job.path, &out, Some(2560), true)?;
        let message = format!("已出片：{}", run.output_path.display());
        let mut outputs = vec![run.output_path];
        if run.sidecar_saved {
            outputs.push(alba_catalog::sidecar_path_for(&job.path));
        }
        Ok(alba_masterlab::WatchOutcome { message, outputs })
    })
}
