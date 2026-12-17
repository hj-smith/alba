//! Alba（晨曦）L4「从极简拼图到超越极限」4 阶多图融合与超清合成编排层。
//!
//! 统一驱动 `alba-hypercompose`（11 大纯 Rust 多核并行引擎）：
//! - 全多图加载走 Rayon 并行解码，透明支持任意 RAW（NEF/DNG/ARW 等）与常规图像混合输入；
//! - 自动读取真实 RAW EXIF 印刻胶片参数条，并原子无覆盖落盘；
//! - 同时提供快捷函数（供 CLI 快速调用）与全参数精细契约（供桌面旗舰创意工坊与外部 MCP 精细操控）。

use std::path::{Path, PathBuf};
use std::time::Instant;

use alba_hypercompose::{
    BackgroundMode, BestMomentConfig, BestMomentMerge, BlendMode, CompositeLayerInput,
    CompositeLayerParams, CrossMaterialTransfer, DepthParallaxConfig, DepthParallaxFrames,
    DoubleExposure, DoubleExposureConfig, DoubleExposureMode, FitMode, FocusStackConfig,
    FocusStacking, FreeformComposite, FreeformCompositeConfig, GenerativeSuperFusion,
    LayerMaskSpec, MaterialTransferConfig, MaterialTransferMode, MultiFrameSuperRes,
    MultiRefStyleConfig, MultiRefStyleFusion, ParallaxPath, PhotoExifMeta, RegionSelection,
    RetargetConfig, SeamCarvingRetarget, SilhouettePolarity, SimpleGridCollage, SimpleGridConfig,
    StoryCollageComposer, StoryCollageConfig, StoryLayout, StoryPhotoInput, StyleRefInput,
    SuperFusionConfig, SuperResConfig, TemporalBlendConfig, TemporalLightBlend, TemporalMode,
    TimeSliceDirection, WatermarkConfig, to_srgb_rgb8,
};
use alba_model::{
    AlbaEditRecipe, AlbaError, AssetId, ImageF32, RawDecoder, RecipeId, Result, ToneMapper,
};
use alba_pipeline::finish::Finish;
use alba_raw::FlashRawDecoder;
use image::codecs::jpeg::JpegEncoder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::engine::{DevelopOptions, develop_raw_to_linear, is_raw_file};
use crate::pro_ops::ComputationalMergeOutput;

/// 加载任意 RAW 或常规 JPEG/PNG/WebP 到场景线性 Rec.2020 `ImageF32`（同时解析真实 EXIF 供相框印刻）。
pub fn load_photo_linear_with_exif(
    path: &Path,
    max_edge: Option<u32>,
) -> Result<(ImageF32, PhotoExifMeta)> {
    if is_raw_file(path) {
        let neutral = AlbaEditRecipe::new(AssetId::new("hc"), RecipeId::new("hc_lin"));
        let opts = DevelopOptions {
            max_long_edge: max_edge,
            prefer_gpu: true,
            ..DevelopOptions::default()
        };
        let img = develop_raw_to_linear(path, &neutral, &opts)?;
        let decoder = FlashRawDecoder;
        let exif = decoder
            .probe(path)
            .ok()
            .map(|info| PhotoExifMeta {
                camera: format!("{} {}", info.make, info.model).trim().to_owned(),
                lens: info.lens.unwrap_or_default(),
                focal_length_mm: info.focal_length_mm,
                aperture: info.f_number,
                shutter: info.exposure_time_s.map(|s| {
                    if s > 0.0 && s < 0.5 {
                        format!("1/{}", (1.0 / s).round() as u32)
                    } else {
                        format!("{s:.1}s")
                    }
                }),
                iso: info.iso.map(|v| v.round() as u32),
                caption: path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_owned(),
                ..Default::default()
            })
            .unwrap_or_default();
        return Ok((img, exif));
    }

    use image::ImageDecoder;
    let error =
        |e: image::ImageError| AlbaError::Decode(format!("读取图像 {} 失败：{e}", path.display()));
    let mut decoder = image::ImageReader::open(path)
        .map_err(|e| AlbaError::io(path, e))?
        .into_decoder()
        .map_err(error)?;
    let profile = decoder.icc_profile().map_err(error)?;
    let orientation = decoder.orientation().map_err(error)?;
    let mut dyn_img = image::DynamicImage::from_decoder(decoder).map_err(error)?;
    dyn_img.apply_orientation(orientation);
    if let Some(edge) = max_edge
        && dyn_img.width().max(dyn_img.height()) > edge
    {
        dyn_img = dyn_img.thumbnail(edge, edge);
    }
    let rgb = dyn_img.into_rgb32f();
    let (width, height) = rgb.dimensions();
    let mut data = rgb.into_raw();
    if let Some(profile) = profile {
        data = alba_color::icc::decode_rgb(&data, &profile)?;
    } else {
        let to_working = alba_color::matrix::srgb().inverse();
        data.par_chunks_exact_mut(3).for_each(|p| {
            let linear = glam::Vec3::from_slice(p).map(alba_color::lut::decode_srgb);
            p.copy_from_slice(&(to_working * linear).to_array());
        });
    }
    let lin = ImageF32 {
        width,
        height,
        data,
        domain: alba_model::ColorDomain::LinearRec2020,
    };
    let exif = PhotoExifMeta {
        caption: path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_owned(),
        ..Default::default()
    };
    Ok((lin, exif))
}

/// 多核并行加载多张 RAW/图像，大幅缩短拼图、堆栈与时空合成的输入解码等待。
fn load_many_linear_with_exif(
    paths: &[PathBuf],
    max_edge: Option<u32>,
) -> Result<Vec<(ImageF32, PhotoExifMeta)>> {
    paths
        .par_iter()
        .map(|p| load_photo_linear_with_exif(p, max_edge))
        .collect()
}

fn linear_to_jpeg(linear: &ImageF32, use_agx: bool, quality: u8) -> Result<Vec<u8>> {
    let rgb8: Vec<u8> = if use_agx {
        let g = alba_model::GlobalWhiteboxParams {
            tone_mapper: ToneMapper::Agx,
            ..Default::default()
        };
        let rgba: Vec<[f32; 4]> = linear
            .data
            .par_chunks_exact(3)
            .map(|p| [p[0], p[1], p[2], 1.0])
            .collect();
        let out = Finish::new(&g).cpu(&rgba);
        let mut bytes = vec![0u8; out.len() * 3];
        bytes
            .par_chunks_exact_mut(3)
            .zip(out.par_iter())
            .for_each(|(dst, px)| {
                dst[0] = (px[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                dst[1] = (px[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                dst[2] = (px[2].clamp(0.0, 1.0) * 255.0).round() as u8;
            });
        bytes
    } else {
        to_srgb_rgb8(linear).into_raw()
    };
    let mut buf = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut buf, quality.clamp(50, 98));
    enc.encode(
        &rgb8,
        linear.width,
        linear.height,
        image::ExtendedColorType::Rgb8,
    )
    .map_err(|e| AlbaError::Render(format!("JPEG 编码失败：{e}")))?;
    Ok(buf)
}

fn save_hyper_output(
    linear: &ImageF32,
    output_path: &Path,
    use_agx: bool,
    summary: String,
    t0: Instant,
) -> Result<ComputationalMergeOutput> {
    let preview_jpeg = linear_to_jpeg(linear, use_agx, 92)?;
    let target = alba_export::write_bytes_noclobber(output_path, &preview_jpeg)?;
    Ok(ComputationalMergeOutput {
        ghost_preview: None,
        aligned_ev: Vec::new(),
        output_path: target,
        width: linear.width,
        height: linear.height,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        summary,
        preview_jpeg,
    })
}

fn parse_background_mode(name: &str) -> BackgroundMode {
    match name.to_ascii_lowercase().as_str() {
        "auto" | "auto_dominant" => BackgroundMode::AutoDominant,
        "black" | "obsidian" => BackgroundMode::Color {
            rgb: [0.012, 0.012, 0.014],
        },
        "darkroom" | "charcoal" => BackgroundMode::Color {
            rgb: [0.045, 0.046, 0.05],
        },
        "warm_paper" | "ivory" => BackgroundMode::Color {
            rgb: [0.94, 0.92, 0.88],
        },
        _ => BackgroundMode::Color {
            rgb: [0.95, 0.95, 0.94],
        },
    }
}

// ============================================================================
// 全参数精细契约（供旗舰桌面端工坊、AI 工具与 MCP 精细控制）
// ============================================================================

/// 极简网格与长图精细参数。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GridRichConfig {
    /// `"grid"` / `"hstrip"` / `"vstrip"`
    pub mode: String,
    pub rows: u32,
    pub cols: u32,
    pub gap_px: u32,
    pub padding_px: u32,
    pub corner_radius_px: f32,
    /// `"cover"` 或 `"contain"`
    pub fit_mode: String,
    /// `"white"` / `"warm_paper"` / `"darkroom"` / `"black"` / `"auto"`
    pub background: String,
}

impl Default for GridRichConfig {
    fn default() -> Self {
        Self {
            mode: "grid".into(),
            rows: 3,
            cols: 3,
            gap_px: 14,
            padding_px: 20,
            corner_radius_px: 12.0,
            fit_mode: "cover".into(),
            background: "auto".into(),
        }
    }
}

/// 故事画册 / EXIF 胶片相框精细参数。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StoryRichConfig {
    /// `"polaroid"` / `"cinema"` / `"editorial"` / `"hero"`
    pub layout: String,
    pub title: String,
    pub subtitle: String,
    pub watermark_text: Option<String>,
    pub watermark_opacity: f32,
    pub canvas_width: u32,
    pub gap_px: u32,
    pub margin_px: u32,
    pub corner_radius_px: f32,
    pub harmonize: f32,
    pub show_exif_bar: bool,
    /// `None` 按版式自动；或 `"white"` / `"warm_paper"` / `"darkroom"` / `"black"` / `"auto"`
    pub background: Option<String>,
}

impl Default for StoryRichConfig {
    fn default() -> Self {
        Self {
            layout: "polaroid".into(),
            title: "ALBA DAWN EDITION".into(),
            subtitle: String::new(),
            watermark_text: None,
            watermark_opacity: 0.16,
            canvas_width: 1800,
            gap_px: 20,
            margin_px: 48,
            corner_radius_px: 6.0,
            harmonize: 0.28,
            show_exif_bar: true,
            background: None,
        }
    }
}

/// 双重曝光精细参数。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DoubleExposureRichConfig {
    /// `"screen"` / `"lighten"` / `"soft_light"` / `"silhouette"`
    pub mode: String,
    pub secondary_weight: f32,
    /// `"dark"` 或 `"bright"`
    pub silhouette_polarity: String,
    pub silhouette_threshold: f32,
    pub silhouette_edge_blur: f32,
    pub background_leak: f32,
    pub auto_harmonize_oklab: f32,
}

impl Default for DoubleExposureRichConfig {
    fn default() -> Self {
        Self {
            mode: "screen".into(),
            secondary_weight: 0.85,
            silhouette_polarity: "dark".into(),
            silhouette_threshold: 0.28,
            silhouette_edge_blur: 2.5,
            background_leak: 0.06,
            auto_harmonize_oklab: 0.25,
        }
    }
}

/// 多图金字塔无痕拼贴单层精细描述。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FreeformLayerRequest {
    pub path: PathBuf,
    pub name: String,
    pub center: [f32; 2],
    pub scale: [f32; 2],
    pub rotation_deg: f32,
    pub opacity: f32,
    pub edge_feather_px: f32,
    /// `"normal"` / `"screen"` / `"multiply"` / `"soft_light"` / `"linear_dodge"`
    pub blend_mode: String,
    /// `"full"` / `"linear"` / `"radial"` / `"luma"`
    pub mask_kind: String,
    pub mask_start: [f32; 2],
    pub mask_end: [f32; 2],
    pub mask_center: [f32; 2],
    pub mask_radii: [f32; 2],
    pub mask_feather: f32,
    pub luma_low: f32,
    pub luma_high: f32,
    pub mask_invert: bool,
    pub auto_harmonize_oklab: f32,
    pub pyramid_blend_levels: u32,
}

impl Default for FreeformLayerRequest {
    fn default() -> Self {
        Self {
            path: PathBuf::new(),
            name: String::new(),
            center: [0.5, 0.5],
            scale: [1.0, 1.0],
            rotation_deg: 0.0,
            opacity: 0.92,
            edge_feather_px: 4.0,
            blend_mode: "normal".into(),
            mask_kind: "linear".into(),
            mask_start: [0.5, 0.0],
            mask_end: [0.5, 0.65],
            mask_center: [0.5, 0.5],
            mask_radii: [0.35, 0.35],
            mask_feather: 0.35,
            luma_low: 0.35,
            luma_high: 0.95,
            mask_invert: false,
            auto_harmonize_oklab: 0.45,
            pyramid_blend_levels: 5,
        }
    }
}

/// 时空魔法合成精细参数。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TemporalRichConfig {
    /// `"nd1000"` / `"star_trails"` / `"time_slice"` / `"strobe"`
    pub mode: String,
    /// `"left_to_right"` / `"right_to_left"` / `"top_to_bottom"` / `"bottom_to_top"` / `"diagonal"` / `"radial"`
    pub direction: String,
    pub align_frames: bool,
    pub trail_decay: f32,
    pub robust_outlier_sigma: f32,
    pub slice_feather: f32,
    pub strobe_threshold: f32,
    pub strobe_softness: f32,
    pub strobe_stride: usize,
    pub strobe_min_alpha: f32,
}

impl Default for TemporalRichConfig {
    fn default() -> Self {
        Self {
            mode: "nd1000".into(),
            direction: "left_to_right".into(),
            align_frames: false,
            trail_decay: 0.96,
            robust_outlier_sigma: 0.25,
            slice_feather: 0.45,
            strobe_threshold: 0.10,
            strobe_softness: 0.06,
            strobe_stride: 1,
            strobe_min_alpha: 0.65,
        }
    }
}

/// 生成式高频超融精细参数。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SuperFusionRichConfig {
    pub align_max_shift_px: f32,
    pub detail_transplant_strength: f32,
    pub structure_gate: f32,
    pub structure_softness: f32,
    pub color_harmony: f32,
    pub pyramid_levels: u32,
}

impl Default for SuperFusionRichConfig {
    fn default() -> Self {
        Self {
            align_max_shift_px: 8.0,
            detail_transplant_strength: 0.95,
            structure_gate: 0.45,
            structure_softness: 0.25,
            color_harmony: 0.25,
            pyramid_levels: 5,
        }
    }
}

/// 黄金瞬间精细参数。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BestMomentRichConfig {
    pub base_frame: usize,
    pub align_frames: bool,
    pub auto_grid: [u32; 2],
    pub regions: Vec<RegionSelection>,
    pub pyramid_levels: u32,
    pub seam_feather_px: f32,
}

impl Default for BestMomentRichConfig {
    fn default() -> Self {
        Self {
            base_frame: 0,
            align_frames: true,
            auto_grid: [2, 2],
            regions: Vec::new(),
            pyramid_levels: 5,
            seam_feather_px: 2.0,
        }
    }
}

/// 跨素材材质与光学眩光精细参数。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MaterialTransferRichConfig {
    /// `"texture"` / `"flare"` / `"combined"`
    pub mode: String,
    pub texture_strength: f32,
    pub texture_scale_sigma: f32,
    pub monochrome_texture: bool,
    pub luma_gate_low: f32,
    pub luma_gate_high: f32,
    pub flare_strength: f32,
    pub flare_threshold: f32,
    pub flare_bloom_sigma: f32,
    pub harmonize_material: f32,
}

impl Default for MaterialTransferRichConfig {
    fn default() -> Self {
        Self {
            mode: "combined".into(),
            texture_strength: 0.75,
            texture_scale_sigma: 3.0,
            monochrome_texture: true,
            luma_gate_low: 0.04,
            luma_gate_high: 0.92,
            flare_strength: 0.85,
            flare_threshold: 0.55,
            flare_bloom_sigma: 4.5,
            harmonize_material: 0.15,
        }
    }
}

/// 3D 景深微视差序列精细参数。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ParallaxRichConfig {
    pub num_frames: usize,
    /// `"horizontal"` / `"orbit"` / `"dolly_zoom"`
    pub path: String,
    pub max_disparity_px: f32,
    pub focus_plane_depth: f32,
    pub depth_smooth_sigma: f32,
}

impl Default for ParallaxRichConfig {
    fn default() -> Self {
        Self {
            num_frames: 8,
            path: "orbit".into(),
            max_disparity_px: 14.0,
            focus_plane_depth: 0.45,
            depth_smooth_sigma: 4.0,
        }
    }
}

// ============================================================================
// Tier 1：极简拼图、故事画册 EXIF 相框、胶片双重曝光
// ============================================================================

/// Tier 1.1（精细版）：自由 R×C 网格 / 横竖无缝长图，完整支持间距/留白/圆角/适配模式/5 种背景策略。
pub fn compose_simple_grid_rich(
    paths: &[PathBuf],
    output_path: &Path,
    rich: &GridRichConfig,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    if paths.is_empty() {
        return Err(AlbaError::Unsupported("拼图至少需要 1 张照片".into()));
    }
    let loaded = load_many_linear_with_exif(paths, max_edge)?;
    let refs: Vec<&ImageF32> = loaded.iter().map(|(img, _)| img).collect();
    let mut cfg = match rich.mode.to_ascii_lowercase().as_str() {
        "hstrip" | "horizontal" => SimpleGridConfig::horizontal_strip(loaded.len() as u32),
        "vstrip" | "vertical" => SimpleGridConfig::vertical_strip(loaded.len() as u32),
        _ => SimpleGridConfig::grid(rich.rows.max(1), rich.cols.max(1)),
    };
    cfg.gap_px = rich.gap_px;
    cfg.padding_px = rich.padding_px;
    cfg.corner_radius_px = rich.corner_radius_px.max(0.0);
    cfg.fit_mode = match rich.fit_mode.to_ascii_lowercase().as_str() {
        "contain" => FitMode::Contain,
        _ => FitMode::Cover,
    };
    cfg.background = parse_background_mode(&rich.background);
    let res = SimpleGridCollage::compose(&refs, &cfg)?;
    let summary = format!(
        "极简拼图完成（模式 {} · {}×{} · 间距 {}px · 圆角 {:.0}px · {} 张 → {}×{}）",
        rich.mode,
        cfg.rows,
        cfg.cols,
        cfg.gap_px,
        cfg.corner_radius_px,
        loaded.len(),
        res.image.width,
        res.image.height
    );
    save_hyper_output(&res.image, output_path, false, summary, t0)
}

/// Tier 1.1（快捷版）：兼容 CLI 简写调用。
#[allow(clippy::too_many_arguments)]
pub fn compose_simple_grid(
    paths: &[PathBuf],
    output_path: &Path,
    mode: &str,
    rows: u32,
    cols: u32,
    gap_px: u32,
    padding_px: u32,
    corner_radius_px: f32,
    auto_bg: bool,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    compose_simple_grid_rich(
        paths,
        output_path,
        &GridRichConfig {
            mode: mode.to_owned(),
            rows,
            cols,
            gap_px,
            padding_px,
            corner_radius_px,
            fit_mode: "cover".into(),
            background: if auto_bg { "auto" } else { "white" }.into(),
        },
        max_edge,
    )
}

/// Tier 1.2（精细版）：电影三联画 / 杂志画册 / 主图叙事条 / 拍立得·哈苏 EXIF 胶片相框。
pub fn compose_story_collage_rich(
    paths: &[PathBuf],
    output_path: &Path,
    rich: &StoryRichConfig,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    if paths.is_empty() {
        return Err(AlbaError::Unsupported("故事画册至少需要 1 张照片".into()));
    }
    let items = load_many_linear_with_exif(paths, max_edge)?;
    let inputs: Vec<StoryPhotoInput<'_>> = items
        .iter()
        .map(|(img, exif)| StoryPhotoInput {
            image: img,
            exif: exif.clone(),
        })
        .collect();
    let layout = match rich.layout.to_ascii_lowercase().as_str() {
        "editorial" | "grid" => StoryLayout::EditorialGrid,
        "hero" | "strip" => StoryLayout::HeroPlusStrip,
        "polaroid" | "gallery" | "exif" => StoryLayout::PolaroidGallery,
        _ => StoryLayout::CinemaTriptych,
    };
    let mut cfg = StoryCollageConfig {
        layout,
        canvas_width: rich.canvas_width.clamp(800, 6000),
        title: rich.title.clone(),
        subtitle: rich.subtitle.clone(),
        gap_px: rich.gap_px,
        margin_px: rich.margin_px,
        corner_radius_px: rich.corner_radius_px.max(0.0),
        background: rich.background.as_deref().map(parse_background_mode),
        auto_harmonize_strength: rich.harmonize.clamp(0.0, 1.0),
        show_exif_bar: rich.show_exif_bar,
        ..StoryCollageConfig::default()
    };
    if let Some(wm) = rich
        .watermark_text
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        cfg.watermark = WatermarkConfig {
            enabled: true,
            text: wm.to_owned(),
            tiled: false,
            opacity: rich.watermark_opacity.clamp(0.03, 0.8),
            ..WatermarkConfig::default()
        };
    }
    let res = StoryCollageComposer::compose(&inputs, &cfg)?;
    let summary = format!(
        "故事画册拼版完成（版式 {:?}，{} 张，EXIF 像素={}，水印像素={} → {}×{}）",
        layout,
        items.len(),
        res.text_pixels_drawn,
        res.watermark_pixels_drawn,
        res.image.width,
        res.image.height
    );
    save_hyper_output(&res.image, output_path, false, summary, t0)
}

/// Tier 1.2（快捷版）。
#[allow(clippy::too_many_arguments)]
pub fn compose_story_collage(
    paths: &[PathBuf],
    output_path: &Path,
    layout_name: &str,
    title: &str,
    watermark_text: Option<&str>,
    canvas_width: u32,
    harmonize: f32,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    compose_story_collage_rich(
        paths,
        output_path,
        &StoryRichConfig {
            layout: layout_name.to_owned(),
            title: title.to_owned(),
            watermark_text: watermark_text.map(ToOwned::to_owned),
            canvas_width,
            harmonize,
            ..StoryRichConfig::default()
        },
        max_edge,
    )
}

/// Tier 1.3（精细版）：经典胶片双重曝光（支持剪影极性、亮度门限、边缘羽化、外部余韵与 OkLab 调和）。
pub fn compose_double_exposure_rich(
    primary: &Path,
    secondary: &Path,
    output_path: &Path,
    rich: &DoubleExposureRichConfig,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    let pair =
        load_many_linear_with_exif(&[primary.to_path_buf(), secondary.to_path_buf()], max_edge)?;
    let mode = match rich.mode.to_ascii_lowercase().as_str() {
        "lighten" => DoubleExposureMode::Lighten,
        "softlight" | "soft_light" => DoubleExposureMode::SoftLight,
        "silhouette" | "mask" => DoubleExposureMode::SilhouetteMask,
        _ => DoubleExposureMode::Screen,
    };
    let silhouette_polarity = match rich.silhouette_polarity.to_ascii_lowercase().as_str() {
        "bright" | "bright_silhouette" => SilhouettePolarity::BrightSilhouette,
        _ => SilhouettePolarity::DarkSilhouette,
    };
    let cfg = DoubleExposureConfig {
        mode,
        secondary_weight: rich.secondary_weight.clamp(0.0, 1.5),
        silhouette_polarity,
        silhouette_threshold: rich.silhouette_threshold.clamp(0.02, 0.95),
        silhouette_edge_blur: rich.silhouette_edge_blur.clamp(0.0, 20.0),
        background_leak: rich.background_leak.clamp(0.0, 0.5),
        auto_harmonize_oklab: rich.auto_harmonize_oklab.clamp(0.0, 1.0),
        ..DoubleExposureConfig::default()
    };
    let res = DoubleExposure::compose(&pair[0].0, &pair[1].0, None, &cfg)?;
    let summary = format!(
        "胶片双重曝光完成（模式 {:?}，副图权重 {:.2}，剪影覆盖 {:.1}% → {}×{}）",
        mode,
        cfg.secondary_weight,
        res.silhouette_coverage * 100.0,
        res.image.width,
        res.image.height
    );
    save_hyper_output(&res.image, output_path, true, summary, t0)
}

/// Tier 1.3（快捷版）。
pub fn compose_double_exposure(
    primary: &Path,
    secondary: &Path,
    output_path: &Path,
    mode_name: &str,
    secondary_weight: f32,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    compose_double_exposure_rich(
        primary,
        secondary,
        output_path,
        &DoubleExposureRichConfig {
            mode: mode_name.to_owned(),
            secondary_weight,
            ..DoubleExposureRichConfig::default()
        },
        max_edge,
    )
}

// ============================================================================
// Tier 2：多图自由金字塔无痕拼贴、全焦点景深堆栈、时空魔法合成
// ============================================================================

fn parse_blend_mode(name: &str) -> BlendMode {
    match name.to_ascii_lowercase().as_str() {
        "screen" => BlendMode::Screen,
        "multiply" => BlendMode::Multiply,
        "soft_light" | "softlight" => BlendMode::SoftLight,
        "linear_dodge" | "add" => BlendMode::LinearDodge,
        _ => BlendMode::Normal,
    }
}

/// Tier 2.1（精细版）：每层拥有独立仿射位姿、混合模式、4 类软蒙版、OkLab 协方差调和与金字塔层数。
pub fn compose_freeform_rich(
    base_path: &Path,
    layer_specs: &[FreeformLayerRequest],
    output_path: &Path,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    if layer_specs.is_empty() {
        return Err(AlbaError::Unsupported(
            "多图拼贴至少需要 1 张叠加素材".into(),
        ));
    }
    let mut all_paths = Vec::with_capacity(layer_specs.len() + 1);
    all_paths.push(base_path.to_path_buf());
    for l in layer_specs {
        all_paths.push(l.path.clone());
    }
    let loaded = load_many_linear_with_exif(&all_paths, max_edge)?;
    let base = &loaded[0].0;
    let layers: Vec<CompositeLayerInput<'_>> = loaded[1..]
        .iter()
        .zip(layer_specs.iter())
        .enumerate()
        .map(|(idx, ((img, _), spec))| {
            let mask = match spec.mask_kind.to_ascii_lowercase().as_str() {
                "full" => LayerMaskSpec::Full,
                "radial" | "radial_ellipse" => LayerMaskSpec::RadialEllipse {
                    center: spec.mask_center,
                    radii: [spec.mask_radii[0].max(0.05), spec.mask_radii[1].max(0.05)],
                    feather: spec.mask_feather.clamp(0.0, 1.0),
                    invert: spec.mask_invert,
                },
                "luma" | "luma_threshold" => LayerMaskSpec::LumaThreshold {
                    low: spec.luma_low.clamp(0.0, 1.0),
                    high: spec.luma_high.clamp(0.01, 2.0),
                    softness: spec.mask_feather.clamp(0.01, 0.5),
                    invert: spec.mask_invert,
                },
                _ => LayerMaskSpec::LinearGradient {
                    start: spec.mask_start,
                    end: spec.mask_end,
                    invert: spec.mask_invert,
                },
            };
            CompositeLayerInput {
                image: img,
                params: CompositeLayerParams {
                    name: if spec.name.trim().is_empty() {
                        format!("layer_{idx}")
                    } else {
                        spec.name.clone()
                    },
                    center: spec.center,
                    scale: [spec.scale[0].clamp(0.1, 4.0), spec.scale[1].clamp(0.1, 4.0)],
                    rotation_deg: spec.rotation_deg,
                    opacity: spec.opacity.clamp(0.0, 1.0),
                    edge_feather_px: spec.edge_feather_px.max(0.0),
                    blend_mode: parse_blend_mode(&spec.blend_mode),
                    mask,
                    auto_harmonize_oklab: spec.auto_harmonize_oklab.clamp(0.0, 1.0),
                    pyramid_blend_levels: spec.pyramid_blend_levels.clamp(0, 7),
                    ..Default::default()
                },
                external_mask: None,
            }
        })
        .collect();
    let res = FreeformComposite::compose(base, &layers, &FreeformCompositeConfig::default())?;
    let summary = format!(
        "多图金字塔无痕拼贴完成（底图 + {} 独立定制图层，{}×{}）",
        res.applied_layers, res.image.width, res.image.height
    );
    save_hyper_output(&res.image, output_path, true, summary, t0)
}

/// Tier 2.1（快捷版）。
pub fn compose_freeform_layers(
    base_path: &Path,
    overlay_paths: &[PathBuf],
    output_path: &Path,
    harmonize_oklab: f32,
    pyramid_levels: u32,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let specs: Vec<FreeformLayerRequest> = overlay_paths
        .iter()
        .enumerate()
        .map(|(idx, p)| FreeformLayerRequest {
            path: p.clone(),
            name: format!("layer_{idx}"),
            auto_harmonize_oklab: harmonize_oklab,
            pyramid_blend_levels: pyramid_levels,
            ..Default::default()
        })
        .collect();
    compose_freeform_rich(base_path, &specs, output_path, max_edge)
}

/// Tier 2.2：全焦点景深堆栈（自动亚像素对齐 + 多尺度拉普拉斯锐度能量融合）。
pub fn compose_focus_stack(
    paths: &[PathBuf],
    output_path: &Path,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    if paths.len() < 2 {
        return Err(AlbaError::Unsupported(
            "景深堆栈至少需要 2 张不同焦点原片".into(),
        ));
    }
    let loaded = load_many_linear_with_exif(paths, max_edge)?;
    let refs: Vec<&ImageF32> = loaded.iter().map(|(img, _)| img).collect();
    let res = FocusStacking::stack(&refs, &FocusStackConfig::default())?;
    let summary = format!(
        "全焦点景深堆栈完成（{} 帧自动对齐融合，输出 {}×{}）",
        loaded.len(),
        res.image.width,
        res.image.height
    );
    save_hyper_output(&res.image, output_path, true, summary, t0)
}

/// Tier 2.3（精细版）：时空魔法合成（星轨/彗星拖尾 / ND1000 长曝光 / 日夜时光切片 / 频闪运动残影）。
pub fn compose_temporal_rich(
    paths: &[PathBuf],
    output_path: &Path,
    rich: &TemporalRichConfig,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    if paths.len() < 2 {
        return Err(AlbaError::Unsupported("时空合成至少需要 2 张原片".into()));
    }
    let loaded = load_many_linear_with_exif(paths, max_edge)?;
    let refs: Vec<&ImageF32> = loaded.iter().map(|(img, _)| img).collect();
    let mode = match rich.mode.to_ascii_lowercase().as_str() {
        "star_trails" | "stars" | "lighten" => TemporalMode::StarTrailsLighten,
        "time_slice" | "timeslice" => TemporalMode::TimeSlice,
        "strobe" | "strobe_motion" => TemporalMode::StrobeMotion,
        _ => TemporalMode::NdLongExposure,
    };
    let slice_direction = match rich.direction.to_ascii_lowercase().as_str() {
        "right_to_left" | "rtl" => TimeSliceDirection::RightToLeft,
        "top_to_bottom" | "ttb" => TimeSliceDirection::TopToBottom,
        "bottom_to_top" | "btt" => TimeSliceDirection::BottomToTop,
        "diagonal" => TimeSliceDirection::Diagonal,
        "radial" => TimeSliceDirection::Radial,
        _ => TimeSliceDirection::LeftToRight,
    };
    let cfg = TemporalBlendConfig {
        mode,
        align_frames: rich.align_frames,
        trail_decay: rich.trail_decay.clamp(0.5, 1.0),
        robust_outlier_sigma: rich.robust_outlier_sigma.clamp(0.0, 2.0),
        slice_direction,
        slice_feather: rich.slice_feather.clamp(0.0, 1.0),
        strobe_threshold: rich.strobe_threshold.clamp(0.01, 0.8),
        strobe_softness: rich.strobe_softness.clamp(0.01, 0.5),
        strobe_stride: rich.strobe_stride.max(1),
        strobe_min_alpha: rich.strobe_min_alpha.clamp(0.1, 1.0),
        ..TemporalBlendConfig::default()
    };
    let res = TemporalLightBlend::blend(&refs, &cfg)?;
    let summary = format!(
        "时空魔法合成完成（模式 {:?} · 方向 {:?} · {} 帧 · 动态覆盖 {:.1}% → {}×{}）",
        mode,
        slice_direction,
        res.frames_used,
        res.motion_coverage * 100.0,
        res.image.width,
        res.image.height
    );
    save_hyper_output(&res.image, output_path, true, summary, t0)
}

/// Tier 2.3（快捷版）。
pub fn compose_temporal_blend(
    paths: &[PathBuf],
    output_path: &Path,
    mode_name: &str,
    direction_name: &str,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    compose_temporal_rich(
        paths,
        output_path,
        &TemporalRichConfig {
            mode: mode_name.to_owned(),
            direction: direction_name.to_owned(),
            ..TemporalRichConfig::default()
        },
        max_edge,
    )
}

// ============================================================================
// Tier 3：生成式高频超融、多帧手持 2× 超分辨率、内容感知无缝重定向
// ============================================================================

/// Tier 3.1（精细版）：生成式低清图 × 高分辨率原片光学肌理锚定超融。
pub fn compose_super_fusion_rich(
    highres_raw: &Path,
    gen_lowres: &Path,
    output_path: &Path,
    rich: &SuperFusionRichConfig,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    let (hi, _) = load_photo_linear_with_exif(highres_raw, max_edge)?;
    let (lo, _) = load_photo_linear_with_exif(gen_lowres, None)?;
    let cfg = SuperFusionConfig {
        align_max_shift_px: rich.align_max_shift_px.clamp(0.0, 32.0),
        detail_transplant_strength: rich.detail_transplant_strength.clamp(0.0, 1.0),
        structure_gate: rich.structure_gate.clamp(0.0, 0.95),
        structure_softness: rich.structure_softness.clamp(0.02, 0.6),
        color_harmony: rich.color_harmony.clamp(0.0, 1.0),
        pyramid_levels: rich.pyramid_levels.clamp(2, 7),
        ..SuperFusionConfig::default()
    };
    let res = GenerativeSuperFusion::fuse(&hi, &lo, None, &cfg)?;
    let summary = format!(
        "生成式超清肌理锚定融合完成（漂移回正 [{:+.2},{:+.2}]px · 最大流场 {:.2}px · 高置信肌理 {:.1}% → {}×{}）",
        res.mean_shift_px[0],
        res.mean_shift_px[1],
        res.max_shift_px,
        res.high_confidence_ratio * 100.0,
        res.image.width,
        res.image.height
    );
    save_hyper_output(&res.image, output_path, true, summary, t0)
}

/// Tier 3.1（快捷版）。
pub fn compose_generative_super_fusion(
    highres_raw: &Path,
    gen_lowres: &Path,
    output_path: &Path,
    detail_strength: f32,
    color_harmony: f32,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    compose_super_fusion_rich(
        highres_raw,
        gen_lowres,
        output_path,
        &SuperFusionRichConfig {
            detail_transplant_strength: detail_strength,
            color_harmony,
            ..SuperFusionRichConfig::default()
        },
        max_edge,
    )
}

/// Tier 3.2：多帧手持亚像素 2× 超分辨率（4× 像素重建 + 防鬼影 Drizzle）。
pub fn compose_super_res(
    paths: &[PathBuf],
    output_path: &Path,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    if paths.len() < 2 {
        return Err(AlbaError::Unsupported(
            "多帧超分辨率至少需要 2 张连拍帧".into(),
        ));
    }
    let loaded = load_many_linear_with_exif(paths, max_edge)?;
    let refs: Vec<&ImageF32> = loaded.iter().map(|(img, _)| img).collect();
    let res = MultiFrameSuperRes::reconstruct(&refs, &SuperResConfig::default())?;
    let summary = format!(
        "多帧手持 2× 超分完成（{}/{} 帧参与亚像素 Drizzle 重建 → {}×{}）",
        res.contributing_frames,
        loaded.len(),
        res.image.width,
        res.image.height
    );
    save_hyper_output(&res.image, output_path, true, summary, t0)
}

/// Tier 3.3：前向能量内容感知无缝重定向（Seam Carving 护主体自由改画幅）。
pub fn compose_retarget(
    path: &Path,
    output_path: &Path,
    target_width: u32,
    target_height: u32,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    let (img, _) = load_photo_linear_with_exif(path, max_edge)?;
    let cfg = RetargetConfig {
        target_width,
        target_height,
        ..RetargetConfig::default()
    };
    let res = SeamCarvingRetarget::retarget(&img, None, &cfg)?;
    let summary = format!(
        "内容感知无缝重定向完成（{}×{} → {}×{}，裁剪接缝 X={} Y={}）",
        img.width,
        img.height,
        res.image.width,
        res.image.height,
        res.seams_removed_x,
        res.seams_removed_y
    );
    save_hyper_output(&res.image, output_path, true, summary, t0)
}

// ============================================================================
// Tier 4：黄金瞬间最小割缝、跨素材物理材质/眩光、多参考 W2 风格混酿、3D 景深微视差
// ============================================================================

/// Tier 4.1（精细版）：多图「黄金瞬间」最小能量弯曲接缝 + 拉普拉斯无缝择优融合。
pub fn compose_best_moment_rich(
    paths: &[PathBuf],
    output_path: &Path,
    rich: &BestMomentRichConfig,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    if paths.len() < 2 {
        return Err(AlbaError::Unsupported(
            "黄金瞬间融合至少需要 2 张连拍帧".into(),
        ));
    }
    let loaded = load_many_linear_with_exif(paths, max_edge)?;
    let refs: Vec<&ImageF32> = loaded.iter().map(|(img, _)| img).collect();
    let cfg = BestMomentConfig {
        base_frame: rich.base_frame.min(refs.len().saturating_sub(1)),
        align_frames: rich.align_frames,
        regions: rich.regions.clone(),
        auto_grid: [rich.auto_grid[0].clamp(1, 6), rich.auto_grid[1].clamp(1, 6)],
        pyramid_levels: rich.pyramid_levels.clamp(2, 7),
        seam_feather_px: rich.seam_feather_px.clamp(0.0, 12.0),
        ..BestMomentConfig::default()
    };
    let res = BestMomentMerge::merge(&refs, &cfg)?;
    let summary = format!(
        "黄金瞬间择优融合完成（{} 帧 · {} 个最优割缝区 · 接缝代价 {:.4} vs 硬边 {:.4} → {}×{}）",
        loaded.len(),
        res.merged_regions,
        res.mean_seam_cost,
        res.straight_edge_cost,
        res.image.width,
        res.image.height
    );
    save_hyper_output(&res.image, output_path, true, summary, t0)
}

/// Tier 4.1（快捷版）。
pub fn compose_best_moment(
    paths: &[PathBuf],
    output_path: &Path,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    compose_best_moment_rich(
        paths,
        output_path,
        &BestMomentRichConfig::default(),
        max_edge,
    )
}

/// Tier 4.2（精细版）：跨素材物理材质与光学眩光频域迁移。
pub fn compose_material_transfer_rich(
    target_path: &Path,
    material_path: &Path,
    output_path: &Path,
    rich: &MaterialTransferRichConfig,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    let pair = load_many_linear_with_exif(
        &[target_path.to_path_buf(), material_path.to_path_buf()],
        max_edge,
    )?;
    let mode = match rich.mode.to_ascii_lowercase().as_str() {
        "flare" | "optical_flare" => MaterialTransferMode::OpticalFlare,
        "hybrid" | "combined" => MaterialTransferMode::Combined,
        _ => MaterialTransferMode::HighFreqTexture,
    };
    let cfg = MaterialTransferConfig {
        mode,
        texture_strength: rich.texture_strength.clamp(0.0, 2.0),
        texture_scale_sigma: rich.texture_scale_sigma.clamp(0.8, 12.0),
        monochrome_texture: rich.monochrome_texture,
        luma_gate_low: rich.luma_gate_low.clamp(0.0, 0.5),
        luma_gate_high: rich.luma_gate_high.clamp(0.5, 1.5),
        flare_strength: rich.flare_strength.clamp(0.0, 2.0),
        flare_threshold: rich.flare_threshold.clamp(0.1, 1.2),
        flare_bloom_sigma: rich.flare_bloom_sigma.clamp(1.0, 20.0),
        harmonize_material: rich.harmonize_material.clamp(0.0, 1.0),
        ..MaterialTransferConfig::default()
    };
    let res = CrossMaterialTransfer::transfer(&pair[0].0, &pair[1].0, None, &cfg)?;
    let summary = format!(
        "跨素材频域材质迁移完成（模式 {:?} · 高频 RMS={:.4} · 眩光增益={:.4} → {}×{}）",
        mode,
        res.injected_texture_rms,
        res.injected_flare_energy,
        res.image.width,
        res.image.height
    );
    save_hyper_output(&res.image, output_path, true, summary, t0)
}

/// Tier 4.2（快捷版）。
pub fn compose_material_transfer(
    target_path: &Path,
    material_path: &Path,
    output_path: &Path,
    mode_name: &str,
    strength: f32,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let s = strength.clamp(0.0, 2.0);
    compose_material_transfer_rich(
        target_path,
        material_path,
        output_path,
        &MaterialTransferRichConfig {
            mode: mode_name.to_owned(),
            texture_strength: s,
            flare_strength: s,
            ..MaterialTransferRichConfig::default()
        },
        max_edge,
    )
}

/// Tier 4.3：多参考图 OkLab Bures–Wasserstein-2 质心风格基因混酿。
pub fn compose_multi_ref_style(
    source_path: &Path,
    ref_paths: &[PathBuf],
    weights: &[f32],
    output_path: &Path,
    strength: f32,
    max_edge: Option<u32>,
) -> Result<ComputationalMergeOutput> {
    let t0 = Instant::now();
    if ref_paths.is_empty() {
        return Err(AlbaError::Unsupported(
            "风格基因混酿至少需要 1 张参考图".into(),
        ));
    }
    let (src, _) = load_photo_linear_with_exif(source_path, max_edge)?;
    let ref_loaded = load_many_linear_with_exif(ref_paths, Some(768))?;
    let inputs: Vec<StyleRefInput<'_>> = ref_loaded
        .iter()
        .enumerate()
        .map(|(i, (img, _))| StyleRefInput {
            image: img,
            weight: weights.get(i).copied().unwrap_or(1.0).max(0.01),
        })
        .collect();
    let cfg = MultiRefStyleConfig {
        strength: strength.clamp(0.0, 1.0),
        ..MultiRefStyleConfig::default()
    };
    let res = MultiRefStyleFusion::fuse(&src, &inputs, &cfg)?;
    let summary = format!(
        "多参考图 W2 风格混酿完成（{} 张参考 · {} 轮收敛 Δ={:.2e} → {}×{}）",
        ref_loaded.len(),
        res.barycenter_iters,
        res.barycenter_delta,
        res.image.width,
        res.image.height
    );
    save_hyper_output(&res.image, output_path, true, summary, t0)
}

/// 景深 3D 微视差多帧输出摘要（附带全部帧 JPEG 字节供桌面端做交互式立体晃动/悬停预览）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallaxSequenceOutput {
    pub output_dir: PathBuf,
    pub frame_paths: Vec<PathBuf>,
    pub frame_previews_jpeg: Vec<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub unfilled_hole_ratio: f32,
    pub elapsed_ms: f64,
}

/// Tier 4.4（精细版）：景深代理估计 + 0 空洞 3D 微视差多帧序列生成。
pub fn compose_depth_parallax_rich(
    source_path: &Path,
    output_dir: &Path,
    rich: &ParallaxRichConfig,
    max_edge: Option<u32>,
) -> Result<ParallaxSequenceOutput> {
    let t0 = Instant::now();
    let (src, _) = load_photo_linear_with_exif(source_path, max_edge.or(Some(1280)))?;
    let path = match rich.path.to_ascii_lowercase().as_str() {
        "horizontal" | "horizontal_swing" | "swing" => ParallaxPath::HorizontalSwing,
        "dolly" | "dolly_zoom" => ParallaxPath::DollyZoom,
        _ => ParallaxPath::CircularOrbit,
    };
    let cfg = DepthParallaxConfig {
        num_frames: rich.num_frames.clamp(2, 24),
        path,
        max_disparity_px: rich.max_disparity_px.clamp(2.0, 48.0),
        focus_plane_depth: rich.focus_plane_depth.clamp(0.0, 1.0),
        depth_smooth_sigma: rich.depth_smooth_sigma.clamp(1.0, 16.0),
        ..DepthParallaxConfig::default()
    };
    let res = DepthParallaxFrames::generate(&src, None, &cfg)?;
    std::fs::create_dir_all(output_dir).map_err(|e| AlbaError::io(output_dir, e))?;
    let stem = source_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("parallax");

    // 并行编码全部视差帧
    let jpegs: Result<Vec<Vec<u8>>> = res
        .frames
        .par_iter()
        .map(|frame| linear_to_jpeg(frame, true, 90))
        .collect();
    let jpegs = jpegs?;

    let mut frame_paths = Vec::with_capacity(jpegs.len());
    for (idx, jpeg) in jpegs.iter().enumerate() {
        let p = alba_export::write_bytes_noclobber(
            &output_dir.join(format!("{stem}_p{idx:02}.jpg")),
            jpeg,
        )?;
        frame_paths.push(p);
    }
    Ok(ParallaxSequenceOutput {
        output_dir: output_dir.to_path_buf(),
        frame_paths,
        frame_previews_jpeg: jpegs,
        width: src.width,
        height: src.height,
        unfilled_hole_ratio: res.unfilled_hole_ratio,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Tier 4.4（快捷版）。
pub fn compose_depth_parallax(
    source_path: &Path,
    output_dir: &Path,
    num_frames: usize,
    max_edge: Option<u32>,
) -> Result<ParallaxSequenceOutput> {
    compose_depth_parallax_rich(
        source_path,
        output_dir,
        &ParallaxRichConfig {
            num_frames,
            ..ParallaxRichConfig::default()
        },
        max_edge,
    )
}
