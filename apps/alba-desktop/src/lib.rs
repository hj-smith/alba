//! Alba（晨曦）L6 Tauri v2 桌面主壳与零拷贝 GPU 暗房后端。
//! 许可证：MIT OR Apache-2.0
//!
//! 职责边界：
//! - 画布 60fps 滑块交互走前端 WebGPU 112 字节 Uniform 零拷贝管线（绝不跨 IPC 传实时帧像素）；
//! - 目录极速扫描/选片、真实 RAW 显影预览、原子 `.alba.json` 侧车落盘、ICC 导出、
//!   全源云端大模型探测/单图交互/后台断点续跑队列，由本壳桥接至 `alba-app` 与 `alba-llm`。

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use alba_app::{
    AiProgram, AlbaStudioCommandExecutor, AlbaWorkflow, BestMomentRichConfig, DevelopOptions,
    DoubleExposureRichConfig, FreeformLayerRequest, GridRichConfig, LayerTone, LlmStyleAnalyzer,
    MaterialTransferRichConfig, OpticalLabConfig, ParallaxRichConfig, StackMode, StoryRichConfig,
    SuperFusionRichConfig, TaskClass, TasteBias, TemporalRichConfig, WatchHandle, WatchStats,
    canonical_asset_id_cached, compose_best_moment_rich, compose_depth_parallax_rich,
    compose_double_exposure_rich, compose_focus_stack, compose_freeform_layers,
    compose_freeform_rich, compose_material_transfer_rich, compose_multi_ref_style,
    compose_retarget, compose_simple_grid_rich, compose_story_collage_rich,
    compose_super_fusion_rich, compose_super_res, compose_temporal_rich, curate_story_files,
    develop_raw_to_photo, encode_jpeg_preview, export_raw_pro, harmonize_series_files, is_raw_file,
    merge_raws_hdr, new_recipe_id, read_sidecar_file, reverse_grade_from_path,
    reversed_report_to_compact_json, run_ai_batch_folder,
    run_ai_darkroom_edit_with_recipe as app_run_ai_darkroom_edit_with_recipe,
    run_hetero_batch_raws, run_optical_lab_file, run_workflow_on_file, scan_and_cull_folder,
    stack_raws_denoise, start_watch_folder_darkroom, stitch_raws_panorama,
    write_sidecar_rating_flag_checked,
};
use alba_catalog::{Catalog, PresetFilter, SidecarFile, TrashScope, sidecar_path_for};
use alba_llm::{
    CancellationToken, CheckpointStore, ExecutorKind, GatewayKind, ItemStatus, JsonCheckpointStore,
    LlmSettings, ModelSlot, ModelSlotRole, OfficialApiKind, ProviderSource, ThinkingLevel,
    build_provider, detect_executors,
};
use alba_model::{
    AdaptiveLutLayer, AlbaEditRecipe, AssetId, ColorDomain, DeepLpfFilter, EditAuthor, FilterShape,
    GlobalWhiteboxParams, GraduatedShape, HslBand, LocalAdjust, RadialShape, RawDecoder, RecipeId,
    SpotEdit, ToneMapper,
};
use alba_raw::FlashRawDecoder;
use alba_sync::{
    BatchSnapshot, CommandReport, FileSyncStore, SyncServer,
    pairing::PairingStore,
    store::{
        Filter, PendingInspiration, PendingReview, StudioCommand, StudioCommandHook, SyncStore,
    },
};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tauri::{Manager, State, WindowEvent, generate_handler};

/// 前后端唯一共享显影着色器源码（与前端 WebGPU 加载同一份文件）。
pub const SHARED_DEVELOP_WGSL: &str = include_str!("../../ui/shaders/alba_develop.wgsl");

/// 与 `shaders/alba_develop.wgsl` 完全对齐的 448 字节 Uniform 布局（28 × `vec4<f32>`，严格 16 字节对齐）。
/// 滑块、曲线、HSL、色轮、裁切、透视等交互只更新本结构体，严禁跨 IPC 传输实时像素。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DevelopUniforms {
    pub tone_a: [f32; 4],
    pub tone_b: [f32; 4],
    pub color_a: [f32; 4],
    pub view_a: [f32; 4],
    pub view_b: [f32; 4],
    pub loupe_a: [f32; 4],
    pub loupe_b: [f32; 4],
    pub detail_a: [f32; 4],
    pub detail_b: [f32; 4],
    pub effects_a: [f32; 4],
    pub effects_b: [f32; 4],
    pub crop_rect: [f32; 4],
    pub geom_flags: [f32; 4],
    pub homog_r0: [f32; 4],
    pub homog_r1: [f32; 4],
    pub homog_r2: [f32; 4],
    pub hsl: [[f32; 4]; 8],
    pub grade_sh: [f32; 4],
    pub grade_mid: [f32; 4],
    pub grade_hi: [f32; 4],
    pub grade_gl: [f32; 4],
}

impl Default for DevelopUniforms {
    fn default() -> Self {
        Self {
            tone_a: [0.0, 0.0, 0.0, 0.0],
            tone_b: [0.0, 0.0, 0.0, 0.0],
            color_a: [0.0, 0.0, 0.0, 0.0],
            view_a: [1.0, 0.0, 0.0, 1.5],
            view_b: [1.6, 0.0, 0.0, -1.0],
            loupe_a: [0.0, 0.5, 0.5, 110.0],
            loupe_b: [1280.0, 800.0, 2048.0, 1365.0],
            detail_a: [0.0, 0.0, 0.0, 0.0],
            detail_b: [1.0, 20.0, 0.0, 0.0],
            effects_a: [0.0, 50.0, 0.0, 50.0],
            effects_b: [0.0, 35.0, 50.0, 0.0],
            crop_rect: [0.0, 0.0, 1.0, 1.0],
            geom_flags: [0.0, 0.0, 0.0, -1.0],
            homog_r0: [1.0, 0.0, 0.0, 0.0],
            homog_r1: [0.0, 1.0, 0.0, 0.0],
            homog_r2: [0.0, 0.0, 1.0, 0.0],
            hsl: [[0.0; 4]; 8],
            grade_sh: [0.0; 4],
            grade_mid: [0.0, 0.0, 0.0, 0.5],
            grade_hi: [0.0; 4],
            grade_gl: [0.0; 4],
        }
    }
}

/// 桌面端内嵌的 `alba-sync` 协同服务运行句柄。
struct RunningSyncHandle {
    bind_addr: String,
    share_url: String,
    pairing: Arc<Mutex<PairingStore>>,
    store: Arc<dyn SyncStore>,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

#[derive(Default)]
enum SyncLifecycle {
    #[default]
    Stopped,
    Starting,
    Running(RunningSyncHandle),
    Failed(String),
}

/// Tauri 桌面端常驻运行态（管理后台批量任务索引、取消令牌、内嵌多端同步服务与联机热文件夹暗房）。
#[derive(Default)]
pub struct DesktopState {
    batch_jobs: Arc<Mutex<Vec<BatchJobMeta>>>,
    /// 任务 ID → （运行代次，取消令牌）；旧代次的工作线程收尾时不会动新代次的令牌
    batch_cancels: Arc<Mutex<BatchCancels>>,
    sync_state: Arc<Mutex<SyncLifecycle>>,
    watch_state: Arc<Mutex<Option<RunningWatchState>>>,
    active_folder: Arc<Mutex<Option<PathBuf>>>,
    /// 用户最近一次在桌面实际打开的目录与照片清单（手机遥控批修按它固定目标）
    active_selection: Arc<Mutex<Option<BatchSnapshot>>>,
}

type BatchCancels = HashMap<String, (u64, CancellationToken)>;

impl DesktopState {
    /// 启动时载入 `%LOCALAPPDATA%\Alba\batch_checkpoints\*\job.json`，上次未跑完的任务标为暂停，可一键续跑。
    fn load() -> Self {
        let mut jobs = BatchJobMeta::load_all(&batch_checkpoint_root());
        for job in &mut jobs {
            if matches!(job.status.as_str(), "running" | "queued" | "cancelling") {
                job.status = "paused".into();
                job.last_error
                    .get_or_insert_with(|| "上次关闭软件时任务未跑完，可续跑".into());
                let _ = job.save();
            }
        }
        Self {
            batch_jobs: Arc::new(Mutex::new(jobs)),
            ..Self::default()
        }
    }
}

pub struct RunningWatchState {
    input_dir: String,
    output_dir: String,
    started_at: String,
    handle: WatchHandle,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShaderValidationReport {
    pub valid: bool,
    pub uniform_bytes: usize,
    pub entry_points: Vec<String>,
    pub hlsl_sm51_ok: bool,
    pub hlsl_bytes: usize,
    pub elapsed_ms: f64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SystemProbe {
    pub app_name: &'static str,
    pub version: &'static str,
    pub license: &'static str,
    pub rust_edition: &'static str,
    pub target_os: &'static str,
    pub updater_configured: bool,
    pub updater_endpoint: String,
    /// 未配置时的原因（例如签名公钥仍是占位符）
    pub updater_note: Option<String>,
    pub uniform_bytes: usize,
}

/// 编译进本构建的 Tauri 配置（与打包产物同一份）。
const TAURI_CONF_JSON: &str = include_str!("../tauri.conf.json");

/// 读取 `plugins.updater`：只有签名公钥是真实 minisign 公钥（非占位）且有更新地址时才算已配置。
pub fn updater_status_from_conf(conf_json: &str) -> (bool, String, Option<String>) {
    let conf: Value = match serde_json::from_str(conf_json) {
        Ok(v) => v,
        Err(e) => {
            return (
                false,
                String::new(),
                Some(format!("tauri.conf.json 解析失败：{e}")),
            );
        }
    };
    let updater = &conf["plugins"]["updater"];
    let endpoint = updater["endpoints"]
        .as_array()
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if updater["active"].as_bool() == Some(false) {
        return (false, endpoint, Some("自动更新未启用".into()));
    }
    let pubkey = updater["pubkey"].as_str().unwrap_or_default().trim();
    if pubkey.is_empty() {
        return (false, endpoint, Some("未配置更新签名公钥".into()));
    }
    let decoded = B64
        .decode(pubkey)
        .ok()
        .and_then(|b| String::from_utf8(b).ok())
        .unwrap_or_default();
    let upper = decoded.to_ascii_uppercase();
    if !decoded.contains("minisign public key") || upper.contains("PLACEHOLDER") {
        return (
            false,
            endpoint,
            Some("更新签名公钥仍是占位符，发布前需换成真实 minisign 公钥".into()),
        );
    }
    let key_line = decoded.lines().nth(1).unwrap_or_default().trim();
    if B64.decode(key_line).map(|k| k.len()).unwrap_or(0) != 42 {
        return (false, endpoint, Some("更新签名公钥格式不对".into()));
    }
    if endpoint.is_empty() {
        return (false, endpoint, Some("未配置更新地址".into()));
    }
    (true, endpoint, None)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedbackDraft {
    pub title: String,
    pub summary: String,
    pub include_recipe: bool,
    pub recipe_json: Option<String>,
    pub gpu_backend: String,
    pub fps_p95_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FeedbackBundleResult {
    pub issue_url_preview: String,
    pub payload_bytes: usize,
    pub sanitized_markdown: String,
}

/// 前端 `DevelopRecipe`（camelCase，与 `apps/ui/src/types/alba.ts` 1:1 对齐，并兼容旧版精简配方）。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiDevelopRecipe {
    pub exposure_ev: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub temp_offset: f32,
    pub tint_offset: f32,
    pub vibrance: f32,
    pub saturation: f32,
    pub tone_mapper: String,
    #[serde(default = "default_lut_id")]
    pub lut_id: String,
    #[serde(default)]
    pub lut_strength: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tone_curve: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hsl: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_grading: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effects: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub masks: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spots: Option<Vec<Value>>,
}

fn default_lut_id() -> String {
    "none".into()
}

fn val_f32(v: &Value, key: &str, def: f32) -> f32 {
    v.get(key)
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .unwrap_or(def)
}

fn parse_curve_pts(v: Option<&Value>) -> Vec<[f32; 2]> {
    let Some(arr) = v.and_then(Value::as_array) else {
        return Vec::new();
    };
    let pts: Vec<[f32; 2]> = arr
        .iter()
        .filter_map(|p| Some([p.get("x")?.as_f64()? as f32, p.get("y")?.as_f64()? as f32]))
        .collect();
    if pts.len() == 2
        && (pts[0][0] - 0.0).abs() < 1e-4
        && (pts[0][1] - 0.0).abs() < 1e-4
        && (pts[1][0] - 1.0).abs() < 1e-4
        && (pts[1][1] - 1.0).abs() < 1e-4
    {
        return Vec::new();
    }
    pts
}

impl UiDevelopRecipe {
    pub fn to_alba_recipe(&self, asset_id: &str, label: &str) -> AlbaEditRecipe {
        // 仅供显影/预览的临时编号；落盘侧车时由 `save_sidecar_recipe` 换成分支真实编号。
        let mut recipe = AlbaEditRecipe::new(AssetId::new(asset_id), RecipeId::new("ui_preview"));
        recipe.label = label.to_owned();
        let g = &mut recipe.global;
        g.exposure_ev = self.exposure_ev.clamp(-5.0, 5.0);
        g.contrast = self.contrast.clamp(-100.0, 100.0);
        g.highlights = self.highlights.clamp(-100.0, 100.0);
        g.shadows = self.shadows.clamp(-100.0, 100.0);
        g.whites = self.whites.clamp(-100.0, 100.0);
        g.blacks = self.blacks.clamp(-100.0, 100.0);
        if self.temp_offset.abs() > 0.01 {
            g.temperature_k = Some((5500.0 + self.temp_offset * 35.0).clamp(2000.0, 15000.0));
        }
        if self.tint_offset.abs() > 0.01 {
            g.tint = Some(self.tint_offset.clamp(-150.0, 150.0));
        }
        g.vibrance = self.vibrance.clamp(-100.0, 100.0);
        g.saturation = self.saturation.clamp(-100.0, 100.0);
        g.tone_mapper = match self.tone_mapper.to_ascii_lowercase().as_str() {
            "sigmoid" => ToneMapper::Sigmoid,
            "filmic" => ToneMapper::Filmic,
            "neutral" => ToneMapper::Neutral,
            _ => ToneMapper::Agx,
        };

        // 4 通道色调曲线
        if let Some(tc) = &self.tone_curve {
            g.tone_curve.luma = parse_curve_pts(tc.get("rgb"));
            g.tone_curve.red = parse_curve_pts(tc.get("red"));
            g.tone_curve.green = parse_curve_pts(tc.get("green"));
            g.tone_curve.blue = parse_curve_pts(tc.get("blue"));
        }

        // 8 色 OkLCh HSL
        if let Some(hsl) = &self.hsl {
            const NAMES: [&str; 8] = [
                "red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta",
            ];
            for (idx, name) in NAMES.iter().enumerate() {
                if let Some(ch) = hsl.get(*name) {
                    g.hsl[idx] = HslBand {
                        hue_shift_deg: val_f32(ch, "hue", 0.0) * 0.3,
                        chroma: val_f32(ch, "sat", 0.0),
                        lightness: val_f32(ch, "lum", 0.0),
                        ..Default::default()
                    };
                }
            }
        }

        // 3-Way 色彩分级色轮
        if let Some(cg) = &self.color_grading {
            let map_wheel = |key: &str, dst: &mut alba_model::GradeWheel| {
                if let Some(w) = cg.get(key) {
                    dst.hue_deg = val_f32(w, "hue", 0.0);
                    dst.chroma = val_f32(w, "sat", 0.0);
                    dst.luminance = val_f32(w, "lum", 0.0);
                }
            };
            map_wheel("shadows", &mut g.color_grading.shadows);
            map_wheel("midtones", &mut g.color_grading.midtones);
            map_wheel("highlights", &mut g.color_grading.highlights);
            map_wheel("global", &mut g.color_grading.global);
            g.color_grading.balance = val_f32(cg, "balance", 0.0);
            g.color_grading.blending = val_f32(cg, "blending", 50.0);
        }

        // 细节与质感（Clarity/Texture/Dehaze + Denoise + USM+Masking）
        if let Some(d) = &self.detail {
            g.clarity = val_f32(d, "clarity", 0.0).clamp(-100.0, 100.0);
            g.texture = val_f32(d, "texture", 0.0).clamp(-100.0, 100.0);
            g.dehaze = val_f32(d, "dehaze", 0.0).clamp(-100.0, 100.0);
            recipe.detail.sharpen_amount = val_f32(d, "sharpening", 0.0).clamp(0.0, 150.0);
            recipe.detail.sharpen_radius = val_f32(d, "sharpenRadius", 1.0).clamp(0.5, 3.0);
            recipe.detail.sharpen_masking = val_f32(d, "sharpenMasking", 0.0).clamp(0.0, 100.0);
            recipe.detail.luminance_denoise = val_f32(d, "denoiseLuma", 0.0).clamp(0.0, 100.0);
            recipe.detail.color_denoise = val_f32(d, "denoiseColor", 0.0).clamp(0.0, 100.0);
        }

        // 光学效果（Post-Crop Vignette + Film Grain）
        if let Some(e) = &self.effects {
            recipe.effects.vignette_amount = val_f32(e, "vignetteAmount", 0.0).clamp(-100.0, 100.0);
            recipe.effects.vignette_midpoint =
                val_f32(e, "vignetteMidpoint", 50.0).clamp(0.0, 100.0);
            recipe.effects.vignette_roundness =
                val_f32(e, "vignetteRoundness", 0.0).clamp(-100.0, 100.0);
            recipe.effects.vignette_feather = val_f32(e, "vignetteFeather", 50.0).clamp(0.0, 100.0);
            recipe.effects.grain_amount = val_f32(e, "grainAmount", 0.0).clamp(0.0, 100.0);
            recipe.effects.grain_size = val_f32(e, "grainSize", 35.0).clamp(0.0, 100.0);
            recipe.effects.grain_roughness = val_f32(e, "grainRoughness", 50.0).clamp(0.0, 100.0);
        }

        // 裁切、拉直与透视校正
        if let Some(geo) = &self.geometry {
            if let Some(crop) = geo.get("crop") {
                let x = val_f32(crop, "x", 0.0).clamp(0.0, 0.99);
                let y = val_f32(crop, "y", 0.0).clamp(0.0, 0.99);
                let w = val_f32(crop, "w", 1.0).clamp(0.01, 1.0);
                let h = val_f32(crop, "h", 1.0).clamp(0.01, 1.0);
                g.crop.left = x;
                g.crop.top = y;
                g.crop.right = (x + w).min(1.0);
                g.crop.bottom = (y + h).min(1.0);
            }
            // UI straightenDeg 顺时针为正；L0 Crop.angle_deg 逆时针为正
            g.crop.angle_deg = -val_f32(geo, "straightenDeg", 0.0).clamp(-45.0, 45.0);
            recipe.perspective.vertical = val_f32(geo, "perspectiveV", 0.0).clamp(-100.0, 100.0);
            recipe.perspective.horizontal = val_f32(geo, "perspectiveH", 0.0).clamp(-100.0, 100.0);
            recipe.perspective.flip_h = geo.get("flipH").and_then(Value::as_bool).unwrap_or(false);
            recipe.perspective.flip_v = geo.get("flipV").and_then(Value::as_bool).unwrap_or(false);
            recipe.perspective.auto_inscribe = g.crop.angle_deg.abs() > 1e-4
                || recipe.perspective.vertical.abs() > 1e-4
                || recipe.perspective.horizontal.abs() > 1e-4;
        }

        if let Some(aspect) = self
            .geometry
            .as_ref()
            .and_then(|geo| geo.get("aspectRatio"))
            .and_then(Value::as_str)
        {
            recipe.extra.insert("ui_aspect_ratio".into(), json!(aspect));
        }

        // 局部蒙版（线性/径向/明度/色彩/AI 天空/AI 主体）；关闭的蒙版也保留（enabled=false，渲染时跳过）
        if let Some(masks) = &self.masks {
            for m in masks {
                let enabled = m.get("enabled").and_then(Value::as_bool).unwrap_or(true);
                let kind = m.get("kind").and_then(Value::as_str).unwrap_or("linear");
                let invert = m.get("invert").and_then(Value::as_bool).unwrap_or(false);
                let opacity = (val_f32(m, "opacity", 100.0) / 100.0).clamp(0.0, 1.0);
                let adj_v = m.get("adjustments").unwrap_or(m);
                let adjust = LocalAdjust {
                    exposure_ev: val_f32(adj_v, "exposureEv", 0.0),
                    contrast: val_f32(adj_v, "contrast", 0.0),
                    highlights: val_f32(adj_v, "highlights", 0.0),
                    shadows: val_f32(adj_v, "shadows", 0.0),
                    temperature: val_f32(adj_v, "tempOffset", 0.0),
                    tint: val_f32(adj_v, "tintOffset", 0.0),
                    saturation: val_f32(adj_v, "saturation", 0.0),
                    clarity: val_f32(adj_v, "clarity", 0.0),
                    ..Default::default()
                };
                let shape = match kind {
                    "radial" => FilterShape::Radial(RadialShape {
                        center: [val_f32(m, "cx", 0.5), val_f32(m, "cy", 0.5)],
                        radius: [val_f32(m, "rx", 0.25), val_f32(m, "ry", 0.25)],
                        angle_deg: val_f32(m, "angleDeg", 0.0),
                        feather: (val_f32(m, "feather", 50.0) / 100.0).clamp(0.0, 1.0),
                        invert,
                        ..Default::default()
                    }),
                    "luma_range" => FilterShape::Other(json!({
                        "kind": "luminance_range",
                        "min_l": (val_f32(m, "lumaMin", 50.0) / 100.0).clamp(0.0, 1.0),
                        "max_l": (val_f32(m, "lumaMax", 100.0) / 100.0).clamp(0.0, 1.0),
                        "feather": (val_f32(m, "lumaFeather", 15.0) / 100.0).clamp(0.0, 1.0),
                    })),
                    "color_range" => FilterShape::Other(json!({
                        "kind": "color_range",
                        "hue_deg": val_f32(m, "targetHue", 210.0),
                        "chroma": (val_f32(m, "minSat", 25.0) / 300.0).clamp(0.02, 0.35),
                        "tolerance": (val_f32(m, "hueTolerance", 35.0) / 360.0).clamp(0.02, 0.35),
                        "feather": (val_f32(m, "colorFeather", 20.0) / 400.0).clamp(0.01, 0.2),
                    })),
                    "ai_sky" => FilterShape::Other(json!({
                        "kind": "ai_sky",
                        "feather": (val_f32(m, "feather", 10.0) / 100.0).clamp(0.0, 1.0),
                    })),
                    "ai_subject" => FilterShape::Other(json!({
                        "kind": "ai_subject",
                        "center": [val_f32(m, "cx", 0.5), val_f32(m, "cy", 0.5)],
                        "radius": [val_f32(m, "rx", 0.68 / 1.15), val_f32(m, "ry", 0.68 / 1.35)],
                        "feather": (val_f32(m, "feather", 10.0) / 100.0).clamp(0.0, 1.0),
                    })),
                    _ => FilterShape::Graduated(GraduatedShape {
                        start: [val_f32(m, "x1", 0.5), val_f32(m, "y1", 0.0)],
                        end: [val_f32(m, "x2", 0.5), val_f32(m, "y2", 0.5)],
                        ..Default::default()
                    }),
                };
                let mut flt = DeepLpfFilter {
                    id: m
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("mask")
                        .to_owned(),
                    enabled,
                    shape,
                    strength: opacity,
                    adjust,
                    ..Default::default()
                };
                if invert && kind != "radial" {
                    flt.extra.insert("invert".into(), json!(true));
                }
                // 保留界面蒙版原样（名称、未参与渲染的字段），重开目录时逐字段还原
                flt.extra.insert("ui_mask".into(), m.clone());
                recipe.filters.push(flt);
            }
        }

        // 污点消除 / 仿制
        if let Some(spots) = &self.spots {
            for s in spots {
                let src_xy = match (
                    s.get("srcX").and_then(Value::as_f64),
                    s.get("srcY").and_then(Value::as_f64),
                ) {
                    (Some(sx), Some(sy)) => Some([sx as f32, sy as f32]),
                    _ => None,
                };
                recipe.spots.push(SpotEdit {
                    id: s
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("spot")
                        .to_owned(),
                    mode: s
                        .get("mode")
                        .and_then(Value::as_str)
                        .unwrap_or("heal")
                        .to_owned(),
                    target_xy: [val_f32(s, "x", 0.5), val_f32(s, "y", 0.5)],
                    source_xy: src_xy,
                    radius_norm: val_f32(s, "radius", 0.02).clamp(0.002, 0.25),
                    feather: (val_f32(s, "feather", 40.0) / 100.0).clamp(0.0, 1.0),
                    opacity: (val_f32(s, "opacity", 100.0) / 100.0).clamp(0.0, 1.0),
                    ..Default::default()
                });
            }
        }

        if !self.lut_id.is_empty() && self.lut_id != "none" && self.lut_strength > 0.0 {
            recipe.luts.push(AdaptiveLutLayer {
                id: "ui_look_lut".into(),
                source: self.lut_id.clone(),
                strength: (self.lut_strength / 100.0).clamp(0.0, 1.0),
                enabled: true,
                ..AdaptiveLutLayer::default()
            });
        }
        recipe
    }

    pub fn from_global(g: &GlobalWhiteboxParams, prev: &Self) -> Self {
        let temp_offset = g
            .temperature_k
            .map(|k| ((k - 5500.0) / 35.0).clamp(-100.0, 100.0).round())
            .unwrap_or(prev.temp_offset);
        let tint_offset = g
            .tint
            .map(|t| t.clamp(-100.0, 100.0).round())
            .unwrap_or(prev.tint_offset);
        let tone_mapper = match g.tone_mapper {
            ToneMapper::Sigmoid => "sigmoid",
            ToneMapper::Filmic => "filmic",
            ToneMapper::Neutral => "neutral",
            _ => "agx",
        };
        let mut detail = prev.detail.clone().unwrap_or_else(|| json!({}));
        if let Some(obj) = detail.as_object_mut() {
            obj.insert("clarity".into(), json!(g.clarity.round()));
            obj.insert("texture".into(), json!(g.texture.round()));
            obj.insert("dehaze".into(), json!(g.dehaze.round()));
        }
        Self {
            exposure_ev: (g.exposure_ev * 100.0).round() / 100.0,
            contrast: g.contrast.round(),
            highlights: g.highlights.round(),
            shadows: g.shadows.round(),
            whites: g.whites.round(),
            blacks: g.blacks.round(),
            temp_offset,
            tint_offset,
            vibrance: g.vibrance.round(),
            saturation: g.saturation.round(),
            tone_mapper: tone_mapper.to_owned(),
            lut_id: prev.lut_id.clone(),
            lut_strength: prev.lut_strength,
            tone_curve: prev.tone_curve.clone(),
            hsl: prev.hsl.clone(),
            color_grading: prev.color_grading.clone(),
            detail: Some(detail),
            effects: prev.effects.clone(),
            geometry: prev.geometry.clone(),
            masks: prev.masks.clone(),
            spots: prev.spots.clone(),
        }
    }
}

const HSL_NAMES: [&str; 8] = [
    "red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta",
];

fn curve_to_ui(pts: &[[f32; 2]]) -> Value {
    if pts.is_empty() {
        json!([{ "x": 0.0, "y": 0.0 }, { "x": 1.0, "y": 1.0 }])
    } else {
        Value::Array(
            pts.iter()
                .map(|p| json!({ "x": p[0], "y": p[1] }))
                .collect(),
        )
    }
}

fn wheel_to_ui(w: &alba_model::GradeWheel) -> Value {
    json!({ "hue": w.hue_deg, "sat": w.chroma, "lum": w.luminance })
}

/// 核心局部滤镜 → 前端 `LocalMaskLayer`（以保存时的界面原样为底，渲染参数一律以核心值为准）。
fn mask_from_filter(f: &DeepLpfFilter) -> Option<Value> {
    let mut m = json!({
        "id": f.id, "name": "局部蒙版", "kind": "linear", "enabled": f.enabled, "invert": false,
        "opacity": 100.0, "x1": 0.5, "y1": 0.0, "x2": 0.5, "y2": 0.5,
        "cx": 0.5, "cy": 0.5, "rx": 0.25, "ry": 0.25, "angleDeg": 0.0, "feather": 50.0,
        "lumaMin": 50.0, "lumaMax": 100.0, "lumaFeather": 15.0,
        "targetHue": 210.0, "hueTolerance": 35.0, "minSat": 25.0, "colorFeather": 20.0,
    });
    if let (Some(dst), Some(Value::Object(src))) = (m.as_object_mut(), f.extra.get("ui_mask")) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    let invert_extra = f
        .extra
        .get("invert")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    m["id"] = json!(f.id);
    m["enabled"] = json!(f.enabled);
    m["opacity"] = json!(f.strength * 100.0);
    m["invert"] = json!(invert_extra);
    let a = &f.adjust;
    m["adjustments"] = json!({
        "exposureEv": a.exposure_ev, "contrast": a.contrast, "highlights": a.highlights,
        "shadows": a.shadows, "tempOffset": a.temperature, "tintOffset": a.tint,
        "saturation": a.saturation, "clarity": a.clarity,
    });
    match &f.shape {
        FilterShape::Radial(r) => {
            m["kind"] = json!("radial");
            m["cx"] = json!(r.center[0]);
            m["cy"] = json!(r.center[1]);
            m["rx"] = json!(r.radius[0]);
            m["ry"] = json!(r.radius[1]);
            m["angleDeg"] = json!(r.angle_deg);
            m["feather"] = json!(r.feather * 100.0);
            m["invert"] = json!(r.invert);
        }
        FilterShape::Graduated(g) => {
            m["kind"] = json!("linear");
            m["x1"] = json!(g.start[0]);
            m["y1"] = json!(g.start[1]);
            m["x2"] = json!(g.end[0]);
            m["y2"] = json!(g.end[1]);
        }
        FilterShape::Other(v) => {
            let num = |k: &str, d: f64| v.get(k).and_then(Value::as_f64).unwrap_or(d);
            match v.get("kind").and_then(Value::as_str).unwrap_or_default() {
                "luminance_range" | "luminosity_range" => {
                    m["kind"] = json!("luma_range");
                    m["lumaMin"] = json!(num("min_l", 0.5) * 100.0);
                    m["lumaMax"] = json!(num("max_l", 1.0) * 100.0);
                    m["lumaFeather"] = json!(num("feather", 0.15) * 100.0);
                }
                "color_range" => {
                    m["kind"] = json!("color_range");
                    m["targetHue"] = json!(num("hue_deg", 210.0));
                    m["minSat"] = json!(num("chroma", 25.0 / 300.0) * 300.0);
                    m["hueTolerance"] = json!(num("tolerance", 35.0 / 360.0) * 360.0);
                    m["colorFeather"] = json!(num("feather", 0.05) * 400.0);
                }
                "ai_sky" => {
                    m["kind"] = json!("ai_sky");
                    m["feather"] = json!(num("feather", 0.1) * 100.0);
                }
                "ai_subject" => {
                    m["kind"] = json!("ai_subject");
                    if let Some(c) = v.get("center").and_then(Value::as_array) {
                        m["cx"] = c.first().cloned().unwrap_or(json!(0.5));
                        m["cy"] = c.get(1).cloned().unwrap_or(json!(0.5));
                    }
                    if let Some(r) = v.get("radius").and_then(Value::as_array) {
                        m["rx"] = r.first().cloned().unwrap_or(json!(0.25));
                        m["ry"] = r.get(1).cloned().unwrap_or(json!(0.25));
                    }
                    m["feather"] = json!(num("feather", 0.1) * 100.0);
                }
                // 画笔等界面暂不能编辑的蒙版不进界面（核心配方里仍保留）
                _ => return None,
            }
        }
        FilterShape::Polynomial(_) => return None,
    }
    Some(m)
}

impl UiDevelopRecipe {
    /// 整个核心配方 → 前端完整 `DevelopRecipe`（侧车分支恢复、AI 步骤快照、灵感配方共用）。
    pub fn from_alba_recipe(r: &AlbaEditRecipe) -> Self {
        let g = &r.global;
        let tone_mapper = match g.tone_mapper {
            ToneMapper::Sigmoid => "sigmoid",
            ToneMapper::Filmic => "filmic",
            ToneMapper::Neutral => "neutral",
            _ => "agx",
        };
        let lut = r.luts.iter().find(|l| l.enabled && !l.source.is_empty());
        let hsl: serde_json::Map<String, Value> = HSL_NAMES
            .iter()
            .zip(g.hsl.iter())
            .map(|(name, b)| {
                (
                    (*name).to_owned(),
                    json!({ "hue": b.hue_shift_deg / 0.3, "sat": b.chroma, "lum": b.lightness }),
                )
            })
            .collect();
        let cg = &g.color_grading;
        let crop = &g.crop;
        let aspect = r
            .extra
            .get("ui_aspect_ratio")
            .and_then(Value::as_str)
            .unwrap_or("original");
        Self {
            exposure_ev: g.exposure_ev,
            contrast: g.contrast,
            highlights: g.highlights,
            shadows: g.shadows,
            whites: g.whites,
            blacks: g.blacks,
            temp_offset: g
                .temperature_k
                .map(|k| ((k - 5500.0) / 35.0).clamp(-100.0, 100.0))
                .unwrap_or(0.0),
            tint_offset: g.tint.map(|t| t.clamp(-100.0, 100.0)).unwrap_or(0.0),
            vibrance: g.vibrance,
            saturation: g.saturation,
            tone_mapper: tone_mapper.to_owned(),
            lut_id: lut.map(|l| l.source.clone()).unwrap_or_else(default_lut_id),
            lut_strength: lut.map(|l| l.strength * 100.0).unwrap_or(0.0),
            tone_curve: Some(json!({
                "rgb": curve_to_ui(&g.tone_curve.luma),
                "red": curve_to_ui(&g.tone_curve.red),
                "green": curve_to_ui(&g.tone_curve.green),
                "blue": curve_to_ui(&g.tone_curve.blue),
            })),
            hsl: Some(Value::Object(hsl)),
            color_grading: Some(json!({
                "shadows": wheel_to_ui(&cg.shadows),
                "midtones": wheel_to_ui(&cg.midtones),
                "highlights": wheel_to_ui(&cg.highlights),
                "global": wheel_to_ui(&cg.global),
                "balance": cg.balance,
                "blending": cg.blending,
            })),
            detail: Some(json!({
                "clarity": g.clarity,
                "texture": g.texture,
                "dehaze": g.dehaze,
                "sharpening": r.detail.sharpen_amount,
                "sharpenRadius": r.detail.sharpen_radius,
                "sharpenMasking": r.detail.sharpen_masking,
                "denoiseLuma": r.detail.luminance_denoise,
                "denoiseColor": r.detail.color_denoise,
            })),
            effects: Some(json!({
                "vignetteAmount": r.effects.vignette_amount,
                "vignetteMidpoint": r.effects.vignette_midpoint,
                "vignetteRoundness": r.effects.vignette_roundness,
                "vignetteFeather": r.effects.vignette_feather,
                "grainAmount": r.effects.grain_amount,
                "grainSize": r.effects.grain_size,
                "grainRoughness": r.effects.grain_roughness,
            })),
            geometry: Some(json!({
                "crop": {
                    "x": crop.left,
                    "y": crop.top,
                    "w": (crop.right - crop.left).max(0.01),
                    "h": (crop.bottom - crop.top).max(0.01),
                },
                "aspectRatio": aspect,
                "straightenDeg": -crop.angle_deg,
                "perspectiveV": r.perspective.vertical,
                "perspectiveH": r.perspective.horizontal,
                "flipH": r.perspective.flip_h,
                "flipV": r.perspective.flip_v,
            })),
            masks: Some(r.filters.iter().filter_map(mask_from_filter).collect()),
            spots: Some(
                r.spots
                    .iter()
                    .map(|s| {
                        let src = s.source_xy.unwrap_or(s.target_xy);
                        json!({
                            "id": s.id, "mode": s.mode,
                            "x": s.target_xy[0], "y": s.target_xy[1],
                            "srcX": src[0], "srcY": src[1],
                            "radius": s.radius_norm,
                            "feather": s.feather * 100.0,
                            "opacity": s.opacity * 100.0,
                        })
                    })
                    .collect(),
            ),
        }
    }

    /// 配方 + 分支附带的光学实验 / AI 程序 / 故事线一并写进核心配方 `extra`（导出、侧车、CLI 共用同一份）。
    pub fn to_alba_recipe_with(
        &self,
        asset_id: &str,
        label: &str,
        extras: &BranchExtras,
    ) -> Result<AlbaEditRecipe, String> {
        let mut r = self.to_alba_recipe(asset_id, label);
        extras.apply(&mut r)?;
        Ok(r)
    }
}

/// 分支附带层：光学实验（前端或核心格式）、AI 程序、动态故事线步骤、分镜游标与基线。
///
/// 字段为 `None` 表示「这次没传」，保存时沿用侧车里该分支原有的值；
/// `clear_*` 为真时显式写 `null`，引擎按受控键语义把它从侧车里删掉，重扫不会复活。
#[derive(Debug, Clone, Default)]
pub struct BranchExtras {
    pub optical_lab: Option<Value>,
    pub ai_program: Option<AiProgram>,
    pub storyboard_steps: Option<Vec<Value>>,
    pub storyboard_index: Option<u32>,
    pub baseline_optical_lab: Option<Value>,
    pub baseline_ai_program: Option<Value>,
    pub clear_optical_lab: bool,
    pub clear_ai_program: bool,
    pub clear_storyboard_steps: bool,
}

impl BranchExtras {
    fn apply(&self, r: &mut AlbaEditRecipe) -> Result<(), String> {
        if self.clear_optical_lab {
            r.extra.insert("ui_optical_lab".into(), Value::Null);
            r.extra.insert("optical_lab".into(), Value::Null);
        } else if let Some(opt) = &self.optical_lab {
            let core = optical_core_from_value(opt.clone())?;
            r.extra.insert(
                "optical_lab".into(),
                serde_json::to_value(&core).map_err(|e| e.to_string())?,
            );
            if is_ui_optical(opt) {
                r.extra.insert("ui_optical_lab".into(), opt.clone());
            }
        }
        if self.clear_ai_program {
            r.extra.insert("ai_program".into(), Value::Null);
        } else if let Some(p) = &self.ai_program {
            r.extra.insert(
                "ai_program".into(),
                serde_json::to_value(p).map_err(|e| e.to_string())?,
            );
        }
        if self.clear_storyboard_steps {
            for k in [
                "storyboard_steps",
                "storyboard_index",
                "storyboard_baseline",
            ] {
                r.extra.insert(k.into(), Value::Null);
            }
            return Ok(());
        }
        if let Some(steps) = &self.storyboard_steps {
            r.extra
                .insert("storyboard_steps".into(), Value::Array(steps.clone()));
        }
        if let Some(i) = self.storyboard_index {
            r.extra.insert("storyboard_index".into(), json!(i));
        }
        if self.baseline_optical_lab.is_some() || self.baseline_ai_program.is_some() {
            r.extra.insert(
                "storyboard_baseline".into(),
                json!({
                    "optical_lab": self.baseline_optical_lab,
                    "ai_program": self.baseline_ai_program,
                }),
            );
        }
        Ok(())
    }
}

/// 侧车里的一条分支，字段与 `tauriBridge.ts` 的 `SavedBranchDto` 逐字对齐。
#[derive(Debug, Clone, Serialize)]
pub struct SavedBranchDto {
    pub id: String,
    pub branch_revision: u64,
    pub parent_id: Option<String>,
    pub label: String,
    pub author: String,
    pub model_name: Option<String>,
    pub created_at: String,
    pub recipe: UiDevelopRecipe,
    pub optical_lab: Option<Value>,
    pub ai_program: Option<Value>,
    pub baseline_optical_lab: Option<Value>,
    pub baseline_ai_program: Option<Value>,
    pub storyboard_steps: Option<Value>,
    pub storyboard_index: Option<u32>,
}

fn author_to_ui(r: &AlbaEditRecipe) -> &'static str {
    let tool = r.provenance.tool.to_ascii_lowercase();
    if tool.contains("mobile")
        || tool.contains("sync")
        || r.recipe_id.as_str().starts_with("remote")
    {
        return "mobile";
    }
    match r.provenance.author {
        EditAuthor::AiSystem1 | EditAuthor::AiSystem2 | EditAuthor::MatchLook => "ai_system2",
        EditAuthor::Preset | EditAuthor::Import => "preset",
        _ => "human",
    }
}

/// Unix 毫秒 → 北京时间 `YYYY-MM-DD HH:MM`。
fn format_beijing_ms(ms: i64) -> String {
    let secs = ms.div_euclid(1000) + 8 * 3600;
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    // Howard Hinnant civil_from_days
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02} {:02}:{:02}",
        sod / 3600,
        (sod % 3600) / 60
    )
}

/// 侧车里的光学实验 → 前端 `OpticalLabConfig`（优先界面原样，其次从核心格式反推）。
fn optical_ui_from_recipe(r: &AlbaEditRecipe) -> Option<Value> {
    if let Some(v) = r.extra.get("ui_optical_lab").filter(|v| v.is_object()) {
        return Some(v.clone());
    }
    let core: OpticalLabConfig =
        serde_json::from_value(r.extra.get("optical_lab")?.clone()).ok()?;
    serde_json::to_value(UiOpticalLabInput::from_core(&core)).ok()
}

/// 分镜基线（进入分镜前的光学实验 / AI 程序快照）里的一项；没存或存的是 null 时为 `None`。
fn baseline_part(r: &AlbaEditRecipe, key: &str) -> Option<Value> {
    r.extra
        .get("storyboard_baseline")?
        .get(key)
        .filter(|v| v.is_object())
        .cloned()
}

/// 侧车文件 → 未删除分支、当前分支、星级、旗标。
pub fn restore_from_sidecar(
    file: &SidecarFile,
) -> (Vec<SavedBranchDto>, Option<String>, i32, &'static str) {
    let branches: Vec<SavedBranchDto> = file
        .recipes
        .iter()
        .filter(|r| !file.trashed.contains_key(r.recipe_id.as_str()))
        .map(|r| {
            let created_ms = file
                .created_at_ms
                .get(r.recipe_id.as_str())
                .copied()
                .filter(|&ms| ms > 0)
                .unwrap_or(r.provenance.created_at_ms);
            SavedBranchDto {
                id: r.recipe_id.to_string(),
                branch_revision: alba_app::sidecar_branch_revision(r),
                parent_id: r.parent_recipe_id.as_ref().map(ToString::to_string),
                label: if r.label.trim().is_empty() {
                    "已保存分支".into()
                } else {
                    r.label.clone()
                },
                author: author_to_ui(r).into(),
                model_name: r.provenance.model.clone(),
                created_at: if created_ms > 0 {
                    format_beijing_ms(created_ms)
                } else {
                    String::new()
                },
                recipe: UiDevelopRecipe::from_alba_recipe(r),
                optical_lab: optical_ui_from_recipe(r),
                ai_program: r.extra.get("ai_program").filter(|v| v.is_object()).cloned(),
                baseline_optical_lab: baseline_part(r, "optical_lab"),
                baseline_ai_program: baseline_part(r, "ai_program"),
                storyboard_steps: r
                    .extra
                    .get("storyboard_steps")
                    .filter(|v| v.is_array())
                    .cloned(),
                storyboard_index: r
                    .extra
                    .get("storyboard_index")
                    .and_then(Value::as_u64)
                    .and_then(|i| u32::try_from(i).ok()),
            }
        })
        .collect();
    let active = file
        .head_recipe_id
        .as_ref()
        .map(ToString::to_string)
        .filter(|id| branches.iter().any(|b| &b.id == id))
        .or_else(|| branches.last().map(|b| b.id.clone()));
    let flag = match file.flag {
        f if f > 0 => "pick",
        f if f < 0 => "reject",
        _ => "none",
    };
    (branches, active, file.rating.clamp(0, 5), flag)
}

#[derive(Debug, Clone, Serialize)]
pub struct ScannedAssetDto {
    pub asset_id: String,
    pub file_path: String,
    pub filename: String,
    pub format: String,
    pub camera: String,
    pub lens: String,
    pub width: u32,
    pub height: u32,
    pub iso: Option<u32>,
    pub exposure_time_s: Option<f32>,
    pub f_number: Option<f32>,
    pub focal_length_mm: Option<f32>,
    pub preview_data_url: Option<String>,
    pub cull_score: Option<f32>,
    pub cull_pick: String,
    pub saved_branches: Option<Vec<SavedBranchDto>>,
    pub saved_active_branch_id: Option<String>,
    pub saved_rating: Option<i32>,
    pub saved_flag: Option<String>,
    /// 这张照片读取中遇到的问题原文（读不出元数据、侧车损坏等）；没有问题时不输出
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub load_errors: Vec<String>,
    /// 侧车层面的问题（例如复制来的别的照片的旧侧车已被隔离）；没有问题时不输出
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sidecar_errors: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AssetPreviewDto {
    pub data_url: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct DarkroomBaseDto {
    /// 中性显影 JPEG：WebGL2 / Canvas2D 降级与缩略图用
    pub data_url: String,
    pub width: u32,
    pub height: u32,
    pub dcp_profile: Option<String>,
    pub elapsed_ms: f64,
    /// 场景线性 Rec.2020 RGBA16F（小端，`width × height × 8` 字节）的 base64，WebGPU 直接上传 `rgba16float`
    pub linear_rgba16f_b64: Option<String>,
    pub is_linear_rec2020: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RecentFoldersDto {
    pub folders: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DevelopedPreviewDto {
    pub width: u32,
    pub height: u32,
    pub data_url: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SaveSidecarDto {
    pub sidecar_path: String,
    /// 实际落盘的分支编号（前端以此为准更新本地分支 ID）
    pub recipe_id: String,
    /// 迟到的请求没有写盘，修订号为锁内看到的当前值。
    #[serde(default)]
    pub stale_ignored: bool,
    #[serde(default)]
    pub branch_revision: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportResultDto {
    pub exported: usize,
    pub failed: usize,
    pub output_dir: String,
    pub written_path: String,
    pub width: u32,
    pub height: u32,
    pub color_space: String,
    pub bit_depth: u8,
    pub elapsed_ms: f64,
    /// 成片是否已推送到手机「沙发审片台」（协同服务没开时为 false，且无警告）
    pub gallery_published: bool,
    /// 成片已保存、但推送手机失败时的原因
    pub gallery_warning: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GatewayProbeDto {
    pub url: String,
    pub online: bool,
    pub models: Vec<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExecutorProbeDto {
    pub kind: String,
    pub available: bool,
    pub binary_path: Option<String>,
    pub version: Option<String>,
}

/// 本机执行器的模型选项，沿用执行器给出的排序。
#[derive(Debug, Serialize)]
pub struct ExecutorModelDto {
    pub id: String,
    pub display_name: String,
    pub supports_image_generation: bool,
    pub is_default: bool,
}

/// 创意工作室的 Codex 生图请求，原片为空时使用纯文生图。
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CodexImageGenRequestDto {
    pub file_path: Option<String>,
    pub recipe: Option<UiDevelopRecipe>,
    pub prompt: String,
    pub model: Option<String>,
    pub thinking: Option<String>,
    pub aspect_ratio: Option<String>,
    pub pin_notes: Option<Vec<String>>,
    pub super_fuse_with_original: bool,
    pub fusion_detail_strength: Option<f32>,
    pub output_dir: Option<String>,
}

/// 成图与融合前原图的路径、像素尺寸及预览，耗时单位为毫秒。
#[derive(Debug, Serialize)]
pub struct CodexImageGenResultDto {
    pub generated_path: String,
    pub final_path: String,
    pub fused_with_original: bool,
    pub generated_width: u32,
    pub generated_height: u32,
    pub final_width: u32,
    pub final_height: u32,
    pub preview_data_url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_generated_preview_data_url: Option<String>,
    pub model_used: String,
    pub assistant_note: String,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiRoleSlotBinding {
    pub slot_id: String,
    pub source: String,
    pub provider: String,
    pub model: String,
    pub thinking: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiLlmCollaboratorConfig {
    pub active_source_tab: String,
    pub gateway_url: String,
    pub selected_gateway_model: String,
    pub executor_kind: String,
    #[serde(default)]
    pub executor_model: String,
    #[serde(default)]
    pub codex_image_model: String,
    pub cloud_provider: String,
    pub cloud_endpoint: String,
    pub cloud_model: String,
    pub cloud_vision_enabled: bool,
    pub role_slots: Vec<UiRoleSlotBinding>,
    pub active_slot_id: String,
}

/// AI 实际执行的一步，与 `tauriBridge.ts` 的 `AiExecutedStepDto` 逐字对齐。
#[derive(Debug, Clone, Serialize)]
pub struct AiExecutedStepDto {
    pub id: String,
    pub label: String,
    pub rationale: String,
    pub tool_name: String,
    pub author: String,
    /// 这一步执行后的完整配方
    pub recipe_snapshot: Option<UiDevelopRecipe>,
    /// 这一步改动的顶层字段（执行后值）
    pub delta: Option<Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AiEditResultDto {
    pub model_used: String,
    pub reply: String,
    pub updated_recipe: Option<UiDevelopRecipe>,
    pub steps_applied: usize,
    pub elapsed_ms: u64,
    pub steps: Vec<AiExecutedStepDto>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchJobDto {
    pub id: String,
    pub batch_name: String,
    pub total_photos: usize,
    pub completed_photos: usize,
    pub failed_photos: usize,
    pub status: String,
    pub model_label: String,
    pub concurrency: usize,
    pub checkpoint_id: String,
    pub goal_summary: String,
    pub last_error: Option<String>,
    /// 第几次运行（每次续跑 +1）；旧运行的收尾不会覆盖新运行
    pub run_generation: u64,
}

/// 后台批修任务元数据，持久化在 `<检查点目录>/job.json`，重启软件后可续跑。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchJobMeta {
    pub job_id: String,
    pub folder: String,
    pub batch_name: String,
    pub goal_prompt: String,
    pub config: UiLlmCollaboratorConfig,
    pub concurrency: usize,
    pub checkpoint_dir: String,
    pub status: String,
    pub done: usize,
    pub failed: usize,
    pub total: usize,
    pub last_error: Option<String>,
    pub model_label: String,
    /// 任务创建时锁定的照片清单（续跑时沿用，不重新扫目录）
    pub photos: Vec<String>,
    /// 第几次运行（旧版 job.json 没有此字段时为 0）
    #[serde(default)]
    pub run_generation: u64,
}

impl BatchJobMeta {
    fn meta_path(&self) -> PathBuf {
        Path::new(&self.checkpoint_dir).join("job.json")
    }

    fn save(&self) -> Result<(), String> {
        std::fs::create_dir_all(Path::new(&self.checkpoint_dir).join("logs"))
            .map_err(|e| format!("创建检查点目录失败：{e}"))?;
        let txt = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        let path = self.meta_path();
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, txt).map_err(|e| format!("写任务元数据失败：{e}"))?;
        std::fs::rename(&tmp, &path).map_err(|e| format!("写任务元数据失败：{e}"))
    }

    fn load_all(root: &Path) -> Vec<Self> {
        let Ok(entries) = std::fs::read_dir(root) else {
            return Vec::new();
        };
        let mut jobs: Vec<(std::time::SystemTime, Self)> = entries
            .flatten()
            .filter_map(|e| {
                let path = e.path().join("job.json");
                let txt = std::fs::read_to_string(&path).ok()?;
                let job: Self = serde_json::from_str(&txt).ok()?;
                let t = std::fs::metadata(&path).and_then(|m| m.modified()).ok()?;
                Some((t, job))
            })
            .collect();
        jobs.sort_by_key(|(t, _)| *t);
        jobs.into_iter().map(|(_, j)| j).collect()
    }

    /// 从检查点读真实进度（已完成 / 失败）。
    fn refresh_progress(&mut self) {
        if let Ok(records) = JsonCheckpointStore::new(&self.checkpoint_dir).load(&self.job_id) {
            self.done = records
                .iter()
                .filter(|r| r.status == ItemStatus::Done)
                .count();
            self.failed = records
                .iter()
                .filter(|r| r.status == ItemStatus::Failed)
                .count();
        }
    }

    fn to_dto(&self) -> BatchJobDto {
        BatchJobDto {
            id: self.job_id.clone(),
            batch_name: self.batch_name.clone(),
            total_photos: self.total,
            completed_photos: self.done,
            failed_photos: self.failed,
            status: self.status.clone(),
            model_label: self.model_label.clone(),
            concurrency: self.concurrency,
            checkpoint_id: self.checkpoint_dir.clone(),
            goal_summary: self.goal_prompt.clone(),
            last_error: self.last_error.clone(),
            run_generation: self.run_generation,
        }
    }
}

fn batch_checkpoint_root() -> PathBuf {
    default_alba_data_dir().join("batch_checkpoints")
}

#[derive(Debug, Clone, Serialize)]
pub struct PresetGeneDto {
    pub id: String,
    pub name: String,
    pub source_kind: String,
    pub warmth: f32,
    pub contrast_axis: f32,
    pub category: String,
    /// 解析出的前端配方增量（只含与中性配方不同的顶层字段）；仅建索引时为空对象
    pub delta: serde_json::Value,
    /// 只建了索引、没有解析出可套用参数
    pub indexed_only: bool,
    /// 预设引用的 LUT 文件找不到
    pub missing_lut: bool,
    /// LUT 资源状态："builtin" / "ok" / "missing"；不含 LUT 时为空
    pub lut_resource_status: Option<String>,
    /// LUT 逻辑 ID 或绝对路径（与 `delta.lutId` 一致）
    pub lut_id: Option<String>,
    pub lut_strength: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImportPresetsDto {
    /// 真正解析出白盒参数、可直接套用的条数
    pub imported: usize,
    /// 只建了索引、没有解析参数的条数（无 `presets.json` 时的目录扫描）
    pub indexed_only: usize,
    pub failed: usize,
    pub presets: Vec<PresetGeneDto>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PairedDeviceDto {
    pub id: String,
    pub name: String,
    pub platform: String,
    pub paired_at: String,
    pub last_used_at: Option<String>,
    pub revoked_at: Option<String>,
    /// 设备权限范围；空表示完整权限（配对时未限定）
    pub scopes: Vec<String>,
}

impl From<alba_sync::pairing::Device> for PairedDeviceDto {
    fn from(d: alba_sync::pairing::Device) -> Self {
        Self {
            id: d.id,
            name: d.name,
            platform: d.platform,
            paired_at: d.created_at,
            last_used_at: d.last_used_at,
            revoked_at: d.revoked_at,
            scopes: d.scopes,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SyncStatusDto {
    pub running: bool,
    pub bind_addr: String,
    pub share_url: String,
    pub pairing_enabled: bool,
    pub active_code: Option<String>,
    pub code_expires_at: Option<String>,
    pub devices: Vec<PairedDeviceDto>,
    pub inspiration_count: usize,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SyncInspirationDto {
    pub id: String,
    pub filename: String,
    pub note: String,
    pub tags: Vec<String>,
    pub sentiment: String,
    pub palette_hex: Vec<String>,
    pub summary: String,
    pub memory_rules: Vec<String>,
    pub created_at: String,
}

fn parse_thinking(level: &str) -> ThinkingLevel {
    ThinkingLevel::from_text(level)
}

fn official_api_kind(provider: &str) -> OfficialApiKind {
    let p = provider.to_ascii_lowercase();
    match p.as_str() {
        "anthropic" | "claude" => OfficialApiKind::Anthropic,
        "gemini" | "google" => OfficialApiKind::Gemini,
        "deepseek" => OfficialApiKind::DeepSeek,
        "openrouter" => OfficialApiKind::OpenRouter,
        "openai" | "gpt" => OfficialApiKind::OpenAi,
        "custom" => OfficialApiKind::Custom("custom".into()),
        s if s.contains("claude") || s.contains("anthropic") => OfficialApiKind::Anthropic,
        s if s.contains("gemini") => OfficialApiKind::Gemini,
        s if s.contains("deepseek") => OfficialApiKind::DeepSeek,
        s if s.contains("openrouter") => OfficialApiKind::OpenRouter,
        _ => OfficialApiKind::OpenAi,
    }
}

fn local_executor(name: &str) -> Option<(ExecutorKind, &'static str)> {
    match name.trim() {
        "codex" | "codex_cli" => Some((ExecutorKind::CodexCli, "gpt-6.3-astra")),
        "claude" | "claude_code_cli" => Some((ExecutorKind::ClaudeCodeCli, "claude-opus-5-5")),
        "antigravity" | "antigravity_cli" | "agy" => {
            Some((ExecutorKind::AntigravityCli, "gemini-4-neon"))
        }
        "pi" | "pi_cli" => Some((ExecutorKind::PiCli, "pi-acp-bridge")),
        _ => None,
    }
}

/// 将当前页签或角色槽的模型选择转换成引擎配置。
pub fn resolve_ui_llm_slot(cfg: &UiLlmCollaboratorConfig) -> ModelSlot {
    let defaults = LlmSettings::default();
    let mut slot = defaults
        .slot(&ModelSlotRole::DarkroomMaster)
        .unwrap_or_else(|| defaults.slots[0].clone());

    match cfg.active_source_tab.as_str() {
        "local_gateway" => {
            slot.source = ProviderSource::LocalGateway {
                gateway: GatewayKind::Magpie,
                base_url: Some(cfg.gateway_url.clone()),
            };
            if !cfg.selected_gateway_model.trim().is_empty() {
                slot.model_id = cfg.selected_gateway_model.trim().to_owned();
            }
        }
        "local_executor" => {
            let (kind, default_model) = local_executor(&cfg.executor_kind)
                .unwrap_or((ExecutorKind::CodexCli, "gpt-6.3-astra"));
            let model = cfg.executor_model.trim();
            let model = if kind == ExecutorKind::CodexCli {
                model.strip_prefix("codex/").unwrap_or(model).trim()
            } else {
                model
            };
            slot.model_id = if model.is_empty() {
                default_model
            } else {
                model
            }
            .to_owned();
            slot.source = ProviderSource::LocalExecutor {
                executor: kind,
                program: None,
                args: Vec::new(),
            };
        }
        "cloud_api" => {
            let kind = official_api_kind(&cfg.cloud_provider);
            let base_url = if cfg.cloud_endpoint.trim().is_empty() {
                None
            } else {
                Some(cfg.cloud_endpoint.trim().to_owned())
            };
            slot.source = ProviderSource::OfficialApi {
                api: kind,
                base_url,
            };
            if !cfg.cloud_model.trim().is_empty() {
                slot.model_id = cfg.cloud_model.trim().to_owned();
            }
            slot.permit_images = Some(cfg.cloud_vision_enabled);
        }
        _ => {
            if let Some(binding) = cfg
                .role_slots
                .iter()
                .find(|b| b.slot_id == cfg.active_slot_id)
            {
                slot.model_id = binding.model.clone();
                slot.thinking = parse_thinking(&binding.thinking);
                if binding.source == "local_gateway" {
                    slot.source = ProviderSource::LocalGateway {
                        gateway: GatewayKind::Magpie,
                        base_url: Some(cfg.gateway_url.clone()),
                    };
                } else if binding.source == "cloud_api" {
                    let provider = binding.provider.to_ascii_lowercase();
                    // 角色槽的厂商与云端页签一致时沿用其自定义地址，否则用官方默认地址
                    let base_url = (provider == cfg.cloud_provider.to_ascii_lowercase()
                        && !cfg.cloud_endpoint.trim().is_empty())
                    .then(|| cfg.cloud_endpoint.trim().to_owned());
                    slot.source = ProviderSource::OfficialApi {
                        api: official_api_kind(&provider),
                        base_url,
                    };
                    slot.permit_images = Some(cfg.cloud_vision_enabled);
                } else if binding.source == "local_executor" {
                    let kind = match binding.provider.to_ascii_lowercase().as_str() {
                        s if s.contains("claude") => ExecutorKind::ClaudeCodeCli,
                        s if s.contains("agy") || s.contains("anti") => {
                            ExecutorKind::AntigravityCli
                        }
                        s if s.contains("pi") => ExecutorKind::PiCli,
                        _ => ExecutorKind::CodexCli,
                    };
                    slot.source = ProviderSource::LocalExecutor {
                        executor: kind,
                        program: None,
                        args: Vec::new(),
                    };
                }
            }
        }
    }
    slot
}

/// 用 `naga 31` 验证共享 WGSL 的语法、类型安全与 Windows DX12 HLSL（SM 5.1）交叉翻译兼容性。
pub fn validate_wgsl_and_dx12(source: &str) -> ShaderValidationReport {
    let t0 = Instant::now();
    let module = match naga::front::wgsl::parse_str(source) {
        Ok(m) => m,
        Err(err) => {
            return ShaderValidationReport {
                valid: false,
                uniform_bytes: std::mem::size_of::<DevelopUniforms>(),
                entry_points: vec![],
                hlsl_sm51_ok: false,
                hlsl_bytes: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                error: Some(err.emit_to_string(source)),
            };
        }
    };

    let entry_points: Vec<String> = module
        .entry_points
        .iter()
        .map(|ep| format!("{:?}:{}", ep.stage, ep.name))
        .collect();

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = match validator.validate(&module) {
        Ok(i) => i,
        Err(err) => {
            return ShaderValidationReport {
                valid: false,
                uniform_bytes: std::mem::size_of::<DevelopUniforms>(),
                entry_points,
                hlsl_sm51_ok: false,
                hlsl_bytes: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                error: Some(err.emit_to_string(source)),
            };
        }
    };

    let mut hlsl_buf = String::new();
    let hlsl_options = naga::back::hlsl::Options {
        shader_model: naga::back::hlsl::ShaderModel::V5_1,
        ..Default::default()
    };
    let pipeline_options = naga::back::hlsl::PipelineOptions::default();
    let mut writer = naga::back::hlsl::Writer::new(&mut hlsl_buf, &hlsl_options, &pipeline_options);
    let (hlsl_ok, hlsl_err) = match writer.write(&module, &info, None) {
        Ok(_) => (true, None),
        Err(err) => (false, Some(err.to_string())),
    };

    ShaderValidationReport {
        valid: hlsl_ok,
        uniform_bytes: std::mem::size_of::<DevelopUniforms>(),
        entry_points,
        hlsl_sm51_ok: hlsl_ok,
        hlsl_bytes: hlsl_buf.len(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        error: hlsl_err,
    }
}

/// CPU f32 数学参考实现（与 `alba_develop.wgsl` 同步），用于回归测试对拍。
#[allow(clippy::excessive_precision)]
pub mod cpu_oracle {
    pub fn signed_cbrt(x: f32) -> f32 {
        x.signum() * x.abs().cbrt()
    }

    pub fn linear_srgb_to_oklab(c: [f32; 3]) -> [f32; 3] {
        let l = 0.4122214708 * c[0] + 0.5363325363 * c[1] + 0.0514459929 * c[2];
        let m = 0.2119034982 * c[0] + 0.6806995451 * c[1] + 0.1073969566 * c[2];
        let s = 0.0883024619 * c[0] + 0.2817188376 * c[1] + 0.6299787005 * c[2];
        let l_ = signed_cbrt(l);
        let m_ = signed_cbrt(m);
        let s_ = signed_cbrt(s);
        [
            0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        ]
    }

    pub fn oklab_to_linear_srgb(lab: [f32; 3]) -> [f32; 3] {
        let l_ = lab[0] + 0.3963377774 * lab[1] + 0.2158037573 * lab[2];
        let m_ = lab[0] - 0.1055613458 * lab[1] - 0.0638541728 * lab[2];
        let s_ = lab[0] - 0.0894841775 * lab[1] - 1.2914855480 * lab[2];
        let l = l_ * l_ * l_;
        let m = m_ * m_ * m_;
        let s = s_ * s_ * s_;
        [
            4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
        ]
    }

    pub fn agx_tonemap(val_in: [f32; 3]) -> [f32; 3] {
        let v0 = [val_in[0].max(0.0), val_in[1].max(0.0), val_in[2].max(0.0)];
        let inset = [
            0.842479062253094 * v0[0] + 0.0784335999999992 * v0[1] + 0.0792237451477643 * v0[2],
            0.0423282422610123 * v0[0] + 0.878468636469772 * v0[1] + 0.0791661274605434 * v0[2],
            0.0423756549057051 * v0[0] + 0.0784336 * v0[1] + 0.879142973793104 * v0[2],
        ];
        let min_ev = -12.47393_f32;
        let max_ev = 4.026069_f32;
        let mut t = [0.0_f32; 3];
        for i in 0..3 {
            let x =
                ((inset[i].max(1e-6).log2().clamp(min_ev, max_ev)) - min_ev) / (max_ev - min_ev);
            let x2 = x * x;
            let x4 = x2 * x2;
            t[i] = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x
                + 0.4298 * x2
                + 0.1191 * x
                - 0.00232;
        }
        let out = [
            1.19687900512017 * t[0] - 0.0980208811401368 * t[1] - 0.0990297440797205 * t[2],
            -0.0528968517574562 * t[0] + 1.15190312990417 * t[1] - 0.0989611768448433 * t[2],
            -0.0529716355144438 * t[0] - 0.0980434501171241 * t[1] + 1.15107367264116 * t[2],
        ];
        [
            out[0].clamp(0.0, 1.0).powf(2.2),
            out[1].clamp(0.0, 1.0).powf(2.2),
            out[2].clamp(0.0, 1.0).powf(2.2),
        ]
    }
}

#[tauri::command]
fn validate_shared_wgsl() -> ShaderValidationReport {
    validate_wgsl_and_dx12(SHARED_DEVELOP_WGSL)
}

#[tauri::command]
fn get_system_probe() -> SystemProbe {
    let (updater_configured, updater_endpoint, updater_note) =
        updater_status_from_conf(TAURI_CONF_JSON);
    SystemProbe {
        app_name: "Alba（晨曦）",
        version: env!("CARGO_PKG_VERSION"),
        license: "MIT OR Apache-2.0",
        rust_edition: "2024",
        target_os: std::env::consts::OS,
        updater_configured,
        updater_endpoint,
        updater_note,
        uniform_bytes: std::mem::size_of::<DevelopUniforms>(),
    }
}

#[tauri::command]
fn prepare_feedback_bundle(draft: FeedbackDraft) -> FeedbackBundleResult {
    let active_recipe = if draft.include_recipe {
        draft
            .recipe_json
            .as_deref()
            .and_then(|s| AlbaEditRecipe::from_json(s).ok())
    } else {
        None
    };
    let bundle = alba_app::build_feedback_bundle(&alba_app::FeedbackInput {
        repo: "hj-smith/alba".into(),
        app_version: env!("CARGO_PKG_VERSION").into(),
        title: draft.title,
        description: format!(
            "{}\n\n- 渲染后端：{}\n- 交互帧时 p95：{:.2} ms",
            draft.summary.trim(),
            draft.gpu_backend,
            draft.fps_p95_ms
        ),
        category: "feedback".into(),
        adapter: None,
        active_recipe,
        tail_logs: Vec::new(),
    });
    FeedbackBundleResult {
        issue_url_preview: bundle.prefilled_github_url,
        payload_bytes: bundle.issue_body_markdown.len(),
        sanitized_markdown: bundle.issue_body_markdown,
    }
}

/// 原片内嵌预览做图库缩略图：小于 1024px 原样返回；全尺寸内嵌 JPEG（如 Z7II 的 8256px）缩成 512px，
/// 免得一次扫描把几百 MB 图片塞进 IPC。
fn embedded_thumbnail(path: &Path) -> Result<Option<AssetPreviewDto>, String> {
    let Some(p) = FlashRawDecoder
        .extract_preview(path)
        .map_err(|e| format!("读取内嵌预览失败：{e}"))?
    else {
        return Ok(None);
    };
    let long = p.width.max(p.height);
    if long <= 1024 {
        return Ok(Some(AssetPreviewDto {
            data_url: format!("data:image/jpeg;base64,{}", B64.encode(&p.jpeg)),
            width: p.width,
            height: p.height,
        }));
    }
    let thumb = alba_sync::ingest::prepare(p.jpeg, None)
        .map_err(|e| format!("缩小内嵌预览失败：{e}"))?
        .thumb;
    let scale = 512.0 / long as f32;
    Ok(Some(AssetPreviewDto {
        data_url: format!("data:image/webp;base64,{}", B64.encode(&thumb)),
        width: ((p.width as f32 * scale).round() as u32).max(1),
        height: ((p.height as f32 * scale).round() as u32).max(1),
    }))
}

/// 读取一张原片：EXIF/尺寸、（可选）内嵌预览、稳定内容 ID、侧车里的全部分支与星级旗标。
fn build_scanned_asset(
    path: &Path,
    with_preview: bool,
    cull: Option<(f32, String)>,
) -> Result<ScannedAssetDto, String> {
    let decoder = FlashRawDecoder;
    let mut load_errors = Vec::new();
    let info = match decoder.probe(path) {
        Ok(i) => Some(i),
        Err(e) => {
            load_errors.push(format!("读取 EXIF 失败：{e}"));
            None
        }
    };
    let preview_data_url = if with_preview {
        match embedded_thumbnail(path) {
            Ok(p) => p.map(|p| p.data_url),
            Err(e) => {
                load_errors.push(e);
                None
            }
        }
    } else {
        None
    };
    let sidecar = match read_sidecar_file(path) {
        Ok(f) => f,
        Err(e) => {
            load_errors.push(format!(
                "侧车 {} 读取失败：{e}",
                sidecar_path_for(path).display()
            ));
            None
        }
    };
    // 主键永远是当前原片的内容指纹（路径+大小+修改时间命中本机缓存时不重读原片）；
    // 侧车里的旧 ID 只用来核对：替换过原片或复制来的旧侧车不能把别的照片身份带进来
    let asset_id = canonical_asset_id_cached(path)
        .map_err(|e| format!("{}：读取原片失败：{e}", path.display()))?
        .to_string();
    // 侧车（或其中任一分支）属于另一张照片：整份隔离，绝不把别的照片的分支、配方、星级、旗标套到这张上
    let mut sidecar_errors = Vec::new();
    let sidecar = sidecar.filter(|f| match sidecar_owner_conflict(f, path, &asset_id) {
        Some(other) => {
            sidecar_errors.push(format!(
                "检测到跨片旧侧车（属于另一张照片 {other}，已隔离，保存时将保留备份），本片按干净默认态载入"
            ));
            false
        }
        None => true,
    });
    let (saved_branches, saved_active_branch_id, saved_rating, saved_flag) = match &sidecar {
        Some(f) => {
            let (branches, active, rating, flag) = restore_from_sidecar(f);
            (
                (!branches.is_empty()).then_some(branches),
                active,
                Some(rating),
                Some(flag.to_owned()),
            )
        }
        None => (None, None, None, None),
    };
    let filename = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let (cull_score, cull_pick) = match cull {
        Some((score, pick)) => (Some(score), pick),
        None => (None, "unrated".into()),
    };
    Ok(ScannedAssetDto {
        asset_id,
        file_path: path.to_string_lossy().into_owned(),
        filename,
        format: path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("RAW")
            .to_ascii_uppercase(),
        camera: info
            .as_ref()
            .map(|i| format!("{} {}", i.make, i.model).trim().to_owned())
            .unwrap_or_else(|| "RAW 机身".into()),
        lens: info
            .as_ref()
            .and_then(|i| i.lens.clone())
            .unwrap_or_else(|| "未知镜头".into()),
        width: info.as_ref().map(|i| i.width).unwrap_or(0),
        height: info.as_ref().map(|i| i.height).unwrap_or(0),
        iso: info.as_ref().and_then(|i| i.iso).map(|v| v.round() as u32),
        exposure_time_s: info.as_ref().and_then(|i| i.exposure_time_s),
        f_number: info.as_ref().and_then(|i| i.f_number),
        focal_length_mm: info.as_ref().and_then(|i| i.focal_length_mm),
        preview_data_url,
        cull_score,
        cull_pick,
        saved_branches,
        saved_active_branch_id,
        saved_rating,
        saved_flag,
        load_errors,
        sidecar_errors,
    })
}

/// 侧车（原片 ID 或任一分支的资产 ID）属于另一张照片时返回那张照片的 ID。
/// 早期以原始文件名占位的旧侧车不算冲突。
fn sidecar_owner_conflict(file: &SidecarFile, raw: &Path, asset_id: &str) -> Option<String> {
    let name = raw
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    file.conflicting_asset(&name, &AssetId::new(asset_id))
        .map(ToString::to_string)
}

/// 多线程读取一批原片（保持输入顺序）；前 48 张附带内嵌预览，其余由 `load_asset_preview` 按需懒加载。
fn build_scanned_assets(
    items: Vec<(PathBuf, Option<(f32, String)>)>,
) -> Vec<Result<ScannedAssetDto, String>> {
    let n = items.len();
    let workers = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4)
        .clamp(1, 8)
        .min(n.max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<Result<ScannedAssetDto, String>>>> =
        (0..n).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let (path, cull) = &items[i];
                    let res = build_scanned_asset(path, i < 48, cull.clone());
                    *slots[i].lock().expect("scan slot") = Some(res);
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|m| {
            m.into_inner()
                .expect("scan slot")
                .unwrap_or_else(|| Err("读取线程未返回".into()))
        })
        .collect()
}

fn recent_folders_path() -> PathBuf {
    default_alba_data_dir().join("recent_folders.json")
}

fn same_folder(a: &str, b: &str) -> bool {
    if cfg!(windows) {
        a.trim_end_matches(['\\', '/'])
            .eq_ignore_ascii_case(b.trim_end_matches(['\\', '/']))
    } else {
        a.trim_end_matches('/') == b.trim_end_matches('/')
    }
}

/// 读取最近目录（过滤已不存在的路径）。
pub fn read_recent_folders(store: &Path) -> Vec<String> {
    std::fs::read_to_string(store)
        .ok()
        .and_then(|t| serde_json::from_str::<RecentFoldersDto>(&t).ok())
        .map(|d| d.folders)
        .unwrap_or_default()
        .into_iter()
        .filter(|f| Path::new(f).is_dir())
        .collect()
}

/// 把刚打开的目录置顶写入最近目录（去重、过滤不存在、最多 12 条）。
pub fn push_recent_folders(store: &Path, opened: &[PathBuf]) -> Result<Vec<String>, String> {
    let mut list = read_recent_folders(store);
    for dir in opened.iter().rev() {
        let s = dir.to_string_lossy().into_owned();
        list.retain(|f| !same_folder(f, &s));
        list.insert(0, s);
    }
    list.retain(|f| Path::new(f).is_dir());
    list.truncate(12);
    if let Some(parent) = store.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("创建数据目录失败：{e}"))?;
    }
    let txt = serde_json::to_string_pretty(&RecentFoldersDto {
        folders: list.clone(),
    })
    .map_err(|e| e.to_string())?;
    let tmp = store.with_extension("json.tmp");
    std::fs::write(&tmp, txt).map_err(|e| format!("写最近目录失败：{e}"))?;
    std::fs::rename(&tmp, store).map_err(|e| format!("写最近目录失败：{e}"))?;
    Ok(list)
}

/// 记下用户这次在桌面实际打开的目录与照片清单，手机遥控批修按这份清单固定目标。
fn bind_active_selection(
    active_folder: &Mutex<Option<PathBuf>>,
    active_selection: &Mutex<Option<BatchSnapshot>>,
    folder: PathBuf,
    files: Vec<PathBuf>,
) {
    if let Ok(mut g) = active_folder.lock() {
        *g = Some(folder.clone());
    }
    if let Ok(mut g) = active_selection.lock() {
        *g = Some(BatchSnapshot { folder, files });
    }
}

/// 扫描真实 RAW 目录（零完整解码快速提取内嵌预览 + EXIF + 选片评分 + 侧车分支还原）。
#[tauri::command]
async fn scan_raw_folder(
    state: State<'_, DesktopState>,
    folder: String,
    recursive: bool,
) -> Result<Vec<ScannedAssetDto>, String> {
    let active_folder = Arc::clone(&state.active_folder);
    let active_selection = Arc::clone(&state.active_selection);
    tokio::task::spawn_blocking(move || {
        let dir = PathBuf::from(&folder);
        if !dir.is_dir() {
            return Err(format!("目录不存在或不可读取：{folder}"));
        }
        let summary = scan_and_cull_folder(&dir, recursive).map_err(|e| e.to_string())?;
        let items: Vec<(PathBuf, Option<(f32, String)>)> = summary
            .items
            .into_iter()
            .map(|it| (it.path, Some((it.score, it.pick))))
            .collect();
        bind_active_selection(
            &active_folder,
            &active_selection,
            dir.clone(),
            items.iter().map(|(p, _)| p.clone()).collect(),
        );
        let mut out = Vec::new();
        let mut errors = Vec::new();
        for res in build_scanned_assets(items) {
            match res {
                Ok(a) => out.push(a),
                Err(e) => errors.push(e),
            }
        }
        if out.is_empty() && !errors.is_empty() {
            return Err(format!("目录内原片全部读取失败：{}", errors.join("；")));
        }
        if let Some(first) = out.first_mut() {
            first.load_errors.extend(errors);
        }
        push_recent_folders(&recent_folders_path(), &[dir])?;
        Ok(out)
    })
    .await
    .map_err(|e| format!("扫描线程异常：{e}"))?
}

/// 按需懒加载第 49 张及之后的真片缩略图：优先原片内嵌 JPEG（零解码），没有内嵌预览时用真实显影出图。
#[tauri::command]
async fn load_asset_preview(file_path: String, max_edge: u32) -> Result<AssetPreviewDto, String> {
    tokio::task::spawn_blocking(move || {
        let path = PathBuf::from(&file_path);
        if !path.is_file() {
            return Err(format!("原片不存在：{file_path}"));
        }
        if is_raw_file(&path)
            && let Some(thumb) = embedded_thumbnail(&path)?
        {
            return Ok(thumb);
        }
        let edge = max_edge.clamp(160, 2048);
        let neutral = AlbaEditRecipe::new(AssetId::new(&file_path), RecipeId::new("thumb"));
        let dev = develop_raw_to_photo(
            &path,
            &neutral,
            &DevelopOptions {
                task_class: TaskClass::Background,
                max_long_edge: Some(edge),
                prefer_gpu: true,
                ..DevelopOptions::default()
            },
        )
        .map_err(|e| e.to_string())?;
        let jpeg = encode_jpeg_preview(&dev, edge, 85).map_err(|e| e.to_string())?;
        Ok(AssetPreviewDto {
            data_url: format!("data:image/jpeg;base64,{}", B64.encode(&jpeg)),
            width: dev.image.width,
            height: dev.image.height,
        })
    })
    .await
    .map_err(|e| format!("缩略图线程异常：{e}"))?
}

/// 暗房底图：真实 RAW 的场景线性 Rec.2020 RGBA16F 代理（未经任何显示映射，>1.0 高光原样保留），
/// 前端 WebGPU 直接上传 `rgba16float` 后只做一次显示映射；同时附一张中性显影 JPEG 给降级路径与缩略图。
#[tauri::command]
async fn load_darkroom_base(file_path: String, max_edge: u32) -> Result<DarkroomBaseDto, String> {
    tokio::task::spawn_blocking(move || darkroom_base(Path::new(&file_path), max_edge))
        .await
        .map_err(|e| format!("暗房底图线程异常：{e}"))?
}

pub fn darkroom_base(path: &Path, max_edge: u32) -> Result<DarkroomBaseDto, String> {
    let t0 = Instant::now();
    if !path.is_file() {
        return Err(format!("原片不存在：{}", path.display()));
    }
    let edge = max_edge.clamp(512, 3072);
    let proxy = alba_app::develop_raw_to_linear_proxy_f16(path, edge)
        .map_err(|e| format!("线性底图解码失败：{e}"))?;
    let expected = proxy.width as usize * proxy.height as usize * 8;
    if proxy.rgba16f_le.len() != expected {
        return Err(format!(
            "线性底图字节数 {} 与 {}×{}×8 不符",
            proxy.rgba16f_le.len(),
            proxy.width,
            proxy.height
        ));
    }
    let neutral = AlbaEditRecipe::new(
        AssetId::new(path.to_string_lossy()),
        RecipeId::new("neutral_base"),
    );
    let dev = develop_raw_to_photo(
        path,
        &neutral,
        &DevelopOptions {
            task_class: TaskClass::Interactive,
            max_long_edge: Some(edge),
            prefer_gpu: true,
            ..DevelopOptions::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let jpeg = encode_jpeg_preview(&dev, edge, 92).map_err(|e| e.to_string())?;
    Ok(DarkroomBaseDto {
        data_url: format!("data:image/jpeg;base64,{}", B64.encode(&jpeg)),
        width: proxy.width,
        height: proxy.height,
        dcp_profile: proxy.dcp_profile_name.or(dev.dcp_profile_name),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        linear_rgba16f_b64: Some(B64.encode(&proxy.rgba16f_le)),
        is_linear_rec2020: true,
    })
}

/// 最近打开过的真实目录（`%LOCALAPPDATA%\Alba\recent_folders.json`）。
#[tauri::command]
fn list_recent_folders() -> RecentFoldersDto {
    RecentFoldersDto {
        folders: read_recent_folders(&recent_folders_path()),
    }
}

/// 用 `alba-app`（DX12 GPU / CPU 等价管线 + 本机 `.dcp`）真实显影单张 RAW 代理预览。
#[tauri::command]
async fn develop_raw_preview(
    file_path: String,
    recipe: UiDevelopRecipe,
    max_edge: u32,
) -> Result<DevelopedPreviewDto, String> {
    tokio::task::spawn_blocking(move || {
        let path = PathBuf::from(&file_path);
        let alba_recipe = recipe.to_alba_recipe(&file_path, "桌面暗房");
        let opts = DevelopOptions {
            task_class: TaskClass::Interactive,
            max_long_edge: Some(max_edge.clamp(512, 4096)),
            prefer_gpu: true,
            ..DevelopOptions::default()
        };
        let dev = develop_raw_to_photo(&path, &alba_recipe, &opts).map_err(|e| e.to_string())?;
        let jpeg =
            encode_jpeg_preview(&dev, max_edge.clamp(512, 4096), 88).map_err(|e| e.to_string())?;
        Ok(DevelopedPreviewDto {
            width: dev.image.width,
            height: dev.image.height,
            data_url: format!("data:image/jpeg;base64,{}", B64.encode(&jpeg)),
            elapsed_ms: dev.total_ms,
        })
    })
    .await
    .map_err(|e| format!("显影线程异常：{e}"))?
}

/// 侧车保存会被换号的固定占位编号（旧版前端或其它入口的保留字）。
const PLACEHOLDER_BRANCH_IDS: &[&str] = &["", "ui_active", "ui_preview", "active", "current"];

/// 原子写入非破坏 `<原片>.alba.json` 侧车分支（原片绝对只读；分支编号用前端传入的，空或占位时签发新编号）。
#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn save_sidecar_recipe(
    file_path: String,
    asset_id: String,
    branch_id: Option<String>,
    parent_id: Option<String>,
    label: String,
    recipe: UiDevelopRecipe,
    optical_lab: Option<Value>,
    ai_program: Option<AiProgram>,
    storyboard_steps: Option<Vec<Value>>,
    storyboard_index: Option<u32>,
    baseline_optical_lab: Option<Value>,
    baseline_ai_program: Option<Value>,
    clear_optical_lab: Option<bool>,
    clear_ai_program: Option<bool>,
    clear_storyboard_steps: Option<bool>,
    client_session_id: Option<String>,
    client_write_seq: Option<u64>,
    expected_branch_revision: Option<u64>,
) -> Result<SaveSidecarDto, String> {
    let mut guard = alba_app::next_process_write_guard();
    if let (Some(session_id), Some(write_seq)) = (client_session_id, client_write_seq)
        && !session_id.trim().is_empty()
    {
        guard = guard.with_client(session_id, write_seq);
    }
    guard.expected_branch_revision = expected_branch_revision;
    tokio::task::spawn_blocking(move || {
        let extras = BranchExtras {
            optical_lab,
            ai_program,
            storyboard_steps,
            storyboard_index,
            baseline_optical_lab,
            baseline_ai_program,
            clear_optical_lab: clear_optical_lab == Some(true),
            clear_ai_program: clear_ai_program == Some(true),
            clear_storyboard_steps: clear_storyboard_steps == Some(true),
        };
        let path = Path::new(&file_path);
        save_ticketed_branch(
            path,
            &asset_id,
            branch_id.as_deref(),
            parent_id.as_deref(),
            &label,
            &recipe,
            &extras,
            &guard,
        )
    })
    .await
    .map_err(|e| format!("侧车保存线程异常：{e}"))?
}

/// 前端传来的资产 ID 是真实内容指纹（blake3 64 位十六进制）才用于锁内核验；空白或路径占位按旧语义不核验。
fn expected_asset_fingerprint(asset_id: &str) -> Option<&str> {
    let id = asset_id.trim();
    (id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit())).then_some(id)
}

/// 把一条前端分支写进原片侧车（同一分支原地更新，新分支追加），返回实际落盘的分支编号。
pub fn save_branch_to_sidecar(
    path: &Path,
    asset_id: &str,
    branch_id: Option<&str>,
    parent_id: Option<&str>,
    label: &str,
    recipe: &UiDevelopRecipe,
    extras: &BranchExtras,
) -> Result<SaveSidecarDto, String> {
    let guard = alba_app::next_process_write_guard();
    save_ticketed_branch(
        path, asset_id, branch_id, parent_id, label, recipe, extras, &guard,
    )
}

/// 在复制故事线前确定写入顺序，返回锁内实际分支编号和是否忽略了迟到的请求。
#[allow(clippy::too_many_arguments)]
pub fn save_branch_to_sidecar_with_guard(
    path: &Path,
    asset_id: &str,
    branch_id: Option<&str>,
    parent_id: Option<&str>,
    label: &str,
    recipe: &UiDevelopRecipe,
    extras: &BranchExtras,
    guard: Option<&alba_app::SidecarWriteGuard>,
) -> Result<(String, bool), String> {
    let process = alba_app::next_process_write_guard();
    let guard = match guard {
        Some(client) => client.clone().with_process_guard(process),
        None => process,
    };
    let saved = save_ticketed_branch(
        path, asset_id, branch_id, parent_id, label, recipe, extras, &guard,
    )?;
    Ok((saved.recipe_id, saved.stale_ignored))
}

// 所有入口只领一次票。后台任务必须沿用派发前的票号。
#[allow(clippy::too_many_arguments)]
fn save_ticketed_branch(
    path: &Path,
    asset_id: &str,
    branch_id: Option<&str>,
    parent_id: Option<&str>,
    label: &str,
    recipe: &UiDevelopRecipe,
    extras: &BranchExtras,
    guard: &alba_app::SidecarWriteGuard,
) -> Result<SaveSidecarDto, String> {
    let mut alba = recipe.to_alba_recipe_with(asset_id, label, extras)?;
    alba.recipe_id = match branch_id.map(str::trim) {
        Some(id) if !PLACEHOLDER_BRANCH_IDS.contains(&id) => RecipeId::new(id),
        _ => new_recipe_id("ui"),
    };
    alba.parent_recipe_id = parent_id
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(RecipeId::new);
    // 调用方打开照片时的内容指纹：在侧车锁内与磁盘当前原片核对，换片后的旧请求直接拒写
    let expected = expected_asset_fingerprint(asset_id);
    // 侧车按内容哈希归档：用真实哈希 ID，同一分支才会原地更新而不是另起一版
    alba.asset_id = match expected {
        Some(id) => AssetId::new(id),
        None => canonical_asset_id_cached(path).map_err(|e| e.to_string())?,
    };
    // 同一分支再次保存时保留它原来的作者 / 模型（例如 AI 分支被人工微调）
    let existing = read_sidecar_file(path)
        .map_err(|e| e.to_string())?
        .filter(|f| sidecar_owner_conflict(f, path, alba.asset_id.as_str()).is_none())
        .and_then(|f| {
            f.recipes
                .into_iter()
                .find(|r| r.recipe_id == alba.recipe_id)
        });
    match existing {
        Some(prev) => alba.provenance = prev.provenance,
        None => {
            alba.provenance.author = EditAuthor::Human;
            alba.provenance.created_at_ms = now_ms();
        }
    }
    alba.provenance.tool = format!("alba-desktop {}", env!("CARGO_PKG_VERSION"));
    let status = alba_app::write_sidecar_recipe_guarded(path, expected, &alba, true, Some(guard))
        .map_err(|e| e.to_string())?;
    let (recipe_id, stale_ignored, branch_revision) = match status {
        alba_app::SidecarWriteStatus::Written {
            recipe_id,
            branch_revision,
        } => (recipe_id, false, branch_revision),
        alba_app::SidecarWriteStatus::StaleIgnored {
            recipe_id,
            branch_revision,
            ..
        } => (recipe_id, true, branch_revision),
    };
    Ok(SaveSidecarDto {
        sidecar_path: sidecar_path_for(path).display().to_string(),
        recipe_id,
        stale_ignored,
        branch_revision,
    })
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

fn color_domain_name(d: &ColorDomain) -> &'static str {
    match d {
        ColorDomain::DisplayP3 => "display-p3",
        ColorDomain::AdobeRgb => "adobe-rgb",
        ColorDomain::ProPhotoRgb => "prophoto",
        _ => "srgb",
    }
}

/// 实际编码出的色彩空间与位深（按 `alba-app` 导出管线对各格式的真实处理）。
pub fn export_encoding_info(format: &str, domain: &ColorDomain) -> Result<(String, u8), String> {
    let f = alba_app::pro_ops::normalize_format(format).map_err(|e| e.to_string())?;
    let (space, depth) = match f {
        "exr16" => ("rec2020-linear", 16),
        "exr32" => ("rec2020-linear", 32),
        "avif-pq" => ("rec2020-pq", 10),
        "avif-hlg" => ("rec2020-hlg", 10),
        "avif-p3" => ("display-p3", 10),
        "avif10" => (color_domain_name(domain), 10),
        "avif8" => (color_domain_name(domain), 8),
        "ultrahdr" => ("srgb+gainmap", 8),
        "tiff16" | "png16" | "psd16" => (color_domain_name(domain), 16),
        _ => (color_domain_name(domain), 8),
    };
    Ok((space.to_owned(), depth))
}

/// 前端 `ExportColorSpace` → 输出色彩域；不认识的名字直接报错，绝不悄悄换成 sRGB。
pub fn parse_export_color_space(name: Option<&str>) -> Result<ColorDomain, String> {
    let Some(raw) = name.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(ColorDomain::Srgb);
    };
    match raw.to_ascii_lowercase().as_str() {
        "srgb" => Ok(ColorDomain::Srgb),
        "display-p3" | "display_p3" | "p3" => Ok(ColorDomain::DisplayP3),
        "adobe-rgb" | "adobe_rgb" | "adobergb" => Ok(ColorDomain::AdobeRgb),
        "prophoto" | "prophoto_rgb" | "prophoto-rgb" => Ok(ColorDomain::ProPhotoRgb),
        _ => Err(format!(
            "未知导出色彩空间「{raw}」，可选 srgb / display-p3 / adobe-rgb / prophoto"
        )),
    }
}

/// 图库条目里记录导出时原片规范资产 ID 的键。
const GALLERY_ASSET_ID_KEY: &str = "asset_id";

/// 把刚导出的成片推到手机「沙发审片台」。
fn publish_export_to_gallery(
    store: &dyn SyncStore,
    raw: &Path,
    file_path: &str,
    written: &Path,
    format: &str,
    recipe: &AlbaEditRecipe,
) -> Result<(), String> {
    let dev = develop_raw_to_photo(
        raw,
        recipe,
        &DevelopOptions {
            task_class: TaskClass::Background,
            max_long_edge: Some(1280),
            prefer_gpu: true,
            ..DevelopOptions::default()
        },
    )
    .map_err(|e| format!("缩略图显影失败：{e}"))?;
    let thumb = encode_jpeg_preview(&dev, 1280, 84).map_err(|e| format!("缩略图编码失败：{e}"))?;
    let entry_id = format!("exp-{}", now_ms());
    // 导出这一刻原片的规范资产 ID：手机回评时按它认片，同一路径后来换了照片也不会错绑
    let mut extra = alba_model::Extra::new();
    extra.insert(
        GALLERY_ASSET_ID_KEY.into(),
        json!(
            canonical_asset_id_cached(raw)
                .map_err(|e| e.to_string())?
                .to_string()
        ),
    );
    store
        .publish_gallery(
            alba_sync::store::GalleryEntry {
                id: entry_id.clone(),
                filename: written
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("export.jpg")
                    .to_owned(),
                finished_at: alba_sync::now(),
                raw_path: Some(file_path.to_owned()),
                recipe_label: Some(format!("{} · {}", format.to_uppercase(), recipe.label)),
                scene_bucket: None,
                thumbnail_url: Some(format!("/api/gallery/{entry_id}/thumb")),
                rating: 0,
                flag: 0,
                revision: 1,
                extra,
            },
            Some(&thumb),
        )
        .map_err(|e| e.to_string())
}

/// 全分辨率显影并带 ICC 色彩配置导出单张照片（活动分支完整配方 + 光学实验 + AI 程序）。
#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn export_single_photo(
    state: State<'_, DesktopState>,
    file_path: String,
    output_path: String,
    recipe: UiDevelopRecipe,
    optical_lab: Option<Value>,
    ai_program: Option<AiProgram>,
    format: String,
    quality: u8,
    color_space: Option<String>,
    max_long_edge: Option<u32>,
    sharpen: Option<String>,
) -> Result<ExportResultDto, String> {
    let sync_state = Arc::clone(&state.sync_state);
    tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let raw = PathBuf::from(&file_path);
        let out = PathBuf::from(&output_path);
        let extras = BranchExtras {
            optical_lab,
            ai_program,
            ..BranchExtras::default()
        };
        let mut alba_recipe = recipe.to_alba_recipe_with(&file_path, "导出", &extras)?;
        if let Some(sp) = sharpen.as_deref()
            && alba_recipe.detail.sharpen_amount <= 0.0
        {
            match sp {
                "screen-low" => {
                    alba_recipe.detail.sharpen_amount = 25.0;
                    alba_recipe.detail.sharpen_radius = 0.8;
                    alba_recipe.detail.sharpen_masking = 35.0;
                }
                "screen-std" => {
                    alba_recipe.detail.sharpen_amount = 45.0;
                    alba_recipe.detail.sharpen_radius = 1.0;
                    alba_recipe.detail.sharpen_masking = 35.0;
                }
                "glossy-high" => {
                    alba_recipe.detail.sharpen_amount = 75.0;
                    alba_recipe.detail.sharpen_radius = 1.3;
                    alba_recipe.detail.sharpen_masking = 25.0;
                }
                "fine-art" => {
                    alba_recipe.detail.sharpen_amount = 60.0;
                    alba_recipe.detail.sharpen_radius = 1.5;
                    alba_recipe.detail.sharpen_masking = 30.0;
                }
                _ => {}
            }
        }
        let output_domain = parse_export_color_space(color_space.as_deref())?;
        let (encoded_space, bit_depth) = export_encoding_info(&format, &output_domain)?;
        let long_edge = max_long_edge.filter(|&v| v > 0);
        let dev_opts = DevelopOptions {
            task_class: TaskClass::Background,
            max_long_edge: None,
            prefer_gpu: true,
            output_domain,
            ..DevelopOptions::default()
        };
        let (written, width, height, elapsed_ms) = export_raw_pro(
            &raw,
            &alba_recipe,
            &out,
            &dev_opts,
            &format,
            quality,
            long_edge,
        )
        .map_err(|e| e.to_string())?;
        let output_dir = written
            .parent()
            .map(|p| p.display().to_string())
            .unwrap_or_default();

        // 手机协同服务在线时推送成片到「沙发审片台」：锁内只取存储句柄，锁外另出 1280px 轻量缩略图。
        // 推送失败不影响已保存的成片，单独回报
        let store = match sync_state.lock() {
            Ok(guard) => match &*guard {
                SyncLifecycle::Running(h) => Some(Arc::clone(&h.store)),
                _ => None,
            },
            Err(_) => None,
        };
        let (gallery_published, gallery_warning) = match store {
            None => (false, None),
            Some(store) => match publish_export_to_gallery(
                store.as_ref(),
                &raw,
                &file_path,
                &written,
                &format,
                &alba_recipe,
            ) {
                Ok(()) => (true, None),
                Err(e) => (
                    false,
                    Some(format!("成片已保存，但推送手机审片台失败：{e}")),
                ),
            },
        };
        Ok(ExportResultDto {
            exported: 1,
            failed: 0,
            output_dir,
            written_path: written.display().to_string(),
            width,
            height,
            color_space: encoded_space,
            bit_depth,
            elapsed_ms: elapsed_ms.max(t0.elapsed().as_secs_f64() * 1000.0),
            gallery_published,
            gallery_warning,
        })
    })
    .await
    .map_err(|e| format!("导出线程异常：{e}"))?
}

#[derive(Debug, Clone, Serialize)]
pub struct ComputationalMergeResultDto {
    pub output_path: String,
    pub preview_data_url: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub frame_previews_data_urls: Vec<String>,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub summary: String,
    /// HDR 鬼影图（降采样灰度 JPEG，越亮表示该处各帧运动越大、已按参考帧去鬼影）
    pub ghost_preview_data_url: Option<String>,
    /// 各帧相对参考帧的实际融合 EV（参考帧为 0）
    pub aligned_ev: Vec<f32>,
}

/// 合成输出 → 前端回包（HDR 额外带鬼影图与各帧 EV）。
fn merge_result_dto(res: alba_app::ComputationalMergeOutput) -> ComputationalMergeResultDto {
    let ghost_preview_data_url = res.ghost_preview.as_ref().and_then(|g| {
        let rgb: Vec<u8> = g.pixels.iter().flat_map(|&v| [v, v, v]).collect();
        alba_export::encode_jpeg_rgb8(
            &rgb,
            g.width,
            g.height,
            &alba_export::ExportOptions {
                quality: 85,
                ..Default::default()
            },
        )
        .ok()
        .map(|jpeg| format!("data:image/jpeg;base64,{}", B64.encode(&jpeg)))
    });
    ComputationalMergeResultDto {
        output_path: res.output_path.display().to_string(),
        preview_data_url: Some(format!(
            "data:image/jpeg;base64,{}",
            B64.encode(&res.preview_jpeg)
        )),
        frame_previews_data_urls: Vec::new(),
        width: res.width,
        height: res.height,
        elapsed_ms: res.elapsed_ms,
        summary: res.summary,
        ghost_preview_data_url,
        aligned_ev: res.aligned_ev,
    }
}

fn default_merge_output(paths: &[String], output_dir: Option<String>, suffix: &str) -> PathBuf {
    let dir = output_dir
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            paths
                .first()
                .and_then(|p| Path::new(p).parent().map(Path::to_path_buf))
        })
        .unwrap_or_else(|| default_alba_data_dir().join("merges"));
    let stem = paths
        .first()
        .and_then(|p| Path::new(p).file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("alba");
    dir.join(format!("{stem}_{suffix}"))
}

#[tauri::command]
async fn compute_merge_hdr(
    file_paths: Vec<String>,
    output_dir: Option<String>,
) -> Result<ComputationalMergeResultDto, String> {
    tokio::task::spawn_blocking(move || {
        let out = default_merge_output(&file_paths, output_dir, "hdr.jpg");
        let raw_paths: Vec<PathBuf> = file_paths.into_iter().map(PathBuf::from).collect();
        let res = merge_raws_hdr(&raw_paths, &out, Some(3072)).map_err(|e| e.to_string())?;
        Ok(merge_result_dto(res))
    })
    .await
    .map_err(|e| format!("HDR 合成线程异常：{e}"))?
}

#[tauri::command]
async fn compute_stitch_panorama(
    file_paths: Vec<String>,
    output_dir: Option<String>,
) -> Result<ComputationalMergeResultDto, String> {
    tokio::task::spawn_blocking(move || {
        let out = default_merge_output(&file_paths, output_dir, "pano.jpg");
        let raw_paths: Vec<PathBuf> = file_paths.into_iter().map(PathBuf::from).collect();
        let res = stitch_raws_panorama(&raw_paths, &out, Some(2400)).map_err(|e| e.to_string())?;
        Ok(merge_result_dto(res))
    })
    .await
    .map_err(|e| format!("全景接片线程异常：{e}"))?
}

#[tauri::command]
async fn compute_stack_denoise(
    file_paths: Vec<String>,
    output_dir: Option<String>,
) -> Result<ComputationalMergeResultDto, String> {
    tokio::task::spawn_blocking(move || {
        let out = default_merge_output(&file_paths, output_dir, "stack.jpg");
        let raw_paths: Vec<PathBuf> = file_paths.into_iter().map(PathBuf::from).collect();
        let res = stack_raws_denoise(&raw_paths, &out, StackMode::SIGMA_CLIPPED, Some(3072))
            .map_err(|e| e.to_string())?;
        Ok(merge_result_dto(res))
    })
    .await
    .map_err(|e| format!("多帧堆栈线程异常：{e}"))?
}

/// 桌面端统一 4 阶创意拼图与多图融合全参数精细请求契约。
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HyperComposeRequest {
    pub operation: String,
    pub file_paths: Vec<String>,
    pub output_dir: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub rows: Option<u32>,
    #[serde(default)]
    pub cols: Option<u32>,
    #[serde(default)]
    pub gap_px: Option<u32>,
    #[serde(default)]
    pub padding_px: Option<u32>,
    #[serde(default)]
    pub corner_radius_px: Option<f32>,
    #[serde(default)]
    pub fit_mode: Option<String>,
    #[serde(default)]
    pub background: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub subtitle: Option<String>,
    #[serde(default)]
    pub show_exif_bar: Option<bool>,
    #[serde(default)]
    pub watermark: Option<String>,
    #[serde(default)]
    pub watermark_opacity: Option<f32>,
    #[serde(default)]
    pub harmonize: Option<f32>,
    #[serde(default)]
    pub strength: Option<f32>,
    #[serde(default)]
    pub silhouette_polarity: Option<String>,
    #[serde(default)]
    pub silhouette_threshold: Option<f32>,
    #[serde(default)]
    pub background_leak: Option<f32>,
    #[serde(default)]
    pub layers: Option<Vec<FreeformLayerRequest>>,
    #[serde(default)]
    pub direction: Option<String>,
    #[serde(default)]
    pub align_frames: Option<bool>,
    #[serde(default)]
    pub trail_decay: Option<f32>,
    #[serde(default)]
    pub slice_feather: Option<f32>,
    #[serde(default)]
    pub strobe_threshold: Option<f32>,
    #[serde(default)]
    pub align_max_shift_px: Option<f32>,
    #[serde(default)]
    pub structure_gate: Option<f32>,
    #[serde(default)]
    pub color_harmony: Option<f32>,
    #[serde(default)]
    pub texture_scale_sigma: Option<f32>,
    #[serde(default)]
    pub monochrome_texture: Option<bool>,
    #[serde(default)]
    pub flare_strength: Option<f32>,
    #[serde(default)]
    pub flare_threshold: Option<f32>,
    #[serde(default)]
    pub weights: Option<Vec<f32>>,
    #[serde(default)]
    pub auto_grid: Option<[u32; 2]>,
    #[serde(default)]
    pub target_width: Option<u32>,
    #[serde(default)]
    pub target_height: Option<u32>,
    #[serde(default)]
    pub num_frames: Option<usize>,
    #[serde(default)]
    pub parallax_path: Option<String>,
    #[serde(default)]
    pub max_disparity_px: Option<f32>,
    #[serde(default)]
    pub focus_plane_depth: Option<f32>,
    #[serde(default)]
    pub max_edge: Option<u32>,
}

#[tauri::command]
async fn compute_hypercompose(
    req: HyperComposeRequest,
) -> Result<ComputationalMergeResultDto, String> {
    tokio::task::spawn_blocking(move || {
        let paths: Vec<PathBuf> = req.file_paths.iter().map(PathBuf::from).collect();
        if paths.is_empty() {
            return Err("请至少选择 1 张照片".into());
        }
        let op = req.operation.to_ascii_lowercase();
        if op == "parallax" {
            let dir = req
                .output_dir
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| default_alba_data_dir().join("parallax"));
            let rich = ParallaxRichConfig {
                num_frames: req.num_frames.unwrap_or(8),
                path: req.parallax_path.unwrap_or_else(|| "orbit".into()),
                max_disparity_px: req.max_disparity_px.unwrap_or(14.0),
                focus_plane_depth: req.focus_plane_depth.unwrap_or(0.45),
                ..Default::default()
            };
            let res = compose_depth_parallax_rich(&paths[0], &dir, &rich, req.max_edge.or(Some(1280)))
                .map_err(|e| e.to_string())?;
            let frame_previews_data_urls: Vec<String> = res
                .frame_previews_jpeg
                .iter()
                .map(|b| format!("data:image/jpeg;base64,{}", B64.encode(b)))
                .collect();
            let preview_data_url = frame_previews_data_urls.first().cloned();
            return Ok(ComputationalMergeResultDto {
                output_path: res.output_dir.display().to_string(),
                preview_data_url,
                frame_previews_data_urls,
                width: res.width,
                height: res.height,
                elapsed_ms: res.elapsed_ms,
                summary: format!(
                    "3D 景深微视差生成 {} 帧（轨迹 {} · 最大视差 {:.0}px · 残留空洞 {:.2}% → {}×{}）",
                    res.frame_paths.len(),
                    rich.path,
                    rich.max_disparity_px,
                    res.unfilled_hole_ratio * 100.0,
                    res.width,
                    res.height
                ),
                ghost_preview_data_url: None,
                aligned_ev: Vec::new(),
            });
        }

        let suffix = format!("{op}.jpg");
        let out = default_merge_output(&req.file_paths, req.output_dir, &suffix);
        let max_edge = req.max_edge.or(Some(2048));
        let res = match op.as_str() {
            "grid" | "hstrip" | "vstrip" => compose_simple_grid_rich(
                &paths,
                &out,
                &GridRichConfig {
                    mode: req.mode.unwrap_or_else(|| op.clone()),
                    rows: req.rows.unwrap_or(2),
                    cols: req.cols.unwrap_or(2),
                    gap_px: req.gap_px.unwrap_or(if op == "grid" { 16 } else { 0 }),
                    padding_px: req.padding_px.unwrap_or(if op == "grid" { 24 } else { 0 }),
                    corner_radius_px: req.corner_radius_px.unwrap_or(0.0),
                    fit_mode: req.fit_mode.unwrap_or_else(|| "cover".into()),
                    background: req.background.unwrap_or_else(|| "auto".into()),
                },
                max_edge,
            ),
            "story" => compose_story_collage_rich(
                &paths,
                &out,
                &StoryRichConfig {
                    layout: req.mode.unwrap_or_else(|| "polaroid".into()),
                    title: req.title.unwrap_or_else(|| "ALBA DAWN EDITION".into()),
                    subtitle: req.subtitle.unwrap_or_default(),
                    watermark_text: req.watermark,
                    watermark_opacity: req.watermark_opacity.unwrap_or(0.16),
                    canvas_width: req.target_width.unwrap_or(2200),
                    gap_px: req.gap_px.unwrap_or(20),
                    margin_px: req.padding_px.unwrap_or(48),
                    corner_radius_px: req.corner_radius_px.unwrap_or(6.0),
                    harmonize: req.harmonize.unwrap_or(0.28),
                    show_exif_bar: req.show_exif_bar.unwrap_or(true),
                    background: req.background,
                },
                max_edge,
            ),
            "double_exposure" => {
                if paths.len() < 2 {
                    return Err("双重曝光需要 2 张照片".into());
                }
                compose_double_exposure_rich(
                    &paths[0],
                    &paths[1],
                    &out,
                    &DoubleExposureRichConfig {
                        mode: req.mode.unwrap_or_else(|| "screen".into()),
                        secondary_weight: req.strength.unwrap_or(0.85),
                        silhouette_polarity: req.silhouette_polarity.unwrap_or_else(|| "dark".into()),
                        silhouette_threshold: req.silhouette_threshold.unwrap_or(0.28),
                        background_leak: req.background_leak.unwrap_or(0.06),
                        auto_harmonize_oklab: req.harmonize.unwrap_or(0.25),
                        ..Default::default()
                    },
                    max_edge,
                )
            }
            "freeform" => {
                if let Some(layer_specs) = req.layers.filter(|v| !v.is_empty()) {
                    compose_freeform_rich(&paths[0], &layer_specs, &out, max_edge)
                } else {
                    if paths.len() < 2 {
                        return Err("多图无痕拼贴至少需要 2 张照片".into());
                    }
                    compose_freeform_layers(
                        &paths[0],
                        &paths[1..],
                        &out,
                        req.harmonize.or(req.strength).unwrap_or(0.45),
                        5,
                        max_edge,
                    )
                }
            }
            "focus_stack" => compose_focus_stack(&paths, &out, max_edge),
            "temporal" | "star_trails" | "nd1000" | "time_slice" | "strobe" => {
                compose_temporal_rich(
                    &paths,
                    &out,
                    &TemporalRichConfig {
                        mode: req.mode.unwrap_or_else(|| op.clone()),
                        direction: req.direction.unwrap_or_else(|| "left_to_right".into()),
                        align_frames: req.align_frames.unwrap_or(false),
                        trail_decay: req.trail_decay.unwrap_or(0.96),
                        slice_feather: req.slice_feather.unwrap_or(0.45),
                        strobe_threshold: req.strobe_threshold.unwrap_or(0.10),
                        ..Default::default()
                    },
                    max_edge,
                )
            }
            "super_fusion" => {
                if paths.len() < 2 {
                    return Err("生成式高频超融需要 1 张高清原片 + 1 张生成图".into());
                }
                compose_super_fusion_rich(
                    &paths[0],
                    &paths[1],
                    &out,
                    &SuperFusionRichConfig {
                        align_max_shift_px: req.align_max_shift_px.unwrap_or(8.0),
                        detail_transplant_strength: req.strength.unwrap_or(0.95),
                        structure_gate: req.structure_gate.unwrap_or(0.45),
                        color_harmony: req.color_harmony.unwrap_or(0.25),
                        ..Default::default()
                    },
                    max_edge,
                )
            }
            "super_res" => compose_super_res(&paths, &out, req.max_edge.or(Some(1280))),
            "retarget" => compose_retarget(
                &paths[0],
                &out,
                req.target_width.unwrap_or(1600),
                req.target_height.unwrap_or(900),
                req.max_edge.or(Some(1600)),
            ),
            "best_moment" => compose_best_moment_rich(
                &paths,
                &out,
                &BestMomentRichConfig {
                    align_frames: req.align_frames.unwrap_or(true),
                    auto_grid: req.auto_grid.unwrap_or([2, 2]),
                    ..Default::default()
                },
                max_edge,
            ),
            "material_transfer" => {
                if paths.len() < 2 {
                    return Err("跨素材材质迁移需要主图 + 材质/眩光素材图".into());
                }
                compose_material_transfer_rich(
                    &paths[0],
                    &paths[1],
                    &out,
                    &MaterialTransferRichConfig {
                        mode: req.mode.unwrap_or_else(|| "combined".into()),
                        texture_strength: req.strength.unwrap_or(0.75),
                        texture_scale_sigma: req.texture_scale_sigma.unwrap_or(3.0),
                        monochrome_texture: req.monochrome_texture.unwrap_or(true),
                        flare_strength: req.flare_strength.or(req.strength).unwrap_or(0.85),
                        flare_threshold: req.flare_threshold.unwrap_or(0.55),
                        harmonize_material: req.harmonize.unwrap_or(0.15),
                        ..Default::default()
                    },
                    max_edge,
                )
            }
            "multi_style" => {
                if paths.len() < 2 {
                    return Err("多参考风格混酿需要 1 张源图 + ≥1 张参考图".into());
                }
                compose_multi_ref_style(
                    &paths[0],
                    &paths[1..],
                    req.weights.as_deref().unwrap_or(&[]),
                    &out,
                    req.strength.unwrap_or(0.85),
                    max_edge,
                )
            }
            other => {
                return Err(format!("不支持的多图融合操作：{other}"));
            }
        }
        .map_err(|e| e.to_string())?;

        Ok(merge_result_dto(res))
    })
    .await
    .map_err(|e| format!("多图创意融合线程异常：{e}"))?
}

/// 桌面端实时预览并可选持久化「超人类 AI 程序化算子」（3D RBF 流形 / 2.5D 虚拟重打光 / 丁达尔光束 / Halation / Pro-Mist / 5 频段雕塑 / 沙盒像素 VM）。
#[derive(Debug, Clone, Serialize)]
pub struct AiProgramPreviewDto {
    pub preview_data_url: String,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub sidecar_saved: bool,
    pub summary: String,
}

#[tauri::command]
async fn run_ai_program_preview(
    file_path: String,
    recipe: UiDevelopRecipe,
    ai_program: AiProgram,
    max_edge: Option<u32>,
    save_sidecar: Option<bool>,
) -> Result<AiProgramPreviewDto, String> {
    tokio::task::spawn_blocking(move || {
        let path = PathBuf::from(&file_path);
        if !path.is_file() {
            return Err(format!("源文件不存在：{file_path}"));
        }
        let alba_recipe = recipe.to_alba_recipe(&file_path, "HyperLab AI 程序化显影");
        let res = alba_app::apply_ai_program_to_file(
            &path,
            &alba_recipe,
            &ai_program,
            Some(max_edge.unwrap_or(1600).clamp(512, 4096)),
            None,
            save_sidecar.unwrap_or(false),
        )
        .map_err(|e| e.to_string())?;
        Ok(AiProgramPreviewDto {
            preview_data_url: format!("data:image/jpeg;base64,{}", B64.encode(&res.preview_jpeg)),
            width: res.width,
            height: res.height,
            elapsed_ms: res.elapsed_ms,
            sidecar_saved: res.sidecar_saved,
            summary: format!(
                "AI 程序化引擎执行 {} 个超人类算子完成（{}×{}，{:.0} ms{}）",
                res.active_stages,
                res.width,
                res.height,
                res.elapsed_ms,
                if res.sidecar_saved {
                    "，已持久化至 .alba.json"
                } else {
                    ""
                }
            ),
        })
    })
    .await
    .map_err(|e| format!("AI 程序化预览线程异常：{e}"))?
}

/// 桌面一键「千图千面」高速异质化批处理（为目录中每张 RAW 定制独立风格意图与超人类 AiProgram 并行出片）。
#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn run_hetero_batch_desktop(
    folder: String,
    output_dir: String,
    diversity: f32,
    taste_warmth: f32,
    taste_contrast: f32,
    taste_atmosphere: f32,
    max_edge: Option<u32>,
    limit: Option<usize>,
) -> Result<alba_app::HeteroBatchSummary, String> {
    tokio::task::spawn_blocking(move || {
        let taste = TasteBias {
            warmth: taste_warmth.clamp(-1.0, 1.0),
            contrast: taste_contrast.clamp(-1.0, 1.0),
            atmosphere: taste_atmosphere.clamp(-1.0, 1.0),
        };
        run_hetero_batch_raws(
            Path::new(&folder),
            Path::new(&output_dir),
            taste,
            diversity.clamp(0.0, 1.0),
            max_edge.unwrap_or(2048),
            // 没给或给 0 = 目录里发现的照片全部处理，绝不悄悄截断
            limit.filter(|&n| n > 0),
            true,
        )
        .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("千图千面批处理线程异常：{e}"))?
}

/// 打开原生系统文件夹选择器（选 RAW 照片目录）。
#[tauri::command]
async fn pick_raw_folder() -> Result<Option<String>, String> {
    tokio::task::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("选择 RAW 照片目录（只读扫描）")
            .pick_folder()
            .map(|p| p.display().to_string())
    })
    .await
    .map_err(|e| format!("目录选择弹窗异常：{e}"))
}

/// 打开原生系统多选文件选择器（支持 NEF/DNG/ARW/CR2/CR3/RAF/ORF/RW2 原片）。
#[tauri::command]
async fn pick_raw_files() -> Result<Vec<String>, String> {
    tokio::task::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("打开 RAW 原片（可多选）")
            .add_filter(
                "相机 RAW 原片",
                &[
                    "nef", "dng", "arw", "cr2", "cr3", "raf", "orf", "rw2", "pef", "srw", "iiq",
                    "3fr",
                ],
            )
            .pick_files()
            .unwrap_or_default()
            .into_iter()
            .map(|p| p.display().to_string())
            .collect()
    })
    .await
    .map_err(|e| format!("文件选择弹窗异常：{e}"))
}

/// 打开原生系统混合媒体选择器（支持 RAW + JPEG/PNG/WebP/TIFF，供拼图/融合/超融/材质迁移选用）。
#[tauri::command]
async fn pick_media_files() -> Result<Vec<String>, String> {
    tokio::task::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("选择 RAW 原片或参考图片（可多选）")
            .add_filter(
                "所有摄影原片与图片",
                &[
                    "nef", "dng", "arw", "cr2", "cr3", "raf", "orf", "rw2", "pef", "srw", "iiq",
                    "3fr", "jpg", "jpeg", "png", "webp", "tif", "tiff",
                ],
            )
            .pick_files()
            .unwrap_or_default()
            .into_iter()
            .map(|p| p.display().to_string())
            .collect()
    })
    .await
    .map_err(|e| format!("媒体文件选择弹窗异常：{e}"))
}

/// 打开原生系统单张参考图选择器（供深度逆向调色、风格参考、生成图与材质图选用）。
#[tauri::command]
async fn pick_reference_image() -> Result<Option<String>, String> {
    tokio::task::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("选择单张参考图 / 灵感样片")
            .add_filter(
                "图片与 RAW",
                &[
                    "jpg", "jpeg", "png", "webp", "tif", "tiff", "nef", "dng", "arw", "cr2", "cr3",
                    "raf",
                ],
            )
            .pick_file()
            .map(|p| p.display().to_string())
    })
    .await
    .map_err(|e| format!("参考图选择弹窗异常：{e}"))
}

/// 打开原生系统导出目录选择器。
#[tauri::command]
async fn pick_export_folder() -> Result<Option<String>, String> {
    tokio::task::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("选择成片导出目录")
            .pick_folder()
            .map(|p| p.display().to_string())
    })
    .await
    .map_err(|e| format!("导出目录选择弹窗异常：{e}"))
}

/// 打开原生系统预设库目录选择器。
#[tauri::command]
async fn pick_preset_folder() -> Result<Option<String>, String> {
    tokio::task::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("选择 XMP / CUBE 预设目录")
            .pick_folder()
            .map(|p| p.display().to_string())
    })
    .await
    .map_err(|e| format!("预设目录选择弹窗异常：{e}"))
}

/// 接收拖放或文件选择器传入的任意混合路径列表（目录自动扫描，单张 RAW 直接解析内嵌预览、EXIF 与侧车分支）。
/// 单个路径的问题不吞掉：全部失败时返回错误摘要，部分失败时写进第一张照片的 `load_errors`。
#[tauri::command]
async fn open_raw_paths(
    state: State<'_, DesktopState>,
    paths: Vec<String>,
) -> Result<Vec<ScannedAssetDto>, String> {
    let active_folder = Arc::clone(&state.active_folder);
    let active_selection = Arc::clone(&state.active_selection);
    tokio::task::spawn_blocking(move || {
        let mut raw_files: Vec<PathBuf> = Vec::new();
        let mut opened_dirs: Vec<PathBuf> = Vec::new();
        let mut errors: Vec<String> = Vec::new();
        for raw_str in paths {
            let p = PathBuf::from(&raw_str);
            if p.is_dir() {
                match scan_and_cull_folder(&p, false) {
                    Ok(summary) => {
                        if summary.items.is_empty() {
                            errors.push(format!("{raw_str}：目录里没有 RAW 原片"));
                        }
                        raw_files.extend(summary.items.into_iter().map(|it| it.path));
                        opened_dirs.push(p);
                    }
                    Err(e) => errors.push(format!("{raw_str}：扫描目录失败：{e}")),
                }
            } else if p.is_file() {
                if is_raw_file(&p) {
                    if let Some(parent) = p.parent() {
                        opened_dirs.push(parent.to_path_buf());
                    }
                    raw_files.push(p);
                } else {
                    errors.push(format!("{raw_str}：不是支持的 RAW 原片格式"));
                }
            } else {
                errors.push(format!("{raw_str}：路径不存在"));
            }
        }
        raw_files.sort();
        raw_files.dedup();
        let selected = raw_files.clone();
        let mut out = Vec::with_capacity(raw_files.len());
        for res in build_scanned_assets(raw_files.into_iter().map(|p| (p, None)).collect()) {
            match res {
                Ok(a) => out.push(a),
                Err(e) => errors.push(e),
            }
        }
        if out.is_empty() {
            return Err(if errors.is_empty() {
                "没有可载入的 RAW 原片".into()
            } else {
                errors.join("；")
            });
        }
        if let Some(first) = out.first_mut() {
            first.load_errors.extend(errors);
        }
        opened_dirs.dedup();
        if let Some(last_dir) = opened_dirs.last() {
            bind_active_selection(
                &active_folder,
                &active_selection,
                last_dir.clone(),
                selected,
            );
        }
        push_recent_folders(&recent_folders_path(), &opened_dirs)?;
        Ok(out)
    })
    .await
    .map_err(|e| format!("载入原片路径线程异常：{e}"))?
}

/// 在系统文件管理器中定位并高亮指定导出文件或目录。
#[tauri::command]
fn reveal_in_explorer(path: String) -> Result<(), String> {
    let target = PathBuf::from(&path);
    if !target.exists() {
        return Err(format!("路径不存在：{path}"));
    }
    #[cfg(target_os = "windows")]
    {
        let mut cmd = std::process::Command::new("explorer.exe");
        if target.is_file() {
            cmd.arg(format!("/select,{}", target.display()));
        } else {
            cmd.arg(&target);
        }
        cmd.spawn()
            .map_err(|e| format!("打开资源管理器失败：{e}"))?;
        Ok(())
    }
    #[cfg(not(target_os = "windows"))]
    {
        let dir = if target.is_file() {
            target.parent().unwrap_or(&target)
        } else {
            &target
        };
        let opener = if cfg!(target_os = "macos") {
            "open"
        } else {
            "xdg-open"
        };
        std::process::Command::new(opener)
            .arg(dir)
            .spawn()
            .map_err(|e| format!("打开文件管理器失败：{e}"))?;
        Ok(())
    }
}

/// 扫描本地预设目录：含 `presets.json` 时直连 `alba-catalog` 完整解析 XMP/CUBE 参数并落盘 SQLite WAL，
/// 否则逐个解析目录里的 `.xmp`（crs 滑块）与 `.cube`（LUT 文件本身即可套用）。全部条目，不截断。
#[tauri::command]
async fn import_presets_folder(folder: String) -> Result<ImportPresetsDto, String> {
    tokio::task::spawn_blocking(move || {
        import_presets_from(
            Path::new(&folder),
            &default_alba_data_dir().join("catalog.db"),
        )
    })
    .await
    .map_err(|e| format!("预设扫描异常：{e}"))?
}

/// 中性配方的前端格式，用来算预设增量。
fn neutral_ui_recipe() -> UiDevelopRecipe {
    UiDevelopRecipe::from_alba_recipe(&AlbaEditRecipe::new(
        AssetId::new("preset"),
        RecipeId::new("neutral"),
    ))
}

/// LUT 来源 → （套用用的 ID 或绝对路径，资源状态）。相对路径按预设库目录解析。
fn resolve_preset_lut(root: &Path, source: &str) -> (String, &'static str) {
    if alba_color_builtin_lut(source) {
        return (source.to_owned(), "builtin");
    }
    let p = Path::new(source);
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        root.join(p)
    };
    let status = if abs.is_file() { "ok" } else { "missing" };
    (abs.display().to_string(), status)
}

/// 引擎内置 LUT 的逻辑 ID（与 `alba_color::lut::builtin_lut` 和画布 `buildProceduralLut3D` 同一组）。
const BUILTIN_LUT_IDS: [&str; 5] = [
    "kodak-2383",
    "classic-chrome",
    "alpine-dawn",
    "velvia-deep",
    "leica-mono",
];

fn alba_color_builtin_lut(source: &str) -> bool {
    BUILTIN_LUT_IDS.contains(&source)
}

pub fn import_presets_from(root: &Path, db_path: &Path) -> Result<ImportPresetsDto, String> {
    if !root.is_dir() {
        return Err(format!("预设目录不存在：{}", root.display()));
    }
    if root.join("presets.json").is_file() {
        return import_preset_library_dto(root, db_path);
    }
    let neutral = neutral_ui_recipe();
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    let mut failed = 0;
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => {
                failed += 1;
                continue;
            }
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("xmp") || e.eq_ignore_ascii_case("cube"))
            {
                files.push(p);
            }
        }
    }
    files.sort();
    let mut presets = Vec::with_capacity(files.len());
    for p in files {
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let name = p
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "未命名预设".into());
        let category = p
            .parent()
            .filter(|d| *d != root)
            .and_then(|d| d.file_name())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "自定义".into());
        let id = format!("file:{}", p.display());
        if ext == "cube" {
            let mut ui = neutral.clone();
            ui.lut_id = p.display().to_string();
            ui.lut_strength = 100.0;
            presets.push(PresetGeneDto {
                id,
                name,
                source_kind: "cube".into(),
                warmth: 0.0,
                contrast_axis: 0.0,
                category,
                delta: recipe_delta(&neutral, &ui),
                indexed_only: false,
                missing_lut: false,
                lut_resource_status: Some("ok".into()),
                lut_id: Some(ui.lut_id),
                lut_strength: Some(100.0),
            });
            continue;
        }
        let parsed = std::fs::read_to_string(&p)
            .ok()
            .map(|txt| parse_xmp_sliders(&txt))
            .unwrap_or_default();
        if parsed.is_empty() {
            presets.push(PresetGeneDto {
                id,
                name,
                source_kind: "xmp".into(),
                warmth: 0.0,
                contrast_axis: 0.0,
                category,
                delta: json!({}),
                indexed_only: true,
                missing_lut: false,
                lut_resource_status: None,
                lut_id: None,
                lut_strength: None,
            });
            continue;
        }
        let contrast = parsed
            .iter()
            .find(|(k, _)| *k == "contrast")
            .map_or(0.0, |(_, v)| *v);
        presets.push(PresetGeneDto {
            id,
            name,
            source_kind: "xmp".into(),
            warmth: 0.0,
            contrast_axis: ((contrast / 100.0).clamp(-1.0, 1.0) * 100.0).round() / 100.0,
            category,
            delta: Value::Object(
                parsed
                    .into_iter()
                    .map(|(k, v)| (k.into(), json!(v)))
                    .collect(),
            ),
            indexed_only: false,
            missing_lut: false,
            lut_resource_status: None,
            lut_id: None,
            lut_strength: None,
        });
    }
    let indexed_only = presets.iter().filter(|p| p.indexed_only).count();
    Ok(ImportPresetsDto {
        imported: presets.len() - indexed_only,
        indexed_only,
        failed,
        presets,
    })
}

/// 读 Lightroom / ACR `.xmp` 里的 crs 全局滑块（属性写法与元素写法都认）。
/// 曝光、色温、色调跟具体照片走，与预设库导入一致不随预设套用。
pub fn parse_xmp_sliders(xmp: &str) -> Vec<(&'static str, f32)> {
    const KEYS: [(&str, &str); 8] = [
        ("Contrast2012", "contrast"),
        ("Highlights2012", "highlights"),
        ("Shadows2012", "shadows"),
        ("Whites2012", "whites"),
        ("Blacks2012", "blacks"),
        ("Vibrance", "vibrance"),
        ("Saturation", "saturation"),
        ("Contrast", "contrast"),
    ];
    let mut out: Vec<(&'static str, f32)> = Vec::new();
    for (crs, ui) in KEYS {
        if out.iter().any(|(k, _)| *k == ui) {
            continue;
        }
        let attr = format!("crs:{crs}=\"");
        let elem = format!("<crs:{crs}>");
        let text = if let Some(i) = xmp.find(&attr) {
            let rest = &xmp[i + attr.len()..];
            rest.find('"').map(|e| &rest[..e])
        } else if let Some(i) = xmp.find(&elem) {
            let rest = &xmp[i + elem.len()..];
            rest.find('<').map(|e| &rest[..e])
        } else {
            None
        };
        if let Some(v) = text.and_then(|t| t.trim().trim_start_matches('+').parse::<f32>().ok()) {
            out.push((ui, v.clamp(-100.0, 100.0)));
        }
    }
    out
}

/// 有 `presets.json` 的存量预设库：导入目录 SQLite 后读回本库的全部条目（不截断）。
fn import_preset_library_dto(root: &Path, db_path: &Path) -> Result<ImportPresetsDto, String> {
    if let Some(dir) = db_path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("创建数据目录失败：{e}"))?;
    }
    let mut cat = Catalog::open(db_path).map_err(|e| e.to_string())?;
    let report = cat.import_preset_library(root).map_err(|e| e.to_string())?;
    let library = root.to_string_lossy().into_owned();
    let records = cat
        .presets(&PresetFilter {
            include_duplicates: false,
            scope: TrashScope::Live,
            limit: None,
            ..Default::default()
        })
        .map_err(|e| e.to_string())?;
    let neutral = neutral_ui_recipe();
    let mut presets = Vec::new();
    for r in records.into_iter().filter(|r| r.source_library == library) {
        let full = cat.preset(&r.preset_id).map_err(|e| e.to_string())?;
        let source_kind = match full.kind.as_str() {
            "xmp" => "xmp",
            "cube" => "cube",
            _ => "custom",
        }
        .to_owned();
        let category = if full.bundle.is_empty() {
            "预设库".into()
        } else {
            full.bundle.clone()
        };
        let Some(mut template) = full.template.clone() else {
            presets.push(PresetGeneDto {
                id: full.preset_id,
                name: full.name,
                source_kind,
                warmth: 0.0,
                contrast_axis: 0.0,
                category,
                delta: json!({}),
                indexed_only: true,
                missing_lut: false,
                lut_resource_status: None,
                lut_id: None,
                lut_strength: None,
            });
            continue;
        };
        // LUT：保留逻辑 ID / 强度，相对路径按库目录解析成真实文件，找不到就标缺失
        let mut lut_status: Option<&'static str> = None;
        for layer in template.luts.iter_mut().filter(|l| !l.source.is_empty()) {
            let (resolved, status) = resolve_preset_lut(root, &layer.source);
            layer.source = resolved;
            if lut_status != Some("missing") {
                lut_status = Some(status);
            }
        }
        let ui = UiDevelopRecipe::from_alba_recipe(&template);
        let g = &template.global;
        let warmth = g
            .temperature_k
            .map(|k| ((k - 5500.0) / 3500.0).clamp(-1.0, 1.0))
            .unwrap_or(0.0);
        let contrast_axis = (g.contrast / 100.0).clamp(-1.0, 1.0);
        let has_lut = lut_status.is_some();
        presets.push(PresetGeneDto {
            id: full.preset_id,
            name: full.name,
            source_kind,
            warmth: (warmth * 100.0).round() / 100.0,
            contrast_axis: (contrast_axis * 100.0).round() / 100.0,
            category,
            delta: recipe_delta(&neutral, &ui),
            indexed_only: false,
            missing_lut: lut_status == Some("missing"),
            lut_resource_status: lut_status.map(str::to_owned),
            lut_id: has_lut.then(|| ui.lut_id.clone()),
            lut_strength: has_lut.then_some(ui.lut_strength),
        });
    }
    let indexed_only = presets.iter().filter(|p| p.indexed_only).count();
    Ok(ImportPresetsDto {
        imported: presets.len() - indexed_only,
        indexed_only,
        failed: report.failures.len(),
        presets,
    })
}

/// 实时探测本地网关（Magpie / llama-swap / Ollama / LM Studio）可用模型列表。
#[tauri::command]
async fn probe_llm_gateway(gateway_url: String) -> GatewayProbeDto {
    let mut slot = LlmSettings::default().slots[0].clone();
    slot.source = ProviderSource::LocalGateway {
        gateway: GatewayKind::Magpie,
        base_url: Some(gateway_url.clone()),
    };
    match build_provider(&slot) {
        Ok(provider) => match provider.list_models().await {
            Ok(models) => GatewayProbeDto {
                url: gateway_url,
                online: true,
                models: models.into_iter().map(|m| m.id).collect(),
                error: None,
            },
            Err(err) => GatewayProbeDto {
                url: gateway_url,
                online: false,
                models: Vec::new(),
                error: Some(err.to_string()),
            },
        },
        Err(err) => GatewayProbeDto {
            url: gateway_url,
            online: false,
            models: Vec::new(),
            error: Some(err.to_string()),
        },
    }
}

/// 自动探测本机订阅执行器（claude / codex / agy / pi）。
#[tauri::command]
async fn detect_local_executors() -> Vec<ExecutorProbeDto> {
    detect_executors(true)
        .await
        .into_iter()
        .map(|p| ExecutorProbeDto {
            kind: p.kind.as_str().to_owned(),
            available: p.binary.is_some(),
            binary_path: p.binary.map(|b| b.display().to_string()),
            version: p.version,
        })
        .collect()
}

/// 列举本机执行器模型，第一项为默认模型。
#[tauri::command]
async fn list_executor_models(executor_kind: String) -> Result<Vec<ExecutorModelDto>, String> {
    let (kind, _) = local_executor(&executor_kind)
        .ok_or_else(|| format!("未知的本地执行器：{executor_kind}"))?;
    let models = alba_app::list_local_executor_models(kind)
        .await
        .map_err(|e| e.to_string())?;
    Ok(models
        .into_iter()
        .enumerate()
        .map(|(i, model)| ExecutorModelDto {
            id: model.id,
            display_name: model.display_name,
            supports_image_generation: model.supports_image_generation,
            is_default: i == 0,
        })
        .collect())
}

impl CodexImageGenRequestDto {
    fn into_request(self) -> Result<alba_app::CodexPhotoGenRequest, String> {
        // 在查询原片是否存在之前就确定生图目标。
        let model = alba_llm::resolve_codex_image_model(self.model.as_deref())
            .map_err(|e| e.to_string())?;
        let prompt = self.prompt.trim();
        if prompt.is_empty() {
            return Err("请输入生图提示词".into());
        }
        let file = self.file_path.as_deref().unwrap_or_default().trim();
        let source_path = (!file.is_empty()).then(|| PathBuf::from(file));
        if let Some(path) = &source_path
            && !path.is_file()
        {
            return Err(format!("生图原片不存在：{}", path.display()));
        }
        Ok(alba_app::CodexPhotoGenRequest {
            source_path,
            recipe: self
                .recipe
                .map(|r| r.to_alba_recipe(file, "Codex 生图参考")),
            prompt: prompt.to_owned(),
            model: Some(model),
            thinking: self
                .thinking
                .as_deref()
                .map(parse_thinking)
                .unwrap_or_default(),
            aspect_ratio: self.aspect_ratio,
            pin_notes: self.pin_notes.unwrap_or_default(),
            super_fuse_with_original: self.super_fuse_with_original,
            fusion_detail_strength: self.fusion_detail_strength.unwrap_or_else(|| {
                alba_app::CodexPhotoGenRequest::default().fusion_detail_strength
            }),
            output_dir: self
                .output_dir
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from),
        })
    }
}

fn codex_preview(path: &Path) -> Result<String, String> {
    // 已落盘的成图只做缩放与 sRGB 编码，避免再次应用暗房色调映射。
    let (image, _) = alba_app::hypercompose_ops::load_photo_linear_with_exif(path, Some(1600))
        .map_err(|e| format!("读取生图预览失败（{}）：{e}", path.display()))?;
    let input = alba_export::RgbInput::try_from(&image).map_err(|e| e.to_string())?;
    let jpeg = alba_export::encode(
        input,
        &alba_export::ExportOptions::default(),
        &alba_export::BuiltinEncoder,
    )
    .map_err(|e| format!("编码生图预览失败（{}）：{e}", path.display()))?;
    Ok(format!("data:image/jpeg;base64,{}", B64.encode(jpeg)))
}

fn codex_image_result(
    report: alba_app::CodexPhotoGenReport,
) -> Result<CodexImageGenResultDto, String> {
    let preview_data_url = codex_preview(&report.final_path)?;
    let raw_generated_preview_data_url = (report.fused_with_original
        && report.generated_path != report.final_path)
        .then(|| codex_preview(&report.generated_path))
        .transpose()?;
    Ok(CodexImageGenResultDto {
        generated_path: report.generated_path.display().to_string(),
        final_path: report.final_path.display().to_string(),
        fused_with_original: report.fused_with_original,
        generated_width: report.generated_width,
        generated_height: report.generated_height,
        final_width: report.final_width,
        final_height: report.final_height,
        preview_data_url,
        raw_generated_preview_data_url,
        model_used: report.model_used,
        assistant_note: report.assistant_note,
        elapsed_ms: report.elapsed_ms,
    })
}

/// 用本机 Codex 生成图像，并在阻塞线程生成桌面预览。
#[tauri::command]
async fn run_codex_image_generate(
    request: CodexImageGenRequestDto,
) -> Result<CodexImageGenResultDto, String> {
    generate_codex_image_with(request, alba_app::generate_codex_photo).await
}

async fn generate_codex_image_with(
    request: CodexImageGenRequestDto,
    generate: impl AsyncFnOnce(
        &alba_app::CodexPhotoGenRequest,
    ) -> alba_model::Result<alba_app::CodexPhotoGenReport>,
) -> Result<CodexImageGenResultDto, String> {
    let req = request.into_request()?;
    let report = generate(&req).await.map_err(|e| e.to_string())?;
    tokio::task::spawn_blocking(move || codex_image_result(report))
        .await
        .map_err(|e| format!("生图预览线程异常：{e}"))?
}

/// 两份前端配方的顶层差异（取执行后的值），供动态故事线逐步回放。
fn recipe_delta(before: &UiDevelopRecipe, after: &UiDevelopRecipe) -> Value {
    let (Ok(Value::Object(b)), Ok(Value::Object(a))) =
        (serde_json::to_value(before), serde_json::to_value(after))
    else {
        return json!({});
    };
    Value::Object(a.into_iter().filter(|(k, v)| b.get(k) != Some(v)).collect())
}

/// 把 AI 实际执行的步骤转换为前端故事线步骤（逐步快照 + 增量）。
pub fn executed_steps_to_dto(steps: &[alba_app::AiExecutedStep]) -> Vec<AiExecutedStepDto> {
    steps
        .iter()
        .map(|s| {
            let before = UiDevelopRecipe::from_alba_recipe(&s.before_recipe);
            let after = UiDevelopRecipe::from_alba_recipe(&s.after_recipe);
            AiExecutedStepDto {
                id: s.id.clone(),
                label: if s.label.trim().is_empty() {
                    s.tool_name.clone()
                } else {
                    s.label.clone()
                },
                rationale: s.rationale.clone(),
                tool_name: s.tool_name.clone(),
                author: "ai".into(),
                delta: Some(recipe_delta(&before, &after)),
                recipe_snapshot: Some(after),
            }
        })
        .collect()
}

/// 驱动选定的云端/网关/本地执行器对单张真实 RAW 执行多轮视觉暗房协作（基于当前活动配方增量调修，绝不覆盖清零）。
#[tauri::command]
async fn run_ai_darkroom_edit(
    file_path: Option<String>,
    prompt: String,
    recipe: UiDevelopRecipe,
    config: UiLlmCollaboratorConfig,
) -> Result<AiEditResultDto, String> {
    let raw_path_str = file_path.ok_or_else(|| "当前照片尚未绑定本机 RAW 文件路径".to_owned())?;
    let raw_path = PathBuf::from(&raw_path_str);
    if !raw_path.is_file() {
        return Err(format!("RAW 文件不存在：{raw_path_str}"));
    }
    let slot = resolve_ui_llm_slot(&config);
    let dev_opts = DevelopOptions {
        max_long_edge: Some(1536),
        prefer_gpu: true,
        ..DevelopOptions::default()
    };
    let current_recipe = recipe.to_alba_recipe(&raw_path_str, "当前精修");
    let report = app_run_ai_darkroom_edit_with_recipe(
        &raw_path,
        Some(current_recipe),
        &prompt,
        &slot,
        dev_opts,
        true,
        None,
        CancellationToken::new(),
    )
    .await
    .map_err(|e| e.to_string())?;

    Ok(AiEditResultDto {
        model_used: report.model_id,
        reply: report.answer,
        updated_recipe: Some(UiDevelopRecipe::from_alba_recipe(&report.final_recipe)),
        steps_applied: report.tool_calls,
        elapsed_ms: report.elapsed_ms,
        steps: executed_steps_to_dto(&report.executed_steps),
    })
}

/// 批修任务结束后的真实状态：有失败绝不标「完成」。
pub fn batch_final_status(
    cancelled: bool,
    done: usize,
    failed: usize,
    total: usize,
) -> &'static str {
    if cancelled {
        "paused"
    } else if failed > 0 && done == 0 {
        "failed"
    } else if failed > 0 || done < total {
        "partial_failed"
    } else {
        "done"
    }
}

/// 一次批修运行的收尾结果（与外部模型调用解耦，便于单独验证状态机）。
#[derive(Debug, Clone)]
pub enum BatchRunOutcome {
    Finished {
        done: usize,
        failed: usize,
        first_error: Option<String>,
        cancelled: bool,
    },
    Errored {
        error: String,
        cancelled: bool,
    },
}

/// 登记一次新运行：分配下一个运行代次，先把新状态写进 job.json，成功后才改内存状态并发放取消令牌。
/// 写盘失败时内存状态原样不动（仍是可续跑状态），返回错误。
pub fn begin_batch_run(
    jobs: &Mutex<Vec<BatchJobMeta>>,
    cancels: &Mutex<BatchCancels>,
    job_id: &str,
) -> Result<(BatchJobMeta, CancellationToken), String> {
    let mut list = jobs.lock().map_err(|e| e.to_string())?;
    let job = list
        .iter_mut()
        .find(|j| j.job_id == job_id)
        .ok_or_else(|| format!("找不到批修任务：{job_id}"))?;
    match job.status.as_str() {
        "running" | "queued" => return Err(format!("批修任务 {job_id} 正在运行")),
        "cancelling" => return Err("任务正在取消中，请稍候再续跑".into()),
        _ => {}
    }
    let mut next = job.clone();
    next.refresh_progress();
    next.run_generation = job.run_generation + 1;
    next.status = "running".into();
    next.last_error = None;
    next.save()
        .map_err(|e| format!("续跑前保存任务状态失败，任务保持原状态可重试：{e}"))?;
    let token = CancellationToken::new();
    cancels
        .lock()
        .map_err(|e| e.to_string())?
        .insert(job_id.to_owned(), (next.run_generation, token.clone()));
    *job = next.clone();
    Ok((next, token))
}

/// 请求取消：只取消当前代次的运行，状态先切到 cancelling，等工作线程真正退出后才变 paused。
pub fn request_batch_cancel(
    jobs: &Mutex<Vec<BatchJobMeta>>,
    cancels: &Mutex<BatchCancels>,
    job_id: &str,
) -> bool {
    let Ok(mut list) = jobs.lock() else {
        return false;
    };
    let Some(job) = list.iter_mut().find(|j| j.job_id == job_id) else {
        return false;
    };
    if !matches!(job.status.as_str(), "running" | "queued") {
        return false;
    }
    let token = cancels
        .lock()
        .ok()
        .and_then(|map| map.get(job_id).cloned())
        .filter(|(generation, _)| *generation == job.run_generation)
        .map(|(_, token)| token);
    let Some(token) = token else {
        return false;
    };
    token.cancel();
    job.status = "cancelling".into();
    if let Err(e) = job.save() {
        job.last_error = Some(e);
    }
    true
}

/// 工作线程收尾：只有任务的当前代次仍是本线程的代次时，才清理取消令牌、写终态。
/// 返回 false 表示本线程已过期（已有新运行），什么都没改。
pub fn finish_batch_run(
    jobs: &Mutex<Vec<BatchJobMeta>>,
    cancels: &Mutex<BatchCancels>,
    job_id: &str,
    generation: u64,
    outcome: BatchRunOutcome,
) -> bool {
    let Ok(mut list) = jobs.lock() else {
        return false;
    };
    let Some(j) = list.iter_mut().find(|x| x.job_id == job_id) else {
        return false;
    };
    if j.run_generation != generation {
        return false;
    }
    if let Ok(mut map) = cancels.lock()
        && map.get(job_id).is_some_and(|(g, _)| *g == generation)
    {
        map.remove(job_id);
    }
    match outcome {
        BatchRunOutcome::Finished {
            done,
            failed,
            first_error,
            cancelled,
        } => {
            j.done = done;
            j.failed = failed;
            j.status = batch_final_status(cancelled, done, failed, j.total).into();
            j.last_error = first_error;
        }
        BatchRunOutcome::Errored { error, cancelled } => {
            j.refresh_progress();
            j.status = if cancelled { "paused" } else { "failed" }.into();
            j.last_error = Some(error);
        }
    }
    if let Err(e) = j.save() {
        j.last_error = Some(e);
    }
    true
}

/// 在后台跑（或续跑）一条已登记的批修运行；同一检查点目录里已完成的照片不会重跑。
fn spawn_batch_job(
    meta: BatchJobMeta,
    cancel: CancellationToken,
    jobs: Arc<Mutex<Vec<BatchJobMeta>>>,
    cancels: Arc<Mutex<BatchCancels>>,
) {
    let slot = resolve_ui_llm_slot(&meta.config);
    let generation = meta.run_generation;
    tokio::spawn(async move {
        let photos: Vec<PathBuf> = meta.photos.iter().map(PathBuf::from).collect();
        let res = run_ai_batch_folder(
            &meta.job_id,
            photos,
            &meta.goal_prompt,
            &slot,
            Path::new(&meta.checkpoint_dir),
            Some(Path::new(&meta.checkpoint_dir).join("logs")),
            meta.concurrency,
            true,
            cancel.clone(),
        )
        .await;
        let outcome = match res {
            Ok(report) => BatchRunOutcome::Finished {
                done: report.newly_done + report.skipped_done,
                failed: report.failed.len(),
                first_error: report
                    .failed
                    .first()
                    .map(|(photo, err)| format!("{photo}：{err}")),
                cancelled: report.cancelled || cancel.is_cancelled(),
            },
            Err(err) => BatchRunOutcome::Errored {
                error: err.to_string(),
                cancelled: cancel.is_cancelled(),
            },
        };
        finish_batch_run(&jobs, &cancels, &meta.job_id, generation, outcome);
    });
}

/// 将一整个目录投入后台静默批修队列（唯一任务 ID、独立检查点目录、可取消、可续跑、保留真实报错）。
#[tauri::command]
async fn enqueue_ai_batch_job(
    state: State<'_, DesktopState>,
    folder: String,
    batch_name: String,
    goal_prompt: String,
    config: UiLlmCollaboratorConfig,
    concurrency: usize,
) -> Result<BatchJobDto, String> {
    let dir = PathBuf::from(&folder);
    if !dir.is_dir() {
        return Err(format!("批修目录不存在：{folder}"));
    }
    let mut raws: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map_err(|e| format!("读取目录失败：{e}"))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_raw_file(p))
        .collect();
    raws.sort();
    if raws.is_empty() {
        return Err(format!("目录 {folder} 中未发现 RAW 文件"));
    }

    let slot = resolve_ui_llm_slot(&config);
    let job_id = format!("batch-{}", uuid::Uuid::new_v4());
    let checkpoint_dir = batch_checkpoint_root().join(&job_id);
    let meta = BatchJobMeta {
        job_id: job_id.clone(),
        folder,
        batch_name: if batch_name.trim().is_empty() {
            "后台批量暗房".into()
        } else {
            batch_name
        },
        goal_prompt,
        config,
        concurrency: concurrency.clamp(1, 8),
        checkpoint_dir: checkpoint_dir.display().to_string(),
        status: "paused".into(),
        done: 0,
        failed: 0,
        total: raws.len(),
        last_error: None,
        model_label: slot.model_id.clone(),
        photos: raws.iter().map(|p| p.display().to_string()).collect(),
        run_generation: 0,
    };
    state
        .batch_jobs
        .lock()
        .map_err(|e| e.to_string())?
        .push(meta);
    // 新任务也走同一个登记入口：代次 1、先落盘后启动；落盘失败就撤下这条任务
    let (meta, token) = match begin_batch_run(&state.batch_jobs, &state.batch_cancels, &job_id) {
        Ok(v) => v,
        Err(e) => {
            if let Ok(mut list) = state.batch_jobs.lock() {
                list.retain(|j| j.job_id != job_id);
            }
            return Err(e);
        }
    };
    let dto = meta.to_dto();
    spawn_batch_job(
        meta,
        token,
        Arc::clone(&state.batch_jobs),
        Arc::clone(&state.batch_cancels),
    );
    Ok(dto)
}

/// 基于原任务 ID 与原检查点目录续跑（已完成的照片不重跑，失败的重试）。
/// 正在取消中时返回明确错误，等旧运行真正退出后再续跑。
#[tauri::command]
async fn resume_ai_batch_job(
    state: State<'_, DesktopState>,
    job_id: String,
) -> Result<BatchJobDto, String> {
    {
        let list = state.batch_jobs.lock().map_err(|e| e.to_string())?;
        if let Some(j) = list
            .iter()
            .find(|j| j.job_id == job_id && matches!(j.status.as_str(), "running" | "queued"))
        {
            return Ok(j.to_dto());
        }
    }
    let (meta, token) = begin_batch_run(&state.batch_jobs, &state.batch_cancels, &job_id)?;
    let dto = meta.to_dto();
    spawn_batch_job(
        meta,
        token,
        Arc::clone(&state.batch_jobs),
        Arc::clone(&state.batch_cancels),
    );
    Ok(dto)
}

#[tauri::command]
fn cancel_ai_batch_job(state: State<'_, DesktopState>, job_id: String) -> bool {
    request_batch_cancel(&state.batch_jobs, &state.batch_cancels, &job_id)
}

#[tauri::command]
fn list_ai_batch_jobs(state: State<'_, DesktopState>) -> Vec<BatchJobDto> {
    let Ok(mut list) = state.batch_jobs.lock() else {
        return Vec::new();
    };
    list.iter_mut()
        .map(|j| {
            if matches!(j.status.as_str(), "running" | "cancelling") {
                j.refresh_progress();
            }
            j.to_dto()
        })
        .collect()
}

fn default_alba_data_dir() -> PathBuf {
    if let Ok(appdata) = std::env::var("LOCALAPPDATA") {
        PathBuf::from(appdata).join("Alba")
    } else if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".alba")
    } else {
        std::env::temp_dir().join("alba-data")
    }
}

/// 主窗口位置（外框左上角）+ 客户区尺寸（物理像素），跨重启记在 `%LOCALAPPDATA%\Alba\window_state.json`。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindowFrame {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub maximized: bool,
}

const WINDOW_MIN_W: u32 = 800;
const WINDOW_MIN_H: u32 = 560;

fn window_state_path() -> PathBuf {
    default_alba_data_dir().join("window_state.json")
}

impl WindowFrame {
    /// 由外框左上角与客户区尺寸构造（保存侧）。
    pub fn from_window(pos: tauri::PhysicalPosition<i32>, inner: tauri::PhysicalSize<u32>) -> Self {
        WindowFrame {
            x: pos.x,
            y: pos.y,
            width: inner.width,
            height: inner.height,
            maximized: false,
        }
    }

    /// 恢复时交给 `set_size` 的客户区尺寸（与保存侧同为物理像素客户区）。
    pub fn inner_size(&self) -> tauri::PhysicalSize<u32> {
        tauri::PhysicalSize::new(self.width, self.height)
    }

    /// 尺寸够用，且标题栏附近（左上角向内 64 px）落在某块显示器里，用户拖得到。
    /// `monitors` 为各显示器 `(x, y, 宽, 高)`；没有显示器（无头环境）一律不算。
    pub fn fits(&self, monitors: &[(i32, i32, u32, u32)]) -> bool {
        if self.width < WINDOW_MIN_W || self.height < WINDOW_MIN_H {
            return false;
        }
        let (gx, gy) = (i64::from(self.x) + 64, i64::from(self.y) + 16);
        monitors.iter().any(|&(mx, my, mw, mh)| {
            let (mx, my) = (i64::from(mx), i64::from(my));
            gx >= mx && gx < mx + i64::from(mw) && gy >= my && gy < my + i64::from(mh)
        })
    }
}

pub fn read_window_frame(path: &Path) -> Option<WindowFrame> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

pub fn write_window_frame(path: &Path, frame: &WindowFrame) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, serde_json::to_vec_pretty(frame)?)
}

fn monitor_rects(monitors: tauri::Result<Vec<tauri::Monitor>>) -> Vec<(i32, i32, u32, u32)> {
    monitors
        .unwrap_or_default()
        .iter()
        .map(|m| {
            (
                m.position().x,
                m.position().y,
                m.size().width,
                m.size().height,
            )
        })
        .collect()
}

/// 启动时恢复上次的窗口外框；记录不合法或已不在任何显示器上就保持默认居中。
fn restore_window_frame<R: tauri::Runtime>(w: &tauri::WebviewWindow<R>) {
    let Some(frame) = read_window_frame(&window_state_path()) else {
        return;
    };
    if !frame.fits(&monitor_rects(w.available_monitors())) {
        return;
    }
    let _ = w.set_size(frame.inner_size());
    let _ = w.set_position(tauri::PhysicalPosition::new(frame.x, frame.y));
    if frame.maximized {
        let _ = w.maximize();
    }
}

/// 关窗时记下外框。最小化时不记；最大化时保留上次的常规外框，只标记最大化。
fn save_window_frame<R: tauri::Runtime>(w: &tauri::Window<R>) {
    if w.is_minimized().unwrap_or(false) {
        return;
    }
    let path = window_state_path();
    let maximized = w.is_maximized().unwrap_or(false);
    let frame = if maximized {
        match read_window_frame(&path) {
            Some(prev) => WindowFrame {
                maximized: true,
                ..prev
            },
            None => return,
        }
    } else {
        // 恢复时 `set_size` 设的是客户区：这里也只记客户区（不含边框标题栏），否则每重启一次大一圈
        let (Ok(pos), Ok(size)) = (w.outer_position(), w.inner_size()) else {
            return;
        };
        WindowFrame::from_window(pos, size)
    };
    if frame.fits(&monitor_rects(w.available_monitors())) {
        let _ = write_window_frame(&path, &frame);
    }
}

fn default_sync_data_dir() -> PathBuf {
    default_alba_data_dir().join("sync-data")
}

/// 探测可供手机局域网直连的本机非回环 IPv4（不发任何网络包，仅查内核路由表）。
fn detect_lan_ip() -> Option<IpAddr> {
    let sock = UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    let ip = sock.local_addr().ok()?.ip();
    if !ip.is_loopback() && !ip.is_unspecified() {
        Some(ip)
    } else {
        None
    }
}

fn format_share_url(actual_addr: SocketAddr) -> String {
    let host_ip = if actual_addr.ip().is_unspecified() {
        detect_lan_ip().unwrap_or(IpAddr::V4(std::net::Ipv4Addr::LOCALHOST))
    } else {
        actual_addr.ip()
    };
    let port = actual_addr.port();
    match host_ip {
        IpAddr::V4(v4) => format!("http://{v4}:{port}/share"),
        IpAddr::V6(v6) => format!("http://[{v6}]:{port}/share"),
    }
}

fn snapshot_sync_status(state: &SyncLifecycle) -> SyncStatusDto {
    let SyncLifecycle::Running(h) = state else {
        let last_error = match state {
            SyncLifecycle::Failed(err) => Some(err.clone()),
            _ => None,
        };
        return SyncStatusDto {
            running: false,
            bind_addr: "0.0.0.0:8787".into(),
            share_url: format_share_url(SocketAddr::from(([0, 0, 0, 0], 8787))),
            pairing_enabled: false,
            active_code: None,
            code_expires_at: None,
            devices: Vec::new(),
            inspiration_count: 0,
            last_error,
        };
    };
    let (pairing_enabled, devices, active_code) = h
        .pairing
        .lock()
        .map(|mut p| {
            let st = p.state();
            let live_code = p.latest_active_code();
            let list = st.devices.into_iter().map(PairedDeviceDto::from).collect();
            (st.enabled, list, live_code)
        })
        .unwrap_or((false, Vec::new(), None));
    let inspiration_count = h
        .store
        .list(Filter::default())
        .map(|v| v.len())
        .unwrap_or(0);
    SyncStatusDto {
        running: true,
        bind_addr: h.bind_addr.clone(),
        share_url: h.share_url.clone(),
        pairing_enabled,
        active_code,
        code_expires_at: None,
        devices,
        inspiration_count,
        last_error: None,
    }
}

#[tauri::command]
fn sync_get_status(state: State<'_, DesktopState>) -> SyncStatusDto {
    let guard = state.sync_state.lock().expect("sync_state lock");
    snapshot_sync_status(&guard)
}

/// 手机遥控指令钩子：批修目标固定为用户在桌面实际打开的那批照片（委托时拍快照），
/// 执行与成功 / 失败 / 跳过计数交给 `alba-app` 的执行器。
struct DesktopCommandHook {
    inner: AlbaStudioCommandExecutor,
    selection: Arc<Mutex<Option<BatchSnapshot>>>,
}

type HookFuture<'a, T> =
    std::pin::Pin<Box<dyn std::future::Future<Output = alba_model::Result<T>> + Send + 'a>>;

impl DesktopCommandHook {
    fn selection_snapshot(&self, cmd: &StudioCommand) -> alba_model::Result<Option<BatchSnapshot>> {
        if cmd.command != "hetero_batch" {
            return self.inner.snapshot(cmd);
        }
        let selected = self.selection.lock().ok().and_then(|g| g.clone());
        match selected {
            Some(sel) => {
                let files: Vec<PathBuf> = sel.files.into_iter().filter(|f| f.is_file()).collect();
                Ok(Some(BatchSnapshot {
                    folder: sel.folder,
                    files,
                }))
            }
            None => self.inner.snapshot(cmd),
        }
    }
}

impl StudioCommandHook for DesktopCommandHook {
    fn snapshot(&self, cmd: &StudioCommand) -> alba_model::Result<Option<BatchSnapshot>> {
        self.selection_snapshot(cmd)
    }

    fn execute<'a, 'b, 'c>(&'a self, cmd: &'b StudioCommand) -> HookFuture<'c, String>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        Box::pin(async move {
            let mut bound = cmd.clone();
            if bound.snapshot.is_none() {
                bound.snapshot = self.selection_snapshot(cmd)?;
            }
            self.inner.execute_report(&bound).await.map(|r| r.summary)
        })
    }

    fn execute_report<'a, 'b, 'c>(&'a self, cmd: &'b StudioCommand) -> HookFuture<'c, CommandReport>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        Box::pin(async move {
            let mut bound = cmd.clone();
            if bound.snapshot.is_none() {
                bound.snapshot = self.selection_snapshot(cmd)?;
            }
            self.inner.execute_report(&bound).await
        })
    }
}

#[tauri::command]
async fn sync_start_server(
    state: State<'_, DesktopState>,
    bind_addr: String,
) -> Result<SyncStatusDto, String> {
    {
        let mut guard = state.sync_state.lock().expect("sync_state lock");
        match &*guard {
            SyncLifecycle::Running(_) => return Ok(snapshot_sync_status(&guard)),
            SyncLifecycle::Starting => return Err("多端协同服务正在启动中，请稍候".into()),
            SyncLifecycle::Stopped | SyncLifecycle::Failed(_) => {
                *guard = SyncLifecycle::Starting;
            }
        }
    }

    let start_result: Result<
        (
            RunningSyncHandle,
            SyncServer,
            tokio::net::TcpListener,
            tokio::sync::oneshot::Receiver<()>,
        ),
        String,
    > = async {
        let addr: SocketAddr = bind_addr
            .parse()
            .map_err(|e| format!("无效监听地址 {bind_addr}：{e}"))?;
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .map_err(|e| format!("端口绑定失败（{bind_addr}）：{e}"))?;
        let actual_addr = listener.local_addr().map_err(|e| e.to_string())?;
        let data_dir = default_sync_data_dir();
        let mut pairing = PairingStore::open(&data_dir).map_err(|e| e.to_string())?;
        pairing.set_enabled(true).map_err(|e| e.to_string())?;
        let _ = pairing.create_code().map_err(|e| e.to_string())?;
        let store: Arc<dyn SyncStore> =
            Arc::new(FileSyncStore::open(&data_dir).map_err(|e| e.to_string())?);

        let host_name = std::env::var("COMPUTERNAME")
            .or_else(|_| std::env::var("HOSTNAME"))
            .unwrap_or_else(|_| "Alba Desktop".into());
        let mut server = SyncServer::new(host_name, pairing, Arc::clone(&store));
        if let Some(slot) = LlmSettings::default().slot(&ModelSlotRole::DarkroomMaster) {
            server = server.with_analyzer(Arc::new(
                LlmStyleAnalyzer::new(slot).with_store(Arc::clone(&store)),
            ));
        }
        server = server.with_command_hook(Arc::new(DesktopCommandHook {
            inner: AlbaStudioCommandExecutor::new(
                Arc::clone(&store),
                default_alba_data_dir().join("remote_exports"),
            )
            .with_active_folder(Arc::clone(&state.active_folder)),
            selection: Arc::clone(&state.active_selection),
        }));
        let pairing_shared = server.pairing_handle();
        let store_shared = server.store();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
        let handle = RunningSyncHandle {
            bind_addr: actual_addr.to_string(),
            share_url: format_share_url(actual_addr),
            pairing: pairing_shared,
            store: store_shared,
            shutdown_tx: Some(shutdown_tx),
        };
        Ok((handle, server, listener, shutdown_rx))
    }
    .await;

    match start_result {
        Ok((handle, server, listener, shutdown_rx)) => {
            let state_arc = Arc::clone(&state.sync_state);
            tokio::spawn(async move {
                let res = server
                    .serve(listener, async move {
                        let _ = shutdown_rx.await;
                    })
                    .await;
                if let Ok(mut g) = state_arc.lock() {
                    *g = match res {
                        Ok(()) => SyncLifecycle::Stopped,
                        Err(e) => SyncLifecycle::Failed(e.to_string()),
                    };
                }
            });
            let mut guard = state.sync_state.lock().expect("sync_state lock");
            *guard = SyncLifecycle::Running(handle);
            Ok(snapshot_sync_status(&guard))
        }
        Err(err) => {
            let mut guard = state.sync_state.lock().expect("sync_state lock");
            *guard = SyncLifecycle::Failed(err.clone());
            Err(err)
        }
    }
}

#[tauri::command]
fn sync_stop_server(state: State<'_, DesktopState>) -> SyncStatusDto {
    let mut guard = state.sync_state.lock().expect("sync_state lock");
    if let SyncLifecycle::Running(mut h) = std::mem::take(&mut *guard)
        && let Some(tx) = h.shutdown_tx.take()
    {
        let _ = tx.send(());
    }
    *guard = SyncLifecycle::Stopped;
    snapshot_sync_status(&guard)
}

/// 配对码有效期，与 `alba-sync` 默认一致。
const PAIRING_CODE_TTL: std::time::Duration = std::time::Duration::from_secs(300);

/// 签发一次性配对码：传了非空权限范围就按它配出受限设备，否则完整权限。
fn create_pairing_code_in(
    p: &mut PairingStore,
    scopes: Option<Vec<String>>,
) -> Result<alba_sync::pairing::PairingCode, String> {
    p.set_enabled(true).map_err(|e| e.to_string())?;
    match scopes.filter(|s| !s.is_empty()) {
        Some(s) => p.create_code_with_scopes(PAIRING_CODE_TTL, s),
        None => p.create_code(),
    }
    .map_err(|e| e.to_string())
}

#[tauri::command]
fn sync_create_pairing_code(
    state: State<'_, DesktopState>,
    scopes: Option<Vec<String>>,
) -> Result<SyncStatusDto, String> {
    let guard = state.sync_state.lock().expect("sync_state lock");
    let SyncLifecycle::Running(h) = &*guard else {
        return Err("多端协同服务尚未启动".into());
    };
    create_pairing_code_in(&mut h.pairing.lock().expect("pairing lock"), scopes)?;
    Ok(snapshot_sync_status(&guard))
}

/// 在线调整已配对设备的权限范围（桌面宿主显式授权）。
#[tauri::command]
fn sync_set_device_scopes(
    state: State<'_, DesktopState>,
    device_id: String,
    scopes: Vec<String>,
) -> Result<SyncStatusDto, String> {
    let guard = state.sync_state.lock().expect("sync_state lock");
    let SyncLifecycle::Running(h) = &*guard else {
        return Err("多端协同服务尚未启动".into());
    };
    h.pairing
        .lock()
        .expect("pairing lock")
        .update_device_scopes(&device_id, scopes)
        .map_err(|e| e.to_string())?;
    Ok(snapshot_sync_status(&guard))
}

#[tauri::command]
fn sync_revoke_device(
    state: State<'_, DesktopState>,
    device_id: String,
) -> Result<SyncStatusDto, String> {
    let guard = state.sync_state.lock().expect("sync_state lock");
    let SyncLifecycle::Running(h) = &*guard else {
        return Err("多端协同服务尚未启动".into());
    };
    {
        let mut p = h.pairing.lock().expect("pairing lock");
        p.revoke(&device_id).map_err(|e| e.to_string())?;
    }
    Ok(snapshot_sync_status(&guard))
}

/// 手机推来的待套用灵感，与 `tauriBridge.ts` 的 `PendingInspirationDto` 对齐。
#[derive(Debug, Clone, Serialize)]
pub struct PendingInspirationDto {
    pub id: String,
    pub inspiration_id: String,
    pub filename: String,
    pub note: String,
    pub summary: String,
    pub palette_hex: Vec<String>,
    /// 灵感入库时自动反推的白盒配方（前端格式）；没有反推结果时为 null
    pub recipe: Option<UiDevelopRecipe>,
    /// 还没有反推出配方（模型分析未完成）：前端显示「等待分析」，不能当作已套用
    pub llm_analysis_deferred: bool,
    pub target_asset_id: Option<String>,
    pub created_at: String,
}

/// 手机审片台改过的星级 / 旗标，与 `tauriBridge.ts` 的 `PendingReviewDto` 对齐。
#[derive(Debug, Clone, Serialize)]
pub struct PendingReviewDto {
    pub id: String,
    /// 原片内容指纹 ID；原片当前不可访问时为空串（前端改按 `file_path` 精确匹配，绝不按文件名）
    pub asset_id: String,
    pub file_path: Option<String>,
    pub filename: Option<String>,
    pub rating: Option<u8>,
    pub flag: Option<String>,
    /// 这条审片的修订号；确认时原样带回，手机期间又改过就不会误删新改动
    pub revision: u64,
    /// 原片此刻是否可访问（离线盘时为 false，确认会失败并保留待办）
    pub raw_available: bool,
    pub created_at: String,
}

/// 同步服务在跑时用它的存储；没在跑时直接打开同一份磁盘数据，照样能消费积压的待办。
fn sync_store_handle(state: &DesktopState) -> Result<Arc<dyn SyncStore>, String> {
    if let Ok(guard) = state.sync_state.lock()
        && let SyncLifecycle::Running(h) = &*guard
    {
        return Ok(Arc::clone(&h.store));
    }
    FileSyncStore::open(default_sync_data_dir())
        .map(|s| Arc::new(s) as Arc<dyn SyncStore>)
        .map_err(|e| format!("打开多端同步数据失败：{e}"))
}

fn pending_inspiration_dto(
    p: PendingInspiration,
    insp: Option<&alba_sync::store::Inspiration>,
) -> PendingInspirationDto {
    let recipe = insp
        .and_then(|i| i.style_card.extra.get("reversed_recipe"))
        .and_then(|rev| rev.get("recipe"))
        .and_then(|r| serde_json::from_value::<AlbaEditRecipe>(r.clone()).ok())
        .map(|r| UiDevelopRecipe::from_alba_recipe(&r));
    PendingInspirationDto {
        llm_analysis_deferred: recipe.is_none(),
        filename: if p.filename.is_empty() {
            insp.map(|i| i.filename.clone()).unwrap_or_default()
        } else {
            p.filename.clone()
        },
        note: insp.map(|i| i.note.clone()).unwrap_or_default(),
        summary: insp
            .map(|i| i.style_card.summary.clone())
            .unwrap_or_default(),
        palette_hex: insp
            .map(|i| {
                i.palette_hex
                    .iter()
                    .filter(|h| !h.is_empty())
                    .cloned()
                    .collect()
            })
            .unwrap_or_default(),
        recipe,
        target_asset_id: p
            .extra
            .get("target_asset_id")
            .and_then(Value::as_str)
            .map(str::to_owned),
        created_at: p.received_at,
        inspiration_id: p.inspiration_id,
        id: p.id,
    }
}

fn list_pending_inspiration_dtos(
    store: &dyn SyncStore,
) -> Result<Vec<PendingInspirationDto>, String> {
    let pending = store
        .list_pending_inspirations()
        .map_err(|e| e.to_string())?;
    if pending.is_empty() {
        return Ok(Vec::new());
    }
    let items = store.list(Filter::default()).map_err(|e| e.to_string())?;
    Ok(pending
        .into_iter()
        .map(|p| {
            let insp = items.iter().find(|i| i.id == p.inspiration_id);
            pending_inspiration_dto(p, insp)
        })
        .collect())
}

fn flag_to_ui(flag: i8) -> &'static str {
    match flag {
        f if f > 0 => "pick",
        f if f < 0 => "reject",
        _ => "none",
    }
}

/// 审片对应的资产 ID：优先用待办固化的（提交审片时从图库条目复制）；更早的条目没有记录，才按原片当前内容现算。
fn pending_review_asset_id(r: &PendingReview) -> String {
    if let Some(id) = r.asset_id.as_deref().filter(|id| !id.trim().is_empty()) {
        return id.to_owned();
    }
    r.raw_path
        .as_deref()
        .map(Path::new)
        .filter(|p| p.is_file())
        .and_then(|p| canonical_asset_id_cached(p).ok())
        .map(|a| a.to_string())
        .unwrap_or_default()
}

fn pending_review_dto(r: PendingReview) -> PendingReviewDto {
    let raw = r.raw_path.as_deref().map(Path::new).filter(|p| p.is_file());
    let asset_id = if raw.is_some() {
        pending_review_asset_id(&r)
    } else {
        String::new()
    };
    PendingReviewDto {
        id: r.id,
        asset_id,
        filename: r
            .raw_path
            .as_deref()
            .and_then(|p| Path::new(p).file_name())
            .map(|s| s.to_string_lossy().into_owned()),
        raw_available: raw.is_some(),
        file_path: r.raw_path,
        rating: r.rating,
        flag: r.flag.map(|f| flag_to_ui(f).to_owned()),
        revision: r.revision,
        created_at: r.reviewed_at,
    }
}

/// 认领一条手机审片改动：修订号对得上才写侧车（与保存分支共用跨进程侧车锁），写成功后按同一修订号移出待办。
/// 原片离线或写盘失败返回错误、待办保留；修订号过期返回 false、待办保留。
pub fn ack_pending_review_in(
    store: &dyn SyncStore,
    id: &str,
    expected_revision: Option<u64>,
) -> Result<bool, String> {
    let Some(expected_revision) = expected_revision.filter(|&rev| rev > 0) else {
        return Err("确认审片必须提供有效的 expectedRevision".into());
    };
    let Some(review) = store
        .list_pending_reviews()
        .map_err(|e| e.to_string())?
        .into_iter()
        .find(|r| r.id == id)
    else {
        return Ok(false);
    };
    if expected_revision != review.revision {
        return Ok(false);
    }
    if review.rating.is_some() || review.flag.is_some() {
        let raw = review
            .raw_path
            .as_deref()
            .ok_or("这条审片没有对应的本机原片路径，无法写回星级 / 旗标，已保留待办")?;
        let raw = Path::new(raw);
        if !raw.is_file() {
            return Err(format!(
                "原片 {} 当前不可访问（移动盘或网络盘离线？），审片改动已保留，接上后再确认",
                raw.display()
            ));
        }
        // 待办固化的资产 ID 在侧车锁内核对：原片已换成另一张照片就拒写、待办保留
        let expected = review
            .asset_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(AssetId::new);
        write_sidecar_rating_flag_checked(raw, expected.as_ref(), review.rating, review.flag)
            .map_err(|e| format!("写回侧车失败，审片改动已保留：{e}"))?;
    }
    store
        .ack_pending_review_with_revision(id, Some(expected_revision))
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn sync_list_pending_inspirations(
    state: State<'_, DesktopState>,
) -> Result<Vec<PendingInspirationDto>, String> {
    list_pending_inspiration_dtos(sync_store_handle(&state)?.as_ref())
}

#[tauri::command]
fn sync_ack_pending_inspiration(
    state: State<'_, DesktopState>,
    id: String,
) -> Result<bool, String> {
    sync_store_handle(&state)?
        .ack_pending_inspiration(&id)
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn sync_list_pending_reviews(
    state: State<'_, DesktopState>,
) -> Result<Vec<PendingReviewDto>, String> {
    Ok(sync_store_handle(&state)?
        .list_pending_reviews()
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(pending_review_dto)
        .collect())
}

/// 认领一条手机审片改动：先把星级 / 旗标写进原片侧车，再按修订号从待办队列移除。
#[tauri::command]
fn sync_ack_pending_review(
    state: State<'_, DesktopState>,
    id: String,
    expected_revision: Option<u64>,
) -> Result<bool, String> {
    ack_pending_review_in(sync_store_handle(&state)?.as_ref(), &id, expected_revision)
}

/// 旧版单条取用接口：取出队首一条待套用灵感并认领（底层与多条队列同一份数据）。
#[tauri::command]
fn sync_take_pending_inspiration(state: State<'_, DesktopState>) -> Result<Option<Value>, String> {
    let store = sync_store_handle(&state)?;
    let Some(first) = list_pending_inspiration_dtos(store.as_ref())?
        .into_iter()
        .next()
    else {
        return Ok(None);
    };
    store
        .ack_pending_inspiration(&first.id)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(first)
        .map(Some)
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn sync_list_inspirations(
    state: State<'_, DesktopState>,
) -> Result<Vec<SyncInspirationDto>, String> {
    let guard = state.sync_state.lock().expect("sync_state lock");
    let SyncLifecycle::Running(h) = &*guard else {
        return Ok(Vec::new());
    };
    let list = h.store.list(Filter::default()).map_err(|e| e.to_string())?;
    Ok(list
        .into_iter()
        .map(|it| SyncInspirationDto {
            id: it.id,
            filename: it.filename,
            note: it.note,
            tags: it.tags,
            sentiment: serde_json::to_string(&it.sentiment)
                .unwrap_or_else(|_| "reference_only".into())
                .trim_matches('"')
                .to_owned(),
            palette_hex: it.palette_hex.to_vec(),
            summary: it.style_card.summary,
            memory_rules: it.style_card.memory_rules,
            created_at: it.created_at,
        })
        .collect())
}

// ============================================================================
// MasterLab（光学胶片物理实验 / 深度逆向调色 / 组图连续性 / 故事策展 / 实时软打样 / 热文件夹联机暗房 / 统一工作流）
// ============================================================================

#[derive(Debug, Clone, Serialize)]
pub struct ReverseGradeDto {
    /// 与前端 `MasterLabReverseGradeDto.recipe` 对齐的可直接套用白盒配方（前端格式）
    pub recipe: Value,
    pub tone_curve: Value,
    pub hsl: Value,
    pub color_grading: Value,
    pub palette_hex: Vec<String>,
    pub summary: String,
    pub paired: bool,
    /// 成对时按回套误差换算；单图估计没有回套误差，为 null
    pub confidence: Option<f32>,
    /// 成对时：配方回套源图后与参考图的平均 OkLab ΔE×100
    pub delta_e_ok: Option<f32>,
    /// 成对时：源图不调色时与参考图的平均 OkLab ΔE×100
    pub baseline_delta_e: Option<f32>,
    pub elapsed_ms: f64,
    pub compact: Value,
}

/// 深度逆向调色：参考图（可选成对源图）→ 白盒配方、曲线、HSL、色轮、主色板与真实回套误差。
#[tauri::command]
async fn masterlab_reverse_grade(
    reference_path: String,
    source_path: Option<String>,
    source_hint_path: Option<String>,
) -> Result<ReverseGradeDto, String> {
    tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let source = source_path
            .or(source_hint_path)
            .filter(|s| !s.trim().is_empty());
        let rep =
            reverse_grade_from_path(Path::new(&reference_path), source.as_deref().map(Path::new))
                .map_err(|e| e.to_string())?;
        let compact = reversed_report_to_compact_json(&rep);
        let mut ui = serde_json::to_value(UiDevelopRecipe::from_alba_recipe(&rep.recipe))
            .map_err(|e| e.to_string())?;
        // 细节与颗粒以分析器的直接估计为准
        ui["detail"]["clarity"] = json!(rep.detail.clarity.round());
        ui["detail"]["texture"] = json!(rep.detail.texture.round());
        ui["effects"]["grainAmount"] = json!(rep.detail.grain_amount.round());
        let confidence = rep
            .residual_delta_e
            .filter(|_| rep.paired)
            .map(|de| (1.0 - de / 12.0).clamp(0.0, 1.0));
        Ok(ReverseGradeDto {
            tone_curve: ui["toneCurve"].clone(),
            hsl: ui["hsl"].clone(),
            color_grading: ui["colorGrading"].clone(),
            recipe: ui,
            palette_hex: rep.palette_hex.clone(),
            summary: rep.summary.clone(),
            paired: rep.paired,
            confidence,
            delta_e_ok: rep.residual_delta_e.or(rep.fit_delta_e),
            baseline_delta_e: rep.identity_delta_e,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            compact,
        })
    })
    .await
    .map_err(|e| format!("逆向调色线程异常：{e}"))?
}

/// 前端光学实验室单通道 H&D 曲线。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct UiFilmChannelHdCurve {
    toe: f32,
    contrast: f32,
    shoulder: f32,
}

impl Default for UiFilmChannelHdCurve {
    fn default() -> Self {
        Self {
            toe: 20.0,
            contrast: 1.0,
            shoulder: 35.0,
        }
    }
}

impl UiFilmChannelHdCurve {
    /// 界面 toe/shoulder 以 20/35 为 1 倍宽度（与 `alba-app` 工作流迁移同一换算）。
    fn to_layer(&self) -> LayerTone {
        LayerTone {
            gamma: self.contrast.clamp(0.5, 2.0),
            toe: (self.toe / 20.0).max(0.0),
            shoulder: (self.shoulder / 35.0).max(0.0),
        }
    }

    fn from_layer(l: &LayerTone) -> Self {
        Self {
            toe: l.toe * 20.0,
            contrast: l.gamma,
            shoulder: l.shoulder * 35.0,
        }
    }
}

/// 前端 `OpticalLabConfig`（camelCase）完整字段。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct UiOpticalLabInput {
    enabled: bool,
    film_stock: String,
    hd_r: UiFilmChannelHdCurve,
    hd_g: UiFilmChannelHdCurve,
    hd_b: UiFilmChannelHdCurve,
    dir_inhibition: f32,
    bokeh_enabled: bool,
    bokeh_shape: String,
    bokeh_f_stop: f32,
    bokeh_focus_x: f32,
    bokeh_focus_y: f32,
    bokeh_focus_depth: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    bokeh_focus_band: Option<f32>,
    anamorphic_enabled: bool,
    anamorphic_tint: String,
    anamorphic_strength: f32,
    anamorphic_threshold: f32,
}

impl Default for UiOpticalLabInput {
    fn default() -> Self {
        Self {
            enabled: true,
            film_stock: "alba-dawn-200".into(),
            hd_r: Default::default(),
            hd_g: Default::default(),
            hd_b: Default::default(),
            dir_inhibition: 28.0,
            bokeh_enabled: false,
            bokeh_shape: "circle".into(),
            bokeh_f_stop: 2.0,
            bokeh_focus_x: 0.5,
            bokeh_focus_y: 0.5,
            bokeh_focus_depth: 0.45,
            bokeh_focus_band: None,
            anamorphic_enabled: false,
            anamorphic_tint: "blue".into(),
            anamorphic_strength: 38.0,
            anamorphic_threshold: 0.72,
        }
    }
}

impl UiOpticalLabInput {
    /// 与前端 `hasActiveOpticalLab` 同一判据：`enabled` 只管胶片乳剂层，散景与变形炫光各有独立开关，
    /// 单开散景或单开炫光也照常渲染。
    fn into_core(self) -> OpticalLabConfig {
        let preset = match self.film_stock.to_ascii_lowercase().as_str() {
            "portra-400" | "portra400" => "portra400",
            "velvia-50" | "velvia50" => "velvia50",
            "cinestill-800t" | "cinestill800t" => "cinestill800t",
            "ilford-hp5" | "hp5" => "hp5",
            _ => "alba_dawn200",
        };
        let layer_tone = [
            self.hd_r.to_layer(),
            self.hd_g.to_layer(),
            self.hd_b.to_layer(),
        ];
        let bokeh_kernel = match self.bokeh_shape.to_ascii_lowercase().as_str() {
            "polygon" => "polygon",
            "swirl" => "swirl",
            "bubble" | "soap_bubble" => "soap_bubble",
            _ => "circular",
        };
        // 将 f/1.2..f/8.0 映射为物理弥散圆半径 22px..3px
        let bokeh_radius = (26.0 / self.bokeh_f_stop.clamp(1.2, 8.0)).clamp(2.5, 24.0);
        let flare_tint = if self.anamorphic_tint.eq_ignore_ascii_case("amber")
            || self.anamorphic_tint.eq_ignore_ascii_case("warm_amber")
        {
            "warm_amber"
        } else {
            "blue_cyan"
        };
        let focus = [
            self.bokeh_focus_x.clamp(0.0, 1.0),
            self.bokeh_focus_y.clamp(0.0, 1.0),
        ];
        let dir_strength = (self.dir_inhibition / 100.0).clamp(0.0, 1.0);
        let defaults = OpticalLabConfig::default();
        OpticalLabConfig {
            film_enabled: self.enabled,
            film_preset: preset.into(),
            print_contrast: 1.0,
            dir_enabled: self.enabled && dir_strength > 0.0,
            dir_matrix_strength: dir_strength,
            layer_tone,
            focus_point_xy: Some(focus),
            focus_depth: self.bokeh_focus_depth.clamp(0.0, 1.0),
            focus_band: self
                .bokeh_focus_band
                .unwrap_or(defaults.focus_band)
                .clamp(0.0, 1.0),
            grain_scale: 1.0,
            halation_enabled: self.enabled
                && (preset == "cinestill800t" || preset == "alba_dawn200"),
            halation_strength: if preset == "cinestill800t" {
                0.35
            } else {
                0.14
            },
            bokeh_enabled: self.bokeh_enabled,
            bokeh_kernel: bokeh_kernel.into(),
            bokeh_blades: 7,
            bokeh_max_radius_px: bokeh_radius,
            bokeh_focus_center: focus,
            bokeh_focus_radius: 0.24,
            flare_enabled: self.anamorphic_enabled,
            flare_tint: flare_tint.into(),
            flare_threshold: self.anamorphic_threshold.clamp(0.25, 2.0),
            flare_strength: (self.anamorphic_strength / 100.0).clamp(0.0, 1.5),
            flare_length_rel: 0.26,
            ..defaults
        }
    }

    /// 核心格式（CLI / 工作流 / MCP 写入的侧车）→ 前端格式。
    fn from_core(c: &OpticalLabConfig) -> Self {
        let film_stock = match c.film_preset.as_str() {
            "portra400" => "portra-400",
            "velvia50" => "velvia-50",
            "cinestill800t" => "cinestill-800t",
            "hp5" => "ilford-hp5",
            _ => "alba-dawn-200",
        };
        let focus = c.focus_point_xy.unwrap_or(c.bokeh_focus_center);
        Self {
            enabled: c.film_enabled,
            film_stock: film_stock.into(),
            hd_r: UiFilmChannelHdCurve::from_layer(&c.layer_tone[0]),
            hd_g: UiFilmChannelHdCurve::from_layer(&c.layer_tone[1]),
            hd_b: UiFilmChannelHdCurve::from_layer(&c.layer_tone[2]),
            dir_inhibition: if c.dir_enabled {
                c.dir_matrix_strength * 100.0
            } else {
                0.0
            },
            bokeh_enabled: c.bokeh_enabled,
            bokeh_shape: match c.bokeh_kernel.as_str() {
                "polygon" => "polygon",
                "swirl" | "petzval" | "swirl_petzval" => "swirl",
                "soap_bubble" | "bubble" => "bubble",
                _ => "circle",
            }
            .into(),
            bokeh_f_stop: (26.0 / c.bokeh_max_radius_px.max(0.1)).clamp(1.2, 8.0),
            bokeh_focus_x: focus[0],
            bokeh_focus_y: focus[1],
            bokeh_focus_depth: c.focus_depth,
            bokeh_focus_band: Some(c.focus_band),
            anamorphic_enabled: c.flare_enabled,
            anamorphic_tint: if c.flare_tint.contains("amber") || c.flare_tint.contains("warm") {
                "amber"
            } else {
                "blue"
            }
            .into(),
            anamorphic_strength: c.flare_strength * 100.0,
            anamorphic_threshold: c.flare_threshold,
        }
    }
}

fn is_ui_optical(v: &Value) -> bool {
    [
        "filmStock",
        "hdR",
        "bokehShape",
        "anamorphicEnabled",
        "bokehEnabled",
        "dirInhibition",
        "bokehFocusBand",
        "bokehFStop",
    ]
    .iter()
    .any(|k| v.get(*k).is_some())
}

/// 光学实验配置：前端格式或核心格式均可。
fn optical_core_from_value(v: Value) -> Result<OpticalLabConfig, String> {
    if is_ui_optical(&v) {
        serde_json::from_value::<UiOpticalLabInput>(v)
            .map(UiOpticalLabInput::into_core)
            .map_err(|e| format!("解析光学实验室前端配置失败：{e}"))
    } else {
        serde_json::from_value::<OpticalLabConfig>(v)
            .map_err(|e| format!("解析光学实验室配置失败：{e}"))
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct OpticalLabPreviewDto {
    pub preview_data_url: String,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub sidecar_saved: bool,
    pub summary: String,
    /// 实际参与渲染的焦平面带宽（前端 `bokehFocusBand`）
    pub focus_band: f32,
    /// 实际生效的完整光学实验配置（前端格式，含 `bokehFocusBand`），前端据此回填避免往返丢字段
    pub optical_lab: Value,
}

/// 光学实验预览：以当前分支配方为底，叠加三通道胶片 H&D、DIR 抑制、独立焦点散景与变形炫光。
#[tauri::command]
async fn masterlab_optical_preview(
    file_path: String,
    recipe: Option<UiDevelopRecipe>,
    config: Value,
    max_edge: Option<u32>,
    save_sidecar: Option<bool>,
) -> Result<OpticalLabPreviewDto, String> {
    tokio::task::spawn_blocking(move || {
        let save = save_sidecar.unwrap_or(false);
        let ui_config = is_ui_optical(&config).then(|| config.clone());
        let core_cfg = optical_core_from_value(config)?;
        // 回给前端的配置：原样保留界面字段，补上实际生效的焦平面带宽
        let mut echoed = match &ui_config {
            Some(v) => v.clone(),
            None => serde_json::to_value(UiOpticalLabInput::from_core(&core_cfg))
                .map_err(|e| e.to_string())?,
        };
        if let Some(obj) = echoed.as_object_mut() {
            obj.insert("bokehFocusBand".into(), json!(core_cfg.focus_band));
        }
        let mut base = recipe
            .map(|r| r.to_alba_recipe(&file_path, "MasterLab 光学实验"))
            .unwrap_or_else(|| AlbaEditRecipe::new(AssetId::new(&file_path), RecipeId::new("opt")));
        if save {
            base.recipe_id = new_recipe_id("optical");
            if ui_config.is_some() {
                base.extra.insert("ui_optical_lab".into(), echoed.clone());
            }
        }
        let res = run_optical_lab_file(
            Path::new(&file_path),
            &base,
            &core_cfg,
            Some(max_edge.unwrap_or(1440).clamp(512, 3072)),
            None,
            save,
        )
        .map_err(|e| e.to_string())?;
        Ok(OpticalLabPreviewDto {
            preview_data_url: format!("data:image/jpeg;base64,{}", B64.encode(&res.preview_jpeg)),
            width: res.width,
            height: res.height,
            elapsed_ms: res.elapsed_ms,
            sidecar_saved: res.sidecar_saved,
            summary: res.summary,
            focus_band: core_cfg.focus_band,
            optical_lab: echoed,
        })
    })
    .await
    .map_err(|e| format!("光学实验线程异常：{e}"))?
}

#[derive(Debug, Clone, Serialize)]
pub struct SeriesContinuityPerFileDto {
    pub file_path: String,
    pub exposure_delta_ev: f32,
    pub temp_delta: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct SeriesContinuityDto {
    pub aligned_count: usize,
    pub delta_ev_rms: f32,
    pub delta_kelvin_rms: f32,
    pub summary: String,
    pub per_file: Vec<SeriesContinuityPerFileDto>,
    pub elapsed_ms: f64,
}

#[tauri::command]
async fn masterlab_series_continuity(
    file_paths: Vec<String>,
    reference_index: Option<usize>,
    write_sidecars: Option<bool>,
) -> Result<SeriesContinuityDto, String> {
    tokio::task::spawn_blocking(move || {
        let paths: Vec<PathBuf> = file_paths.into_iter().map(PathBuf::from).collect();
        let rep = harmonize_series_files(&paths, reference_index, write_sidecars.unwrap_or(true))
            .map_err(|e| e.to_string())?;
        let n = rep.items.len().max(1) as f32;
        let delta_ev_rms = (rep
            .items
            .iter()
            .map(|i| i.exposure_ev * i.exposure_ev)
            .sum::<f32>()
            / n)
            .sqrt();
        // ΔK ≈ Δmired × 30（以 5500K 附近 1 mired ≈ 30K 估算供可视化摘要）
        let delta_kelvin_rms = (rep
            .items
            .iter()
            .map(|i| {
                let dk = i.temperature_mired_delta * 30.0;
                dk * dk
            })
            .sum::<f32>()
            / n)
            .sqrt();
        let per_file = rep
            .items
            .into_iter()
            .map(|i| SeriesContinuityPerFileDto {
                file_path: i.path.display().to_string(),
                exposure_delta_ev: i.exposure_ev,
                temp_delta: i.temperature_mired_delta * 30.0,
            })
            .collect();
        Ok(SeriesContinuityDto {
            aligned_count: rep.total,
            delta_ev_rms,
            delta_kelvin_rms,
            summary: rep.summary,
            per_file,
            elapsed_ms: rep.elapsed_ms,
        })
    })
    .await
    .map_err(|e| format!("组图连续性对齐线程异常：{e}"))?
}

#[derive(Debug, Clone, Serialize)]
pub struct CurateStoryDto {
    pub selected_paths: Vec<String>,
    pub sequence_summary: String,
    pub narrative_arc: Vec<String>,
}

#[tauri::command]
async fn masterlab_curate_story(
    file_paths: Vec<String>,
    target_count: usize,
) -> Result<CurateStoryDto, String> {
    tokio::task::spawn_blocking(move || {
        let paths: Vec<PathBuf> = file_paths.into_iter().map(PathBuf::from).collect();
        let story = curate_story_files(&paths, target_count).map_err(|e| e.to_string())?;
        let selected_paths: Vec<String> = story.picks.iter().map(|p| p.id.clone()).collect();
        let narrative_arc: Vec<String> = story
            .picks
            .iter()
            .map(|p| format!("#{}: {:?}（{}）", p.position + 1, p.role, p.reason))
            .collect();
        let sequence_summary = format!(
            "已智能策展选出 {} 张（自动去重 {} 张连拍冗余），按「开篇大景 → 细节过渡 → 色彩高潮 → 静谧收尾」排布",
            story.picks.len(),
            story.removed_duplicates.len()
        );
        Ok(CurateStoryDto {
            selected_paths,
            sequence_summary,
            narrative_arc,
        })
    })
    .await
    .map_err(|e| format!("自动策展线程异常：{e}"))?
}

#[derive(Debug, Clone, Serialize)]
pub struct SoftProofDto {
    pub target_space: String,
    pub out_of_gamut_pct: f32,
    pub max_delta_e: f32,
    /// 超色域洋红警示叠图
    pub warning_data_url: String,
    /// 目标色域 / 纸张下的软打样效果图
    pub preview_data_url: String,
    pub summary: String,
    pub width: u32,
    pub height: u32,
    pub out_of_gamut_pixels: usize,
    pub mean_delta_e_oog: f32,
    pub black_clipped_ratio: f32,
    pub elapsed_ms: f64,
}

/// 前端 `SoftProofSpace` → 打样目标；不认识的名字直接报错。
pub fn parse_soft_proof_space(name: &str) -> Result<alba_app::SoftProofSpace, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "srgb" => Ok(alba_app::SoftProofSpace::Srgb),
        "display-p3" | "display_p3" | "p3" => Ok(alba_app::SoftProofSpace::DisplayP3),
        "adobe-rgb" | "adobe_rgb" | "adobergb" => Ok(alba_app::SoftProofSpace::AdobeRgb),
        "fine-art-paper" | "print" | "fine-art" | "paper" => {
            Ok(alba_app::SoftProofSpace::Print(Default::default()))
        }
        other => Err(format!("未知软打样目标「{other}」")),
    }
}

/// 实时软打样：以当前分支完整配方（含光学实验与 AI 程序）显影后映射到目标色域 / 纸张，
/// 给出超色域占比、最大 ΔE 与警示叠图。
#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn masterlab_soft_proof(
    file_path: String,
    recipe: Option<UiDevelopRecipe>,
    target_space: String,
    max_edge: Option<u32>,
    optical_lab: Option<Value>,
    ai_program: Option<AiProgram>,
) -> Result<SoftProofDto, String> {
    tokio::task::spawn_blocking(move || {
        let alba_recipe = recipe
            .map(|r| r.to_alba_recipe(&file_path, "软打样"))
            .unwrap_or_else(|| AlbaEditRecipe::new(AssetId::new(&file_path), RecipeId::new("sp")));
        let target = parse_soft_proof_space(&target_space)?;
        let optical = optical_lab.map(optical_core_from_value).transpose()?;
        let res = alba_app::compute_soft_proof_with_layers(
            Path::new(&file_path),
            &alba_recipe,
            optical.as_ref(),
            ai_program.as_ref(),
            target,
            max_edge.filter(|&v| v > 0).unwrap_or(1280),
        )
        .map_err(|e| e.to_string())?;
        let out_of_gamut_pct = (res.out_of_gamut_ratio * 1000.0).round() / 10.0;
        let summary = format!(
            "软打样 [{}]：超色域 {:.1}% ({} px)，最大 ΔE={:.2}（{:.0} ms）",
            target_space,
            out_of_gamut_pct,
            res.out_of_gamut_pixels,
            res.max_delta_e,
            res.elapsed_ms
        );
        Ok(SoftProofDto {
            target_space,
            out_of_gamut_pct,
            max_delta_e: res.max_delta_e,
            warning_data_url: format!(
                "data:image/jpeg;base64,{}",
                B64.encode(&res.warning_overlay_jpeg)
            ),
            preview_data_url: format!("data:image/jpeg;base64,{}", B64.encode(&res.proof_jpeg)),
            summary,
            width: res.width,
            height: res.height,
            out_of_gamut_pixels: res.out_of_gamut_pixels,
            mean_delta_e_oog: res.mean_delta_e_oog,
            black_clipped_ratio: res.black_clipped_ratio,
            elapsed_ms: res.elapsed_ms,
        })
    })
    .await
    .map_err(|e| format!("软打样线程异常：{e}"))?
}

/// 热文件夹状态：前端 `MasterLabWatchStatusDto` 字段 + 完整 `WatchStats`（分开计数与最近处理记录）。
#[derive(Debug, Clone, Serialize)]
pub struct WatchStatusDto {
    pub running: bool,
    pub input_dir: Option<String>,
    pub output_dir: Option<String>,
    pub processed_count: usize,
    pub succeeded_count: usize,
    pub failed_count: usize,
    pub skipped_count: usize,
    pub pending_count: usize,
    pub last_file: Option<String>,
    pub last_error: Option<String>,
    pub started_at: Option<String>,
    #[serde(flatten)]
    pub stats: WatchStats,
}

fn watch_status_from(running: bool, w: Option<(&RunningWatchState, WatchStats)>) -> WatchStatusDto {
    let Some((w, stats)) = w else {
        return WatchStatusDto {
            running: false,
            input_dir: None,
            output_dir: None,
            processed_count: 0,
            succeeded_count: 0,
            failed_count: 0,
            skipped_count: 0,
            pending_count: 0,
            last_file: None,
            last_error: None,
            started_at: None,
            stats: WatchStats::default(),
        };
    };
    let last_file = stats.recent_events.last().map(|e| e.file_name.clone());
    let last_error = stats
        .recent_events
        .iter()
        .rev()
        .find(|e| serde_json::to_value(e.status).ok() == Some(json!("failed")))
        .map(|e| format!("{}：{}", e.file_name, e.detail));
    WatchStatusDto {
        running,
        input_dir: Some(w.input_dir.clone()),
        output_dir: Some(w.output_dir.clone()),
        processed_count: stats.succeeded,
        succeeded_count: stats.succeeded,
        failed_count: stats.failed,
        skipped_count: stats.seen_existing_skipped + stats.skipped_own_outputs,
        pending_count: stats.pending,
        last_file,
        last_error,
        started_at: Some(w.started_at.clone()),
        stats,
    }
}

fn snapshot_watch_status(opt: &Option<RunningWatchState>) -> WatchStatusDto {
    match opt {
        Some(w) => watch_status_from(w.handle.is_running(), Some((w, w.handle.stats()))),
        None => watch_status_from(false, None),
    }
}

/// 启动热文件夹联机暗房：先校验输入 / 输出目录、工作流 JSON 与导出格式，全部合法后才停掉旧任务换新任务；
/// 任何一项不合法都直接报错，原来在跑的监控继续跑。
#[tauri::command]
fn masterlab_watch_start(
    state: State<'_, DesktopState>,
    input_dir: String,
    output_dir: String,
    flow_json: Option<String>,
    ignore_existing: Option<bool>,
) -> Result<WatchStatusDto, String> {
    watch_start_in(
        &state.watch_state,
        input_dir,
        output_dir,
        flow_json,
        ignore_existing,
    )
}

pub fn watch_start_in(
    watch_state: &Mutex<Option<RunningWatchState>>,
    input_dir: String,
    output_dir: String,
    flow_json: Option<String>,
    ignore_existing: Option<bool>,
) -> Result<WatchStatusDto, String> {
    let input = PathBuf::from(input_dir.trim());
    let output = PathBuf::from(output_dir.trim());
    if input_dir.trim().is_empty() || !input.is_dir() {
        return Err(format!("热文件夹输入目录不存在：{input_dir}"));
    }
    if output_dir.trim().is_empty() {
        return Err("请先选择成片输出目录".into());
    }
    let workflow = match flow_json.as_deref().filter(|s| !s.trim().is_empty()) {
        Some(txt) => serde_json::from_str::<AlbaWorkflow>(txt)
            .map_err(|e| format!("解析工作流 JSON 失败：{e}"))?,
        None => AlbaWorkflow::default(),
    };
    let format = workflow.export_format.as_deref().unwrap_or("jpeg");
    alba_app::validate_watch_export_format(format)
        .map_err(|e| format!("工作流导出格式「{format}」不可用：{e}"))?;
    std::fs::create_dir_all(&output).map_err(|e| format!("无法创建输出目录 {output_dir}：{e}"))?;
    let mut guard = watch_state.lock().map_err(|e| e.to_string())?;
    if let Some(prev) = guard.take() {
        let _ = prev.handle.stop();
    }
    let handle = start_watch_folder_darkroom(
        input,
        output,
        workflow,
        500,
        ignore_existing.unwrap_or(true),
    )
    .map_err(|e| e.to_string())?;
    *guard = Some(RunningWatchState {
        input_dir,
        output_dir,
        started_at: alba_sync::now(),
        handle,
    });
    Ok(snapshot_watch_status(&guard))
}

/// 停止热文件夹：返回停止前的最终计数（running=false）。
#[tauri::command]
fn masterlab_watch_stop(state: State<'_, DesktopState>) -> Result<WatchStatusDto, String> {
    let mut guard = state.watch_state.lock().map_err(|e| e.to_string())?;
    let Some(prev) = guard.take() else {
        return Ok(watch_status_from(false, None));
    };
    let final_stats = prev.handle.stats();
    let dto = watch_status_from(false, Some((&prev, final_stats)));
    let _ = prev.handle.stop();
    Ok(dto)
}

#[tauri::command]
fn masterlab_watch_status(state: State<'_, DesktopState>) -> Result<WatchStatusDto, String> {
    let guard = state.watch_state.lock().map_err(|e| e.to_string())?;
    Ok(snapshot_watch_status(&guard))
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkflowRunOutputDto {
    pub output_path: String,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub sidecar_path: Option<String>,
    pub summary: String,
    pub format: String,
    pub workflow_name: String,
}

/// 用统一工作流（`.alba-flow.json`）处理单张原片，与 CLI / 热文件夹 / MCP 同一条像素管线。
#[tauri::command]
async fn run_workflow_desktop(
    file_path: String,
    output_path: String,
    workflow: AlbaWorkflow,
    long_edge_px: Option<u32>,
    save_sidecar: Option<bool>,
) -> Result<WorkflowRunOutputDto, String> {
    tokio::task::spawn_blocking(move || {
        let input = Path::new(&file_path);
        let out = run_workflow_on_file(
            &workflow,
            input,
            Path::new(&output_path),
            long_edge_px.filter(|&v| v > 0),
            save_sidecar.unwrap_or(false),
        )
        .map_err(|e| e.to_string())?;
        let sidecar_path = out
            .sidecar_saved
            .then(|| sidecar_path_for(input).display().to_string());
        Ok(WorkflowRunOutputDto {
            summary: format!(
                "工作流「{}」出片 {}×{} {}（{:.0} ms{}）",
                out.workflow_name,
                out.width,
                out.height,
                out.format.to_uppercase(),
                out.elapsed_ms,
                if out.sidecar_saved {
                    "，配方已写入侧车"
                } else {
                    ""
                }
            ),
            output_path: out.output_path.display().to_string(),
            width: out.width,
            height: out.height,
            elapsed_ms: out.elapsed_ms,
            sidecar_path,
            format: out.format,
            workflow_name: out.workflow_name,
        })
    })
    .await
    .map_err(|e| format!("工作流执行线程异常：{e}"))?
}

/// 编译进程序的第三方声明（随包资源缺失时的兜底，内容与仓库根目录同一份）。
pub const EMBEDDED_THIRD_PARTY_NOTICES: &str = include_str!("../../../THIRD_PARTY_NOTICES.md");

/// 随安装包分发的第三方声明文件名（`tauri.conf.json` 的 `bundle.resources` 把仓库根目录那份放到资源目录下）。
const THIRD_PARTY_NOTICES_RESOURCE: &str = "THIRD_PARTY_NOTICES.md";

#[derive(Debug, Clone, Serialize)]
pub struct ThirdPartyNoticesDto {
    pub notices_markdown: String,
    /// "bundle"：读自安装包资源；"embedded"：资源缺失，用编译内嵌的同一份
    pub source: String,
}

/// 优先读资源目录里随包分发的声明，读不到时回退编译内嵌版本。
pub fn third_party_notices_from(resource_dir: Option<&Path>) -> ThirdPartyNoticesDto {
    if let Some(text) = resource_dir
        .map(|d| d.join(THIRD_PARTY_NOTICES_RESOURCE))
        .and_then(|p| std::fs::read_to_string(p).ok())
        .filter(|t| !t.trim().is_empty())
    {
        return ThirdPartyNoticesDto {
            notices_markdown: text,
            source: "bundle".into(),
        };
    }
    ThirdPartyNoticesDto {
        notices_markdown: EMBEDDED_THIRD_PARTY_NOTICES.to_owned(),
        source: "embedded".into(),
    }
}

/// 关于页「第三方声明」：液态玻璃等移植组件的上游版权与许可原文。
#[tauri::command]
fn get_third_party_notices(app: tauri::AppHandle) -> ThirdPartyNoticesDto {
    third_party_notices_from(app.path().resource_dir().ok().as_deref())
}

/// 全部桌面命令的唯一清单：同一份列表既生成 `invoke_handler`，也生成 `REGISTERED_COMMANDS` 供契约测试核对前端。
macro_rules! alba_desktop_commands {
    ($m:ident) => {
        $m![
            validate_shared_wgsl,
            get_system_probe,
            prepare_feedback_bundle,
            pick_raw_folder,
            pick_raw_files,
            pick_media_files,
            pick_reference_image,
            pick_export_folder,
            pick_preset_folder,
            open_raw_paths,
            reveal_in_explorer,
            scan_raw_folder,
            load_asset_preview,
            load_darkroom_base,
            list_recent_folders,
            develop_raw_preview,
            save_sidecar_recipe,
            export_single_photo,
            compute_merge_hdr,
            compute_stitch_panorama,
            compute_stack_denoise,
            compute_hypercompose,
            run_ai_program_preview,
            run_hetero_batch_desktop,
            import_presets_folder,
            probe_llm_gateway,
            detect_local_executors,
            list_executor_models,
            run_codex_image_generate,
            run_ai_darkroom_edit,
            enqueue_ai_batch_job,
            cancel_ai_batch_job,
            list_ai_batch_jobs,
            resume_ai_batch_job,
            sync_get_status,
            sync_start_server,
            sync_stop_server,
            sync_create_pairing_code,
            sync_revoke_device,
            sync_set_device_scopes,
            sync_list_inspirations,
            sync_take_pending_inspiration,
            sync_list_pending_inspirations,
            sync_ack_pending_inspiration,
            sync_list_pending_reviews,
            sync_ack_pending_review,
            masterlab_reverse_grade,
            masterlab_optical_preview,
            masterlab_series_continuity,
            masterlab_curate_story,
            masterlab_soft_proof,
            masterlab_watch_start,
            masterlab_watch_stop,
            masterlab_watch_status,
            run_workflow_desktop,
            get_third_party_notices
        ]
    };
}

macro_rules! command_names {
    ($($c:ident),* $(,)?) => {
        &[$(stringify!($c)),*]
    };
}

/// 已注册的全部桌面命令名。
pub const REGISTERED_COMMANDS: &[&str] = alba_desktop_commands!(command_names);

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(DesktopState::load())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .setup(|app| {
            if let Some(w) = app.get_webview_window("main") {
                restore_window_frame(&w);
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if matches!(event, WindowEvent::CloseRequested { .. }) {
                save_window_frame(window);
                let state = window.state::<DesktopState>();
                if let Ok(mut guard) = state.sync_state.lock() {
                    let prev = std::mem::replace(&mut *guard, SyncLifecycle::Stopped);
                    if let SyncLifecycle::Running(mut handle) = prev
                        && let Some(tx) = handle.shutdown_tx.take()
                    {
                        let _ = tx.send(());
                    }
                }
                if let Ok(mut wguard) = state.watch_state.lock()
                    && let Some(running) = wguard.take()
                {
                    let _ = running.handle.stop();
                }
            }
        })
        .invoke_handler(alba_desktop_commands!(generate_handler))
        .run(tauri::generate_context!())
        .expect("启动 Alba Tauri v2 壳失败");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_layout_is_448_bytes_and_16_aligned() {
        assert_eq!(std::mem::size_of::<DevelopUniforms>(), 448);
        assert_eq!(std::mem::size_of::<DevelopUniforms>() % 16, 0);
    }

    #[test]
    fn shared_wgsl_validates_and_translates_to_dx12_hlsl() {
        let report = validate_wgsl_and_dx12(SHARED_DEVELOP_WGSL);
        assert!(
            report.valid,
            "共享 WGSL 校验或 DX12 HLSL 翻译失败: {:?}",
            report.error
        );
        assert!(report.hlsl_sm51_ok);
        assert!(report.hlsl_bytes > 1000);
        assert!(report.entry_points.iter().any(|e| e.contains("vs_main")));
        assert!(report.entry_points.iter().any(|e| e.contains("fs_main")));
    }

    #[test]
    fn cpu_oracle_oklab_roundtrip_and_agx_monotonic() {
        let sample = [0.42_f32, 0.25, 0.14];
        let lab = cpu_oracle::linear_srgb_to_oklab(sample);
        let back = cpu_oracle::oklab_to_linear_srgb(lab);
        for i in 0..3 {
            assert!(
                (sample[i] - back[i]).abs() < 1e-5,
                "OkLab 往返误差超标: {} vs {}",
                sample[i],
                back[i]
            );
        }

        let low = cpu_oracle::agx_tonemap([0.18, 0.18, 0.18]);
        let high = cpu_oracle::agx_tonemap([2.0, 2.0, 2.0]);
        assert!(low[0] > 0.05 && low[0] < 0.5);
        assert!(high[0] > low[0] && high[0] <= 1.0);
    }

    #[test]
    fn ui_recipe_roundtrips_through_alba_global_params() {
        let ui = UiDevelopRecipe {
            exposure_ev: 0.75,
            contrast: 22.0,
            highlights: -48.0,
            shadows: 36.0,
            whites: 10.0,
            blacks: -8.0,
            temp_offset: 10.0,
            tint_offset: -4.0,
            vibrance: 18.0,
            saturation: 6.0,
            tone_mapper: "sigmoid".into(),
            lut_id: "alpine-dawn".into(),
            lut_strength: 45.0,
            tone_curve: None,
            hsl: None,
            color_grading: None,
            detail: None,
            effects: None,
            geometry: None,
            masks: None,
            spots: None,
        };
        let alba = ui.to_alba_recipe("asset-1", "测试分支");
        assert!((alba.global.exposure_ev - 0.75).abs() < 1e-5);
        assert_eq!(alba.global.tone_mapper, ToneMapper::Sigmoid);
        let back = UiDevelopRecipe::from_global(&alba.global, &ui);
        assert!((back.exposure_ev - 0.75).abs() < 1e-2);
        assert_eq!(back.contrast, 22.0);
        assert_eq!(back.tone_mapper, "sigmoid");
        assert_eq!(back.lut_id, "alpine-dawn");
    }

    fn blank_ui() -> UiDevelopRecipe {
        UiDevelopRecipe {
            exposure_ev: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            temp_offset: 0.0,
            tint_offset: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            tone_mapper: "agx".into(),
            lut_id: "none".into(),
            lut_strength: 0.0,
            tone_curve: None,
            hsl: None,
            color_grading: None,
            detail: None,
            effects: None,
            geometry: None,
            masks: None,
            spots: None,
        }
    }

    /// 测试临时目录一律用 `tempfile`：系统临时目录下随机命名，测试结束随守卫自动删除。
    fn temp_dir(tag: &str) -> tempfile::TempDir {
        tempfile::Builder::new()
            .prefix(&format!("alba-desktop-{tag}-"))
            .tempdir()
            .unwrap()
    }

    /// 真片样本：优先 `ALBA_TEST_NEF`，其次本机验收样片；都没有返回 `None`（测试跳过）。
    /// 只读取，用到写入的测试先复制进临时目录。
    fn sample_nef() -> Option<PathBuf> {
        std::env::var_os("ALBA_TEST_NEF")
            .map(PathBuf::from)
            .or_else(|| {
                Some(
                    Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("../../../scratch/alba_acceptance_run/raw_local/DSC_1583.NEF"),
                )
            })
            .filter(|p| p.is_file())
    }

    fn ai_masks_ui() -> UiDevelopRecipe {
        let mut ui = blank_ui();
        ui.masks = Some(vec![
            json!({"id": "m-sky", "name": "天空压暗", "kind": "ai_sky", "enabled": true, "invert": false,
                   "opacity": 80.0, "feather": 30.0, "adjustments": {"exposureEv": -0.6}}),
            json!({"id": "m-subj", "name": "主体提亮", "kind": "ai_subject", "enabled": false, "invert": true,
                   "opacity": 100.0, "cx": 0.4, "cy": 0.55, "rx": 0.2, "ry": 0.3, "feather": 20.0,
                   "adjustments": {"exposureEv": 0.4, "clarity": 12.0}}),
        ]);
        ui
    }

    #[test]
    fn ai_sky_and_ai_subject_masks_map_to_other_shapes_and_back() {
        let ui = ai_masks_ui();
        let alba = ui.to_alba_recipe("asset", "AI 蒙版");
        assert_eq!(alba.filters.len(), 2, "关闭的蒙版也要保留");
        match &alba.filters[0].shape {
            FilterShape::Other(v) => {
                assert_eq!(v["kind"], "ai_sky");
                assert!((v["feather"].as_f64().unwrap() - 0.3).abs() < 1e-6);
            }
            other => panic!("ai_sky 落入了 {other:?}"),
        }
        match &alba.filters[1].shape {
            FilterShape::Other(v) => {
                assert_eq!(v["kind"], "ai_subject");
                assert!((v["center"][0].as_f64().unwrap() - 0.4).abs() < 1e-6);
                assert!((v["radius"][1].as_f64().unwrap() - 0.3).abs() < 1e-6);
            }
            other => panic!("ai_subject 落入了 {other:?}"),
        }
        assert!(!alba.filters[1].enabled);
        assert_eq!(alba.filters[1].extra.get("invert"), Some(&json!(true)));

        let back = UiDevelopRecipe::from_alba_recipe(&alba);
        let masks = back.masks.unwrap();
        assert_eq!(masks.len(), 2);
        assert_eq!(masks[0]["kind"], "ai_sky");
        assert_eq!(masks[0]["name"], "天空压暗");
        assert!((masks[0]["opacity"].as_f64().unwrap() - 80.0).abs() < 1e-3);
        assert!((masks[0]["feather"].as_f64().unwrap() - 30.0).abs() < 1e-3);
        assert_eq!(masks[1]["kind"], "ai_subject");
        assert_eq!(masks[1]["enabled"], false);
        assert_eq!(masks[1]["invert"], true);
        assert!((masks[1]["adjustments"]["clarity"].as_f64().unwrap() - 12.0).abs() < 1e-3);
    }

    #[test]
    fn full_ui_recipe_roundtrips_through_core_recipe() {
        let mut ui = blank_ui();
        ui.exposure_ev = 0.65;
        ui.temp_offset = 12.0;
        ui.tint_offset = -6.0;
        ui.tone_mapper = "filmic".into();
        ui.lut_id = "alpine-dawn".into();
        ui.lut_strength = 40.0;
        ui.tone_curve = Some(json!({"rgb": [{"x":0,"y":0},{"x":0.5,"y":0.58},{"x":1,"y":1}]}));
        ui.hsl = Some(json!({"blue": {"hue": -20.0, "sat": -15.0, "lum": -10.0}}));
        ui.color_grading = Some(
            json!({"shadows": {"hue": 210.0, "sat": 18.0, "lum": -4.0}, "balance": -10.0, "blending": 60.0}),
        );
        ui.detail =
            Some(json!({"clarity": 14.0, "texture": 8.0, "dehaze": 5.0, "sharpening": 40.0}));
        ui.effects = Some(json!({"vignetteAmount": -18.0, "grainAmount": 12.0}));
        ui.geometry = Some(
            json!({"crop": {"x": 0.1, "y": 0.05, "w": 0.8, "h": 0.9}, "aspectRatio": "4:5",
                                  "straightenDeg": 1.5, "perspectiveV": 10.0, "flipH": true}),
        );
        ui.spots = Some(vec![
            json!({"id": "s1", "mode": "clone", "x": 0.3, "y": 0.4, "srcX": 0.35, "srcY": 0.45,
                                    "radius": 0.02, "feather": 40.0, "opacity": 90.0}),
        ]);
        let back = UiDevelopRecipe::from_alba_recipe(&ui.to_alba_recipe("a", "b"));
        assert!((back.exposure_ev - 0.65).abs() < 1e-5);
        assert!((back.temp_offset - 12.0).abs() < 1e-3);
        assert!((back.tint_offset + 6.0).abs() < 1e-3);
        assert_eq!(back.tone_mapper, "filmic");
        assert_eq!(back.lut_id, "alpine-dawn");
        assert!((back.lut_strength - 40.0).abs() < 1e-3);
        let tc = back.tone_curve.unwrap();
        assert!((tc["rgb"][1]["y"].as_f64().unwrap() - 0.58).abs() < 1e-6);
        assert_eq!(
            tc["red"].as_array().unwrap().len(),
            2,
            "未编辑的通道回到对角线"
        );
        let hsl = back.hsl.unwrap();
        assert!((hsl["blue"]["hue"].as_f64().unwrap() + 20.0).abs() < 1e-3);
        let cg = back.color_grading.unwrap();
        assert!((cg["shadows"]["hue"].as_f64().unwrap() - 210.0).abs() < 1e-3);
        assert!((cg["blending"].as_f64().unwrap() - 60.0).abs() < 1e-3);
        let d = back.detail.unwrap();
        assert!((d["clarity"].as_f64().unwrap() - 14.0).abs() < 1e-3);
        assert!((d["sharpening"].as_f64().unwrap() - 40.0).abs() < 1e-3);
        let geo = back.geometry.unwrap();
        assert!((geo["crop"]["w"].as_f64().unwrap() - 0.8).abs() < 1e-5);
        assert!((geo["straightenDeg"].as_f64().unwrap() - 1.5).abs() < 1e-5);
        assert_eq!(geo["aspectRatio"], "4:5");
        assert_eq!(geo["flipH"], true);
        let spots = back.spots.unwrap();
        assert_eq!(spots[0]["mode"], "clone");
        assert!((spots[0]["srcX"].as_f64().unwrap() - 0.35).abs() < 1e-5);
    }

    fn ui_optical() -> Value {
        json!({
            "enabled": true, "filmStock": "cinestill-800t",
            "hdR": {"toe": 30.0, "contrast": 1.2, "shoulder": 35.0},
            "hdG": {"toe": 20.0, "contrast": 1.0, "shoulder": 70.0},
            "hdB": {"toe": 10.0, "contrast": 0.8, "shoulder": 35.0},
            "dirInhibition": 40.0, "bokehEnabled": true, "bokehShape": "polygon", "bokehFStop": 2.0,
            "bokehFocusX": 0.3, "bokehFocusY": 0.7, "bokehFocusDepth": 0.2, "bokehFocusBand": 0.15,
            "anamorphicEnabled": true, "anamorphicTint": "amber", "anamorphicStrength": 50.0,
            "anamorphicThreshold": 0.8
        })
    }

    #[test]
    fn optical_lab_maps_every_channel_and_focus_field() {
        let core = optical_core_from_value(ui_optical()).unwrap();
        assert!(core.film_enabled && core.bokeh_enabled && core.flare_enabled);
        assert_eq!(core.film_preset, "cinestill800t");
        assert!((core.layer_tone[0].toe - 1.5).abs() < 1e-5);
        assert!((core.layer_tone[0].gamma - 1.2).abs() < 1e-5);
        assert!((core.layer_tone[1].shoulder - 2.0).abs() < 1e-5);
        assert!((core.layer_tone[2].gamma - 0.8).abs() < 1e-5);
        assert!((core.dir_matrix_strength - 0.4).abs() < 1e-5);
        assert_eq!(core.focus_point_xy, Some([0.3, 0.7]));
        assert!((core.focus_depth - 0.2).abs() < 1e-5);
        assert!((core.focus_band - 0.15).abs() < 1e-5);
        assert_eq!(core.flare_tint, "warm_amber");

        // `enabled` 只管胶片层：关掉胶片后单开散景 / 单开炫光照常渲染
        let mut bokeh_only = ui_optical();
        bokeh_only["enabled"] = json!(false);
        bokeh_only["anamorphicEnabled"] = json!(false);
        let c = optical_core_from_value(bokeh_only).unwrap();
        assert!(!c.film_enabled && !c.halation_enabled && !c.dir_enabled);
        assert!(c.bokeh_enabled && !c.flare_enabled && !c.is_empty());
        let mut flare_only = ui_optical();
        flare_only["enabled"] = json!(false);
        flare_only["bokehEnabled"] = json!(false);
        let c = optical_core_from_value(flare_only).unwrap();
        assert!(!c.film_enabled && !c.bokeh_enabled && c.flare_enabled);
        let mut all_off = ui_optical();
        for k in ["enabled", "bokehEnabled", "anamorphicEnabled"] {
            all_off[k] = json!(false);
        }
        assert!(optical_core_from_value(all_off).unwrap().is_empty());
        // 只带散景开关的极简对象也按前端格式解析
        let c = optical_core_from_value(json!({"enabled": false, "bokehEnabled": true})).unwrap();
        assert!(c.bokeh_enabled && !c.film_enabled);
        // 核心格式 → 前端：单开散景回来仍是「胶片关、散景开」
        let back = UiOpticalLabInput::from_core(&c);
        assert!(!back.enabled && back.bokeh_enabled);

        let ui_back = UiOpticalLabInput::from_core(&core);
        assert!((ui_back.hd_r.toe - 30.0).abs() < 1e-3);
        assert!((ui_back.hd_g.shoulder - 70.0).abs() < 1e-3);
        assert!((ui_back.bokeh_focus_x - 0.3).abs() < 1e-5);
        assert_eq!(ui_back.anamorphic_tint, "amber");
    }

    #[test]
    fn optical_lab_and_ai_program_and_storyboard_go_into_recipe_extra() {
        let ai_program: AiProgram = serde_json::from_value(
            json!({"optics": {"bloom": {"threshold": 0.8, "sigma_px": 6.0, "amount": 0.3}}}),
        )
        .unwrap();
        let extras = BranchExtras {
            optical_lab: Some(ui_optical()),
            ai_program: Some(ai_program),
            storyboard_steps: Some(vec![
                json!({"id": "st1", "label": "压暗天空", "delta": {"exposureEv": -0.3}}),
            ]),
            ..BranchExtras::default()
        };
        let r = blank_ui().to_alba_recipe_with("a", "b", &extras).unwrap();
        let core: OpticalLabConfig =
            serde_json::from_value(r.extra["optical_lab"].clone()).unwrap();
        assert_eq!(core.film_preset, "cinestill800t");
        assert!(r.extra["ai_program"]["optics"]["bloom"].is_object());
        assert_eq!(r.extra["storyboard_steps"][0]["id"], "st1");
        assert_eq!(r.extra["ui_optical_lab"]["filmStock"], "cinestill-800t");
    }

    #[test]
    fn r8_native_400_step_save_cannot_overwrite_three_steps_in_five_rounds() {
        native_400_step_race(false);
    }

    #[test]
    fn r9_native_cross_session_400_steps_lose_to_three_in_five_rounds() {
        native_400_step_race(true);
    }

    fn native_400_step_race(cross_session: bool) {
        let dir = temp_dir("native-race");
        let history = |count, ev| {
            // 与页面恢复出的完整快照一致，包含曲线、HSL、分级、细节和几何参数。
            let mut ui = neutral_ui_recipe();
            ui.masks = ai_masks_ui().masks;
            ui.exposure_ev = 2.;
            let mut steps = Vec::new();
            for i in 1..=count {
                let base = ui.clone();
                ui.exposure_ev = if i == count {
                    ev
                } else if i % 2 == 1 {
                    2.05
                } else {
                    0.
                };
                steps.push(json!({
                    "id": format!("step-{i}"), "label": "曝光", "reason": "调整明暗",
                    "enabled": true, "strength": 100, "delta": {"exposureEv": ui.exposure_ev},
                    "baseSnapshot": base, "snapshot": ui,
                }));
            }
            (
                ui,
                BranchExtras {
                    storyboard_steps: Some(steps),
                    storyboard_index: Some(count),
                    ..BranchExtras::default()
                },
            )
        };
        // 两份历史都在发令前准备好，竞态只发生在真正的公开保存入口里。
        let (old, long) = history(400, 0.);
        let (new, short) = history(3, 0.5);
        let mut stale_hits = 0usize;
        for round in 1..=5 {
            let raw = dir.path().join(format!("round-{round}.NEF"));
            std::fs::write(&raw, b"native").unwrap();
            let asset = canonical_asset_id_cached(&raw).unwrap();
            let save = |ui, extras, session: &str| {
                if cross_session {
                    let guard = alba_app::SidecarWriteGuard {
                        session_id: session.into(),
                        write_seq: 1,
                        ..Default::default()
                    };
                    save_branch_to_sidecar_with_guard(
                        &raw,
                        asset.as_str(),
                        Some("edit"),
                        None,
                        "曝光",
                        ui,
                        extras,
                        Some(&guard),
                    )
                    .unwrap()
                    .1
                } else {
                    save_branch_to_sidecar(
                        &raw,
                        asset.as_str(),
                        Some("edit"),
                        None,
                        "曝光",
                        ui,
                        extras,
                    )
                    .unwrap()
                    .stale_ignored
                }
            };
            let (a, b) = std::thread::scope(|scope| {
                // B 在当前线程接令，用短自旋精确拉开 2 ms 入口差，避免 Windows 15.6 ms 时钟粒度睡过头。
                let (start, ready) = std::sync::mpsc::sync_channel(0);
                let (old, long) = (&old, &long);
                let a = scope.spawn(move || {
                    start.send(()).unwrap();
                    save(old, long, "alba-ui-A")
                });
                ready.recv().unwrap();
                let target = Instant::now() + std::time::Duration::from_millis(2);
                while Instant::now() < target {
                    std::thread::yield_now();
                }
                let b = save(&new, &short, "alba-ui-B");
                (a.join().unwrap(), b)
            });
            assert!(!b, "round={round} B 不应判旧：stale A={a} B={b}");
            if a {
                stale_hits += 1;
            }
            let head = alba_app::read_sidecar_head_recipe(&raw).unwrap();
            assert_eq!(head.global.exposure_ev, 0.5);
            assert_eq!(head.extra["storyboard_index"], 3);
            assert_eq!(
                head.extra["storyboard_steps"].as_array().unwrap(),
                short.storyboard_steps.as_ref().unwrap()
            );
            eprintln!("第 {round} 轮：A 迟到被忽略={}，磁盘 +0.50 EV、3 步", a);
        }
        assert!(
            stale_hits >= 3,
            "5 轮并发中至少应触发 3 次逆序拦截，实际={stale_hits}"
        );
    }

    #[tokio::test]
    async fn r9_reload_rejects_old_base_and_reopens_at_sequence_one() {
        let dir = temp_dir("r9-reload");
        let raw = dir.path().join("photo.NEF");
        std::fs::write(&raw, b"r9 reload").unwrap();
        let save = |client: &str, base, ev| {
            let mut ui = blank_ui();
            ui.exposure_ev = ev;
            save_sidecar_recipe(
                raw.display().to_string(),
                "x".into(),
                Some("edit".into()),
                None,
                "曝光".into(),
                ui,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(client.into()),
                Some(1),
                Some(base),
            )
        };
        let b = save("B", 0, 0.5).await.unwrap();
        assert!(!b.stale_ignored);
        assert_eq!(b.branch_revision, 1);
        let bytes = std::fs::read(&b.sidecar_path).unwrap();
        let a = save("A", 0, 0.).await.unwrap();
        assert!(a.stale_ignored);
        assert_eq!(a.branch_revision, 1);
        assert_eq!(std::fs::read(&b.sidecar_path).unwrap(), bytes);
        let file = read_sidecar_file(&raw).unwrap().unwrap();
        let (branches, _, _, _) = restore_from_sidecar(&file);
        assert_eq!(branches[0].branch_revision, 1);
        assert_eq!(branches[0].recipe.exposure_ev, 0.5);
        let c = save("C", branches[0].branch_revision, 1.).await.unwrap();
        assert!(!c.stale_ignored);
        assert_eq!(c.branch_revision, 2);
        let file = read_sidecar_file(&raw).unwrap().unwrap();
        assert_eq!(restore_from_sidecar(&file).0[0].branch_revision, 2);
    }

    #[tokio::test]
    async fn r8_ui_reordered_save_returns_its_branch_without_moving_head() {
        let dir = temp_dir("r8-ui");
        let raw = dir.path().join("photo.NEF");
        std::fs::write(&raw, b"r8 ui").unwrap();
        let save = |branch: &str, seq, ev| {
            let mut ui = blank_ui();
            ui.exposure_ev = ev;
            save_sidecar_recipe(
                raw.display().to_string(),
                "x".into(),
                Some(branch.into()),
                None,
                "曝光".into(),
                ui,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some("browser".into()),
                Some(seq),
                None,
            )
        };
        assert!(!save("first", 2, 0.5).await.unwrap().stale_ignored);
        assert!(!save("other", 3, -1.).await.unwrap().stale_ignored);
        let before = std::fs::read(sidecar_path_for(&raw)).unwrap();
        let late = save("first", 1, 0.).await.unwrap();
        assert!(late.stale_ignored);
        assert_eq!(late.recipe_id, "first");
        assert_eq!(std::fs::read(late.sidecar_path).unwrap(), before);
        assert_eq!(
            alba_app::read_sidecar_head_recipe(&raw)
                .unwrap()
                .recipe_id
                .as_str(),
            "other"
        );
    }

    #[test]
    fn r8_concurrent_branches_accept_the_same_session_and_sequence_independently() {
        let dir = temp_dir("r8-branches");
        let raw = dir.path().join("photo.NEF");
        std::fs::write(&raw, b"r8 branches").unwrap();
        let start = std::sync::Barrier::new(2);
        let guard = alba_app::SidecarWriteGuard {
            session_id: "browser".into(),
            write_seq: 1,
            ..Default::default()
        };
        let save = |branch: &str, ev| {
            let mut ui = blank_ui();
            ui.exposure_ev = ev;
            start.wait();
            let result = save_branch_to_sidecar_with_guard(
                &raw,
                "x",
                Some(branch),
                None,
                branch,
                &ui,
                &BranchExtras::default(),
                Some(&guard),
            )
            .unwrap();
            assert_eq!(result, (branch.to_owned(), false));
        };
        std::thread::scope(|scope| {
            scope.spawn(|| save("warm", 0.5));
            scope.spawn(|| save("cool", -1.));
        });
        let file = read_sidecar_file(&raw).unwrap().unwrap();
        let values: HashMap<_, _> = file
            .recipes
            .iter()
            .map(|r| (r.recipe_id.as_str(), r.global.exposure_ev))
            .collect();
        assert_eq!(values, HashMap::from([("warm", 0.5), ("cool", -1.)]));
    }

    #[test]
    fn sidecar_branches_restore_with_parent_extras_rating_and_flag() {
        let dir_guard = temp_dir("sidecar");
        let dir = dir_guard.path().to_path_buf();
        let raw = dir.join("DSC_0001.NEF");
        std::fs::write(&raw, b"fake raw bytes for hashing").unwrap();
        let ai_program: AiProgram = serde_json::from_value(json!({"sculpt": {"gains": [1.0, 1.1, 1.2, 1.0, 1.0], "tones": [0.0, 0.0, 0.0], "edge_sigma": 2.0}})).unwrap();

        let root = save_branch_to_sidecar(
            &raw,
            "x",
            Some("br-root"),
            None,
            "原片中性",
            &blank_ui(),
            &BranchExtras::default(),
        )
        .unwrap();
        assert_eq!(root.recipe_id, "br-root");
        let mut warm = ai_masks_ui();
        warm.exposure_ev = 0.4;
        let extras = BranchExtras {
            optical_lab: Some(ui_optical()),
            ai_program: Some(ai_program),
            storyboard_steps: Some(vec![json!({"id": "st1", "label": "提亮主体"})]),
            ..BranchExtras::default()
        };
        let child = save_branch_to_sidecar(
            &raw,
            "x",
            Some("br-warm"),
            Some("br-root"),
            "暖调",
            &warm,
            &extras,
        )
        .unwrap();
        assert_eq!(child.recipe_id, "br-warm");
        // 同一分支再保存：原地更新，不另起一版
        warm.exposure_ev = 0.5;
        save_branch_to_sidecar(
            &raw,
            "x",
            Some("br-warm"),
            Some("br-root"),
            "暖调",
            &warm,
            &extras,
        )
        .unwrap();
        // 占位编号签发新编号，绝不复用固定 ui_active
        let fresh = save_branch_to_sidecar(
            &raw,
            "x",
            Some("ui_active"),
            Some("br-warm"),
            "新分支",
            &blank_ui(),
            &BranchExtras::default(),
        )
        .unwrap();
        assert!(fresh.recipe_id.starts_with("ui_") && fresh.recipe_id != "ui_active");

        alba_app::write_sidecar_rating_flag(&raw, Some(4), Some(1)).unwrap();

        let asset = build_scanned_asset(&raw, false, None).unwrap();
        assert_eq!(
            asset.asset_id,
            canonical_asset_id_cached(&raw).unwrap().to_string()
        );
        let branches = asset.saved_branches.unwrap();
        assert_eq!(branches.len(), 3);
        let warm_b = branches.iter().find(|b| b.id == "br-warm").unwrap();
        assert_eq!(warm_b.parent_id.as_deref(), Some("br-root"));
        assert_eq!(warm_b.label, "暖调");
        assert_eq!(warm_b.author, "human");
        assert!((warm_b.recipe.exposure_ev - 0.5).abs() < 1e-5);
        assert_eq!(warm_b.recipe.masks.as_ref().unwrap()[0]["kind"], "ai_sky");
        assert_eq!(
            warm_b.optical_lab.as_ref().unwrap()["filmStock"],
            "cinestill-800t"
        );
        assert!(warm_b.ai_program.as_ref().unwrap()["sculpt"].is_object());
        assert_eq!(warm_b.storyboard_steps.as_ref().unwrap()[0]["id"], "st1");
        assert!(!warm_b.created_at.is_empty());
        assert_eq!(
            asset.saved_active_branch_id.as_deref(),
            Some(fresh.recipe_id.as_str())
        );
        assert_eq!(asset.saved_rating, Some(4));
        assert_eq!(asset.saved_flag.as_deref(), Some("pick"));
    }

    #[test]
    fn recent_folders_persist_dedupe_filter_and_cap_at_12() {
        let root_guard = temp_dir("recent");
        let root = root_guard.path().to_path_buf();
        let store = root.join("Alba").join("recent_folders.json");
        let dirs: Vec<PathBuf> = (0..14)
            .map(|i| {
                let d = root.join(format!("shoot-{i:02}"));
                std::fs::create_dir_all(&d).unwrap();
                d
            })
            .collect();
        for d in &dirs {
            push_recent_folders(&store, std::slice::from_ref(d)).unwrap();
        }
        let list = push_recent_folders(&store, std::slice::from_ref(&dirs[3])).unwrap();
        assert_eq!(list.len(), 12);
        assert_eq!(list[0], dirs[3].to_string_lossy());
        assert_eq!(
            list.iter()
                .filter(|f| **f == dirs[3].to_string_lossy())
                .count(),
            1
        );
        std::fs::remove_dir_all(&dirs[13]).unwrap();
        let reread = read_recent_folders(&store);
        assert!(!reread.contains(&dirs[13].to_string_lossy().into_owned()));
        assert_eq!(reread[0], dirs[3].to_string_lossy());
    }

    #[test]
    fn updater_reports_placeholder_key_honestly() {
        let (ok, endpoint, note) = updater_status_from_conf(TAURI_CONF_JSON);
        assert!(!ok, "占位公钥不得宣称已配置");
        assert!(endpoint.starts_with("https://"));
        assert!(note.unwrap().contains("占位"));

        let key_bytes = [7u8; 42];
        let real = B64.encode(format!(
            "untrusted comment: minisign public key: 0123456789ABCDEF\n{}\n",
            B64.encode(key_bytes)
        ));
        let conf = json!({"plugins": {"updater": {"active": true, "pubkey": real,
            "endpoints": ["https://example.com/latest.json"]}}})
        .to_string();
        let (ok, _, note) = updater_status_from_conf(&conf);
        assert!(ok, "{note:?}");
        let probe = get_system_probe();
        assert_eq!(probe.version, "0.1.0");
        assert!(!probe.updater_configured);
    }

    /// 从前端源码里抽出全部 Tauri 命令名：`tauriInvoke(` / `safeOptionalInvoke<T>(` / `invoke<T>(` 后的第一个字符串字面量。
    fn invoked_commands(src: &str) -> Vec<String> {
        let mut out = Vec::new();
        for (idx, _) in src.match_indices("nvoke") {
            let rest = &src[idx + "nvoke".len()..];
            let rest = match rest.strip_prefix('<') {
                Some(r) => {
                    // 跳过泛型参数（可能嵌套 <…>）
                    let mut depth = 1;
                    let mut end = None;
                    for (i, c) in r.char_indices() {
                        match c {
                            '<' => depth += 1,
                            '>' => {
                                depth -= 1;
                                if depth == 0 {
                                    end = Some(i);
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                    match end {
                        Some(e) => &r[e + 1..],
                        None => continue,
                    }
                }
                None => rest,
            };
            let Some(after) = rest.strip_prefix('(') else {
                continue;
            };
            let after = after.trim_start();
            if let Some(stripped) = after.strip_prefix('"')
                && let Some(end) = stripped.find('"')
            {
                let name = &stripped[..end];
                if !name.is_empty() && name.chars().all(|c| c.is_ascii_lowercase() || c == '_') {
                    out.push(name.to_owned());
                }
            }
        }
        out
    }

    fn collect_ui_sources(dir: &Path, out: &mut Vec<(PathBuf, String)>) {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_ui_sources(&p, out);
            } else if p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e == "ts" || e == "tsx")
            {
                out.push((p.clone(), std::fs::read_to_string(&p).unwrap()));
            }
        }
    }

    #[test]
    fn resolve_ui_llm_slot_keeps_executor_models_separate_from_gateway() {
        let mut old = serde_json::to_value(test_job(Path::new("."), "old").config).unwrap();
        old.as_object_mut().unwrap().remove("executorModel");
        let mut cfg: UiLlmCollaboratorConfig = serde_json::from_value(old).unwrap();
        cfg.active_source_tab = "local_executor".into();
        cfg.selected_gateway_model = "gateway/other".into();
        for (aliases, expected, default) in [
            (
                &["codex", "codex_cli"][..],
                ExecutorKind::CodexCli,
                "gpt-6.3-astra",
            ),
            (
                &["claude", "claude_code_cli"],
                ExecutorKind::ClaudeCodeCli,
                "claude-opus-5-5",
            ),
            (
                &["antigravity", "antigravity_cli", "agy"],
                ExecutorKind::AntigravityCli,
                "gemini-4-neon",
            ),
            (&["pi", "pi_cli"], ExecutorKind::PiCli, "pi-acp-bridge"),
        ] {
            for alias in aliases {
                cfg.executor_kind = (*alias).into();
                let slot = resolve_ui_llm_slot(&cfg);
                assert_eq!(slot.model_id, default);
                assert!(
                    matches!(slot.source, ProviderSource::LocalExecutor { executor, .. } if executor == expected)
                );
            }
        }
        cfg.executor_model = " codex/gpt-6.2-sol ".into();
        assert_eq!(resolve_ui_llm_slot(&cfg).model_id, "codex/gpt-6.2-sol");
        cfg.executor_kind = "codex".into();
        assert_eq!(resolve_ui_llm_slot(&cfg).model_id, "gpt-6.2-sol");
        cfg.active_source_tab = "local_gateway".into();
        assert_eq!(resolve_ui_llm_slot(&cfg).model_id, "gateway/other");
    }

    #[tokio::test]
    async fn list_executor_models_reads_local_codex_gpt_models() {
        if alba_llm::find_executor_binary(&ExecutorKind::CodexCli).is_none() {
            eprintln!("本机未安装 Codex，跳过本机模型目录实测");
            return;
        }
        let models = list_executor_models("codex".into()).await.unwrap();
        eprintln!(
            "Codex 模型：{:?}",
            models.iter().map(|m| &m.id).collect::<Vec<_>>()
        );
        assert!(
            models
                .iter()
                .any(|m| m.id.starts_with("gpt-") && m.supports_image_generation)
        );
        for (i, m) in models.iter().enumerate() {
            assert_eq!(m.is_default, i == 0);
            assert!(!m.display_name.is_empty());
        }
    }

    #[test]
    fn codex_image_request_maps_bridge_fields_and_validates_before_generation() {
        let dir = temp_dir("codex-request");
        let path = dir.path().join("reference.NEF");
        let mut ui = blank_ui();
        ui.exposure_ev = 0.5;
        let request =
            |prompt: &str| {
                serde_json::from_value::<CodexImageGenRequestDto>(json!({
            "filePath": path, "recipe": ui, "prompt": prompt, "model": "gpt-6.3-astra",
            "thinking": "high", "aspectRatio": "3:2", "pinNotes": ["提亮天空"],
            "superFuseWithOriginal": true, "fusionDetailStrength": 0.6, "outputDir": dir.path()
        })).unwrap().into_request()
            };
        assert!(request("  ").unwrap_err().contains("提示词"));
        assert!(request("提亮").unwrap_err().contains("reference.NEF"));
        std::fs::write(&path, b"reference").unwrap();
        let req = request(" 提亮 ").unwrap();
        assert_eq!(req.source_path.as_deref(), Some(path.as_path()));
        assert_eq!(req.recipe.unwrap().global.exposure_ev, 0.5);
        assert_eq!(req.prompt, "提亮");
        assert_eq!(req.model.as_deref(), Some("gpt-6.3-astra"));
        assert_eq!(req.thinking, ThinkingLevel::High);
        assert_eq!(req.aspect_ratio.as_deref(), Some("3:2"));
        assert_eq!(req.pin_notes, ["提亮天空"]);
        assert!(req.super_fuse_with_original);
        assert_eq!(req.fusion_detail_strength, 0.6);
        assert_eq!(req.output_dir.as_deref(), Some(dir.path()));
        let text: CodexImageGenRequestDto = serde_json::from_value(json!({
            "prompt": "日出", "superFuseWithOriginal": false
        }))
        .unwrap();
        assert!(text.into_request().unwrap().source_path.is_none());
    }

    #[tokio::test]
    async fn r9_speech_model_never_reaches_desktop_photo_generation() {
        let dir = temp_dir("r9-model");
        let path = sample_nef().unwrap_or_else(|| {
            let source = dir.path().join("source.png");
            let bytes = base64::engine::general_purpose::STANDARD.decode("iVBORw0KGgoAAAANSUhEUgAAAAcAAAAECAIAAADNpLIqAAAAE0lEQVR4nGNkaGDABExYxEgTBQAsuACIGI5UNAAAAABJRU5ErkJggg==").unwrap();
            std::fs::write(&source, bytes).unwrap();
            source
        });
        let request = |path: &Path| {
            serde_json::from_value::<CodexImageGenRequestDto>(json!({
                "filePath": path, "prompt": "晚霞", "model": "local-speech/local-stt",
                "superFuseWithOriginal": true, "outputDir": dir.path()
            }))
            .unwrap()
        };
        let mut calls = 0;
        let err = generate_codex_image_with(request(&path), async |_| {
            calls += 1;
            Err(alba_model::AlbaError::Render(
                "unexpected invocation".into(),
            ))
        })
        .await
        .unwrap_err();
        assert!(err.contains("不支持原生生图"), "{err}");
        assert_eq!(calls, 0);
        assert!(!dir.path().join("reference.jpg").exists());
        let err = run_codex_image_generate(request(&dir.path().join("absent.NEF")))
            .await
            .unwrap_err();
        assert!(err.contains("不支持原生生图"), "{err}");
    }

    #[test]
    fn codex_image_result_previews_both_pngs_without_upscaling() {
        let dir = temp_dir("codex-previews");
        let png = |name: &str, width, height| {
            let pixels = vec![32768; (width * height * 3) as usize];
            let bytes = alba_export::encode(
                alba_export::RgbInput {
                    width,
                    height,
                    encoding: alba_export::Encoding::Display,
                    samples: alba_export::Samples::U16(&pixels),
                },
                &alba_export::ExportOptions {
                    format: alba_export::ExportFormat::Png,
                    ..Default::default()
                },
                &alba_export::BuiltinEncoder,
            )
            .unwrap();
            let path = dir.path().join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let mut report = alba_app::CodexPhotoGenReport {
            generated_path: png("generated.png", 96, 48),
            final_path: png("fused.png", 100, 2000),
            fused_with_original: true,
            generated_width: 96,
            generated_height: 48,
            final_width: 100,
            final_height: 2000,
            model_used: "gpt-6.3-astra".into(),
            assistant_note: "完成".into(),
            elapsed_ms: 300,
        };
        let result = codex_image_result(report.clone()).unwrap();
        let dimensions = |url: &str| {
            let bytes = B64
                .decode(url.strip_prefix("data:image/jpeg;base64,").unwrap())
                .unwrap();
            assert!(bytes.starts_with(&[0xff, 0xd8]));
            let path = dir.path().join("preview.jpg");
            std::fs::write(&path, bytes).unwrap();
            let (decoded, _) =
                alba_app::hypercompose_ops::load_photo_linear_with_exif(&path, None).unwrap();
            (decoded.width, decoded.height)
        };
        assert_eq!(dimensions(&result.preview_data_url), (80, 1600));
        assert_eq!(
            dimensions(result.raw_generated_preview_data_url.as_deref().unwrap()),
            (96, 48)
        );
        report.final_path = report.generated_path.clone();
        report.fused_with_original = false;
        let plain = serde_json::to_value(codex_image_result(report).unwrap()).unwrap();
        assert!(plain.get("raw_generated_preview_data_url").is_none());
        assert_eq!(plain["model_used"], "gpt-6.3-astra");
    }

    #[test]
    fn every_bridge_command_is_registered() {
        let bridge = include_str!("../../ui/src/lib/tauriBridge.ts");
        let modal = include_str!("../../ui/src/components/FeedbackUpdaterModal.tsx");
        let mut called = invoked_commands(bridge);
        let modal_cmds = invoked_commands(modal);
        assert!(
            modal_cmds.contains(&"validate_shared_wgsl".to_owned())
                && modal_cmds.contains(&"prepare_feedback_bundle".to_owned()),
            "FeedbackUpdaterModal 直接调用解析不全：{modal_cmds:?}"
        );
        called.extend(modal_cmds);
        // 其余前端源码里的直接调用也一并核对
        let mut sources = Vec::new();
        collect_ui_sources(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../ui/src"),
            &mut sources,
        );
        for (_, src) in &sources {
            called.extend(invoked_commands(src));
        }
        called.sort();
        called.dedup();
        assert!(called.len() >= 50, "解析到的前端命令过少：{called:?}");
        let missing: Vec<_> = called
            .iter()
            .filter(|c| !REGISTERED_COMMANDS.contains(&c.as_str()))
            .collect();
        assert!(missing.is_empty(), "前端调用但桌面未注册：{missing:?}");
        for must in [
            "load_asset_preview",
            "load_darkroom_base",
            "list_recent_folders",
            "resume_ai_batch_job",
            "cancel_ai_batch_job",
            "sync_list_pending_inspirations",
            "sync_ack_pending_inspiration",
            "sync_list_pending_reviews",
            "sync_ack_pending_review",
            "get_third_party_notices",
            "masterlab_soft_proof",
            "masterlab_watch_start",
            "run_hetero_batch_desktop",
            "list_executor_models",
            "run_codex_image_generate",
            "validate_shared_wgsl",
            "prepare_feedback_bundle",
        ] {
            assert!(called.contains(&must.to_owned()), "前端缺少 {must}");
        }
        // 本次改动的参数键：前端 camelCase 与 Rust snake_case 参数一一对应
        for key in [
            "expectedRevision",
            "opticalLab",
            "aiProgram",
            "flowJson",
            "maxEdge",
            "executorKind",
            "clientSessionId",
            "clientWriteSeq",
        ] {
            assert!(bridge.contains(key), "tauriBridge.ts 缺少参数键 {key}");
        }
        eprintln!(
            "前端调用 {} 个命令，全部已注册（桌面共注册 {} 个）",
            called.len(),
            REGISTERED_COMMANDS.len()
        );
    }

    #[test]
    fn third_party_notices_bundle_first_then_embedded_with_liquid_glass_mit() {
        let embedded = third_party_notices_from(None);
        assert_eq!(embedded.source, "embedded");
        let md = &embedded.notices_markdown;
        assert!(md.contains("liquid-glass"), "缺少 liquid-glass 上游");
        assert!(md.contains("MIT"));
        assert!(
            md.contains("Permission is hereby granted, free of charge"),
            "缺少 MIT 许可原文"
        );
        assert!(md.contains("Bilal Abdullah"));

        let dir_guard = temp_dir("notices");
        let dir = dir_guard.path().to_path_buf();
        let fake = "# 第三方声明（安装包资源）\nliquid-glass MIT";
        std::fs::write(dir.join("THIRD_PARTY_NOTICES.md"), fake).unwrap();
        let bundled = third_party_notices_from(Some(&dir));
        assert_eq!(bundled.source, "bundle");
        assert_eq!(bundled.notices_markdown, fake);
        // 资源目录里没有文件时回退内嵌
        let empty_guard = temp_dir("notices-empty");
        let empty = empty_guard.path().to_path_buf();
        assert_eq!(third_party_notices_from(Some(&empty)).source, "embedded");
        // 安装包资源配置确实带上这份声明
        let conf: Value = serde_json::from_str(TAURI_CONF_JSON).unwrap();
        assert_eq!(
            conf["bundle"]["resources"]["../../THIRD_PARTY_NOTICES.md"],
            "THIRD_PARTY_NOTICES.md"
        );
    }

    fn test_job(dir: &Path, id: &str) -> BatchJobMeta {
        BatchJobMeta {
            job_id: id.into(),
            folder: dir.display().to_string(),
            batch_name: "测试批修".into(),
            goal_prompt: "压暗天空".into(),
            config: UiLlmCollaboratorConfig {
                active_source_tab: "gateway".into(),
                gateway_url: "http://127.0.0.1:1".into(),
                selected_gateway_model: "m".into(),
                executor_kind: "none".into(),
                executor_model: String::new(),
                codex_image_model: String::new(),
                cloud_provider: String::new(),
                cloud_endpoint: String::new(),
                cloud_model: String::new(),
                cloud_vision_enabled: false,
                role_slots: Vec::new(),
                active_slot_id: String::new(),
            },
            concurrency: 1,
            checkpoint_dir: dir.join(id).display().to_string(),
            status: "paused".into(),
            done: 0,
            failed: 0,
            total: 4,
            last_error: None,
            model_label: "m".into(),
            photos: vec![
                "a.NEF".into(),
                "b.NEF".into(),
                "c.NEF".into(),
                "d.NEF".into(),
            ],
            run_generation: 0,
        }
    }

    fn saved_status(job: &BatchJobMeta) -> (String, u64) {
        let txt = std::fs::read_to_string(job.meta_path()).unwrap();
        let v: Value = serde_json::from_str(&txt).unwrap();
        (
            v["status"].as_str().unwrap().to_owned(),
            v["run_generation"].as_u64().unwrap(),
        )
    }

    #[test]
    fn batch_cancel_then_immediate_resume_never_clobbers_new_run() {
        let dir_guard = temp_dir("batch-race");
        let dir = dir_guard.path().to_path_buf();
        let jobs = Mutex::new(vec![test_job(&dir, "job-1")]);
        let cancels = Mutex::new(BatchCancels::new());

        // 第 1 次运行
        let (run1, tok1) = begin_batch_run(&jobs, &cancels, "job-1").unwrap();
        assert_eq!(run1.run_generation, 1);
        assert_eq!(saved_status(&run1), ("running".into(), 1));

        // 取消：先进 cancelling，令牌被触发，但旧线程还没退出
        assert!(request_batch_cancel(&jobs, &cancels, "job-1"));
        assert!(tok1.is_cancelled());
        assert_eq!(jobs.lock().unwrap()[0].status, "cancelling");
        // 立刻续跑：明确拒绝，不另起一条
        let err = begin_batch_run(&jobs, &cancels, "job-1").unwrap_err();
        assert!(err.contains("正在取消中"), "{err}");
        // 再点一次取消也不会误伤
        assert!(!request_batch_cancel(&jobs, &cancels, "job-1"));

        // 旧线程真正退出：写 paused 并清掉自己的令牌
        assert!(finish_batch_run(
            &jobs,
            &cancels,
            "job-1",
            1,
            BatchRunOutcome::Finished {
                done: 1,
                failed: 0,
                first_error: None,
                cancelled: true,
            },
        ));
        assert_eq!(jobs.lock().unwrap()[0].status, "paused");
        assert!(cancels.lock().unwrap().is_empty());

        // 续跑：第 2 代
        let (run2, tok2) = begin_batch_run(&jobs, &cancels, "job-1").unwrap();
        assert_eq!(run2.run_generation, 2);
        assert_eq!(saved_status(&run2), ("running".into(), 2));

        // 交错：第 1 代的迟到收尾（例如第二个旧回调）不能删掉第 2 代令牌、不能把状态改回 paused
        assert!(!finish_batch_run(
            &jobs,
            &cancels,
            "job-1",
            1,
            BatchRunOutcome::Errored {
                error: "旧运行已取消".into(),
                cancelled: true,
            },
        ));
        {
            let list = jobs.lock().unwrap();
            assert_eq!(list[0].status, "running");
            assert_eq!(list[0].run_generation, 2);
            assert!(list[0].last_error.is_none());
        }
        assert_eq!(
            cancels.lock().unwrap().get("job-1").map(|(g, _)| *g),
            Some(2)
        );
        assert!(!tok2.is_cancelled());
        assert_eq!(saved_status(&run2), ("running".into(), 2));

        // 第 2 代可被正常取消、正常收尾
        assert!(request_batch_cancel(&jobs, &cancels, "job-1"));
        assert!(tok2.is_cancelled());
        assert!(finish_batch_run(
            &jobs,
            &cancels,
            "job-1",
            2,
            BatchRunOutcome::Finished {
                done: 3,
                failed: 1,
                first_error: Some("d.NEF：超时".into()),
                cancelled: false,
            },
        ));
        let list = jobs.lock().unwrap();
        assert_eq!(list[0].status, "partial_failed");
        assert_eq!(list[0].last_error.as_deref(), Some("d.NEF：超时"));
        assert_eq!(saved_status(&list[0]), ("partial_failed".into(), 2));
        drop(list);
    }

    #[test]
    fn batch_resume_rolls_back_when_persist_fails() {
        let dir_guard = temp_dir("batch-persist");
        let dir = dir_guard.path().to_path_buf();
        // 检查点目录放在一个普通文件下面，创建目录必然失败
        let blocker = dir.join("blocker.txt");
        std::fs::write(&blocker, b"x").unwrap();
        let mut job = test_job(&dir, "job-2");
        job.checkpoint_dir = blocker.join("job-2").display().to_string();
        job.status = "paused".into();
        job.run_generation = 3;
        job.last_error = Some("上次中断".into());
        let jobs = Mutex::new(vec![job]);
        let cancels = Mutex::new(BatchCancels::new());

        let err = begin_batch_run(&jobs, &cancels, "job-2").unwrap_err();
        assert!(err.contains("保存任务状态失败"), "{err}");
        let list = jobs.lock().unwrap();
        assert_eq!(list[0].status, "paused", "落盘失败必须保持可重试状态");
        assert_eq!(list[0].run_generation, 3);
        assert_eq!(list[0].last_error.as_deref(), Some("上次中断"));
        assert!(cancels.lock().unwrap().is_empty(), "落盘失败不能发放令牌");
        drop(list);
    }

    #[test]
    fn sync_ack_pending_review_checks_revision_and_writes_shared_sidecar() {
        let dir_guard = temp_dir("review-rev");
        let dir = dir_guard.path().to_path_buf();
        let raw = dir.join("DSC_0777.NEF");
        std::fs::write(&raw, b"fake raw bytes for review revision").unwrap();
        // 先有一条分支，评分写回不能把它冲掉
        save_branch_to_sidecar(
            &raw,
            "x",
            Some("br-keep"),
            None,
            "保留分支",
            &blank_ui(),
            &BranchExtras::default(),
        )
        .unwrap();
        let store = FileSyncStore::open(dir.join("sync")).unwrap();
        store
            .publish_gallery(
                alba_sync::store::GalleryEntry {
                    id: "exp-1".into(),
                    filename: "DSC_0777.jpg".into(),
                    finished_at: alba_sync::now(),
                    raw_path: Some(raw.display().to_string()),
                    recipe_label: None,
                    scene_bucket: None,
                    thumbnail_url: None,
                    rating: 0,
                    flag: 0,
                    revision: 1,
                    extra: Default::default(),
                },
                None,
            )
            .unwrap();
        let review = |rating: u8| {
            store
                .review_gallery(alba_sync::store::StudioReview {
                    entry_id: "exp-1".into(),
                    device_id: "phone".into(),
                    rating: Some(rating),
                    flag: None,
                    expected_revision: None,
                    reviewed_at: alba_sync::now(),
                    extra: Default::default(),
                })
                .unwrap();
        };
        review(1);
        let first = pending_review_dto(store.list_pending_reviews().unwrap().remove(0));
        assert_eq!(first.revision, 1);
        assert!(first.raw_available);
        assert_eq!(
            first.asset_id,
            canonical_asset_id_cached(&raw).unwrap().to_string()
        );
        // 电脑读到 1 星后，手机又改成 5 星
        review(5);
        let id = first.id.clone();
        // 旧回执（修订 1）：不写侧车、不删待办
        assert!(!ack_pending_review_in(&store, &id, Some(1)).unwrap());
        let pending = store.list_pending_reviews().unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].revision, 2);
        assert_eq!(pending[0].rating, Some(5));
        assert_eq!(read_sidecar_file(&raw).unwrap().unwrap().rating, 0);
        // 新回执（修订 2）：写 5 星、分支保留、待办清空
        assert!(ack_pending_review_in(&store, &id, Some(2)).unwrap());
        assert!(store.list_pending_reviews().unwrap().is_empty());
        let side = read_sidecar_file(&raw).unwrap().unwrap();
        assert_eq!(side.rating, 5);
        assert!(
            side.recipes
                .iter()
                .any(|r| r.recipe_id.as_str() == "br-keep")
        );

        // 原片离线：明确报错，待办保留
        review(3);
        let offline = store.list_pending_reviews().unwrap().remove(0);
        let moved = dir.join("moved.NEF");
        std::fs::rename(&raw, &moved).unwrap();
        let dto = pending_review_dto(offline.clone());
        assert!(!dto.raw_available && dto.asset_id.is_empty());
        let err = ack_pending_review_in(&store, &offline.id, Some(offline.revision)).unwrap_err();
        assert!(err.contains("不可访问"), "{err}");
        assert_eq!(store.list_pending_reviews().unwrap().len(), 1);
        drop(store);
    }

    /// [R3-06] 缺 `expectedRevision`（或为 0）直接拒绝、待办保留；
    /// [R3-02] 图库条目记着导出时的资产 ID，同一路径换了照片不会把评分写到新照片上。
    #[test]
    fn ack_pending_review_requires_revision_and_refuses_swapped_raw() {
        let dir_guard = temp_dir("review-guard");
        let dir = dir_guard.path().to_path_buf();
        let raw = dir.join("DSC_0888.NEF");
        std::fs::write(&raw, b"original photo bytes").unwrap();
        let store = FileSyncStore::open(dir.join("sync")).unwrap();
        let mut extra = alba_model::Extra::new();
        extra.insert(
            GALLERY_ASSET_ID_KEY.into(),
            json!(canonical_asset_id_cached(&raw).unwrap().to_string()),
        );
        store
            .publish_gallery(
                alba_sync::store::GalleryEntry {
                    id: "exp-9".into(),
                    filename: "DSC_0888.jpg".into(),
                    finished_at: alba_sync::now(),
                    raw_path: Some(raw.display().to_string()),
                    recipe_label: None,
                    scene_bucket: None,
                    thumbnail_url: None,
                    rating: 0,
                    flag: 0,
                    revision: 1,
                    extra,
                },
                None,
            )
            .unwrap();
        store
            .review_gallery(alba_sync::store::StudioReview {
                entry_id: "exp-9".into(),
                device_id: "phone".into(),
                rating: Some(5),
                flag: None,
                expected_revision: None,
                reviewed_at: alba_sync::now(),
                extra: Default::default(),
            })
            .unwrap();
        let pending = store.list_pending_reviews().unwrap().remove(0);
        for rev in [None, Some(0)] {
            let err = ack_pending_review_in(&store, &pending.id, rev).unwrap_err();
            assert!(err.contains("expectedRevision"), "{err}");
        }
        assert_eq!(
            store.list_pending_reviews().unwrap().len(),
            1,
            "空版本不能删掉新评分"
        );
        assert!(read_sidecar_file(&raw).unwrap().is_none());

        // 列表里的资产 ID 用待办固化的（导出时记录）
        let exported_id = canonical_asset_id_cached(&raw).unwrap().to_string();
        assert_eq!(pending.asset_id.as_ref(), Some(&exported_id));
        let dto = pending_review_dto(pending.clone());
        assert_eq!(dto.asset_id, exported_id);

        // 同一路径换成另一张照片：拒绝写入，待办保留，新照片侧车不被写
        std::fs::write(&raw, b"a different photo at the same path").unwrap();
        let err = ack_pending_review_in(&store, &pending.id, Some(pending.revision)).unwrap_err();
        assert!(err.contains("原片内容已变更"), "{err}");
        assert_eq!(store.list_pending_reviews().unwrap().len(), 1);
        assert!(read_sidecar_file(&raw).unwrap().is_none());
        let dto = pending_review_dto(pending.clone());
        assert_eq!(dto.asset_id, exported_id, "审片身份不随当前路径现算");
        drop(store);
    }

    /// [R3-11] 带权限范围配出只读设备，随后在线改权限，`PairedDeviceDto.scopes` 如实反映。
    #[test]
    fn pairing_scopes_create_and_update_reflect_in_device_dto() {
        let dir_guard = temp_dir("pairing");
        let mut p = PairingStore::open(dir_guard.path()).unwrap();
        let code = create_pairing_code_in(&mut p, Some(vec!["review_only".into()])).unwrap();
        let grant = p.exchange(&code.code, "沙发上的手机", "ios").unwrap();
        let dto = PairedDeviceDto::from(grant.device.clone());
        assert_eq!(dto.scopes, vec!["review_only".to_string()]);
        let js = serde_json::to_value(&dto).unwrap();
        assert_eq!(js["scopes"], json!(["review_only"]));

        // 不传或传空：完整权限（空范围）
        let full = create_pairing_code_in(&mut p, Some(Vec::new())).unwrap();
        let g2 = p.exchange(&full.code, "平板", "android").unwrap();
        assert!(g2.device.scopes.is_empty());
        let full2 = create_pairing_code_in(&mut p, None).unwrap();
        assert!(
            p.exchange(&full2.code, "备用", "ios")
                .unwrap()
                .device
                .scopes
                .is_empty()
        );

        p.update_device_scopes(
            &grant.device_id,
            vec!["review".into(), "inspiration".into()],
        )
        .unwrap();
        let devices: Vec<PairedDeviceDto> = p
            .state()
            .devices
            .into_iter()
            .map(PairedDeviceDto::from)
            .collect();
        let d = devices.iter().find(|d| d.id == grant.device_id).unwrap();
        assert_eq!(
            d.scopes,
            vec!["review".to_string(), "inspiration".to_string()]
        );
        // 重新打开（重启后）权限仍在
        drop(p);
        let mut p = PairingStore::open(dir_guard.path()).unwrap();
        let d = p
            .state()
            .devices
            .into_iter()
            .find(|d| d.id == grant.device_id)
            .unwrap();
        assert_eq!(
            d.scopes,
            vec!["review".to_string(), "inspiration".to_string()]
        );
    }

    /// [P2-4] 窗口外框：太小或不在任何显示器上不恢复；读写往返。
    #[test]
    fn window_frame_fits_monitors_and_roundtrips() {
        let monitors = [(0, 0, 2560, 1440), (2560, 0, 1920, 1080)];
        let f = WindowFrame {
            x: 100,
            y: 80,
            width: 1440,
            height: 900,
            maximized: false,
        };
        assert!(f.fits(&monitors));
        assert!(WindowFrame { x: 3000, ..f }.fits(&monitors), "副屏上也算");
        assert!(
            !WindowFrame { x: 9000, ..f }.fits(&monitors),
            "副屏拔掉后的坐标"
        );
        assert!(
            !WindowFrame { y: -32000, ..f }.fits(&monitors),
            "最小化坐标"
        );
        assert!(!WindowFrame { width: 799, ..f }.fits(&monitors));
        assert!(!WindowFrame { height: 559, ..f }.fits(&monitors));
        assert!(!f.fits(&[]), "无头环境不恢复");
        let tmp = temp_dir("window");
        let path = tmp.path().join("Alba").join("window_state.json");
        assert!(read_window_frame(&path).is_none());
        write_window_frame(
            &path,
            &WindowFrame {
                maximized: true,
                ..f
            },
        )
        .unwrap();
        assert_eq!(
            read_window_frame(&path),
            Some(WindowFrame {
                maximized: true,
                ..f
            })
        );
    }

    /// [P2-08] 保存客户区、恢复客户区：模拟 Windows 边框 + 标题栏（22×56），连开 5 次尺寸 0 漂移；
    /// 极小尺寸 / 不在显示器上的记录不恢复。
    #[test]
    fn window_frame_inner_size_roundtrip_has_no_drift() {
        let monitors = [(0, 0, 2560, 1600)];
        let tmp = temp_dir("window-drift");
        let path = tmp.path().join("Alba").join("window_state.json");
        let (border_w, border_h) = (22u32, 56u32);
        let start = WindowFrame::from_window(
            tauri::PhysicalPosition::new(120, 60),
            tauri::PhysicalSize::new(1900, 1200),
        );
        write_window_frame(&path, &start).unwrap();
        for _ in 0..5 {
            let frame = read_window_frame(&path).unwrap();
            assert!(frame.fits(&monitors));
            // 启动：set_size 设客户区；窗口外框 = 客户区 + 边框（只影响 outer_size，保存侧不读它）
            let inner = frame.inner_size();
            let outer = tauri::PhysicalSize::new(inner.width + border_w, inner.height + border_h);
            assert_eq!((outer.width, outer.height), (1922, 1256));
            // 关窗：读 outer_position + inner_size
            let saved =
                WindowFrame::from_window(tauri::PhysicalPosition::new(frame.x, frame.y), inner);
            write_window_frame(&path, &saved).unwrap();
        }
        assert_eq!(read_window_frame(&path), Some(start), "重开 5 次像素级不变");
        let tiny = WindowFrame::from_window(
            tauri::PhysicalPosition::new(120, 60),
            tauri::PhysicalSize::new(320, 200),
        );
        assert!(!tiny.fits(&monitors), "极小尺寸不恢复");
        assert!(
            !WindowFrame { x: -5000, ..start }.fits(&monitors),
            "越界位置不恢复"
        );
    }

    fn sidecar_branch_ids(raw: &Path) -> Vec<String> {
        read_sidecar_file(raw)
            .unwrap()
            .unwrap()
            .recipes
            .iter()
            .map(|r| r.recipe_id.as_str().to_owned())
            .collect()
    }

    fn sidecar_dir_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// [R4-01] 换片后旧请求在侧车锁内被拒：E009 存过 +1/+2，同一路径换成 E010 存 -1，
    /// 再用 E009 的资产 ID 存 +2 → 报「原片内容已变更」，E010 侧车字节不变、目录里不多出隔离文件。
    #[test]
    fn save_branch_refuses_stale_asset_after_raw_swap() {
        let dir_guard = temp_dir("r4-01");
        let dir = dir_guard.path().to_path_buf();
        let raw = dir.join("E.NEF");
        std::fs::write(&raw, b"photo E009 bytes").unwrap();
        let e009 = alba_app::canonical_asset_id(&raw).unwrap().to_string();
        let save = |asset: &str, branch: &str| {
            save_branch_to_sidecar(
                &raw,
                asset,
                Some(branch),
                None,
                branch,
                &blank_ui(),
                &BranchExtras::default(),
            )
        };
        save(&e009, "branch/+1").unwrap();
        save(&e009, "unsaved/+2").unwrap();
        assert_eq!(sidecar_branch_ids(&raw), ["branch/+1", "unsaved/+2"]);

        // 同一路径换成 E010（内容不同），用正确的 E010 ID 存 -1
        std::fs::write(&raw, b"a different photo E010 at the same path").unwrap();
        let e010 = alba_app::canonical_asset_id(&raw).unwrap().to_string();
        assert_ne!(e009, e010);
        let saved = save(&e010, "branch/-1").unwrap();
        assert_eq!(saved.recipe_id, "branch/-1");
        assert_eq!(sidecar_branch_ids(&raw), ["branch/-1"]);
        let side = sidecar_path_for(&raw);
        let bytes = std::fs::read(&side).unwrap();
        let names = sidecar_dir_names(&dir);

        // 换片前打开的旧 E009 请求迟到
        let err = save(&e009, "branch/+2").unwrap_err();
        assert!(err.contains("原片内容已变更"), "{err}");
        assert_eq!(std::fs::read(&side).unwrap(), bytes, "E010 侧车字节不变");
        assert_eq!(sidecar_dir_names(&dir), names, "不生成隔离 / 备份文件");
        assert_eq!(
            read_sidecar_file(&raw).unwrap().unwrap().asset_id.as_str(),
            e010
        );
    }

    /// [R4-02] 审片身份取自待办固化的 asset_id / raw_path，不受最近 50 张窗口限制：
    /// 首张 E009 提交五星后再发 105 张成片、重开存储；路径换成 E010 时拒写并保留待办，换回 E009 才写入并清空。
    #[test]
    fn ack_pending_review_uses_frozen_identity_beyond_recent_window() {
        let dir_guard = temp_dir("r4-02");
        let dir = dir_guard.path().to_path_buf();
        let raw = dir.join("E009.NEF");
        let e009_bytes: &[u8] = b"photo E009 original bytes";
        std::fs::write(&raw, e009_bytes).unwrap();
        let entry = |id: String, raw_path: Option<String>, asset: Option<String>| {
            let mut extra = alba_model::Extra::new();
            if let Some(a) = asset {
                extra.insert(GALLERY_ASSET_ID_KEY.into(), json!(a));
            }
            alba_sync::store::GalleryEntry {
                filename: format!("{id}.jpg"),
                id,
                finished_at: alba_sync::now(),
                raw_path,
                recipe_label: None,
                scene_bucket: None,
                thumbnail_url: None,
                rating: 0,
                flag: 0,
                revision: 1,
                extra,
            }
        };
        let sync_dir = dir.join("sync");
        {
            let store = FileSyncStore::open(sync_dir.clone()).unwrap();
            store
                .publish_gallery(
                    entry(
                        "exp-first".into(),
                        Some(raw.display().to_string()),
                        Some(alba_app::canonical_asset_id(&raw).unwrap().to_string()),
                    ),
                    None,
                )
                .unwrap();
            store
                .review_gallery(alba_sync::store::StudioReview {
                    entry_id: "exp-first".into(),
                    device_id: "phone".into(),
                    rating: Some(5),
                    flag: None,
                    expected_revision: None,
                    reviewed_at: alba_sync::now(),
                    extra: Default::default(),
                })
                .unwrap();
            for i in 0..105 {
                store
                    .publish_gallery(entry(format!("exp-new-{i}"), None, None), None)
                    .unwrap();
            }
            assert!(
                store.recent().unwrap().iter().all(|e| e.id != "exp-first"),
                "首张已跌出最近窗口"
            );
        }
        let store = FileSyncStore::open(sync_dir.clone()).unwrap();
        let pending = store.list_pending_reviews().unwrap();
        assert_eq!(pending.len(), 1);
        let review = pending[0].clone();

        // 同一路径换成 E010
        std::fs::write(&raw, b"photo E010 replaced at the same path").unwrap();
        let err = ack_pending_review_in(&store, &review.id, Some(review.revision)).unwrap_err();
        assert!(err.contains("原片内容已变更"), "{err}");
        assert!(
            read_sidecar_file(&raw).is_err() || read_sidecar_file(&raw).unwrap().is_none(),
            "E010 不被写五星"
        );
        assert_eq!(store.list_pending_reviews().unwrap().len(), 1, "待办保留");

        // 换回 E009：写入五星并清空待办
        std::fs::write(&raw, e009_bytes).unwrap();
        assert!(ack_pending_review_in(&store, &review.id, Some(review.revision)).unwrap());
        assert_eq!(read_sidecar_file(&raw).unwrap().unwrap().rating, 5);
        assert!(store.list_pending_reviews().unwrap().is_empty());
    }

    /// [R3-02] 复制来的别的照片的侧车：扫描整份隔离（不吸收分支与五星），回报 `sidecar_errors`；
    /// 保存时引擎留备份、新侧车只含本片分支。
    #[test]
    fn scan_isolates_foreign_sidecar_and_never_absorbs_branches_or_rating() {
        let dir_guard = temp_dir("stale-id");
        let dir = dir_guard.path().to_path_buf();
        let a = dir.join("a").join("same.NEF");
        let b = dir.join("b").join("same.NEF");
        std::fs::create_dir_all(a.parent().unwrap()).unwrap();
        std::fs::create_dir_all(b.parent().unwrap()).unwrap();
        std::fs::write(&a, b"content A").unwrap();
        std::fs::write(&b, b"content B -- different").unwrap();
        save_branch_to_sidecar(
            &a,
            "x",
            Some("br-a"),
            None,
            "A",
            &blank_ui(),
            &BranchExtras {
                optical_lab: Some(ui_optical()),
                ..BranchExtras::default()
            },
        )
        .unwrap();
        alba_app::write_sidecar_rating_flag(&a, Some(5), Some(1)).unwrap();
        // 把 A 的侧车复制给 B（同名不同内容）
        std::fs::copy(sidecar_path_for(&a), sidecar_path_for(&b)).unwrap();
        let sa = build_scanned_asset(&a, false, None).unwrap();
        let sb = build_scanned_asset(&b, false, None).unwrap();
        assert_ne!(sa.asset_id, sb.asset_id);
        assert_eq!(
            sb.asset_id,
            canonical_asset_id_cached(&b).unwrap().to_string()
        );
        // A 自己的侧车照常还原
        assert_eq!(sa.saved_rating, Some(5));
        assert!(sa.sidecar_errors.is_empty(), "{:?}", sa.sidecar_errors);
        // B 干净载入：没有 A 的分支、五星、旗标
        assert!(sb.saved_branches.is_none());
        assert_eq!(sb.saved_rating, None);
        assert_eq!(sb.saved_flag, None);
        assert_eq!(sb.saved_active_branch_id, None);
        assert!(
            sb.sidecar_errors
                .iter()
                .any(|e| e.contains("跨片旧侧车") && e.contains(&sa.asset_id)),
            "{:?}",
            sb.sidecar_errors
        );
        // 序列化给前端的字段名与 tauriBridge.ts 一致
        let js = serde_json::to_value(&sb).unwrap();
        assert!(js["sidecar_errors"].is_array());

        // B 保存自己的分支：旧侧车留备份，新侧车只有 B 的分支、星级归零
        save_branch_to_sidecar(
            &b,
            "x",
            Some("br-b"),
            None,
            "B",
            &blank_ui(),
            &BranchExtras::default(),
        )
        .unwrap();
        let sb2 = build_scanned_asset(&b, false, None).unwrap();
        assert!(sb2.sidecar_errors.is_empty(), "{:?}", sb2.sidecar_errors);
        let ids: Vec<_> = sb2
            .saved_branches
            .unwrap()
            .into_iter()
            .map(|x| x.id)
            .collect();
        assert_eq!(ids, vec!["br-b".to_string()]);
        assert_eq!(sb2.saved_rating, Some(0));
        let backups = std::fs::read_dir(b.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains("orphaned"))
            .count();
        assert_eq!(backups, 1, "跨片旧侧车应保留一份备份");
    }

    /// [R3-03 / R3-07] 单开散景保存、重扫完整保留；显式清空光学 / AI 程序 / 分镜后重扫不复活；
    /// 分镜游标与基线往返。
    #[test]
    fn bokeh_only_roundtrips_and_explicit_clear_never_resurrects() {
        let dir_guard = temp_dir("clear");
        let raw = dir_guard.path().join("DSC_0100.NEF");
        std::fs::write(&raw, b"fake raw bytes for clear test").unwrap();
        let mut bokeh_only = ui_optical();
        bokeh_only["enabled"] = json!(false);
        bokeh_only["anamorphicEnabled"] = json!(false);
        let ai_program: AiProgram = serde_json::from_value(
            json!({"optics": {"bloom": {"threshold": 0.8, "sigma_px": 6.0, "amount": 0.3}}}),
        )
        .unwrap();
        let baseline_ai =
            json!({"optics": {"bloom": {"threshold": 0.9, "sigma_px": 4.0, "amount": 0.1}}});
        let save = |extras: &BranchExtras| {
            save_branch_to_sidecar(&raw, "x", Some("br-1"), None, "散景", &blank_ui(), extras)
                .unwrap();
            build_scanned_asset(&raw, false, None)
                .unwrap()
                .saved_branches
                .unwrap()
                .remove(0)
        };
        let b = save(&BranchExtras {
            optical_lab: Some(bokeh_only.clone()),
            ai_program: Some(ai_program),
            storyboard_steps: Some(vec![json!({"id": "st1"}), json!({"id": "st2"})]),
            storyboard_index: Some(1),
            baseline_optical_lab: Some(bokeh_only.clone()),
            baseline_ai_program: Some(baseline_ai.clone()),
            ..BranchExtras::default()
        });
        let opt = b.optical_lab.as_ref().unwrap();
        assert_eq!(opt["enabled"], false);
        assert_eq!(opt["bokehEnabled"], true);
        assert_eq!(opt["bokehShape"], "polygon");
        let side = read_sidecar_file(&raw).unwrap().unwrap();
        let core: OpticalLabConfig =
            serde_json::from_value(side.recipes[0].extra["optical_lab"].clone()).unwrap();
        assert!(
            core.bokeh_enabled && !core.film_enabled,
            "单开散景必须真进渲染配置"
        );
        assert!(b.ai_program.as_ref().unwrap()["optics"]["bloom"].is_object());
        assert_eq!(b.storyboard_steps.as_ref().unwrap()[1]["id"], "st2");
        assert_eq!(b.storyboard_index, Some(1));
        assert_eq!(
            b.baseline_optical_lab.as_ref().unwrap()["bokehEnabled"],
            true
        );
        assert_eq!(b.baseline_ai_program.as_ref().unwrap(), &baseline_ai);
        let js = serde_json::to_value(&b).unwrap();
        for k in [
            "storyboard_index",
            "baseline_optical_lab",
            "baseline_ai_program",
        ] {
            assert!(js.get(k).is_some(), "SavedBranchDto 缺字段 {k}");
        }

        // 没传的层沿用原值（只改配方的普通保存不丢光学）
        let kept = save(&BranchExtras::default());
        assert_eq!(kept.optical_lab.as_ref().unwrap()["bokehEnabled"], true);
        assert!(kept.ai_program.is_some());
        assert_eq!(kept.storyboard_index, Some(1));

        // 显式清空三层：重扫全部消失，不复活
        let cleared = save(&BranchExtras {
            clear_optical_lab: true,
            clear_ai_program: true,
            clear_storyboard_steps: true,
            ..BranchExtras::default()
        });
        assert!(cleared.optical_lab.is_none());
        assert!(cleared.ai_program.is_none());
        assert!(cleared.storyboard_steps.is_none());
        assert_eq!(cleared.storyboard_index, None);
        assert!(cleared.baseline_optical_lab.is_none() && cleared.baseline_ai_program.is_none());
        let extra = &read_sidecar_file(&raw).unwrap().unwrap().recipes[0].extra;
        for k in [
            "ui_optical_lab",
            "optical_lab",
            "ai_program",
            "storyboard_steps",
            "storyboard_index",
            "storyboard_baseline",
        ] {
            assert!(!extra.contains_key(k), "侧车里还留着 {k}");
        }
        // 再普通保存一次也不复活
        let again = save(&BranchExtras::default());
        assert!(again.optical_lab.is_none() && again.ai_program.is_none());
    }

    #[test]
    fn watch_start_rejects_bad_export_format_and_keeps_old_watch_running() {
        let dir_guard = temp_dir("watch");
        let dir = dir_guard.path().to_path_buf();
        let input = dir.join("in");
        let output = dir.join("out");
        std::fs::create_dir_all(&input).unwrap();
        let state: Mutex<Option<RunningWatchState>> = Mutex::new(None);
        let ok = watch_start_in(
            &state,
            input.display().to_string(),
            output.display().to_string(),
            Some(r#"{"name":"旧监控","exportFormat":"jpeg"}"#.into()),
            Some(true),
        )
        .unwrap();
        assert!(ok.running);
        let started_at = ok.started_at.clone();

        let other_out = dir.join("out2");
        let err = watch_start_in(
            &state,
            input.display().to_string(),
            other_out.display().to_string(),
            Some(r#"{"name":"新监控","exportFormat":"bogus-format"}"#.into()),
            Some(true),
        )
        .unwrap_err();
        assert!(err.contains("bogus-format"), "{err}");
        assert!(!other_out.exists(), "格式非法时不应先建输出目录");
        {
            let guard = state.lock().unwrap();
            let running = guard.as_ref().expect("旧监控被停掉了");
            assert!(running.handle.is_running(), "旧监控必须继续运行");
            assert_eq!(running.output_dir, output.display().to_string());
            assert_eq!(Some(running.started_at.clone()), started_at);
        }
        // 非法 JSON 同样保活
        assert!(
            watch_start_in(
                &state,
                input.display().to_string(),
                output.display().to_string(),
                Some("{不是 JSON".into()),
                Some(true),
            )
            .is_err()
        );
        assert!(state.lock().unwrap().as_ref().unwrap().handle.is_running());
        if let Some(w) = state.lock().unwrap().take() {
            let _ = w.handle.stop();
        }
    }

    #[test]
    fn unknown_export_color_space_is_an_error_not_srgb() {
        assert!(matches!(
            parse_export_color_space(None),
            Ok(ColorDomain::Srgb)
        ));
        assert!(matches!(
            parse_export_color_space(Some("display-p3")),
            Ok(ColorDomain::DisplayP3)
        ));
        assert!(matches!(
            parse_export_color_space(Some("prophoto")),
            Ok(ColorDomain::ProPhotoRgb)
        ));
        let err = parse_export_color_space(Some("rec2100-pq")).unwrap_err();
        assert!(err.contains("rec2100-pq"));
        assert!(parse_soft_proof_space("fine-art-paper").is_ok());
        assert!(parse_soft_proof_space("cmyk-magic").is_err());
    }

    #[test]
    fn preset_folder_parses_everything_without_fake_deltas() {
        let dir_guard = temp_dir("presets");
        let dir = dir_guard.path().to_path_buf();
        let lib = dir.join("lib");
        std::fs::create_dir_all(lib.join("胶片")).unwrap();
        std::fs::write(
            lib.join("胶片").join("暖调.xmp"),
            r#"<x:xmpmeta><rdf:Description crs:Contrast2012="+25" crs:Shadows2012="-10" crs:Exposure2012="+0.80"/></x:xmpmeta>"#,
        )
        .unwrap();
        std::fs::write(lib.join("空壳.xmp"), "<x:xmpmeta/>").unwrap();
        std::fs::write(
            lib.join("look.cube"),
            "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n",
        )
        .unwrap();
        // 超过 500 条也全部返回
        for i in 0..520 {
            std::fs::write(
                lib.join(format!("p{i:03}.xmp")),
                format!(r#"crs:Saturation="{}""#, i % 50),
            )
            .unwrap();
        }
        let res = import_presets_from(&lib, &dir.join("catalog.db")).unwrap();
        assert_eq!(res.presets.len(), 523);
        let warm = res.presets.iter().find(|p| p.name == "暖调").unwrap();
        assert!(!warm.indexed_only);
        assert_eq!(warm.category, "胶片");
        assert_eq!(warm.delta["contrast"], 25.0);
        assert_eq!(warm.delta["shadows"], -10.0);
        assert!(
            warm.delta.get("exposureEv").is_none(),
            "曝光随照片走，不随预设套用"
        );
        let shell = res.presets.iter().find(|p| p.name == "空壳").unwrap();
        assert!(shell.indexed_only);
        assert_eq!(shell.delta, json!({}));
        let cube = res.presets.iter().find(|p| p.name == "look").unwrap();
        assert!(!cube.indexed_only && !cube.missing_lut);
        assert_eq!(cube.delta["lutStrength"], 100.0);
        assert!(cube.delta["lutId"].as_str().unwrap().ends_with("look.cube"));
        assert_eq!(res.indexed_only, 1);
        assert_eq!(res.imported, 522);

        // presets.json 存量库：缺失的 LUT 标出来，无参数的 XMP 只建索引
        let lib2 = dir.join("lib2");
        std::fs::create_dir_all(&lib2).unwrap();
        std::fs::write(lib2.join("present.cube"), "LUT_3D_SIZE 2\n").unwrap();
        std::fs::write(
            lib2.join("presets.json"),
            serde_json::to_string(&json!([
                {"id": "c-ok", "format": "CUBE", "name": "在库 LUT", "path": "present.cube", "lut_size": 2},
                {"id": "c-miss", "format": "CUBE", "name": "缺失 LUT", "path": "gone/missing.cube"},
                {"id": "x-idx", "format": "XMP", "name": "只有索引"},
                {"id": "x-par", "format": "XMP", "name": "有参数", "candidate_photocraft_camera_raw": {"contrast": 30}}
            ]))
            .unwrap(),
        )
        .unwrap();
        let res2 = import_presets_from(&lib2, &dir.join("catalog.db")).unwrap();
        let get = |id: &str| res2.presets.iter().find(|p| p.id == id).unwrap();
        assert_eq!(res2.presets.len(), 4, "只返回本库条目");
        assert!(!get("c-ok").missing_lut);
        assert_eq!(get("c-ok").lut_resource_status.as_deref(), Some("ok"));
        assert!(
            get("c-ok")
                .lut_id
                .as_deref()
                .unwrap()
                .ends_with("present.cube")
        );
        assert!(get("c-miss").missing_lut);
        assert_eq!(
            get("c-miss").lut_resource_status.as_deref(),
            Some("missing")
        );
        assert!(get("x-idx").indexed_only);
        assert_eq!(get("x-idx").delta, json!({}));
        assert!(!get("x-par").indexed_only);
    }

    #[test]
    fn remote_batch_targets_the_exact_desktop_selection() {
        let dir_guard = temp_dir("selection");
        let dir = dir_guard.path().to_path_buf();
        let a = dir.join("A.NEF");
        let b = dir.join("B.NEF");
        let c = dir.join("C.NEF");
        for p in [&a, &b, &c] {
            std::fs::write(p, b"raw").unwrap();
        }
        let store: Arc<dyn SyncStore> = Arc::new(FileSyncStore::open(dir.join("sync")).unwrap());
        let folder = Arc::new(Mutex::new(None));
        let selection = Arc::new(Mutex::new(None));
        bind_active_selection(&folder, &selection, dir.clone(), vec![a.clone(), c.clone()]);
        let hook = DesktopCommandHook {
            inner: AlbaStudioCommandExecutor::new(Arc::clone(&store), dir.join("out"))
                .with_active_folder(Arc::clone(&folder)),
            selection: Arc::clone(&selection),
        };
        let cmd = StudioCommand {
            command: "hetero_batch".into(),
            ..Default::default()
        };
        let snap = hook.snapshot(&cmd).unwrap().unwrap();
        assert_eq!(snap.folder, dir);
        assert_eq!(
            snap.files,
            vec![a.clone(), c.clone()],
            "只批修用户实际打开的那两张"
        );
        // 选中后被删掉的照片不再列入
        std::fs::remove_file(&c).unwrap();
        assert_eq!(hook.snapshot(&cmd).unwrap().unwrap().files, vec![a.clone()]);
        let redevelop = StudioCommand {
            command: "redevelop".into(),
            ..Default::default()
        };
        assert!(hook.snapshot(&redevelop).unwrap().is_none());
        drop(hook);
        drop(store);
    }

    #[test]
    fn darkroom_base_is_scene_linear_rgba16f_on_real_raw() {
        let Some(sample) = sample_nef() else {
            eprintln!("本机没有验收样片（可设 ALBA_TEST_NEF），跳过");
            return;
        };
        let tmp = temp_dir("darkroom");
        let src = tmp.path().join("sample.NEF");
        std::fs::copy(&sample, &src).unwrap();
        let base = darkroom_base(&src, 1024).unwrap();
        assert!(base.is_linear_rec2020);
        assert_eq!(base.width.max(base.height), 1024);
        let bytes = B64
            .decode(base.linear_rgba16f_b64.as_deref().unwrap())
            .unwrap();
        assert_eq!(bytes.len(), base.width as usize * base.height as usize * 8);
        // 半精度解码：线性数据必须有非零内容，且 alpha = 1.0（0x3C00）
        let half = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]);
        assert_eq!(half(6), 0x3C00, "alpha 应为 1.0");
        let f16_to_f32 = |h: u16| -> f32 {
            let exp = (h >> 10) & 0x1f;
            let man = f32::from(h & 0x3ff);
            let v = if exp == 0 {
                man * 2f32.powi(-24)
            } else {
                (1.0 + man / 1024.0) * 2f32.powi(i32::from(exp) - 15)
            };
            if h & 0x8000 != 0 { -v } else { v }
        };
        let mut max_v = 0f32;
        let mut sum = 0f64;
        let n = bytes.len() / 8;
        for px in 0..n {
            for ch in 0..3 {
                let v = f16_to_f32(half(px * 8 + ch * 2));
                max_v = max_v.max(v);
                sum += f64::from(v);
            }
        }
        let mean = sum / (n * 3) as f64;
        assert!(mean > 0.001, "线性底图几乎全黑：均值 {mean}");
        assert!(
            base.data_url.starts_with("data:image/jpeg;base64,"),
            "降级 JPEG 必须同时提供"
        );
        eprintln!(
            "线性底图 {}×{} RGBA16F {} 字节，均值 {mean:.4}，最大 {max_v:.3}，{:.0} ms",
            base.width,
            base.height,
            bytes.len(),
            base.elapsed_ms
        );
    }

    #[test]
    fn batch_status_never_reports_done_with_failures() {
        assert_eq!(batch_final_status(false, 10, 0, 10), "done");
        assert_eq!(batch_final_status(false, 8, 2, 10), "partial_failed");
        assert_eq!(batch_final_status(false, 0, 10, 10), "failed");
        assert_eq!(batch_final_status(true, 3, 0, 10), "paused");
    }

    #[test]
    fn beijing_time_formatting() {
        assert_eq!(format_beijing_ms(0), "1970-01-01 08:00");
        // 2026-12-16 00:00:00 UTC
        assert_eq!(format_beijing_ms(1_797_379_200_000), "2026-12-16 08:00");
    }

    #[test]
    fn export_encoding_reports_real_space_and_depth() {
        assert_eq!(
            export_encoding_info("jpeg", &ColorDomain::DisplayP3).unwrap(),
            ("display-p3".into(), 8)
        );
        assert_eq!(
            export_encoding_info("tiff16", &ColorDomain::AdobeRgb).unwrap(),
            ("adobe-rgb".into(), 16)
        );
        assert_eq!(
            export_encoding_info("exr32", &ColorDomain::Srgb).unwrap(),
            ("rec2020-linear".into(), 32)
        );
        assert_eq!(
            export_encoding_info("avif-pq", &ColorDomain::Srgb).unwrap(),
            ("rec2020-pq".into(), 10)
        );
    }

    /// 本机有验收样片时，用真实 NEF 的副本跑一遍：扫描 → 懒加载缩略图 → 暗房中性底图 → 存分支 → 导出 → 重扫还原。
    #[test]
    fn real_nef_end_to_end_when_available() {
        let Some(src) = sample_nef() else {
            return;
        };
        let dir_guard = temp_dir("realnef");
        let dir = dir_guard.path().to_path_buf();
        let raw = dir.join("DSC_1583.NEF");
        std::fs::copy(&src, &raw).unwrap();
        let raw_str = raw.display().to_string();

        let scanned = build_scanned_assets(vec![(raw.clone(), None)]);
        let a = scanned[0].as_ref().unwrap();
        assert!(
            a.width > 0 && a.preview_data_url.is_some(),
            "{:?}",
            a.load_errors
        );
        assert!(a.saved_branches.is_none());

        let prev =
            tauri::async_runtime::block_on(load_asset_preview(raw_str.clone(), 640)).unwrap();
        assert!(prev.data_url.starts_with("data:image/"));
        assert!(prev.width.max(prev.height) <= 1024);
        let base =
            tauri::async_runtime::block_on(load_darkroom_base(raw_str.clone(), 1024)).unwrap();
        assert_eq!(base.width.max(base.height), 1024);
        eprintln!(
            "真片：{} {}×{}；内嵌预览 {}×{}；中性底图 {}×{} DCP={:?} {:.0} ms",
            a.camera,
            a.width,
            a.height,
            prev.width,
            prev.height,
            base.width,
            base.height,
            base.dcp_profile,
            base.elapsed_ms
        );

        let mut ui = ai_masks_ui();
        ui.exposure_ev = 0.3;
        let extras = BranchExtras {
            optical_lab: Some(ui_optical()),
            ai_program: None,
            storyboard_steps: Some(vec![json!({"id": "st1", "label": "压暗天空"})]),
            ..BranchExtras::default()
        };
        let saved = save_branch_to_sidecar(
            &raw,
            &a.asset_id,
            Some("br-real"),
            None,
            "真片分支",
            &ui,
            &extras,
        )
        .unwrap();
        let recipe = ui.to_alba_recipe_with(&raw_str, "导出", &extras).unwrap();
        let (encoded_space, depth) = export_encoding_info("jpeg", &ColorDomain::DisplayP3).unwrap();
        let (written, w, h, ms) = export_raw_pro(
            &raw,
            &recipe,
            &dir.join("out.jpg"),
            &DevelopOptions {
                output_domain: ColorDomain::DisplayP3,
                ..DevelopOptions::default()
            },
            "jpeg",
            90,
            Some(1600),
        )
        .unwrap();
        assert!(written.is_file() && w.max(h) == 1600);
        eprintln!(
            "导出 {}×{} {} {}bit {:.0} ms",
            w, h, encoded_space, depth, ms
        );

        let rescanned = build_scanned_asset(&raw, false, None).unwrap();
        let branches = rescanned.saved_branches.unwrap();
        assert_eq!(branches.len(), 1);
        assert_eq!(branches[0].id, saved.recipe_id);
        assert_eq!(rescanned.asset_id, a.asset_id);
        assert_eq!(branches[0].recipe.masks.as_ref().unwrap().len(), 2);
    }
}
