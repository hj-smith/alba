//! 云端大模型一等全权限暗房工具执行器（`DarkroomToolExecutor`）与前后台双态运行入口。
//!
//! 赋予任意接入 `alba-llm` 的云端旗舰 / 本地网关 / 本地执行器与人类摄影师 100% 对等的暗房控制权：
//! - `inspect_photo`：返回 EXIF、分通道高光/暗部溢出、MonetGPT 滑块标定表 + 压缩预览图；
//! - `inspect_crop_100pct`：按任意相对坐标提取 256×256 无损 WebP 100% 原生裁片；
//! - `update_recipe`：实时修改任意全局白盒参数并回传最新渲染预览图与溢出统计供模型自我验证；
//! - `branch_recipe` / `list_branches` / `switch_branch`：无限制分叉与切换比较分支；
//! - `reset_recipe`：一键回到中性显影；
//! - `export_photo`：直接导出成片到磁盘。

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use alba_llm::batch::AgentPhotoJob;
use alba_llm::{
    AgentEventSink, AgentSession, BackgroundBatchRunner, BatchReport, CancellationToken,
    ContentPart, ImageDetail, ImageInput, JsonCheckpointStore, LlmError, ModelSlot, ToolCall,
    ToolContext, ToolExecutor, ToolOutput, ToolSpec,
};
use alba_model::{
    AlbaEditRecipe, AssetId, DeepLpfFilter, EditAuthor, FilterShape, GlobalWhiteboxParams,
    GraduatedShape, LocalAdjust, RadialShape, Result, SpotEdit, ToneMapper,
};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::engine::{
    DevelopOptions, DevelopedPhoto, calibrate_raw_sliders, develop_raw_to_photo,
    encode_crop_lossless_webp, encode_jpeg_preview, save_revision,
};

pub const DARKROOM_SYSTEM_PROMPT: &str = "\
你是 Alba（晨曦）专业 RAW 暗房的主创摄影师与调色大师。\n\
你拥有与人类摄影师完全对等的暗房工具权限：可以先调用 `inspect_photo` 查看原片直方图、分通道溢出、MonetGPT 滑块物理标定表与预览图；\
必要时调用 `inspect_crop_100pct` 放大任意位置检视 100% 细节；调用 `update_recipe` 精细调节曝光、高光、阴影、黑白场、对比度、色温、色调、自然饱和度、饱和度与 AgX/Sigmoid 色调映射；\
你也可以用 `branch_recipe` 创建多套风格分支供摄影师对比。\n\
每次调用 `update_recipe` 后都会返回最新真实渲染预览和最新溢出数据，请结合视觉观感与数据验证直到画面自然通透、高光有层次、暗部不死黑，然后给出简洁中文说明。";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiExecutedStep {
    pub id: String,
    pub tool_name: String,
    pub label: String,
    pub rationale: String,
    pub before_recipe: AlbaEditRecipe,
    pub after_recipe: AlbaEditRecipe,
    pub timestamp_ms: i64,
}

struct DarkroomState {
    executed_steps: Vec<AiExecutedStep>,
    raw_path: PathBuf,
    dev_opts: DevelopOptions,
    branches: Vec<AlbaEditRecipe>,
    active_index: usize,
    last_developed: Option<DevelopedPhoto>,
    calibration_markdown: Option<String>,
    save_sidecar: bool,
    model_label: String,
}

/// 绑定单张 RAW 原片的全权限暗房工具执行器，实现 `alba_llm::ToolExecutor`。
pub struct DarkroomToolExecutor {
    state: Mutex<DarkroomState>,
}

impl DarkroomToolExecutor {
    pub fn new(
        raw_path: PathBuf,
        initial_recipe: AlbaEditRecipe,
        dev_opts: DevelopOptions,
        save_sidecar: bool,
        model_label: impl Into<String>,
    ) -> Self {
        Self {
            state: Mutex::new(DarkroomState {
                executed_steps: Vec::new(),
                raw_path,
                dev_opts,
                branches: vec![initial_recipe],
                active_index: 0,
                last_developed: None,
                calibration_markdown: None,
                save_sidecar,
                model_label: model_label.into(),
            }),
        }
    }

    pub fn executed_steps(&self) -> Vec<AiExecutedStep> {
        self.state
            .lock()
            .expect("darkroom mutex")
            .executed_steps
            .clone()
    }

    /// 取出当前激活配方与全部分支。
    pub fn snapshot(&self) -> (AlbaEditRecipe, Vec<AlbaEditRecipe>, Option<DevelopedPhoto>) {
        let guard = self.state.lock().expect("darkroom mutex");
        let active = guard.branches[guard.active_index].clone();
        (active, guard.branches.clone(), guard.last_developed.clone())
    }

    fn ensure_developed_locked(state: &mut DarkroomState) -> Result<&DevelopedPhoto> {
        if state.last_developed.is_none() {
            let recipe = state.branches[state.active_index].clone();
            let dev = develop_raw_to_photo(&state.raw_path, &recipe, &state.dev_opts)?;
            state.last_developed = Some(dev);
        }
        Ok(state.last_developed.as_ref().expect("just developed"))
    }
}

#[async_trait]
impl ToolExecutor for DarkroomToolExecutor {
    fn tools(&self) -> Vec<ToolSpec> {
        let spec = |name: &str, description: &str, parameters: Value| ToolSpec {
            name: name.to_owned(),
            description: description.to_owned(),
            parameters,
        };
        vec![
            spec(
                "inspect_photo",
                "查看当前 RAW 的元数据、高光/暗部溢出统计、当前白盒配方、MonetGPT 滑块物理标定表，并附带一张渲染预览图。",
                json!({
                    "type": "object",
                    "properties": {
                        "include_calibration": {
                            "type": "boolean",
                            "description": "是否附带当前照片的 MonetGPT 滑块标定表（默认 true）"
                        }
                    }
                }),
            ),
            spec(
                "inspect_crop_100pct",
                "按相对坐标 (x, y) ∈ [0, 1] 提取 256×256 无损 WebP 100% 原生细节裁片，用于检视高光纹理、暗部噪点或对焦锐度。",
                json!({
                    "type": "object",
                    "properties": {
                        "x": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "y": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "size_px": { "type": "integer", "minimum": 64, "maximum": 512 }
                    },
                    "required": ["x", "y"]
                }),
            ),
            spec(
                "update_recipe",
                "修改当前激活分支的全局白盒显影参数，立即重算渲染并返回最新预览图与溢出指标。",
                json!({
                    "type": "object",
                    "properties": {
                        "label": { "type": "string", "description": "可选：更新当前分支名称" },
                        "note": { "type": "string", "description": "本次调整意图说明" },
                        "exposure_ev": { "type": "number", "minimum": -5.0, "maximum": 5.0 },
                        "contrast": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "highlights": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "shadows": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "whites": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "blacks": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "temperature_k": { "type": "number", "minimum": 2000.0, "maximum": 15000.0 },
                        "tint": { "type": "number", "minimum": -150.0, "maximum": 150.0 },
                        "vibrance": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "saturation": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "texture": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "clarity": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "dehaze": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "luminance_denoise": { "type": "number", "minimum": 0.0, "maximum": 100.0 },
                        "color_denoise": { "type": "number", "minimum": 0.0, "maximum": 100.0 },
                        "sharpen_amount": { "type": "number", "minimum": 0.0, "maximum": 150.0 },
                        "sharpen_radius": { "type": "number", "minimum": 0.5, "maximum": 3.0 },
                        "sharpen_detail": { "type": "number", "minimum": 0.0, "maximum": 100.0 },
                        "sharpen_masking": { "type": "number", "minimum": 0.0, "maximum": 100.0 },
                        "vignette_amount": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "vignette_highlights": { "type": "number", "minimum": 0.0, "maximum": 100.0 },
                        "grain_amount": { "type": "number", "minimum": 0.0, "maximum": 100.0 },
                        "angle_deg": { "type": "number", "minimum": -45.0, "maximum": 45.0 },
                        "vertical_keystone": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "horizontal_keystone": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "auto_inscribe": { "type": "boolean" },
                        "tone_mapper": { "type": "string", "enum": ["agx", "sigmoid", "filmic", "neutral"] },
                        "highlight_reconstruction": { "type": "boolean" },
                        "lens_correction": { "type": "boolean" }
                    }
                }),
            ),
            spec(
                "add_local_mask",
                "新增一层局部调整蒙版（支持线性渐变 graduated、径向椭圆 radial、明度范围 luminance_range、色相范围 color_range）并立即重算渲染预览。",
                json!({
                    "type": "object",
                    "properties": {
                        "kind": { "type": "string", "enum": ["graduated", "radial", "luminance_range", "color_range","ai_sky","ai_subject"] },
                        "strength": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "invert": { "type": "boolean" },
                        "start": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                        "end": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                        "center": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                        "radius": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                        "feather": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "min_l": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "max_l": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "hue_deg": { "type": "number", "minimum": 0.0, "maximum": 360.0 },
                        "exposure_ev": { "type": "number", "minimum": -4.0, "maximum": 4.0 },
                        "contrast": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "highlights": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "shadows": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "temperature": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "tint": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "saturation": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "clarity": { "type": "number", "minimum": -100.0, "maximum": 100.0 },
                        "dehaze": { "type": "number", "minimum": -100.0, "maximum": 100.0 }
                    },
                    "required": ["kind"]
                }),
            ),
            spec(
                "add_spot_heal",
                "在指定归一化坐标 (x, y) 添加一笔梯度域无缝污点修复（heal）或羽化仿制（clone）。",
                json!({
                    "type": "object",
                    "properties": {
                        "mode": { "type": "string", "enum": ["heal", "clone"] },
                        "x": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "y": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "source_x": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "source_y": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "radius_norm": { "type": "number", "minimum": 0.002, "maximum": 0.2 },
                        "feather": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "opacity": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
                    },
                    "required": ["x", "y"]
                }),
            ),
            spec(
                "apply_optical_lab",
                "为当前分支设置三层胶片、散景与炫光，传空配置清除。",
                json!({
                    "type":"object","properties":{"config":{"type":"object","description":"OpticalLabConfig，支持 filmEnabled、filmPreset、layerTone、dirMatrixStrength、bokehEnabled、focusDepth、focusBand、flareEnabled"},"label":{"type":"string"},"rationale":{"type":"string"}},"required":["config"]
                }),
            ),
            spec(
                "apply_ai_program",
                "执行超人类 AI 程序化影像内核 `AiProgram`（支持 3D RBF 自由色彩流形 `warp`、4D 空间光色场 `field`、Cholesky 最优传输 `transfer`、2.5D 虚拟重打光/体积丁达尔光束 `rig`、景深雾/CineStill 红晕/黑柔 `optics`、5 频段小波材质雕塑 `sculpt`、多边形 PatchMatch 消除 `repair` 与自定义数学像素表达式虚拟机 `pixels`），立即重算渲染并返回预览图。",
                json!({
                    "type": "object",
                    "properties": {
                        "program": {
                            "type": "object",
                            "description": "符合 `alba_ai_ops::AiProgram` 契约的 JSON 对象（传空对象 `{}` 可清除当前程序化层）"
                        },
                        "label": { "type": "string", "description": "可选：更新当前分支名称" }
                    },
                    "required": ["program"]
                }),
            ),
            spec(
                "branch_recipe",
                "从当前配方分叉一条新的非破坏分支并切换到新分支，方便并排对比多种艺术风格。",
                json!({
                    "type": "object",
                    "properties": {
                        "label": { "type": "string", "description": "新分支名称（允许重名）" }
                    },
                    "required": ["label"]
                }),
            ),
            spec(
                "list_branches",
                "列出当前照片的全部配方分支与当前激活分支。",
                json!({ "type": "object", "properties": {} }),
            ),
            spec(
                "reset_recipe",
                "将当前分支的全局参数重置为中性显影默认值并刷新预览。",
                json!({ "type": "object", "properties": {} }),
            ),
            spec(
                "export_photo",
                "将当前激活分支导出为成片文件（JPEG / TIFF16 / PNG / WebP / PSD / AVIF / EXR / Ultra HDR）。",
                json!({
                    "type": "object",
                    "properties": {
                        "output_path": { "type": "string" },
                        "format": { "type": "string", "enum": crate::pro_ops::EXPORT_FORMAT_NAMES },
                        "quality": { "type": "integer", "minimum": 50, "maximum": 100 },
                        "long_edge_px": { "type": "integer", "minimum": 256, "maximum": 16384 }
                    },
                    "required": ["output_path"]
                }),
            ),
        ]
    }

    async fn execute(&self, call: &ToolCall, _ctx: &ToolContext) -> ToolOutput {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(e) => return ToolOutput::error(format!("暗房状态锁失败：{e}")),
        };

        let edit_label = match call.name.as_str() {
            "update_recipe" => Some("调整全局参数"),
            "add_local_mask" => Some("添加局部蒙版"),
            "add_spot_heal" => Some("修复污点"),
            "apply_ai_program" => Some("应用 AI 程序"),
            "apply_optical_lab" => Some("应用光学实验室"),
            "branch_recipe" => Some("创建配方分支"),
            "reset_recipe" => Some("重置全局参数"),
            _ => None,
        };
        let previous = guard.active_index;
        let before = guard.branches[previous].clone();
        let mut output = (|| match call.name.as_str() {
            "inspect_photo" => {
                let include_cal = call
                    .arguments
                    .get("include_calibration")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);

                let dev = match Self::ensure_developed_locked(&mut guard) {
                    Ok(d) => d.clone(),
                    Err(e) => return ToolOutput::error(format!("显影失败：{e}")),
                };
                if include_cal && guard.calibration_markdown.is_none() {
                    let active = guard.branches[guard.active_index].clone();
                    if let Ok(table) =
                        calibrate_raw_sliders(&guard.raw_path, &active, &guard.dev_opts)
                    {
                        guard.calibration_markdown = Some(table.to_prompt_markdown());
                    }
                }
                let preview = match encode_jpeg_preview(&dev, 1280, 82) {
                    Ok(bytes) => bytes,
                    Err(e) => return ToolOutput::error(format!("预览编码失败：{e}")),
                };
                let active = &guard.branches[guard.active_index];
                let payload = json!({
                    "file": guard.raw_path.file_name().map(|s| s.to_string_lossy().into_owned()),
                    "camera": format!("{} {}", dev.raw_info.make, dev.raw_info.model).trim().to_owned(),
                    "lens": dev.raw_info.lens,
                    "dimensions": [dev.image.width, dev.image.height],
                    "iso": dev.raw_info.iso,
                    "exposure_time_s": dev.raw_info.exposure_time_s,
                    "f_number": dev.raw_info.f_number,
                    "focal_length_mm": dev.raw_info.focal_length_mm,
                    "dcp_profile": dev.dcp_profile_name,
                    "used_gpu": dev.used_gpu,
                    "clip_high_rgb_pct": dev.clip_high_pct,
                    "clip_low_rgb_pct": dev.clip_low_pct,
                    "oklab_summary": dev.oklab,
                    "active_branch": active.label,
                    "global_params": active.global,
                    "calibration_table": guard.calibration_markdown,
                });
                ToolOutput::json(&payload).with_image(
                    ImageInput::from_bytes("image/jpeg", &preview).with_detail(ImageDetail::High),
                )
            }
            "inspect_crop_100pct" => {
                let x = call
                    .arguments
                    .get("x")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.5) as f32;
                let y = call
                    .arguments
                    .get("y")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.5) as f32;
                let size_px = call
                    .arguments
                    .get("size_px")
                    .and_then(Value::as_u64)
                    .unwrap_or(256) as u32;
                let dev = match Self::ensure_developed_locked(&mut guard) {
                    Ok(d) => d.clone(),
                    Err(e) => return ToolOutput::error(format!("显影失败：{e}")),
                };
                match encode_crop_lossless_webp(&dev, x, y, size_px) {
                    Ok((webp, rect)) => ToolOutput::json(&json!({
                        "crop_rect_xywh": rect,
                        "normalized_center": [x, y],
                        "encoding": "lossless_webp"
                    }))
                    .with_image(
                        ImageInput::from_bytes("image/webp", &webp).with_detail(ImageDetail::High),
                    ),
                    Err(e) => ToolOutput::error(format!("裁片提取失败：{e}")),
                }
            }
            "update_recipe" => {
                let active_idx = guard.active_index;
                let model_label = guard.model_label.clone();
                let args = &call.arguments;
                {
                    let recipe = &mut guard.branches[active_idx];
                    apply_recipe_patch(recipe, args);
                    if let Some(label) = args.get("label").and_then(Value::as_str) {
                        recipe.label = label.to_owned();
                    }
                    if let Some(note) = args.get("note").and_then(Value::as_str) {
                        recipe.provenance.note = note.to_owned();
                    }
                    recipe.provenance.author = EditAuthor::AiSystem2;
                    recipe.provenance.tool = format!("alba {}", env!("CARGO_PKG_VERSION"));
                    recipe.provenance.model = Some(model_label);
                }

                let recipe_clone = guard.branches[active_idx].clone();
                let dev =
                    match develop_raw_to_photo(&guard.raw_path, &recipe_clone, &guard.dev_opts) {
                        Ok(d) => d,
                        Err(e) => return ToolOutput::error(format!("更新配方后重新显影失败：{e}")),
                    };
                let preview = match encode_jpeg_preview(&dev, 1280, 82) {
                    Ok(bytes) => bytes,
                    Err(e) => return ToolOutput::error(format!("预览编码失败：{e}")),
                };
                let summary = json!({
                    "status": "updated",
                    "branch": recipe_clone.label,
                    "used_gpu": dev.used_gpu,
                    "develop_ms": dev.develop_ms,
                    "clip_high_rgb_pct": dev.clip_high_pct,
                    "clip_low_rgb_pct": dev.clip_low_pct,
                    "oklab_summary": dev.oklab,
                    "sidecar_saved": guard.save_sidecar,
                    "global_params": recipe_clone.global,
                });
                guard.last_developed = Some(dev);
                ToolOutput::json(&summary).with_image(
                    ImageInput::from_bytes("image/jpeg", &preview).with_detail(ImageDetail::High),
                )
            }
            "add_local_mask" => {
                let active_idx = guard.active_index;
                let args = &call.arguments;
                let kind = args
                    .get("kind")
                    .and_then(Value::as_str)
                    .unwrap_or("graduated");
                let pair = |k: &str, def: [f32; 2]| -> [f32; 2] {
                    args.get(k)
                        .and_then(Value::as_array)
                        .filter(|a| a.len() >= 2)
                        .map(|a| {
                            [
                                a[0].as_f64().unwrap_or(def[0] as f64) as f32,
                                a[1].as_f64().unwrap_or(def[1] as f64) as f32,
                            ]
                        })
                        .unwrap_or(def)
                };
                let f = |k: &str, def: f32| -> f32 {
                    args.get(k)
                        .and_then(Value::as_f64)
                        .map(|v| v as f32)
                        .unwrap_or(def)
                };
                let shape = match kind {
                    "radial" => FilterShape::Radial(RadialShape {
                        center: pair("center", [0.5, 0.5]),
                        radius: pair("radius", [0.28, 0.28]),
                        feather: f("feather", 0.5).clamp(0.0, 1.0),
                        invert: args.get("invert").and_then(Value::as_bool).unwrap_or(false),
                        ..Default::default()
                    }),
                    "ai_sky" | "ai_subject" => FilterShape::Other(args.clone()),
                    "luminance_range" => FilterShape::Other(json!({
                        "kind": "luminance_range",
                        "min_l": f("min_l", 0.5).clamp(0.0, 1.0),
                        "max_l": f("max_l", 1.0).clamp(0.0, 1.0),
                        "feather": f("feather", 0.1).clamp(0.0, 1.0),
                    })),
                    "color_range" => FilterShape::Other(json!({
                        "kind": "color_range",
                        "hue_deg": f("hue_deg", 220.0),
                        "chroma": f("chroma", 0.12),
                        "tolerance": f("tolerance", 0.08),
                        "feather": f("feather", 0.04),
                    })),
                    _ => FilterShape::Graduated(GraduatedShape {
                        start: pair("start", [0.5, 0.0]),
                        end: pair("end", [0.5, 0.45]),
                        ..Default::default()
                    }),
                };
                let mut flt = DeepLpfFilter {
                    id: format!("ai_mask_{}", guard.branches[active_idx].filters.len() + 1),
                    enabled: true,
                    shape,
                    strength: f("strength", 1.0).clamp(0.0, 1.0),
                    adjust: LocalAdjust {
                        exposure_ev: f("exposure_ev", 0.0).clamp(-4.0, 4.0),
                        contrast: f("contrast", 0.0).clamp(-100.0, 100.0),
                        highlights: f("highlights", 0.0).clamp(-100.0, 100.0),
                        shadows: f("shadows", 0.0).clamp(-100.0, 100.0),
                        temperature: f("temperature", 0.0).clamp(-100.0, 100.0),
                        tint: f("tint", 0.0).clamp(-100.0, 100.0),
                        saturation: f("saturation", 0.0).clamp(-100.0, 100.0),
                        clarity: f("clarity", 0.0).clamp(-100.0, 100.0),
                        dehaze: f("dehaze", 0.0).clamp(-100.0, 100.0),
                        ..Default::default()
                    },
                    ..Default::default()
                };
                if args.get("invert").and_then(Value::as_bool).unwrap_or(false) && kind != "radial"
                {
                    flt.extra.insert("invert".into(), json!(true));
                }
                guard.branches[active_idx].filters.push(flt);
                let recipe_clone = guard.branches[active_idx].clone();
                let dev =
                    match develop_raw_to_photo(&guard.raw_path, &recipe_clone, &guard.dev_opts) {
                        Ok(d) => d,
                        Err(e) => return ToolOutput::error(format!("添加蒙版后重算失败：{e}")),
                    };
                let preview = match encode_jpeg_preview(&dev, 1280, 82) {
                    Ok(bytes) => bytes,
                    Err(e) => return ToolOutput::error(format!("预览编码失败：{e}")),
                };
                let mask_count = recipe_clone.filters.len();
                let payload = json!({
                    "status": "mask_added",
                    "total_masks": mask_count,
                    "develop_ms": dev.develop_ms,
                    "clip_high_rgb_pct": dev.clip_high_pct,
                    "clip_low_rgb_pct": dev.clip_low_pct,
                });
                guard.last_developed = Some(dev);
                ToolOutput::json(&payload).with_image(
                    ImageInput::from_bytes("image/jpeg", &preview).with_detail(ImageDetail::High),
                )
            }
            "add_spot_heal" => {
                let active_idx = guard.active_index;
                let args = &call.arguments;
                let f = |k: &str, def: f32| -> f32 {
                    args.get(k)
                        .and_then(Value::as_f64)
                        .map(|v| v as f32)
                        .unwrap_or(def)
                };
                let source_xy = match (
                    args.get("source_x").and_then(Value::as_f64),
                    args.get("source_y").and_then(Value::as_f64),
                ) {
                    (Some(sx), Some(sy)) => Some([sx as f32, sy as f32]),
                    _ => None,
                };
                let next_spot = guard.branches[active_idx].spots.len() + 1;
                guard.branches[active_idx].spots.push(SpotEdit {
                    id: format!("ai_spot_{next_spot}"),
                    mode: args
                        .get("mode")
                        .and_then(Value::as_str)
                        .unwrap_or("heal")
                        .to_owned(),
                    target_xy: [f("x", 0.5).clamp(0.0, 1.0), f("y", 0.5).clamp(0.0, 1.0)],
                    source_xy,
                    radius_norm: f("radius_norm", 0.015).clamp(0.002, 0.25),
                    feather: f("feather", 0.35).clamp(0.0, 1.0),
                    opacity: f("opacity", 1.0).clamp(0.0, 1.0),
                    ..Default::default()
                });
                let recipe_clone = guard.branches[active_idx].clone();
                let dev =
                    match develop_raw_to_photo(&guard.raw_path, &recipe_clone, &guard.dev_opts) {
                        Ok(d) => d,
                        Err(e) => return ToolOutput::error(format!("污点修复重算失败：{e}")),
                    };
                let preview = match encode_jpeg_preview(&dev, 1280, 82) {
                    Ok(bytes) => bytes,
                    Err(e) => return ToolOutput::error(format!("预览编码失败：{e}")),
                };
                let payload = json!({
                    "status": "spot_added",
                    "total_spots": recipe_clone.spots.len(),
                    "develop_ms": dev.develop_ms,
                });
                guard.last_developed = Some(dev);
                ToolOutput::json(&payload).with_image(
                    ImageInput::from_bytes("image/jpeg", &preview).with_detail(ImageDetail::High),
                )
            }
            "apply_ai_program" | "apply_optical_lab" => {
                let optical = call.name == "apply_optical_lab";
                let key = if optical { "optical_lab" } else { "ai_program" };
                let Some(prog_val) = call
                    .arguments
                    .get(if optical { "config" } else { "program" })
                else {
                    return ToolOutput::error("缺少程序或光学配置");
                };
                let parsed = if optical {
                    serde_json::from_value::<crate::OpticalLabConfig>(prog_val.clone())
                        .map(|p| p.is_empty())
                } else {
                    serde_json::from_value::<alba_ai_ops::AiProgram>(prog_val.clone())
                        .map(|p| p.is_empty())
                };
                let empty = match parsed {
                    Ok(empty) => empty,
                    Err(e) => return ToolOutput::error(format!("{key} 配置无效：{e}")),
                };
                let active_idx = guard.active_index;
                let model_label = guard.model_label.clone();
                {
                    let recipe = &mut guard.branches[active_idx];
                    if empty {
                        recipe.extra.remove(key);
                    } else {
                        recipe.extra.insert(key.into(), prog_val.clone());
                    }
                    if let Some(label) = call.arguments.get("label").and_then(Value::as_str) {
                        recipe.label = label.to_owned();
                    }
                    recipe.provenance.author = EditAuthor::AiSystem2;
                    recipe.provenance.model = Some(model_label);
                }
                let recipe_clone = guard.branches[active_idx].clone();
                let dev =
                    match develop_raw_to_photo(&guard.raw_path, &recipe_clone, &guard.dev_opts) {
                        Ok(d) => d,
                        Err(e) => {
                            return ToolOutput::error(format!("执行 AiProgram 显影失败：{e}"));
                        }
                    };
                let preview = match encode_jpeg_preview(&dev, 1280, 82) {
                    Ok(bytes) => bytes,
                    Err(e) => return ToolOutput::error(format!("预览编码失败：{e}")),
                };
                let payload = json!({
                    "status": format!("{key}_{}",if empty{"cleared"}else{"applied"}),
                    "develop_ms": dev.develop_ms,
                    "clip_high_rgb_pct": dev.clip_high_pct,
                    "clip_low_rgb_pct": dev.clip_low_pct,
                    "oklab_summary": dev.oklab,
                });
                guard.last_developed = Some(dev);
                ToolOutput::json(&payload).with_image(
                    ImageInput::from_bytes("image/jpeg", &preview).with_detail(ImageDetail::High),
                )
            }
            "branch_recipe" => {
                let label = call
                    .arguments
                    .get("label")
                    .and_then(Value::as_str)
                    .unwrap_or("AI 方案分支")
                    .to_owned();
                let next_id = crate::new_recipe_id("br");
                let mut child = guard.branches[guard.active_index].branch(next_id);
                child.label = label.clone();
                child.provenance.author = EditAuthor::AiSystem2;
                child.provenance.model = Some(guard.model_label.clone());
                guard.branches.push(child);
                guard.active_index = guard.branches.len() - 1;
                ToolOutput::json(&json!({
                    "active_index": guard.active_index,
                    "label": label,
                    "total_branches": guard.branches.len(),
                }))
            }
            "list_branches" => {
                let list: Vec<Value> = guard
                    .branches
                    .iter()
                    .enumerate()
                    .map(|(idx, b)| {
                        json!({
                            "index": idx,
                            "active": idx == guard.active_index,
                            "recipe_id": b.recipe_id,
                            "label": b.label,
                            "exposure_ev": b.global.exposure_ev,
                            "highlights": b.global.highlights,
                            "shadows": b.global.shadows,
                        })
                    })
                    .collect();
                ToolOutput::json(&json!({ "branches": list }))
            }
            "reset_recipe" => {
                let active_idx = guard.active_index;
                guard.branches[active_idx].global = GlobalWhiteboxParams::default();
                guard.last_developed = None;
                let dev = match Self::ensure_developed_locked(&mut guard) {
                    Ok(d) => d.clone(),
                    Err(e) => return ToolOutput::error(format!("重置后显影失败：{e}")),
                };
                let preview = match encode_jpeg_preview(&dev, 1024, 80) {
                    Ok(b) => b,
                    Err(e) => return ToolOutput::error(format!("预览编码失败：{e}")),
                };
                ToolOutput::json(&json!({ "status": "reset_to_neutral" }))
                    .with_image(ImageInput::from_bytes("image/jpeg", &preview))
            }
            "export_photo" => {
                let Some(out_str) = call.arguments.get("output_path").and_then(Value::as_str)
                else {
                    return ToolOutput::error("缺少 output_path 参数");
                };
                let format = call
                    .arguments
                    .get("format")
                    .and_then(Value::as_str)
                    .or_else(|| Path::new(out_str).extension()?.to_str())
                    .unwrap_or("jpeg");
                let quality = call
                    .arguments
                    .get("quality")
                    .and_then(Value::as_u64)
                    .unwrap_or(92) as u8;
                let long_edge = call
                    .arguments
                    .get("long_edge_px")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32);
                let opts = DevelopOptions {
                    max_long_edge: long_edge,
                    ..guard.dev_opts.clone()
                };
                match crate::export_raw_pro(
                    &guard.raw_path,
                    &before,
                    Path::new(out_str),
                    &opts,
                    format,
                    quality,
                    long_edge,
                ) {
                    Ok((written, width, height, _)) => ToolOutput::json(
                        &json!({"exported_path":written,"width":width,"height":height}),
                    ),
                    Err(e) => ToolOutput::error(format!("导出失败：{e}")),
                }
            }
            other => ToolOutput::error(format!("未知暗房工具：{other}")),
        })();
        if let Some(label) = edit_label {
            let active = guard.active_index;
            if !output.is_error && guard.save_sidecar {
                let path = &guard.raw_path;
                let mut r = guard.branches[active].clone();
                match save_revision(path, &mut r) {
                    Ok(_) => guard.branches[active] = r,
                    Err(e) => output = ToolOutput::error(format!("保存侧车失败：{e}")),
                }
            }
            if output.is_error {
                guard.active_index = previous;
                guard.branches.truncate(previous + 1);
                guard.branches[previous] = before;
                guard.last_developed = None;
            } else {
                let after_recipe = guard.branches[active].clone();
                let args = &call.arguments;
                guard.executed_steps.push(AiExecutedStep {
                    id: uuid::Uuid::new_v4().to_string(),
                    tool_name: call.name.clone(),
                    label: args
                        .get("label")
                        .and_then(Value::as_str)
                        .unwrap_or(label)
                        .to_owned(),
                    rationale: args
                        .get("rationale")
                        .or_else(|| args.get("note"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    before_recipe: before,
                    after_recipe,
                    timestamp_ms: alba_catalog::now_ms(),
                });
            }
        }
        output
    }
}

fn apply_recipe_patch(recipe: &mut AlbaEditRecipe, args: &Value) {
    let g = &mut recipe.global;
    if let Some(v) = args.get("exposure_ev").and_then(Value::as_f64) {
        g.exposure_ev = (v as f32).clamp(-5.0, 5.0);
    }
    if let Some(v) = args.get("contrast").and_then(Value::as_f64) {
        g.contrast = (v as f32).clamp(-100.0, 100.0);
    }
    if let Some(v) = args.get("highlights").and_then(Value::as_f64) {
        g.highlights = (v as f32).clamp(-100.0, 100.0);
    }
    if let Some(v) = args.get("shadows").and_then(Value::as_f64) {
        g.shadows = (v as f32).clamp(-100.0, 100.0);
    }
    if let Some(v) = args.get("whites").and_then(Value::as_f64) {
        g.whites = (v as f32).clamp(-100.0, 100.0);
    }
    if let Some(v) = args.get("blacks").and_then(Value::as_f64) {
        g.blacks = (v as f32).clamp(-100.0, 100.0);
    }
    if let Some(v) = args.get("temperature_k").and_then(Value::as_f64) {
        g.temperature_k = Some((v as f32).clamp(2000.0, 15000.0));
    }
    if let Some(v) = args.get("tint").and_then(Value::as_f64) {
        g.tint = Some((v as f32).clamp(-150.0, 150.0));
    }
    if let Some(v) = args.get("vibrance").and_then(Value::as_f64) {
        g.vibrance = (v as f32).clamp(-100.0, 100.0);
    }
    if let Some(v) = args.get("saturation").and_then(Value::as_f64) {
        g.saturation = (v as f32).clamp(-100.0, 100.0);
    }
    if let Some(v) = args.get("texture").and_then(Value::as_f64) {
        g.texture = (v as f32).clamp(-100.0, 100.0);
    }
    if let Some(v) = args.get("clarity").and_then(Value::as_f64) {
        g.clarity = (v as f32).clamp(-100.0, 100.0);
    }
    if let Some(v) = args.get("dehaze").and_then(Value::as_f64) {
        g.dehaze = (v as f32).clamp(-100.0, 100.0);
    }
    if let Some(v) = args.get("angle_deg").and_then(Value::as_f64) {
        g.crop.angle_deg = (v as f32).clamp(-45.0, 45.0);
    }
    if let Some(v) = args
        .get("highlight_reconstruction")
        .and_then(Value::as_bool)
    {
        g.highlight_reconstruction = v;
    }
    if let Some(v) = args.get("lens_correction").and_then(Value::as_bool) {
        g.lens_correction = v;
    }
    if let Some(tm) = args.get("tone_mapper").and_then(Value::as_str) {
        g.tone_mapper = match tm {
            "sigmoid" => ToneMapper::Sigmoid,
            "filmic" => ToneMapper::Filmic,
            "neutral" => ToneMapper::Neutral,
            _ => ToneMapper::Agx,
        };
    }
    if let Some(v) = args.get("luminance_denoise").and_then(Value::as_f64) {
        recipe.detail.luminance_denoise = (v as f32).clamp(0.0, 100.0);
    }
    if let Some(v) = args.get("color_denoise").and_then(Value::as_f64) {
        recipe.detail.color_denoise = (v as f32).clamp(0.0, 100.0);
    }
    if let Some(v) = args.get("sharpen_amount").and_then(Value::as_f64) {
        recipe.detail.sharpen_amount = (v as f32).clamp(0.0, 150.0);
    }
    if let Some(v) = args.get("sharpen_radius").and_then(Value::as_f64) {
        recipe.detail.sharpen_radius = (v as f32).clamp(0.5, 3.0);
    }
    if let Some(v) = args.get("sharpen_detail").and_then(Value::as_f64) {
        recipe.detail.sharpen_detail = (v as f32).clamp(0.0, 100.0);
    }
    if let Some(v) = args.get("sharpen_masking").and_then(Value::as_f64) {
        recipe.detail.sharpen_masking = (v as f32).clamp(0.0, 100.0);
    }
    if let Some(v) = args.get("vignette_amount").and_then(Value::as_f64) {
        recipe.effects.vignette_amount = (v as f32).clamp(-100.0, 100.0);
    }
    if let Some(v) = args.get("vignette_highlights").and_then(Value::as_f64) {
        recipe.effects.vignette_highlights = (v as f32).clamp(0.0, 100.0);
    }
    if let Some(v) = args.get("grain_amount").and_then(Value::as_f64) {
        recipe.effects.grain_amount = (v as f32).clamp(0.0, 100.0);
    }
    if let Some(v) = args.get("vertical_keystone").and_then(Value::as_f64) {
        recipe.perspective.vertical = (v as f32).clamp(-100.0, 100.0);
    }
    if let Some(v) = args.get("horizontal_keystone").and_then(Value::as_f64) {
        recipe.perspective.horizontal = (v as f32).clamp(-100.0, 100.0);
    }
    if let Some(v) = args.get("auto_inscribe").and_then(Value::as_bool) {
        recipe.perspective.auto_inscribe = v;
    }
}

/// 单张 AI 暗房协作结果摘要。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiDarkroomReport {
    pub raw_path: PathBuf,
    pub model_id: String,
    pub answer: String,
    pub steps: usize,
    pub tool_calls: usize,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub executed_steps: Vec<AiExecutedStep>,
    pub final_recipe: AlbaEditRecipe,
    pub branch_count: usize,
}

/// 驱动任意云端/网关/本地执行器对单张真实 RAW 执行多轮视觉暗房协作（支持前台流式事件或无头静默）。
#[allow(clippy::too_many_arguments)]
pub async fn run_ai_darkroom_edit(
    raw_path: &Path,
    prompt: &str,
    slot: &ModelSlot,
    dev_opts: DevelopOptions,
    save_sidecar: bool,
    event_sink: Option<AgentEventSink>,
    cancel: CancellationToken,
) -> std::result::Result<AiDarkroomReport, LlmError> {
    run_ai_darkroom_edit_with_recipe(
        raw_path,
        None,
        prompt,
        slot,
        dev_opts,
        save_sidecar,
        event_sink,
        cancel,
    )
    .await
}

/// 从已有当前配方出发执行 AI 多轮暗房协作（保留用户此前已调参数，不覆盖归零）。
#[allow(clippy::too_many_arguments)]
pub async fn run_ai_darkroom_edit_with_recipe(
    raw_path: &Path,
    initial_recipe: Option<AlbaEditRecipe>,
    prompt: &str,
    slot: &ModelSlot,
    dev_opts: DevelopOptions,
    save_sidecar: bool,
    event_sink: Option<AgentEventSink>,
    cancel: CancellationToken,
) -> std::result::Result<AiDarkroomReport, LlmError> {
    let t0 = Instant::now();
    let initial = initial_recipe.unwrap_or_else(|| {
        AlbaEditRecipe::new(
            AssetId::new(raw_path.to_string_lossy().to_string()),
            crate::new_recipe_id("ai"),
        )
    });
    let executor = Arc::new(DarkroomToolExecutor::new(
        raw_path.to_path_buf(),
        initial,
        dev_opts,
        save_sidecar,
        slot.model_id.clone(),
    ));

    let mut session =
        AgentSession::from_slot(slot, executor.clone())?.with_system(DARKROOM_SYSTEM_PROMPT);
    session.max_steps = 8;
    if let Some(sink) = event_sink {
        session = session.with_events(sink, true);
    }

    let turn = session
        .run_turn(
            vec![ContentPart::text(format!(
                "请先调用 `inspect_photo` 观察原片与标定表，然后按要求进行白盒调修并验证效果。\n用户需求：{prompt}"
            ))],
            &cancel,
        )
        .await?;

    let state = executor.state.lock().expect("darkroom mutex");
    let final_recipe = state.branches[state.active_index].clone();
    Ok(AiDarkroomReport {
        raw_path: raw_path.to_path_buf(),
        model_id: slot.model_id.clone(),
        answer: turn.final_text,
        steps: turn.steps,
        tool_calls: turn.tool_calls,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        final_recipe,
        branch_count: state.branches.len(),
        executed_steps: state.executed_steps.clone(),
    })
}

/// 后台无头静默批量托管：扔进一整批 RAW，按检查点断点续跑，全自动看图调修与落盘 `.alba.json` 侧车。
#[allow(clippy::too_many_arguments)]
pub async fn run_ai_batch_folder(
    batch_id: &str,
    raw_paths: Vec<PathBuf>,
    prompt: &str,
    slot: &ModelSlot,
    checkpoint_path: &Path,
    log_dir: Option<PathBuf>,
    concurrency: usize,
    save_sidecar: bool,
    cancel: CancellationToken,
) -> std::result::Result<BatchReport, LlmError> {
    let checkpoint_dir = if !checkpoint_path.is_dir()
        && checkpoint_path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("json"))
    {
        checkpoint_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    } else {
        checkpoint_path
    };
    let store = Arc::new(JsonCheckpointStore::new(checkpoint_dir));
    let budget = alba_hostshare::evaluate_budget(&DevelopOptions::default().host_share);
    let concurrency = concurrency.clamp(1, budget.recommended_cpu_threads.clamp(1, 2));
    let prompt_owned = prompt.to_owned();
    let model_label = slot.model_id.clone();

    let mut job = AgentPhotoJob::new(
        slot,
        DARKROOM_SYSTEM_PROMPT,
        move |photo_id: &str| {
            vec![ContentPart::text(format!(
                "后台批修任务（照片：{photo_id}）。请先调用 `inspect_photo` 查看原片与标定表，再通过 `update_recipe` 调修并复查。\n目标：{prompt_owned}"
            ))]
        },
        move |photo_id: &str| {
            let path = PathBuf::from(photo_id);
            let initial = AlbaEditRecipe::new(
                AssetId::new(photo_id.to_owned()),
                crate::new_recipe_id("batch_ai"),
            );
            Arc::new(DarkroomToolExecutor::new(
                path,
                initial,
                DevelopOptions {
                    max_long_edge: Some(1536),
                    prefer_gpu: budget.allow_gpu_batch,
                    ..DevelopOptions::default()
                },
                save_sidecar,
                model_label.clone(),
            )) as Arc<dyn ToolExecutor>
        },
    )?
    .with_max_steps(6);

    if let Some(dir) = log_dir {
        job = job.with_log_dir(dir);
    }

    let photo_ids: Vec<String> = raw_paths
        .into_iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();

    BackgroundBatchRunner::new(batch_id, store)
        .with_concurrency(concurrency.max(1))
        .run(photo_ids, Arc::new(job), cancel)
        .await
}
