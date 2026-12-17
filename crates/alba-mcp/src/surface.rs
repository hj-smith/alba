//! `AlbaControlSurface`：暗房全权限操控面。由 `alba-app` 注入真实实现（同一条 Command Bus），
//! MCP 只负责把它翻译成工具。人在界面上能做的，外部大模型通过这里都能做。

use alba_catalog::{
    AlbumRecord, AssetRecord, ComparisonRecord, InspirationRecord, JobRecord, PresetRecord,
    RevisionNode,
};
use alba_model::{AlbaEditRecipe, Result};
use alba_review::Diagnostics;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 回收站范围。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    /// 只看在用的（默认）
    #[default]
    Live,
    /// 只看回收站
    Trashed,
    /// 全部
    All,
}

impl From<Scope> for alba_catalog::TrashScope {
    fn from(s: Scope) -> Self {
        match s {
            Scope::Live => Self::Live,
            Scope::Trashed => Self::Trashed,
            Scope::All => Self::All,
        }
    }
}

/// 图库筛选（列表与搜索共用）。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct CatalogQuery {
    /// 关键词：文件名 / 路径 / 相机 / 镜头 / 色标，空格分隔每个词都要命中
    pub query: Option<String>,
    /// 只看某个相册
    pub album_id: Option<String>,
    /// 最低星级 0…5
    pub min_rating: Option<i32>,
    /// 旗标：1 留用，0 未标，−1 排除
    pub flag: Option<i32>,
    pub color_label: Option<String>,
    pub scope: Scope,
    /// 最多返回几条（默认 50）
    pub limit: Option<u32>,
    pub offset: u32,
}

/// 批量改星级 / 旗标 / 色标，移进或移出回收站。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct CatalogUpdate {
    pub asset_ids: Vec<String>,
    pub rating: Option<i32>,
    pub flag: Option<i32>,
    pub color_label: Option<String>,
    /// true = 移进回收站，false = 从回收站找回（原片文件始终不动）
    pub trashed: Option<bool>,
}

/// 相册操作。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct AlbumAction {
    /// `list` / `create` / `update` / `trash` / `restore` / `add` / `remove`
    pub action: String,
    pub album_id: Option<String>,
    pub name: Option<String>,
    pub description: Option<String>,
    pub sort_order: Option<i64>,
    /// `add` / `remove` 用
    pub asset_ids: Vec<String>,
    /// `list` 用
    pub scope: Scope,
}

/// 读配方：给 `recipe_id` 读那一版，只给 `asset_id` 读当前版本；同时返回整棵分支树。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct RecipeGet {
    pub asset_id: Option<String>,
    pub recipe_id: Option<String>,
}

/// 读配方的结果。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecipeView {
    pub asset: AssetRecord,
    /// 当前读的这一版；照片还没有任何配方时为 `None`
    pub recipe: Option<AlbaEditRecipe>,
    pub tree: Vec<RevisionNode>,
}

/// 改配方：JSON Merge Patch（RFC 7386）作用于整份配方 JSON。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct RecipePatch {
    pub recipe_id: Option<String>,
    /// 只给照片时改当前版本；照片还没有配方会先建根版本
    pub asset_id: Option<String>,
    /// 例：`{"global":{"exposure_ev":0.3,"highlights":-40},"filters":[...],"luts":[...]}`；`null` 删除键；数组整体替换
    pub patch: Value,
    /// true = 不改原版本，先分出新支再改（默认 false）
    pub as_branch: bool,
    /// 新分支名
    pub label: Option<String>,
}

/// 分支。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct RecipeBranch {
    /// 从哪一版分（不给就用照片当前版本）
    pub from_recipe_id: Option<String>,
    pub asset_id: Option<String>,
    pub label: Option<String>,
    /// 分出后立即应用的补丁（同 alba_recipe_patch）
    pub patch: Option<Value>,
    /// 设为当前版本（默认 true）
    pub set_head: Option<bool>,
    /// 改为从这个预设出新支（模板参数套到照片上）
    pub preset_id: Option<String>,
}

/// 配方管理：设当前、进回收站、找回。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct RecipeAction {
    /// `set_head` / `trash` / `restore`
    pub action: String,
    pub recipe_id: String,
}

/// 看哪一版。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ReviewTarget {
    pub recipe_id: Option<String>,
    /// 只给照片则看当前版本
    pub asset_id: Option<String>,
    /// 拼图上的标签（默认用配方名）
    pub label: Option<String>,
}

/// 看图档位。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    /// 2×2 轻拼图，≤145 KB（默认，省上下文）
    #[default]
    Light,
    /// 每版一张，长边 1600 px
    Medium,
    /// 每版一张，长边 2560 px
    High,
}

/// 预览请求。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ReviewSheet {
    /// 1…4 个目标
    pub targets: Vec<ReviewTarget>,
    pub tier: Tier,
}

/// 裁片框（原图像素坐标，左上角为原点）。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct CropRequestBox {
    pub x: u32,
    pub y: u32,
    pub label: Option<String>,
}

/// 100% 裁片请求。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ReviewCrops {
    pub target: ReviewTarget,
    /// 每块边长 192 或 256（默认 192）
    pub tile_px: Option<u32>,
    /// 指定框（左上角坐标）
    pub boxes: Vec<CropRequestBox>,
    /// 自动选高光 / 暗部 / 主体三块（不给 boxes 时默认 true）
    pub auto: Option<bool>,
}

/// 编码好的图。
#[derive(Debug, Clone)]
pub struct EncodedImage {
    pub mime: String,
    pub bytes: Vec<u8>,
}

/// 看图结果：元数据 + 图。
#[derive(Debug, Clone)]
pub struct ReviewOutput {
    pub meta: Value,
    pub images: Vec<EncodedImage>,
}

/// 诊断结果。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticsView {
    pub recipe_id: String,
    pub width_px: u32,
    pub height_px: u32,
    pub diagnostics: Diagnostics,
    pub summary_zh: String,
}

/// 预设检索。给 `preset_id` 时返回那一条（带完整配方模板）。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct PresetQuery {
    pub preset_id: Option<String>,
    /// 名称 / 系列 / 标签 / 场景关键词
    pub query: Option<String>,
    /// `xmp` / `cube` / `creative_recipe` / `user`
    pub kind: Option<String>,
    pub tag: Option<String>,
    pub scene: Option<String>,
    pub favorite_only: bool,
    pub include_duplicates: bool,
    pub scope: Scope,
    /// 默认 20
    pub limit: Option<u32>,
    pub offset: u32,
}

/// 灵感检索。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct InspirationQuery {
    pub query: Option<String>,
    /// 向量（如 SigLIP-2），按余弦相似度排序
    pub vector: Option<Vec<f32>>,
    pub scope: Scope,
    /// 默认 20
    pub limit: Option<u32>,
}

/// 新增灵感：给本机图片路径或 base64 图片字节。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct InspirationAdd {
    pub image_path: Option<String>,
    pub image_base64: Option<String>,
    pub title: String,
    /// 来源网址或说明
    pub source: String,
    pub tags: Vec<String>,
    /// 风格卡片（任意 JSON：色调、影调、氛围、参考参数……）
    pub style_card: Value,
    pub embedding: Option<Vec<f32>>,
    pub embedding_model: String,
    pub note: String,
}

/// 记一次几选一。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct TasteChoice {
    /// 场景桶：landscape / forest_water / night / portrait / architecture / aerial / 任意自定义
    pub scene: String,
    pub chosen_recipe_id: String,
    pub rejected_recipe_ids: Vec<String>,
    pub note: String,
}

/// 提交后台作业。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct JobSubmit {
    /// 例：`export` / `auto_edit` / `cull` / `batch_preset`
    pub kind: String,
    /// 作业说明（目标原片、参数、导出格式……）
    pub spec: Value,
    pub total: Option<u64>,
}

/// 查作业：给 `job_id` 查一个，否则按条件列。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct JobQuery {
    pub job_id: Option<String>,
    pub status: Option<String>,
    pub kind: Option<String>,
    pub scope: Scope,
    pub limit: Option<u32>,
}

/// 超人类 AI 程序化算子执行请求（3D RBF 流形 / 4D 空间色场 / 2.5D 虚拟重打光 / 丁达尔光束 / Halation / Pro-Mist / 5 频段雕塑 / 像素 VM）。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct AiProgramRequest {
    /// 可选图库 asset_id（会自动解析原片路径并可把 ai_program 持久化到新分支配方）
    pub asset_id: Option<String>,
    /// 或直接指定磁盘 RAW / 图像路径
    pub file_path: Option<String>,
    /// `alba_ai_ops::AiProgram` JSON 对象
    pub ai_program: Value,
    /// 可选输出路径（不填则只返回元信息与预览）
    pub output_path: Option<String>,
    /// 预览长边上限（默认 1600）
    pub max_edge: Option<u32>,
    /// 是否自动写入 .alba.json 侧车
    pub save_sidecar: bool,
}

/// 「千图千面」异质化高速并行批修请求。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct HeteroBatchRequest {
    /// 输入 RAW 目录
    pub folder: String,
    /// 输出成片目录
    pub output_dir: String,
    /// 多样性强度 0.0..=1.0（默认 0.85）
    pub diversity: Option<f32>,
    /// 品味冷暖倾向 -1.0..=1.0
    pub taste_warmth: Option<f32>,
    /// 品味反差倾向 -1.0..=1.0
    pub taste_contrast: Option<f32>,
    /// 品味氛围倾向 -1.0..=1.0
    pub taste_atmosphere: Option<f32>,
    /// 输出长边上限（默认 2048）
    pub max_edge: Option<u32>,
    /// 最多处理张数
    pub limit: Option<usize>,
    /// 是否同步写入 .alba.json
    pub save_sidecar: Option<bool>,
}

/// 4 阶 11 算子纯 Rust 多图融合请求。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct HyperComposeToolRequest {
    /// `grid` / `hstrip` / `vstrip` / `story` / `double_exposure` / `freeform` / `focus_stack` /
    /// `star_trails` / `nd1000` / `time_slice` / `strobe` / `super_fusion` / `super_res` /
    /// `retarget` / `best_moment` / `material_transfer` / `multi_style` / `parallax`
    pub operation: String,
    /// 输入原片或图片路径列表（顺序即主/辅/参考顺序）
    pub file_paths: Vec<String>,
    /// 输出文件路径（parallax 为输出目录）
    pub output_path: String,
    pub mode: Option<String>,
    pub rows: Option<u32>,
    pub cols: Option<u32>,
    pub gap_px: Option<u32>,
    pub padding_px: Option<u32>,
    pub corner_radius_px: Option<f32>,
    pub title: Option<String>,
    pub watermark: Option<String>,
    pub strength: Option<f32>,
    pub direction: Option<String>,
    pub target_width: Option<u32>,
    pub target_height: Option<u32>,
    pub num_frames: Option<usize>,
    pub max_edge: Option<u32>,
}

/// 专业多帧计算摄影请求（HDR / 全景接片 / Sigma 降噪堆栈）。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ComputationalMergeToolRequest {
    /// `hdr` / `panorama` / `stack`
    pub kind: String,
    pub file_paths: Vec<String>,
    pub output_path: String,
    pub max_edge: Option<u32>,
}

/// 专业出版/HDR/VFX 格式导出请求（JPEG / TIFF16 / PNG16 / WebP / PSD16 / AVIF 8·10-bit P3·PQ·HLG / OpenEXR 16F·32F）。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ProExportToolRequest {
    pub asset_id: Option<String>,
    pub file_path: Option<String>,
    pub output_path: String,
    /// `jpeg` / `tiff16` / `png16` / `webp` / `psd16` / `avif` / `avif10` / `avif-pq` / `avif-hlg` / `exr` / `exr32`
    #[schemars(schema_with = "export_format_schema")]
    pub format: String,
    /// `srgb` / `display-p3` / `adobe-rgb` / `prophoto`
    pub color_space: Option<String>,
    pub quality: Option<u8>,
    pub long_edge_px: Option<u32>,
}

fn export_format_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({"type":"string","enum":alba_app::pro_ops::EXPORT_FORMAT_NAMES})
}

/// MasterLab 光学物理/逆向调色/组图策展/软打样请求。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct MasterLabToolRequest {
    /// `"optical_lab"` / `"reverse_grade"` / `"series_continuity"` / `"curate_story"` / `"soft_proof"` / `"ultra_hdr"`
    pub action: String,
    /// 输入原片或参考图列表
    pub file_paths: Vec<String>,
    /// 可选输出路径
    pub output_path: Option<String>,
    /// 胶片预设 / 软打样目标色域（如 `"portra400"` / `"velvia50"` / `"cinestill800t"` / `"hp5"` / `"alba_dawn200"` / `"srgb"` / `"display-p3"` / `"adobe-rgb"` / `"print"`）
    pub preset_or_target: Option<String>,
    /// 可选完整 `OpticalLabConfig` JSON 覆盖
    pub optical_config: Option<Value>,
    /// 策展目标张数
    pub target_count: Option<usize>,
    /// 是否自动写入 `.alba.json`
    pub save_sidecar: bool,
    pub max_edge: Option<u32>,
}

/// 统一确定性 `.alba-flow.json` 工作流执行请求（与桌面端/CLI/热文件夹 100% 同像素）。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct RunWorkflowToolRequest {
    /// `.alba-flow.json` 文件路径，或直接传入 `workflow_json`
    pub flow_path: Option<String>,
    pub workflow_json: Option<Value>,
    pub file_path: String,
    pub output_path: String,
    pub long_edge_px: Option<u32>,
    pub save_sidecar: Option<bool>,
}

/// 暗房操控面。全部同步方法；MCP 层放进阻塞线程池调用。
pub trait AlbaControlSurface: Send + Sync + 'static {
    fn catalog_list(&self, q: &CatalogQuery) -> Result<Vec<AssetRecord>>;
    fn catalog_update(&self, u: &CatalogUpdate) -> Result<Vec<AssetRecord>>;
    fn album_manage(&self, a: &AlbumAction) -> Result<Vec<AlbumRecord>>;
    fn recipe_get(&self, g: &RecipeGet) -> Result<RecipeView>;
    fn recipe_patch(&self, p: &RecipePatch) -> Result<AlbaEditRecipe>;
    fn recipe_branch(&self, b: &RecipeBranch) -> Result<AlbaEditRecipe>;
    fn recipe_manage(&self, a: &RecipeAction) -> Result<RecipeView>;
    fn review_sheet(&self, s: &ReviewSheet) -> Result<ReviewOutput>;
    fn review_crops(&self, c: &ReviewCrops) -> Result<ReviewOutput>;
    fn review_diagnostics(&self, t: &ReviewTarget) -> Result<DiagnosticsView>;
    fn presets_search(&self, q: &PresetQuery) -> Result<Vec<PresetRecord>>;
    fn inspirations_search(&self, q: &InspirationQuery) -> Result<Vec<InspirationRecord>>;
    fn inspirations_add(&self, a: &InspirationAdd) -> Result<InspirationRecord>;
    fn taste_record_choice(&self, c: &TasteChoice) -> Result<ComparisonRecord>;
    fn jobs_submit(&self, j: &JobSubmit) -> Result<JobRecord>;
    fn jobs_status(&self, q: &JobQuery) -> Result<Vec<JobRecord>>;

    /// 查询图库资产在磁盘上的真实原片路径（可选实现）。
    fn asset_source_path(&self, _asset_id: &str) -> Result<Option<std::path::PathBuf>> {
        Ok(None)
    }

    /// 执行超人类 AI 程序化算子并可选落盘与保存侧车。
    fn ai_program_apply(&self, req: &AiProgramRequest) -> Result<Value> {
        use std::path::PathBuf;
        let program: alba_app::AiProgram = serde_json::from_value(req.ai_program.clone())
            .map_err(|e| alba_model::AlbaError::Unsupported(format!("无效 AiProgram JSON：{e}")))?;
        let (path, recipe) = if let Some(aid) = &req.asset_id {
            let view = self.recipe_get(&RecipeGet {
                asset_id: Some(aid.clone()),
                recipe_id: None,
            })?;
            let p = self
                .asset_source_path(aid)?
                .or_else(|| req.file_path.as_ref().map(PathBuf::from))
                .ok_or_else(|| {
                    alba_model::AlbaError::NotFound(format!("照片 {aid} 未登记原片磁盘路径"))
                })?;
            let r = view.recipe.unwrap_or_else(|| {
                AlbaEditRecipe::new(
                    view.asset.asset_id.clone(),
                    alba_app::new_recipe_id("mcp_ai"),
                )
            });
            (p, r)
        } else if let Some(fp) = &req.file_path {
            (
                PathBuf::from(fp),
                alba_app::branch_from_head(std::path::Path::new(fp), "mcp_ai")?,
            )
        } else {
            return Err(alba_model::AlbaError::Unsupported(
                "必须提供 asset_id 或 file_path".into(),
            ));
        };
        let run = alba_app::apply_ai_program_to_file(
            &path,
            &recipe,
            &program,
            req.max_edge.or(Some(1600)),
            req.output_path.as_deref().map(std::path::Path::new),
            req.save_sidecar,
        )?;
        Ok(serde_json::json!({
            "source": path.display().to_string(),
            "active_stages": run.active_stages,
            "width": run.width,
            "height": run.height,
            "elapsed_ms": run.elapsed_ms,
            "output_path": run.output_path,
            "sidecar_saved": run.sidecar_saved,
        }))
    }

    /// 执行目录级「千图千面」高速异质化并行批修。
    fn hetero_batch(&self, req: &HeteroBatchRequest) -> Result<Value> {
        let taste = alba_app::TasteBias {
            warmth: req.taste_warmth.unwrap_or(0.0).clamp(-1.0, 1.0),
            contrast: req.taste_contrast.unwrap_or(0.0).clamp(-1.0, 1.0),
            atmosphere: req.taste_atmosphere.unwrap_or(0.3).clamp(-1.0, 1.0),
        };
        let rep = alba_app::run_hetero_batch_raws(
            std::path::Path::new(&req.folder),
            std::path::Path::new(&req.output_dir),
            taste,
            req.diversity.unwrap_or(0.85).clamp(0.0, 1.0),
            req.max_edge.unwrap_or(2048),
            req.limit,
            req.save_sidecar.unwrap_or(true),
        )?;
        serde_json::to_value(rep)
            .map_err(|e| alba_model::AlbaError::Render(format!("序列化批修报告失败：{e}")))
    }

    /// 执行 4 阶 11 算子纯 Rust 多图融合。
    fn hypercompose(&self, req: &HyperComposeToolRequest) -> Result<Value> {
        use std::path::{Path, PathBuf};
        let paths: Vec<PathBuf> = req.file_paths.iter().map(PathBuf::from).collect();
        if paths.is_empty() {
            return Err(alba_model::AlbaError::Unsupported(
                "file_paths 不能为空".into(),
            ));
        }
        let out = Path::new(&req.output_path);
        let op = req.operation.to_ascii_lowercase();
        if op == "parallax" {
            let res = alba_app::compose_depth_parallax(
                &paths[0],
                out,
                req.num_frames.unwrap_or(8),
                req.max_edge,
            )?;
            return Ok(serde_json::json!({
                "output_dir": res.output_dir,
                "frame_count": res.frame_paths.len(),
                "frame_paths": res.frame_paths,
                "width": res.width,
                "height": res.height,
                "unfilled_hole_ratio": res.unfilled_hole_ratio,
                "elapsed_ms": res.elapsed_ms,
            }));
        }
        let res = match op.as_str() {
            "grid" | "hstrip" | "vstrip" => alba_app::compose_simple_grid(
                &paths,
                out,
                req.mode.as_deref().unwrap_or(&op),
                req.rows.unwrap_or(2),
                req.cols.unwrap_or(2),
                req.gap_px.unwrap_or(if op == "grid" { 16 } else { 0 }),
                req.padding_px.unwrap_or(if op == "grid" { 24 } else { 0 }),
                req.corner_radius_px.unwrap_or(0.0),
                true,
                req.max_edge,
            )?,
            "story" => alba_app::compose_story_collage(
                &paths,
                out,
                req.mode.as_deref().unwrap_or("polaroid"),
                req.title.as_deref().unwrap_or("ALBA EDITION"),
                req.watermark.as_deref(),
                req.target_width.unwrap_or(2000),
                0.28,
                req.max_edge,
            )?,
            "double_exposure" => {
                if paths.len() < 2 {
                    return Err(alba_model::AlbaError::Unsupported("需要 2 张照片".into()));
                }
                alba_app::compose_double_exposure(
                    &paths[0],
                    &paths[1],
                    out,
                    req.mode.as_deref().unwrap_or("screen"),
                    req.strength.unwrap_or(0.85),
                    req.max_edge,
                )?
            }
            "freeform" => {
                if paths.len() < 2 {
                    return Err(alba_model::AlbaError::Unsupported(
                        "至少需要 2 张照片".into(),
                    ));
                }
                alba_app::compose_freeform_layers(
                    &paths[0],
                    &paths[1..],
                    out,
                    req.strength.unwrap_or(0.45),
                    5,
                    req.max_edge,
                )?
            }
            "focus_stack" => alba_app::compose_focus_stack(&paths, out, req.max_edge)?,
            "star_trails" | "nd1000" | "time_slice" | "strobe" | "temporal" => {
                alba_app::compose_temporal_blend(
                    &paths,
                    out,
                    req.mode.as_deref().unwrap_or(&op),
                    req.direction.as_deref().unwrap_or("left_to_right"),
                    req.max_edge,
                )?
            }
            "super_fusion" => {
                if paths.len() < 2 {
                    return Err(alba_model::AlbaError::Unsupported(
                        "需要高清原片 + 低清生成图".into(),
                    ));
                }
                alba_app::compose_generative_super_fusion(
                    &paths[0],
                    &paths[1],
                    out,
                    req.strength.unwrap_or(0.95),
                    0.25,
                    req.max_edge,
                )?
            }
            "super_res" => alba_app::compose_super_res(&paths, out, req.max_edge)?,
            "retarget" => alba_app::compose_retarget(
                &paths[0],
                out,
                req.target_width.unwrap_or(1600),
                req.target_height.unwrap_or(900),
                req.max_edge,
            )?,
            "best_moment" => alba_app::compose_best_moment(&paths, out, req.max_edge)?,
            "material_transfer" => {
                if paths.len() < 2 {
                    return Err(alba_model::AlbaError::Unsupported(
                        "需要主图 + 材质图".into(),
                    ));
                }
                alba_app::compose_material_transfer(
                    &paths[0],
                    &paths[1],
                    out,
                    req.mode.as_deref().unwrap_or("combined"),
                    req.strength.unwrap_or(0.75),
                    req.max_edge,
                )?
            }
            "multi_style" => {
                if paths.len() < 2 {
                    return Err(alba_model::AlbaError::Unsupported(
                        "需要源图 + 参考图".into(),
                    ));
                }
                alba_app::compose_multi_ref_style(
                    &paths[0],
                    &paths[1..],
                    &[],
                    out,
                    req.strength.unwrap_or(0.85),
                    req.max_edge,
                )?
            }
            other => {
                return Err(alba_model::AlbaError::Unsupported(format!(
                    "不支持的多图融合算子：{other}"
                )));
            }
        };
        Ok(serde_json::json!({
            "output_path": res.output_path,
            "width": res.width,
            "height": res.height,
            "elapsed_ms": res.elapsed_ms,
            "summary": res.summary,
        }))
    }

    /// 执行多帧计算摄影（HDR / 全景接片 / Sigma 降噪堆栈）。
    fn computational_merge(&self, req: &ComputationalMergeToolRequest) -> Result<Value> {
        use std::path::{Path, PathBuf};
        let paths: Vec<PathBuf> = req.file_paths.iter().map(PathBuf::from).collect();
        let out = Path::new(&req.output_path);
        let res = match req.kind.to_ascii_lowercase().as_str() {
            "hdr" => alba_app::merge_raws_hdr(&paths, out, req.max_edge)?,
            "panorama" | "pano" => alba_app::stitch_raws_panorama(&paths, out, req.max_edge)?,
            "stack" | "denoise" => alba_app::stack_raws_denoise(
                &paths,
                out,
                alba_app::StackMode::SIGMA_CLIPPED,
                req.max_edge,
            )?,
            other => {
                return Err(alba_model::AlbaError::Unsupported(format!(
                    "不支持的合成类型：{other}"
                )));
            }
        };
        Ok(serde_json::json!({
            "output_path": res.output_path,
            "width": res.width,
            "height": res.height,
            "elapsed_ms": res.elapsed_ms,
            "summary": res.summary,
        }))
    }

    /// 专业多格式导出（PSD16 / AVIF 10-bit PQ·HLG·P3 / OpenEXR 16F·32F / TIFF16 / PNG / JPEG）。
    fn pro_export(&self, req: &ProExportToolRequest) -> Result<Value> {
        alba_app::pro_ops::normalize_format(&req.format)?;
        use std::path::{Path, PathBuf};
        let (path, recipe) = if let Some(aid) = &req.asset_id {
            let view = self.recipe_get(&RecipeGet {
                asset_id: Some(aid.clone()),
                recipe_id: None,
            })?;
            let p = self
                .asset_source_path(aid)?
                .or_else(|| req.file_path.as_ref().map(PathBuf::from))
                .ok_or_else(|| {
                    alba_model::AlbaError::NotFound(format!("照片 {aid} 未登记原片磁盘路径"))
                })?;
            let r = view.recipe.unwrap_or_else(|| {
                AlbaEditRecipe::new(
                    view.asset.asset_id.clone(),
                    alba_app::new_recipe_id("mcp_exp"),
                )
            });
            (p, r)
        } else if let Some(fp) = &req.file_path {
            (
                PathBuf::from(fp),
                alba_app::branch_from_head(std::path::Path::new(fp), "mcp_exp")?,
            )
        } else {
            return Err(alba_model::AlbaError::Unsupported(
                "必须提供 asset_id 或 file_path".into(),
            ));
        };
        let domain = match req
            .color_space
            .as_deref()
            .unwrap_or("srgb")
            .to_ascii_lowercase()
            .as_str()
        {
            "display-p3" | "display_p3" | "displayp3" | "p3" => alba_model::ColorDomain::DisplayP3,
            "adobe-rgb" | "adobe_rgb" | "adobergb" => alba_model::ColorDomain::AdobeRgb,
            "prophoto" | "prophoto-rgb" | "prophoto_rgb" | "prophotorgb" => {
                alba_model::ColorDomain::ProPhotoRgb
            }
            "srgb" => alba_model::ColorDomain::Srgb,
            s => {
                return Err(alba_model::AlbaError::Unsupported(format!(
                    "未知目标色域 {s}"
                )));
            }
        };
        let dev_opts = alba_app::DevelopOptions {
            prefer_gpu: true,
            output_domain: domain,
            ..Default::default()
        };
        let (written, w, h, elapsed_ms) = alba_app::export_raw_pro(
            &path,
            &recipe,
            Path::new(&req.output_path),
            &dev_opts,
            &req.format,
            req.quality.unwrap_or(92),
            req.long_edge_px,
        )?;
        Ok(serde_json::json!({
            "output_path": written,
            "format": req.format,
            "width": w,
            "height": h,
            "elapsed_ms": elapsed_ms,
        }))
    }

    /// 调用 MasterLab：三层银盐胶片化学 / 线性光圈散景 / 变形炫光 / DeepReverseGrade 逆向拆解 / 组图连续性 / 自动故事策展 / 实时软打样 / Ultra HDR 导出。
    fn masterlab_run(&self, req: &MasterLabToolRequest) -> Result<Value> {
        use std::path::{Path, PathBuf};
        let paths: Vec<PathBuf> = req.file_paths.iter().map(PathBuf::from).collect();
        if paths.is_empty() {
            return Err(alba_model::AlbaError::Unsupported(
                "file_paths 不能为空".into(),
            ));
        }
        match req.action.to_ascii_lowercase().as_str() {
            "optical_lab" | "film" | "bokeh" | "flare" => {
                let mut cfg: alba_app::OpticalLabConfig = match &req.optical_config {
                    Some(v) => serde_json::from_value(v.clone()).map_err(|e| {
                        alba_model::AlbaError::Unsupported(format!("无效 optical_config：{e}"))
                    })?,
                    None => alba_app::OpticalLabConfig {
                        film_enabled: true,
                        film_preset: req
                            .preset_or_target
                            .clone()
                            .unwrap_or_else(|| "alba_dawn200".into()),
                        ..Default::default()
                    },
                };
                if cfg.is_empty() {
                    cfg.film_enabled = true;
                }
                let base = alba_app::branch_from_head(&paths[0], "mcp_opt")?;
                let res = alba_app::run_optical_lab_file(
                    &paths[0],
                    &base,
                    &cfg,
                    req.max_edge.or(Some(1600)),
                    req.output_path.as_deref().map(Path::new),
                    req.save_sidecar,
                )?;
                Ok(serde_json::json!({
                    "summary": res.summary,
                    "width": res.width,
                    "height": res.height,
                    "elapsed_ms": res.elapsed_ms,
                    "output_path": res.output_path,
                    "sidecar_saved": res.sidecar_saved,
                }))
            }
            "reverse_grade" => {
                let rep = alba_app::reverse_grade_from_path(
                    &paths[0],
                    paths.get(1).map(PathBuf::as_path),
                )?;
                Ok(serde_json::json!({
                    "summary": rep.summary,
                    "paired": rep.paired,
                    "fit_delta_e": rep.fit_delta_e,"palette_hex":rep.palette_hex,"residual_delta_e":rep.residual_delta_e,
                    "compact": alba_app::reversed_report_to_compact_json(&rep),
                    "recipe": rep.recipe,
                }))
            }
            "series_continuity" => {
                let rep = alba_app::harmonize_series_files(&paths, None, req.save_sidecar)?;
                serde_json::to_value(rep)
                    .map_err(|e| alba_model::AlbaError::Render(format!("序列化失败：{e}")))
            }
            "curate_story" => {
                let story = alba_app::curate_story_files(
                    &paths,
                    req.target_count.unwrap_or_else(|| paths.len().min(9)),
                )?;
                serde_json::to_value(story)
                    .map_err(|e| alba_model::AlbaError::Render(format!("序列化失败：{e}")))
            }
            "soft_proof" => {
                let recipe = alba_app::branch_from_head(&paths[0], "mcp_proof")?;
                let res = alba_app::soft_proof_file(
                    &paths[0],
                    &recipe,
                    req.preset_or_target.as_deref().unwrap_or("print"),
                    req.max_edge.or(Some(1440)),
                )?;
                let written = req
                    .output_path
                    .as_deref()
                    .map(|p| {
                        alba_app::write_bytes_noclobber(Path::new(p), &res.warning_overlay_jpeg)
                    })
                    .transpose()?;
                Ok(serde_json::json!({
                    "output_path":written,
                    "target": res.target,
                    "width": res.width,
                    "height": res.height,
                    "out_of_gamut_pixels": res.out_of_gamut_pixels,
                    "out_of_gamut_ratio": res.out_of_gamut_ratio,
                    "max_delta_e": res.max_delta_e,
                    "mean_delta_e_oog": res.mean_delta_e_oog,
                    "black_clipped_ratio": res.black_clipped_ratio,
                    "elapsed_ms": res.elapsed_ms,
                }))
            }
            "ultra_hdr" | "ultrahdr" => {
                let out = req.output_path.as_deref().ok_or_else(|| {
                    alba_model::AlbaError::Unsupported("ultra_hdr 需指定 output_path".into())
                })?;
                let recipe = alba_app::branch_from_head(&paths[0], "mcp_uhdr")?;
                let (written, w, h, peak, ms) = alba_app::export_ultra_hdr_raw(
                    &paths[0],
                    &recipe,
                    Path::new(out),
                    &alba_app::DevelopOptions::default(),
                    94,
                    req.max_edge,
                )?;
                Ok(serde_json::json!({
                    "output_path": written,
                    "width": w,
                    "height": h,
                    "peak_hdr_luminance": peak,
                    "elapsed_ms": ms,
                }))
            }
            other => Err(alba_model::AlbaError::Unsupported(format!(
                "不支持的 MasterLab 操作：{other}"
            ))),
        }
    }

    /// 四端统一确定性 `.alba-flow.json` 工作流执行。
    fn run_flow(&self, req: &RunWorkflowToolRequest) -> Result<Value> {
        use std::path::Path;
        let flow = if let Some(val) = &req.workflow_json {
            serde_json::from_value::<alba_app::AlbaWorkflow>(val.clone()).map_err(|e| {
                alba_model::AlbaError::Decode(format!("解析 workflow_json 失败：{e}"))
            })?
        } else if let Some(p) = &req.flow_path {
            alba_app::AlbaWorkflow::load_file(Path::new(p))?
        } else {
            alba_app::AlbaWorkflow::default()
        };
        let out = alba_app::run_workflow_on_file(
            &flow,
            Path::new(&req.file_path),
            Path::new(&req.output_path),
            req.long_edge_px,
            req.save_sidecar.unwrap_or(true),
        )?;
        serde_json::to_value(out)
            .map_err(|e| alba_model::AlbaError::Render(format!("序列化失败：{e}")))
    }
}
