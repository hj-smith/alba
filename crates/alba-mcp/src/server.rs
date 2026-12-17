//! rmcp 服务端：工具表 + 分发。每个工具的参数结构自动生成 JSON Schema；
//! 调用放进阻塞线程池，错误以工具结果（`isError: true` + 中文原因）返回给调用方，不吞。

use std::sync::Arc;

use base64::Engine as _;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
    ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
    ToolAnnotations,
};
use rmcp::service::RequestContext;
use rmcp::{ErrorData, RoleServer, ServerHandler};
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::surface::*;

/// 全部工具名（`tools/list` 顺序）。
pub const TOOL_NAMES: [&str; 25] = [
    "alba_catalog_list",
    "alba_catalog_search",
    "alba_catalog_update",
    "alba_album_manage",
    "alba_recipe_get",
    "alba_recipe_patch",
    "alba_recipe_branch",
    "alba_recipe_manage",
    "alba_review_sheet",
    "alba_review_crops",
    "alba_review_diagnostics",
    "alba_presets_search",
    "alba_inspirations_search",
    "alba_inspirations_add",
    "alba_taste_record_choice",
    "alba_jobs_submit",
    "alba_jobs_status",
    "alba_ai_program_apply",
    "alba_hetero_batch",
    "alba_hypercompose",
    "alba_computational_merge",
    "alba_pro_export",
    "alba_masterlab_run",
    "alba_run_flow",
    "alba_server_info",
];

const INSTRUCTIONS: &str = "Alba（晨曦）暗房：你和用户拥有同样的全部权限。\
先用 alba_catalog_list / alba_catalog_search 找照片，alba_recipe_get 读当前配方与分支树；\
alba_review_sheet（默认 2×2 轻拼图 ≤145 KB）看效果，alba_review_crops 看 100% 无损裁片，alba_review_diagnostics 读 R/G/B 分通道溢出与死黑；\
alba_recipe_patch 用 JSON Merge Patch 改任意参数（白盒滑块、曲线、HSL、色轮、局部滤镜、语义蒙版、LUT），alba_recipe_branch 建分支或从预设出新支；\
删除只进回收站，随时可找回。";

fn tool<T: JsonSchema + 'static>(name: &'static str, desc: &'static str, read_only: bool) -> Tool {
    Tool::new(name, desc, Arc::new(serde_json::Map::new()))
        .with_input_schema::<T>()
        .with_annotations(
            ToolAnnotations::new()
                .read_only(read_only)
                .destructive(false)
                .open_world(false),
        )
}

fn all_tools() -> Vec<Tool> {
    vec![
        tool::<CatalogQuery>(
            "alba_catalog_list",
            "列图库照片：按相册、最低星级、旗标、色标、回收站筛选，分页。",
            true,
        ),
        tool::<CatalogQuery>(
            "alba_catalog_search",
            "按关键词搜图库（文件名、路径、相机、镜头、色标），其余筛选同 list。",
            true,
        ),
        tool::<CatalogUpdate>(
            "alba_catalog_update",
            "批量打星级 / 旗标 / 色标，或把照片移进、移出回收站（原片文件不动）。",
            false,
        ),
        tool::<AlbumAction>(
            "alba_album_manage",
            "相册：list / create（可重名）/ update 改名改说明 / trash / restore / add / remove 照片。",
            false,
        ),
        tool::<RecipeGet>(
            "alba_recipe_get",
            "读配方全部白盒参数（全局滑块、曲线、HSL、色轮、裁切、局部滤镜、语义蒙版、LUT）与整棵分支树。",
            true,
        ),
        tool::<RecipePatch>(
            "alba_recipe_patch",
            "用 JSON Merge Patch 改配方任意字段；as_branch=true 先分支再改，原版本不动。",
            false,
        ),
        tool::<RecipeBranch>(
            "alba_recipe_branch",
            "从任一版分出新支（可附带补丁），或给 preset_id 从预设出新支；默认设为当前版本。",
            false,
        ),
        tool::<RecipeAction>(
            "alba_recipe_manage",
            "配方：set_head 设为当前 / trash 进回收站 / restore 找回。",
            false,
        ),
        tool::<ReviewSheet>(
            "alba_review_sheet",
            "看图：light=2×2 轻拼图（1120×810，≤145 KB，角标 A–D）；medium=每版长边 1600；high=每版长边 2560。",
            true,
        ),
        tool::<ReviewCrops>(
            "alba_review_crops",
            "100% 原生裁片（192/256 px，无损 WebP，原图坐标 box）；可指定坐标，也可自动选高光 / 暗部 / 主体。",
            true,
        ),
        tool::<ReviewTarget>(
            "alba_review_diagnostics",
            "全分辨率读数：场景线性 R/G/B >1.0、<0 占比；输出 sRGB R/G/B ≥254、三通道全白、≤2 死黑占比；亮度直方图。",
            true,
        ),
        tool::<PresetQuery>(
            "alba_presets_search",
            "查预设库（937 条存量 XMP/CUBE、6 套创意起点、用户预设）；给 preset_id 返回完整配方模板。",
            true,
        ),
        tool::<InspirationQuery>(
            "alba_inspirations_search",
            "查灵感基因库：关键词（标题/标签/风格卡片）或向量余弦相似度。",
            true,
        ),
        tool::<InspirationAdd>(
            "alba_inspirations_add",
            "加灵感：本机图片路径或 base64；按字节 sha256 绑定 512 px 无损 WebP 缩略图、向量与风格卡片。",
            false,
        ),
        tool::<TasteChoice>(
            "alba_taste_record_choice",
            "记一次几选一偏好（选中 1 版、落选若干版），品味引擎据此学习。",
            false,
        ),
        tool::<JobSubmit>(
            "alba_jobs_submit",
            "提交后台批处理 / 导出作业（排队，断点续跑）。",
            false,
        ),
        tool::<JobQuery>("alba_jobs_status", "查作业进度、断点、结果。", true),
        tool::<AiProgramRequest>(
            "alba_ai_program_apply",
            "执行超人类 AI 程序化算子（3D RBF 色彩流形 / 2.5D 虚拟重打光 / 丁达尔光束 / Halation 红晕 / Pro-Mist 黑柔 / 5 频段雕塑 / 沙盒像素 VM），超越常规滑块上限。",
            false,
        ),
        tool::<HeteroBatchRequest>(
            "alba_hetero_batch",
            "对整个 RAW 目录执行「千图千面」高速多核并行异质化批修（每张图独一无二的风格意图与 AiProgram）。",
            false,
        ),
        tool::<HyperComposeToolRequest>(
            "alba_hypercompose",
            "4 阶 11 算子纯 Rust 多图融合：九宫格/长图/EXIF相框/双重曝光/多图金字塔无痕拼贴/景深堆栈/星轨·ND1000·时光切片·频闪/生成式高频超融/手持2×超分/内容感知改画幅/黄金瞬间/跨材质眩光迁移/多参考风格混酿/3D微视差。",
            false,
        ),
        tool::<ComputationalMergeToolRequest>(
            "alba_computational_merge",
            "专业多帧计算摄影：HDR 包围曝光合成、广角全景接片、多帧 Sigma 降噪堆栈。",
            false,
        ),
        tool::<ProExportToolRequest>(
            "alba_pro_export",
            "专业出版/VFX/HDR 导出：支持 JPEG / TIFF16 / PNG16 / WebP / PSD16 / AVIF 8·10-bit (sRGB·Display-P3·PQ·HLG) / OpenEXR 16F·32F / Ultra HDR Gain Map JPEG。",
            false,
        ),
        tool::<MasterLabToolRequest>(
            "alba_masterlab_run",
            "次世代光学与美学大师实验室：三层银盐胶片化学 / 线性光圈散景 / 2×变形炫光 / DeepReverseGrade 逆向拆解参考图 / 跨机位组图光影连续性 / 叙事自动策展 / 实时印刷软打样 / ISO 21496-1 Ultra HDR 增益图。",
            false,
        ),
        tool::<RunWorkflowToolRequest>(
            "alba_run_flow",
            "按统一确定性 `.alba-flow.json` 工作流（含白盒+后期+AiProgram+光学胶片）执行显影导出，四端 100% 同像素。",
            false,
        ),
        tool::<Empty>("alba_server_info", "服务版本与工具清单。", true),
    ]
}

/// 无参数。
#[derive(Debug, Default, serde::Deserialize, JsonSchema)]
pub struct Empty {}

/// Alba MCP 服务。
pub struct AlbaMcpServer<S: AlbaControlSurface> {
    surface: Arc<S>,
    tools: Vec<Tool>,
}

impl<S: AlbaControlSurface> AlbaMcpServer<S> {
    pub fn new(surface: Arc<S>) -> Self {
        Self {
            surface,
            tools: all_tools(),
        }
    }

    pub fn tools(&self) -> &[Tool] {
        &self.tools
    }

    async fn run<Req, Out, F>(&self, args: Value, f: F) -> CallToolResult
    where
        Req: DeserializeOwned + Send + 'static,
        Out: Serialize + Send + 'static,
        F: FnOnce(&S, &Req) -> alba_model::Result<Out> + Send + 'static,
    {
        let req: Req = match serde_json::from_value(args) {
            Ok(r) => r,
            Err(e) => {
                let message = e.to_string().replace("unknown field", "未知参数键");
                return CallToolResult::error(vec![ContentBlock::text(format!(
                    "参数不对：{message}"
                ))]);
            }
        };
        let surface = self.surface.clone();
        match tokio::task::spawn_blocking(move || f(&surface, &req)).await {
            Ok(Ok(out)) => json_result(&out),
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(e.to_string())]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("执行中断：{e}"))]),
        }
    }

    async fn run_review<Req, F>(&self, args: Value, f: F) -> CallToolResult
    where
        Req: DeserializeOwned + Send + 'static,
        F: FnOnce(&S, &Req) -> alba_model::Result<ReviewOutput> + Send + 'static,
    {
        let req: Req = match serde_json::from_value(args) {
            Ok(r) => r,
            Err(e) => {
                let message = e.to_string().replace("unknown field", "未知参数键");
                return CallToolResult::error(vec![ContentBlock::text(format!(
                    "参数不对：{message}"
                ))]);
            }
        };
        let surface = self.surface.clone();
        match tokio::task::spawn_blocking(move || f(&surface, &req)).await {
            Ok(Ok(out)) => {
                let mut content = vec![ContentBlock::text(
                    serde_json::to_string_pretty(&out.meta).unwrap_or_default(),
                )];
                for img in out.images {
                    content.push(ContentBlock::image(
                        base64::engine::general_purpose::STANDARD.encode(&img.bytes),
                        img.mime,
                    ));
                }
                CallToolResult::success(content)
            }
            Ok(Err(e)) => CallToolResult::error(vec![ContentBlock::text(e.to_string())]),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("执行中断：{e}"))]),
        }
    }

    /// 按工具名分发（MCP 之外也能直接调，例如 CLI）。
    pub async fn dispatch(&self, name: &str, args: Value) -> Option<CallToolResult> {
        Some(match name {
            "alba_catalog_list" | "alba_catalog_search" => {
                self.run(args, |s, q: &CatalogQuery| s.catalog_list(q))
                    .await
            }
            "alba_catalog_update" => {
                self.run(args, |s, u: &CatalogUpdate| s.catalog_update(u))
                    .await
            }
            "alba_album_manage" => self.run(args, |s, a: &AlbumAction| s.album_manage(a)).await,
            "alba_recipe_get" => self.run(args, |s, g: &RecipeGet| s.recipe_get(g)).await,
            "alba_recipe_patch" => self.run(args, |s, p: &RecipePatch| s.recipe_patch(p)).await,
            "alba_recipe_branch" => {
                self.run(args, |s, b: &RecipeBranch| s.recipe_branch(b))
                    .await
            }
            "alba_recipe_manage" => {
                self.run(args, |s, a: &RecipeAction| s.recipe_manage(a))
                    .await
            }
            "alba_review_sheet" => {
                self.run_review(args, |s, r: &ReviewSheet| s.review_sheet(r))
                    .await
            }
            "alba_review_crops" => {
                self.run_review(args, |s, r: &ReviewCrops| s.review_crops(r))
                    .await
            }
            "alba_review_diagnostics" => {
                self.run(args, |s, t: &ReviewTarget| s.review_diagnostics(t))
                    .await
            }
            "alba_presets_search" => {
                self.run(args, |s, q: &PresetQuery| s.presets_search(q))
                    .await
            }
            "alba_inspirations_search" => {
                self.run(args, |s, q: &InspirationQuery| s.inspirations_search(q))
                    .await
            }
            "alba_inspirations_add" => {
                self.run(args, |s, a: &InspirationAdd| s.inspirations_add(a))
                    .await
            }
            "alba_taste_record_choice" => {
                self.run(args, |s, c: &TasteChoice| s.taste_record_choice(c))
                    .await
            }
            "alba_jobs_submit" => self.run(args, |s, j: &JobSubmit| s.jobs_submit(j)).await,
            "alba_jobs_status" => self.run(args, |s, q: &JobQuery| s.jobs_status(q)).await,
            "alba_ai_program_apply" => {
                self.run(args, |s, r: &AiProgramRequest| s.ai_program_apply(r))
                    .await
            }
            "alba_hetero_batch" => {
                self.run(args, |s, r: &HeteroBatchRequest| s.hetero_batch(r))
                    .await
            }
            "alba_hypercompose" => {
                self.run(args, |s, r: &HyperComposeToolRequest| s.hypercompose(r))
                    .await
            }
            "alba_computational_merge" => {
                self.run(args, |s, r: &ComputationalMergeToolRequest| {
                    s.computational_merge(r)
                })
                .await
            }
            "alba_pro_export" => {
                self.run(args, |s, r: &ProExportToolRequest| s.pro_export(r))
                    .await
            }
            "alba_masterlab_run" => {
                self.run(args, |s, r: &MasterLabToolRequest| s.masterlab_run(r))
                    .await
            }
            "alba_run_flow" => {
                self.run(args, |s, r: &RunWorkflowToolRequest| s.run_flow(r))
                    .await
            }
            "alba_server_info" => json_result(&serde_json::json!({
                "name": "alba-mcp",
                "version": env!("CARGO_PKG_VERSION"),
                "tools": TOOL_NAMES,
            })),
            _ => return None,
        })
    }
}

fn json_result<T: Serialize>(out: &T) -> CallToolResult {
    match serde_json::to_string_pretty(out) {
        Ok(text) => CallToolResult::success(vec![ContentBlock::text(text)]),
        Err(e) => CallToolResult::error(vec![ContentBlock::text(format!("结果序列化失败：{e}"))]),
    }
}

impl<S: AlbaControlSurface> ServerHandler for AlbaMcpServer<S> {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("alba-mcp", env!("CARGO_PKG_VERSION")))
            .with_instructions(INSTRUCTIONS)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult::with_all_items(self.tools.clone()))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let args = Value::Object(request.arguments.unwrap_or_default());
        match self.dispatch(&request.name, args).await {
            Some(result) => Ok(result.into()),
            None => Err(ErrorData::invalid_params(
                format!("没有这个工具：{}", request.name),
                None,
            )),
        }
    }
}
