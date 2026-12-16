//! 核心契约。实现分散在各层 crate：解码在 `alba-raw`，算子在 `alba-pipeline`，
//! 渲染在 `alba-gpu`（与 CPU 参考后端同一 Trait），品味在 `alba-taste`，存储在 `alba-catalog`。

use std::path::Path;

use crate::{
    AlbaEditRecipe, AssetId, ColorDomain, EmbeddedPreview, GlobalWhiteboxParams, ImageF32,
    PrefLutCompactProfile, RawInfo, RecipeId, Result, SceneBucket, SensorFrame,
};

/// RAW 解码器。原片只读，绝不改写。
pub trait RawDecoder: Send + Sync {
    /// 解码器名字，写进对拍报告和日志，例如 `flashraw 0.7.0`。
    fn name(&self) -> &str;

    /// 只读元数据（不解像素），目录扫描用。
    fn probe(&self, path: &Path) -> Result<RawInfo>;

    /// 取内嵌 JPEG 预览；文件里没有就返回 `None`。
    fn embedded_preview(&self, path: &Path) -> Result<Option<EmbeddedPreview>>;

    /// 解出完整传感器码值。
    fn decode(&self, path: &Path) -> Result<SensorFrame>;
}

/// 显影管线的固定阶段顺序（架构定稿 3.2）。`Ord` 即执行先后。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PipelineStage {
    /// 线性化、黑白电平归一化
    Linearize,
    WhiteBalance,
    HighlightReconstruction,
    Demosaic,
    /// 镜头 / DNG 几何、旋转、裁切（一次逆采样）
    Geometry,
    /// 相机矩阵 → Linear Rec.2020
    CameraToWorking,
    GlobalTone,
    LocalFilters,
    ToneMap,
    /// OkLCh HSL 与三向分级
    PerceptualColor,
    Lut,
    OutputTransform,
}

/// 一个显影算子：CPU f32 参考实现是标准答案，GPU 着色器与它对拍。
pub trait DevelopOperator: Send + Sync {
    fn name(&self) -> &str;

    fn stage(&self) -> PipelineStage;

    /// CPU f32 参考实现，就地修改图像。
    fn apply_cpu(&self, recipe: &AlbaEditRecipe, image: &mut ImageF32) -> Result<()>;

    /// 同一算子的 WGSL 源码（没有 GPU 版本的算子返回 `None`）。
    fn wgsl(&self) -> Option<&'static str> {
        None
    }
}

/// 渲染后端里一张已上传原片的句柄。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SourceHandle(pub u64);

/// 视口区域（相对坐标 0…1）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Roi {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// 一次渲染请求：输出多大、看哪一块、出到哪个色彩域。
#[derive(Debug, Clone, PartialEq)]
pub struct RenderRequest {
    pub width: u32,
    pub height: u32,
    /// `None` = 整幅
    pub roi: Option<Roi>,
    pub output: ColorDomain,
}

/// 渲染后端：GPU（wgpu）与 CPU 参考实现共用这一个接口，对拍时换后端即可。
pub trait RenderBackend {
    fn name(&self) -> &str;

    /// 上传传感器数据，之后反复渲染只传配方。
    fn upload(&mut self, frame: &SensorFrame) -> Result<SourceHandle>;

    fn render(
        &mut self,
        source: SourceHandle,
        recipe: &AlbaEditRecipe,
        request: &RenderRequest,
    ) -> Result<ImageF32>;

    /// 释放一张原片占用的显存 / 内存。
    fn release(&mut self, source: SourceHandle);
}

/// 一次“几选一”：用户在同场景下选中了哪一版、没选哪些。
#[derive(Debug, Clone, PartialEq)]
pub struct PreferenceEvent {
    /// 事件编号，用于撤销单条偏好
    pub id: String,
    pub scene: SceneBucket,
    pub chosen: AlbaEditRecipe,
    pub rejected: Vec<AlbaEditRecipe>,
}

/// 品味引擎：从偏好与微调里学，给候选配方打分。
pub trait TasteEngine: Send {
    /// 给同场景的候选配方打分，越高越合用户口味；顺序与 `candidates` 一致。
    fn score(&self, scene: &SceneBucket, candidates: &[AlbaEditRecipe]) -> Result<Vec<f32>>;

    fn record_preference(&mut self, event: &PreferenceEvent) -> Result<()>;

    /// 撤销一条偏好记录。
    fn forget_preference(&mut self, event_id: &str) -> Result<()>;

    /// 记录用户对 AI 初版的滑块修正（Δθ = 用户 − AI）。
    fn record_correction(
        &mut self,
        scene: &SceneBucket,
        ai: &GlobalWhiteboxParams,
        user: &GlobalWhiteboxParams,
    ) -> Result<()>;

    /// 该场景当前的 PrefLUT 画像；还没学到就返回 `None`。
    fn profile(&self, scene: &SceneBucket) -> Option<PrefLutCompactProfile>;
}

/// 配方版本库：分支树、当前版本、回收站。删除只进回收站，随时找回。
pub trait RevisionStore {
    /// 写入一版（同 `recipe_id` 覆盖为最新内容）。
    fn save(&mut self, recipe: &AlbaEditRecipe) -> Result<()>;

    fn load(&self, recipe_id: &RecipeId) -> Result<AlbaEditRecipe>;

    /// 这张照片的全部版本（所有分支，不含回收站）。
    fn revisions(&self, asset_id: &AssetId) -> Result<Vec<AlbaEditRecipe>>;

    /// 当前采用的版本。
    fn head(&self, asset_id: &AssetId) -> Result<Option<RecipeId>>;

    fn set_head(&mut self, asset_id: &AssetId, recipe_id: &RecipeId) -> Result<()>;

    /// 移进回收站。
    fn trash(&mut self, recipe_id: &RecipeId) -> Result<()>;

    /// 从回收站找回。
    fn restore(&mut self, recipe_id: &RecipeId) -> Result<()>;
}
