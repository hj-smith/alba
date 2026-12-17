//! Alba（晨曦）L0 契约层。
//!
//! 这里只放全工程共用的数据结构与 Trait，不放任何算法实现：
//! - 标识：[`AssetId`]（原片内容哈希）、[`RecipeId`]；
//! - 配方：[`AlbaEditRecipe`]，`.alba.json` 侧车的唯一中间表示，人工与 AI 共用；
//! - RAW：[`RawInfo`]、[`SensorFrame`]、[`EmbeddedPreview`]；
//! - 品味与选片：[`SceneBucket`]、[`PrefLutCompactProfile`]、[`CullReport`]；
//! - 契约：[`RawDecoder`]、[`DevelopOperator`]、[`RenderBackend`]、[`TasteEngine`]、[`RevisionStore`]。
//!
//! 兼容原则：所有持久化结构缺字段取默认值，未知字段收进 `extra` 原样写回，
//! 开放枚举遇到新取值保留原文（`Custom`/`Other`），老版本永远能打开新文件、新版本永远能打开老文件。

#[macro_use]
mod open_enum;

mod color;
mod cull;
mod error;
mod ids;
mod image;
mod raw;
mod recipe;
mod taste;
mod traits;

pub use color::ColorDomain;
pub use cull::{CullPick, CullReport};
pub use error::{AlbaError, Result};
pub use ids::{AssetId, RecipeId};
pub use image::ImageF32;
pub use raw::{DcpTable, EmbeddedPreview, RawInfo, SensorFrame, SensorLayout};
pub use recipe::{
    AdaptiveLutLayer, AlbaEditRecipe, CURRENT_SCHEMA_VERSION, ColorGrading, Crop, DeepLpfFilter,
    DetailParams, EditAuthor, EditProvenance, EffectsParams, FilterShape, GlobalWhiteboxParams,
    GradeWheel, GraduatedShape, HslBand, LocalAdjust, LutKind, MaskSelector, PerspectiveParams,
    PolynomialShape, RadialShape, SemanticRegionEdit, SpotEdit, ToneCurve, ToneMapper,
};
pub use taste::{PREF_LUT_LATENT_DIM, PREF_LUT_PROFILE_BYTES, PrefLutCompactProfile, SceneBucket};
pub use traits::{
    DevelopOperator, PipelineStage, PreferenceEvent, RawDecoder, RenderBackend, RenderRequest,
    RevisionStore, Roi, SourceHandle, TasteEngine,
};

/// 未知字段的收纳袋：按键名排序，写回时原样输出。
pub type Extra = std::collections::BTreeMap<String, serde_json::Value>;
