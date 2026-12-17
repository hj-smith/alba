#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]
//! Alba（晨曦）L3 大师实验室。
//!
//! 五个模块全部在场景线性 Rec.2020（D65）浮点域计算，超过 1.0 的高光能量全程保留：
//! - [`optical_lab`]：三层卤化银胶片显影（H-D 曲线 + DIR 层间抑制 + 分层颗粒 + 防晕层光晕）、
//!   合成孔径焦外、变形宽银幕拉丝炫光；
//! - [`reverse_grade`]：从参考成片反演白盒 [`AlbaEditRecipe`](alba_model::AlbaEditRecipe)，
//!   配方分通道杂交与六大流派变体；
//! - [`series_curator`]：跨机位组图曝光/白平衡/黑位/反差对齐，叙事节奏自动选片排序；
//! - [`hdr_gainmap`]：Ultra HDR（hdrgm XMP + ISO 21496-1 + MPF）增益图 JPEG 编解码与软打样；
//! - [`watch_folder`]：联机拍摄热文件夹，大小 + 修改时间连续稳定检测后触发显影回调。
//!
//! 所有参数结构 `#[serde(default)]`，未知字段收进 `extra` 原样写回。

pub mod hdr_gainmap;
pub mod optical_lab;
pub mod reverse_grade;
pub mod series_curator;
mod util;
pub mod watch_folder;

pub use hdr_gainmap::{
    GainMapMetadata, PrintCondition, ProofTarget, ReconstructedHdr, SoftProofEngine,
    SoftProofResult, UltraHdrConfig, UltraHdrOutput, decode_and_reconstruct_hdr,
    encode_ultra_hdr_jpeg, render_sdr_base,
};
pub use optical_lab::{
    AnamorphicFlare, BokehKernel, DepthSource, FilmChemistry, FilmPreset, FlareTint, GrainLayer,
    Halation, HdCurve, LayerTone, SpectralFilmLab, SyntheticApertureBokeh,
};
pub use reverse_grade::{
    CrossbreedWeights, DeepReverseGrade, LookCrossbreeder, LookVariant, ReversedGradeReport,
    generate_six_look_variants, render_look,
};
pub use series_curator::{
    ContinuityCorrection, CuratedPick, CuratedStory, FrameStats, PhotoMeta, SeriesColorContinuity,
    SeriesReference, StoryAutoCurator, StoryRole, parse_exif_capture_ms, read_capture_time_ms,
};
pub use watch_folder::{
    DELIVERY_SUBDIR, WatchConfig, WatchEvent, WatchEventKind, WatchFolderEngine, WatchHandle,
    WatchItemStatus, WatchJob, WatchOutcome, WatchRecent, WatchStats, delivery_dir_for,
};
