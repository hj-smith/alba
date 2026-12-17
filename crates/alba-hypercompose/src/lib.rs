//! Alba（晨曦）L3 纯 Rust「从极简日常到超越极限」多图融合与超清合成引擎（`alba-hypercompose`）。
//!
//! 全部算法均基于场景线性 Rec.2020 D65 [`alba_model::ImageF32`] 浮点像素并行执行，
//! 严格遵循 `#![forbid(unsafe_code)]`、Rayon 多核并行、零 GPL/Clang/C++ 依赖。
//!
//! ## 四阶能力矩阵
//! - **Tier 1 · 极简日常刚需（[`simple_collage`]）**：
//!   - [`SimpleGridCollage`]：自由 `R × C` 网格拼图、横竖无缝长图、圆角/间距/自动主色调背景；
//!   - [`StoryCollageComposer`]：电影三联画、杂志网格、主图+叙事条、拍立得/哈苏/徕卡画廊相框、系统中英文矢量字体（[`text`]）印刻标题、EXIF 条与角落/平铺水印；
//!   - [`DoubleExposure`]：滤色 / 变亮 / 柔光 / 剪影双重曝光。
//! - **Tier 2 · 专业计算摄影多图合成**：
//!   - [`FreeformComposite`]（[`freeform_composite`]）：任意 `N` 层仿射/透视自由拼贴 + 4 类软掩码 + 5 种混合模式 + Oklab 自动和谐 + Burt–Adelson 拉普拉斯金字塔无缝融合；
//!   - [`FocusStacking`]（[`focus_stack`]）：自动亚像素对齐 + 多尺度拉普拉斯高频焦点能量 + 联合双边保边全焦点景深堆栈；
//!   - [`TemporalLightBlend`]（[`temporal`]）：星轨尾迹衰减 / ND1000 鲁棒长曝光 / 方向渐变时光切片 / 中值背景频闪运动轨迹。
//! - **Tier 3 · 突破物理分辨率与生成式像素上限**：
//!   - [`GenerativeSuperFusion`]（[`super_fusion`]）：生成式低清图 × 45–100 MP 原片稠密块匹配回正 + NCC 结构置信图 + 拉普拉斯高频光学肌理锚定超融；
//!   - [`MultiFrameSuperRes`]（[`super_res`]）：多帧手持亚像素配准（`< 0.1 px`）+ 防鬼影 Lanczos-2 加权 Drizzle 2× 超分辨率；
//!   - [`SeamCarvingRetarget`]（[`retarget`]）：Rubinstein 前向能量内容感知无缝重定向与显著性主体保护。
//! - **Tier 4 · 超越想象力的次世代多素材融合（[`beyond_fusion`]）**：
//!   - [`BestMomentMerge`]：多图「黄金瞬间」动态规划最小能量接缝 + 拉普拉斯无缝拼脸/择区融合；
//!   - [`CrossMaterialTransfer`]：跨素材物理材质高频分离迁移与光学眩光/光斑 HDR 融合；
//!   - [`MultiRefStyleFusion`]：3–5 张参考图 OkLab Bures–Wasserstein-2 质心与 Monge 最优传输风格基因混酿；
//!   - [`DepthParallaxFrames`]：景深代理估计 + Z-Buffer 遮挡 + 背景优先空洞修补的 `K` 帧 3D 微视差序列。

#![forbid(unsafe_code)]

pub mod beyond_fusion;
pub mod focus_stack;
pub mod freeform_composite;
pub mod ops;
pub mod retarget;
pub mod simple_collage;
pub mod super_fusion;
pub mod super_res;
pub mod temporal;
pub mod text;

// Tier 1
pub use simple_collage::{
    BackgroundMode, CellRect, DoubleExposure, DoubleExposureConfig, DoubleExposureMode,
    DoubleExposureResult, FitMode, PhotoExifMeta, SilhouettePolarity, SimpleGridCollage,
    SimpleGridConfig, SimpleGridResult, StoryCollageComposer, StoryCollageConfig,
    StoryCollageResult, StoryLayout, StoryPhotoInput, WatermarkConfig, draw_text_5x7,
    measure_text_5x7,
};

// Tier 2
pub use focus_stack::{FocusStackConfig, FocusStackResult, FocusStacking};
pub use freeform_composite::{
    BlendMode, CompositeLayerInput, CompositeLayerParams, FreeformComposite,
    FreeformCompositeConfig, FreeformCompositeResult, LayerMaskSpec, pyramid_blend_pair,
};
pub use temporal::{
    TemporalBlendConfig, TemporalBlendResult, TemporalLightBlend, TemporalMode, TimeSliceDirection,
};

// Tier 3
pub use retarget::{RetargetConfig, RetargetResult, SeamCarvingRetarget};
pub use super_fusion::{GenerativeSuperFusion, SuperFusionConfig, SuperFusionResult};
pub use super_res::{MultiFrameSuperRes, SuperResConfig, SuperResResult};

// Tier 4
pub use beyond_fusion::{
    BestMomentConfig, BestMomentMerge, BestMomentResult, CrossMaterialTransfer,
    DepthParallaxConfig, DepthParallaxFrames, DepthParallaxResult, MaterialTransferConfig,
    MaterialTransferMode, MaterialTransferResult, MultiRefStyleConfig, MultiRefStyleFusion,
    MultiRefStyleResult, ParallaxPath, RegionSelection, StyleRefInput,
};

// 矢量文字
pub use text::{draw_text, loaded_font_paths, measure_text, rasterize_text};

// 共享原语
pub use ops::{GrayF32, OklabStats, from_srgb_rgb8, to_srgb_rgb8};
