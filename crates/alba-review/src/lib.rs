//! Alba（晨曦）L3 受控看图协议：给人和大模型看图时，既省上下文又不漏问题。
//!
//! - [`contact_sheet`]：2×2 轻预览拼图（1120×810，每格 ≤ 552×376，JPEG ≤ 145,000 字节）；
//! - [`crop_sheet`] / [`auto_crops`]：192 / 256 px 原生 100% 裁片，无损 WebP，可自动找高光、暗部、主体；
//! - [`linear_stats`] / [`output_stats`]：场景线性与输出 sRGB 两段、R/G/B 分通道溢出与死黑；
//! - [`four_way_report`]：单文件离线四方对照网页。
//!
//! 全部纯 Rust、宽松许可依赖（image / image-webp / fast_image_resize）。

mod codec;
mod crops;
mod diag;
mod font;
mod report;
mod sheet;

pub use codec::{
    decode_image, encode_jpeg, encode_webp_lossless, fit_within, load_image, preview_jpeg,
    resize_exact, to_display_srgb8,
};
pub use crops::{
    AutoCrop, CropBox, CropSheet, CropTile, auto_crops, crop_sheet, verify_crop_sheet,
};
pub use diag::{Diagnostics, LinearClipStats, OutputClipStats, linear_stats, output_stats};
pub use font::{draw_text, drawable, text_width};
pub use image::RgbImage;
pub use report::{ReportCrops, ReportPanel, four_way_report, write_report};
pub use sheet::{CellPlacement, SheetResult, SheetSpec, SheetTile, compose_sheet, contact_sheet};

/// 看图档位：轻 = 2×2 拼图；中 = 单张长边 1600 px；高 = 单张长边 2560 px。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreviewTier {
    #[default]
    Light,
    Medium,
    High,
}

impl PreviewTier {
    /// 中/高档单张预览的（长边像素，JPEG 质量）。
    pub fn single_params(self) -> (u32, u8) {
        match self {
            Self::Light => (552, 76),
            Self::Medium => (1600, 82),
            Self::High => (2560, 90),
        }
    }
}
