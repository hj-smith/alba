use serde::{Deserialize, Serialize};

use crate::{AssetId, Extra};

open_enum! {
    /// 选片标记。
    #[derive(Default)]
    pub enum CullPick(Other) {
        #[default]
        Unrated = "unrated",
        Pick = "pick",
        Reject = "reject",
    }
}

/// 一张照片的选片报告（由内嵌预览算出，0 显存）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CullReport {
    pub asset_id: AssetId,
    pub pick: CullPick,
    /// 综合分，0–1，越高越值得留
    pub score: f32,
    /// 对焦点 / 高显著区的锐度（修正拉普拉斯方差，越大越清晰）
    pub sharpness_focus: f32,
    /// 全图锐度，同上口径
    pub sharpness_global: f32,
    /// 高光溢出像素占比（%），按 R/G/B 分通道
    pub clipped_highlights_pct: [f32; 3],
    /// 暗部死黑像素占比（%），按 R/G/B 分通道
    pub crushed_shadows_pct: [f32; 3],
    /// 连拍组（同组照片同一个值）
    pub burst_group: Option<String>,
    pub faces: u32,
    /// 有人脸时是否检测到闭眼
    pub eyes_closed: Option<bool>,
    /// 给人看的理由，例如“主体失焦”“高光溢出 12%”
    pub notes: Vec<String>,
    #[serde(flatten)]
    pub extra: Extra,
}
