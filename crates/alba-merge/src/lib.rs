//! Alba（晨曦）L3 计算摄影多帧合成引擎（纯 Rust）。
//!
//! - [`hdr::merge_hdr`]：2–5 张（更多也可）包围曝光 → 自动 EV、亚像素对齐、去鬼影的 32 位场景线性 HDR；
//! - [`pano::stitch`]：2–6 张有序重叠照片 → Shi-Tomasi 角点 + 归一化 Patch 描述子 + Lowe 比率 + RANSAC，
//!   平面 / 圆柱投影、曝光增益补偿、多频段金字塔融合、自动裁黑边；
//! - [`stack::stack`]：3–12 帧连拍 → 对齐后中值 / 均值 / Sigma 剔除均值堆栈。
//!
//! 所有输入输出都是交错 RGB 的 [`ImageF32`]（场景线性，值域不设上限），
//! 结果可直接回到 Alba 的 AgX 色调映射与局部蒙版继续精修。
// RGB 三通道按下标循环比迭代器写法更直观
#![allow(clippy::needless_range_loop)]

pub mod align;
pub mod hdr;
pub mod pano;
pub mod plane;
pub mod stack;

pub use align::Shift;
pub use hdr::{ExposureHint, HdrOptions, HdrResult, merge_hdr};
pub use pano::{BlendMode, MotionModel, PanoOptions, PanoResult, Placement, Projection, stitch};
pub use stack::{StackMode, StackOptions, StackResult, stack};

use alba_model::{AlbaError, ImageF32, Result};
use serde::{Deserialize, Serialize};

/// 像素矩形。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// 裁出矩形区域（矩形须在图内）。
pub fn crop(img: &ImageF32, r: Rect) -> ImageF32 {
    let mut out = ImageF32::new(r.width, r.height, img.domain.clone());
    let w = img.width as usize;
    for y in 0..r.height as usize {
        let src = ((r.y as usize + y) * w + r.x as usize) * 3;
        let dst = y * r.width as usize * 3;
        out.data[dst..dst + r.width as usize * 3]
            .copy_from_slice(&img.data[src..src + r.width as usize * 3]);
    }
    out
}

pub(crate) fn check_frames(frames: &[ImageF32], what: &str) -> Result<()> {
    if frames.len() < 2 {
        return Err(AlbaError::Unsupported(format!(
            "{what}至少需要 2 张，收到 {}",
            frames.len()
        )));
    }
    let (w, h) = (frames[0].width, frames[0].height);
    if w < 16 || h < 16 {
        return Err(AlbaError::Unsupported(format!("{what}图像太小：{w}×{h}")));
    }
    for (i, f) in frames.iter().enumerate() {
        if f.width != w || f.height != h {
            return Err(AlbaError::Unsupported(format!(
                "{what}要求尺寸一致：第 1 张 {w}×{h}，第 {} 张 {}×{}",
                i + 1,
                f.width,
                f.height
            )));
        }
    }
    Ok(())
}
