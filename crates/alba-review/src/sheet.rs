//! 2×2 轻预览拼图：1120×810 画布，每格图像 ≤ 552×376，左上角字母角标 + 底部标签，
//! JPEG 质量在 76 / 70 / 65 / 60 里二分找出放得进字节上限（默认 145,000）的最高档；
//! 60 仍超限则在 59…20 里继续二分，最终字节数如实返回。

use alba_model::{AlbaError, Result};
use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};

use crate::codec::{encode_jpeg, fit_within};
use crate::font::{draw_text, drawable, fill_rect, text_height, text_width};

/// 拼图规格（全部可改，下面是默认值）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SheetSpec {
    pub width_px: u32,
    pub height_px: u32,
    /// 每格图像最大宽高
    pub cell_max_w_px: u32,
    pub cell_max_h_px: u32,
    /// JPEG 字节上限
    pub max_bytes: usize,
    /// 先在这几档里二分（从高到低）
    pub qualities: Vec<u8>,
    /// 背景色
    pub background: [u8; 3],
}

impl Default for SheetSpec {
    fn default() -> Self {
        Self {
            width_px: 1120,
            height_px: 810,
            cell_max_w_px: 552,
            cell_max_h_px: 376,
            max_bytes: 145_000,
            qualities: vec![76, 70, 65, 60],
            background: [28, 28, 30],
        }
    }
}

/// 拼图里的一格。
pub struct SheetTile<'a> {
    pub label: String,
    pub image: &'a RgbImage,
}

/// 一格放在画布哪里。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellPlacement {
    /// 角标字母 A/B/C/D
    pub badge: String,
    pub label: String,
    pub x: u32,
    pub y: u32,
    pub width_px: u32,
    pub height_px: u32,
    pub source_width_px: u32,
    pub source_height_px: u32,
}

/// 拼图结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SheetResult {
    #[serde(skip)]
    pub jpeg: Vec<u8>,
    pub bytes: usize,
    pub quality: u8,
    pub fits_budget: bool,
    pub width_px: u32,
    pub height_px: u32,
    pub cells: Vec<CellPlacement>,
    /// 试过的（质量，字节数）
    pub attempts: Vec<(u8, usize)>,
    pub elapsed_ms: u128,
}

/// 只排版不编码：返回画布与各格位置。
pub fn compose_sheet(
    tiles: &[SheetTile<'_>],
    spec: &SheetSpec,
) -> Result<(RgbImage, Vec<CellPlacement>)> {
    if tiles.len() > 4 {
        return Err(AlbaError::Unsupported(format!(
            "2×2 拼图最多 4 格，收到 {} 格",
            tiles.len()
        )));
    }
    let mut canvas = RgbImage::from_pixel(spec.width_px, spec.height_px, Rgb(spec.background));
    let cell_w = spec.width_px / 2;
    let cell_h = spec.height_px / 2;
    let mut cells = Vec::new();
    for (i, tile) in tiles.iter().enumerate() {
        let cx = (i as u32 % 2) * cell_w;
        let cy = (i as u32 / 2) * cell_h;
        let max_w = spec.cell_max_w_px.min(cell_w.saturating_sub(8));
        let max_h = spec.cell_max_h_px.min(cell_h.saturating_sub(29));
        let small = fit_within(tile.image, max_w, max_h)?;
        let x = cx + (cell_w - small.width()) / 2;
        let y = cy + 4 + (max_h - small.height()) / 2;
        image::imageops::replace(&mut canvas, &small, x.into(), y.into());

        let badge = ((b'A' + i as u8) as char).to_string();
        fill_rect(&mut canvas, x, y, 26, 30, [0, 0, 0], 170);
        draw_text(&mut canvas, x + 6, y + 5, &badge, 3, [255, 255, 255]);

        let caption = drawable(&tile.label);
        let scale = 2;
        let caption_y = cy + 4 + max_h + (cell_h - 4 - max_h - text_height(scale)) / 2;
        let tw = text_width(&caption, scale).min(cell_w - 8);
        draw_text(
            &mut canvas,
            cx + (cell_w - tw) / 2,
            caption_y,
            &caption,
            scale,
            [225, 225, 225],
        );

        cells.push(CellPlacement {
            badge,
            label: tile.label.clone(),
            x,
            y,
            width_px: small.width(),
            height_px: small.height(),
            source_width_px: tile.image.width(),
            source_height_px: tile.image.height(),
        });
    }
    Ok((canvas, cells))
}

/// 在有序（高→低）的质量档里二分：找放得进上限的最高档；全都放不进返回 `None`。
fn search_quality(
    canvas: &RgbImage,
    qualities: &[u8],
    max_bytes: usize,
    attempts: &mut Vec<(u8, usize)>,
) -> Result<Option<(u8, Vec<u8>)>> {
    let (mut lo, mut hi) = (0usize, qualities.len());
    let mut best = None;
    while lo < hi {
        let mid = (lo + hi) / 2;
        let bytes = encode_jpeg(canvas, qualities[mid])?;
        attempts.push((qualities[mid], bytes.len()));
        if bytes.len() <= max_bytes {
            best = Some((qualities[mid], bytes));
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(best)
}

/// 排版并压到字节上限以内。
pub fn contact_sheet(tiles: &[SheetTile<'_>], spec: &SheetSpec) -> Result<SheetResult> {
    let started = std::time::Instant::now();
    let (canvas, cells) = compose_sheet(tiles, spec)?;
    let mut attempts = Vec::new();
    let mut qualities = spec.qualities.clone();
    qualities.sort_unstable_by(|a, b| b.cmp(a));
    let mut found = search_quality(&canvas, &qualities, spec.max_bytes, &mut attempts)?;
    if found.is_none() {
        let floor = qualities.last().copied().unwrap_or(60);
        let lower: Vec<u8> = (20..floor).rev().collect();
        found = search_quality(&canvas, &lower, spec.max_bytes, &mut attempts)?;
    }
    let (quality, jpeg, fits) = match found {
        Some((q, j)) => (q, j, true),
        None => {
            let j = encode_jpeg(&canvas, 20)?;
            (20, j, false)
        }
    };
    Ok(SheetResult {
        bytes: jpeg.len(),
        jpeg,
        quality,
        fits_budget: fits,
        width_px: canvas.width(),
        height_px: canvas.height(),
        cells,
        attempts,
        elapsed_ms: started.elapsed().as_millis(),
    })
}
