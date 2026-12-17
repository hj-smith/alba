//! 100% 原生裁片：按原图坐标盒 1:1 取像素（不缩放），横排拼成一张无损 WebP；
//! 也能自动选点：高光最亮/溢出区、暗部最暗区、局部梯度最显著的主体区。

use alba_model::{AlbaError, Result};
use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};

use crate::codec::encode_webp_lossless;
use crate::font::{draw_text, drawable, text_width};

/// 原图上的一个裁片框（像素，左上角为原点）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CropBox {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl CropBox {
    /// 以 `(x, y)` 为左上角的 `tile × tile` 框，整体挪进图内（图比框小则取整图）。
    pub fn square_at(x: u32, y: u32, tile: u32, img_w: u32, img_h: u32) -> Self {
        let w = tile.min(img_w);
        let h = tile.min(img_h);
        Self {
            x: x.min(img_w - w),
            y: y.min(img_h - h),
            w,
            h,
        }
    }

    fn overlap_frac(&self, o: &CropBox) -> f64 {
        let ix = (self.x + self.w)
            .min(o.x + o.w)
            .saturating_sub(self.x.max(o.x)) as f64;
        let iy = (self.y + self.h)
            .min(o.y + o.h)
            .saturating_sub(self.y.max(o.y)) as f64;
        ix * iy / (self.w as f64 * self.h as f64).max(1.0)
    }
}

/// 自动选出的裁片及其依据。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoCrop {
    /// `highlight` / `shadow` / `subject`
    pub kind: String,
    pub label: String,
    #[serde(rename = "box")]
    pub crop: CropBox,
    /// 框内平均亮度（0…255）
    pub mean_luma: f64,
    /// 框内任一通道 ≥ 254 的像素占比
    pub clipped_frac: f64,
    /// 框内平均梯度（相邻像素亮度差绝对值）
    pub mean_gradient: f64,
}

/// 裁片拼图里的一格。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CropTile {
    pub label: String,
    #[serde(rename = "box")]
    pub crop: CropBox,
    /// 在拼图里的左上角
    pub sheet_x: u32,
    pub sheet_y: u32,
}

/// 裁片拼图结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CropSheet {
    #[serde(skip)]
    pub webp: Vec<u8>,
    pub bytes: usize,
    pub width_px: u32,
    pub height_px: u32,
    pub tile_px: u32,
    pub tiles: Vec<CropTile>,
    pub elapsed_ms: u128,
}

const GAP: u32 = 4;
const LABEL_H: u32 = 20;

/// 把若干裁片 1:1 横排拼成无损 WebP；标签画在每格下方的说明条里，不压裁片像素。
pub fn crop_sheet(img: &RgbImage, crops: &[(String, CropBox)], tile_px: u32) -> Result<CropSheet> {
    let started = std::time::Instant::now();
    if crops.is_empty() {
        return Err(AlbaError::Unsupported("没有要裁的框".into()));
    }
    for (label, b) in crops {
        if b.x + b.w > img.width() || b.y + b.h > img.height() || b.w == 0 || b.h == 0 {
            return Err(AlbaError::Unsupported(format!(
                "裁片框 {label} {b:?} 超出原图 {}×{}",
                img.width(),
                img.height()
            )));
        }
    }
    let cell = crops
        .iter()
        .map(|(_, b)| b.w.max(b.h))
        .max()
        .unwrap_or(tile_px)
        .max(1);
    let n = crops.len() as u32;
    let width = n * cell + (n + 1) * GAP;
    let height = cell + 2 * GAP + LABEL_H;
    let mut sheet = RgbImage::from_pixel(width, height, Rgb([28, 28, 30]));
    let mut tiles = Vec::new();
    for (i, (label, b)) in crops.iter().enumerate() {
        let sx = GAP + i as u32 * (cell + GAP);
        let sy = GAP;
        let view = image::imageops::crop_imm(img, b.x, b.y, b.w, b.h).to_image();
        image::imageops::replace(&mut sheet, &view, sx.into(), sy.into());
        let caption = drawable(label);
        let tw = text_width(&caption, 2).min(cell);
        draw_text(
            &mut sheet,
            sx + (cell - tw) / 2,
            sy + cell + 4,
            &caption,
            2,
            [225, 225, 225],
        );
        tiles.push(CropTile {
            label: label.clone(),
            crop: *b,
            sheet_x: sx,
            sheet_y: sy,
        });
    }
    let webp = encode_webp_lossless(&sheet)?;
    Ok(CropSheet {
        bytes: webp.len(),
        webp,
        width_px: width,
        height_px: height,
        tile_px,
        tiles,
        elapsed_ms: started.elapsed().as_millis(),
    })
}

/// 逐像素核对：解开 WebP，每格与原图对应区域必须一模一样。返回不一致的像素数（0 = 无损）。
pub fn verify_crop_sheet(webp: &[u8], original: &RgbImage, tiles: &[CropTile]) -> Result<u64> {
    let mut decoder = image_webp::WebPDecoder::new(std::io::Cursor::new(webp))
        .map_err(|e| AlbaError::Decode(format!("WebP 解码失败：{e}")))?;
    let (w, h) = decoder.dimensions();
    let bpp = if decoder.has_alpha() { 4 } else { 3 };
    let mut buf = vec![0u8; w as usize * h as usize * bpp];
    decoder
        .read_image(&mut buf)
        .map_err(|e| AlbaError::Decode(format!("WebP 解码失败：{e}")))?;
    let mut mismatched = 0u64;
    for t in tiles {
        for dy in 0..t.crop.h {
            for dx in 0..t.crop.w {
                let o = original.get_pixel(t.crop.x + dx, t.crop.y + dy).0;
                let i = (((t.sheet_y + dy) * w + t.sheet_x + dx) as usize) * bpp;
                if buf[i..i + 3] != o {
                    mismatched += 1;
                }
            }
        }
    }
    Ok(mismatched)
}

/// 候选窗：（框，平均亮度，溢出占比，平均梯度）。
type Window = (CropBox, f64, f64, f64);
type ScoreFn = fn(&Window) -> f64;

#[derive(Clone, Copy, Default)]
struct BlockSums {
    luma: f64,
    clipped: f64,
    grad: f64,
    n: f64,
}

/// 自动选 3 个 `tile × tile` 的 100% 裁片框：高光（溢出最多、其次最亮）、暗部（最暗）、主体（梯度最大），
/// 三框尽量互不重叠。分块统计后滑窗，45 MP 图也只扫一遍像素。
pub fn auto_crops(img: &RgbImage, tile_px: u32) -> Vec<AutoCrop> {
    let (w, h) = (img.width(), img.height());
    let tile = tile_px.min(w).min(h).max(1);
    let block = (tile / 4).max(1);
    let gx = w.div_ceil(block) as usize;
    let gy = h.div_ceil(block) as usize;
    let mut blocks = vec![BlockSums::default(); gx * gy];
    let raw = img.as_raw();
    let stride = w as usize * 3;
    let mut prev_row = vec![0f32; w as usize];
    let mut row = vec![0f32; w as usize];
    for y in 0..h as usize {
        let line = &raw[y * stride..(y + 1) * stride];
        for (l, p) in row.iter_mut().zip(line.as_chunks::<3>().0) {
            *l = 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32;
        }
        let base = (y / block as usize) * gx;
        for x in 0..w as usize {
            let p = &line[x * 3..x * 3 + 3];
            let l = row[x];
            let gxv = if x + 1 < w as usize {
                (row[x + 1] - l).abs()
            } else {
                0.0
            };
            let gyv = if y > 0 { (l - prev_row[x]).abs() } else { 0.0 };
            let b = &mut blocks[base + x / block as usize];
            b.luma += l as f64;
            b.grad += (gxv + gyv) as f64;
            b.clipped += f64::from(u8::from(p[0] >= 254 || p[1] >= 254 || p[2] >= 254));
            b.n += 1.0;
        }
        std::mem::swap(&mut prev_row, &mut row);
    }

    let span = (tile / block).max(1) as usize;
    let mut windows = Vec::new();
    for wy in 0..=gy.saturating_sub(span) {
        for wx in 0..=gx.saturating_sub(span) {
            let mut s = BlockSums::default();
            for by in wy..(wy + span).min(gy) {
                for bx in wx..(wx + span).min(gx) {
                    let b = blocks[by * gx + bx];
                    s.luma += b.luma;
                    s.clipped += b.clipped;
                    s.grad += b.grad;
                    s.n += b.n;
                }
            }
            let n = s.n.max(1.0);
            let crop = CropBox::square_at(wx as u32 * block, wy as u32 * block, tile, w, h);
            windows.push((crop, s.luma / n, s.clipped / n, s.grad / n));
        }
    }

    let picks: [(&str, &str, ScoreFn); 3] = [
        ("highlight", "HI", |w| w.2 * 1000.0 + w.1),
        ("shadow", "SHADOW", |w| -w.1),
        ("subject", "DETAIL", |w| w.3),
    ];
    let mut chosen: Vec<AutoCrop> = Vec::new();
    for (kind, label, score) in picks {
        let mut ranked: Vec<&Window> = windows.iter().collect();
        ranked.sort_by(|a, b| {
            score(b)
                .partial_cmp(&score(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let pick = ranked
            .iter()
            .find(|c| chosen.iter().all(|o| c.0.overlap_frac(&o.crop) < 0.25))
            .or(ranked.first());
        if let Some(&&(crop, mean_luma, clipped_frac, mean_gradient)) = pick {
            chosen.push(AutoCrop {
                kind: kind.into(),
                label: label.into(),
                crop,
                mean_luma,
                clipped_frac,
                mean_gradient,
            });
        }
    }
    chosen
}
