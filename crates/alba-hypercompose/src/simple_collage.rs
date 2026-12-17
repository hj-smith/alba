//! Tier 1 · 极简日常刚需：
//! - [`SimpleGridCollage`]：自由 `R × C` 网格拼图、横竖无缝长图拼接、圆角/间距/留白、自动主色调背景；
//! - [`StoryCollageComposer`]：电影三联画、自适应杂志网格、主图+叙事条、拍立得/哈苏/徕卡画廊相框，
//!   内置零依赖 5×7 像素字体印刻标题、相机 EXIF 参数条与可选斜纹版权水印；
//! - [`DoubleExposure`]：经典胶片双重曝光（滤色 / 变亮 / 柔光 / 人像亮暗剪影双重曝光）。

use alba_color::matrix;
use alba_model::{AlbaError, Extra, ImageF32, Result};
use glam::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ops::{
    GrayF32, OklabStats, gaussian_blur_gray, harmonize_image_oklab, luma_rgb, oklab_to_rec2020,
    rec2020_to_oklab, sample_bicubic_rgb, smoothstep, validate_image, validate_mask,
};
use crate::text::{blend_mask, draw_text, measure_text, rasterize_text};

/// 单元格内照片适配方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitMode {
    /// 居中裁满（铺满整格，无留白）。
    #[default]
    Cover,
    /// 完整等比适应（完整保留画面，多余部分显示背景色）。
    Contain,
}

/// 拼图背景色策略。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BackgroundMode {
    /// 显式场景线性 Rec.2020 背景色（默认纸白 `[0.92, 0.92, 0.91]`）。
    Color { rgb: [f32; 3] },
    /// 自动从所有输入照片的 Oklab 分布提取克制和谐的主色调背景。
    AutoDominant,
}

impl Default for BackgroundMode {
    fn default() -> Self {
        Self::Color {
            rgb: [0.92, 0.92, 0.91],
        }
    }
}

/// 极简网格拼图与无缝长图配置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SimpleGridConfig {
    /// 行数（`>= 1`）。
    pub rows: u32,
    /// 列数（`>= 1`）。
    pub cols: u32,
    /// 单格宽度（像素；`0` 表示自动依据首图宽度与缩放推导）。
    pub cell_width: u32,
    /// 单格高度（像素；`0` 表示自动依据首图高度与缩放推导）。
    pub cell_height: u32,
    /// 格间间距（像素；`0` 即无缝长图）。
    pub gap_px: u32,
    /// 外留白（像素；`0` 即满出血）。
    pub padding_px: u32,
    /// 单元格圆角半径（像素；抗锯齿 SDF 平滑裁剪）。
    pub corner_radius_px: f32,
    /// 格内照片适配模式（居中裁满或等比适应）。
    pub fit_mode: FitMode,
    /// 画布背景色模式。
    pub background: BackgroundMode,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for SimpleGridConfig {
    fn default() -> Self {
        Self {
            rows: 3,
            cols: 3,
            cell_width: 0,
            cell_height: 0,
            gap_px: 16,
            padding_px: 24,
            corner_radius_px: 0.0,
            fit_mode: FitMode::Cover,
            background: BackgroundMode::default(),
            extra: Extra::new(),
        }
    }
}

impl SimpleGridConfig {
    /// 快捷创建 `rows × cols` 网格拼图配置。
    pub fn grid(rows: u32, cols: u32) -> Self {
        Self {
            rows: rows.max(1),
            cols: cols.max(1),
            ..Self::default()
        }
    }

    /// 快捷创建横向无缝长图拼接（`1 × count`，0 间距 0 留白）。
    pub fn horizontal_strip(count: u32) -> Self {
        Self {
            rows: 1,
            cols: count.max(1),
            gap_px: 0,
            padding_px: 0,
            corner_radius_px: 0.0,
            fit_mode: FitMode::Cover,
            ..Self::default()
        }
    }

    /// 快捷创建竖向无缝长图拼接（`count × 1`，0 间距 0 留白）。
    pub fn vertical_strip(count: u32) -> Self {
        Self {
            rows: count.max(1),
            cols: 1,
            gap_px: 0,
            padding_px: 0,
            corner_radius_px: 0.0,
            fit_mode: FitMode::Cover,
            ..Self::default()
        }
    }
}

/// 单个单元格的像素级排布矩形。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// 极简网格拼图输出。
#[derive(Debug, Clone)]
pub struct SimpleGridResult {
    pub image: ImageF32,
    pub resolved_background: [f32; 3],
    pub cell_rects: Vec<CellRect>,
}

/// 极简网格与无缝长图拼图引擎。
pub struct SimpleGridCollage;

impl SimpleGridCollage {
    /// 按 `R × C` 网格拼合照片；当 `rows == 1` 或 `cols == 1` 且 `gap_px == 0` 时即无缝横/竖长图。
    pub fn compose(images: &[&ImageF32], config: &SimpleGridConfig) -> Result<SimpleGridResult> {
        if images.is_empty() {
            return Err(AlbaError::Render("网格拼图至少需要 1 张输入图像".into()));
        }
        for img in images {
            validate_image(img)?;
        }
        let rows = config.rows.max(1);
        let cols = config.cols.max(1);
        let cell_w = if config.cell_width > 0 {
            config.cell_width
        } else {
            images[0].width
        };
        let cell_h = if config.cell_height > 0 {
            config.cell_height
        } else {
            images[0].height
        };
        let gap = config.gap_px;
        let pad = config.padding_px;

        let canvas_w = pad * 2 + cols * cell_w + (cols - 1) * gap;
        let canvas_h = pad * 2 + rows * cell_h + (rows - 1) * gap;

        let bg = resolve_background(images, config.background);
        let mut canvas = filled_canvas(canvas_w, canvas_h, images[0].domain.clone(), bg);

        let mut rects = Vec::with_capacity((rows * cols) as usize);
        for r in 0..rows {
            for c in 0..cols {
                let rect = CellRect {
                    x: pad + c * (cell_w + gap),
                    y: pad + r * (cell_h + gap),
                    width: cell_w,
                    height: cell_h,
                };
                let idx = (r * cols + c) as usize;
                if let Some(src) = images.get(idx) {
                    blit_photo_into_rect(
                        &mut canvas,
                        src,
                        rect,
                        config.fit_mode,
                        config.corner_radius_px,
                        bg,
                    );
                }
                rects.push(rect);
            }
        }

        Ok(SimpleGridResult {
            image: canvas,
            resolved_background: bg,
            cell_rects: rects,
        })
    }
}

/// 单张照片的相机 EXIF 印刻元数据。
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PhotoExifMeta {
    pub camera: String,
    pub lens: String,
    pub focal_length_mm: Option<f32>,
    pub aperture: Option<f32>,
    pub shutter: Option<String>,
    pub iso: Option<u32>,
    pub caption: String,
    #[serde(flatten)]
    pub extra: Extra,
}

impl PhotoExifMeta {
    /// 生成经典哈苏/徕卡式简洁 EXIF 参数条文本。
    pub fn format_bar(&self) -> String {
        let mut left = Vec::new();
        if !self.camera.trim().is_empty() {
            left.push(self.camera.trim().to_string());
        }
        if !self.lens.trim().is_empty() {
            left.push(self.lens.trim().to_string());
        }
        let mut right = Vec::new();
        if let Some(fl) = self.focal_length_mm {
            if (fl - fl.round()).abs() < 0.05 {
                right.push(format!("{}mm", fl.round() as i32));
            } else {
                right.push(format!("{fl:.1}mm"));
            }
        }
        if let Some(ap) = self.aperture {
            right.push(format!("f/{ap:.1}"));
        }
        if let Some(sh) = &self.shutter
            && !sh.trim().is_empty()
        {
            right.push(sh.trim().to_string());
        }
        if let Some(iso) = self.iso {
            right.push(format!("ISO {iso}"));
        }

        match (left.is_empty(), right.is_empty()) {
            (false, false) => format!("{} | {}", left.join(" "), right.join(" ")),
            (false, true) => left.join(" "),
            (true, false) => right.join(" "),
            (true, true) => self.caption.trim().to_string(),
        }
    }
}

/// 故事拼图与画廊相框版式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoryLayout {
    /// 电影三联画（经典宽银幕上下三帧 + 影院遮幅与字幕/参数条）。
    #[default]
    CinemaTriptych,
    /// 自适应杂志网格（左/上主视觉 + 不对称辅图编排 + 刊头标题）。
    EditorialGrid,
    /// 主图 + 底部叙事缩略条。
    HeroPlusStrip,
    /// 拍立得 / 哈苏 / 徕卡式画廊相框（厚底白边 + 极细内框 + 底部居中相机参数铭牌）。
    PolaroidGallery,
}

/// 版权水印配置：默认优雅地印在画框右下角留白处；`tiled = true` 时才满屏斜纹平铺。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WatermarkConfig {
    pub enabled: bool,
    pub text: String,
    /// 水印不透明度（`0.0..=1.0`）。
    pub opacity: f32,
    /// 满屏斜纹平铺（默认关闭，只印右下角）。
    pub tiled: bool,
    /// 平铺时逆时针倾斜角度（度，默认 `28.0`）。
    pub angle_deg: f32,
    /// 平铺时重复间距（像素）。
    pub spacing_px: u32,
    /// 字号倍率（`size_px` 为 0 时，自动字号 × 倍率）。
    pub scale: u32,
    /// 字号（像素高，0 = 按画布宽自动）。
    pub size_px: f32,
    /// 水印线性 Rec.2020 颜色。
    pub color: [f32; 3],
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for WatermarkConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            text: "ALBA PHOTOGRAPHY".into(),
            opacity: 0.16,
            tiled: false,
            angle_deg: 28.0,
            spacing_px: 220,
            scale: 1,
            size_px: 0.0,
            color: [0.95, 0.95, 0.95],
            extra: Extra::new(),
        }
    }
}

/// 故事拼图、EXIF 胶片相框与水印配置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StoryCollageConfig {
    pub layout: StoryLayout,
    /// 输出画布目标宽度（像素）。
    pub canvas_width: u32,
    /// 主标题（印刻在顶部刊头或相框底栏）。
    pub title: String,
    /// 副标题。
    pub subtitle: String,
    /// 图间间距（像素）。
    pub gap_px: u32,
    /// 外留白（像素）。
    pub margin_px: u32,
    /// 圆角半径（像素）。
    pub corner_radius_px: f32,
    /// 背景色模式（默认自动适应不同版式，亦可显式覆盖）。
    pub background: Option<BackgroundMode>,
    /// 是否自动统一各照片色调倾向（Oklab 柔和和谐强度 `0.0..=1.0`）。
    pub auto_harmonize_strength: f32,
    /// 是否绘制每张照片的 EXIF 参数条。
    pub show_exif_bar: bool,
    /// 可选斜纹版权水印。
    pub watermark: WatermarkConfig,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for StoryCollageConfig {
    fn default() -> Self {
        Self {
            layout: StoryLayout::CinemaTriptych,
            canvas_width: 1600,
            title: String::new(),
            subtitle: String::new(),
            gap_px: 20,
            margin_px: 48,
            corner_radius_px: 0.0,
            background: None,
            auto_harmonize_strength: 0.0,
            show_exif_bar: true,
            watermark: WatermarkConfig::default(),
            extra: Extra::new(),
        }
    }
}

/// 故事拼图输入项（图像 + 可选 EXIF 元数据）。
#[derive(Debug, Clone)]
pub struct StoryPhotoInput<'a> {
    pub image: &'a ImageF32,
    pub exif: PhotoExifMeta,
}

/// 故事拼图输出。
#[derive(Debug, Clone)]
pub struct StoryCollageResult {
    pub image: ImageF32,
    pub photo_rects: Vec<CellRect>,
    pub text_pixels_drawn: usize,
    pub watermark_pixels_drawn: usize,
}

/// 故事拼图、EXIF 胶片相框与水印合成引擎。
pub struct StoryCollageComposer;

impl StoryCollageComposer {
    /// 生成电影三联画 / 杂志网格 / 主图+叙事条 / 拍立得哈苏画廊相框成片。
    pub fn compose(
        photos: &[StoryPhotoInput<'_>],
        config: &StoryCollageConfig,
    ) -> Result<StoryCollageResult> {
        if photos.is_empty() {
            return Err(AlbaError::Render("故事拼图至少需要 1 张照片".into()));
        }
        for p in photos {
            validate_image(p.image)?;
        }

        // 可选多图 Oklab 柔和色调统一
        let raw_refs: Vec<&ImageF32> = photos.iter().map(|p| p.image).collect();
        let harmonized_owned: Vec<ImageF32> =
            if config.auto_harmonize_strength > 1e-4 && photos.len() > 1 {
                let stats: Vec<OklabStats> = raw_refs
                    .par_iter()
                    .map(|img| OklabStats::from_image(img, None))
                    .collect();
                let pooled = OklabStats::pool(&stats);
                raw_refs
                    .par_iter()
                    .zip(stats.par_iter())
                    .map(|(img, st)| {
                        harmonize_image_oklab(img, st, &pooled, config.auto_harmonize_strength)
                    })
                    .collect()
            } else {
                Vec::new()
            };
        let work_imgs: Vec<&ImageF32> = if harmonized_owned.is_empty() {
            raw_refs
        } else {
            harmonized_owned.iter().collect()
        };

        let cw = config.canvas_width.max(320);
        let margin = config.margin_px.min(cw / 6);
        let gap = config.gap_px;
        let inner_w = cw.saturating_sub(margin * 2).max(64);
        // 矢量字号：EXIF 参数条 / 副标题 / 主标题
        let exif_px = (cw as f32 / 70.0).clamp(11.0, 40.0);
        let sub_px = (cw as f32 / 52.0).clamp(13.0, 52.0);
        let title_px = (cw as f32 / 26.0).clamp(20.0, 110.0);
        let exif_bar_h = if config.show_exif_bar {
            measure_text("Ag国", exif_px).1 + 12
        } else {
            0
        };
        let title_h = measure_text("Ag国", title_px).1;
        let sub_h = measure_text("Ag国", sub_px).1;
        let has_title = !config.title.trim().is_empty();
        let has_sub = !config.subtitle.trim().is_empty();
        let header_h = if has_title || has_sub {
            let mut h = 16;
            if has_title {
                h += title_h + 6;
            }
            if has_sub {
                h += sub_h + 6;
            }
            h
        } else {
            0
        };

        let default_bg = match config.layout {
            StoryLayout::CinemaTriptych => BackgroundMode::Color {
                rgb: [0.025, 0.025, 0.028],
            },
            StoryLayout::EditorialGrid
            | StoryLayout::HeroPlusStrip
            | StoryLayout::PolaroidGallery => BackgroundMode::Color {
                rgb: [0.93, 0.925, 0.91],
            },
        };
        let bg = resolve_background(&work_imgs, config.background.unwrap_or(default_bg));
        let is_dark_bg = luma_rgb(bg) < 0.25;
        let fg_text = if is_dark_bg {
            [0.88, 0.87, 0.84]
        } else {
            [0.06, 0.06, 0.07]
        };
        let sub_text = if is_dark_bg {
            [0.52, 0.52, 0.50]
        } else {
            [0.24, 0.24, 0.25]
        };

        let mut photo_rects = Vec::new();
        let mut exif_anchors: Vec<(u32, u32, u32, String)> = Vec::new();
        let mut polaroid_cards: Vec<CellRect> = Vec::new();

        let canvas_h = match config.layout {
            StoryLayout::CinemaTriptych => {
                // 经典 2.39:1 电影三联画（取前 3 张，不足 3 张按实际张数排布）
                let count = work_imgs.len().min(3);
                let frame_h = ((inner_w as f32 / 2.35).round() as u32).max(48);
                let mut y = margin + header_h;
                for photo in photos.iter().take(count) {
                    photo_rects.push(CellRect {
                        x: margin,
                        y,
                        width: inner_w,
                        height: frame_h,
                    });
                    if config.show_exif_bar {
                        let txt = photo.exif.format_bar();
                        if !txt.is_empty() {
                            exif_anchors.push((margin, y + frame_h + 6, inner_w, txt));
                        }
                    }
                    y += frame_h + exif_bar_h + gap;
                }
                y.saturating_sub(gap) + margin
            }
            StoryLayout::EditorialGrid => {
                let y0 = margin + header_h;
                let n = work_imgs.len();
                if n == 1 {
                    let h0 = ((inner_w as f32 * work_imgs[0].height as f32
                        / work_imgs[0].width as f32)
                        .round() as u32)
                        .clamp(inner_w / 3, inner_w * 3 / 2);
                    photo_rects.push(CellRect {
                        x: margin,
                        y: y0,
                        width: inner_w,
                        height: h0,
                    });
                    if config.show_exif_bar {
                        let txt = photos[0].exif.format_bar();
                        if !txt.is_empty() {
                            exif_anchors.push((margin, y0 + h0 + 6, inner_w, txt));
                        }
                    }
                    y0 + h0 + exif_bar_h + margin
                } else {
                    // 左侧 62% 宽主图 + 右侧 38% 堆叠辅图，超出 3 张续排底部多列
                    let left_w = ((inner_w - gap) as f32 * 0.62).round() as u32;
                    let right_w = inner_w - gap - left_w;
                    let hero_h = ((left_w as f32 * 0.82).round() as u32).max(96);
                    photo_rects.push(CellRect {
                        x: margin,
                        y: y0,
                        width: left_w,
                        height: hero_h,
                    });
                    if config.show_exif_bar {
                        let txt = photos[0].exif.format_bar();
                        if !txt.is_empty() {
                            exif_anchors.push((margin, y0 + hero_h + 6, left_w, txt));
                        }
                    }
                    let side_count = (n - 1).min(2);
                    let side_h = (hero_h - gap * (side_count as u32 - 1)) / side_count as u32;
                    for s in 0..side_count {
                        let sy = y0 + s as u32 * (side_h + gap);
                        photo_rects.push(CellRect {
                            x: margin + left_w + gap,
                            y: sy,
                            width: right_w,
                            height: side_h,
                        });
                    }
                    let mut cur_y = y0 + hero_h + exif_bar_h + gap;
                    if n > 3 {
                        let rem = n - 3;
                        let cols = rem.min(3) as u32;
                        let rows = (rem as u32).div_ceil(cols);
                        let sub_w = (inner_w - gap * (cols - 1)) / cols;
                        let sub_h = (sub_w * 3 / 4).max(64);
                        for idx in 0..rem {
                            let r = idx as u32 / cols;
                            let c = idx as u32 % cols;
                            let sx = margin + c * (sub_w + gap);
                            let sy = cur_y + r * (sub_h + exif_bar_h + gap);
                            photo_rects.push(CellRect {
                                x: sx,
                                y: sy,
                                width: sub_w,
                                height: sub_h,
                            });
                            if config.show_exif_bar {
                                let txt = photos[3 + idx].exif.format_bar();
                                if !txt.is_empty() {
                                    exif_anchors.push((sx, sy + sub_h + 6, sub_w, txt));
                                }
                            }
                        }
                        cur_y += rows * (sub_h + exif_bar_h + gap);
                    }
                    cur_y.saturating_sub(gap) + margin
                }
            }
            StoryLayout::HeroPlusStrip => {
                let y0 = margin + header_h;
                let hero_h = ((inner_w as f32 * 0.62).round() as u32).max(96);
                photo_rects.push(CellRect {
                    x: margin,
                    y: y0,
                    width: inner_w,
                    height: hero_h,
                });
                if config.show_exif_bar {
                    let txt = photos[0].exif.format_bar();
                    if !txt.is_empty() {
                        exif_anchors.push((margin, y0 + hero_h + 6, inner_w, txt));
                    }
                }
                let mut cur_y = y0 + hero_h + exif_bar_h;
                if work_imgs.len() > 1 {
                    cur_y += gap;
                    let strip_n = (work_imgs.len() - 1) as u32;
                    let tile_w = (inner_w.saturating_sub(gap * (strip_n - 1)) / strip_n).max(32);
                    let tile_h = ((tile_w as f32 * 0.72).round() as u32).max(32);
                    for i in 0..strip_n {
                        let tx = margin + i * (tile_w + gap);
                        photo_rects.push(CellRect {
                            x: tx,
                            y: cur_y,
                            width: tile_w,
                            height: tile_h,
                        });
                        if config.show_exif_bar {
                            let txt = photos[i as usize + 1].exif.format_bar();
                            if !txt.is_empty() {
                                exif_anchors.push((tx, cur_y + tile_h + 6, tile_w, txt));
                            }
                        }
                    }
                    cur_y += tile_h + exif_bar_h;
                }
                cur_y + margin
            }
            StoryLayout::PolaroidGallery => {
                // 单张即全宽哈苏/徕卡画廊相框；多张自动排为 1~3 列画廊拍立得卡片墙
                let cols = match work_imgs.len() {
                    1 => 1u32,
                    2 => 2,
                    _ => 3.min(work_imgs.len() as u32),
                };
                let rows = (work_imgs.len() as u32).div_ceil(cols);
                let card_w = (inner_w.saturating_sub(gap * (cols - 1)) / cols).max(80);
                let card_pad = (card_w / 18).clamp(8, 36);
                let photo_w = card_w.saturating_sub(card_pad * 2).max(32);
                let aspect = if work_imgs.len() == 1 {
                    (work_imgs[0].height as f32 / work_imgs[0].width as f32).clamp(0.45, 1.5)
                } else {
                    0.85
                };
                let photo_h = ((photo_w as f32 * aspect).round() as u32).max(40);
                let chin_h = (photo_h / 4).max(exif_bar_h * 2 + 12);
                let card_h = card_pad + photo_h + chin_h;
                let y0 = margin + header_h;

                for (idx, photo) in photos.iter().enumerate().take(work_imgs.len()) {
                    let r = idx as u32 / cols;
                    let c = idx as u32 % cols;
                    let cx = margin + c * (card_w + gap);
                    let cy = y0 + r * (card_h + gap);
                    polaroid_cards.push(CellRect {
                        x: cx,
                        y: cy,
                        width: card_w,
                        height: card_h,
                    });
                    photo_rects.push(CellRect {
                        x: cx + card_pad,
                        y: cy + card_pad,
                        width: photo_w,
                        height: photo_h,
                    });
                    if config.show_exif_bar {
                        let txt = photo.exif.format_bar();
                        if !txt.is_empty() {
                            exif_anchors.push((
                                cx + card_pad,
                                cy + card_pad
                                    + photo_h
                                    + (chin_h / 2).saturating_sub(exif_bar_h / 2),
                                photo_w,
                                txt,
                            ));
                        }
                    }
                }
                y0 + rows * card_h + rows.saturating_sub(1) * gap + margin
            }
        };

        let mut canvas = filled_canvas(cw, canvas_h, work_imgs[0].domain.clone(), bg);

        // 若为画廊拍立得，先绘卡片软阴影 + 纯白相纸 + 极细内描边
        let card_paper = [0.97, 0.97, 0.965];
        let card_border = [0.76, 0.76, 0.75];
        for card in &polaroid_cards {
            draw_soft_shadow(&mut canvas, *card, 6, 0.12);
            fill_rect(&mut canvas, *card, card_paper);
            stroke_rect(&mut canvas, *card, 1, card_border);
        }

        // 贴入所有照片
        for (i, &rect) in photo_rects.iter().enumerate() {
            if let Some(src) = work_imgs.get(i) {
                let cell_bg = if polaroid_cards.is_empty() {
                    bg
                } else {
                    card_paper
                };
                blit_photo_into_rect(
                    &mut canvas,
                    src,
                    rect,
                    FitMode::Cover,
                    config.corner_radius_px,
                    cell_bg,
                );
            }
        }

        let mut text_pixels_drawn = 0usize;
        // 顶部标题与副标题（矢量中英文，居中）
        let mut ty = margin as i32;
        if has_title {
            let t = config.title.trim();
            let tw = measure_text(t, title_px).0;
            let tx = (cw.saturating_sub(tw) / 2) as i32;
            text_pixels_drawn += draw_text(&mut canvas, t, tx, ty, title_px, fg_text, 1.0);
            ty += (title_h + 6) as i32;
        }
        if has_sub {
            let t = config.subtitle.trim();
            let sw = measure_text(t, sub_px).0;
            let sx = (cw.saturating_sub(sw) / 2) as i32;
            text_pixels_drawn += draw_text(&mut canvas, t, sx, ty, sub_px, sub_text, 1.0);
        }

        // 每张照片的 EXIF 参数条（居中对齐该照片宽，过宽自动缩字号）
        let exif_color = if !polaroid_cards.is_empty() {
            [0.08, 0.08, 0.09]
        } else {
            sub_text
        };
        for (ax, ay, aw, txt) in exif_anchors {
            let mut px = exif_px;
            while px > 8.0 && measure_text(&txt, px).0 > aw {
                px -= 1.0;
            }
            let tw = measure_text(&txt, px).0;
            let tx = if tw < aw { ax + (aw - tw) / 2 } else { ax };
            text_pixels_drawn +=
                draw_text(&mut canvas, &txt, tx as i32, ay as i32, px, exif_color, 1.0);
        }

        // 可选版权水印：默认右下角留白，显式 tiled 才平铺
        let watermark_pixels_drawn = if config.watermark.enabled
            && !config.watermark.text.trim().is_empty()
            && config.watermark.opacity > 1e-4
        {
            if config.watermark.tiled {
                draw_diagonal_watermark(&mut canvas, &config.watermark)
            } else {
                draw_corner_watermark(&mut canvas, &config.watermark, margin)
            }
        } else {
            0
        };

        Ok(StoryCollageResult {
            image: canvas,
            photo_rects,
            text_pixels_drawn,
            watermark_pixels_drawn,
        })
    }
}

/// 胶片双重曝光混合模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DoubleExposureMode {
    /// 经典暗房滤色双重曝光（暗部透出底图，高光自然叠加）。
    #[default]
    Screen,
    /// 变亮双重曝光（保留两帧较亮光影，适合夜景/人像轮廓）。
    Lighten,
    /// 柔光双重曝光（保留层次与对比）。
    SoftLight,
    /// 剪影双重曝光（将风景/纹理精准融进人像亮/暗剪影内部）。
    SilhouetteMask,
}

/// 剪影提取极性。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SilhouettePolarity {
    /// 人像较暗、背景明亮（逆光剪影，最经典）。
    #[default]
    DarkSilhouette,
    /// 主体明亮、背景深暗（暗调棚拍/剪影光）。
    BrightSilhouette,
}

/// 双重曝光参数契约。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DoubleExposureConfig {
    pub mode: DoubleExposureMode,
    /// 第二曝光画面的参与权重（`0.0..=1.0`）。
    pub secondary_weight: f32,
    /// 剪影模式极性（暗主体或亮主体）。
    pub silhouette_polarity: SilhouettePolarity,
    /// 自动剪影亮度门限（场景线性 Rec.2020 亮度，默认 `0.28`）。
    pub silhouette_threshold: f32,
    /// 剪影过渡带宽度。
    pub silhouette_softness: f32,
    /// 剪影边缘高斯羽化半径（像素）。
    pub silhouette_edge_blur: f32,
    /// 剪影外部允许第二曝光轻微渗出的比例（营造真实胶片余韵，默认 `0.06`）。
    pub background_leak: f32,
    /// 自动 Oklab 色调和谐对齐比例（`0.0..=1.0`）。
    pub auto_harmonize_oklab: f32,
    /// 第二张图尺寸不同时的适配方式。
    pub fit_mode: FitMode,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for DoubleExposureConfig {
    fn default() -> Self {
        Self {
            mode: DoubleExposureMode::Screen,
            secondary_weight: 0.85,
            silhouette_polarity: SilhouettePolarity::DarkSilhouette,
            silhouette_threshold: 0.28,
            silhouette_softness: 0.14,
            silhouette_edge_blur: 2.5,
            background_leak: 0.06,
            auto_harmonize_oklab: 0.25,
            fit_mode: FitMode::Cover,
            extra: Extra::new(),
        }
    }
}

/// 双重曝光输出结果。
#[derive(Debug, Clone)]
pub struct DoubleExposureResult {
    pub image: ImageF32,
    /// 实际使用的剪影蒙版（仅在 `SilhouetteMask` 模式下为 `Some`）。
    pub silhouette_mask: Option<GrayF32>,
    /// 剪影覆盖面积占比（`0.0..=1.0`）。
    pub silhouette_coverage: f32,
}

/// 经典胶片双重曝光引擎。
pub struct DoubleExposure;

impl DoubleExposure {
    /// 将 `primary`（如人像/主体）与 `secondary`（如山川/森林/星空）进行胶片双重曝光合成。
    pub fn compose(
        primary: &ImageF32,
        secondary: &ImageF32,
        external_silhouette: Option<&GrayF32>,
        config: &DoubleExposureConfig,
    ) -> Result<DoubleExposureResult> {
        validate_image(primary)?;
        validate_image(secondary)?;
        if let Some(m) = external_silhouette {
            validate_mask(m, primary.width, primary.height)?;
        }

        let w = primary.width;
        let h = primary.height;
        let bg = [0.0, 0.0, 0.0];
        let mut sec_fit = if secondary.width == w && secondary.height == h {
            secondary.clone()
        } else {
            let mut canvas = filled_canvas(w, h, primary.domain.clone(), bg);
            blit_photo_into_rect(
                &mut canvas,
                secondary,
                CellRect {
                    x: 0,
                    y: 0,
                    width: w,
                    height: h,
                },
                config.fit_mode,
                0.0,
                bg,
            );
            canvas
        };

        if config.auto_harmonize_oklab > 1e-4 {
            let p_st = OklabStats::from_image(primary, None);
            let s_st = OklabStats::from_image(&sec_fit, None);
            sec_fit = harmonize_image_oklab(&sec_fit, &s_st, &p_st, config.auto_harmonize_oklab);
        }

        let w_sec = config.secondary_weight.clamp(0.0, 1.0);
        let n_px = w as usize * h as usize;

        let silhouette_mask = if config.mode == DoubleExposureMode::SilhouetteMask {
            let mut mask = if let Some(ext) = external_silhouette {
                ext.clone()
            } else {
                let lo = config.silhouette_threshold - 0.5 * config.silhouette_softness.max(0.02);
                let hi = config.silhouette_threshold + 0.5 * config.silhouette_softness.max(0.02);
                let mut mdata = vec![0.0f32; n_px];
                mdata
                    .par_iter_mut()
                    .zip(primary.data.par_chunks_exact(3))
                    .for_each(|(dst, px)| {
                        let lum = luma_rgb([px[0], px[1], px[2]]);
                        let t = smoothstep(lo, hi, lum);
                        *dst = match config.silhouette_polarity {
                            SilhouettePolarity::DarkSilhouette => 1.0 - t,
                            SilhouettePolarity::BrightSilhouette => t,
                        };
                    });
                GrayF32 {
                    width: w,
                    height: h,
                    data: mdata,
                }
            };
            if config.silhouette_edge_blur > 0.1 {
                mask = gaussian_blur_gray(&mask, config.silhouette_edge_blur);
            }
            Some(mask)
        } else {
            None
        };

        let silhouette_coverage = if let Some(ref m) = silhouette_mask {
            let sum: f64 = m.data.par_iter().map(|&v| v.clamp(0.0, 1.0) as f64).sum();
            (sum / n_px.max(1) as f64) as f32
        } else {
            0.0
        };

        let mut out_data = vec![0.0f32; n_px * 3];
        let leak = config.background_leak.clamp(0.0, 0.5);

        out_data
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(idx, dst)| {
                let b = idx * 3;
                let p = [primary.data[b], primary.data[b + 1], primary.data[b + 2]];
                let s = [sec_fit.data[b], sec_fit.data[b + 1], sec_fit.data[b + 2]];

                match config.mode {
                    DoubleExposureMode::Screen => {
                        for c in 0..3 {
                            let pc = p[c].clamp(0.0, 1.0);
                            let sc = (s[c] * w_sec).clamp(0.0, 1.0);
                            let base = 1.0 - (1.0 - pc) * (1.0 - sc);
                            dst[c] = (base + (p[c] - pc).max(0.0) + (s[c] * w_sec - sc).max(0.0))
                                .max(0.0);
                        }
                    }
                    DoubleExposureMode::Lighten => {
                        for c in 0..3 {
                            let blended = p[c].max(s[c]);
                            dst[c] = (p[c] * (1.0 - w_sec) + blended * w_sec).max(0.0);
                        }
                    }
                    DoubleExposureMode::SoftLight => {
                        for c in 0..3 {
                            let pc = p[c].clamp(0.0, 1.0);
                            let sc = s[c].clamp(0.0, 1.0);
                            let sl =
                                (1.0 - 2.0 * sc) * pc * pc + 2.0 * sc * pc + (p[c] - pc).max(0.0);
                            dst[c] = (p[c] * (1.0 - w_sec) + sl * w_sec).max(0.0);
                        }
                    }
                    DoubleExposureMode::SilhouetteMask => {
                        let m = silhouette_mask
                            .as_ref()
                            .map_or(0.0, |mm| mm.data[idx].clamp(0.0, 1.0));
                        // 剪影内部以滤色+高权重呈现第二画面，保留主体立体轮廓细节；外部保留底图并可微渗
                        let eff_w = (m * w_sec + (1.0 - m) * leak * w_sec).clamp(0.0, 1.0);
                        for c in 0..3 {
                            let pc = p[c].clamp(0.0, 1.0);
                            let sc = s[c].clamp(0.0, 1.0);
                            let screen_in = 1.0 - (1.0 - pc * 0.55) * (1.0 - sc);
                            let inside = screen_in + (s[c] - sc).max(0.0);
                            dst[c] = (p[c] * (1.0 - eff_w) + inside * eff_w).max(0.0);
                        }
                    }
                }
            });

        Ok(DoubleExposureResult {
            image: ImageF32 {
                width: w,
                height: h,
                domain: primary.domain.clone(),
                data: out_data,
            },
            silhouette_mask,
            silhouette_coverage,
        })
    }
}

// ---------- 内部绘图、圆角 SDF、自动主色调与零依赖 5×7 字体 ----------

fn resolve_background(images: &[&ImageF32], mode: BackgroundMode) -> [f32; 3] {
    match mode {
        BackgroundMode::Color { rgb } => [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)],
        BackgroundMode::AutoDominant => {
            // 在 Oklab 空间聚合所有照片的平均色相，克制压缩饱和度并拉成高级画廊中性底色
            let stats: Vec<OklabStats> = images
                .par_iter()
                .map(|img| OklabStats::from_image(img, None))
                .collect();
            let pooled = OklabStats::pool(&stats);
            let l_mean = pooled.mean[0] as f32;
            let a_mean = pooled.mean[1] as f32;
            let b_mean = pooled.mean[2] as f32;
            // 低调护眼：偏亮组给暖纸白，偏暗组给深炭灰，色度保留 35% 形成专属主色调氛围
            let target_l = if l_mean < 0.45 {
                (l_mean * 0.55 + 0.14).clamp(0.16, 0.34)
            } else {
                (l_mean * 0.25 + 0.72).clamp(0.76, 0.94)
            };
            let lab = Vec3::new(target_l, a_mean * 0.35, b_mean * 0.35);
            let rgb = oklab_to_rec2020(lab, matrix::xyz().inverse()).max(Vec3::ZERO);
            let _ = rec2020_to_oklab; // 保持 sym 引用清晰
            [rgb.x, rgb.y, rgb.z]
        }
    }
}

fn filled_canvas(
    width: u32,
    height: u32,
    domain: alba_model::ColorDomain,
    bg: [f32; 3],
) -> ImageF32 {
    let mut data = vec![0.0f32; width as usize * height as usize * 3];
    data.par_chunks_exact_mut(3).for_each(|px| {
        px[0] = bg[0];
        px[1] = bg[1];
        px[2] = bg[2];
    });
    ImageF32 {
        width,
        height,
        domain,
        data,
    }
}

/// 将源图像按 `FitMode` + 抗锯齿圆角 SDF 高质量双三次绘制到画布指定矩形内。
fn blit_photo_into_rect(
    canvas: &mut ImageF32,
    src: &ImageF32,
    rect: CellRect,
    fit_mode: FitMode,
    corner_radius_px: f32,
    bg: [f32; 3],
) {
    if rect.width == 0 || rect.height == 0 {
        return;
    }
    let rw = rect.width as f32;
    let rh = rect.height as f32;
    let sw = src.width as f32;
    let sh = src.height as f32;
    let r = corner_radius_px.clamp(0.0, 0.5 * rw.min(rh));

    let (scale_x, scale_y, off_x, off_y) = match fit_mode {
        FitMode::Cover => {
            let s = (rw / sw).max(rh / sh);
            let drawn_w = sw * s;
            let drawn_h = sh * s;
            (1.0 / s, 1.0 / s, 0.5 * (drawn_w - rw), 0.5 * (drawn_h - rh))
        }
        FitMode::Contain => {
            let s = (rw / sw).min(rh / sh);
            let drawn_w = sw * s;
            let drawn_h = sh * s;
            (
                1.0 / s,
                1.0 / s,
                -0.5 * (rw - drawn_w),
                -0.5 * (rh - drawn_h),
            )
        }
    };

    let cw = canvas.width as usize;
    let y_start = rect.y as usize;
    let y_end = (rect.y + rect.height).min(canvas.height) as usize;
    let x_start = rect.x as usize;
    let x_end = (rect.x + rect.width).min(canvas.width) as usize;
    let half_w = 0.5 * rw;
    let half_h = 0.5 * rh;

    canvas.data[y_start * cw * 3..y_end * cw * 3]
        .par_chunks_exact_mut(cw * 3)
        .enumerate()
        .for_each(|(dy, row)| {
            let ly = dy as f32 + 0.5;
            let sy = (ly + off_y) * scale_y - 0.5;
            for x in x_start..x_end {
                let lx = (x - x_start) as f32 + 0.5;
                let alpha = if r > 0.25 {
                    // 圆角矩形精确有向距离场（SDF）抗锯齿
                    let px = (lx - half_w).abs() - (half_w - r);
                    let py = (ly - half_h).abs() - (half_h - r);
                    let outside = px.max(0.0).hypot(py.max(0.0));
                    let inside = px.max(py).min(0.0);
                    let sdf = outside + inside - r;
                    (0.5 - sdf).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                if alpha <= 1e-4 {
                    continue;
                }

                let sx = (lx + off_x) * scale_x - 0.5;
                let rgb = if fit_mode == FitMode::Contain
                    && (sx < -0.5 || sx > sw - 0.5 || sy < -0.5 || sy > sh - 0.5)
                {
                    bg
                } else {
                    let s = sample_bicubic_rgb(src, sx, sy);
                    [s[0].max(0.0), s[1].max(0.0), s[2].max(0.0)]
                };

                let base = x * 3;
                let inv = 1.0 - alpha;
                row[base] = row[base] * inv + rgb[0] * alpha;
                row[base + 1] = row[base + 1] * inv + rgb[1] * alpha;
                row[base + 2] = row[base + 2] * inv + rgb[2] * alpha;
            }
        });
}

fn fill_rect(canvas: &mut ImageF32, rect: CellRect, color: [f32; 3]) {
    let cw = canvas.width as usize;
    let y0 = rect.y.min(canvas.height) as usize;
    let y1 = (rect.y + rect.height).min(canvas.height) as usize;
    let x0 = rect.x.min(canvas.width) as usize;
    let x1 = (rect.x + rect.width).min(canvas.width) as usize;
    for y in y0..y1 {
        let row = &mut canvas.data[y * cw * 3..(y + 1) * cw * 3];
        for x in x0..x1 {
            row[x * 3] = color[0];
            row[x * 3 + 1] = color[1];
            row[x * 3 + 2] = color[2];
        }
    }
}

fn stroke_rect(canvas: &mut ImageF32, rect: CellRect, thickness: u32, color: [f32; 3]) {
    let t = thickness.max(1);
    fill_rect(
        canvas,
        CellRect {
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: t.min(rect.height),
        },
        color,
    );
    fill_rect(
        canvas,
        CellRect {
            x: rect.x,
            y: rect.y + rect.height.saturating_sub(t),
            width: rect.width,
            height: t.min(rect.height),
        },
        color,
    );
    fill_rect(
        canvas,
        CellRect {
            x: rect.x,
            y: rect.y,
            width: t.min(rect.width),
            height: rect.height,
        },
        color,
    );
    fill_rect(
        canvas,
        CellRect {
            x: rect.x + rect.width.saturating_sub(t),
            y: rect.y,
            width: t.min(rect.width),
            height: rect.height,
        },
        color,
    );
}

fn draw_soft_shadow(canvas: &mut ImageF32, rect: CellRect, radius: u32, strength: f32) {
    let cw = canvas.width as i32;
    let ch = canvas.height as i32;
    let r = radius as i32;
    let y0 = (rect.y as i32 + 2).max(0);
    let y1 = (rect.y as i32 + rect.height as i32 + r + 2).min(ch);
    let x0 = (rect.x as i32 + 2).max(0);
    let x1 = (rect.x as i32 + rect.width as i32 + r + 2).min(cw);
    for y in y0..y1 {
        for x in x0..x1 {
            let dx = if x < rect.x as i32 {
                rect.x as i32 - x
            } else if x >= (rect.x + rect.width) as i32 {
                x - (rect.x + rect.width) as i32 + 1
            } else {
                0
            };
            let dy = if y < rect.y as i32 {
                rect.y as i32 - y
            } else if y >= (rect.y + rect.height) as i32 {
                y - (rect.y + rect.height) as i32 + 1
            } else {
                0
            };
            let dist = ((dx * dx + dy * dy) as f32).sqrt();
            if dist <= r as f32 {
                let falloff = (1.0 - dist / (r as f32 + 1.0)).powi(2) * strength;
                let idx = (y as usize * canvas.width as usize + x as usize) * 3;
                let mult = 1.0 - falloff;
                canvas.data[idx] *= mult;
                canvas.data[idx + 1] *= mult;
                canvas.data[idx + 2] *= mult;
            }
        }
    }
}

/// 计算 5×7 像素字体的字符串渲染宽度（像素）。
pub fn measure_text_5x7(text: &str, scale: u32) -> u32 {
    let s = scale.max(1);
    let n = text.chars().count() as u32;
    if n == 0 { 0 } else { n * 6 * s - s }
}

/// 用零依赖 5×7 像素字体在画布上印刻字符串，返回实际着色像素数。
pub fn draw_text_5x7(
    canvas: &mut ImageF32,
    text: &str,
    x0: i32,
    y0: i32,
    scale: u32,
    color: [f32; 3],
    opacity: f32,
) -> usize {
    let s = scale.max(1) as i32;
    let alpha = opacity.clamp(0.0, 1.0);
    if alpha <= 1e-4 {
        return 0;
    }
    let inv = 1.0 - alpha;
    let cw = canvas.width as i32;
    let ch = canvas.height as i32;
    let mut drawn = 0usize;
    let mut cursor_x = x0;

    for ch_val in text.chars() {
        let rows = glyph_5x7(ch_val);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    for sy in 0..s {
                        let py = y0 + ry as i32 * s + sy;
                        if py < 0 || py >= ch {
                            continue;
                        }
                        for sx in 0..s {
                            let px = cursor_x + rx * s + sx;
                            if px < 0 || px >= cw {
                                continue;
                            }
                            let idx = (py as usize * canvas.width as usize + px as usize) * 3;
                            canvas.data[idx] = canvas.data[idx] * inv + color[0] * alpha;
                            canvas.data[idx + 1] = canvas.data[idx + 1] * inv + color[1] * alpha;
                            canvas.data[idx + 2] = canvas.data[idx + 2] * inv + color[2] * alpha;
                            drawn += 1;
                        }
                    }
                }
            }
        }
        cursor_x += 6 * s;
    }
    drawn
}

fn watermark_px(canvas: &ImageF32, wm: &WatermarkConfig) -> f32 {
    if wm.size_px > 0.0 {
        wm.size_px
    } else {
        (canvas.width as f32 / 48.0).clamp(12.0, 64.0) * wm.scale.max(1) as f32
    }
}

/// 右下角留白处印刻水印；底色太接近水印色时自动换深/浅色保证可读。
fn draw_corner_watermark(canvas: &mut ImageF32, wm: &WatermarkConfig, margin: u32) -> usize {
    let (w, h, m) = rasterize_text(wm.text.trim(), watermark_px(canvas, wm));
    if w == 0 || h == 0 || canvas.width < w + 4 || canvas.height < h + 4 {
        return 0;
    }
    let pad = (canvas.width / 80).max(6);
    let x0 = canvas.width - w - pad.max(margin.min(canvas.width / 12));
    // 底部留白够高就放在留白正中，否则贴照片右下角内侧
    let y0 = if margin >= h + 6 {
        canvas.height - margin / 2 - h / 2
    } else {
        canvas.height - h - pad
    };
    let mut lum = 0.0f32;
    let mut n = 0.0f32;
    for y in y0..(y0 + h).min(canvas.height) {
        for x in x0..(x0 + w).min(canvas.width) {
            let i = (y as usize * canvas.width as usize + x as usize) * 3;
            lum += luma_rgb([canvas.data[i], canvas.data[i + 1], canvas.data[i + 2]]);
            n += 1.0;
        }
    }
    let bg = lum / n.max(1.0);
    let color = if (luma_rgb(wm.color) - bg).abs() < 0.3 {
        if bg > 0.3 {
            [0.03, 0.03, 0.035]
        } else {
            [0.92, 0.92, 0.9]
        }
    } else {
        wm.color
    };
    // 角落水印需要看得见：不透明度至少 0.45
    let opacity = wm.opacity.clamp(0.45, 1.0);
    blend_mask(canvas, (w, h, &m), x0 as i32, y0 as i32, color, opacity)
}

/// 在全画布斜向平铺印刻抗锯齿版权水印。
fn draw_diagonal_watermark(canvas: &mut ImageF32, wm: &WatermarkConfig) -> usize {
    let text = wm.text.trim();
    let (tw, th, stamp) = rasterize_text(text, watermark_px(canvas, wm));
    let (tw, th) = (tw as usize, th as usize);
    if tw == 0 || th == 0 {
        return 0;
    }

    let rad = wm.angle_deg.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let period_x = (tw as u32 + wm.spacing_px.max(40)) as f32;
    let period_y = (th as u32 + wm.spacing_px.max(40) * 3 / 4) as f32;
    let opacity = wm.opacity.clamp(0.0, 1.0);
    let color = wm.color;
    let cw = canvas.width as usize;

    let drawn: usize = canvas
        .data
        .par_chunks_exact_mut(cw * 3)
        .enumerate()
        .map(|(y, row)| {
            let yf = y as f32;
            let mut row_drawn = 0usize;
            for x in 0..cw {
                let xf = x as f32;
                // 旋转到水印坐标系并取模平铺
                let u = (xf * cos_a - yf * sin_a).rem_euclid(period_x);
                let v = (xf * sin_a + yf * cos_a).rem_euclid(period_y);
                let ui = u.floor() as usize;
                let vi = v.floor() as usize;
                if ui < tw && vi < th {
                    let cov = stamp[vi * tw + ui];
                    if cov > 0.02 {
                        let a = opacity * cov;
                        let inv = 1.0 - a;
                        let base = x * 3;
                        row[base] = row[base] * inv + color[0] * a;
                        row[base + 1] = row[base + 1] * inv + color[1] * a;
                        row[base + 2] = row[base + 2] * inv + color[2] * a;
                        if cov > 0.1 {
                            row_drawn += 1;
                        }
                    }
                }
            }
            row_drawn
        })
        .sum();
    drawn
}

/// 内置零依赖 5×7 ASCII 像素点阵字模（高位在左，5 bit × 7 行）。
pub(crate) fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x08, 0x1E, 0x08, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11],
        'n' => [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        '©' => [0x0E, 0x11, 0x16, 0x14, 0x16, 0x11, 0x0E],
        '°' => [0x06, 0x09, 0x06, 0x00, 0x00, 0x00, 0x00],
        '×' => [0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x00],
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        _ => [0x00, 0x0E, 0x01, 0x02, 0x04, 0x00, 0x04],
    }
}
