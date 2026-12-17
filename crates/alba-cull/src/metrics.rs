//! 防误判焦点锐度评估与分通道曝光/死黑诊断。
//!
//! - 修正拉普拉斯方差（Modified Laplacian, Nayar & Nakagawa）+ Tenengrad Sobel 梯度能量；
//! - 在高显著网格 Top-3 区域（或指定对焦点周围 25% 区域）计算主体锐度，避免大光圈虚化背景拉低全图锐度导致误判失焦；
//! - 同步统计 R/G/B 分通道高光溢出与暗部死黑像素占比。

use alba_model::{AssetId, CullPick, CullReport, Extra};

use crate::preview::RgbFrame;

/// 归一化对焦点坐标（0…1，原点左上）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FocusPoint {
    pub x: f32,
    pub y: f32,
}

/// 锐度与曝光诊断细项。
#[derive(Debug, Clone, PartialEq)]
pub struct FrameQualityMetrics {
    /// 焦点区 / Top-3 显著网格综合锐度（ML 方差 + 归一化 Tenengrad）
    pub sharpness_focus: f32,
    /// 全图综合锐度
    pub sharpness_global: f32,
    /// 焦点区修正拉普拉斯方差
    pub modified_laplacian_var: f32,
    /// 焦点区 Tenengrad 梯度能量（均值）
    pub tenengrad_energy: f32,
    /// R/G/B 分通道高光溢出像素占比（%）
    pub clipped_highlights_pct: [f32; 3],
    /// R/G/B 分通道暗部死黑像素占比（%）
    pub crushed_shadows_pct: [f32; 3],
    /// 0…1 综合选片评分
    pub score: f32,
    /// 中文诊断说明
    pub notes: Vec<String>,
}

/// 将 RGB8 图像转为 0…255 浮点亮度图（Rec.709 权重）。
pub(crate) fn rgb_to_luma(frame: &RgbFrame) -> Vec<f32> {
    let n = (frame.width as usize) * (frame.height as usize);
    let mut luma = Vec::with_capacity(n);
    for px in frame.rgb.as_chunks::<3>().0 {
        luma.push(
            0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2]),
        );
    }
    luma
}

/// 计算指定矩形区域 `[x0..x1, y0..y1)` 的修正拉普拉斯方差与 Tenengrad 梯度能量。
fn region_sharpness(
    luma: &[f32],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> (f32, f32) {
    let sx = x0.max(1);
    let sy = y0.max(1);
    let ex = x1.min(width.saturating_sub(1));
    let ey = y1.min(height.saturating_sub(1));
    if ex <= sx || ey <= sy {
        return (0.0, 0.0);
    }

    let mut count = 0u64;
    let mut ml_sum = 0.0f64;
    let mut ml_sq_sum = 0.0f64;
    let mut ten_sum = 0.0f64;

    for y in sy..ey {
        let row = y * width;
        let row_up = (y - 1) * width;
        let row_dn = (y + 1) * width;
        for x in sx..ex {
            let c = luma[row + x];
            let l = luma[row + x - 1];
            let r = luma[row + x + 1];
            let u = luma[row_up + x];
            let d = luma[row_dn + x];

            // Modified Laplacian: |2c - l - r| + |2c - u - d|
            let ml = f64::from((2.0 * c - l - r).abs() + (2.0 * c - u - d).abs());
            ml_sum += ml;
            ml_sq_sum += ml * ml;

            // Sobel Tenengrad: Gx^2 + Gy^2
            let ul = luma[row_up + x - 1];
            let ur = luma[row_up + x + 1];
            let dl = luma[row_dn + x - 1];
            let dr = luma[row_dn + x + 1];
            let gx = f64::from((ur + 2.0 * r + dr) - (ul + 2.0 * l + dl));
            let gy = f64::from((dl + 2.0 * d + dr) - (ul + 2.0 * u + ur));
            ten_sum += gx * gx + gy * gy;

            count += 1;
        }
    }

    if count == 0 {
        return (0.0, 0.0);
    }
    let n = count as f64;
    let ml_mean = ml_sum / n;
    let ml_var = (ml_sq_sum / n - ml_mean * ml_mean).max(0.0);
    let ten_mean = ten_sum / n;
    (ml_var as f32, ten_mean as f32)
}

#[inline]
fn combine_sharpness(ml_var: f32, tenengrad: f32) -> f32 {
    // 经验量纲统一：Tenengrad 采用 Sobel 8× 权重，平方后量级约为 ML 方差的 ~12 倍
    ml_var + 0.08 * tenengrad
}

/// 统计 R/G/B 分通道高光溢出（>= 253）与暗部死黑（<= 2）像素占比（0…100%）。
pub fn compute_channel_clipping(frame: &RgbFrame) -> ([f32; 3], [f32; 3]) {
    let total = (frame.width as usize) * (frame.height as usize);
    if total == 0 {
        return ([0.0; 3], [0.0; 3]);
    }
    let mut hi = [0u64; 3];
    let mut lo = [0u64; 3];
    for px in frame.rgb.as_chunks::<3>().0 {
        for c in 0..3 {
            if px[c] >= 253 {
                hi[c] += 1;
            } else if px[c] <= 2 {
                lo[c] += 1;
            }
        }
    }
    let inv = 100.0 / total as f64;
    (
        [
            (hi[0] as f64 * inv) as f32,
            (hi[1] as f64 * inv) as f32,
            (hi[2] as f64 * inv) as f32,
        ],
        [
            (lo[0] as f64 * inv) as f32,
            (lo[1] as f64 * inv) as f32,
            (lo[2] as f64 * inv) as f32,
        ],
    )
}

/// 评估单张预览图的焦点锐度、全图锐度、分通道溢出/死黑与综合选片分。
pub fn evaluate_frame_quality(
    frame: &RgbFrame,
    focus_point: Option<FocusPoint>,
) -> FrameQualityMetrics {
    evaluate_frame_quality_with_exif(frame, focus_point, &Default::default())
}

/// 结合实际拍摄光圈区分浅景深与大片遮挡，缺失 EXIF 时不推断大光圈。
pub fn evaluate_frame_quality_with_exif(
    frame: &RgbFrame,
    focus_point: Option<FocusPoint>,
    exif: &crate::ExifSummary,
) -> FrameQualityMetrics {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let luma = rgb_to_luma(frame);

    let (global_ml_var, global_ten) = region_sharpness(&luma, w, h, 0, 0, w, h);
    let sharpness_global = combine_sharpness(global_ml_var, global_ten);

    let (modified_laplacian_var, tenengrad_energy, sharpness_focus) = if let Some(fp) = focus_point
    {
        // 指定对焦点周围 25%×25% 区域
        let cx = (fp.x.clamp(0.0, 1.0) * w as f32) as usize;
        let cy = (fp.y.clamp(0.0, 1.0) * h as f32) as usize;
        let half_w = ((w as f32 * 0.125).round() as usize).max(4);
        let half_h = ((h as f32 * 0.125).round() as usize).max(4);
        let x0 = cx.saturating_sub(half_w);
        let y0 = cy.saturating_sub(half_h);
        let x1 = (cx + half_w).min(w);
        let y1 = (cy + half_h).min(h);
        let (ml, ten) = region_sharpness(&luma, w, h, x0, y0, x1, y1);
        (ml, ten, combine_sharpness(ml, ten))
    } else {
        // 8×6 高显著网格 Top-3 区域均值，防大光圈虚化误判失焦
        const COLS: usize = 8;
        const ROWS: usize = 6;
        let mut tiles = Vec::with_capacity(COLS * ROWS);
        for r in 0..ROWS {
            let y0 = r * h / ROWS;
            let y1 = (r + 1) * h / ROWS;
            for c in 0..COLS {
                let x0 = c * w / COLS;
                let x1 = (c + 1) * w / COLS;
                let (ml, ten) = region_sharpness(&luma, w, h, x0, y0, x1, y1);
                let combined = combine_sharpness(ml, ten);
                tiles.push((combined, ml, ten));
            }
        }
        tiles.sort_by(|a, b| b.0.total_cmp(&a.0));
        let top_n = tiles.len().min(3);
        if top_n == 0 {
            (global_ml_var, global_ten, sharpness_global)
        } else {
            let inv = 1.0 / top_n as f32;
            let s = tiles[..top_n].iter().map(|t| t.0).sum::<f32>() * inv;
            let ml = tiles[..top_n].iter().map(|t| t.1).sum::<f32>() * inv;
            let ten = tiles[..top_n].iter().map(|t| t.2).sum::<f32>() * inv;
            (ml, ten, s)
        }
    };

    let (clipped_highlights_pct, crushed_shadows_pct) = compute_channel_clipping(frame);

    // 将锐度与曝光健康度映射到 0…1 综合分
    let sharp_norm = (sharpness_focus / (sharpness_focus + 220.0)).clamp(0.0, 1.0);
    // 饱和蓝天常仅蓝通道触顶。保留通道诊断，过曝扣分与提示只统计无可恢复颜色的白点。
    let max_clip = 100.
        * frame
            .rgb
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|px| px.iter().all(|&v| v >= 253))
            .count() as f32
        / (w * h).max(1) as f32;
    let max_crush = crushed_shadows_pct.iter().copied().fold(0.0f32, f32::max);
    let exposure_penalty = ((max_clip / 30.0).min(0.35) + (max_crush / 40.0).min(0.25)).min(0.5);
    let mut score = (sharp_norm * (1.0 - exposure_penalty)).clamp(0.0, 1.0);

    let mut notes = Vec::new();
    let wide = exif.f_number.is_some_and(|n| n > 0. && n <= 2.2);
    // 分别测四条边的死黑比例，以及整幅细纹密度。车窗轮廓的单条强边会抬高 Top-3 锐度。
    let mut dark = [0usize; 4];
    let mut counts = [0usize; 4];
    let mut texture = 0.;
    let mut low = 255f32;
    let mut high = 0f32;
    for (i, &v) in luma.iter().enumerate().step_by(3) {
        let (x, y) = (i % w, i / w);
        if x > 0 && y > 0 {
            texture += ((v - luma[i - 1]).abs() + (v - luma[i - w]).abs()).min(40.);
        }
        low = low.min(v);
        high = high.max(v);
        for (k, edge) in [x < w / 8, x >= w - w / 8, y < h / 8, y >= h - h / 8]
            .into_iter()
            .enumerate()
        {
            if edge {
                counts[k] += 1;
                dark[k] += usize::from(v < 12.);
            }
        }
    }
    let blocked = (0..4).any(|k| counts[k] > 0 && dark[k] * 4 >= counts[k] * 3);
    let smooth_scene = texture < 3.8 * luma.len().div_ceil(3) as f32;
    let narrow = exif.f_number.is_some_and(|n| n >= 4.);
    if blocked || (narrow && smooth_scene && (high - low > 140. || sharpness_focus < 80.)) {
        notes.push("边缘遮挡或大面积虚焦，缺少有效纹理".into());
        score = 0.;
    } else if sharpness_focus < 25.0 {
        notes.push("主体虚焦，细节不足".into());
        score = 0.;
    } else if sharpness_focus < 35.0 {
        notes.push("主体可能失焦".into());
    } else if wide && sharpness_focus > sharpness_global * 2.5 && sharpness_focus >= 80.0 {
        notes.push("大光圈浅景深（主体清晰）".into());
    }
    if max_clip >= 5.0 {
        notes.push(format!("高光溢出 {max_clip:.1}%"));
    }
    if max_crush >= 10.0 {
        notes.push(format!("暗部死黑 {max_crush:.1}%"));
    }

    FrameQualityMetrics {
        sharpness_focus,
        sharpness_global,
        modified_laplacian_var,
        tenengrad_energy,
        clipped_highlights_pct,
        crushed_shadows_pct,
        score,
        notes,
    }
}

/// 将单帧质量指标组装为 `alba_model::CullReport`（零重造类型）。
pub fn build_cull_report(asset_id: AssetId, metrics: &FrameQualityMetrics) -> CullReport {
    let pick = if metrics.score == 0. || metrics.sharpness_focus < 25.0 {
        CullPick::Reject
    } else {
        CullPick::Unrated
    };
    CullReport {
        asset_id,
        pick,
        score: metrics.score,
        sharpness_focus: metrics.sharpness_focus,
        sharpness_global: metrics.sharpness_global,
        clipped_highlights_pct: metrics.clipped_highlights_pct,
        crushed_shadows_pct: metrics.crushed_shadows_pct,
        burst_group: None,
        faces: 0,
        eyes_closed: None,
        notes: metrics.notes.clone(),
        extra: Extra::new(),
    }
}
