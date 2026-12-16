//! Evoto 式同场景组内一致性校准。
//!
//! 在中间调主体区计算鲁棒对数亮度中位数与灰平衡质心，
//! 相对锚点帧输出每张图的相对曝光补偿 `delta_ev`（默认钳位 ±1.5 EV）与相对色温/色调微调。

use alba_model::{AlbaError, GlobalWhiteboxParams, Result};

use crate::preview::RgbFrame;

/// 组内一致性校准参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneConsistencyConfig {
    /// 相对曝光补偿钳位上限（绝对值，默认 1.5 EV）
    pub max_delta_ev: f32,
    /// 相对色温微调钳位上限（绝对值，开尔文近似增量，默认 1200 K）
    pub max_delta_temperature_k: f32,
    /// 相对色调微调钳位上限（绝对值，-150…150 口径，默认 30.0）
    pub max_delta_tint: f32,
    /// 是否优先采集中央 60% 主体区（降低边角天空/暗角干扰）
    pub prefer_center_subject: bool,
}

impl Default for SceneConsistencyConfig {
    fn default() -> Self {
        Self {
            max_delta_ev: 1.5,
            max_delta_temperature_k: 1200.0,
            max_delta_tint: 30.0,
            prefer_center_subject: true,
        }
    }
}

/// 单张图像在中间调主体区的鲁棒亮度与灰平衡统计。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MidtoneSceneStats {
    /// 中间调主体区对数亮度中位数 `median(log2(Y_linear))`
    pub median_log2_luma: f32,
    /// 中间调灰平衡对数红蓝比中位数 `median(log2(R / B))`（暖正冷负）
    pub median_log2_rb: f32,
    /// 中间调灰平衡对数绿品偏离 `median(log2(G / sqrt(R * B)))`（绿正品负）
    pub median_log2_gm: f32,
    /// 有效中间调像素占比（0…1）
    pub valid_ratio: f32,
}

/// 单张图像相对于锚点帧的一组一致性微调量。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConsistencyAdjustment {
    pub index: usize,
    pub is_anchor: bool,
    /// 相对曝光补偿（EV，钳位 `±max_delta_ev`）
    pub delta_ev: f32,
    /// 相对色温偏移（K，正值偏暖、负值偏冷）
    pub delta_temperature_k: f32,
    /// 相对色调偏移（绿负/品正）
    pub delta_tint: f32,
}

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let x = f32::from(v) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn median_in_place(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    let (_, median, _) = values.select_nth_unstable_by(mid, f32::total_cmp);
    *median
}

/// 提取单帧中间调主体区的鲁棒对数亮度中位数与灰平衡质心。
pub fn extract_midtone_stats(frame: &RgbFrame, prefer_center_subject: bool) -> MidtoneSceneStats {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 {
        return MidtoneSceneStats {
            median_log2_luma: -2.5,
            median_log2_rb: 0.0,
            median_log2_gm: 0.0,
            valid_ratio: 0.0,
        };
    }

    let (x0, x1, y0, y1) = if prefer_center_subject && w >= 16 && h >= 16 {
        (w / 5, w - w / 5, h / 5, h - h / 5)
    } else {
        (0, w, 0, h)
    };

    // 控制采样量至约 16K 点，既足够鲁棒又保证整组 < 2 ms
    let roi_pixels = (x1 - x0) * (y1 - y0);
    let stride = ((roi_pixels / 16_384) as f32).sqrt().floor() as usize;
    let step = stride.max(1);

    let mut log_y = Vec::with_capacity(roi_pixels / (step * step) + 1);
    let mut neutral_rb = Vec::with_capacity(log_y.capacity());
    let mut neutral_gm = Vec::with_capacity(log_y.capacity());
    let mut all_rb = Vec::with_capacity(log_y.capacity());
    let mut all_gm = Vec::with_capacity(log_y.capacity());
    let mut sampled = 0usize;

    let mut y = y0;
    while y < y1 {
        let row = y * w;
        let mut x = x0;
        while x < x1 {
            sampled += 1;
            let idx = (row + x) * 3;
            let r8 = frame.rgb[idx];
            let g8 = frame.rgb[idx + 1];
            let b8 = frame.rgb[idx + 2];

            // 剔除溢出与死黑像素
            if r8 > 4 && g8 > 4 && b8 > 4 && r8 < 251 && g8 < 251 && b8 < 251 {
                let r = srgb_u8_to_linear(r8).max(1e-5);
                let g = srgb_u8_to_linear(g8).max(1e-5);
                let b = srgb_u8_to_linear(b8).max(1e-5);
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;

                // 中间调窗口：线性亮度 0.03…0.80
                if (0.03..=0.80).contains(&luma) {
                    log_y.push(luma.log2());
                    let rb = (r / b).log2();
                    let gm = (g / (r * b).sqrt()).log2();
                    all_rb.push(rb);
                    all_gm.push(gm);

                    // 低彩度近中性像素优先用于灰平衡质心
                    if rb.abs() < 0.65 && gm.abs() < 0.45 {
                        neutral_rb.push(rb);
                        neutral_gm.push(gm);
                    }
                }
            }
            x += step;
        }
        y += step;
    }

    let valid_ratio = if sampled > 0 {
        log_y.len() as f32 / sampled as f32
    } else {
        0.0
    };

    if log_y.is_empty() {
        // 极端全黑/全白图退回全图对数亮度中位数
        let mut fallback = Vec::with_capacity(sampled.max(1));
        let mut y = y0;
        while y < y1 {
            let row = y * w;
            let mut x = x0;
            while x < x1 {
                let idx = (row + x) * 3;
                let r = srgb_u8_to_linear(frame.rgb[idx]).max(1e-5);
                let g = srgb_u8_to_linear(frame.rgb[idx + 1]).max(1e-5);
                let b = srgb_u8_to_linear(frame.rgb[idx + 2]).max(1e-5);
                fallback.push((0.2126 * r + 0.7152 * g + 0.0722 * b).log2());
                x += step;
            }
            y += step;
        }
        return MidtoneSceneStats {
            median_log2_luma: median_in_place(&mut fallback),
            median_log2_rb: 0.0,
            median_log2_gm: 0.0,
            valid_ratio: 0.0,
        };
    }

    let use_neutral = neutral_rb.len() * 10 >= all_rb.len().max(1);
    let med_rb = if use_neutral {
        median_in_place(&mut neutral_rb)
    } else {
        median_in_place(&mut all_rb)
    };
    let med_gm = if use_neutral {
        median_in_place(&mut neutral_gm)
    } else {
        median_in_place(&mut all_gm)
    };

    MidtoneSceneStats {
        median_log2_luma: median_in_place(&mut log_y),
        median_log2_rb: med_rb,
        median_log2_gm: med_gm,
        valid_ratio,
    }
}

/// 对一组同场景图像相对于 `anchor_index` 做组内曝光与灰平衡一致性校准。
pub fn calibrate_scene_group(
    frames: &[&RgbFrame],
    anchor_index: usize,
    config: &SceneConsistencyConfig,
) -> Result<Vec<ConsistencyAdjustment>> {
    if frames.is_empty() {
        return Ok(Vec::new());
    }
    if anchor_index >= frames.len() {
        return Err(AlbaError::NotFound(format!(
            "锚点索引 {anchor_index} 超出同场景组长度 {}",
            frames.len()
        )));
    }

    let stats: Vec<MidtoneSceneStats> = frames
        .iter()
        .map(|f| extract_midtone_stats(f, config.prefer_center_subject))
        .collect();
    let anchor = stats[anchor_index];

    let max_ev = config.max_delta_ev.abs();
    let max_temp = config.max_delta_temperature_k.abs();
    let max_tint = config.max_delta_tint.abs();

    let adjustments = stats
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if i == anchor_index {
                return ConsistencyAdjustment {
                    index: i,
                    is_anchor: true,
                    delta_ev: 0.0,
                    delta_temperature_k: 0.0,
                    delta_tint: 0.0,
                };
            }
            let delta_ev = (anchor.median_log2_luma - s.median_log2_luma).clamp(-max_ev, max_ev);
            // 锚点更暖（log2(R/B) 更大）→ 当前图需要增加色温；按 1 stop R/B 偏移 ≈ 1800 K 标定
            let delta_temperature_k =
                ((anchor.median_log2_rb - s.median_log2_rb) * 1800.0).clamp(-max_temp, max_temp);
            // 绿正品负：当前图比锚点更绿（s.gm > anchor.gm）→ 增加品红（正向 tint）
            let delta_tint =
                ((s.median_log2_gm - anchor.median_log2_gm) * 90.0).clamp(-max_tint, max_tint);

            ConsistencyAdjustment {
                index: i,
                is_anchor: false,
                delta_ev,
                delta_temperature_k,
                delta_tint,
            }
        })
        .collect();

    Ok(adjustments)
}

/// 将一致性校准量叠加到 `GlobalWhiteboxParams` 上（保持相对增量语义，不覆盖用户原有微调方向）。
pub fn apply_consistency_to_params(params: &mut GlobalWhiteboxParams, adj: &ConsistencyAdjustment) {
    params.exposure_ev += adj.delta_ev;
    if adj.delta_temperature_k.abs() > 1e-3 {
        let base_k = params.temperature_k.unwrap_or(5500.0);
        params.temperature_k = Some((base_k + adj.delta_temperature_k).clamp(2000.0, 25000.0));
    }
    if adj.delta_tint.abs() > 1e-3 {
        let base_tint = params.tint.unwrap_or(0.0);
        params.tint = Some((base_tint + adj.delta_tint).clamp(-150.0, 150.0));
    }
}
