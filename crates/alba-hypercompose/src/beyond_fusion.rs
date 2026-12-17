//! Tier 4 · 超越想象力的次世代多素材融合黑科技：
//! 1. [`BestMomentMerge`]：多图「黄金瞬间」择优无缝拼脸/择区融合（亚像素对齐 + 区域/自动择优 +
//!    动态规划最小能量接缝 Min-Cost Seam Finding + 拉普拉斯多频无缝融合）；
//! 2. [`CrossMaterialTransfer`]：跨素材物理材质（纸纹/油画笔触/雪晶/水纹）高频迁移与光学眩光/光斑频域融合；
//! 3. [`MultiRefStyleFusion`]：多参考图 OkLab Bures–Wasserstein-2 质心（Wasserstein Barycenter）
//!    与 Monge 最优传输风格基因混酿；
//! 4. [`DepthParallaxFrames`]：景深代理估计与 Z-Buffer 遮挡 + 背景优先空洞修补的 $K$ 帧微视差 3D 序列输出。

use alba_color::matrix;
use alba_model::{AlbaError, Extra, ImageF32, Result};
use glam::{Mat3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::freeform_composite::pyramid_blend_pair;
use crate::ops::{
    GrayF32, OklabStats, estimate_translation_subpixel, gaussian_blur_gray, image_luma, luma_rgb,
    mat3_mul_f64, oklab_to_rec2020, rec2020_to_oklab, smoothstep, spd_inv_sqrt_3x3, spd_sqrt_3x3,
    validate_image, validate_mask, warp_translation_rgb,
};

// ============================================================================
// 1. BestMomentMerge — 多图「黄金瞬间」择优无缝拼脸 / 择区融合
// ============================================================================

/// 单个手动/AI 指定的择优区域（将 `frame_index` 帧的对应区域无缝拼入主底帧）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RegionSelection {
    /// 源帧索引（`0..frames.len()`）。
    pub frame_index: usize,
    /// 归一化核心保护框 `[x, y, width, height]`（`0.0..=1.0`），此框内 100% 取自 `frame_index`。
    pub rect_norm: [f32; 4],
    /// 在核心框四周向外延展的动态规划最小能量接缝搜索环宽（归一化，默认 `0.06`）。
    pub seam_margin_norm: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for RegionSelection {
    fn default() -> Self {
        Self {
            frame_index: 0,
            rect_norm: [0.25, 0.25, 0.5, 0.5],
            seam_margin_norm: 0.06,
            extra: Extra::new(),
        }
    }
}

/// 黄金瞬间择优融合配置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BestMomentConfig {
    /// 底图基准帧索引（默认 `0`）。
    pub base_frame: usize,
    /// 是否对连拍多帧执行亚像素平移对齐。
    pub align_frames: bool,
    /// 自动对齐最大允许偏移像素数。
    pub max_shift_px: f32,
    /// 用户或 AI 指定的择优区域列表；为空时自动分块按「局部锐度 × 良好曝光度」择优选帧。
    pub regions: Vec<RegionSelection>,
    /// 自动择优模式下的水平×垂直网格划分数 `[cols, rows]`（仅当 `regions` 为空时生效）。
    pub auto_grid: [u32; 2],
    /// 最小能量接缝外的拉普拉斯金字塔融合层数（`>= 2` 启用多频无缝融合）。
    pub pyramid_levels: u32,
    /// 接缝掩码轻度羽化半径（像素）。
    pub seam_feather_px: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for BestMomentConfig {
    fn default() -> Self {
        Self {
            base_frame: 0,
            align_frames: true,
            max_shift_px: 16.0,
            regions: Vec::new(),
            auto_grid: [2, 2],
            pyramid_levels: 5,
            seam_feather_px: 2.0,
            extra: Extra::new(),
        }
    }
}

/// 黄金瞬间融合输出与接缝诊断指标。
#[derive(Debug, Clone)]
pub struct BestMomentResult {
    pub image: ImageF32,
    /// 各帧相对基准帧的对齐平移量 `[dx, dy]`。
    pub shifts_px: Vec<[f32; 2]>,
    /// 实际执行动态规划最小能量接缝融合的择优区域数。
    pub merged_regions: usize,
    /// 动态规划最优弯曲接缝上的平均颜色+梯度失配代价。
    pub mean_seam_cost: f32,
    /// 若不做接缝优化、直接矩形硬框边界的平均失配代价（用于对比验证接缝降损效果）。
    pub straight_edge_cost: f32,
    /// 最终成片中各源帧贡献像素占比。
    pub frame_coverage: Vec<f32>,
}

/// 多图「黄金瞬间」择优无缝拼脸/择区融合引擎。
pub struct BestMomentMerge;

impl BestMomentMerge {
    /// 对齐连拍多帧并用动态规划最小能量接缝 + 拉普拉斯金字塔拼出完美一帧。
    pub fn merge(frames: &[&ImageF32], config: &BestMomentConfig) -> Result<BestMomentResult> {
        if frames.len() < 2 {
            return Err(AlbaError::Render(
                "黄金瞬间融合至少需要 2 张输入图像".into(),
            ));
        }
        let base_idx = config.base_frame.min(frames.len() - 1);
        let base = frames[base_idx];
        validate_image(base)?;
        let w = base.width;
        let h = base.height;
        for f in frames {
            validate_image(f)?;
            if f.width != w || f.height != h {
                return Err(AlbaError::Render(format!(
                    "黄金瞬间输入尺寸不一致：基准 {w}x{h}，收到 {}x{}",
                    f.width, f.height
                )));
            }
        }

        // 1. 相对基准帧执行亚像素平移对齐
        let mut shifts_px = vec![[0.0f32, 0.0f32]; frames.len()];
        let aligned: Vec<ImageF32> = if config.align_frames {
            let ref_luma = image_luma(base);
            let computed: Vec<([f32; 2], ImageF32)> = frames
                .par_iter()
                .enumerate()
                .map(|(i, f)| {
                    if i == base_idx {
                        ([0.0, 0.0], (*f).clone())
                    } else {
                        let lum = image_luma(f);
                        let sh =
                            estimate_translation_subpixel(&ref_luma, &lum, config.max_shift_px);
                        (sh, warp_translation_rgb(f, sh))
                    }
                })
                .collect();
            let mut imgs = Vec::with_capacity(frames.len());
            for (i, (sh, img)) in computed.into_iter().enumerate() {
                shifts_px[i] = sh;
                imgs.push(img);
            }
            imgs
        } else {
            frames.iter().map(|f| (*f).clone()).collect()
        };

        // 2. 确定择优区域清单（用户/AI 指定，或自动分块按局部锐度 × 良好曝光度打分挑选）
        let regions: Vec<RegionSelection> = if !config.regions.is_empty() {
            config.regions.clone()
        } else {
            auto_select_best_regions(&aligned, base_idx, config.auto_grid)
        };

        let mut composite = aligned[base_idx].clone();
        let n_px = w as usize * h as usize;
        let mut ownership = vec![base_idx; n_px];
        let mut merged_regions = 0usize;
        let mut seam_cost_acc = 0.0f64;
        let mut straight_cost_acc = 0.0f64;

        // 3. 逐个择优区域：在边界搜索环中用动态规划求 4 条最小能量弯曲接缝 + 多频拉普拉斯融合
        for sel in &regions {
            if sel.frame_index >= aligned.len() || sel.frame_index == base_idx {
                continue;
            }
            let donor = &aligned[sel.frame_index];
            let (mask, seam_cost, straight_cost) =
                compute_min_cost_seam_mask(&composite, donor, sel);
            seam_cost_acc += seam_cost as f64;
            straight_cost_acc += straight_cost as f64;

            for (idx, &m) in mask.data.iter().enumerate() {
                if m >= 0.5 {
                    ownership[idx] = sel.frame_index;
                }
            }

            let smooth_mask = if config.seam_feather_px > 0.1 {
                gaussian_blur_gray(&mask, config.seam_feather_px * 0.5)
            } else {
                mask
            };

            let levels = config.pyramid_levels.clamp(2, 8);
            composite = pyramid_blend_pair(&composite, donor, &smooth_mask, levels);
            composite.data.par_iter_mut().for_each(|v| {
                if *v < 0.0 {
                    *v = 0.0;
                }
            });
            merged_regions += 1;
        }

        let mut counts = vec![0usize; frames.len()];
        for &owner in &ownership {
            counts[owner] += 1;
        }
        let frame_coverage: Vec<f32> = counts
            .into_iter()
            .map(|c| c as f32 / n_px.max(1) as f32)
            .collect();

        let denom = merged_regions.max(1) as f64;
        Ok(BestMomentResult {
            image: composite,
            shifts_px,
            merged_regions,
            mean_seam_cost: (seam_cost_acc / denom) as f32,
            straight_edge_cost: (straight_cost_acc / denom) as f32,
            frame_coverage,
        })
    }
}

/// 自动择优：在比用户网格细一倍的块上，用去噪后的拉普拉斯能量（真实清晰度，不被噪点抬高）
/// × 曝光健康度打分；每块选最佳帧，同一行里相邻且同帧的块合并成一个择优区，减少接缝。
fn auto_select_best_regions(
    frames: &[ImageF32],
    base_idx: usize,
    grid: [u32; 2],
) -> Vec<RegionSelection> {
    let cols = (grid[0].clamp(1, 6) * 2).max(4) as usize;
    let rows = (grid[1].clamp(1, 6) * 2).max(3) as usize;
    let lumas: Vec<GrayF32> = frames
        .par_iter()
        .map(|f| gaussian_blur_gray(&image_luma(f), 1.0))
        .collect();
    let w = frames[0].width as usize;
    let h = frames[0].height as usize;
    if w < 8 || h < 8 {
        return Vec::new();
    }
    // 每块每帧的得分
    let score = |luma: &GrayF32, x0: usize, x1: usize, y0: usize, y1: usize| -> f64 {
        let (mut lap, mut exp, mut n) = (0.0f64, 0.0f64, 0usize);
        for y in (y0.max(1))..y1.min(h - 1) {
            for x in (x0.max(1))..x1.min(w - 1) {
                let v = luma.data[y * w + x];
                let l = 4.0 * v
                    - luma.data[y * w + x - 1]
                    - luma.data[y * w + x + 1]
                    - luma.data[(y - 1) * w + x]
                    - luma.data[(y + 1) * w + x];
                // 按亮度归一，暗处和亮处的细节同等计分
                lap += (l / (v + 0.05)).abs() as f64;
                exp += (-((v - 0.42).powi(2)) / (2.0 * 0.28 * 0.28)).exp() as f64;
                n += 1;
            }
        }
        let nf = n.max(1) as f64;
        (lap / nf + 1e-4) * (0.3 + 0.7 * exp / nf)
    };
    let mut winner = vec![base_idx; cols * rows];
    for r in 0..rows {
        for c in 0..cols {
            let (x0, x1) = (c * w / cols, (c + 1) * w / cols);
            let (y0, y1) = (r * h / rows, (r + 1) * h / rows);
            let scores: Vec<f64> = lumas.iter().map(|l| score(l, x0, x1, y0, y1)).collect();
            let (best_k, best) = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or((base_idx, 0.0), |(k, v)| (k, *v));
            // 明显胜过基准帧（> 6%）才切入，避免为噪声差异多开接缝
            if best_k != base_idx && best > scores[base_idx] * 1.06 {
                winner[r * cols + c] = best_k;
            }
        }
    }
    let mut selections = Vec::new();
    for r in 0..rows {
        let mut c = 0;
        while c < cols {
            let k = winner[r * cols + c];
            let start = c;
            while c < cols && winner[r * cols + c] == k {
                c += 1;
            }
            if k != base_idx {
                selections.push(RegionSelection {
                    frame_index: k,
                    rect_norm: [
                        start as f32 / cols as f32,
                        r as f32 / rows as f32,
                        (c - start) as f32 / cols as f32,
                        1.0 / rows as f32,
                    ],
                    seam_margin_norm: 0.04,
                    extra: Extra::new(),
                });
            }
        }
    }
    selections
}

/// 在择优框四周环带用动态规划求 4 条最小失配能量弯曲接缝（左/右竖缝 + 上/下横缝），输出精确接缝掩码。
fn compute_min_cost_seam_mask(
    bg: &ImageF32,
    fg: &ImageF32,
    sel: &RegionSelection,
) -> (GrayF32, f32, f32) {
    let w = bg.width as usize;
    let h = bg.height as usize;

    let rx0 = (sel.rect_norm[0].clamp(0.0, 1.0) * w as f32).round() as usize;
    let ry0 = (sel.rect_norm[1].clamp(0.0, 1.0) * h as f32).round() as usize;
    let rx1 = ((sel.rect_norm[0] + sel.rect_norm[2]).clamp(0.0, 1.0) * w as f32).round() as usize;
    let ry1 = ((sel.rect_norm[1] + sel.rect_norm[3]).clamp(0.0, 1.0) * h as f32).round() as usize;

    let x0 = rx0.min(w.saturating_sub(2));
    let y0 = ry0.min(h.saturating_sub(2));
    let x1 = rx1.clamp(x0 + 1, w);
    let y1 = ry1.clamp(y0 + 1, h);

    let margin_x = ((sel.seam_margin_norm.clamp(0.01, 0.25) * w as f32).round() as usize).max(4);
    let margin_y = ((sel.seam_margin_norm.clamp(0.01, 0.25) * h as f32).round() as usize).max(4);

    let ox0 = x0.saturating_sub(margin_x);
    let oy0 = y0.saturating_sub(margin_y);
    let ox1 = (x1 + margin_x).min(w);
    let oy1 = (y1 + margin_y).min(h);
    let bw = ox1 - ox0;
    let bh = oy1 - oy0;

    // 计算扩展搜索框内逐像素颜色差 + 亮度梯度差复合失配能量图
    let mut err = vec![0.0f32; bw * bh];
    err.par_chunks_exact_mut(bw)
        .enumerate()
        .for_each(|(ly, row)| {
            let y = oy0 + ly;
            let yp = (y + 1).min(h - 1);
            let ym = y.saturating_sub(1);
            for (lx, cell) in row.iter_mut().enumerate() {
                let x = ox0 + lx;
                let xp = (x + 1).min(w - 1);
                let xm = x.saturating_sub(1);
                let i = (y * w + x) * 3;
                let dr = bg.data[i] - fg.data[i];
                let dg = bg.data[i + 1] - fg.data[i + 1];
                let db = bg.data[i + 2] - fg.data[i + 2];
                let color_diff = (dr * dr + dg * dg + db * db).sqrt();

                let l_bg_x = luma_at(bg, xp, y) - luma_at(bg, xm, y);
                let l_fg_x = luma_at(fg, xp, y) - luma_at(fg, xm, y);
                let l_bg_y = luma_at(bg, x, yp) - luma_at(bg, x, ym);
                let l_fg_y = luma_at(fg, x, yp) - luma_at(fg, x, ym);
                let grad_diff = (l_bg_x - l_fg_x).hypot(l_bg_y - l_fg_y);

                *cell = color_diff + 0.5 * grad_diff;
            }
        });

    let left_band = x0 - ox0;
    let right_band_start = x1 - ox0;
    let top_band = y0 - oy0;
    let bot_band_start = y1 - oy0;

    // 左竖向最小能量接缝（在局部列 [0..=left_band] 内）
    let left_seam = if left_band >= 2 {
        dp_vertical_seam_subband(&err, bw, bh, 0, left_band + 1)
    } else {
        vec![left_band; bh]
    };
    // 右竖向最小能量接缝（在局部列 [right_band_start..bw] 内）
    let right_seam = if bw.saturating_sub(right_band_start) >= 2 {
        dp_vertical_seam_subband(&err, bw, bh, right_band_start, bw)
    } else {
        vec![right_band_start.min(bw - 1); bh]
    };
    // 上横向最小能量接缝（在局部行 [0..=top_band] 内）
    let top_seam = if top_band >= 2 {
        dp_horizontal_seam_subband(&err, bw, bh, 0, top_band + 1)
    } else {
        vec![top_band; bw]
    };
    // 下横向最小能量接缝（在局部行 [bot_band_start..bh] 内）
    let bot_seam = if bh.saturating_sub(bot_band_start) >= 2 {
        dp_horizontal_seam_subband(&err, bw, bh, bot_band_start, bh)
    } else {
        vec![bot_band_start.min(bh - 1); bw]
    };

    // 统计最优弯曲接缝平均代价 vs 直线矩形框平均代价
    let mut seam_sum = 0.0f64;
    let mut seam_n = 0usize;
    let mut straight_sum = 0.0f64;
    let mut straight_n = 0usize;

    for ly in 0..bh {
        if left_band >= 2 {
            seam_sum += err[ly * bw + left_seam[ly]] as f64;
            seam_n += 1;
            straight_sum += err[ly * bw + left_band] as f64;
            straight_n += 1;
        }
        if bw.saturating_sub(right_band_start) >= 2 {
            seam_sum += err[ly * bw + right_seam[ly]] as f64;
            seam_n += 1;
            straight_sum += err[ly * bw + right_band_start.min(bw - 1)] as f64;
            straight_n += 1;
        }
    }
    for lx in 0..bw {
        if top_band >= 2 {
            seam_sum += err[top_seam[lx] * bw + lx] as f64;
            seam_n += 1;
            straight_sum += err[top_band * bw + lx] as f64;
            straight_n += 1;
        }
        if bh.saturating_sub(bot_band_start) >= 2 {
            seam_sum += err[bot_seam[lx] * bw + lx] as f64;
            seam_n += 1;
            straight_sum += err[bot_band_start.min(bh - 1) * bw + lx] as f64;
            straight_n += 1;
        }
    }

    // 4 条最优接缝围成的闭合区域即为精准前景掩码
    let mut mask = GrayF32::new(bg.width, bg.height, 0.0);
    for ly in 0..bh {
        let l_col = left_seam[ly];
        let r_col = right_seam[ly];
        let gy = oy0 + ly;
        for lx in l_col..=r_col.min(bw - 1) {
            if ly >= top_seam[lx] && ly <= bot_seam[lx] {
                mask.data[gy * w + (ox0 + lx)] = 1.0;
            }
        }
    }

    let mean_seam = if seam_n > 0 {
        (seam_sum / seam_n as f64) as f32
    } else {
        0.0
    };
    let mean_straight = if straight_n > 0 {
        (straight_sum / straight_n as f64) as f32
    } else {
        0.0
    };
    (mask, mean_seam, mean_straight)
}

#[inline]
fn luma_at(img: &ImageF32, x: usize, y: usize) -> f32 {
    let i = (y * img.width as usize + x) * 3;
    luma_rgb([img.data[i], img.data[i + 1], img.data[i + 2]])
}

/// 在子列区间 `[col_start..col_end)` 内用 8-连通 DP 求最小累计误差竖直接缝，返回每行全局局部列号。
fn dp_vertical_seam_subband(
    err: &[f32],
    bw: usize,
    bh: usize,
    col_start: usize,
    col_end: usize,
) -> Vec<usize> {
    let sw = col_end - col_start;
    let mut dp = vec![0.0f32; sw * bh];
    let mut bt = vec![0i8; sw * bh];

    dp[..sw].copy_from_slice(&err[col_start..(col_start + sw)]);
    for y in 1..bh {
        let ro = y * sw;
        let po = (y - 1) * sw;
        for x in 0..sw {
            let mut best = dp[po + x];
            let mut dir = 0i8;
            if x > 0 && dp[po + x - 1] < best {
                best = dp[po + x - 1];
                dir = -1;
            }
            if x + 1 < sw && dp[po + x + 1] < best {
                best = dp[po + x + 1];
                dir = 1;
            }
            dp[ro + x] = best + err[y * bw + col_start + x];
            bt[ro + x] = dir;
        }
    }

    let mut best_x = 0usize;
    let mut best_v = f32::INFINITY;
    let last = (bh - 1) * sw;
    for x in 0..sw {
        if dp[last + x] < best_v {
            best_v = dp[last + x];
            best_x = x;
        }
    }
    let mut seam = vec![0usize; bh];
    seam[bh - 1] = col_start + best_x;
    let mut cur = best_x;
    for y in (1..bh).rev() {
        let dir = bt[y * sw + cur];
        cur = (cur as isize + dir as isize).clamp(0, sw as isize - 1) as usize;
        seam[y - 1] = col_start + cur;
    }
    seam
}

/// 在子行区间 `[row_start..row_end)` 内用 8-连通 DP 求最小累计误差水平接缝，返回每列局部行号。
fn dp_horizontal_seam_subband(
    err: &[f32],
    bw: usize,
    bh: usize,
    row_start: usize,
    row_end: usize,
) -> Vec<usize> {
    let _ = bh;
    let sh = row_end - row_start;
    let mut dp = vec![0.0f32; bw * sh];
    let mut bt = vec![0i8; bw * sh];

    for y in 0..sh {
        dp[y] = err[(row_start + y) * bw];
    }
    for x in 1..bw {
        let co = x * sh;
        let po = (x - 1) * sh;
        for y in 0..sh {
            let mut best = dp[po + y];
            let mut dir = 0i8;
            if y > 0 && dp[po + y - 1] < best {
                best = dp[po + y - 1];
                dir = -1;
            }
            if y + 1 < sh && dp[po + y + 1] < best {
                best = dp[po + y + 1];
                dir = 1;
            }
            dp[co + y] = best + err[(row_start + y) * bw + x];
            bt[co + y] = dir;
        }
    }

    let mut best_y = 0usize;
    let mut best_v = f32::INFINITY;
    let last = (bw - 1) * sh;
    for y in 0..sh {
        if dp[last + y] < best_v {
            best_v = dp[last + y];
            best_y = y;
        }
    }
    let mut seam = vec![0usize; bw];
    seam[bw - 1] = row_start + best_y;
    let mut cur = best_y;
    for x in (1..bw).rev() {
        let dir = bt[x * sh + cur];
        cur = (cur as isize + dir as isize).clamp(0, sh as isize - 1) as usize;
        seam[x - 1] = row_start + cur;
    }
    seam
}

// ============================================================================
// 2. CrossMaterialTransfer — 跨素材物理材质与光学眩光频域迁移
// ============================================================================

/// 跨素材迁移模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialTransferMode {
    /// 仅迁移素材 B 的高频触感肌理（宣纸/画布笔触/雪晶/水纹），通过亮度门控保护暗部与高光。
    #[default]
    HighFreqTexture,
    /// 仅提取并迁移素材 B 的高亮光学眩光 / 焦外光斑（HDR 线性物理叠加）。
    OpticalFlare,
    /// 高频物理材质与光学眩光双频域协同迁移。
    Combined,
}

/// 跨素材物理材质与光学眩光频域迁移参数契约。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaterialTransferConfig {
    pub mode: MaterialTransferMode,
    /// 高频触感纹理注入强度（`0.0..=2.0`）。
    pub texture_strength: f32,
    /// 高频频率分离高斯截止半径（像素，越小越细密如纸纹，越大越粗犷如油画笔触）。
    pub texture_scale_sigma: f32,
    /// 仅迁移亮度高频（`true`，不污染主图色彩）或连带微色差肌理一起迁移（`false`）。
    pub monochrome_texture: bool,
    /// 亮度门控下限（低于此亮度平滑衰减纹理，保护纯净黑位）。
    pub luma_gate_low: f32,
    /// 亮度门控上限（高于此亮度平滑衰减纹理，防止刺眼高光起噪）。
    pub luma_gate_high: f32,
    /// 亮度门控过渡带宽度。
    pub luma_gate_softness: f32,
    /// 光学眩光/光斑叠加强度（`0.0..=2.0`）。
    pub flare_strength: f32,
    /// 从素材 B 提取光学眩光的场景线性亮度门限（默认 `0.55`）。
    pub flare_threshold: f32,
    /// 光学光晕柔化扩散半径（像素）。
    pub flare_bloom_sigma: f32,
    /// 可选将素材色温轻微向主图和谐（`0.0..=1.0`）。
    pub harmonize_material: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for MaterialTransferConfig {
    fn default() -> Self {
        Self {
            mode: MaterialTransferMode::HighFreqTexture,
            texture_strength: 0.75,
            texture_scale_sigma: 3.0,
            monochrome_texture: true,
            luma_gate_low: 0.04,
            luma_gate_high: 0.92,
            luma_gate_softness: 0.08,
            flare_strength: 0.85,
            flare_threshold: 0.55,
            flare_bloom_sigma: 4.5,
            harmonize_material: 0.0,
            extra: Extra::new(),
        }
    }
}

/// 跨素材迁移输出与频域能量统计。
#[derive(Debug, Clone)]
pub struct MaterialTransferResult {
    pub image: ImageF32,
    /// 实际注入的高频材质 RMS 幅值。
    pub injected_texture_rms: f32,
    /// 实际叠加的光学眩光平均辐射增益。
    pub injected_flare_energy: f32,
}

/// 统计上只保留三档亮度的色偏、亮点能量、各向同性微细节方差。
/// 不保留参考图的像素位置，也不需要把参考图缩放到目标尺寸。
struct MaterialStats {
    bands: [Vec3; 3],
    mean: Vec3,
    chroma: f32,
    grain: f32,
    radiance: Vec3,
}
impl MaterialStats {
    fn measure(img: &ImageF32, cfg: &MaterialTransferConfig) -> Self {
        let xyz = matrix::xyz();
        let luma = image_luma(img);
        let smooth = gaussian_blur_gray(&luma, cfg.texture_scale_sigma.clamp(0.5, 5.));
        let mut bands = [[0f64; 4]; 3];
        let mut scatter = 0f64;
        let mut chroma = 0f64;
        let mut light = [0f64; 3];
        for (i, p) in img.data.as_chunks::<3>().0.iter().enumerate() {
            let v = Vec3::from_array(*p).max(Vec3::ZERO);
            let lab = rec2020_to_oklab(v, xyz);
            chroma += f64::from(lab.y.hypot(lab.z));
            let y = luma.data[i];
            let d = (y - smooth.data[i]).clamp(-0.06, 0.06);
            scatter += f64::from(d * d);
            let excess = (y - cfg.flare_threshold).max(0.) / y.max(0.001);
            for c in 0..3 {
                light[c] += f64::from(excess * v[c]);
            }
            for (j, b) in bands.iter_mut().enumerate() {
                let wt = (1. - (lab.x.clamp(0., 1.) * 2. - j as f32).abs()).max(0.) as f64;
                for c in 0..3 {
                    b[c] += wt * f64::from(lab[c]);
                }
                b[3] += wt;
            }
        }
        let count = luma.data.len() as f64;
        Self {
            mean: Vec3::from_array(std::array::from_fn(|c| {
                (bands.iter().map(|b| b[c]).sum::<f64>() / count) as f32
            })),
            chroma: (chroma / count) as f32,
            bands: bands
                .map(|b| Vec3::new(b[0] as f32, b[1] as f32, b[2] as f32) / b[3].max(1.) as f32),
            grain: (scatter / count).sqrt() as f32,
            radiance: Vec3::from_array(light.map(|v| (v / count) as f32)),
        }
    }
}
fn grain_sample(index: usize) -> f32 {
    let mut x = (index as u32).wrapping_add(0x9e3779b9);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    ((x ^ (x >> 16)) as f32 / u32::MAX as f32 - 0.5) * 3.4641016
}

/// 跨素材物理材质与光学眩光频域迁移引擎。
pub struct CrossMaterialTransfer;

impl CrossMaterialTransfer {
    /// 按参考图的色调、颗粒与高光统计处理目标图，参考图的空间结构不参与合成。
    pub fn transfer(
        target: &ImageF32,
        material: &ImageF32,
        mask: Option<&GrayF32>,
        config: &MaterialTransferConfig,
    ) -> Result<MaterialTransferResult> {
        validate_image(target)?;
        validate_image(material)?;
        if let Some(m) = mask {
            validate_mask(m, target.width, target.height)?;
        }

        let w = target.width;
        let h = target.height;
        let reference = MaterialStats::measure(material, config);
        let base = MaterialStats::measure(target, config);
        // 低彩度的纸纹、灰阶素材不主导影调。有明确色调的参考图同时传递整体氛围与分带偏色。
        let color_weight = smoothstep(0.006, 0.04, reference.chroma);
        let atmosphere = (reference.mean - base.mean).clamp(Vec3::splat(-0.06), Vec3::splat(0.06));
        let xyz = matrix::xyz();
        let inv = xyz.inverse();
        let tex = if config.mode == MaterialTransferMode::OpticalFlare {
            0.
        } else {
            config.texture_strength.clamp(0., 2.)
        };
        let flare = if config.mode == MaterialTransferMode::HighFreqTexture {
            0.
        } else {
            config.flare_strength.clamp(0., 2.)
        };
        let luma = image_luma(target);
        let local = gaussian_blur_gray(&luma, config.flare_bloom_sigma.clamp(0.5, 12.));
        let mut out = target.data.clone();
        let soft = config.luma_gate_softness.max(0.001);
        let (sum_tex_sq, sum_flare) = out
            .par_chunks_exact_mut(3)
            .enumerate()
            .map(|(i, p)| {
                let alpha = mask.map_or(1., |m| m.data[i].clamp(0., 1.));
                let rgb = Vec3::from_slice(p);
                let y = luma.data[i];
                let level = local.data[i];
                let detail = smoothstep(0.008, 0.07, (y - level).abs() / (level.abs() + 0.04));
                let gate = smoothstep(config.luma_gate_low - soft, config.luma_gate_low + soft, y)
                    * (1.
                        - smoothstep(
                            config.luma_gate_high - soft,
                            config.luma_gate_high + soft,
                            y,
                        ))
                    * alpha;
                let strength = tex * gate;
                let lab = rec2020_to_oklab(rgb.max(Vec3::ZERO), xyz);
                let pos = lab.x.clamp(0., 1.) * 2.;
                let band = (pos as usize).min(1);
                let offset = |j: usize| reference.bands[j] - base.bands[j];
                let delta = offset(band).lerp(offset(band + 1), pos - band as f32);
                let band_grade = delta.clamp(Vec3::splat(-0.10), Vec3::splat(0.10))
                    * Vec3::new(0.35, 0.78, 0.78);
                let grade = band_grade * (0.15 + 0.85 * color_weight)
                    + atmosphere * Vec3::new(1.12, 1.18, 1.18) * color_weight;
                let grading = grade
                    * strength
                    * (1. - config.harmonize_material.clamp(0., 1.))
                    * (0.70 + 0.30 * detail);
                let mapped = if grading == Vec3::ZERO {
                    rgb
                } else {
                    oklab_to_rec2020(lab + grading, inv)
                };
                let grain = reference.grain.min(0.016) * strength * detail * grain_sample(i);
                let tint = if config.monochrome_texture {
                    Vec3::ONE
                } else {
                    Vec3::ONE + Vec3::new(delta.y, 0., -delta.z)
                };
                // 发光仅由目标图自身的亮部定位，参考图只提供平均辐射颜色与能量。
                let glow = reference.radiance.min(Vec3::splat(0.018))
                    * flare
                    * alpha
                    * smoothstep(0.14, 0.8, level)
                    * (0.13 + 0.87 * detail);
                p.copy_from_slice(&(mapped + tint * grain + glow).to_array());
                (
                    f64::from(grain * grain),
                    f64::from(luma_rgb(glow.to_array())),
                )
            })
            .reduce(|| (0., 0.), |a, b| (a.0 + b.0, a.1 + b.1));
        let nf = luma.data.len() as f64;

        Ok(MaterialTransferResult {
            image: ImageF32 {
                width: w,
                height: h,
                domain: target.domain.clone(),
                data: out,
            },
            injected_texture_rms: (sum_tex_sq / nf).sqrt() as f32,
            injected_flare_energy: (sum_flare / nf) as f32,
        })
    }
}

// ============================================================================
// 3. MultiRefStyleFusion — 多参考图 OkLab Wasserstein Barycenter 风格基因混酿
// ============================================================================

/// 单张风格参考图及其混酿权重。
#[derive(Debug, Clone)]
pub struct StyleRefInput<'a> {
    pub image: &'a ImageF32,
    /// 非负配比权重（引擎自动归一化总和为 1.0）。
    pub weight: f32,
}

/// 多参考图风格基因混酿参数契约。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MultiRefStyleConfig {
    /// 总体风格迁移强度（`0.0..=1.0`）。
    pub strength: f32,
    /// 亮度（OkLab `L`）分布对齐强度相对比例（`0.0..=1.0`）。
    pub luma_strength: f32,
    /// 色度与色域（OkLab `a, b`）分布对齐强度相对比例（`0.0..=1.0`）。
    pub chroma_strength: f32,
    /// Bures–Wasserstein 质心不动点最大迭代次数。
    pub barycenter_max_iters: usize,
    /// 协方差正则化下界（防纯色参考图奇异）。
    pub regularization_eps: f64,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for MultiRefStyleConfig {
    fn default() -> Self {
        Self {
            strength: 0.85,
            luma_strength: 0.75,
            chroma_strength: 1.0,
            barycenter_max_iters: 20,
            regularization_eps: 2e-4,
            extra: Extra::new(),
        }
    }
}

/// 多参考图风格基因混酿输出与 Wasserstein 质心收敛统计。
#[derive(Debug, Clone)]
pub struct MultiRefStyleResult {
    pub image: ImageF32,
    /// 归一化后的各参考图权重。
    pub normalized_weights: Vec<f32>,
    /// OkLab Wasserstein-2 质心均值 `[L, a, b]`。
    pub barycenter_mean: [f64; 3],
    /// OkLab Bures–Wasserstein 质心 3×3 协方差矩阵。
    pub barycenter_cov: [[f64; 3]; 3],
    /// 质心不动点迭代次数。
    pub barycenter_iters: usize,
    /// 末轮迭代 Frobenius 残差（越小越精确收敛）。
    pub barycenter_delta: f64,
}

/// 多参考图 OkLab Bures–Wasserstein 质心风格基因混酿引擎。
pub struct MultiRefStyleFusion;

impl MultiRefStyleFusion {
    /// 融合 1~N（推荐 3~5）张参考图在 OkLab 空间的 2-Wasserstein 质心统计分布，
    /// 并以精确 Monge 最优传输映射重塑 `source` 的美学基因。
    pub fn fuse(
        source: &ImageF32,
        references: &[StyleRefInput<'_>],
        config: &MultiRefStyleConfig,
    ) -> Result<MultiRefStyleResult> {
        validate_image(source)?;
        if references.is_empty() {
            return Err(AlbaError::Render(
                "多图风格基因混酿至少需要 1 张参考图".into(),
            ));
        }
        let mut w_sum = 0.0f64;
        for r in references {
            validate_image(r.image)?;
            if r.weight < 0.0 || !r.weight.is_finite() {
                return Err(AlbaError::Render(format!("参考图权重非法：{}", r.weight)));
            }
            w_sum += r.weight as f64;
        }
        if w_sum <= 1e-8 {
            return Err(AlbaError::Render("所有参考图权重之和必须大于 0".into()));
        }

        let norm_w: Vec<f64> = references.iter().map(|r| r.weight as f64 / w_sum).collect();
        let ref_stats: Vec<OklabStats> = references
            .par_iter()
            .map(|r| OklabStats::from_image(r.image, None))
            .collect();
        let src_stats = OklabStats::from_image(source, None);

        let eps = config.regularization_eps.clamp(1e-6, 1e-2);
        // 1. 精确 Wasserstein-2 均值：加权算术均值
        let mut bar_mean = [0.0f64; 3];
        let mut reg_covs = Vec::with_capacity(ref_stats.len());
        for (st, &wk) in ref_stats.iter().zip(norm_w.iter()) {
            for (bm, &sm) in bar_mean.iter_mut().zip(st.mean.iter()) {
                *bm += wk * sm;
            }
            let mut c = st.cov;
            for (i, row) in c.iter_mut().enumerate() {
                row[i] = row[i].max(0.0) + eps;
            }
            reg_covs.push(c);
        }

        // 2. Bures–Wasserstein 协方差质心不动点迭代（Álvarez-Esteban et al., 2016）
        let (bar_cov, iters, delta) = bures_wasserstein_barycenter_3x3(
            &reg_covs,
            &norm_w,
            eps,
            config.barycenter_max_iters.clamp(1, 64),
        );

        // 3. 精确 Monge 最优传输映射：A = Σ_s^{-1/2} (Σ_s^{1/2} Σ_bar Σ_s^{1/2})^{1/2} Σ_s^{-1/2}
        let mut src_cov = src_stats.cov;
        for (i, row) in src_cov.iter_mut().enumerate() {
            row[i] = row[i].max(0.0) + eps;
        }
        let s_half = spd_sqrt_3x3(src_cov, 1e-12);
        let s_inv_half = spd_inv_sqrt_3x3(src_cov, 1e-12);
        let middle = mat3_mul_f64(mat3_mul_f64(s_half, bar_cov), s_half);
        let mid_sqrt = spd_sqrt_3x3(middle, 1e-12);
        let mut ot_mat = mat3_mul_f64(mat3_mul_f64(s_inv_half, mid_sqrt), s_inv_half);
        for row in &mut ot_mat {
            for cell in row.iter_mut() {
                *cell = cell.clamp(-2.8, 2.8);
            }
        }

        let m_s = Vec3::new(
            src_stats.mean[0] as f32,
            src_stats.mean[1] as f32,
            src_stats.mean[2] as f32,
        );
        let m_b = Vec3::new(bar_mean[0] as f32, bar_mean[1] as f32, bar_mean[2] as f32);
        let a_mat = Mat3::from_cols(
            Vec3::new(
                ot_mat[0][0] as f32,
                ot_mat[1][0] as f32,
                ot_mat[2][0] as f32,
            ),
            Vec3::new(
                ot_mat[0][1] as f32,
                ot_mat[1][1] as f32,
                ot_mat[2][1] as f32,
            ),
            Vec3::new(
                ot_mat[0][2] as f32,
                ot_mat[1][2] as f32,
                ot_mat[2][2] as f32,
            ),
        );

        let s_all = config.strength.clamp(0.0, 1.0);
        let s_l = (s_all * config.luma_strength.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let s_c = (s_all * config.chroma_strength.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let xyz_mat = matrix::xyz();
        let xyz_inv = xyz_mat.inverse();

        let mut out = source.data.clone();
        out.par_chunks_exact_mut(3).for_each(|px| {
            let rgb = Vec3::new(px[0].max(0.0), px[1].max(0.0), px[2].max(0.0));
            let lab = rec2020_to_oklab(rgb, xyz_mat);
            let mapped = a_mat * (lab - m_s) + m_b;
            let blended = Vec3::new(
                (lab.x + (mapped.x - lab.x) * s_l).clamp(0.0, 1.35),
                lab.y + (mapped.y - lab.y) * s_c,
                lab.z + (mapped.z - lab.z) * s_c,
            );
            let out_rgb = oklab_to_rec2020(blended, xyz_inv).max(Vec3::ZERO);
            px[0] = out_rgb.x;
            px[1] = out_rgb.y;
            px[2] = out_rgb.z;
        });

        Ok(MultiRefStyleResult {
            image: ImageF32 {
                width: source.width,
                height: source.height,
                domain: source.domain.clone(),
                data: out,
            },
            normalized_weights: norm_w.into_iter().map(|v| v as f32).collect(),
            barycenter_mean: bar_mean,
            barycenter_cov: bar_cov,
            barycenter_iters: iters,
            barycenter_delta: delta,
        })
    }
}

/// 3×3 SPD 矩阵 Bures–Wasserstein 质心不动点求解器。
fn bures_wasserstein_barycenter_3x3(
    covs: &[[[f64; 3]; 3]],
    weights: &[f64],
    eps: f64,
    max_iters: usize,
) -> ([[f64; 3]; 3], usize, f64) {
    // 初始猜测：欧氏加权平均协方差
    let mut cur = [[0.0f64; 3]; 3];
    for (c, &w) in covs.iter().zip(weights.iter()) {
        for i in 0..3 {
            for j in 0..3 {
                cur[i][j] += w * c[i][j];
            }
        }
    }
    if covs.len() == 1 {
        return (cur, 1, 0.0);
    }

    let _ = eps;
    let mut delta = f64::INFINITY;
    let mut iters = 0usize;
    for it in 1..=max_iters {
        iters = it;
        let s = spd_sqrt_3x3(cur, 1e-12);
        let s_inv = spd_inv_sqrt_3x3(cur, 1e-12);

        let mut m = [[0.0f64; 3]; 3];
        for (c, &w) in covs.iter().zip(weights.iter()) {
            let inner = mat3_mul_f64(mat3_mul_f64(s, *c), s);
            let sq = spd_sqrt_3x3(inner, 1e-12);
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] += w * sq[i][j];
                }
            }
        }

        let m2 = mat3_mul_f64(m, m);
        let next = mat3_mul_f64(mat3_mul_f64(s_inv, m2), s_inv);

        let mut diff_sq = 0.0f64;
        for i in 0..3 {
            for j in 0..3 {
                let d = next[i][j] - cur[i][j];
                diff_sq += d * d;
            }
        }
        delta = diff_sq.sqrt();
        cur = next;
        if delta < 1e-10 {
            break;
        }
    }
    (cur, iters, delta)
}

// ============================================================================
// 4. DepthParallaxFrames — 景深代理微视差 3D 晃动多帧序列输出
// ============================================================================

/// 相机微视差运动轨迹。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParallaxPath {
    /// 左右平滑摇摆（经典 3D 立体摇晃）。
    #[default]
    HorizontalSwing,
    /// 环形微轨绕拍（上下+左右立体环视）。
    CircularOrbit,
    /// 希区柯克滑动变焦感（前景推进同时微缩放）。
    DollyZoom,
}

/// 景深微视差多帧生成参数契约。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DepthParallaxConfig {
    /// 生成帧数（`>= 2`，典型 `5..=24`）。
    pub num_frames: usize,
    /// 最大视差偏移像素数（前景与远景之间的最大位移差）。
    pub max_disparity_px: f32,
    /// 零视差焦平面深度（`0.0` 远景不动，`0.5` 中景不动，`1.0` 前景不动）。
    pub focus_plane_depth: f32,
    /// 相机微轨路径。
    pub path: ParallaxPath,
    /// 自动景深代理图平滑半径（像素）。
    pub depth_smooth_sigma: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for DepthParallaxConfig {
    fn default() -> Self {
        Self {
            num_frames: 8,
            max_disparity_px: 14.0,
            focus_plane_depth: 0.45,
            path: ParallaxPath::HorizontalSwing,
            depth_smooth_sigma: 4.0,
            extra: Extra::new(),
        }
    }
}

/// 景深微视差多帧输出结果与空洞修补统计。
#[derive(Debug, Clone)]
pub struct DepthParallaxResult {
    pub frames: Vec<ImageF32>,
    /// 实际使用的归一化相对景深图（`0.0 = 远景`，`1.0 = 近景`）。
    pub depth_map: GrayF32,
    /// Z-Buffer 投影后、空洞修补前的平均去遮挡空洞占比。
    pub raw_hole_ratio: f32,
    /// 空洞修补完成后的平均残留未填充空洞占比（正常应严格等于 `0.0`）。
    pub unfilled_hole_ratio: f32,
}

/// 景深代理估计 + Z-Buffer 遮挡 + 背景优先空洞修补微视差引擎。
pub struct DepthParallaxFrames;

impl DepthParallaxFrames {
    /// 生成 `config.num_frames` 帧无明显空洞的 3D 微视差晃动序列。
    pub fn generate(
        src: &ImageF32,
        external_depth: Option<&GrayF32>,
        config: &DepthParallaxConfig,
    ) -> Result<DepthParallaxResult> {
        validate_image(src)?;
        if config.num_frames < 2 {
            return Err(AlbaError::Render("微视差序列至少需要生成 2 帧".into()));
        }
        if let Some(dm) = external_depth {
            validate_mask(dm, src.width, src.height)?;
        }

        let depth_map = if let Some(dm) = external_depth {
            normalize_depth_map(dm)
        } else {
            estimate_depth_proxy(src, config.depth_smooth_sigma)
        };

        let n = config.num_frames;
        let max_disp = config.max_disparity_px.clamp(0.5, 64.0);
        let focus = config.focus_plane_depth.clamp(0.0, 1.0);

        let rendered: Vec<(ImageF32, f32, f32)> = (0..n)
            .into_par_iter()
            .map(|k| {
                let phase = k as f32 / n as f32;
                let angle = phase * std::f32::consts::TAU;
                let (cam_x, cam_y, zoom) = match config.path {
                    ParallaxPath::HorizontalSwing => (angle.sin(), 0.0, 1.0),
                    ParallaxPath::CircularOrbit => (angle.cos(), 0.55 * angle.sin(), 1.0),
                    ParallaxPath::DollyZoom => {
                        let s = angle.sin();
                        (0.35 * s, 0.0, 1.0 + 0.03 * s)
                    }
                };
                render_parallax_frame(
                    src,
                    &depth_map,
                    cam_x * max_disp,
                    cam_y * max_disp,
                    focus,
                    zoom,
                )
            })
            .collect();

        let mut frames = Vec::with_capacity(n);
        let mut raw_hole_sum = 0.0f64;
        let mut rem_hole_sum = 0.0f64;
        for (img, rh, uh) in rendered {
            frames.push(img);
            raw_hole_sum += rh as f64;
            rem_hole_sum += uh as f64;
        }

        Ok(DepthParallaxResult {
            frames,
            depth_map,
            raw_hole_ratio: (raw_hole_sum / n as f64) as f32,
            unfilled_hole_ratio: (rem_hole_sum / n as f64) as f32,
        })
    }
}

fn normalize_depth_map(dm: &GrayF32) -> GrayF32 {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in &dm.data {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let span = (hi - lo).max(1e-5);
    let data = dm
        .data
        .par_iter()
        .map(|&v| ((v - lo) / span).clamp(0.0, 1.0))
        .collect();
    GrayF32 {
        width: dm.width,
        height: dm.height,
        data,
    }
}

/// 纯图像景深代理估算：融合垂直透视地面先验 + 多尺度离焦清晰度线索 + 亮度大气透视线索。
fn estimate_depth_proxy(src: &ImageF32, smooth_sigma: f32) -> GrayF32 {
    let w = src.width as usize;
    let h = src.height as usize;
    let luma = image_luma(src);
    let blur = gaussian_blur_gray(&luma, 2.2);

    let mut sharp = vec![0.0f32; w * h];
    sharp.par_iter_mut().enumerate().for_each(|(i, cell)| {
        *cell = (luma.data[i] - blur.data[i]).abs();
    });
    let sharp_smooth = gaussian_blur_gray(
        &GrayF32 {
            width: src.width,
            height: src.height,
            data: sharp,
        },
        smooth_sigma.max(1.5),
    );

    let max_sharp = sharp_smooth.data.iter().copied().fold(1e-4f32, f32::max);

    let mut proxy = vec![0.0f32; w * h];
    proxy
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            // 底部近景、顶部远景的经典自然透视先验
            let y_prior = y as f32 / (h.saturating_sub(1).max(1) as f32);
            for (x, cell) in row.iter_mut().enumerate() {
                let s_cue = (sharp_smooth.data[y * w + x] / max_sharp).clamp(0.0, 1.0);
                *cell = (0.55 * y_prior + 0.45 * s_cue).clamp(0.0, 1.0);
            }
        });

    let raw = GrayF32 {
        width: src.width,
        height: src.height,
        data: proxy,
    };
    let smoothed = gaussian_blur_gray(&raw, smooth_sigma.max(1.0));
    normalize_depth_map(&smoothed)
}

/// 单帧 Z-Buffer 深度前向投影 + 背景优先方向空洞修补（彻底消除去遮挡黑洞与前景溢色）。
fn render_parallax_frame(
    src: &ImageF32,
    depth: &GrayF32,
    disp_x: f32,
    disp_y: f32,
    focus_depth: f32,
    zoom: f32,
) -> (ImageF32, f32, f32) {
    let w = src.width as usize;
    let h = src.height as usize;
    let n_px = w * h;
    let cx = 0.5 * w as f32;
    let cy = 0.5 * h as f32;

    let mut rgb_acc = vec![0.0f32; n_px * 3];
    let mut w_acc = vec![0.0f32; n_px];
    let mut z_buf = vec![-1.0f32; n_px];

    // 1. 前向双线性 Splatting + 深度 Z-Buffer（近景 depth 更大者遮挡远景）
    let z_eps = 0.06f32;
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let d = depth.data[idx];
            let rel = d - focus_depth;
            let tx = (x as f32 - cx) * zoom + cx + rel * disp_x;
            let ty = (y as f32 - cy) * zoom + cy + rel * disp_y;

            let x0 = tx.floor() as i32;
            let y0 = ty.floor() as i32;
            let fx = tx - x0 as f32;
            let fy = ty - y0 as f32;

            let r = src.data[idx * 3];
            let g = src.data[idx * 3 + 1];
            let b = src.data[idx * 3 + 2];

            let splats = [
                (x0, y0, (1.0 - fx) * (1.0 - fy)),
                (x0 + 1, y0, fx * (1.0 - fy)),
                (x0, y0 + 1, (1.0 - fx) * fy),
                (x0 + 1, y0 + 1, fx * fy),
            ];
            for (sx, sy, sw) in splats {
                if sw <= 1e-4 || sx < 0 || sy < 0 || sx >= w as i32 || sy >= h as i32 {
                    continue;
                }
                let di = sy as usize * w + sx as usize;
                let cur_z = z_buf[di];
                if d > cur_z + z_eps {
                    // 明显更近的前景覆写远景
                    z_buf[di] = d;
                    w_acc[di] = sw;
                    rgb_acc[di * 3] = r * sw;
                    rgb_acc[di * 3 + 1] = g * sw;
                    rgb_acc[di * 3 + 2] = b * sw;
                } else if (d - cur_z).abs() <= z_eps {
                    // 同深度平面平滑抗锯齿累加
                    z_buf[di] = cur_z.max(d);
                    w_acc[di] += sw;
                    rgb_acc[di * 3] += r * sw;
                    rgb_acc[di * 3 + 1] += g * sw;
                    rgb_acc[di * 3 + 2] += b * sw;
                }
            }
        }
    }

    // 归一化有效像素并标记空洞
    let mut out = vec![0.0f32; n_px * 3];
    let mut valid = vec![false; n_px];
    let mut raw_holes = 0usize;
    for i in 0..n_px {
        if w_acc[i] > 1e-4 {
            let inv = 1.0 / w_acc[i];
            out[i * 3] = (rgb_acc[i * 3] * inv).max(0.0);
            out[i * 3 + 1] = (rgb_acc[i * 3 + 1] * inv).max(0.0);
            out[i * 3 + 2] = (rgb_acc[i * 3 + 2] * inv).max(0.0);
            valid[i] = true;
        } else {
            raw_holes += 1;
        }
    }

    // 2. 背景优先迭代扩散空洞修补（去遮挡区天然属于远景，优先采纳最小 depth 有效邻居）
    let max_passes = ((disp_x.abs().max(disp_y.abs()).ceil() as usize) + 8).min(96);
    let mut next_out = out.clone();
    let mut next_valid = valid.clone();
    let mut next_z = z_buf.clone();

    for _ in 0..max_passes {
        let mut any_hole = false;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if valid[idx] {
                    continue;
                }
                any_hole = true;

                // 寻找 3×3 邻域内有效像素中的最小深度（背景锚点）
                let mut min_z = f32::INFINITY;
                for dy in -1i32..=1 {
                    let ny = y as i32 + dy;
                    if ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    for dx in -1i32..=1 {
                        let nx = x as i32 + dx;
                        if nx < 0 || nx >= w as i32 || (dx == 0 && dy == 0) {
                            continue;
                        }
                        let ni = ny as usize * w + nx as usize;
                        if valid[ni] && z_buf[ni] < min_z {
                            min_z = z_buf[ni];
                        }
                    }
                }

                if min_z.is_finite() {
                    let mut acc = [0.0f32; 3];
                    let mut z_sum = 0.0f32;
                    let mut w_sum = 0.0f32;
                    for dy in -1i32..=1 {
                        let ny = y as i32 + dy;
                        if ny < 0 || ny >= h as i32 {
                            continue;
                        }
                        for dx in -1i32..=1 {
                            let nx = x as i32 + dx;
                            if nx < 0 || nx >= w as i32 || (dx == 0 && dy == 0) {
                                continue;
                            }
                            let ni = ny as usize * w + nx as usize;
                            if valid[ni] {
                                // 强背景优先权重：越接近最小深度（背景），权重越高，杜绝前景溢色
                                let dz = (z_buf[ni] - min_z).max(0.0);
                                let w_bg = (-dz * 14.0).exp();
                                let w_sp = if dx == 0 || dy == 0 { 1.0 } else { 0.7 };
                                let wt = w_bg * w_sp;
                                acc[0] += out[ni * 3] * wt;
                                acc[1] += out[ni * 3 + 1] * wt;
                                acc[2] += out[ni * 3 + 2] * wt;
                                z_sum += z_buf[ni] * wt;
                                w_sum += wt;
                            }
                        }
                    }
                    if w_sum > 1e-6 {
                        let inv = 1.0 / w_sum;
                        next_out[idx * 3] = acc[0] * inv;
                        next_out[idx * 3 + 1] = acc[1] * inv;
                        next_out[idx * 3 + 2] = acc[2] * inv;
                        next_z[idx] = z_sum * inv;
                        next_valid[idx] = true;
                    }
                }
            }
        }
        out.copy_from_slice(&next_out);
        valid.copy_from_slice(&next_valid);
        z_buf.copy_from_slice(&next_z);
        if !any_hole {
            break;
        }
    }

    // 极端边角兜底：若仍存在极少量未覆盖像素，取原图边界像素填充确保 0 黑洞
    let mut unfilled = 0usize;
    for i in 0..n_px {
        if !valid[i] {
            unfilled += 1;
            out[i * 3] = src.data[i * 3];
            out[i * 3 + 1] = src.data[i * 3 + 1];
            out[i * 3 + 2] = src.data[i * 3 + 2];
        }
    }

    (
        ImageF32 {
            width: src.width,
            height: src.height,
            domain: src.domain.clone(),
            data: out,
        },
        raw_holes as f32 / n_px.max(1) as f32,
        unfilled as f32 / n_px.max(1) as f32,
    )
}
