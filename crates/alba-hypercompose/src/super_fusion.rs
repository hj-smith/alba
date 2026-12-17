//! 模块 1：生成式低清图 × 45–100 MP 原片高频光学肌理锚定超融（`GenerativeSuperFusion`）。
//!
//! 解决生成式 AI 分辨率有限（512–1536 px）且存在 1–8 px 几何微漂移的痛点：
//! 1. 粗到细 ZNCC 块匹配与局部光流场，把生成图无失真回正到高分辨率原片网格；
//! 2. 匹配光学尺度后的局部归一化互相关（NCC）结构置信图，自动区分「保留结构区」与「彻底重绘区」；
//! 3. 拉普拉斯多尺度频率分解：低/中频光照、色彩与宏观创意取自生成图，高频光学肌理按结构置信度从原片无痕移植。

use alba_model::{Extra, ImageF32, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ops::{
    GrayF32, OklabStats, build_gaussian_pyramid_gray, build_laplacian_pyramid_rgb,
    collapse_laplacian_pyramid_rgb, estimate_translation_subpixel, gaussian_blur_gray,
    harmonize_image_oklab, image_luma, resize_bicubic_rgb, resize_bilinear_gray,
    sample_bicubic_rgb, smoothstep, validate_image, validate_mask,
};

/// 生成式超融参数契约。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SuperFusionConfig {
    /// 生成图相对高分原片的最大几何微位移搜索半径（以高分原片像素计）。
    pub align_max_shift_px: f32,
    /// 高频光学细节从原片移植的强度（`0.0..=1.0`）。
    pub detail_transplant_strength: f32,
    /// 局部 NCC 结构置信门限（低于此值视为彻底重绘区域，如新极光/火烧云）。
    pub structure_gate: f32,
    /// 置信门限附近的平滑过渡带宽度。
    pub structure_softness: f32,
    /// Oklab 色彩和谐度（`0.0..=1.0`）：将生成图色彩统计向原片靠拢的比例。
    pub color_harmony: f32,
    /// 拉普拉斯多尺度分解层数。
    pub pyramid_levels: u32,
    /// 局部光流块匹配网格单元尺寸（在工作对齐尺度下的像素数）。
    pub flow_tile_size: u32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for SuperFusionConfig {
    fn default() -> Self {
        Self {
            align_max_shift_px: 8.0,
            detail_transplant_strength: 0.95,
            structure_gate: 0.45,
            structure_softness: 0.25,
            color_harmony: 0.25,
            pyramid_levels: 5,
            flow_tile_size: 24,
            extra: Extra::new(),
        }
    }
}

/// 生成式超融执行结果与诊断指标。
#[derive(Debug, Clone)]
pub struct SuperFusionResult {
    pub image: ImageF32,
    /// 全局平均微位移回正量 `[dx, dy]`（高分原片像素）。
    pub mean_shift_px: [f32; 2],
    /// 最大局部流场回正幅度（高分原片像素）。
    pub max_shift_px: f32,
    /// 全图平均结构置信度（`0.0..=1.0`）。
    pub mean_structure_confidence: f32,
    /// 高置信度（`conf >= 0.5`）区域占比。
    pub high_confidence_ratio: f32,
    /// 传入顺序是否被自动纠正（第二张反而更清晰时，以它为空间尺寸基准）。
    pub inputs_swapped: bool,
}

/// 生成式低清图 × 高清原片高频锚定超融引擎。
pub struct GenerativeSuperFusion;

impl GenerativeSuperFusion {
    /// 执行生成式高频锚定超融。
    pub fn fuse(
        highres_raw: &ImageF32,
        gen_lowres: &ImageF32,
        mask: Option<&GrayF32>,
        config: &SuperFusionConfig,
    ) -> Result<SuperFusionResult> {
        validate_image(highres_raw)?;
        validate_image(gen_lowres)?;
        // 不论传参先后，始终以像素更多的那张为高清空间基准
        let inputs_swapped = (gen_lowres.width as u64 * gen_lowres.height as u64)
            > (highres_raw.width as u64 * highres_raw.height as u64);
        let (highres_raw, gen_lowres) = if inputs_swapped {
            (gen_lowres, highres_raw)
        } else {
            (highres_raw, gen_lowres)
        };
        if let Some(m) = mask {
            validate_mask(m, highres_raw.width, highres_raw.height)?;
        }

        let hi_w = highres_raw.width;
        let hi_h = highres_raw.height;

        // 1. 将低清生成图用 Catmull-Rom 双三次插值升采样至原片全尺寸
        let gen_up = resize_bicubic_rgb(gen_lowres, hi_w, hi_h);

        // 2. 粗到细全局 + 局部 ZNCC 光流场对齐，把生成图无失真回正到高分原片坐标网格
        let (gen_aligned, mean_shift_px, max_shift_px) =
            align_generative_to_raw(highres_raw, &gen_up, config);

        // 3. 可选 Oklab 色彩和谐对齐
        let gen_harmonized = if config.color_harmony > 1e-4 {
            let raw_stats = OklabStats::from_image(highres_raw, mask);
            let gen_stats = OklabStats::from_image(&gen_aligned, mask);
            harmonize_image_oklab(&gen_aligned, &gen_stats, &raw_stats, config.color_harmony)
        } else {
            gen_aligned
        };

        // 4. 计算匹配光学尺度后的局部 NCC 结构置信图
        let scale_ratio = (hi_w as f32 / gen_lowres.width as f32)
            .max(hi_h as f32 / gen_lowres.height as f32)
            .max(1.0);
        let confidence =
            compute_structure_confidence(highres_raw, &gen_harmonized, scale_ratio, config);

        let (conf_sum, high_count) = confidence
            .data
            .par_iter()
            .fold(
                || (0.0f64, 0usize),
                |(s, hc), &c| (s + c as f64, hc + usize::from(c >= 0.5)),
            )
            .reduce(|| (0.0, 0), |(s1, h1), (s2, h2)| (s1 + s2, h1 + h2));
        let n_px = confidence.data.len().max(1) as f64;
        let mean_structure_confidence = (conf_sum / n_px) as f32;
        let high_confidence_ratio = (high_count as f64 / n_px) as f32;

        // 5. 拉普拉斯多尺度频率分解与高频光学肌理无痕移植
        let levels = config.pyramid_levels.clamp(2, 8);
        let lap_raw = build_laplacian_pyramid_rgb(highres_raw, levels);
        let lap_gen = build_laplacian_pyramid_rgb(&gen_harmonized, levels);
        let conf_pyr = build_gaussian_pyramid_gray(&confidence, lap_raw.len() as u32);
        let n_lvl = lap_raw.len();

        // 根据分辨率倍率确定需要移植的高频层数（至少 2 层，且始终保留最粗低频底座给生成图）
        let detail_levels = ((scale_ratio.log2().ceil() as usize) + 1)
            .max(2)
            .min(n_lvl - 1);
        let transplant_strength = config.detail_transplant_strength.clamp(0.0, 1.0);

        // 计算粗尺度局部亮度增益比，确保生成图提亮/压暗时移植的高频对比度物理自然、无光晕
        let base_raw_luma = image_luma(&lap_raw[n_lvl - 1]);
        let base_gen_luma = image_luma(&lap_gen[n_lvl - 1]);
        let gain_base = GrayF32 {
            width: base_raw_luma.width,
            height: base_raw_luma.height,
            data: base_raw_luma
                .data
                .iter()
                .zip(base_gen_luma.data.iter())
                .map(|(&rl, &gl)| ((gl + 0.03) / (rl + 0.03)).clamp(0.65, 1.65))
                .collect(),
        };

        let mut lap_out = Vec::with_capacity(n_lvl);
        for lvl in 0..n_lvl {
            if lvl < detail_levels && transplant_strength > 1e-5 {
                let band_w = if lvl + 1 == detail_levels && detail_levels > 1 {
                    0.65
                } else {
                    1.0
                };
                let r_band = &lap_raw[lvl];
                let g_band = &lap_gen[lvl];
                let c_band = &conf_pyr[lvl];
                let gain_lvl = resize_bilinear_gray(&gain_base, r_band.width, r_band.height);

                let mut merged = vec![0.0f32; r_band.data.len()];
                merged
                    .par_chunks_exact_mut(3)
                    .enumerate()
                    .for_each(|(idx, dst)| {
                        let w = (c_band.data[idx] * transplant_strength * band_w).clamp(0.0, 1.0);
                        let gain = gain_lvl.data[idx];
                        let base = idx * 3;
                        for (c, out_c) in dst.iter_mut().enumerate().take(3) {
                            let raw_hf = r_band.data[base + c] * gain;
                            let gen_hf = g_band.data[base + c];
                            *out_c = gen_hf * (1.0 - w) + raw_hf * w;
                        }
                    });
                lap_out.push(ImageF32 {
                    width: r_band.width,
                    height: r_band.height,
                    domain: highres_raw.domain.clone(),
                    data: merged,
                });
            } else {
                // 中/低频与宏观光照色彩完全取自生成图
                lap_out.push(lap_gen[lvl].clone());
            }
        }

        let mut fused = collapse_laplacian_pyramid_rgb(&lap_out);
        fused.data.par_iter_mut().for_each(|v| {
            if *v < 0.0 {
                *v = 0.0;
            }
        });

        // 6. 若提供外部软蒙版，按蒙版在原片与超融成片间平滑融合
        if let Some(m) = mask {
            fused
                .data
                .par_chunks_exact_mut(3)
                .zip(highres_raw.data.par_chunks_exact(3))
                .zip(m.data.par_iter())
                .for_each(|((dst, raw_px), &mv)| {
                    let a = mv.clamp(0.0, 1.0);
                    let inv = 1.0 - a;
                    dst[0] = raw_px[0] * inv + dst[0] * a;
                    dst[1] = raw_px[1] * inv + dst[1] * a;
                    dst[2] = raw_px[2] * inv + dst[2] * a;
                });
        }

        Ok(SuperFusionResult {
            image: fused,
            mean_shift_px,
            max_shift_px,
            mean_structure_confidence,
            high_confidence_ratio,
            inputs_swapped,
        })
    }
}

/// 粗到细全局 + 局部 ZNCC 块匹配光流回正。
fn align_generative_to_raw(
    raw: &ImageF32,
    gen_up: &ImageF32,
    config: &SuperFusionConfig,
) -> (ImageF32, [f32; 2], f32) {
    let max_shift_hi = config.align_max_shift_px.max(0.0);
    if max_shift_hi < 0.05 {
        return (gen_up.clone(), [0.0, 0.0], 0.0);
    }

    let hi_w = raw.width;
    let hi_h = raw.height;
    let max_work_dim = 512u32;
    let work_scale = (hi_w.max(hi_h) as f32 / max_work_dim as f32).max(1.0);
    let work_w = ((hi_w as f32 / work_scale).round() as u32).max(16);
    let work_h = ((hi_h as f32 / work_scale).round() as u32).max(16);

    let raw_luma_hi = image_luma(raw);
    let gen_luma_hi = image_luma(gen_up);
    let raw_w_img = resize_bilinear_gray(&raw_luma_hi, work_w, work_h);
    let gen_w_img = resize_bilinear_gray(&gen_luma_hi, work_w, work_h);

    // 1. 全局亚像素粗对齐（对微漂移先消去大头）
    let max_shift_work = (max_shift_hi / work_scale).max(1.0);
    let global_work = estimate_translation_subpixel(&raw_w_img, &gen_w_img, max_shift_work);

    // 2. 分块 ZNCC 局部微位移细化（捕捉非刚性微漂移，对光照变化完全不变）
    let tile = config.flow_tile_size.clamp(12, 64) as usize;
    let grid_w = (work_w as usize).div_ceil(tile).max(1);
    let grid_h = (work_h as usize).div_ceil(tile).max(1);
    let local_r = (max_shift_work.ceil() as i32).clamp(1, 6);
    let base_gx = global_work[0].round() as i32;
    let base_gy = global_work[1].round() as i32;

    let mut flow_x = vec![global_work[0]; grid_w * grid_h];
    let mut flow_y = vec![global_work[1]; grid_w * grid_h];
    let mut flow_w = vec![0.0f32; grid_w * grid_h];

    let tile_results: Vec<(f32, f32, f32)> = (0..(grid_w * grid_h))
        .into_par_iter()
        .map(|idx| {
            let tx = idx % grid_w;
            let ty = idx / grid_w;
            let x0 = tx * tile;
            let y0 = ty * tile;
            let x1 = ((tx + 1) * tile).min(work_w as usize);
            let y1 = ((ty + 1) * tile).min(work_h as usize);

            // 局部块搜索（在 global 附近 ±local_r 像素）
            let mut best_dx = base_gx;
            let mut best_dy = base_gy;
            let mut best_score = -2.0f32;

            // 先检查原片块方差，纯平坦块直接沿用全局位移
            let raw_var = patch_variance(&raw_w_img, x0, y0, x1, y1);
            if raw_var < 1e-5 {
                return (global_work[0], global_work[1], 0.05);
            }

            let span = (2 * local_r + 1) as usize;
            let mut scores = vec![-2.0f32; span * span];

            for dy_off in -local_r..=local_r {
                for dx_off in -local_r..=local_r {
                    let cdx = base_gx + dx_off;
                    let cdy = base_gy + dy_off;
                    let sc = patch_zncc(&raw_w_img, &gen_w_img, [x0, y0, x1, y1], [cdx, cdy]);
                    let si = (dy_off + local_r) as usize * span + (dx_off + local_r) as usize;
                    scores[si] = sc;
                    if sc > best_score {
                        best_score = sc;
                        best_dx = cdx;
                        best_dy = cdy;
                    }
                }
            }

            // 若局部相关性太低（彻底重绘块），退回全局平滑位移
            if best_score < (config.structure_gate * 0.7).max(0.25) {
                return (global_work[0], global_work[1], 0.05);
            }

            // 抛物线亚像素精化
            let b_ox = best_dx - base_gx;
            let b_oy = best_dy - base_gy;
            let mut sub_x = best_dx as f32;
            let mut sub_y = best_dy as f32;
            if b_ox > -local_r && b_ox < local_r {
                let s_m = scores[(b_oy + local_r) as usize * span + (b_ox - 1 + local_r) as usize];
                let s_0 = best_score;
                let s_p = scores[(b_oy + local_r) as usize * span + (b_ox + 1 + local_r) as usize];
                let denom = s_m - 2.0 * s_0 + s_p;
                if denom < -1e-6 {
                    sub_x += (0.5 * (s_m - s_p) / denom).clamp(-0.5, 0.5);
                }
            }
            if b_oy > -local_r && b_oy < local_r {
                let s_m = scores[(b_oy - 1 + local_r) as usize * span + (b_ox + local_r) as usize];
                let s_0 = best_score;
                let s_p = scores[(b_oy + 1 + local_r) as usize * span + (b_ox + local_r) as usize];
                let denom = s_m - 2.0 * s_0 + s_p;
                if denom < -1e-6 {
                    sub_y += (0.5 * (s_m - s_p) / denom).clamp(-0.5, 0.5);
                }
            }

            (
                sub_x.clamp(-max_shift_work, max_shift_work),
                sub_y.clamp(-max_shift_work, max_shift_work),
                best_score.clamp(0.1, 1.0),
            )
        })
        .collect();

    for (idx, (fx, fy, fw)) in tile_results.into_iter().enumerate() {
        flow_x[idx] = fx;
        flow_y[idx] = fy;
        flow_w[idx] = fw;
    }

    // 3×3 置信加权平滑流场，消除单块跳变并换算回高分原片像素单位
    let scale_x_hi = hi_w as f32 / work_w as f32;
    let scale_y_hi = hi_h as f32 / work_h as f32;
    let mut smooth_x = GrayF32::new(grid_w as u32, grid_h as u32, 0.0);
    let mut smooth_y = GrayF32::new(grid_w as u32, grid_h as u32, 0.0);
    let mut sum_dx = 0.0f64;
    let mut sum_dy = 0.0f64;
    let mut max_mag = 0.0f32;

    for gy in 0..grid_h {
        for gx in 0..grid_w {
            let mut wx_acc = 0.0f32;
            let mut wy_acc = 0.0f32;
            let mut w_tot = 0.0f32;
            for ny in -1i32..=1 {
                for nx in -1i32..=1 {
                    let cx = (gx as i32 + nx).clamp(0, grid_w as i32 - 1) as usize;
                    let cy = (gy as i32 + ny).clamp(0, grid_h as i32 - 1) as usize;
                    let k = if nx == 0 && ny == 0 { 4.0 } else { 1.0 };
                    let w = k * flow_w[cy * grid_w + cx];
                    wx_acc += w * flow_x[cy * grid_w + cx];
                    wy_acc += w * flow_y[cy * grid_w + cx];
                    w_tot += w;
                }
            }
            let dx_hi =
                ((wx_acc / w_tot.max(1e-6)) * scale_x_hi).clamp(-max_shift_hi, max_shift_hi);
            let dy_hi =
                ((wy_acc / w_tot.max(1e-6)) * scale_y_hi).clamp(-max_shift_hi, max_shift_hi);
            smooth_x.set(gx as u32, gy as u32, dx_hi);
            smooth_y.set(gx as u32, gy as u32, dy_hi);
            sum_dx += dx_hi as f64;
            sum_dy += dy_hi as f64;
            max_mag = max_mag.max(dx_hi.hypot(dy_hi));
        }
    }

    let n_tiles = (grid_w * grid_h).max(1) as f64;
    let mean_shift = [(sum_dx / n_tiles) as f32, (sum_dy / n_tiles) as f32];

    // 3. 在高分网格上双线性插值流场并 Catmull-Rom 回正采样生成图
    let mut aligned_data = vec![0.0f32; hi_w as usize * hi_h as usize * 3];
    let inv_tile_x = grid_w as f32 / hi_w as f32;
    let inv_tile_y = grid_h as f32 / hi_h as f32;
    aligned_data
        .par_chunks_exact_mut(hi_w as usize * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = (y as f32 + 0.5) * inv_tile_y - 0.5;
            for x in 0..hi_w as usize {
                let fx = (x as f32 + 0.5) * inv_tile_x - 0.5;
                let dx = smooth_x.sample_bilinear(fx, fy);
                let dy = smooth_y.sample_bilinear(fx, fy);
                let rgb = sample_bicubic_rgb(gen_up, x as f32 + dx, y as f32 + dy);
                row[x * 3] = rgb[0].max(0.0);
                row[x * 3 + 1] = rgb[1].max(0.0);
                row[x * 3 + 2] = rgb[2].max(0.0);
            }
        });

    (
        ImageF32 {
            width: hi_w,
            height: hi_h,
            domain: gen_up.domain.clone(),
            data: aligned_data,
        },
        mean_shift,
        max_mag,
    )
}

fn patch_variance(img: &GrayF32, x0: usize, y0: usize, x1: usize, y1: usize) -> f32 {
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut n = 0usize;
    for y in y0..y1 {
        let row = &img.data[y * img.width as usize..];
        for &v in &row[x0..x1] {
            let vf = v as f64;
            sum += vf;
            sum_sq += vf * vf;
            n += 1;
        }
    }
    if n == 0 {
        return 0.0;
    }
    let m = sum / n as f64;
    ((sum_sq / n as f64) - m * m).max(0.0) as f32
}

fn patch_zncc(a: &GrayF32, b: &GrayF32, rect: [usize; 4], shift: [i32; 2]) -> f32 {
    let [x0, y0, x1, y1] = rect;
    let [dx, dy] = shift;
    let mut sa = 0.0f64;
    let mut sb = 0.0f64;
    let mut saa = 0.0f64;
    let mut sbb = 0.0f64;
    let mut sab = 0.0f64;
    let mut n = 0usize;
    let aw = a.width as usize;
    for y in y0..y1 {
        let a_row = &a.data[y * aw..];
        let by = y as i32 + dy;
        for (x, &va_f32) in a_row.iter().enumerate().take(x1).skip(x0) {
            let va = va_f32 as f64;
            let vb = b.get_clamped(x as i32 + dx, by) as f64;
            sa += va;
            sb += vb;
            saa += va * va;
            sbb += vb * vb;
            sab += va * vb;
            n += 1;
        }
    }
    if n == 0 {
        return 0.0;
    }
    let nf = n as f64;
    let ma = sa / nf;
    let mb = sb / nf;
    let va = (saa / nf - ma * ma).max(0.0);
    let vb = (sbb / nf - mb * mb).max(0.0);
    let denom = (va * vb).sqrt();
    if denom < 1e-9 {
        return 0.0;
    }
    ((sab / nf - ma * mb) / denom).clamp(-1.0, 1.0) as f32
}

/// 在生成图等效光学尺度上计算局部 NCC 结构置信图。
fn compute_structure_confidence(
    raw: &ImageF32,
    gen_aligned: &ImageF32,
    scale_ratio: f32,
    config: &SuperFusionConfig,
) -> GrayF32 {
    let hi_w = raw.width;
    let hi_h = raw.height;
    let raw_luma = image_luma(raw);
    let gen_luma = image_luma(gen_aligned);

    // 在工作尺度（最长边 ≤ 768 px）计算局部窗口统计，同时匹配两图的光学截止频率
    let work_scale = (hi_w.max(hi_h) as f32 / 768.0)
        .max(scale_ratio * 0.5)
        .max(1.0);
    let ww = ((hi_w as f32 / work_scale).round() as u32).max(16);
    let wh = ((hi_h as f32 / work_scale).round() as u32).max(16);

    let a_raw = resize_bilinear_gray(&raw_luma, ww, wh);
    let b_raw = resize_bilinear_gray(&gen_luma, ww, wh);

    // 先将原片平滑至与生成图可比的频带，避免超清传感器高频微纹理压低 NCC
    let match_sigma = (0.45 * (scale_ratio / work_scale)).clamp(0.4, 3.0);
    let a = gaussian_blur_gray(&a_raw, match_sigma);
    let b = gaussian_blur_gray(&b_raw, match_sigma * 0.5);

    let win_sigma = 4.0f32;
    let mu_a = gaussian_blur_gray(&a, win_sigma);
    let mu_b = gaussian_blur_gray(&b, win_sigma);

    let n = ww as usize * wh as usize;
    let mut aa = GrayF32::new(ww, wh, 0.0);
    let mut bb = GrayF32::new(ww, wh, 0.0);
    let mut ab = GrayF32::new(ww, wh, 0.0);
    for i in 0..n {
        let va = a.data[i];
        let vb = b.data[i];
        aa.data[i] = va * va;
        bb.data[i] = vb * vb;
        ab.data[i] = va * vb;
    }
    let e_aa = gaussian_blur_gray(&aa, win_sigma);
    let e_bb = gaussian_blur_gray(&bb, win_sigma);
    let e_ab = gaussian_blur_gray(&ab, win_sigma);

    let gate = config.structure_gate.clamp(-0.5, 0.99);
    let soft = config.structure_softness.clamp(0.02, 0.8);
    let e0 = gate - 0.5 * soft;
    let e1 = gate + 0.5 * soft;

    let mut conf_work = GrayF32::new(ww, wh, 0.0);
    conf_work
        .data
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, dst)| {
            let va = (e_aa.data[i] - mu_a.data[i] * mu_a.data[i]).max(0.0);
            let vb = (e_bb.data[i] - mu_b.data[i] * mu_b.data[i]).max(0.0);
            let cov = e_ab.data[i] - mu_a.data[i] * mu_b.data[i];
            let std_prod = (va * vb).sqrt();

            let ncc_conf = if std_prod > 1e-5 {
                let ncc = (cov / std_prod).clamp(-1.0, 1.0);
                smoothstep(e0, e1, ncc)
            } else {
                0.0
            };

            // 宏观平坦区域（如天空/墙面含细微颗粒）：若两图均平坦且亮度一致则维持高置信，
            // 若其中一方突然出现强新纹理（如平坦夜空重绘出绚丽极光），std_max 显著而 std_prod 极小 → 置信归零！
            let std_max = va.max(vb).sqrt();
            let flat_factor = 1.0 - smoothstep(0.008, 0.035, std_max);
            let lum_agree = (-((mu_a.data[i] - mu_b.data[i]).powi(2)) / 0.04).exp();
            let flat_conf = flat_factor * lum_agree;

            *dst = ncc_conf.max(flat_conf).clamp(0.0, 1.0);
        });

    let conf_smooth = gaussian_blur_gray(&conf_work, 1.5);
    resize_bilinear_gray(&conf_smooth, hi_w, hi_h)
}
