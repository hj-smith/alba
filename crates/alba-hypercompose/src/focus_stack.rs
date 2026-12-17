//! 模块 4：全焦点景深堆栈（`FocusStacking`）。
//!
//! 输入不同焦平面的 $N \ge 2$ 张图像：
//! 1. 自动亚像素平移配准各焦平面帧，消除手持或呼吸效应平移错位；
//! 2. 计算多尺度拉普拉斯高频焦点能量图 + Sobel 梯度锐度响应；
//! 3. 构造保边联合双边平滑的焦平面权重图，再经多频拉普拉斯金字塔无光晕融合为全画面清晰成片。

use alba_model::{AlbaError, Extra, ImageF32, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ops::{
    GrayF32, build_gaussian_pyramid_gray, build_laplacian_pyramid_rgb,
    collapse_laplacian_pyramid_rgb, estimate_translation_subpixel, gaussian_blur_gray, image_luma,
    validate_image, warp_translation_rgb,
};

/// 全焦点景深堆栈参数契约。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FocusStackConfig {
    /// 是否自动进行帧间平移对齐。
    pub align_frames: bool,
    /// 自动对齐最大允许偏移像素数。
    pub max_shift_px: f32,
    /// 多频金字塔融合层数。
    pub pyramid_levels: u32,
    /// 局部焦点能量窗口高斯半径（像素）。
    pub energy_sigma: f32,
    /// 胜者权重锐度指数（越高越偏向单一最清晰焦平面）。
    pub weight_sharpness: f32,
    /// 保边联合双边权重平滑空间半径（像素）。
    pub edge_smooth_sigma: f32,
    /// 保边联合双边权重平滑亮度范围阈值（防止焦界光晕）。
    pub edge_range_sigma: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for FocusStackConfig {
    fn default() -> Self {
        Self {
            align_frames: true,
            max_shift_px: 16.0,
            pyramid_levels: 5,
            energy_sigma: 2.5,
            weight_sharpness: 6.0,
            edge_smooth_sigma: 3.0,
            edge_range_sigma: 0.12,
            extra: Extra::new(),
        }
    }
}

/// 景深堆栈输出与各焦平面贡献统计。
#[derive(Debug, Clone)]
pub struct FocusStackResult {
    pub image: ImageF32,
    /// 每帧相对帧 0 的平移对齐量 `[dx, dy]`。
    pub shifts_px: Vec<[f32; 2]>,
    /// 每帧作为主清晰焦平面所占像素比例（总和为 1.0）。
    pub focus_coverage: Vec<f32>,
}

/// 全焦点景深堆栈引擎。
pub struct FocusStacking;

impl FocusStacking {
    /// 融合不同焦平面的多张图像为全景深清晰成片。
    pub fn stack(frames: &[&ImageF32], config: &FocusStackConfig) -> Result<FocusStackResult> {
        if frames.len() < 2 {
            return Err(AlbaError::Render("景深堆栈至少需要 2 张输入图像".into()));
        }
        let base = frames[0];
        validate_image(base)?;
        let w = base.width;
        let h = base.height;
        for f in &frames[1..] {
            validate_image(f)?;
            if f.width != w || f.height != h {
                return Err(AlbaError::Render(format!(
                    "景深堆栈输入尺寸不一致：基准 {w}x{h}，收到 {}x{}",
                    f.width, f.height
                )));
            }
        }

        // 1. 自动亚像素平移对齐（先做轻度低通消除不同焦平面散景差异对梯度配准的偏置）
        let mut shifts_px = vec![[0.0f32, 0.0f32]; frames.len()];
        let aligned: Vec<ImageF32> = if config.align_frames {
            let ref_luma = gaussian_blur_gray(&image_luma(base), 1.5);
            let mut out = Vec::with_capacity(frames.len());
            out.push(base.clone());
            let warped: Vec<([f32; 2], ImageF32)> = frames[1..]
                .par_iter()
                .map(|f| {
                    let luma = gaussian_blur_gray(&image_luma(f), 1.5);
                    let shift =
                        estimate_translation_subpixel(&ref_luma, &luma, config.max_shift_px);
                    let img = warp_translation_rgb(f, shift);
                    (shift, img)
                })
                .collect();
            for (idx, (sh, img)) in warped.into_iter().enumerate() {
                shifts_px[idx + 1] = sh;
                out.push(img);
            }
            out
        } else {
            frames.iter().map(|f| (*f).clone()).collect()
        };

        // 2. 计算每帧亮度与多尺度拉普拉斯高频焦点能量图
        let lumas: Vec<GrayF32> = aligned.par_iter().map(image_luma).collect();
        let energies: Vec<GrayF32> = lumas
            .par_iter()
            .map(|l| compute_multiscale_focus_energy(l, config.energy_sigma))
            .collect();

        // 3. 构造胜者权重图、引导亮度图与各帧焦平面覆盖率统计
        let n_frames = aligned.len();
        let n_px = w as usize * h as usize;
        let p = config.weight_sharpness.clamp(1.0, 24.0);

        let mut raw_weights: Vec<GrayF32> =
            (0..n_frames).map(|_| GrayF32::new(w, h, 0.0)).collect();
        let mut guide_luma = GrayF32::new(w, h, 0.0);
        let mut winner_counts = vec![0usize; n_frames];

        // 逐像素确定归一化软胜者权重与最清晰引导亮度
        let per_px: Vec<(usize, f32, Vec<f32>)> = (0..n_px)
            .into_par_iter()
            .map(|idx| {
                let mut max_e = 0.0f32;
                let mut best_k = 0usize;
                for (k, en) in energies.iter().enumerate() {
                    let e = en.data[idx];
                    if e > max_e {
                        max_e = e;
                        best_k = k;
                    }
                }
                let mut ws = vec![0.0f32; n_frames];
                if max_e < 1e-6 {
                    let eq = 1.0 / n_frames as f32;
                    ws.fill(eq);
                } else {
                    let mut sum_w = 0.0f32;
                    for (k, en) in energies.iter().enumerate() {
                        let ratio = (en.data[idx] / max_e).clamp(0.0, 1.0);
                        let wk = ratio.powf(p);
                        ws[k] = wk;
                        sum_w += wk;
                    }
                    let inv = 1.0 / sum_w.max(1e-8);
                    for wk in &mut ws {
                        *wk *= inv;
                    }
                }
                (best_k, lumas[best_k].data[idx], ws)
            })
            .collect();

        for (idx, (best_k, gl, ws)) in per_px.into_iter().enumerate() {
            winner_counts[best_k] += 1;
            guide_luma.data[idx] = gl;
            for k in 0..n_frames {
                raw_weights[k].data[idx] = ws[k];
            }
        }

        let focus_coverage: Vec<f32> = winner_counts
            .iter()
            .map(|&c| c as f32 / n_px.max(1) as f32)
            .collect();

        // 4. 保边联合双边滤波平滑权重图（紧贴物体边缘过渡，杜绝焦界光晕）
        let mut smooth_weights: Vec<GrayF32> = raw_weights
            .par_iter()
            .map(|wm| {
                joint_bilateral_smooth(
                    wm,
                    &guide_luma,
                    config.edge_smooth_sigma,
                    config.edge_range_sigma,
                )
            })
            .collect();

        // 重归一化保证每像素权重和严格等于 1.0
        for idx in 0..n_px {
            let mut s = 0.0f32;
            for wm in &smooth_weights {
                s += wm.data[idx];
            }
            if s > 1e-6 {
                let inv = 1.0 / s;
                for wm in &mut smooth_weights {
                    wm.data[idx] *= inv;
                }
            } else {
                let eq = 1.0 / n_frames as f32;
                for wm in &mut smooth_weights {
                    wm.data[idx] = eq;
                }
            }
        }

        // 5. 多帧多频拉普拉斯金字塔无光晕融合
        let levels = config.pyramid_levels.clamp(2, 8);
        let lap_frames: Vec<Vec<ImageF32>> = aligned
            .par_iter()
            .map(|img| build_laplacian_pyramid_rgb(img, levels))
            .collect();
        let actual_levels = lap_frames[0].len();
        let weight_pyrs: Vec<Vec<GrayF32>> = smooth_weights
            .par_iter()
            .map(|wm| build_gaussian_pyramid_gray(wm, actual_levels as u32))
            .collect();

        let mut lap_fused = Vec::with_capacity(actual_levels);
        for lvl in 0..actual_levels {
            let lw = lap_frames[0][lvl].width;
            let lh = lap_frames[0][lvl].height;
            let mut merged = vec![0.0f32; lw as usize * lh as usize * 3];
            merged
                .par_chunks_exact_mut(3)
                .enumerate()
                .for_each(|(idx, dst)| {
                    let base_i = idx * 3;
                    let mut r = 0.0f32;
                    let mut g = 0.0f32;
                    let mut b = 0.0f32;
                    let mut w_sum = 0.0f32;
                    for k in 0..n_frames {
                        let wk = weight_pyrs[k][lvl].data[idx];
                        let lf = &lap_frames[k][lvl].data;
                        r += wk * lf[base_i];
                        g += wk * lf[base_i + 1];
                        b += wk * lf[base_i + 2];
                        w_sum += wk;
                    }
                    let inv = if w_sum > 1e-6 { 1.0 / w_sum } else { 1.0 };
                    dst[0] = r * inv;
                    dst[1] = g * inv;
                    dst[2] = b * inv;
                });
            lap_fused.push(ImageF32 {
                width: lw,
                height: lh,
                domain: base.domain.clone(),
                data: merged,
            });
        }

        let mut image = collapse_laplacian_pyramid_rgb(&lap_fused);
        image.data.par_iter_mut().for_each(|v| {
            if *v < 0.0 {
                *v = 0.0;
            }
        });

        Ok(FocusStackResult {
            image,
            shifts_px,
            focus_coverage,
        })
    }
}

/// 计算单帧的多尺度拉普拉斯高频焦点能量图 + Sobel 梯度锐度响应。
fn compute_multiscale_focus_energy(luma: &GrayF32, energy_sigma: f32) -> GrayF32 {
    let w = luma.width as usize;
    let h = luma.height as usize;

    let b1 = gaussian_blur_gray(luma, 1.0);
    let b2 = gaussian_blur_gray(&b1, 2.0);

    let mut raw_e = vec![0.0f32; w * h];
    raw_e
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let yi = y as i32;
            for (x, cell) in row.iter_mut().enumerate() {
                let idx = y * w + x;
                // 尺度 1 + 尺度 2 拉普拉斯带通能量
                let lap1 = (luma.data[idx] - b1.data[idx]).abs();
                let lap2 = (b1.data[idx] - b2.data[idx]).abs();
                // 3×3 Sobel 梯度幅值
                let xi = x as i32;
                let gx = -luma.get_clamped(xi - 1, yi - 1)
                    - 2.0 * luma.get_clamped(xi - 1, yi)
                    - luma.get_clamped(xi - 1, yi + 1)
                    + luma.get_clamped(xi + 1, yi - 1)
                    + 2.0 * luma.get_clamped(xi + 1, yi)
                    + luma.get_clamped(xi + 1, yi + 1);
                let gy = -luma.get_clamped(xi - 1, yi - 1)
                    - 2.0 * luma.get_clamped(xi, yi - 1)
                    - luma.get_clamped(xi + 1, yi - 1)
                    + luma.get_clamped(xi - 1, yi + 1)
                    + 2.0 * luma.get_clamped(xi, yi + 1)
                    + luma.get_clamped(xi + 1, yi + 1);
                let sobel = 0.25 * gx.hypot(gy);
                *cell = lap1 + 0.65 * lap2 + 0.45 * sobel;
            }
        });

    let energy_img = GrayF32 {
        width: luma.width,
        height: luma.height,
        data: raw_e,
    };
    gaussian_blur_gray(&energy_img, energy_sigma.max(0.5))
}

/// 保边联合双边滤波（以引导图亮度为范围核，对焦点权重图进行无跨边平滑）。
fn joint_bilateral_smooth(
    src: &GrayF32,
    guide: &GrayF32,
    spatial_sigma: f32,
    range_sigma: f32,
) -> GrayF32 {
    if spatial_sigma <= 0.1 {
        return src.clone();
    }
    let r = (spatial_sigma * 2.0).ceil().clamp(1.0, 10.0) as i32;
    let inv_2s2 = 1.0 / (2.0 * spatial_sigma * spatial_sigma);
    let rs = range_sigma.max(1e-3);
    let inv_2r2 = 1.0 / (2.0 * rs * rs);

    // 预计算空间高斯查表
    let span = (2 * r + 1) as usize;
    let mut sp_lut = vec![0.0f32; span * span];
    for dy in -r..=r {
        for dx in -r..=r {
            let d2 = (dx * dx + dy * dy) as f32;
            sp_lut[(dy + r) as usize * span + (dx + r) as usize] = (-d2 * inv_2s2).exp();
        }
    }

    let w = src.width as usize;
    let h = src.height as usize;
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let yi = y as i32;
            for (x, cell) in row.iter_mut().enumerate() {
                let xi = x as i32;
                let g0 = guide.data[y * w + x];
                let mut acc = 0.0f32;
                let mut w_sum = 0.0f32;
                for dy in -r..=r {
                    let sy = (yi + dy).clamp(0, h as i32 - 1) as usize;
                    let lut_row = (dy + r) as usize * span;
                    for dx in -r..=r {
                        let sx = (xi + dx).clamp(0, w as i32 - 1) as usize;
                        let s_idx = sy * w + sx;
                        let dg = guide.data[s_idx] - g0;
                        let w_val =
                            sp_lut[lut_row + (dx + r) as usize] * (-(dg * dg) * inv_2r2).exp();
                        acc += w_val * src.data[s_idx];
                        w_sum += w_val;
                    }
                }
                *cell = if w_sum > 1e-6 {
                    acc / w_sum
                } else {
                    src.data[y * w + x]
                };
            }
        });

    GrayF32 {
        width: src.width,
        height: src.height,
        data: out,
    }
}
