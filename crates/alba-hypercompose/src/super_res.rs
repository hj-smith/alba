//! 模块 3：多帧手持亚像素超分辨率（`MultiFrameSuperRes`）。
//!
//! 输入 $N \ge 2$ 张连拍帧，重建 $2\times$（4× 像素数）或自定义倍率高分辨率成片：
//! 1. 粗到细金字塔 + Lucas-Kanade 高斯-牛顿亚像素平移配准（精度 `< 0.08 px`）；
//! 2. 低通鲁棒防鬼影权重（对运动离群物自动降权，同时完整保留亚像素混叠高频信息）；
//! 3. 紧支撑 Lanczos-2 加权 Drizzle 核回归重建真彩色高频细节并显著抑制随机噪声。

use alba_model::{AlbaError, Extra, ImageF32, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ops::{
    GrayF32, estimate_translation_subpixel, gaussian_blur_gray, image_luma, validate_image,
};

/// 多帧手持亚像素超分参数契约。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SuperResConfig {
    /// 重建放大倍率（默认 `2`，即 2× 边长 / 4× 像素数；支持 `1..=4`）。
    pub scale: u32,
    /// 允许的连拍帧间最大手持偏移半径（低分原帧像素）。
    pub max_shift_px: f32,
    /// 防鬼影低通亮度残差阈值（越小对运动物体剔除越严格）。
    pub robustness_sigma: f32,
    /// Lanczos-2 Drizzle 核带宽系数（默认 `0.62` 低分像素；越小越锐利，越大降噪越强）。
    pub kernel_bandwidth: f32,
    /// 可选轻度反锐化增益（默认 `0.0`，保持纯光学重建）。
    pub sharpen_amount: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for SuperResConfig {
    fn default() -> Self {
        Self {
            scale: 2,
            max_shift_px: 12.0,
            robustness_sigma: 0.08,
            kernel_bandwidth: 0.62,
            sharpen_amount: 0.0,
            extra: Extra::new(),
        }
    }
}

/// 多帧超分结果与配准诊断。
#[derive(Debug, Clone)]
pub struct SuperResResult {
    pub contributing_frames: usize,
    pub image: ImageF32,
    /// 每帧相对参考帧 0 的亚像素平移量 `[dx, dy]`（满足 `frame_k(x + dx, y + dy) ≈ frame_0(x, y)`）。
    pub shifts_px: Vec<[f32; 2]>,
    /// 平均被防鬼影机制抑制的非参考样本比例（`0.0..=1.0`）。
    pub mean_ghost_ratio: f32,
}

/// 多帧手持亚像素超分辨率引擎。
pub struct MultiFrameSuperRes;

impl MultiFrameSuperRes {
    /// 对 $N \ge 2$ 张同尺寸连拍帧执行亚像素配准与鲁棒 Lanczos-2 Drizzle 超分重建。
    pub fn reconstruct(frames: &[&ImageF32], config: &SuperResConfig) -> Result<SuperResResult> {
        if frames.len() < 2 {
            return Err(AlbaError::Render("多帧超分至少需要 2 张输入图像".into()));
        }
        let base = frames[0];
        validate_image(base)?;
        let lw = base.width;
        let lh = base.height;
        for f in &frames[1..] {
            validate_image(f)?;
            if f.width != lw || f.height != lh {
                return Err(AlbaError::Render(format!(
                    "多帧超分输入尺寸不一致：基准 {lw}x{lh}，收到 {}x{}",
                    f.width, f.height
                )));
            }
        }

        let scale = config.scale.clamp(1, 4);
        let hi_w = lw * scale;
        let hi_h = lh * scale;

        // 1. 提取亮度通道并并行估算各帧相对帧 0 的高精度亚像素位移
        let lumas: Vec<GrayF32> = frames.par_iter().map(|f| image_luma(f)).collect();
        let ref_luma = &lumas[0];

        let mut shifts_px = vec![[0.0f32, 0.0f32]; frames.len()];
        let estimated: Vec<[f32; 2]> = lumas[1..]
            .par_iter()
            .map(|mov| estimate_translation_subpixel(ref_luma, mov, config.max_shift_px))
            .collect();
        shifts_px[1..].copy_from_slice(&estimated);

        // 2. 构建低通亮度图用于防鬼影离群检测（消除亚像素高频混叠对运动判定的误杀）
        let lowpass_lumas: Vec<GrayF32> = lumas
            .par_iter()
            .map(|l| gaussian_blur_gray(l, 1.25))
            .collect();
        let ref_lp = &lowpass_lumas[0];

        // 3. 在 2× 高密目标网格上执行带防鬼影权重的 Lanczos-2 Drizzle 核回归重建
        let s_f = scale as f32;
        let bw = config.kernel_bandwidth.clamp(0.45, 1.25);
        let inv_bw = 1.0 / bw;
        let support_r = (2.0 * bw).ceil() as i32;
        let sigma_r = config.robustness_sigma.max(1e-3);
        let two_sigma2 = 2.0 * sigma_r * sigma_r;
        let hard_cut = 3.2 * sigma_r;

        // 重叠的 8×8 区块按配准后的低频残差估计遮挡概率。
        let nx = lw.div_ceil(8) as usize;
        let ny = lh.div_ceil(8) as usize;
        let blocks: Vec<Vec<f32>> = lowpass_lumas
            .par_iter()
            .zip(&shifts_px)
            .map(|(plane, &[dx, dy])| {
                (0..nx * ny)
                    .map(|index| {
                        let x0 = (index % nx) * 8;
                        let y0 = (index / nx) * 8;
                        let mut sq = 0.;
                        let mut n = 0;
                        for y in y0.saturating_sub(2)..(y0 + 10).min(lh as usize) {
                            for x in x0.saturating_sub(2)..(x0 + 10).min(lw as usize) {
                                let d = plane.sample_bilinear(x as f32 + dx, y as f32 + dy)
                                    - ref_lp.data[y * lw as usize + x];
                                sq += d * d;
                                n += 1;
                            }
                        }
                        (-sq / (n as f32 * two_sigma2)).exp()
                    })
                    .collect()
            })
            .collect();
        let contributed: Vec<_> = frames
            .iter()
            .map(|_| std::sync::atomic::AtomicBool::new(false))
            .collect();
        let mut out_data = vec![0.0f32; hi_w as usize * hi_h as usize * 3];
        let ghost_stats: Vec<(u64, u64)> = out_data
            .par_chunks_exact_mut(hi_w as usize * 3)
            .enumerate()
            .map(|(hy, row)| {
                let ry = (hy as f32 + 0.5) / s_f - 0.5;
                let mut row_ghost = 0u64;
                let mut row_total = 0u64;

                for hx in 0..hi_w as usize {
                    let rx = (hx as f32 + 0.5) / s_f - 0.5;
                    let ref_val = ref_lp.sample_bilinear(rx, ry);

                    let mut acc_r = 0.0f32;
                    let mut acc_g = 0.0f32;
                    let mut acc_b = 0.0f32;
                    let mut acc_w = 0.0f32;

                    // 同步计算纯正高斯核回退累加器，防止极端稀疏/负瓣病态
                    let mut fb_r = 0.0f32;
                    let mut fb_g = 0.0f32;
                    let mut fb_b = 0.0f32;
                    let mut fb_w = 0.0f32;

                    for (fi, frame) in frames.iter().enumerate() {
                        let [dx, dy] = shifts_px[fi];
                        let kx = rx + dx;
                        let ky = ry + dy;

                        // 越界帧不参与累加
                        if kx < -0.5 || kx > lw as f32 - 0.5 || ky < -0.5 || ky > lh as f32 - 0.5 {
                            continue;
                        }

                        let w_ghost = if fi == 0 {
                            1.0
                        } else {
                            row_total += 1;
                            let diff = (lowpass_lumas[fi].sample_bilinear(kx, ky) - ref_val).abs();
                            if diff > hard_cut {
                                row_ghost += 1;
                                0.0
                            } else {
                                let block =
                                    (hy / scale as usize / 8) * nx + hx / scale as usize / 8;
                                let w = (-(diff * diff) / two_sigma2).exp() * blocks[fi][block];
                                if w < 0.25 {
                                    row_ghost += 1;
                                }
                                w
                            }
                        };
                        if w_ghost <= 1e-4 {
                            continue;
                        }

                        if !contributed[fi].load(std::sync::atomic::Ordering::Relaxed) {
                            contributed[fi].store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        let cx = kx.round() as i32;
                        let cy = ky.round() as i32;
                        let y_min = (cy - support_r).max(0);
                        let y_max = (cy + support_r).min(lh as i32 - 1);
                        let x_min = (cx - support_r).max(0);
                        let x_max = (cx + support_r).min(lw as i32 - 1);

                        for iy in y_min..=y_max {
                            let uy = (iy as f32 - ky) * inv_bw;
                            let wy_l = lanczos2(uy);
                            let wy_g = (-0.5 * uy * uy / 0.64).exp();
                            let row_off = iy as usize * lw as usize;
                            for ix in x_min..=x_max {
                                let ux = (ix as f32 - kx) * inv_bw;
                                let wx_l = lanczos2(ux);
                                let wl = w_ghost * wx_l * wy_l;
                                let idx = (row_off + ix as usize) * 3;
                                let r = frame.data[idx];
                                let g = frame.data[idx + 1];
                                let b = frame.data[idx + 2];

                                acc_r += wl * r;
                                acc_g += wl * g;
                                acc_b += wl * b;
                                acc_w += wl;

                                let wg = w_ghost * (-0.5 * ux * ux / 0.64).exp() * wy_g;
                                fb_r += wg * r;
                                fb_g += wg * g;
                                fb_b += wg * b;
                                fb_w += wg;
                            }
                        }
                    }

                    let (r, g, b) = if acc_w > 0.15 {
                        (acc_r / acc_w, acc_g / acc_w, acc_b / acc_w)
                    } else if fb_w > 1e-6 {
                        (fb_r / fb_w, fb_g / fb_w, fb_b / fb_w)
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    row[hx * 3] = r.max(0.0);
                    row[hx * 3 + 1] = g.max(0.0);
                    row[hx * 3 + 2] = b.max(0.0);
                }

                (row_ghost, row_total)
            })
            .collect();

        let (tot_ghost, tot_samples) = ghost_stats
            .into_iter()
            .fold((0u64, 0u64), |a, b| (a.0 + b.0, a.1 + b.1));
        let mean_ghost_ratio = if tot_samples > 0 {
            tot_ghost as f32 / tot_samples as f32
        } else {
            0.0
        };

        let mut image = ImageF32 {
            width: hi_w,
            height: hi_h,
            domain: base.domain.clone(),
            data: out_data,
        };

        // 可选轻度反锐化补偿传感器点扩散函数
        if config.sharpen_amount > 1e-4 {
            let blurred = crate::ops::gaussian_blur_rgb(&image, 0.85);
            let amt = config.sharpen_amount.clamp(0.0, 1.5);
            image
                .data
                .par_iter_mut()
                .zip(blurred.data.par_iter())
                .for_each(|(v, &b)| {
                    *v = (*v + (*v - b) * amt).max(0.0);
                });
        }

        Ok(SuperResResult {
            contributing_frames: contributed
                .into_iter()
                .filter_map(|c| c.into_inner().then_some(()))
                .count(),
            image,
            shifts_px,
            mean_ghost_ratio,
        })
    }
}

/// 2 阶 Lanczos 核（`|u| < 2.0`）。
#[inline]
fn lanczos2(u: f32) -> f32 {
    let x = u.abs();
    if x < 1e-6 {
        1.0
    } else if x >= 2.0 {
        0.0
    } else {
        let px = std::f32::consts::PI * x;
        let px2 = 0.5 * px;
        (px.sin() / px) * (px2.sin() / px2)
    }
}
