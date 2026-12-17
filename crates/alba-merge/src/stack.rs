//! 多帧堆栈：自动对齐后按中值 / 均值 / Sigma 剔除均值合成。
//! Sigma 剔除用全图估计的"亮度—噪声"模型给每个像素定阈值，帧数少（3–5 张）时也能稳定剔除热噪、
//! 流星、飞机航迹，而不会像逐像素样本标准差那样被离群值本身撑大阈值。
use crate::align::{Shift, estimate_shift, warp_translate};
use crate::plane::{Plane, luma, median_in_place};
use crate::{Rect, check_frames};
use alba_model::{AlbaError, ImageF32, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum StackMode {
    /// 中值：去掉路人、车流等只在少数帧出现的物体，并压随机噪点。
    Median,
    /// 均值：模拟 ND 长曝光（拉丝水流、流云），信噪比提升最大。
    Mean,
    /// Sigma 剔除均值：先按噪声模型剔除离群样本（热噪、流星、航迹），再求均值。
    SigmaClippedMean { kappa: f32, iterations: u32 },
}

impl StackMode {
    pub const SIGMA_CLIPPED: StackMode = StackMode::SigmaClippedMean {
        kappa: 3.0,
        iterations: 3,
    };
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StackOptions {
    pub mode: StackMode,
    pub align: bool,
    /// 0 表示自动搜索长边的 12%。
    pub max_shift: f32,
    /// 参考帧；None = 中间那一帧。
    pub reference: Option<usize>,
    /// 裁到所有帧共同覆盖的区域（避免边缘只有少数帧参与）。
    pub crop_to_common: bool,
}

impl Default for StackOptions {
    fn default() -> Self {
        Self {
            mode: StackMode::SIGMA_CLIPPED,
            align: true,
            max_shift: 0.,
            reference: None,
            crop_to_common: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StackResult {
    pub image: ImageF32,
    pub reference: usize,
    pub shifts: Vec<Shift>,
    /// 所有帧都覆盖的区域（在参考帧坐标里；`crop_to_common` 时就是输出范围）。
    pub common: Rect,
    /// Sigma 剔除掉的样本比例（其他模式为 0）。
    pub rejected_fraction: f32,
    /// 估计的单帧噪声标准差（RGB，按中间调亮度取）。
    pub frame_noise: [f32; 3],
}

/// 亮度分箱的噪声模型：σ(亮度)，箱间线性插值。
struct NoiseModel {
    centers: Vec<f32>,
    sigma: Vec<f32>,
}

impl NoiseModel {
    fn at(&self, m: f32) -> f32 {
        let c = &self.centers;
        if m <= c[0] {
            return self.sigma[0];
        }
        if m >= c[c.len() - 1] {
            return self.sigma[c.len() - 1];
        }
        let i = c.partition_point(|&v| v <= m).min(c.len() - 1);
        let t = (m - c[i - 1]) / (c[i] - c[i - 1]).max(1e-12);
        self.sigma[i - 1] * (1.0 - t) + self.sigma[i] * t
    }
}

/// 在全部帧都覆盖的像素上，按中值亮度分 16 个等样本箱，每箱取逐像素样本标准差的中位数，
/// 再除以 χ 分布中位数修正（k = n-1 自由度），得到单帧噪声 σ。
fn noise_model(warped: &[(Cow<'_, ImageF32>, Plane)], c: usize) -> NoiseModel {
    let n = warped.len();
    let npx = warped[0].1.data.len();
    let step = (npx / 200_000).max(1);
    let mut samples: Vec<(f32, f32)> = (0..npx)
        .into_par_iter()
        .step_by(step)
        .filter(|&p| warped.iter().all(|(_, cov)| cov.data[p] > 0.5))
        .map(|p| {
            let mut v: Vec<f32> = warped.iter().map(|(f, _)| f.data[p * 3 + c]).collect();
            let mean = v.iter().sum::<f32>() / n as f32;
            let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / (n - 1) as f32;
            (median_in_place(&mut v), var.sqrt())
        })
        .collect();
    let k = (n - 1) as f32;
    let chi_med = (1.0 - 2.0 / (9.0 * k)).powi(3).sqrt();
    if samples.is_empty() {
        return NoiseModel {
            centers: vec![0.0],
            sigma: vec![f32::INFINITY],
        };
    }
    samples.par_sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let bins = 16.min(samples.len());
    let per = samples.len() / bins;
    let mut centers = Vec::with_capacity(bins);
    let mut sigma = Vec::with_capacity(bins);
    for b in 0..bins {
        let chunk = &samples[b * per..if b + 1 == bins {
            samples.len()
        } else {
            (b + 1) * per
        }];
        let mut ms: Vec<f32> = chunk.iter().map(|s| s.0).collect();
        let mut ss: Vec<f32> = chunk.iter().map(|s| s.1).collect();
        centers.push(median_in_place(&mut ms));
        sigma.push((median_in_place(&mut ss) / chi_med).max(1e-7));
    }
    NoiseModel { centers, sigma }
}

/// 堆栈合成。所有帧尺寸必须一致。
pub fn stack(frames: &[ImageF32], opts: &StackOptions) -> Result<StackResult> {
    check_frames(frames, "堆栈")?;
    let n = frames.len();
    let reference = match opts.reference {
        Some(r) if r < n => r,
        Some(r) => {
            return Err(AlbaError::Unsupported(format!(
                "参考帧下标 {r} 超出 {n} 帧"
            )));
        }
        None => n / 2,
    };
    let w = frames[0].width as usize;
    let h = frames[0].height as usize;

    let limit = if opts.max_shift > 0. {
        opts.max_shift
    } else {
        0.12 * w.max(h) as f32
    };
    let rl = luma(&frames[reference]);
    let (shifts, mut warped): (Vec<_>, Vec<_>) = frames
        .par_iter()
        .enumerate()
        .map(|(i, f)| {
            if !opts.align || i == reference {
                return (Shift::ZERO, (Cow::Borrowed(f), Plane::filled(w, h, 1.)));
            }
            let moving = luma(f);
            // 现有高斯金字塔逐级细化到原尺寸，最后 Lucas-Kanade 亚像素拟合。
            let mut shift = estimate_shift(&rl, None, &moving, None, limit);
            if shift.score < 0.8
                && w.min(h) >= 320
                && let Some(m) = crate::pano::stack_homography(&rl, &moving, limit)
            {
                let mut out = ImageF32::new(f.width, f.height, f.domain.clone());
                let mut cov = Plane::new(w, h);
                let (cx, cy) = (w as f64 * 0.5, h as f64 * 0.5);
                let (x, y) = crate::pano::apply(&m, cx, cy);
                let (mut before, mut after) = (0., 0.);
                for j in (0..w * h).step_by(47) {
                    let (x, y) = ((j % w) as f32, (j / w) as f32);
                    let (u, v) = crate::pano::apply(&m, x as f64, y as f64);
                    let (a, b) = (x + shift.dx, y + shift.dy);
                    if a >= 0.
                        && b >= 0.
                        && a < (w - 1) as f32
                        && b < (h - 1) as f32
                        && u >= 0.
                        && v >= 0.
                        && u < (w - 1) as f64
                        && v < (h - 1) as f64
                    {
                        before += (rl.data[j] - moving.sample(a, b)).abs().min(0.1);
                        after += (rl.data[j] - moving.sample(u as f32, v as f32))
                            .abs()
                            .min(0.1);
                    }
                }
                if after < before * 0.97 {
                    shift.dx = (x - cx) as f32;
                    shift.dy = (y - cy) as f32;
                    shift.score = 1. - (1. - shift.score) * (after / before);
                    out.data
                        .par_chunks_exact_mut(3)
                        .zip(cov.data.par_iter_mut())
                        .enumerate()
                        .for_each(|(j, (px, valid))| {
                            let (x, y) = crate::pano::apply(&m, (j % w) as f64, (j / w) as f64);
                            if x >= 0. && y >= 0. && x <= (w - 1) as f64 && y <= (h - 1) as f64 {
                                *valid = 1.;
                                px.copy_from_slice(&crate::plane::sample_rgb(
                                    f, x as f32, y as f32,
                                ));
                            }
                        });
                    return (shift, (Cow::Owned(out), cov));
                }
            }
            let (img, cov) = warp_translate(f, shift);
            (shift, (Cow::Owned(img), cov))
        })
        .unzip();
    let covered: Vec<_> = (0..w * h)
        .into_par_iter()
        .map(|j| warped.iter().all(|(_, cov)| cov.data[j] > 0.5))
        .collect();
    let common = crate::pano::max_rect(&covered, w, h);
    if common.width == 0 || common.height == 0 {
        return Err(AlbaError::Render("配准后没有公共区域".into()));
    }
    // 自动曝光连拍会有快门差。用重叠区中间调亮度比的中位数归一，不让曝光差冒充传感器噪声。
    if matches!(opts.mode, StackMode::SigmaClippedMean { .. }) && opts.align {
        warped
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, (frame, _))| {
                if reference == i {
                    return;
                }
                let mut ratios: Vec<f32> = (0..w * h)
                    .step_by((w * h / 60000).max(1))
                    .filter(|&j| covered[j])
                    .filter_map(|j| {
                        let a = frames[reference].data[j * 3 + 1];
                        let b = frame.data[j * 3 + 1];
                        (a > 0.06 && b > 0.06 && a < 1.5 && b < 1.5).then_some(a / b)
                    })
                    .collect();
                if ratios.len() >= 100 {
                    let gain = median_in_place(&mut ratios);
                    if (0.5..=2.).contains(&gain) && (gain - 1.).abs() > 0.04 {
                        frame.to_mut().data.par_iter_mut().for_each(|v| *v *= gain);
                    }
                }
            });
    }
    let models: Option<[NoiseModel; 3]> = match opts.mode {
        StackMode::SigmaClippedMean { .. } => Some([0, 1, 2].map(|c| noise_model(&warped, c))),
        _ => None,
    };
    let frame_noise = match &models {
        Some(m) => [0, 1, 2].map(|c| m[c].sigma[m[c].sigma.len() / 2]),
        None => [0.0; 3],
    };

    let mut out = ImageF32::new(frames[0].width, frames[0].height, frames[0].domain.clone());
    let rejected: usize = out
        .data
        .par_chunks_mut(w * 3)
        .enumerate()
        .map(|(y, row)| {
            let mut vals: Vec<f32> = Vec::with_capacity(n);
            let mut rejected = 0usize;
            for x in 0..w {
                let p = y * w + x;
                if let StackMode::SigmaClippedMean { kappa, iterations } = opts.mode {
                    // 参考帧保底，3×3 线性残差和中心色差共用一个 RGB 权重，避免各通道独立剔除造成彩斑。
                    let reference_frame = &frames[reference];
                    let center = &reference_frame.data[p * 3..p * 3 + 3];
                    let mut total = 1.;
                    let mut acc = [center[0], center[1], center[2]];
                    let noise = models.as_ref().unwrap();
                    let inv = [0, 1, 2].map(|c| {
                        let floor = 0.002 + 0.018 * center[c].clamp(0., 1.);
                        let sigma = noise[c].at(center[c]).clamp(
                            0.0002,
                            floor.max(frame_noise[c].min(if n <= 3 { 0.009 } else { 0.035 })),
                        );
                        1. / (sigma * kappa.max(0.1))
                    });
                    for (i, (frame, cov)) in warped.iter().enumerate() {
                        if i == reference || cov.data[p] < 0.5 {
                            continue;
                        }
                        let mut s = 0.;
                        let mut peak = 0f32;
                        let mut count = 0;
                        for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                            for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                                let j = yy * w + xx;
                                for (c, &scale) in inv.iter().enumerate() {
                                    let diff = (frame.data[j * 3 + c]
                                        - reference_frame.data[j * 3 + c])
                                        * scale;
                                    s += diff * diff;
                                    if j == p {
                                        peak = peak.max(diff.abs());
                                    }
                                }
                                count += 3;
                            }
                        }
                        let residual = (s / count as f32).max((peak * 0.55).powi(2));
                        let weight = 1. / (1. + residual.powi(iterations.clamp(2, 4) as i32));
                        if weight < 0.5 {
                            rejected += 3;
                        }
                        total += weight;
                        for (c, v) in acc.iter_mut().enumerate() {
                            *v += frame.data[p * 3 + c] * weight;
                        }
                    }
                    row[x * 3..x * 3 + 3].copy_from_slice(&acc.map(|v| v / total));
                    continue;
                }
                for c in 0..3 {
                    vals.clear();
                    vals.extend(
                        warped
                            .iter()
                            .filter(|(_, cov)| cov.data[p] > 0.5)
                            .map(|(f, _)| f.data[p * 3 + c]),
                    );
                    row[x * 3 + c] = match opts.mode {
                        StackMode::Mean => vals.iter().sum::<f32>() / vals.len() as f32,
                        StackMode::Median => median_in_place(&mut vals),
                        StackMode::SigmaClippedMean { .. } => unreachable!(),
                    };
                }
            }
            rejected
        })
        .sum();
    let rejected_fraction = rejected as f32 / (w * h * 3 * n) as f32;

    let image = if opts.crop_to_common {
        crate::crop(&out, common)
    } else {
        out
    };
    Ok(StackResult {
        image,
        reference,
        shifts,
        common,
        rejected_fraction,
        frame_noise,
    })
}
