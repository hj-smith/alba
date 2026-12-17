//! Tier 2 · 时空魔法合成（`TemporalLightBlend`）。
//!
//! 四模式合一，全场景线性 Rec.2020 浮点像素并行计算：
//! - `StarTrailsLighten`：星轨 / 车轨 / 烟花尾迹衰减（支持经典最大值与彗星拖尾渐隐）；
//! - `NdLongExposure`：鲁棒均值无滤镜模拟 ND1000 丝绸水流 / 流云（自动抑制偶发离群干扰）；
//! - `TimeSlice`：黄昏 → 蓝调 → 星空方向渐变时光切片（支持 6 种空间切片路径与羽化过渡）；
//! - `StrobeMotion`：相对中值背景自动提取动态主体，合成多瞬间频闪运动轨迹大片。

use alba_model::{AlbaError, Extra, ImageF32, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ops::{
    GrayF32, estimate_translation_subpixel, gaussian_blur_gray, image_luma, smoothstep,
    validate_image, warp_translation_rgb,
};

/// 时空合成四大模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalMode {
    /// 星轨 / 烟花尾迹衰减变亮合成。
    StarTrailsLighten,
    /// 无滤镜模拟 ND1000 长曝光丝绸水流/流云。
    #[default]
    NdLongExposure,
    /// 方向渐变时光切片（如黄昏 → 蓝调 → 星空）。
    TimeSlice,
    /// 相对中值背景提取动态主体频闪轨迹大片。
    StrobeMotion,
}

/// 时光切片空间推进方向。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeSliceDirection {
    #[default]
    LeftToRight,
    RightToLeft,
    TopToBottom,
    BottomToTop,
    Diagonal,
    Radial,
}

/// 时空魔法合成参数契约。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TemporalBlendConfig {
    pub mode: TemporalMode,
    /// 是否先对帧间手持微晃进行亚像素平移对齐。`TimeSlice` 与 `StarTrailsLighten`
    /// 无论此开关都会先配准到基准帧（切片接缝与星轨前景最怕重影）。
    pub align_frames: bool,
    /// 自动对齐最大允许偏移（像素）。
    pub max_shift_px: f32,
    /// `StarTrailsLighten`：每帧历史尾迹保留衰减系数（`1.0` 为纯星轨不衰减，`< 1.0` 如 `0.92` 为彗星拖尾）。
    pub trail_decay: f32,
    /// `NdLongExposure`：鲁棒离群抑制阈值（`<= 0.0` 使用纯物理算术均值；`> 0.0` 如 `0.25` 启用 Huber 稳健均值抗瞬时飞鸟/噪点）。
    pub robust_outlier_sigma: f32,
    /// `TimeSlice`：切片方向。
    pub slice_direction: TimeSliceDirection,
    /// `TimeSlice`：相邻切片边界羽化系数（`0.0` 为硬切片，`0.35` 为柔和条带，`1.0` 为全连续平滑渐变）。
    pub slice_feather: f32,
    /// `StrobeMotion`：动态前景相对中值背景的 RGB 欧氏差异门限。
    pub strobe_threshold: f32,
    /// `StrobeMotion`：前景提取过渡带宽度。
    pub strobe_softness: f32,
    /// `StrobeMotion`：前景掩码去噪高斯模糊半径（像素）。
    pub strobe_mask_blur: f32,
    /// `StrobeMotion`：每隔多少帧印刻一次主体（`1` 为全部帧）。
    pub strobe_stride: usize,
    /// `StrobeMotion`：最早帧的不透明度下限（`1.0` 表示各瞬间等权重，`0.35` 表示由淡到浓时间推进感）。
    pub strobe_min_alpha: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for TemporalBlendConfig {
    fn default() -> Self {
        Self {
            mode: TemporalMode::NdLongExposure,
            align_frames: false,
            max_shift_px: 12.0,
            trail_decay: 0.96,
            robust_outlier_sigma: 0.25,
            slice_direction: TimeSliceDirection::LeftToRight,
            slice_feather: 0.45,
            strobe_threshold: 0.10,
            strobe_softness: 0.06,
            strobe_mask_blur: 1.5,
            strobe_stride: 1,
            strobe_min_alpha: 0.65,
            extra: Extra::new(),
        }
    }
}

/// 时空合成结果与诊断信息。
#[derive(Debug, Clone)]
pub struct TemporalBlendResult {
    pub image: ImageF32,
    /// 每帧相对参考帧 0 的平移对齐量 `[dx, dy]`。
    pub shifts_px: Vec<[f32; 2]>,
    /// 参与合成的有效帧数。
    pub frames_used: usize,
    /// 配准后各帧相对基准帧真正发生变化（明度差 > 4%）的像素比例；
    /// `StrobeMotion` 为提取到的动态前景比例。
    pub motion_coverage: f32,
}

/// 时空魔法合成引擎。
pub struct TemporalLightBlend;

impl TemporalLightBlend {
    /// 执行四模式之一的时空多帧融合。
    pub fn blend(
        frames: &[&ImageF32],
        config: &TemporalBlendConfig,
    ) -> Result<TemporalBlendResult> {
        if frames.len() < 2 {
            return Err(AlbaError::Render("时空合成至少需要 2 张输入图像".into()));
        }
        let base = frames[0];
        validate_image(base)?;
        let w = base.width;
        let h = base.height;
        for f in &frames[1..] {
            validate_image(f)?;
            if f.width != w || f.height != h {
                return Err(AlbaError::Render(format!(
                    "时空合成输入尺寸不一致：基准 {w}x{h}，收到 {}x{}",
                    f.width, f.height
                )));
            }
        }

        // 可选手持亚像素对齐
        let mut shifts_px = vec![[0.0f32, 0.0f32]; frames.len()];
        let align = config.align_frames
            || matches!(
                config.mode,
                TemporalMode::TimeSlice | TemporalMode::StarTrailsLighten
            );
        let aligned_owned: Vec<ImageF32> = if align {
            // 星轨：星点在动、前景不动，配准只看前景——把亮度削到画面 90% 分位，星点就不再主导
            let star = config.mode == TemporalMode::StarTrailsLighten;
            let ceiling = if star {
                let mut l = image_luma(base).data;
                let k = l.len() * 9 / 10;
                Some(*l.select_nth_unstable_by(k, f32::total_cmp).1)
            } else {
                None
            };
            let align_luma = |img: &ImageF32| {
                let mut l = image_luma(img);
                if let Some(c) = ceiling {
                    l.data.iter_mut().for_each(|v| *v = v.min(c));
                }
                l
            };
            let ref_luma = align_luma(base);
            let mean = ref_luma.data.iter().sum::<f32>() / ref_luma.data.len().max(1) as f32;
            let var = ref_luma
                .data
                .iter()
                .map(|v| (v - mean).powi(2))
                .sum::<f32>()
                / ref_luma.data.len().max(1) as f32;
            // 没有可对齐的静止结构（纯黑夜空）时不平移
            let textured = var.sqrt() > 1e-3 * mean.max(1e-3);
            let mut out = Vec::with_capacity(frames.len());
            out.push(base.clone());
            let warped: Vec<([f32; 2], ImageF32)> = frames[1..]
                .par_iter()
                .map(|f| {
                    if !textured {
                        return ([0.0, 0.0], (*f).clone());
                    }
                    let luma = align_luma(f);
                    let sh = estimate_translation_subpixel(&ref_luma, &luma, config.max_shift_px);
                    let img = warp_translation_rgb(f, sh);
                    (sh, img)
                })
                .collect();
            for (idx, (sh, img)) in warped.into_iter().enumerate() {
                shifts_px[idx + 1] = sh;
                out.push(img);
            }
            out
        } else {
            Vec::new()
        };

        let seq: Vec<&ImageF32> = if aligned_owned.is_empty() {
            frames.to_vec()
        } else {
            aligned_owned.iter().collect()
        };

        let (image, motion_coverage) = match config.mode {
            TemporalMode::StarTrailsLighten => (
                blend_star_trails(&seq, config.trail_decay),
                change_coverage(&seq, &shifts_px),
            ),
            TemporalMode::NdLongExposure => (
                blend_nd_long_exposure(&seq, config.robust_outlier_sigma),
                change_coverage(&seq, &shifts_px),
            ),
            TemporalMode::TimeSlice => (
                blend_time_slice(&seq, config.slice_direction, config.slice_feather),
                change_coverage(&seq, &shifts_px),
            ),
            TemporalMode::StrobeMotion => blend_strobe_motion(&seq, config),
        };

        Ok(TemporalBlendResult {
            image,
            shifts_px,
            frames_used: seq.len(),
            motion_coverage,
        })
    }
}

/// 配准后各帧相对基准帧明度变化超过 4% 的像素占比（不计平移外推出来的边框）。
fn change_coverage(frames: &[&ImageF32], shifts: &[[f32; 2]]) -> f32 {
    let (w, h) = (frames[0].width as usize, frames[0].height as usize);
    let mx = shifts
        .iter()
        .map(|s| s[0].abs())
        .fold(0.0f32, f32::max)
        .ceil() as usize
        + 1;
    let my = shifts
        .iter()
        .map(|s| s[1].abs())
        .fold(0.0f32, f32::max)
        .ceil() as usize
        + 1;
    if w <= 2 * mx || h <= 2 * my {
        return 0.0;
    }
    // 轻度模糊后比较，亚像素重采样造成的锐边差异不算变化
    let lums: Vec<GrayF32> = frames
        .par_iter()
        .map(|f| gaussian_blur_gray(&image_luma(f), 1.5))
        .collect();
    let (changed, total) = (my..h - my)
        .into_par_iter()
        .map(|y| {
            let mut c = 0usize;
            for x in mx..w - mx {
                let i = y * w + x;
                let l0 = lums[0].data[i];
                if lums[1..]
                    .iter()
                    .any(|f| (f.data[i] - l0).abs() > 0.04 * l0.max(0.05))
                {
                    c += 1;
                }
            }
            (c, w - 2 * mx)
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    changed as f32 / total.max(1) as f32
}

/// 星轨 / 烟花尾迹衰减合成：逐帧按 `max(acc * decay, frame_t)` 累积高光轨迹。
fn blend_star_trails(frames: &[&ImageF32], trail_decay: f32) -> ImageF32 {
    let base = frames[0];
    let n_vals = base.data.len();
    let decay = trail_decay.clamp(0.1, 1.0);
    let mut out = vec![0.0f32; n_vals];

    out.par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(px_idx, dst)| {
            let b = px_idx * 3;
            let mut acc = [
                frames[0].data[b].max(0.0),
                frames[0].data[b + 1].max(0.0),
                frames[0].data[b + 2].max(0.0),
            ];
            for f in &frames[1..] {
                let r = f.data[b].max(0.0);
                let g = f.data[b + 1].max(0.0);
                let bl = f.data[b + 2].max(0.0);
                acc[0] = (acc[0] * decay).max(r);
                acc[1] = (acc[1] * decay).max(g);
                acc[2] = (acc[2] * decay).max(bl);
            }
            dst[0] = acc[0];
            dst[1] = acc[1];
            dst[2] = acc[2];
        });

    ImageF32 {
        width: base.width,
        height: base.height,
        domain: base.domain.clone(),
        data: out,
    }
}

/// ND1000 长曝光：纯算术均值或以中值为锚点的 Huber 稳健均值，兼顾丝绸平滑与抗离群飞鸟/噪点。
fn blend_nd_long_exposure(frames: &[&ImageF32], outlier_sigma: f32) -> ImageF32 {
    let base = frames[0];
    let n_frames = frames.len();
    let inv_n = 1.0 / n_frames as f32;
    let mut out = vec![0.0f32; base.data.len()];

    if outlier_sigma <= 1e-5 || n_frames < 3 {
        out.par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(px_idx, dst)| {
                let b = px_idx * 3;
                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                for f in frames {
                    s0 += f.data[b];
                    s1 += f.data[b + 1];
                    s2 += f.data[b + 2];
                }
                dst[0] = (s0 * inv_n).max(0.0);
                dst[1] = (s1 * inv_n).max(0.0);
                dst[2] = (s2 * inv_n).max(0.0);
            });
    } else {
        let sigma = outlier_sigma.max(1e-3);
        let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
        out.par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(px_idx, dst)| {
                let b = px_idx * 3;
                let mut lumas: Vec<f32> = Vec::with_capacity(n_frames);
                for f in frames {
                    let l = 0.2627002 * f.data[b]
                        + 0.67799807 * f.data[b + 1]
                        + 0.059301715 * f.data[b + 2];
                    lumas.push(l);
                }
                let med_l = median_in_place(&mut lumas);

                let mut w_sum = 0.0f32;
                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                for f in frames {
                    let r = f.data[b];
                    let g = f.data[b + 1];
                    let bl = f.data[b + 2];
                    let l = 0.2627002 * r + 0.67799807 * g + 0.059301715 * bl;
                    let d = l - med_l;
                    let w = (-(d * d) * inv_2s2).exp().max(0.02);
                    s0 += w * r;
                    s1 += w * g;
                    s2 += w * bl;
                    w_sum += w;
                }
                let inv_w = 1.0 / w_sum.max(1e-6);
                dst[0] = (s0 * inv_w).max(0.0);
                dst[1] = (s1 * inv_w).max(0.0);
                dst[2] = (s2 * inv_w).max(0.0);
            });
    }

    ImageF32 {
        width: base.width,
        height: base.height,
        domain: base.domain.clone(),
        data: out,
    }
}

/// 方向渐变时光切片：将空间进度 `t ∈ [0, 1]` 映射至帧序列 `0..N-1`，支持硬切片到无痕连续渐变。
fn blend_time_slice(frames: &[&ImageF32], direction: TimeSliceDirection, feather: f32) -> ImageF32 {
    let base = frames[0];
    let w = base.width as usize;
    let h = base.height as usize;
    let n = frames.len();
    let f_val = feather.clamp(0.0, 1.0);
    let mut out = vec![0.0f32; w * h * 3];

    out.par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let yn = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let xn = (x as f32 + 0.5) / w as f32;
                let t = match direction {
                    TimeSliceDirection::LeftToRight => xn,
                    TimeSliceDirection::RightToLeft => 1.0 - xn,
                    TimeSliceDirection::TopToBottom => yn,
                    TimeSliceDirection::BottomToTop => 1.0 - yn,
                    TimeSliceDirection::Diagonal => 0.5 * (xn + yn),
                    TimeSliceDirection::Radial => {
                        let dx = (xn - 0.5) * 2.0;
                        let dy = (yn - 0.5) * 2.0;
                        (dx.hypot(dy) / std::f32::consts::SQRT_2).clamp(0.0, 1.0)
                    }
                };

                let base_idx = (y * w + x) * 3;
                let rgb = if f_val <= 1e-4 {
                    // 离散硬切片
                    let k = ((t * n as f32).floor() as usize).min(n - 1);
                    let f = frames[k];
                    [f.data[base_idx], f.data[base_idx + 1], f.data[base_idx + 2]]
                } else {
                    // 带可调过渡带宽的连续时光切片：以每帧中心位置 `c_k` 与高斯/光滑核加权
                    let pos = t * (n - 1) as f32;
                    let i0 = (pos.floor() as usize).min(n - 1);
                    let i1 = (i0 + 1).min(n - 1);
                    let frac = pos - i0 as f32;
                    // feather 越小，切片中部越纯粹、仅在接缝附近平滑过渡；feather=1 时完全线性/三次连续过渡
                    let half_band = 0.5 * f_val.max(0.02);
                    let blend_t = smoothstep(0.5 - half_band, 0.5 + half_band, frac);
                    let f0 = frames[i0];
                    let f1 = frames[i1];
                    let inv = 1.0 - blend_t;
                    [
                        f0.data[base_idx] * inv + f1.data[base_idx] * blend_t,
                        f0.data[base_idx + 1] * inv + f1.data[base_idx + 1] * blend_t,
                        f0.data[base_idx + 2] * inv + f1.data[base_idx + 2] * blend_t,
                    ]
                };

                row[x * 3] = rgb[0].max(0.0);
                row[x * 3 + 1] = rgb[1].max(0.0);
                row[x * 3 + 2] = rgb[2].max(0.0);
            }
        });

    ImageF32 {
        width: base.width,
        height: base.height,
        domain: base.domain.clone(),
        data: out,
    }
}

/// 频闪运动轨迹大片：先求全帧逐通道中值干净背景，再逐帧提取动态主体叠印成多瞬间频闪图。
fn blend_strobe_motion(frames: &[&ImageF32], config: &TemporalBlendConfig) -> (ImageF32, f32) {
    let base = frames[0];
    let w = base.width;
    let h = base.height;
    let n_px = w as usize * h as usize;
    let n_frames = frames.len();

    // 1. 逐像素逐通道中值构建干净静态背景
    let mut bg_data = vec![0.0f32; n_px * 3];
    bg_data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(px_idx, dst)| {
            let b = px_idx * 3;
            let mut rs = Vec::with_capacity(n_frames);
            let mut gs = Vec::with_capacity(n_frames);
            let mut bs = Vec::with_capacity(n_frames);
            for f in frames {
                rs.push(f.data[b]);
                gs.push(f.data[b + 1]);
                bs.push(f.data[b + 2]);
            }
            dst[0] = median_in_place(&mut rs);
            dst[1] = median_in_place(&mut gs);
            dst[2] = median_in_place(&mut bs);
        });

    let stride = config.strobe_stride.max(1);
    let selected_indices: Vec<usize> = (0..n_frames).step_by(stride).collect();
    let thresh = config.strobe_threshold.max(0.005);
    let soft = config.strobe_softness.max(0.005);
    let min_alpha = config.strobe_min_alpha.clamp(0.05, 1.0);

    // 2. 并行计算每帧的动态前景软掩码
    let masks: Vec<GrayF32> = selected_indices
        .par_iter()
        .map(|&fi| {
            let f = frames[fi];
            let mut mdata = vec![0.0f32; n_px];
            mdata.par_iter_mut().enumerate().for_each(|(px_idx, cell)| {
                let b = px_idx * 3;
                let dr = f.data[b] - bg_data[b];
                let dg = f.data[b + 1] - bg_data[b + 1];
                let db = f.data[b + 2] - bg_data[b + 2];
                let dist = (dr * dr + dg * dg + db * db).sqrt();
                *cell = smoothstep(thresh, thresh + soft, dist);
            });
            let raw = GrayF32 {
                width: w,
                height: h,
                data: mdata,
            };
            if config.strobe_mask_blur > 0.1 {
                gaussian_blur_gray(&raw, config.strobe_mask_blur)
            } else {
                raw
            }
        })
        .collect();

    // 3. 按时间先后顺序将动态主体叠印到干净背景上（新瞬间覆写旧残影，并记录动态覆盖率）
    let mut canvas = bg_data;
    let mut touched = vec![0u8; n_px];
    let n_sel = selected_indices.len();

    for (order, (&fi, mask)) in selected_indices.iter().zip(masks.iter()).enumerate() {
        let f = frames[fi];
        let time_alpha = if n_sel <= 1 {
            1.0
        } else {
            let progress = order as f32 / (n_sel - 1) as f32;
            min_alpha + (1.0 - min_alpha) * progress
        };
        canvas
            .par_chunks_exact_mut(3)
            .zip(touched.par_iter_mut())
            .enumerate()
            .for_each(|(px_idx, (dst, mark))| {
                let a = (mask.data[px_idx] * time_alpha).clamp(0.0, 1.0);
                if a > 1e-4 {
                    let b = px_idx * 3;
                    let inv = 1.0 - a;
                    dst[0] = (dst[0] * inv + f.data[b] * a).max(0.0);
                    dst[1] = (dst[1] * inv + f.data[b + 1] * a).max(0.0);
                    dst[2] = (dst[2] * inv + f.data[b + 2] * a).max(0.0);
                    if a > 0.25 {
                        *mark = 1;
                    }
                }
            });
    }

    let motion_px: usize = touched.par_iter().map(|&v| v as usize).sum();
    let motion_coverage = motion_px as f32 / n_px.max(1) as f32;

    (
        ImageF32 {
            width: w,
            height: h,
            domain: base.domain.clone(),
            data: canvas,
        },
        motion_coverage,
    )
}

#[inline]
fn median_in_place(vals: &mut [f32]) -> f32 {
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}
