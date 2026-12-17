//! HDR 包围曝光合成：自动相对 EV 估计 → 曝光归一化对数亮度配准 → 参考帧一致性去鬼影 →
//! 帽子函数 × 曝光量（信噪比最优）加权的场景线性融合。输出单位与参考帧一致，高光可远超 1.0。
use crate::align::{Shift, estimate_shift, warp_translate};
use crate::check_frames;
use crate::plane::{Plane, luma, median_in_place};
use alba_model::{AlbaError, ImageF32, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// 各帧曝光信息来源。
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum ExposureHint {
    /// 从像素自动估计相对 EV（先分位数匹配粗估，配准后逐像素比值中位数精估）。
    #[default]
    Auto,
    /// 每帧 EV 偏移（越大越亮，如 `[-2, 0, 2]`）。
    EvOffsets(Vec<f32>),
    /// 每帧曝光时间（秒）；光圈 / ISO 不变时等价于 EV = log2(t)。
    ExposureTimes(Vec<f32>),
    /// EXIF 换算的每帧 EV（越大越亮）作为先验：先按它换算对齐，再用配准后的像素比值精修
    /// （EXIF 档位常是取整值，实际快门 / 光圈有偏差）。
    ExifPrior(Vec<f32>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HdrOptions {
    pub exposure: ExposureHint,
    /// 自动亚像素对齐（手持包围必开）。
    pub align: bool,
    /// 对齐搜索的最大平移（像素）。
    pub max_shift: f32,
    /// 运动物体去鬼影。
    pub deghost: bool,
    /// 与参考帧的相对亮度偏差超过此值开始压低权重，两倍处完全剔除。
    pub ghost_threshold: f32,
    /// 参考帧下标；None = 曝光居中的那一帧。
    pub reference: Option<usize>,
    /// 传感器饱和白电平（Alba 线性数据归一化后为 1.0）。
    pub white_level: f32,
    /// 底噪占白电平的比例，低于它的像素视为死黑。
    pub noise_floor: f32,
}

impl Default for HdrOptions {
    fn default() -> Self {
        Self {
            exposure: ExposureHint::Auto,
            align: true,
            max_shift: 32.0,
            deghost: true,
            ghost_threshold: 0.15,
            reference: None,
            white_level: 1.0,
            noise_floor: 0.002,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GhostPreview {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}
#[derive(Debug, Clone)]
pub struct HdrResult {
    pub ghost_preview: Option<GhostPreview>,
    /// 场景线性 32 位结果，以参考帧曝光为单位（参考帧中值 1.0 = 饱和白）。
    pub image: ImageF32,
    pub reference: usize,
    /// 各帧相对参考帧的 EV（参考帧为 0，越大越亮），即实际用于融合的值。
    pub ev: Vec<f32>,
    /// 纯像素自估的相对 EV（无论用户给没给曝光信息都会算，便于和 EXIF 对照）。
    pub ev_auto: Vec<f32>,
    /// EXIF 先验（相对参考帧）；没给时为 None。
    pub ev_prior: Option<Vec<f32>>,
    /// 最亮帧与最暗帧相差的档数。
    pub bracket_span_ev: f32,
    /// 是否真的是包围曝光（跨度 ≥ 0.5 EV）；同曝光连拍为 false。
    pub bracketed: bool,
    /// 鬼影覆盖图（参考帧像素网格，行优先，0 = 各帧一致，1 = 运动物体被完全剔除）。
    pub ghost_map: Vec<f32>,
    /// 各帧对齐到参考帧所用的平移。
    pub shifts: Vec<Shift>,
    /// 被判为运动鬼影并压低权重的像素比例。
    pub ghost_fraction: f32,
    /// 结果亮度 0.1%–99.9% 分位跨越的档数（stops）。
    pub dynamic_range_stops: f32,
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 像素可靠性帽子函数：z 为最大通道 / 白电平。0.80 以下满权，0.97 以上（近饱和）为 0；底噪附近渐入。
#[inline]
fn hat(z: f32, floor: f32) -> f32 {
    smoothstep(0.97, 0.80, z) * smoothstep(0.0, 4.0 * floor, z)
}

/// 抽样后排序，用于分位数。
fn sorted_sample(p: &Plane, max: usize) -> Vec<f32> {
    let step = (p.data.len() / max).max(1);
    let mut v: Vec<f32> = p.data.iter().step_by(step).copied().collect();
    v.par_sort_unstable_by(|a, b| a.total_cmp(b));
    v
}

/// 粗估：按中位亮度排序相邻帧，在两帧都有效的分位点上取 log2 比值中位数，再累加。
/// 分位数与平移无关，所以可以在配准之前做。
fn ev_by_quantiles(y: &[Plane], lo: f32, hi: f32) -> Vec<f32> {
    let sorted: Vec<Vec<f32>> = y.par_iter().map(|p| sorted_sample(p, 400_000)).collect();
    let q = |s: &[f32], p: f32| s[((s.len() - 1) as f32 * p) as usize];
    let mut order: Vec<usize> = (0..y.len()).collect();
    order.sort_by(|&a, &b| q(&sorted[a], 0.5).total_cmp(&q(&sorted[b], 0.5)));
    let mut ev = vec![0.0f32; y.len()];
    for k in 1..order.len() {
        let (a, b) = (order[k - 1], order[k]);
        let mut ratios: Vec<f32> = (1..1000)
            .filter_map(|i| {
                let p = i as f32 / 1000.0;
                let (qa, qb) = (q(&sorted[a], p), q(&sorted[b], p));
                (qa > lo && qb > lo && qa < hi && qb < hi).then(|| (qb / qa).log2())
            })
            .collect();
        let step = if ratios.len() >= 5 {
            median_in_place(&mut ratios)
        } else {
            (q(&sorted[b], 0.5).max(lo) / q(&sorted[a], 0.5).max(lo)).log2()
        };
        ev[b] = ev[a] + step;
    }
    ev
}

/// 精估：配准后在两帧都可靠且都被覆盖的像素上取逐像素 log2 比值中位数。
fn refine_pair(ya: &Plane, ca: &Plane, yb: &Plane, cb: &Plane, lo: f32, hi: f32) -> Option<f32> {
    let mut r: Vec<f32> = (0..ya.data.len())
        .into_par_iter()
        .filter_map(|i| {
            let (a, b) = (ya.data[i], yb.data[i]);
            (ca.data[i] > 0.5 && cb.data[i] > 0.5 && a > lo && b > lo && a < hi && b < hi)
                .then(|| (b / a).log2())
        })
        .collect();
    (r.len() >= 100).then(|| median_in_place(&mut r))
}

/// 合成 HDR。帧顺序任意；所有帧尺寸必须一致。
pub fn merge_hdr(frames: &[ImageF32], opts: &HdrOptions) -> Result<HdrResult> {
    check_frames(frames, "HDR 合成")?;
    let n = frames.len();
    let white = opts.white_level;
    let floor = opts.noise_floor;
    let (lo, hi) = (8.0 * floor * white, 0.9 * white);
    let y: Vec<Plane> = frames.par_iter().map(luma).collect();

    let pixel_guess = ev_by_quantiles(&y, lo, hi);
    let mut ev_abs = match &opts.exposure {
        ExposureHint::Auto => pixel_guess.clone(),
        ExposureHint::EvOffsets(v)
        | ExposureHint::ExposureTimes(v)
        | ExposureHint::ExifPrior(v)
            if v.len() != n =>
        {
            return Err(AlbaError::Unsupported(format!(
                "曝光信息 {} 项，与帧数 {n} 不符",
                v.len()
            )));
        }
        ExposureHint::EvOffsets(v) | ExposureHint::ExifPrior(v) => v.clone(),
        ExposureHint::ExposureTimes(t) => t.iter().map(|t| t.max(1e-12).log2()).collect(),
    };
    let prior_abs = matches!(opts.exposure, ExposureHint::ExifPrior(_)).then(|| ev_abs.clone());
    let mut by_ev: Vec<usize> = (0..n).collect();
    by_ev.sort_by(|&a, &b| ev_abs[a].total_cmp(&ev_abs[b]));
    let reference = match opts.reference {
        Some(r) if r < n => r,
        Some(r) => {
            return Err(AlbaError::Unsupported(format!(
                "参考帧下标 {r} 超出 {n} 帧"
            )));
        }
        None => by_ev[n / 2],
    };
    let gain_of = |ev: &[f32], i: usize| 2f32.powf(ev[i] - ev[reference]);

    // 对齐：两帧都换算到参考曝光后，截到"两帧都可靠"的公共区间再取对数。
    // 过曝 / 死黑在两帧里变成同一高度的平台，平台边缘和纹理一样参与配准；ZNCC 对残余增益不敏感。
    let shifts: Vec<Shift> = if opts.align {
        let prep = |i: usize, lo: f32, hi: f32| {
            let g = gain_of(&ev_abs, i);
            y[i].map(|v| (v / g).clamp(lo, hi).log2())
        };
        (0..n)
            .into_par_iter()
            .map(|i| {
                if i == reference {
                    return Shift::ZERO;
                }
                let g = gain_of(&ev_abs, i);
                let lo = 4.0 * floor * white / g.min(1.0);
                let hi = 0.92 * white / g.max(1.0);
                estimate_shift(
                    &prep(reference, lo, hi),
                    None,
                    &prep(i, lo, hi),
                    None,
                    opts.max_shift,
                )
            })
            .collect()
    } else {
        vec![Shift::ZERO; n]
    };
    // 没有平移的帧（至少参考帧）直接借用输入，不复制整张图
    let warped: Vec<(Cow<'_, ImageF32>, Plane)> = frames
        .par_iter()
        .zip(&shifts)
        .map(|(f, s)| {
            if s.dx == 0.0 && s.dy == 0.0 {
                (
                    Cow::Borrowed(f),
                    Plane::filled(f.width as usize, f.height as usize, 1.0),
                )
            } else {
                let (img, cov) = warp_translate(f, *s);
                (Cow::Owned(img), cov)
            }
        })
        .collect();
    let ya: Vec<Plane> = warped.par_iter().map(|(f, _)| luma(f)).collect();

    // 配准后按相邻帧逐像素比值精修；自动与 EXIF 先验两种模式采用精修值，显式给定时只用于报告
    let refine = |ev_abs: &mut Vec<f32>| {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| ev_abs[a].total_cmp(&ev_abs[b]));
        for k in 1..n {
            let (a, b) = (order[k - 1], order[k]);
            if let Some(step) = refine_pair(&ya[a], &warped[a].1, &ya[b], &warped[b].1, lo, hi) {
                let old = ev_abs[b] - ev_abs[a];
                // 相邻帧之后的所有帧整体平移同样的修正量，保持链式累加一致
                for &j in &order[k..] {
                    ev_abs[j] += step - old;
                }
            }
        }
    };
    let mut auto_abs = pixel_guess;
    refine(&mut auto_abs);
    match opts.exposure {
        ExposureHint::Auto => ev_abs = auto_abs.clone(),
        ExposureHint::ExifPrior(_) => refine(&mut ev_abs),
        _ => {}
    }
    let gains: Vec<f32> = (0..n).map(|i| gain_of(&ev_abs, i)).collect();
    let ev: Vec<f32> = (0..n).map(|i| ev_abs[i] - ev_abs[reference]).collect();
    let ev_auto: Vec<f32> = (0..n).map(|i| auto_abs[i] - auto_abs[reference]).collect();
    let ev_prior = prior_abs.map(|p| (0..n).map(|i| p[i] - p[reference]).collect::<Vec<f32>>());
    let bracket_span_ev =
        ev.iter().copied().fold(f32::MIN, f32::max) - ev.iter().copied().fold(f32::MAX, f32::min);

    let w = frames[0].width as usize;
    let h = frames[0].height as usize;
    let zmax = |f: &ImageF32, p: usize| {
        let d = &f.data[p * 3..p * 3 + 3];
        d[0].max(d[1]).max(d[2]) / white
    };

    // 去鬼影：每像素找"锚点帧"（参考帧有效就用参考帧，否则按 EV 距离找最近的有效帧），
    // 其他帧与锚点的相对亮度偏差超阈值即压低权重；再对鬼影图做方框模糊并加倍，吃掉运动物体边缘的光晕。
    let mut near: Vec<usize> = (0..n).collect();
    near.sort_by(|&a, &b| ev[a].abs().total_cmp(&ev[b].abs()));
    let consistency: Vec<Plane> = if opts.deghost {
        let t = opts.ghost_threshold.max(1e-3);
        let anchor: Vec<Option<(usize, f32)>> = (0..w * h)
            .into_par_iter()
            .map(|p| {
                near.iter().find_map(|&k| {
                    (warped[k].1.data[p] > 0.5 && hat(zmax(&warped[k].0, p), floor) > 0.5)
                        .then(|| (k, ya[k].data[p] / gains[k]))
                })
            })
            .collect();
        // 每帧的噪声随亮度变化：按锚点亮度分档，取残差的稳健标准差（大多数像素是静止的，
        // 中位数不受少量运动物体影响）。噪声以内的差异不算鬼影，同曝光连拍就不会被误修一大片。
        const BINS: usize = 24;
        let bin_of = |v: f32| {
            let l = (v.max(1e-6).log2() + 16.0) * (BINS as f32 / 18.0);
            (l.max(0.0) as usize).min(BINS - 1)
        };
        let sigma: Vec<[f32; BINS]> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut res: Vec<Vec<f32>> = vec![Vec::new(); BINS];
                let step = ((w * h) / 400_000).max(1);
                for p in (0..w * h).step_by(step) {
                    let Some((k, r)) = anchor[p] else { continue };
                    if k == i
                        || warped[i].1.data[p] < 0.5
                        || hat(zmax(&warped[i].0, p), floor) <= 0.0
                    {
                        continue;
                    }
                    res[bin_of(r)].push((ya[i].data[p] / gains[i] - r).abs());
                }
                let mut sig = [f32::NAN; BINS];
                for (b, v) in res.iter_mut().enumerate() {
                    if v.len() >= 40 {
                        sig[b] = 1.4826 * median_in_place(v);
                    }
                }
                // 样本不够的档用相邻有值的档补齐
                for b in 0..BINS {
                    if sig[b].is_nan() {
                        sig[b] = (1..BINS)
                            .flat_map(|d| [b.checked_sub(d), Some(b + d)])
                            .flatten()
                            .filter(|&j| j < BINS)
                            .map(|j| sig[j])
                            .find(|v| !v.is_nan())
                            .unwrap_or(0.0);
                    }
                }
                sig
            })
            .collect();
        (0..n)
            .into_par_iter()
            .map(|i| {
                let raw = Plane {
                    w,
                    h,
                    data: (0..w * h)
                        .map(|p| {
                            let Some((k, r)) = anchor[p] else { return 0.0 };
                            if k == i || warped[i].1.data[p] < 0.5 {
                                return 0.0;
                            }
                            if hat(zmax(&warped[i].0, p), floor) <= 0.0 {
                                return 0.0;
                            }
                            let ri = ya[i].data[p] / gains[i];
                            let nf = 4.0 * floor * white / gains[i].min(gains[k]);
                            let excess = ((ri - r).abs() - 3.0 * sigma[i][bin_of(r)]).max(0.0);
                            let d = excess / (ri.max(r) + nf);
                            ((d - t) / t).clamp(0.0, 1.0)
                        })
                        .collect(),
                };
                if i == reference {
                    return Plane::filled(w, h, 1.0);
                }
                raw.box_blur(3).map(|g| (1.0 - 2.0 * g).clamp(0.0, 1.0))
            })
            .collect()
    } else {
        vec![Plane::filled(w, h, 1.0); n]
    };
    let ghost_map: Vec<f32> = (0..w * h)
        .into_par_iter()
        .map(|p| {
            (0..n)
                .filter(|&i| i != reference)
                .map(|i| 1.0 - consistency[i].data[p])
                .fold(0.0f32, f32::max)
        })
        .collect();
    let ghost_pixels = ghost_map.par_iter().filter(|&&g| g > 0.5).count();

    let mut out = ImageF32::new(frames[0].width, frames[0].height, frames[0].domain.clone());
    out.data.par_chunks_mut(3).enumerate().for_each(|(p, o)| {
        let mut acc = [0.0f64; 3];
        let mut sw = 0.0f64;
        for i in 0..n {
            if warped[i].1.data[p] < 0.5 {
                continue;
            }
            let wgt = hat(zmax(&warped[i].0, p), floor) * gains[i] * consistency[i].data[p];
            if wgt <= 0.0 {
                continue;
            }
            let v = &warped[i].0.data[p * 3..p * 3 + 3];
            for c in 0..3 {
                acc[c] += (wgt * v[c] / gains[i]) as f64;
            }
            sw += wgt as f64;
        }
        if sw > 1e-9 {
            for c in 0..3 {
                o[c] = (acc[c] / sw) as f32;
            }
            return;
        }
        // 所有帧都不可靠：全部过曝取最暗帧（下界），全部死黑取最亮帧。
        let covered = || (0..n).filter(|&i| warped[i].1.data[p] > 0.5);
        let bright = covered().any(|i| zmax(&warped[i].0, p) > 0.5);
        let pick = if bright {
            covered().min_by(|&a, &b| gains[a].total_cmp(&gains[b]))
        } else {
            covered().max_by(|&a, &b| gains[a].total_cmp(&gains[b]))
        }
        .unwrap_or(reference);
        let v = &warped[pick].0.data[p * 3..p * 3 + 3];
        for c in 0..3 {
            o[c] = v[c] / gains[pick];
        }
    });

    let dynamic_range_stops = {
        let s = sorted_sample(&luma(&out), 1_000_000);
        let pos: Vec<f32> = s.into_iter().filter(|&v| v > 0.0).collect();
        if pos.len() < 10 {
            0.0
        } else {
            let q = |p: f32| pos[((pos.len() - 1) as f32 * p) as usize];
            (q(0.999) / q(0.001)).log2()
        }
    };
    let ghost_preview = opts.deghost.then(|| {
        let step = w.max(h).div_ceil(384);
        let (width, height) = (w.div_ceil(step), h.div_ceil(step));
        let mut pixels = vec![0u8; width * height];
        for (i, &v) in ghost_map.iter().enumerate() {
            let p = (i / w / step) * width + (i % w) / step;
            pixels[p] = pixels[p].max((255. * v).round() as u8);
        }
        GhostPreview {
            width: width as u32,
            height: height as u32,
            pixels,
        }
    });
    Ok(HdrResult {
        ghost_preview,
        image: out,
        reference,
        ev,
        ev_auto,
        ev_prior,
        bracket_span_ev,
        bracketed: bracket_span_ev >= 0.5,
        ghost_map,
        shifts,
        ghost_fraction: ghost_pixels as f32 / (w * h) as f32,
        dynamic_range_stops,
    })
}
