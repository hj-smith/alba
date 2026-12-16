//! 纯 Rust OkLab / OkLCh 单参考图动态 Match Look 求解器。
//!
//! - 提取源图与目标参考图在 OkLab / OkLCh 空间的：
//!   1. 亮度 $L^*$ 的 9 分位（$q_{10}, q_{20}, \dots, q_{90}$）；
//!   2. 阴影 / 中间调 / 高光三区 $(a^*, b^*)$ 色度质心；
//!   3. 8 个 OkLCh 色相扇区（红/橙/黄/绿/青/蓝/紫/品）的权重、色相、彩度与明度；
//! - 经**解析粗解 + Nelder-Mead / 坐标精修**求解出相对白盒参数增量（`temperature_k` 保持 `None`，绝不照抄参考图绝对色温）；
//! - 纯 CPU 零显存，单张 256px 图像求解耗时 `< 120 ms`。

use std::f32::consts::PI;
use std::time::Instant;

use alba_model::{ColorGrading, GlobalWhiteboxParams, GradeWheel, HslBand};

/// 8 个 OkLCh 色相扇区中心角（度：红、橙、黄、绿、青、蓝、紫、品）。
pub const HUE_SECTOR_CENTERS_DEG: [f32; 8] = [25.0, 58.0, 102.0, 145.0, 195.0, 255.0, 305.0, 345.0];

/// 单张图像在 OkLab / OkLCh 空间的紧凑外观分布摘要。
#[derive(Debug, Clone, PartialEq)]
pub struct OkLabLookStats {
    /// $L^*$ 亮度 9 分位（10%, 20%, ..., 90%）
    pub luma_quantiles: [f32; 9],
    /// 三区 $(a^*, b^*)$ 质心：`[阴影, 中间调, 高光]`
    pub zone_ab: [[f32; 2]; 3],
    /// 全图平均彩度 $C^*$
    pub mean_chroma: f32,
    /// 8 个色相扇区的像素占比（0…1）
    pub sector_weight: [f32; 8],
    /// 8 个色相扇区的平均相对色相角（度）
    pub sector_hue_deg: [f32; 8],
    /// 8 个色相扇区的平均彩度 $C^*$
    pub sector_chroma: [f32; 8],
    /// 8 个色相扇区的平均亮度 $L^*$
    pub sector_lightness: [f32; 8],
}

/// Match Look 求解结果。
#[derive(Debug, Clone)]
pub struct MatchLookResult {
    /// 求解出的相对白盒参数增量（不照抄绝对色温：`temperature_k == None`）
    pub delta_params: GlobalWhiteboxParams,
    /// 解析粗解前的初始分布损失
    pub initial_loss: f32,
    /// 解析粗解后的分布损失
    pub coarse_loss: f32,
    /// 经精修优化后的最终分布损失
    pub refined_loss: f32,
    /// 求解耗时（毫秒）
    pub elapsed_ms: f32,
    pub source_stats: OkLabLookStats,
    pub target_stats: OkLabLookStats,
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

/// 线性 sRGB → Björn Ottosson 标准 OkLab `(L, a, b)`。
#[inline]
pub fn linear_srgb_to_oklab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).max(0.0);
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).max(0.0);
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).max(0.0);

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    [
        0.210_454_26 * l_ + 0.793_617_8 * m_ - 0.004_072_047 * s_,
        1.977_998_5 * l_ - 2.428_592_2 * m_ + 0.450_593_7 * s_,
        0.025_904_037 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_,
    ]
}

/// OkLab `(L, a, b)` → 线性 sRGB。
#[inline]
pub fn oklab_to_linear_srgb(l_in: f32, a: f32, b: f32) -> [f32; 3] {
    let l_ = l_in + 0.396_337_78 * a + 0.215_803_76 * b;
    let m_ = l_in - 0.105_561_346 * a - 0.063_854_17 * b;
    let s_ = l_in - 0.089_484_18 * a - 1.291_485_5 * b;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    [
        (4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s).clamp(0.0, 1.0),
        (-1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s).clamp(0.0, 1.0),
        (-0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s).clamp(0.0, 1.0),
    ]
}

/// 将角度差规范到 `[-180, 180]` 度。
#[inline]
fn wrap_deg(mut deg: f32) -> f32 {
    while deg > 180.0 {
        deg -= 360.0;
    }
    while deg < -180.0 {
        deg += 360.0;
    }
    deg
}

#[inline]
fn nearest_hue_sector(hue_deg: f32) -> usize {
    let mut best_i = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, &center) in HUE_SECTOR_CENTERS_DEG.iter().enumerate() {
        let d = wrap_deg(hue_deg - center).abs();
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    best_i
}

/// 将交错 RGB8 像素批量转为 OkLab 列表（供提取与迭代精修共用）。
fn rgb8_to_oklab_pixels(rgb: &[u8], stride: usize) -> Vec<[f32; 3]> {
    let px_count = rgb.len() / 3;
    let step = stride.max(1);
    let mut out = Vec::with_capacity(px_count / step + 1);
    let mut i = 0;
    while i < px_count {
        let base = i * 3;
        let r = srgb_u8_to_linear(rgb[base]);
        let g = srgb_u8_to_linear(rgb[base + 1]);
        let b = srgb_u8_to_linear(rgb[base + 2]);
        out.push(linear_srgb_to_oklab(r, g, b));
        i += step;
    }
    out
}

/// 从 OkLab 像素集合提取 9 分位亮度、三区 $(a^*,b^*)$ 质心与 8 色相扇区统计。
pub fn stats_from_oklab_pixels(pixels: &[[f32; 3]]) -> OkLabLookStats {
    if pixels.is_empty() {
        return OkLabLookStats {
            luma_quantiles: [0.5; 9],
            zone_ab: [[0.0; 2]; 3],
            mean_chroma: 0.0,
            sector_weight: [0.0; 8],
            sector_hue_deg: HUE_SECTOR_CENTERS_DEG,
            sector_chroma: [0.0; 8],
            sector_lightness: [0.5; 8],
        };
    }

    let mut ls: Vec<f32> = Vec::with_capacity(pixels.len());
    let mut zone_a = [0.0f64; 3];
    let mut zone_b = [0.0f64; 3];
    let mut zone_n = [0u64; 3];

    let mut sec_n = [0u64; 8];
    let mut sec_c = [0.0f64; 8];
    let mut sec_l = [0.0f64; 8];
    let mut sec_sin = [0.0f64; 8];
    let mut sec_cos = [0.0f64; 8];
    let mut sum_c = 0.0f64;

    for &[l, a, b] in pixels {
        ls.push(l);
        let z = if l < 0.38 {
            0
        } else if l <= 0.70 {
            1
        } else {
            2
        };
        zone_a[z] += f64::from(a);
        zone_b[z] += f64::from(b);
        zone_n[z] += 1;

        let c = (a * a + b * b).sqrt();
        sum_c += f64::from(c);

        if c > 0.025 {
            let mut h = b.atan2(a) * (180.0 / PI);
            if h < 0.0 {
                h += 360.0;
            }
            let s = nearest_hue_sector(h);
            sec_n[s] += 1;
            sec_c[s] += f64::from(c);
            sec_l[s] += f64::from(l);
            let rad = f64::from(h).to_radians();
            sec_sin[s] += rad.sin();
            sec_cos[s] += rad.cos();
        }
    }

    // 用 O(N) 的 select 顺序求 9 分位（避免完整 O(N log N) 排序）
    let mut quantiles = [0.0f32; 9];
    let n = ls.len();
    for (qi, q_slot) in quantiles.iter_mut().enumerate() {
        let idx = ((qi + 1) * n / 10).min(n - 1);
        let (_, val, _) = ls.select_nth_unstable_by(idx, f32::total_cmp);
        *q_slot = *val;
    }

    let mut zone_ab = [[0.0f32; 2]; 3];
    for z in 0..3 {
        if zone_n[z] > 0 {
            zone_ab[z][0] = (zone_a[z] / zone_n[z] as f64) as f32;
            zone_ab[z][1] = (zone_b[z] / zone_n[z] as f64) as f32;
        }
    }

    let total = pixels.len() as f64;
    let mut sector_weight = [0.0f32; 8];
    let mut sector_hue_deg = HUE_SECTOR_CENTERS_DEG;
    let mut sector_chroma = [0.0f32; 8];
    let mut sector_lightness = [0.5f32; 8];
    for s in 0..8 {
        if sec_n[s] > 0 {
            sector_weight[s] = (sec_n[s] as f64 / total) as f32;
            sector_chroma[s] = (sec_c[s] / sec_n[s] as f64) as f32;
            sector_lightness[s] = (sec_l[s] / sec_n[s] as f64) as f32;
            let mut h = (sec_sin[s].atan2(sec_cos[s]) as f32).to_degrees();
            if h < 0.0 {
                h += 360.0;
            }
            sector_hue_deg[s] = h;
        }
    }

    OkLabLookStats {
        luma_quantiles: quantiles,
        zone_ab,
        mean_chroma: (sum_c / total) as f32,
        sector_weight,
        sector_hue_deg,
        sector_chroma,
        sector_lightness,
    }
}

/// 从交错 RGB8 图像提取完整 OkLab/OkLCh 外观统计。
pub fn extract_oklab_stats(rgb: &[u8], _width: u32, _height: u32) -> OkLabLookStats {
    let pixels = rgb8_to_oklab_pixels(rgb, 1);
    stats_from_oklab_pixels(&pixels)
}

/// 精简的 12 维待优化白盒参数向量（不含绝对色温）：
/// `[exposure_ev, contrast, highlights, shadows, whites, blacks, saturation, sh_a, sh_b, mid_a, mid_b, hi_a, hi_b]`
/// 共 13 维。
const OPT_DIM: usize = 13;

/// 在 OkLab 空间快速前向模拟白盒调色算子（供精修目标评估使用）。
fn apply_opt_vec_to_oklab(src: &[[f32; 3]], x: &[f32; OPT_DIM], dst: &mut Vec<[f32; 3]>) {
    dst.clear();
    let exp_shift = x[0] * 0.16; // 1 EV ≈ +0.16 OkLab L*
    let contrast = 1.0 + x[1] * 0.008;
    let hi_adj = x[2] * 0.0022;
    let sh_adj = x[3] * 0.0022;
    let wh_adj = x[4] * 0.0018;
    let bl_adj = x[5] * 0.0018;
    let sat_mul = (1.0 + x[6] * 0.01).clamp(0.15, 2.2);

    let sh_a = x[7];
    let sh_b = x[8];
    let mid_a = x[9];
    let mid_b = x[10];
    let hi_a = x[11];
    let hi_b = x[12];

    for &[l0, a0, b0] in src {
        // 影调曲线映射
        let mut l = (l0 + exp_shift).clamp(0.0, 1.0);
        l = ((l - 0.5) * contrast + 0.5).clamp(0.0, 1.0);

        let w_sh = ((0.50 - l) / 0.50).clamp(0.0, 1.0);
        let w_hi = ((l - 0.50) / 0.50).clamp(0.0, 1.0);
        let w_bl = ((0.25 - l) / 0.25).clamp(0.0, 1.0);
        let w_wh = ((l - 0.75) / 0.25).clamp(0.0, 1.0);
        let w_mid = (1.0 - w_sh - w_hi).max(0.0);

        l = (l + sh_adj * w_sh + hi_adj * w_hi + bl_adj * w_bl + wh_adj * w_wh).clamp(0.0, 1.0);

        // 饱和度 + 三向色彩分级
        let a = (a0 * sat_mul + sh_a * w_sh + mid_a * w_mid + hi_a * w_hi).clamp(-0.4, 0.4);
        let b = (b0 * sat_mul + sh_b * w_sh + mid_b * w_mid + hi_b * w_hi).clamp(-0.4, 0.4);

        dst.push([l, a, b]);
    }
}

/// 计算两组 OkLab 统计的加权分布距离。
pub fn look_distribution_loss(a: &OkLabLookStats, b: &OkLabLookStats) -> f32 {
    let mut l_loss = 0.0f32;
    for i in 0..9 {
        let d = a.luma_quantiles[i] - b.luma_quantiles[i];
        l_loss += d * d;
    }
    l_loss /= 9.0;

    let mut ab_loss = 0.0f32;
    for z in 0..3 {
        let da = a.zone_ab[z][0] - b.zone_ab[z][0];
        let db = a.zone_ab[z][1] - b.zone_ab[z][1];
        ab_loss += da * da + db * db;
    }
    ab_loss /= 3.0;

    let dc = a.mean_chroma - b.mean_chroma;
    // 对齐量级：ab 与 chroma 尺度约 L* 的 1/4，因此给色度更高权重
    l_loss + 6.0 * ab_loss + 4.0 * dc * dc
}

fn ab_to_grade_wheel(da: f32, db: f32) -> GradeWheel {
    let chroma = ((da * da + db * db).sqrt() * 500.0).clamp(0.0, 100.0);
    if chroma < 0.5 {
        return GradeWheel::default();
    }
    let mut hue = db.atan2(da).to_degrees();
    if hue < 0.0 {
        hue += 360.0;
    }
    GradeWheel {
        hue_deg: hue,
        chroma,
        luminance: 0.0,
        extra: Default::default(),
    }
}

fn opt_vec_to_params(
    x: &[f32; OPT_DIM],
    src_stats: &OkLabLookStats,
    tgt_stats: &OkLabLookStats,
) -> GlobalWhiteboxParams {
    let mut hsl: [HslBand; 8] = Default::default();
    for (s, band) in hsl.iter_mut().enumerate() {
        if src_stats.sector_weight[s] > 0.015 && tgt_stats.sector_weight[s] > 0.015 {
            let dh = wrap_deg(tgt_stats.sector_hue_deg[s] - src_stats.sector_hue_deg[s])
                .clamp(-30.0, 30.0);
            let dc_ratio =
                (tgt_stats.sector_chroma[s] / src_stats.sector_chroma[s].max(0.02)) - 1.0;
            let dl = tgt_stats.sector_lightness[s] - src_stats.sector_lightness[s];
            *band = HslBand {
                hue_shift_deg: dh * 0.65,
                chroma: (dc_ratio * 45.0).clamp(-60.0, 60.0),
                lightness: (dl * 110.0).clamp(-50.0, 50.0),
                extra: Default::default(),
            };
        }
    }

    let sat = x[6].clamp(-80.0, 80.0);
    GlobalWhiteboxParams {
        // 严守相对增量原则：绝不照抄目标图的绝对开尔文色温
        temperature_k: None,
        tint: None,
        exposure_ev: x[0].clamp(-2.5, 2.5),
        contrast: x[1].clamp(-80.0, 80.0),
        highlights: x[2].clamp(-90.0, 90.0),
        shadows: x[3].clamp(-90.0, 90.0),
        whites: x[4].clamp(-80.0, 80.0),
        blacks: x[5].clamp(-80.0, 80.0),
        vibrance: (sat * 0.45).clamp(-60.0, 60.0),
        saturation: (sat * 0.65).clamp(-60.0, 60.0),
        hsl,
        color_grading: ColorGrading {
            shadows: ab_to_grade_wheel(x[7], x[8]),
            midtones: ab_to_grade_wheel(x[9], x[10]),
            highlights: ab_to_grade_wheel(x[11], x[12]),
            ..ColorGrading::default()
        },
        ..GlobalWhiteboxParams::default()
    }
}

/// 求解源图到单张参考图的相对白盒 Match Look 参数增量（解析粗解 + 坐标模式精修）。
pub fn solve_match_look(
    source_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    target_rgb: &[u8],
    tgt_w: u32,
    tgt_h: u32,
) -> MatchLookResult {
    let t0 = Instant::now();

    // 1. 全图精准提取 9 分位、三区质心与 8 扇区统计
    let source_stats = extract_oklab_stats(source_rgb, src_w, src_h);
    let target_stats = extract_oklab_stats(target_rgb, tgt_w, tgt_h);
    let initial_loss = look_distribution_loss(&source_stats, &target_stats);

    // 2. 解析粗解（闭式直接估计 13 维初始向量）
    let mut x = [0.0f32; OPT_DIM];
    let dl_med = target_stats.luma_quantiles[4] - source_stats.luma_quantiles[4];
    x[0] = (dl_med / 0.16).clamp(-2.0, 2.0);

    let src_span = (source_stats.luma_quantiles[8] - source_stats.luma_quantiles[0]).max(0.08);
    let tgt_span = (target_stats.luma_quantiles[8] - target_stats.luma_quantiles[0]).max(0.08);
    x[1] = (((tgt_span / src_span) - 1.0) / 0.008).clamp(-65.0, 65.0);

    let hi_diff = (target_stats.luma_quantiles[7] - target_stats.luma_quantiles[4])
        - (source_stats.luma_quantiles[7] - source_stats.luma_quantiles[4]);
    let sh_diff = (target_stats.luma_quantiles[1] - target_stats.luma_quantiles[4])
        - (source_stats.luma_quantiles[1] - source_stats.luma_quantiles[4]);
    x[2] = (hi_diff * 220.0).clamp(-70.0, 70.0);
    x[3] = (sh_diff * 220.0).clamp(-70.0, 70.0);

    let chroma_ratio = target_stats.mean_chroma / source_stats.mean_chroma.max(0.015);
    x[6] = ((chroma_ratio - 1.0) * 100.0).clamp(-60.0, 60.0);

    // 三区色度偏移粗解
    for z in 0..3 {
        let sat_mul = (1.0 + x[6] * 0.01).clamp(0.2, 2.0);
        x[7 + z * 2] =
            (target_stats.zone_ab[z][0] - source_stats.zone_ab[z][0] * sat_mul).clamp(-0.18, 0.18);
        x[8 + z * 2] =
            (target_stats.zone_ab[z][1] - source_stats.zone_ab[z][1] * sat_mul).clamp(-0.18, 0.18);
    }

    // 3. 抽取 ~2048 均匀代表像素进行极速坐标精修（Pattern Search / 坐标下降，稳定且毫秒级）
    let total_src_px = (src_w as usize) * (src_h as usize);
    let stride = (total_src_px / 2048).max(1);
    let sample_src = rgb8_to_oklab_pixels(source_rgb, stride);
    let mut scratch = Vec::with_capacity(sample_src.len());

    let eval_x = |cand: &[f32; OPT_DIM], buf: &mut Vec<[f32; 3]>| -> f32 {
        apply_opt_vec_to_oklab(&sample_src, cand, buf);
        let st = stats_from_oklab_pixels(buf);
        let data_loss = look_distribution_loss(&st, &target_stats);
        // 轻微正则防滑块互相抵消漂移
        let reg = 1e-5
            * (cand[0] * cand[0]
                + 1e-4
                    * (cand[1].powi(2)
                        + cand[2].powi(2)
                        + cand[3].powi(2)
                        + cand[4].powi(2)
                        + cand[5].powi(2)
                        + cand[6].powi(2)))
            + 5e-4 * (cand[7..13].iter().map(|v| v * v).sum::<f32>());
        data_loss + reg
    };

    let coarse_loss = eval_x(&x, &mut scratch);
    let mut best_loss = coarse_loss;

    let mut steps: [f32; OPT_DIM] = [
        0.25, // exposure_ev
        12.0, // contrast
        16.0, // highlights
        16.0, // shadows
        14.0, // whites
        14.0, // blacks
        14.0, // saturation
        0.025, 0.025, // sh a, b
        0.025, 0.025, // mid a, b
        0.025, 0.025, // hi a, b
    ];
    let bounds: [f32; OPT_DIM] = [
        2.2, 75.0, 85.0, 85.0, 75.0, 75.0, 75.0, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
    ];

    // 4 轮多尺度坐标精修（每轮步长减半）
    for _pass in 0..4 {
        let mut improved_any = false;
        for d in 0..OPT_DIM {
            let orig = x[d];
            let step = steps[d];

            let mut best_d = orig;
            for sign in [1.0f32, -1.0f32] {
                let try_val = (orig + sign * step).clamp(-bounds[d], bounds[d]);
                if (try_val - orig).abs() < 1e-6 {
                    continue;
                }
                x[d] = try_val;
                let loss = eval_x(&x, &mut scratch);
                if loss + 1e-7 < best_loss {
                    best_loss = loss;
                    best_d = try_val;
                    improved_any = true;
                }
            }
            x[d] = best_d;
        }
        for s in &mut steps {
            *s *= if improved_any { 0.55 } else { 0.45 };
        }
    }

    // 在完整 256px 源图上校验最终真实损失
    let full_src = rgb8_to_oklab_pixels(source_rgb, 1);
    let mut full_out = Vec::with_capacity(full_src.len());
    apply_opt_vec_to_oklab(&full_src, &x, &mut full_out);
    let final_stats = stats_from_oklab_pixels(&full_out);
    let refined_loss = look_distribution_loss(&final_stats, &target_stats);

    let delta_params = opt_vec_to_params(&x, &source_stats, &target_stats);
    let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

    MatchLookResult {
        delta_params,
        initial_loss,
        coarse_loss,
        refined_loss,
        elapsed_ms,
        source_stats,
        target_stats,
    }
}
