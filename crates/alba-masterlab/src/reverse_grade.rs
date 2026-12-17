//! 大师成片逆向调色反演与风格基因杂交。
//!
//! 反演与套用共用**同一个真实末段** [`alba_pipeline::finish::Finish`]（曝光、反差、高光、阴影、
//! 白位、黑位、鲜艳度、饱和度、8 色 HSL、三向色轮 + 默认 AgX 映射）：
//! - 成对（源图 + 参考成片）：源图缩到 ~192 px 的线性样本，每次候选参数都用 `Finish` 实际渲染，
//!   与参考图比 OkLab 距离，坐标下降 + 自适应步长；返回的 [`ReversedGradeReport::residual_delta_e`]
//!   就是用 `Finish` 回套源图后的真实平均误差（另给 CIEDE2000）。
//! - 单图（只有参考成片）：先把参考图“中性化”成一张普通照片的样子（黑白场、中间调、
//!   色偏、整体色度按自然照片分布拉回），再反解出 `Finish` 默认渲染下得到这张中性图的线性源，
//!   最后用同一个优化器求“中性图 → 参考图”的配方。深黑场参考图的黑位不会被推高，
//!   `paired = false`，不给回套误差。
//!
//! 另外从参考图提取 5 色主色板（OkLab K-means）。

use alba_color::matrix;
use alba_model::{
    AlbaEditRecipe, AlbaError, ColorDomain, ColorGrading, EditAuthor, Extra, GlobalWhiteboxParams,
    GradeWheel, HslBand, ImageF32, RecipeId, Result,
};
use alba_pipeline::finish::Finish;
use glam::{Mat3, Vec2, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::util::{
    MonoCurve, OkLab, Y2020, blur_plane, percentile, proxy, resample_area, srgb_decode,
    srgb_encode, to_linear_rec2020,
};

/// 8 个色相扇区中心（度），与 `alba-pipeline` 末段 HSL 一致：红、橙、黄、绿、青、蓝、紫、品。
pub const HUE_CENTERS_DEG: [f32; 8] = [28.0, 55.0, 100.0, 145.0, 195.0, 260.0, 300.0, 340.0];
/// 扇区中文名。
pub const BAND_NAMES: [&str; 8] = ["红", "橙", "黄", "绿", "青", "蓝", "紫", "品"];
const KNOTS: usize = 7;
const NEUTRAL_C: f32 = 0.03;

/// 色相所在相邻两个扇区及其线性权重。
pub(crate) fn band_weights(h_deg: f32) -> [(usize, f32); 2] {
    let c = HUE_CENTERS_DEG;
    let mut h = h_deg.rem_euclid(360.0);
    if h < c[0] {
        h += 360.0;
    }
    for i in 0..8 {
        let a = c[i];
        let b = if i == 7 { c[0] + 360.0 } else { c[i + 1] };
        if h >= a && h < b {
            let t = (h - a) / (b - a);
            return [(i, 1.0 - t), ((i + 1) % 8, t)];
        }
    }
    [(7, 1.0), (0, 0.0)]
}

fn grade_weights(l: f32) -> [f32; 3] {
    let t = l.clamp(0.0, 1.0);
    [(1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t), t * t]
}

// ───────────────────────────── 真实末段渲染 ─────────────────────────────

/// 显示编码 sRGB ⇄ 线性 Rec.2020 ⇄ OkLab 的共用换算。
struct Space {
    ok: OkLab,
    srgb_to_2020: Mat3,
    to_srgb: Mat3,
}

impl Space {
    fn new() -> Self {
        Self {
            ok: OkLab::new(),
            srgb_to_2020: matrix::srgb().inverse(),
            to_srgb: matrix::srgb(),
        }
    }
    /// `Finish` 输出（sRGB 编码 0…1）→ 显示线性 Rec.2020。
    fn decode(&self, e: &[f32; 4]) -> Vec3 {
        self.srgb_to_2020 * Vec3::new(srgb_decode(e[0]), srgb_decode(e[1]), srgb_decode(e[2]))
    }
    fn lab_of_encoded(&self, e: &[f32; 4]) -> Vec3 {
        self.ok.lab_of(self.decode(e).max(Vec3::ZERO))
    }
    fn hex_of_lab(&self, lab: Vec3) -> String {
        let s = (self.to_srgb * self.ok.rgb_of(lab))
            .map(|v| (srgb_encode(v).clamp(0.0, 1.0) * 255.0).round());
        format!("#{:02X}{:02X}{:02X}", s.x as u8, s.y as u8, s.z as u8)
    }
}

fn to_px4(img: &ImageF32) -> Vec<[f32; 4]> {
    img.data
        .par_chunks(3)
        .map(|c| [c[0], c[1], c[2], 1.0])
        .collect()
}

fn render_lab(g: &GlobalWhiteboxParams, src: &[[f32; 4]], sp: &Space) -> Vec<Vec3> {
    Finish::new(g)
        .cpu(src)
        .par_iter()
        .map(|e| sp.lab_of_encoded(e))
        .collect()
}

fn mean_de(a: &[Vec3], b: &[Vec3]) -> f32 {
    let s: f64 = a
        .par_iter()
        .zip(b.par_iter())
        .map(|(x, y)| (*x - *y).length() as f64)
        .sum();
    (s / a.len().max(1) as f64 * 100.0) as f32
}

/// 用配方的全局白盒参数经真实末段 [`Finish`]（含配方所选色调映射）渲染，
/// 输出显示线性 Rec.2020（即成片 sRGB 解码后的线性值）。
pub fn render_look(src: &ImageF32, recipe: &AlbaEditRecipe) -> Result<ImageF32> {
    let lin = to_linear_rec2020(src)?;
    let sp = Space::new();
    let enc = Finish::new(&recipe.global).cpu(&to_px4(&lin));
    let mut out = ImageF32::new(lin.width, lin.height, ColorDomain::LinearRec2020);
    out.data
        .par_chunks_mut(3)
        .zip(enc.par_iter())
        .for_each(|(o, e)| o.copy_from_slice(&sp.decode(e).to_array()));
    Ok(out)
}

// ───────────────────────────── CIEDE2000 ─────────────────────────────

fn cielab(v: Vec3) -> Vec3 {
    let xyz = matrix::xyz() * v.max(Vec3::ZERO);
    let f = |t: f32| {
        if t > 0.008_856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let (fx, fy, fz) = (f(xyz.x / 0.950_47), f(xyz.y), f(xyz.z / 1.088_83));
    Vec3::new(116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

/// CIEDE2000 色差（kL = kC = kH = 1）。
pub(crate) fn ciede2000(a: Vec3, b: Vec3) -> f32 {
    let (l1, a1, b1) = (a.x as f64, a.y as f64, a.z as f64);
    let (l2, a2, b2) = (b.x as f64, b.y as f64, b.z as f64);
    let c1 = a1.hypot(b1);
    let c2 = a2.hypot(b2);
    let cm = (c1 + c2) / 2.0;
    let g = 0.5 * (1.0 - (cm.powi(7) / (cm.powi(7) + 25f64.powi(7))).sqrt());
    let (a1p, a2p) = (a1 * (1.0 + g), a2 * (1.0 + g));
    let (c1p, c2p) = (a1p.hypot(b1), a2p.hypot(b2));
    let hp = |b: f64, a: f64| {
        if a == 0.0 && b == 0.0 {
            0.0
        } else {
            b.atan2(a).to_degrees().rem_euclid(360.0)
        }
    };
    let (h1p, h2p) = (hp(b1, a1p), hp(b2, a2p));
    let dl = l2 - l1;
    let dc = c2p - c1p;
    let mut dh = h2p - h1p;
    if c1p * c2p != 0.0 {
        if dh > 180.0 {
            dh -= 360.0;
        } else if dh < -180.0 {
            dh += 360.0;
        }
    } else {
        dh = 0.0;
    }
    let dhh = 2.0 * (c1p * c2p).sqrt() * (dh.to_radians() / 2.0).sin();
    let lm = (l1 + l2) / 2.0;
    let cmp = (c1p + c2p) / 2.0;
    let hm = if c1p * c2p == 0.0 {
        h1p + h2p
    } else if (h1p - h2p).abs() <= 180.0 {
        (h1p + h2p) / 2.0
    } else if h1p + h2p < 360.0 {
        (h1p + h2p + 360.0) / 2.0
    } else {
        (h1p + h2p - 360.0) / 2.0
    };
    let t = 1.0 - 0.17 * (hm - 30.0).to_radians().cos()
        + 0.24 * (2.0 * hm).to_radians().cos()
        + 0.32 * (3.0 * hm + 6.0).to_radians().cos()
        - 0.20 * (4.0 * hm - 63.0).to_radians().cos();
    let dtheta = 30.0 * (-((hm - 275.0) / 25.0).powi(2)).exp();
    let rc = 2.0 * (cmp.powi(7) / (cmp.powi(7) + 25f64.powi(7))).sqrt();
    let sl = 1.0 + 0.015 * (lm - 50.0).powi(2) / (20.0 + (lm - 50.0).powi(2)).sqrt();
    let sc = 1.0 + 0.045 * cmp;
    let sh = 1.0 + 0.015 * cmp * t;
    let rt = -(2.0 * dtheta).to_radians().sin() * rc;
    let (xl, xc, xh) = (dl / sl, dc / sc, dhh / sh);
    (xl * xl + xc * xc + xh * xh + rt * xc * xh).sqrt() as f32
}

fn mean_de2000(a: &[Vec3], b: &[Vec3], sp: &Space) -> f32 {
    let s: f64 = a
        .par_iter()
        .zip(b.par_iter())
        .map(|(x, y)| ciede2000(cielab(sp.ok.rgb_of(*x)), cielab(sp.ok.rgb_of(*y))) as f64)
        .sum();
    (s / a.len().max(1) as f64) as f32
}

// ───────────────────────────── 参数空间与坐标下降 ─────────────────────────────

/// 参数向量：0 曝光，1 反差，2 高光，3 阴影，4 白位，5 黑位，6 鲜艳度，7 饱和度，
/// 8..16 HSL 色相，16..24 HSL 色度，24..32 HSL 明度，32..40 阴影/中间调/高光/全局色轮 (x, y)。
const NP: usize = 40;
const HUE0: usize = 8;
const CHR0: usize = 16;
const LIT0: usize = 24;
const WHEEL0: usize = 32;

struct Bounds {
    lo: [f32; NP],
    hi: [f32; NP],
    step: [f32; NP],
    active: [bool; NP],
}

impl Bounds {
    fn new(band_share: &[f32; 8], unpaired: bool, blacks_hi: f32) -> Self {
        let mut lo = [0.0; NP];
        let mut hi = [0.0; NP];
        let mut step = [0.0; NP];
        let mut set = |i: usize, l: f32, h: f32, s: f32| {
            lo[i] = l;
            hi[i] = h;
            step[i] = s;
        };
        set(0, -3.0, 3.0, 0.25);
        set(1, -80.0, 80.0, 12.0);
        set(2, -100.0, 100.0, 15.0);
        set(3, -100.0, 100.0, 15.0);
        set(4, -80.0, 80.0, 12.0);
        // 黑位：严格限幅，避免把整片抬成乳白灰
        set(5, -60.0, blacks_hi, 8.0);
        set(6, -80.0, 80.0, 12.0);
        set(7, -100.0, 60.0, 12.0);
        for b in 0..8 {
            set(HUE0 + b, -30.0, 30.0, 5.0);
            set(CHR0 + b, -100.0, 80.0, 12.0);
            set(LIT0 + b, -80.0, 80.0, 12.0);
        }
        let wheel_max = if unpaired { 35.0 } else { 60.0 };
        for i in WHEEL0..NP {
            set(i, -wheel_max, wheel_max, 6.0);
        }
        let mut active = [true; NP];
        for b in 0..8 {
            // 画面里几乎没有的色相不参与拟合，留 0（克制、可解释）
            let on = band_share[b] >= 0.004;
            active[HUE0 + b] = on;
            active[CHR0 + b] = on;
            active[LIT0 + b] = on;
        }
        Self {
            lo,
            hi,
            step,
            active,
        }
    }
}

fn wheel_of(x: f32, y: f32) -> GradeWheel {
    GradeWheel {
        hue_deg: if x.hypot(y) < 1e-4 {
            0.0
        } else {
            y.atan2(x).to_degrees().rem_euclid(360.0)
        },
        chroma: x.hypot(y),
        luminance: 0.0,
        extra: Extra::new(),
    }
}

fn apply_theta(base: &GlobalWhiteboxParams, t: &[f32; NP]) -> GlobalWhiteboxParams {
    let mut g = base.clone();
    g.exposure_ev = t[0];
    g.contrast = t[1];
    g.highlights = t[2];
    g.shadows = t[3];
    g.whites = t[4];
    g.blacks = t[5];
    g.vibrance = t[6];
    g.saturation = t[7];
    for b in 0..8 {
        g.hsl[b].hue_shift_deg = t[HUE0 + b];
        g.hsl[b].chroma = t[CHR0 + b];
        g.hsl[b].lightness = t[LIT0 + b];
    }
    let cg = &mut g.color_grading;
    cg.shadows = wheel_of(t[WHEEL0], t[WHEEL0 + 1]);
    cg.midtones = wheel_of(t[WHEEL0 + 2], t[WHEEL0 + 3]);
    cg.highlights = wheel_of(t[WHEEL0 + 4], t[WHEEL0 + 5]);
    cg.global = wheel_of(t[WHEEL0 + 6], t[WHEEL0 + 7]);
    g
}

struct Fit {
    theta: [f32; NP],
    evals: usize,
}

/// 用真实 `Finish` 渲染做坐标下降。损失 = 平均 OkLab 距离 ×100 + 轻微的参数幅度惩罚。
fn optimize(
    src: &[[f32; 4]],
    target: &[Vec3],
    base: &GlobalWhiteboxParams,
    bounds: &Bounds,
    reg: f32,
    sp: &Space,
) -> Fit {
    let mut evals = 0usize;
    let mut loss = |t: &[f32; NP]| -> f32 {
        evals += 1;
        let g = apply_theta(base, t);
        let de = mean_de(&render_lab(&g, src, sp), target);
        let mut pen = 0.0;
        for i in 0..NP {
            let s = bounds.hi[i].abs().max(bounds.lo[i].abs()).max(1e-6);
            pen += (t[i] / s).powi(2);
        }
        // 正黑位额外惩罚：只有参考图确实有灰雾黑场时才值得抬
        pen += 2.0 * (t[5].max(0.0) / 25.0).powi(2);
        de + reg * pen
    };
    let mut t = [0.0f32; NP];
    // 曝光先做粗网格
    let mut best = loss(&t);
    for k in -12..=12 {
        let mut c = t;
        c[0] = k as f32 * 0.25;
        let l = loss(&c);
        if l < best {
            best = l;
            t = c;
        }
    }
    let mut step = bounds.step;
    for _sweep in 0..16 {
        let before = best;
        for i in 0..NP {
            if !bounds.active[i] || step[i] < bounds.step[i] * 0.02 {
                continue;
            }
            let mut moved = false;
            for dir in [1.0f32, -1.0] {
                let mut c = t;
                c[i] = (t[i] + dir * step[i]).clamp(bounds.lo[i], bounds.hi[i]);
                if c[i] == t[i] {
                    continue;
                }
                let l = loss(&c);
                if l < best {
                    best = l;
                    t = c;
                    moved = true;
                    // 顺着同一方向再走，步长放大
                    loop {
                        let mut c2 = t;
                        step[i] *= 1.6;
                        c2[i] = (t[i] + dir * step[i]).clamp(bounds.lo[i], bounds.hi[i]);
                        if c2[i] == t[i] {
                            break;
                        }
                        let l2 = loss(&c2);
                        if l2 < best {
                            best = l2;
                            t = c2;
                        } else {
                            step[i] /= 1.6;
                            break;
                        }
                    }
                    break;
                }
            }
            if !moved {
                step[i] *= 0.5;
            }
        }
        if before - best < 2e-3 {
            break;
        }
    }
    Fit { theta: t, evals }
}

// ───────────────────────────── 反演报告 ─────────────────────────────

/// 影调估计（滑块口径 −100…100）。`curve` 是由真实末段测得的“默认渲染明度 → 本配方渲染明度”。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToneEstimate {
    pub exposure_ev: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    /// 纯黑输入经本配方渲染后的成片明度（OkLab L，%）：深黑场接近 0
    pub black_lift_pct: f32,
    /// 极亮输入经本配方渲染后的成片明度（%）：<100 为高光滚降
    pub white_pct: f32,
    /// 7 点有效影调响应（x = 默认渲染 OkLab L，y = 本配方渲染 OkLab L）
    pub curve: Vec<[f32; 2]>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 一个色相扇区的反演结果。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BandEstimate {
    pub name: String,
    pub center_deg: f32,
    pub hue_shift_deg: f32,
    /// 色度 −100…100（−100 为完全去色）
    pub chroma: f32,
    pub lightness: f32,
    /// 该扇区像素占比
    pub pixel_share: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 细节、清晰度与颗粒估计。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DetailEstimate {
    /// 颗粒强度 0…100
    pub grain_amount: f32,
    /// 清晰度（中频局部反差）−100…100
    pub clarity: f32,
    /// 纹理（高频细节）−100…100
    pub texture: f32,
    /// 参考图高频噪声 σ（OkLab L 近似单位）
    pub noise_sigma_ref: f32,
    pub noise_sigma_src: Option<f32>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 逆向调色完整报告。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReversedGradeReport {
    /// 反演出的白盒配方（只用真实末段支持的全局参数）
    pub recipe: AlbaEditRecipe,
    pub tone: ToneEstimate,
    pub hsl_bands: Vec<BandEstimate>,
    pub color_grading: ColorGrading,
    pub detail: DetailEstimate,
    /// 是否有成对源图。单图估计为 false，且不给回套误差
    pub paired: bool,
    /// 成对时：用 `Finish` 把配方回套源图后与参考图的平均 OkLab 距离 ×100（真实回套误差）
    pub residual_delta_e: Option<f32>,
    /// 成对时：同一回套结果的平均 CIEDE2000
    pub residual_ciede2000: Option<f32>,
    /// 兼容旧字段，等于 `residual_delta_e`
    pub fit_delta_e: Option<f32>,
    /// 成对时：源图按默认参数渲染与参考图的平均 OkLab 距离 ×100（没调色时的差距）
    pub identity_delta_e: Option<f32>,
    /// 参考图 5 色主色板（按面积从大到小，#RRGGBB）
    pub palette_hex: Vec<String>,
    /// 主色板各色面积占比
    pub palette_share: Vec<f32>,
    /// 拟合时实际调用 `Finish` 的次数
    pub render_evals: usize,
    /// 中文可读摘要
    pub summary: String,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 逆向调色分析器。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeepReverseGrade {
    /// 主色板与细节统计代理图长边（像素）
    pub proxy_max_edge: u32,
    /// 真实渲染拟合样本长边（像素）
    pub fit_max_edge: u32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for DeepReverseGrade {
    fn default() -> Self {
        Self {
            proxy_max_edge: 768,
            fit_max_edge: 192,
            extra: Extra::new(),
        }
    }
}

fn l_plane(img: &ImageF32) -> Vec<f32> {
    img.data
        .par_chunks(3)
        .map(|c| Y2020.dot(Vec3::new(c[0], c[1], c[2])).max(0.0).cbrt())
        .collect()
}

/// 高频噪声 σ（MAD 稳健）、中频（清晰度）与细频（纹理）能量。
fn detail_stats(img: &ImageF32) -> (f32, f32, f32) {
    let (w, h) = (img.width as usize, img.height as usize);
    let l = l_plane(img);
    let b1 = blur_plane(&l, w, h, 1, 1, 1);
    let b4 = blur_plane(&l, w, h, 4, 4, 2);
    let b16 = blur_plane(&l, w, h, 16, 16, 2);
    let mut hf: Vec<f32> = l
        .par_iter()
        .zip(b1.par_iter())
        .map(|(a, b)| (a - b).abs())
        .collect();
    let sigma = percentile(&mut hf, 0.5) * 1.4826;
    let std = |x: &[f32], y: &[f32]| {
        let s: f64 = x
            .par_iter()
            .zip(y.par_iter())
            .map(|(a, b)| ((a - b) as f64).powi(2))
            .sum();
        (s / x.len().max(1) as f64).sqrt() as f32
    };
    (sigma, std(&b4, &b16), std(&b1, &b4))
}

fn band_share(labs: &[Vec3]) -> [f32; 8] {
    let mut s = [0.0f32; 8];
    for v in labs {
        let c = v.y.hypot(v.z);
        if c < NEUTRAL_C {
            continue;
        }
        for (i, w) in band_weights(v.z.atan2(v.y).to_degrees()) {
            s[i] += w;
        }
    }
    let n = labs.len().max(1) as f32;
    s.map(|x| x / n)
}

/// 5 色主色板：OkLab K-means（最远点初始化，确定性）。
fn palette(labs: &[Vec3], sp: &Space) -> (Vec<String>, Vec<f32>) {
    const K: usize = 5;
    let stride = (labs.len() / 20_000).max(1);
    let pts: Vec<Vec3> = labs.iter().step_by(stride).copied().collect();
    if pts.len() < K {
        return (Vec::new(), Vec::new());
    }
    let mut ls: Vec<f32> = pts.iter().map(|v| v.x).collect();
    let med = percentile(&mut ls, 0.5);
    let first = pts
        .iter()
        .min_by(|a, b| (a.x - med).abs().total_cmp(&(b.x - med).abs()))
        .copied()
        .unwrap_or(pts[0]);
    // 色度方向放大，让彩色簇不被明度淹没
    let d2 = |a: Vec3, b: Vec3| {
        let d = a - b;
        d.x * d.x + 2.0 * (d.y * d.y + d.z * d.z)
    };
    let mut cs = vec![first];
    while cs.len() < K {
        let far = pts
            .par_iter()
            .map(|p| cs.iter().map(|c| d2(*p, *c)).fold(f32::MAX, f32::min))
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |x| x.0);
        cs.push(pts[far]);
    }
    let mut count = [0usize; K];
    for _ in 0..15 {
        let assign: Vec<usize> = pts
            .par_iter()
            .map(|p| {
                (0..K)
                    .min_by(|&a, &b| d2(*p, cs[a]).total_cmp(&d2(*p, cs[b])))
                    .unwrap_or(0)
            })
            .collect();
        let mut sum = [Vec3::ZERO; K];
        count = [0usize; K];
        for (p, &a) in pts.iter().zip(&assign) {
            sum[a] += *p;
            count[a] += 1;
        }
        for k in 0..K {
            if count[k] > 0 {
                cs[k] = sum[k] / count[k] as f32;
            }
        }
    }
    let mut order: Vec<usize> = (0..K).filter(|&k| count[k] > 0).collect();
    order.sort_by(|&a, &b| count[b].cmp(&count[a]));
    let n = pts.len() as f32;
    (
        order.iter().map(|&k| sp.hex_of_lab(cs[k])).collect(),
        order.iter().map(|&k| count[k] as f32 / n).collect(),
    )
}

/// 线性插值（xs 递增），两端按端段斜率外推。
fn interp(pts: &[[f32; 2]], x: f32) -> f32 {
    match pts.len() {
        0 => x,
        1 => pts[0][1] + (x - pts[0][0]),
        n => {
            let i = pts.partition_point(|p| p[0] <= x).clamp(1, n - 1);
            let (a, b) = (pts[i - 1], pts[i]);
            let t = (x - a[0]) / (b[0] - a[0]).max(1e-6);
            a[1] + (b[1] - a[1]) * t
        }
    }
}

fn knots_from(f: impl Fn(f32) -> f32) -> Vec<[f32; 2]> {
    let mut pts: Vec<[f32; 2]> = (0..KNOTS)
        .map(|i| {
            let x = i as f32 / (KNOTS - 1) as f32;
            [x, f(x).clamp(0.0, 1.5)]
        })
        .collect();
    for i in 1..KNOTS {
        pts[i][1] = pts[i][1].max(pts[i - 1][1]);
    }
    pts
}

/// 用灰阶斜坡实测配方的影调响应。
fn measure_tone(g: &GlobalWhiteboxParams, sp: &Space) -> ToneEstimate {
    let mut ramp: Vec<[f32; 4]> = vec![[0.0, 0.0, 0.0, 1.0]];
    for i in 0..=240 {
        let v = 2f32.powf(-14.0 + i as f32 * 18.0 / 240.0);
        ramp.push([v, v, v, 1.0]);
    }
    let mut def = g.clone();
    def.exposure_ev = 0.0;
    def.contrast = 0.0;
    def.highlights = 0.0;
    def.shadows = 0.0;
    def.whites = 0.0;
    def.blacks = 0.0;
    let ld: Vec<f32> = render_lab(&def, &ramp, sp).iter().map(|v| v.x).collect();
    let lr: Vec<f32> = render_lab(g, &ramp, sp).iter().map(|v| v.x).collect();
    let mut pairs: Vec<[f32; 2]> = ld.iter().zip(&lr).map(|(&a, &b)| [a, b]).collect();
    pairs.sort_by(|a, b| a[0].total_cmp(&b[0]));
    pairs.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-5);
    ToneEstimate {
        exposure_ev: g.exposure_ev,
        contrast: g.contrast,
        highlights: g.highlights,
        shadows: g.shadows,
        whites: g.whites,
        blacks: g.blacks,
        black_lift_pct: lr[0] * 100.0,
        white_pct: lr[lr.len() - 1] * 100.0,
        curve: knots_from(|x| interp(&pairs, x)),
        extra: Extra::new(),
    }
}

/// 单图：把参考图“中性化”为普通照片的显示 OkLab（黑白场、中间调、反差、色偏、色度拉回自然分布）。
fn neutralize(lab_r: &[Vec3]) -> (Vec<Vec3>, f32) {
    let mut l: Vec<f32> = lab_r.iter().map(|v| v.x).collect();
    let p005 = percentile(&mut l, 0.005);
    let p25 = percentile(&mut l, 0.25);
    let p50 = percentile(&mut l, 0.5);
    let p75 = percentile(&mut l, 0.75);
    let p995 = percentile(&mut l, 0.995);
    // 黑场：深黑参考不动；灰雾黑场拉回到 0.04 以内
    let b2 = if p005 < 0.06 {
        p005
    } else {
        0.03 + (p005 - 0.06) * 0.1
    };
    // 白场：已接近满白不动；灰压的白场向 0.97 拉回 70%
    let w2 = if p995 > 0.92 {
        p995
    } else {
        p995 + (0.97 - p995) * 0.7
    };
    // 中间调向自然照片的 0.58 靠 35%，四分位距向 0.26 靠 40%
    let m2 = p50 + (0.58 - p50) * 0.35;
    let iqr = (p75 - p25).max(1e-3);
    let iqr2 = iqr + (0.26 - iqr) * 0.4;
    let lo = (m2 - iqr2 * (p50 - p25) / iqr).max(b2 + 0.01);
    let hi = (m2 + iqr2 * (p75 - p50) / iqr)
        .min(w2 - 0.01)
        .max(lo + 0.02);
    let mut pts = vec![
        [0.0, 0.0],
        [p005, b2],
        [p25, lo],
        [p50, m2.clamp(lo, hi)],
        [p75, hi],
        [p995, w2],
        [1.2, 1.2 + w2 - p995],
    ];
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-4);
    for i in 1..pts.len() {
        pts[i][1] = pts[i][1].max(pts[i - 1][1]);
    }
    // 分区色偏：近中性像素的 ab 均值
    let mut acc = [Vec2::ZERO; 3];
    let mut wsum = [0.0f32; 3];
    for v in lab_r {
        let c = v.y.hypot(v.z);
        let wn = (1.0 - c / (2.5 * NEUTRAL_C)).max(0.0).powi(2);
        if wn <= 0.0 {
            continue;
        }
        let gw = grade_weights(v.x);
        for z in 0..3 {
            acc[z] += Vec2::new(v.y, v.z) * gw[z] * wn;
            wsum[z] += gw[z] * wn;
        }
    }
    let n = lab_r.len().max(1) as f32;
    let cast: [Vec2; 3] = std::array::from_fn(|z| {
        if wsum[z] > 0.002 * n {
            let c = acc[z] / wsum[z];
            c.clamp_length_max(0.05)
        } else {
            Vec2::ZERO
        }
    });
    // 整体色度
    let (mut cs, mut cn) = (0.0f64, 0usize);
    for v in lab_r {
        let c = v.y.hypot(v.z);
        if c > NEUTRAL_C {
            cs += c as f64;
            cn += 1;
        }
    }
    let k = if cn > lab_r.len() / 50 {
        (0.075 / (cs / cn as f64) as f32).sqrt().clamp(0.75, 1.35)
    } else {
        1.0
    };
    let out = lab_r
        .par_iter()
        .map(|v| {
            let gw = grade_weights(v.x);
            let off = cast[0] * gw[0] + cast[1] * gw[1] + cast[2] * gw[2];
            let ab = (Vec2::new(v.y, v.z) - off) * k;
            Vec3::new(interp(&pts, v.x).clamp(0.0, 1.0), ab.x, ab.y)
        })
        .collect();
    (out, p005)
}

/// 反解线性源：使默认末段渲染结果逼近给定的显示 OkLab。
fn invert_default_render(
    target: &[Vec3],
    base: &GlobalWhiteboxParams,
    sp: &Space,
) -> Vec<[f32; 4]> {
    let want: Vec<Vec3> = target
        .par_iter()
        .map(|l| sp.ok.rgb_of(*l).max(Vec3::splat(1e-5)))
        .collect();
    let mut src: Vec<[f32; 4]> = want.iter().map(|v| v.extend(1.0).to_array()).collect();
    let fin = Finish::new(base);
    for _ in 0..24 {
        let out = fin.cpu(&src);
        src.par_iter_mut()
            .zip(out.par_iter())
            .zip(want.par_iter())
            .for_each(|((s, e), w)| {
                let got = sp.decode(e).max(Vec3::splat(1e-5));
                let r = (*w / got).clamp(Vec3::splat(0.25), Vec3::splat(4.0));
                for c in 0..3 {
                    s[c] = (s[c] * r[c].powf(0.8)).clamp(0.0, 64.0);
                }
            });
    }
    src
}

impl DeepReverseGrade {
    /// 用默认设置分析参考成片；`source_hint` 为同一画面的未调色源图（任意尺寸，自动缩到同尺寸）。
    pub fn analyze(
        reference: &ImageF32,
        source_hint: Option<&ImageF32>,
    ) -> Result<ReversedGradeReport> {
        Self::default().run(reference, source_hint)
    }

    pub fn run(
        &self,
        reference: &ImageF32,
        source_hint: Option<&ImageF32>,
    ) -> Result<ReversedGradeReport> {
        let sp = Space::new();
        let ref_lin = to_linear_rec2020(reference)?;
        let src_lin = source_hint.map(to_linear_rec2020).transpose()?;
        let fit_ref = proxy(&ref_lin, self.fit_max_edge.max(32));
        let lab_r: Vec<Vec3> = fit_ref
            .data
            .par_chunks(3)
            .map(|c| sp.ok.lab_of(Vec3::new(c[0], c[1], c[2]).max(Vec3::ZERO)))
            .collect();
        let mut recipe = AlbaEditRecipe::new(
            alba_model::AssetId::default(),
            RecipeId::new("reverse-grade"),
        );
        let base = recipe.global.clone();
        let mut report = ReversedGradeReport {
            paired: src_lin.is_some(),
            ..Default::default()
        };
        // 黑位上限：成对时按参考图如实拟合；单图时只有参考图黑场确有灰雾才允许抬黑
        let (src_px, blacks_hi): (Vec<[f32; 4]>, f32) = match &src_lin {
            Some(src) => (
                to_px4(&resample_area(src, fit_ref.width, fit_ref.height)),
                30.0,
            ),
            None => {
                let (neutral, black_l) = neutralize(&lab_r);
                let hi = ((black_l - 0.06) / 0.12 * 15.0).clamp(0.0, 15.0);
                (invert_default_render(&neutral, &base, &sp), hi)
            }
        };
        let shares = band_share(&render_lab(&base, &src_px, &sp));
        let bounds = Bounds::new(&shares, src_lin.is_none(), blacks_hi);
        let reg = if src_lin.is_some() { 0.04 } else { 0.25 };
        let fit = optimize(&src_px, &lab_r, &base, &bounds, reg, &sp);
        report.render_evals = fit.evals;
        recipe.global = apply_theta(&base, &fit.theta);
        let fitted = render_lab(&recipe.global, &src_px, &sp);
        if src_lin.is_some() {
            let residual = mean_de(&fitted, &lab_r);
            report.residual_delta_e = Some(residual);
            report.fit_delta_e = Some(residual);
            report.residual_ciede2000 = Some(mean_de2000(&fitted, &lab_r, &sp));
            report.identity_delta_e = Some(mean_de(&render_lab(&base, &src_px, &sp), &lab_r));
        }
        report.tone = measure_tone(&recipe.global, &sp);
        report.hsl_bands = (0..8)
            .map(|i| BandEstimate {
                name: BAND_NAMES[i].into(),
                center_deg: HUE_CENTERS_DEG[i],
                hue_shift_deg: recipe.global.hsl[i].hue_shift_deg,
                chroma: recipe.global.hsl[i].chroma,
                lightness: recipe.global.hsl[i].lightness,
                pixel_share: shares[i],
                extra: Extra::new(),
            })
            .collect();
        report.color_grading = recipe.global.color_grading.clone();
        // 主色板与细节：较大的代理图
        let pal_img = proxy(&ref_lin, self.proxy_max_edge.max(64));
        let pal_lab: Vec<Vec3> = pal_img
            .data
            .par_chunks(3)
            .map(|c| sp.ok.lab_of(Vec3::new(c[0], c[1], c[2]).max(Vec3::ZERO)))
            .collect();
        (report.palette_hex, report.palette_share) = palette(&pal_lab, &sp);
        let (sr, cr, tr) = detail_stats(&pal_img);
        report.detail = match &src_lin {
            Some(src) => {
                let sp_img = resample_area(src, pal_img.width, pal_img.height);
                let (ss, cs, ts) = detail_stats(&sp_img);
                let excess = (sr * sr - ss * ss).max(0.0).sqrt();
                DetailEstimate {
                    grain_amount: (excess * 2000.0).clamp(0.0, 100.0),
                    clarity: ((cr / cs.max(1e-6) - 1.0) * 100.0).clamp(-60.0, 60.0),
                    texture: ((tr / ts.max(1e-6) - 1.0) * 100.0).clamp(-60.0, 60.0),
                    noise_sigma_ref: sr,
                    noise_sigma_src: Some(ss),
                    extra: Extra::new(),
                }
            }
            None => DetailEstimate {
                grain_amount: ((sr - 0.004).max(0.0) * 1500.0).clamp(0.0, 60.0),
                noise_sigma_ref: sr,
                ..Default::default()
            },
        };
        recipe.global.clarity = report.detail.clarity;
        recipe.global.texture = report.detail.texture;
        recipe.effects.grain_amount = report.detail.grain_amount;
        report.summary = summarize(&report);
        if let Ok(v) = serde_json::to_value(&report.tone).map(round_json) {
            recipe
                .global
                .extra
                .insert("masterlab_tone_estimate".into(), v);
        }
        recipe.extra.insert(
            "masterlab_palette".into(),
            serde_json::Value::from(report.palette_hex.clone()),
        );
        recipe.label = if report.paired {
            "逆向调色 · 成对反演".into()
        } else {
            "逆向调色 · 单图估计".into()
        };
        recipe.provenance.author = EditAuthor::MatchLook;
        recipe.provenance.tool = format!("alba-masterlab {}", env!("CARGO_PKG_VERSION"));
        recipe.provenance.note = report.summary.clone();
        report.recipe = recipe;
        Ok(report)
    }
}

/// 侧车里的估计值保留 4 位小数（短小数读回逐位一致）。
fn round_json(v: serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    match v {
        Value::Number(n) => n
            .as_f64()
            .filter(|_| !n.is_i64() && !n.is_u64())
            .map_or(Value::Number(n), |f| Value::from((f * 1e4).round() / 1e4)),
        Value::Array(a) => Value::Array(a.into_iter().map(round_json).collect()),
        Value::Object(o) => Value::Object(o.into_iter().map(|(k, v)| (k, round_json(v))).collect()),
        other => other,
    }
}

fn hue_name(h: f32) -> &'static str {
    let [(i, wi), (j, _)] = band_weights(h);
    if wi >= 0.5 {
        BAND_NAMES[i]
    } else {
        BAND_NAMES[j]
    }
}

fn summarize(r: &ReversedGradeReport) -> String {
    let t = &r.tone;
    let g = &r.recipe.global;
    let mut s = format!(
        "{}：曝光 {:+.2} EV，反差 {:+.0}，高光 {:+.0}，阴影 {:+.0}，白位 {:+.0}，黑位 {:+.0}（成片黑场 {:.1}%）；鲜艳度 {:+.0}，饱和度 {:+.0}。",
        if r.paired {
            "成对反演"
        } else {
            "单图估计"
        },
        t.exposure_ev,
        t.contrast,
        t.highlights,
        t.shadows,
        t.whites,
        t.blacks,
        t.black_lift_pct,
        g.vibrance,
        g.saturation
    );
    for (name, w) in [
        ("阴影", &r.color_grading.shadows),
        ("中间调", &r.color_grading.midtones),
        ("高光", &r.color_grading.highlights),
        ("整体", &r.color_grading.global),
    ] {
        if w.chroma >= 4.0 {
            s += &format!(
                "{name}偏{}（{:.0}°，色度 {:.0}）；",
                hue_name(w.hue_deg),
                w.hue_deg,
                w.chroma
            );
        }
    }
    let mut notes: Vec<String> = Vec::new();
    for b in &r.hsl_bands {
        if b.pixel_share < 0.01 {
            continue;
        }
        if b.hue_shift_deg.abs() >= 3.0 {
            notes.push(format!("{}色相 {:+.0}°", b.name, b.hue_shift_deg));
        }
        if b.chroma.abs() >= 8.0 {
            notes.push(format!("{}色度 {:+.0}", b.name, b.chroma));
        }
        if b.lightness.abs() >= 8.0 {
            notes.push(format!("{}明度 {:+.0}", b.name, b.lightness));
        }
    }
    if !notes.is_empty() {
        s += &format!("HSL：{}。", notes.join("，"));
    }
    if !r.palette_hex.is_empty() {
        s += &format!("主色板 {}。", r.palette_hex.join(" "));
    }
    if let (Some(f), Some(i)) = (r.residual_delta_e, r.identity_delta_e) {
        s += &format!(
            "用真实末段回套源图的误差 ΔE_ok {f:.2}（CIEDE2000 {:.2}；不调色时 {i:.2}）。",
            r.residual_ciede2000.unwrap_or(0.0)
        );
    } else {
        s += "没有源图，这是按参考图影调与色彩分布估计的风格配方，没有可核对的回套误差。";
    }
    s
}

// ───────────────────────────── 风格基因杂交 ─────────────────────────────

/// 杂交权重：影调、色彩、细节三组独立权重，长度等于亲本数；留空为等权。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CrossbreedWeights {
    pub tone_weights: Vec<f32>,
    pub color_weights: Vec<f32>,
    pub detail_weights: Vec<f32>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 2–4 份配方按通道权重杂交成新白盒配方。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LookCrossbreeder {
    #[serde(flatten)]
    pub extra: Extra,
}

fn norm_weights(w: &[f32], n: usize, what: &str) -> Result<Vec<f32>> {
    if w.is_empty() {
        return Ok(vec![1.0 / n as f32; n]);
    }
    if w.len() != n {
        return Err(AlbaError::Unsupported(format!(
            "{what} 有 {} 个，亲本有 {n} 个",
            w.len()
        )));
    }
    let s: f32 = w.iter().map(|v| v.max(0.0)).sum();
    if s <= 0.0 {
        return Err(AlbaError::Unsupported(format!("{what} 全为 0")));
    }
    Ok(w.iter().map(|v| v.max(0.0) / s).collect())
}

fn wavg(w: &[f32], f: impl Fn(usize) -> f32) -> f32 {
    w.iter().enumerate().map(|(i, wi)| wi * f(i)).sum()
}

fn curve_avg(curves: &[&Vec<[f32; 2]>], w: &[f32]) -> Vec<[f32; 2]> {
    if curves.iter().all(|c| c.is_empty()) {
        return Vec::new();
    }
    let fs: Vec<Option<MonoCurve>> = curves.iter().map(|c| MonoCurve::new(c)).collect();
    knots_from(|x| {
        wavg(w, |i| match &fs[i] {
            Some(c) => c.eval(x),
            None => x,
        })
    })
}

fn wheel_avg(ws: &[&GradeWheel], w: &[f32]) -> GradeWheel {
    let v: Vec2 = ws
        .iter()
        .zip(w)
        .map(|(g, wi)| {
            let r = g.hue_deg.to_radians();
            Vec2::new(r.cos(), r.sin()) * g.chroma * *wi
        })
        .sum();
    GradeWheel {
        hue_deg: if v.length() < 1e-6 {
            0.0
        } else {
            v.y.atan2(v.x).to_degrees().rem_euclid(360.0)
        },
        chroma: v.length(),
        luminance: wavg(w, |i| ws[i].luminance),
        extra: ws[0].extra.clone(),
    }
}

fn fnv(text: &str) -> u32 {
    text.bytes().fold(0x811c_9dc5u32, |h, b| {
        (h ^ b as u32).wrapping_mul(0x0100_0193)
    })
}

impl LookCrossbreeder {
    /// 杂交：影调（曝光/反差/高光/阴影/白黑/曲线）、色彩（白平衡/鲜艳度/饱和度/HSL/色轮）、
    /// 细节（纹理/清晰度/去雾/降噪锐化/暗角颗粒）各按自己的权重加权。
    pub fn crossbreed(
        &self,
        parents: &[AlbaEditRecipe],
        weights: &CrossbreedWeights,
    ) -> Result<AlbaEditRecipe> {
        let n = parents.len();
        if !(2..=4).contains(&n) {
            return Err(AlbaError::Unsupported(format!(
                "杂交需要 2–4 份亲本配方，收到 {n} 份"
            )));
        }
        let tw = norm_weights(&weights.tone_weights, n, "影调权重")?;
        let cw = norm_weights(&weights.color_weights, n, "色彩权重")?;
        let dw = norm_weights(&weights.detail_weights, n, "细节权重")?;
        let g: Vec<&GlobalWhiteboxParams> = parents.iter().map(|p| &p.global).collect();
        let tag = format!(
            "{}|{tw:?}|{cw:?}|{dw:?}",
            parents
                .iter()
                .map(|p| p.recipe_id.as_str())
                .collect::<Vec<_>>()
                .join("+")
        );
        let mut child = parents[0].branch(RecipeId::new(format!(
            "{}-cross-{:08x}",
            parents[0].recipe_id,
            fnv(&tag)
        )));
        let c = &mut child.global;
        // 影调
        c.exposure_ev = wavg(&tw, |i| g[i].exposure_ev);
        c.contrast = wavg(&tw, |i| g[i].contrast);
        c.highlights = wavg(&tw, |i| g[i].highlights);
        c.shadows = wavg(&tw, |i| g[i].shadows);
        c.whites = wavg(&tw, |i| g[i].whites);
        c.blacks = wavg(&tw, |i| g[i].blacks);
        c.tone_curve.luma = curve_avg(
            &g.iter().map(|x| &x.tone_curve.luma).collect::<Vec<_>>(),
            &tw,
        );
        c.tone_curve.red = curve_avg(
            &g.iter().map(|x| &x.tone_curve.red).collect::<Vec<_>>(),
            &cw,
        );
        c.tone_curve.green = curve_avg(
            &g.iter().map(|x| &x.tone_curve.green).collect::<Vec<_>>(),
            &cw,
        );
        c.tone_curve.blue = curve_avg(
            &g.iter().map(|x| &x.tone_curve.blue).collect::<Vec<_>>(),
            &cw,
        );
        let lead = (0..n).max_by(|&a, &b| tw[a].total_cmp(&tw[b])).unwrap_or(0);
        c.tone_mapper = g[lead].tone_mapper.clone();
        // 色彩：色温按倒数色温（mired）平均
        let temps: Vec<(f32, f32)> = (0..n)
            .filter_map(|i| g[i].temperature_k.map(|t| (cw[i], 1e6 / t.max(1.0))))
            .collect();
        c.temperature_k = if temps.is_empty() {
            None
        } else {
            let s: f32 = temps.iter().map(|t| t.0).sum();
            let m = temps.iter().map(|t| t.0 * t.1).sum::<f32>() / s.max(1e-6);
            Some(1e6 / m)
        };
        c.tint = if g.iter().all(|x| x.tint.is_none()) {
            None
        } else {
            Some(wavg(&cw, |i| g[i].tint.unwrap_or(0.0)))
        };
        c.vibrance = wavg(&cw, |i| g[i].vibrance);
        c.saturation = wavg(&cw, |i| g[i].saturation);
        for b in 0..8 {
            c.hsl[b] = HslBand {
                hue_shift_deg: wavg(&cw, |i| g[i].hsl[b].hue_shift_deg),
                chroma: wavg(&cw, |i| g[i].hsl[b].chroma),
                lightness: wavg(&cw, |i| g[i].hsl[b].lightness),
                extra: g[0].hsl[b].extra.clone(),
            };
        }
        let cg = |f: fn(&ColorGrading) -> &GradeWheel| {
            wheel_avg(
                &g.iter().map(|x| f(&x.color_grading)).collect::<Vec<_>>(),
                &cw,
            )
        };
        c.color_grading.shadows = cg(|x| &x.shadows);
        c.color_grading.midtones = cg(|x| &x.midtones);
        c.color_grading.highlights = cg(|x| &x.highlights);
        c.color_grading.global = cg(|x| &x.global);
        c.color_grading.balance = wavg(&cw, |i| g[i].color_grading.balance);
        c.color_grading.blending = wavg(&cw, |i| g[i].color_grading.blending);
        // 细节
        c.texture = wavg(&dw, |i| g[i].texture);
        c.clarity = wavg(&dw, |i| g[i].clarity);
        c.dehaze = wavg(&dw, |i| g[i].dehaze);
        let d = &mut child.detail;
        d.luminance_denoise = wavg(&dw, |i| parents[i].detail.luminance_denoise);
        d.color_denoise = wavg(&dw, |i| parents[i].detail.color_denoise);
        d.sharpen_amount = wavg(&dw, |i| parents[i].detail.sharpen_amount);
        d.sharpen_radius = wavg(&dw, |i| parents[i].detail.sharpen_radius);
        d.sharpen_detail = wavg(&dw, |i| parents[i].detail.sharpen_detail);
        d.sharpen_masking = wavg(&dw, |i| parents[i].detail.sharpen_masking);
        let e = &mut child.effects;
        e.vignette_amount = wavg(&dw, |i| parents[i].effects.vignette_amount);
        e.vignette_midpoint = wavg(&dw, |i| parents[i].effects.vignette_midpoint);
        e.vignette_roundness = wavg(&dw, |i| parents[i].effects.vignette_roundness);
        e.vignette_feather = wavg(&dw, |i| parents[i].effects.vignette_feather);
        e.vignette_highlights = wavg(&dw, |i| parents[i].effects.vignette_highlights);
        e.grain_amount = wavg(&dw, |i| parents[i].effects.grain_amount);
        e.grain_size = wavg(&dw, |i| parents[i].effects.grain_size);
        e.grain_roughness = wavg(&dw, |i| parents[i].effects.grain_roughness);
        child.label = format!(
            "杂交：{}",
            parents
                .iter()
                .map(|p| if p.label.is_empty() {
                    p.recipe_id.as_str().to_string()
                } else {
                    p.label.clone()
                })
                .collect::<Vec<_>>()
                .join(" × ")
        );
        child.provenance.author = EditAuthor::Preset;
        child.provenance.tool = format!("alba-masterlab {}", env!("CARGO_PKG_VERSION"));
        child.provenance.note = format!("影调权重 {tw:?}；色彩权重 {cw:?}；细节权重 {dw:?}");
        child.extra.insert(
            "masterlab_parents".into(),
            serde_json::Value::from(
                parents
                    .iter()
                    .map(|p| p.recipe_id.as_str().to_string())
                    .collect::<Vec<_>>(),
            ),
        );
        Ok(child)
    }
}

/// 一个派生美学流派变体。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LookVariant {
    pub name: String,
    pub description: String,
    pub recipe: AlbaEditRecipe,
    #[serde(flatten)]
    pub extra: Extra,
}

fn wheel(hue_deg: f32, chroma: f32) -> GradeWheel {
    GradeWheel {
        hue_deg,
        chroma,
        luminance: 0.0,
        extra: Extra::new(),
    }
}

fn band(r: &mut AlbaEditRecipe, i: usize, hue: f32, chroma: f32, light: f32) {
    let b = &mut r.global.hsl[i];
    b.hue_shift_deg += hue;
    b.chroma = (b.chroma + chroma).clamp(-100.0, 100.0);
    b.lightness = (b.lightness + light).clamp(-100.0, 100.0);
}

/// 由一份配方派生 6 个截然不同的美学流派变体（都是它的分支）。
/// 只用真实末段的全局滑块，不叠加线性域曲线，回套任何原片都不会整体发灰。
pub fn generate_six_look_variants(base: &AlbaEditRecipe) -> Vec<LookVariant> {
    type Shape = fn(&mut AlbaEditRecipe);
    let styles: [(&str, &str, Shape); 6] = [
        (
            "胶片暖调",
            "轻哑光黑位、高光琥珀、阴影微青、轻颗粒",
            |r| {
                let g = &mut r.global;
                g.contrast -= 12.0;
                g.highlights -= 15.0;
                g.blacks += 10.0;
                g.saturation -= 8.0;
                g.color_grading.highlights = wheel(65.0, 18.0);
                g.color_grading.shadows = wheel(205.0, 10.0);
                r.effects.grain_amount += 25.0;
                band(r, 1, 4.0, 0.0, 0.0);
            },
        ),
        (
            "电影青橙",
            "阴影青、高光橙、绿植转青去色、肤色加浓",
            |r| {
                let g = &mut r.global;
                g.contrast += 18.0;
                g.color_grading.shadows = wheel(200.0, 30.0);
                g.color_grading.highlights = wheel(55.0, 24.0);
                band(r, 3, 20.0, -35.0, 0.0);
                band(r, 5, -8.0, 0.0, 0.0);
                band(r, 1, 0.0, 12.0, 0.0);
                band(r, 2, -6.0, 0.0, 0.0);
            },
        ),
        (
            "北欧清冷",
            "降色温、整体去饱和、压高光提阴影的低反差冷调",
            |r| {
                let g = &mut r.global;
                g.temperature_k = g.temperature_k.map(|t| (t - 700.0).max(2000.0));
                g.color_grading.global = wheel(235.0, 10.0);
                g.saturation -= 25.0;
                g.highlights -= 20.0;
                g.shadows += 20.0;
                g.contrast -= 10.0;
            },
        ),
        (
            "高调空气感",
            "提亮、低反差、阴影打开、肤色与天空提亮",
            |r| {
                let g = &mut r.global;
                g.exposure_ev += 0.5;
                g.contrast -= 25.0;
                g.shadows += 35.0;
                g.whites += 15.0;
                g.vibrance += 10.0;
                g.saturation -= 10.0;
                band(r, 1, 0.0, -5.0, 10.0);
                band(r, 5, 0.0, -10.0, 12.0);
            },
        ),
        (
            "暗调情绪",
            "压暗、强反差、深蓝阴影、去饱和与暗角",
            |r| {
                let g = &mut r.global;
                g.exposure_ev -= 0.4;
                g.contrast += 30.0;
                g.blacks -= 20.0;
                g.highlights -= 25.0;
                g.saturation -= 20.0;
                g.clarity += 20.0;
                g.color_grading.shadows = wheel(250.0, 18.0);
                g.color_grading.highlights = wheel(45.0, 8.0);
                r.effects.vignette_amount -= 30.0;
            },
        ),
        (
            "银盐黑白",
            "全去色、高反差、清晰度与颗粒",
            |r| {
                let g = &mut r.global;
                g.saturation = -100.0;
                g.vibrance = 0.0;
                g.contrast += 25.0;
                g.clarity += 15.0;
                r.effects.grain_amount += 35.0;
            },
        ),
    ];
    styles
        .iter()
        .enumerate()
        .map(|(i, (name, desc, f))| {
            let mut r = base.branch(RecipeId::new(format!("{}-look{}", base.recipe_id, i + 1)));
            f(&mut r);
            r.label = name.to_string();
            r.provenance.author = EditAuthor::Preset;
            r.provenance.tool = format!("alba-masterlab {}", env!("CARGO_PKG_VERSION"));
            r.provenance.note = desc.to_string();
            LookVariant {
                name: name.to_string(),
                description: desc.to_string(),
                recipe: r,
                extra: Extra::new(),
            }
        })
        .collect()
}
