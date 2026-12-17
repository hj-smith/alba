//! 全景接片：投影（平面 / 圆柱）→ Shi-Tomasi 角点 → 归一化 8×8 Patch 描述子 → Lowe 比率 + 互为最近邻 →
//! RANSAC（平移 / 相似 / 单应）→ 以中间张为基准链式累积 → 重叠区中位数增益补偿（逐通道）→
//! 多频段（拉普拉斯金字塔）/ 羽化 / 硬接缝融合 → 最大内接矩形自动裁黑边。
use crate::plane::{Plane, luma, median_in_place, sample_rgb, solve_linear};
use crate::{Rect, crop};
use alba_model::{AlbaError, ImageF32, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Projection {
    /// 平面：适合扫描翻拍、平移拍摄或视角很窄的接片。
    Planar,
    /// 圆柱：原地转身拍摄的水平全景；`focal_px` 为像素焦距（None 时取长边，约 53° 视角）。
    Cylindrical { focal_px: Option<f32> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MotionModel {
    Translation,
    /// 平移 + 旋转 + 等比缩放（手持微旋转）。
    Similarity,
    /// 完整单应（8 自由度）。
    Homography,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlendMode {
    /// 多频段融合：低频大范围过渡、高频窄接缝，`levels` 为金字塔层数（None 自动）。
    MultiBand { levels: Option<u32> },
    /// 按到图像边缘距离线性羽化。
    Feather,
    /// 不融合，每个像素取离自身边缘最远的那张（用于对比 / 调试接缝）。
    Hard,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanoOptions {
    pub projection: Projection,
    pub model: MotionModel,
    /// 每张图最多保留的角点数。
    pub max_features: usize,
    /// Lowe 比率测试阈值（最近 / 次近距离）。
    pub ratio: f32,
    /// RANSAC 内点重投影阈值（像素）。
    pub ransac_threshold: f32,
    /// 按重叠区中位数自动拉齐各张曝光（逐通道，顺带拉齐白平衡差）。
    pub gain_compensation: bool,
    pub blend: BlendMode,
    /// 裁到全覆盖的最大内接矩形，去掉上下（及两端）黑边。
    pub crop: bool,
    /// 基准张；None = 中间那张（畸变最小）。
    pub reference: Option<usize>,
}

impl Default for PanoOptions {
    fn default() -> Self {
        Self {
            projection: Projection::Planar,
            model: MotionModel::Similarity,
            max_features: 2000,
            ratio: 0.8,
            ransac_threshold: 2.0,
            gain_compensation: true,
            blend: BlendMode::MultiBand { levels: None },
            crop: true,
            reference: None,
        }
    }
}

/// 一张输入在结果中的位置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Placement {
    /// 3×3 行主序矩阵：投影后图像坐标（平面投影即原图像素坐标）→ 输出像素坐标。
    pub matrix: [f64; 9],
    /// 曝光补偿增益（RGB）。
    pub gain: [f32; 3],
    /// 与前一张的匹配数与 RANSAC 内点数（第一张为 0）。
    pub matches: usize,
    pub inliers: usize,
}

impl Placement {
    /// 相似 / 单应模型里的旋转角（度）。
    pub fn rotation_deg(&self) -> f64 {
        self.matrix[3].atan2(self.matrix[0]).to_degrees()
    }
}

#[derive(Debug, Clone)]
pub struct PanoResult {
    pub image: ImageF32,
    pub reference: usize,
    pub placements: Vec<Placement>,
    /// 裁切矩形（在未裁切画布坐标里）；未裁切时为 None。
    pub crop: Option<Rect>,
    /// 未裁切画布尺寸。
    pub canvas: (u32, u32),
    /// 圆柱投影使用的像素焦距。
    pub focal_px: Option<f32>,
}

/// 由 35 mm 等效焦距与像素尺寸换算像素焦距（按对角线 43.27 mm）。
pub fn focal_px_from_35mm(focal_35mm: f32, width: u32, height: u32) -> f32 {
    let diag = ((width as f32).powi(2) + (height as f32).powi(2)).sqrt();
    focal_35mm / 43.266_6 * diag
}

// ---------------------------------------------------------------- 3×3 矩阵

type M3 = [f64; 9];
const ID: M3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

fn mul(a: &M3, b: &M3) -> M3 {
    let mut r = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            r[i * 3 + j] = (0..3).map(|k| a[i * 3 + k] * b[k * 3 + j]).sum();
        }
    }
    r
}

fn inv(m: &M3) -> M3 {
    let [a, b, c, d, e, f, g, h, i] = *m;
    let co = [
        e * i - f * h,
        -(b * i - c * h),
        b * f - c * e,
        -(d * i - f * g),
        a * i - c * g,
        -(a * f - c * d),
        d * h - e * g,
        -(a * h - b * g),
        a * e - b * d,
    ];
    let det = a * co[0] + b * co[3] + c * co[6];
    co.map(|v| v / det)
}

#[inline]
pub(crate) fn apply(m: &M3, x: f64, y: f64) -> (f64, f64) {
    let w = m[6] * x + m[7] * y + m[8];
    (
        (m[0] * x + m[1] * y + m[2]) / w,
        (m[3] * x + m[4] * y + m[5]) / w,
    )
}

fn translate(tx: f64, ty: f64) -> M3 {
    [1.0, 0.0, tx, 0.0, 1.0, ty, 0.0, 0.0, 1.0]
}

// ---------------------------------------------------------------- 投影

#[derive(Debug, Clone, Copy)]
struct Proj {
    focal: Option<f64>,
    cx: f64,
    cy: f64,
    ox: f64,
    oy: f64,
    w: usize,
    h: usize,
    pw: usize,
    ph: usize,
}

impl Proj {
    fn new(w: usize, h: usize, projection: Projection) -> Proj {
        let (cx, cy) = ((w as f64 - 1.0) / 2.0, (h as f64 - 1.0) / 2.0);
        match projection {
            Projection::Planar => Proj {
                focal: None,
                cx,
                cy,
                ox: 0.0,
                oy: 0.0,
                w,
                h,
                pw: w,
                ph: h,
            },
            Projection::Cylindrical { focal_px } => {
                let f = focal_px.unwrap_or(w.max(h) as f32) as f64;
                let ox = f * (cx / f).atan();
                Proj {
                    focal: Some(f),
                    cx,
                    cy,
                    ox,
                    oy: cy,
                    w,
                    h,
                    pw: (2.0 * ox).ceil() as usize + 1,
                    ph: h,
                }
            }
        }
    }

    /// 投影坐标 → 原图像素坐标。
    #[inline]
    fn unproject(&self, x: f64, y: f64) -> (f64, f64) {
        match self.focal {
            None => (x, y),
            Some(f) => {
                let t = (x - self.ox) / f;
                (self.cx + f * t.tan(), self.cy + (y - self.oy) / t.cos())
            }
        }
    }

    /// 原图像素坐标 → 投影坐标。
    #[inline]
    fn project(&self, u: f64, v: f64) -> (f64, f64) {
        match self.focal {
            None => (u, v),
            Some(f) => {
                let du = u - self.cx;
                (
                    f * (du / f).atan() + self.ox,
                    f * (v - self.cy) / (du * du + f * f).sqrt() + self.oy,
                )
            }
        }
    }

    #[inline]
    fn inside(&self, u: f64, v: f64) -> bool {
        u >= 0.0 && v >= 0.0 && u <= (self.w - 1) as f64 && v <= (self.h - 1) as f64
    }

    /// 原图边界一圈采样点（投影后用于求包围盒）。
    fn border(&self) -> Vec<(f64, f64)> {
        let (w, h) = ((self.w - 1) as f64, (self.h - 1) as f64);
        let mut pts = Vec::new();
        let n = 32;
        for k in 0..=n {
            let t = k as f64 / n as f64;
            pts.extend([(t * w, 0.0), (t * w, h), (0.0, t * h), (w, t * h)]);
        }
        pts.into_iter().map(|(u, v)| self.project(u, v)).collect()
    }
}

// ---------------------------------------------------------------- 特征

const DESC: usize = 8;
const DESC_STEP: f32 = 2.5;
const BORDER: f32 = 14.0;

#[derive(Clone)]
struct Feature {
    x: f32,
    y: f32,
    desc: [f32; DESC * DESC],
}

/// Shi-Tomasi 最小特征值角点 + 网格均布 + 抛物线亚像素 + 归一化 Patch 描述子。
fn detect(p: &Plane, mask: &Plane, max_features: usize) -> Vec<Feature> {
    let s = p.blur(1.0);
    let (gx, gy) = s.gradients();
    let sm = |f: &(dyn Fn(usize) -> f32 + Sync)| {
        Plane {
            w: p.w,
            h: p.h,
            data: (0..p.data.len()).into_par_iter().map(f).collect(),
        }
        .blur(1.5)
    };
    let ixx = sm(&|i| gx.data[i] * gx.data[i]);
    let iyy = sm(&|i| gy.data[i] * gy.data[i]);
    let ixy = sm(&|i| gx.data[i] * gy.data[i]);
    let resp = Plane {
        w: p.w,
        h: p.h,
        data: (0..p.data.len())
            .into_par_iter()
            .map(|i| {
                let (a, b, c) = (ixx.data[i], ixy.data[i], iyy.data[i]);
                0.5 * (a + c) - (0.25 * (a - c) * (a - c) + b * b).sqrt()
            })
            .collect(),
    };
    let ok = |x: f32, y: f32| {
        x >= BORDER
            && y >= BORDER
            && x <= p.w as f32 - 1.0 - BORDER
            && y <= p.h as f32 - 1.0 - BORDER
            && [
                (-1.0, -1.0),
                (1.0, -1.0),
                (-1.0, 1.0),
                (1.0, 1.0),
                (0.0, 0.0),
            ]
            .iter()
            .all(|(a, b)| mask.sample(x + a * BORDER, y + b * BORDER) > 0.99)
    };
    let max_r = resp.data.par_iter().copied().reduce(|| 0.0, f32::max);
    let thr = (max_r * 0.002).max(1e-12);
    let mut cands: Vec<(f32, f32, f32)> = (2..p.h.saturating_sub(2))
        .into_par_iter()
        .flat_map_iter(|y| {
            let resp = &resp;
            (2..p.w - 2).filter_map(move |x| {
                let v = resp.at(x, y);
                if v < thr {
                    return None;
                }
                for dy in -2isize..=2 {
                    for dx in -2isize..=2 {
                        if (dx, dy) != (0, 0) {
                            let o = resp.at((x as isize + dx) as usize, (y as isize + dy) as usize);
                            // 平台区按扫描序取第一个，避免同值重复
                            if o > v || (o == v && (dy < 0 || (dy == 0 && dx < 0))) {
                                return None;
                            }
                        }
                    }
                }
                let par = |m: f32, c: f32, pl: f32| {
                    let d = m - 2.0 * c + pl;
                    if d.abs() > 1e-12 {
                        (0.5 * (m - pl) / d).clamp(-0.5, 0.5)
                    } else {
                        0.0
                    }
                };
                let sx = par(resp.at(x - 1, y), v, resp.at(x + 1, y));
                let sy = par(resp.at(x, y - 1), v, resp.at(x, y + 1));
                Some((x as f32 + sx, y as f32 + sy, v))
            })
        })
        .filter(|&(x, y, _)| ok(x, y))
        .collect();
    cands.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then(a.1.total_cmp(&b.1))
            .then(a.0.total_cmp(&b.0))
    });
    let cap = 4usize;
    let cell = ((p.w * p.h * cap) as f32 / max_features.max(1) as f32)
        .sqrt()
        .max(8.0);
    let gw = (p.w as f32 / cell).ceil() as usize + 1;
    let gh = (p.h as f32 / cell).ceil() as usize + 1;
    let mut occ = vec![0usize; gw * gh];
    let mut keep = Vec::new();
    for c in cands {
        let k = (c.1 / cell) as usize * gw + (c.0 / cell) as usize;
        if occ[k] < cap {
            occ[k] += 1;
            keep.push(c);
            if keep.len() >= max_features {
                break;
            }
        }
    }
    let d = p.blur(2.0);
    keep.par_iter()
        .filter_map(|&(x, y, _)| {
            let mut desc = [0.0f32; DESC * DESC];
            for j in 0..DESC {
                for i in 0..DESC {
                    desc[j * DESC + i] = d.sample(
                        x + (i as f32 - 3.5) * DESC_STEP,
                        y + (j as f32 - 3.5) * DESC_STEP,
                    );
                }
            }
            let mean = desc.iter().sum::<f32>() / desc.len() as f32;
            desc.iter_mut().for_each(|v| *v -= mean);
            let norm = desc.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm < 1e-6 {
                return None;
            }
            desc.iter_mut().for_each(|v| *v /= norm);
            Some(Feature { x, y, desc })
        })
        .collect()
}

#[inline]
fn dot(a: &[f32; DESC * DESC], b: &[f32; DESC * DESC]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn best_two(f: &Feature, set: &[Feature]) -> (usize, f32, f32) {
    let (mut bi, mut b1, mut b2) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (j, g) in set.iter().enumerate() {
        let d = dot(&f.desc, &g.desc);
        if d > b1 {
            b2 = b1;
            b1 = d;
            bi = j;
        } else if d > b2 {
            b2 = d;
        }
    }
    (bi, b1, b2)
}

/// Lowe 比率测试 + 互为最近邻。描述子为单位向量，距离² = 2 − 2·点积。
fn match_features(a: &[Feature], b: &[Feature], ratio: f32) -> Vec<(usize, usize)> {
    if a.len() < 2 || b.len() < 2 {
        return Vec::new();
    }
    let back: Vec<usize> = b.par_iter().map(|f| best_two(f, a).0).collect();
    a.par_iter()
        .enumerate()
        .filter_map(|(i, f)| {
            let (j, d1, d2) = best_two(f, b);
            let (e1, e2) = (2.0 - 2.0 * d1, 2.0 - 2.0 * d2);
            (e1 < ratio * ratio * e2 && back[j] == i).then_some((i, j))
        })
        .collect()
}

// ---------------------------------------------------------------- RANSAC

type Pt = (f64, f64);

fn fit(model: MotionModel, src: &[Pt], dst: &[Pt]) -> Option<M3> {
    let n = src.len() as f64;
    match model {
        MotionModel::Translation => {
            let tx = src.iter().zip(dst).map(|(s, d)| d.0 - s.0).sum::<f64>() / n;
            let ty = src.iter().zip(dst).map(|(s, d)| d.1 - s.1).sum::<f64>() / n;
            Some(translate(tx, ty))
        }
        MotionModel::Similarity => {
            let ms = src
                .iter()
                .fold((0.0, 0.0), |a, p| (a.0 + p.0 / n, a.1 + p.1 / n));
            let md = dst
                .iter()
                .fold((0.0, 0.0), |a, p| (a.0 + p.0 / n, a.1 + p.1 / n));
            let (mut a, mut b, mut nn) = (0.0, 0.0, 0.0);
            for (s, d) in src.iter().zip(dst) {
                let (sx, sy, dx, dy) = (s.0 - ms.0, s.1 - ms.1, d.0 - md.0, d.1 - md.1);
                a += sx * dx + sy * dy;
                b += sx * dy - sy * dx;
                nn += sx * sx + sy * sy;
            }
            if nn < 1e-9 {
                return None;
            }
            let (c, s) = (a / nn, b / nn);
            Some([
                c,
                -s,
                md.0 - (c * ms.0 - s * ms.1),
                s,
                c,
                md.1 - (s * ms.0 + c * ms.1),
                0.0,
                0.0,
                1.0,
            ])
        }
        MotionModel::Homography => {
            // Hartley 归一化 + h33 = 1 的最小二乘 DLT
            let norm = |pts: &[Pt]| {
                let m = pts
                    .iter()
                    .fold((0.0, 0.0), |a, p| (a.0 + p.0 / n, a.1 + p.1 / n));
                let d = pts
                    .iter()
                    .map(|p| ((p.0 - m.0).powi(2) + (p.1 - m.1).powi(2)).sqrt())
                    .sum::<f64>()
                    / n;
                let s = if d > 1e-12 {
                    std::f64::consts::SQRT_2 / d
                } else {
                    1.0
                };
                [s, 0.0, -s * m.0, 0.0, s, -s * m.1, 0.0, 0.0, 1.0]
            };
            let (ts, td) = (norm(src), norm(dst));
            let mut ata = vec![0.0; 64];
            let mut atb = vec![0.0; 8];
            for (s, d) in src.iter().zip(dst) {
                let (x, y) = apply(&ts, s.0, s.1);
                let (u, v) = apply(&td, d.0, d.1);
                let rows = [
                    ([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y], u),
                    ([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y], v),
                ];
                for (r, rhs) in rows {
                    for i in 0..8 {
                        atb[i] += r[i] * rhs;
                        for j in 0..8 {
                            ata[i * 8 + j] += r[i] * r[j];
                        }
                    }
                }
            }
            let h = solve_linear(ata, atb)?;
            let hn = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0];
            let m = mul(&inv(&td), &mul(&hn, &ts));
            let m = m.map(|v| v / m[8]);
            (m[0] * m[4] - m[1] * m[3] > 0.0).then_some(m)
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn inliers(m: &M3, src: &[Pt], dst: &[Pt], thr: f64) -> Vec<bool> {
    src.iter()
        .zip(dst)
        .map(|(s, d)| {
            let (x, y) = apply(m, s.0, s.1);
            (x - d.0).powi(2) + (y - d.1).powi(2) <= thr * thr
        })
        .collect()
}

/// 有明显旋转/视差的手持序列。这里只估计几何，不引入接片的亮度补偿或接缝。
pub(crate) fn stack_homography(reference: &Plane, moving: &Plane, limit: f32) -> Option<M3> {
    let (w, h) = (reference.w, reference.h);
    let features = |p: &Plane| {
        let mut small = p.clone();
        let mut scale = 1.;
        while small.w.max(small.h) > 2400 {
            small = small.downsample();
            scale *= 2.;
        }
        let mask = Plane::filled(small.w, small.h, 1.);
        let mut f = detect(&small.map(|v| v.max(0.).sqrt()), &mask, 2400);
        for pt in &mut f {
            pt.x *= scale;
            pt.y *= scale;
        }
        f
    };
    let (a, b) = rayon::join(|| features(reference), || features(moving));
    let (src, dst): (Vec<_>, Vec<_>) = match_features(&a, &b, 0.8)
        .into_iter()
        .map(|(i, j)| {
            (
                (a[i].x as f64, a[i].y as f64),
                (b[j].x as f64, b[j].y as f64),
            )
        })
        .unzip();
    let (m, good) = ransac(
        MotionModel::Homography,
        &src,
        &dst,
        (w.max(h) as f64 / 1000.).max(1.5),
    )?;
    if good.iter().filter(|&&v| v).count() < 16 {
        return None;
    }
    let cx = w as f64 * 0.5;
    let cy = h as f64 * 0.5;
    let (x, y) = apply(&m, cx, cy);
    if (x - cx).abs().max((y - cy).abs()) > limit as f64 {
        return None;
    }
    for (x, y) in [(0., 0.), (2. * cx, 0.), (0., 2. * cy), (2. * cx, 2. * cy)] {
        let (u, v) = apply(&m, x, y);
        if !u.is_finite() || !v.is_finite() || (u - x).abs().max((v - y).abs()) > 2. * limit as f64
        {
            return None;
        }
    }
    Some(m)
}

/// RANSAC：返回 src → dst 的模型与内点标记。
fn ransac(model: MotionModel, src: &[Pt], dst: &[Pt], thr: f64) -> Option<(M3, Vec<bool>)> {
    let k = match model {
        MotionModel::Translation => 1,
        MotionModel::Similarity => 2,
        MotionModel::Homography => 4,
    };
    let n = src.len();
    if n < k + 2 {
        return None;
    }
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ n as u64);
    let mut best: Option<(M3, usize)> = None;
    let mut iters = 4000usize;
    let mut it = 0;
    while it < iters {
        it += 1;
        let mut idx = Vec::with_capacity(k);
        while idx.len() < k {
            let i = (rng.next() % n as u64) as usize;
            if !idx.contains(&i) {
                idx.push(i);
            }
        }
        let s: Vec<Pt> = idx.iter().map(|&i| src[i]).collect();
        let d: Vec<Pt> = idx.iter().map(|&i| dst[i]).collect();
        let Some(m) = fit(model, &s, &d) else {
            continue;
        };
        let cnt = inliers(&m, src, dst, thr).iter().filter(|&&b| b).count();
        if best.as_ref().is_none_or(|b| cnt > b.1) {
            best = Some((m, cnt));
            let w = cnt as f64 / n as f64;
            let need = (1.0f64 - 0.9999).ln() / (1.0 - w.powi(k as i32)).max(1e-12).ln();
            iters = iters.min(need.ceil().max(50.0) as usize);
        }
    }
    let (mut m, _) = best?;
    let mut inl = inliers(&m, src, dst, thr);
    for _ in 0..3 {
        let s: Vec<Pt> = src
            .iter()
            .zip(&inl)
            .filter(|p| *p.1)
            .map(|p| *p.0)
            .collect();
        let d: Vec<Pt> = dst
            .iter()
            .zip(&inl)
            .filter(|p| *p.1)
            .map(|p| *p.0)
            .collect();
        if s.len() < k {
            break;
        }
        m = fit(model, &s, &d)?;
        inl = inliers(&m, src, dst, thr);
    }
    Some((m, inl))
}

/// 一对重叠图的增益观测：(i, j, 重叠像素数, ln 中位数_i, ln 中位数_j)。
type GainObs = (usize, usize, f64, [f64; 3], [f64; 3]);

// ---------------------------------------------------------------- 渲染与融合

/// 一张图在画布上的子块：RGB 与"到原图边缘距离"权重（0 = 不覆盖）。
struct Layer {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    rgb: [Plane; 3],
    wt: Plane,
}

fn render_layer(img: &ImageF32, proj: &Proj, m: &M3, roi: (usize, usize, usize, usize)) -> Layer {
    let (x0, y0, w, h) = roi;
    let mi = inv(m);
    let (sw, sh) = (img.width as f64, img.height as f64);
    let mut rgb = [Plane::new(w, h), Plane::new(w, h), Plane::new(w, h)];
    let mut wt = Plane::new(w, h);
    let rows: Vec<(Vec<[f32; 3]>, Vec<f32>)> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut c = vec![[0.0f32; 3]; w];
            let mut ww = vec![0.0f32; w];
            for x in 0..w {
                let (px, py) = apply(&mi, (x0 + x) as f64, (y0 + y) as f64);
                let (u, v) = proj.unproject(px, py);
                if proj.inside(u, v) {
                    c[x] = sample_rgb(img, u as f32, v as f32);
                    ww[x] = (u + 0.5)
                        .min(sw - 0.5 - u)
                        .min(v + 0.5)
                        .min(sh - 0.5 - v)
                        .max(1e-3) as f32;
                }
            }
            (c, ww)
        })
        .collect();
    for (y, (c, ww)) in rows.into_iter().enumerate() {
        for x in 0..w {
            for (ch, plane) in rgb.iter_mut().enumerate() {
                plane.data[y * w + x] = c[x][ch];
            }
            wt.data[y * w + x] = ww[x];
        }
    }
    Layer {
        x0,
        y0,
        w,
        h,
        rgb,
        wt,
    }
}

/// 精确到 2 倍抽取的上采样：细层像素 x 对应粗层 x/2。
fn upsample(p: &Plane, w: usize, h: usize) -> Plane {
    let mut out = Plane::new(w, h);
    out.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = p.sample(x as f32 * 0.5, y as f32 * 0.5);
        }
    });
    out
}

/// Push-pull 外推：用覆盖区颜色平滑填满整块，避免金字塔在覆盖边缘产生假边。
fn push_pull(rgb: &[Plane; 3], cov: &Plane) -> [Plane; 3] {
    if cov.w <= 1 && cov.h <= 1 {
        return rgb.clone();
    }
    let premul: [Plane; 3] = [0, 1, 2].map(|c| Plane {
        w: cov.w,
        h: cov.h,
        data: rgb[c]
            .data
            .iter()
            .zip(&cov.data)
            .map(|(v, w)| v * w)
            .collect(),
    });
    let csum = cov.box_down();
    let coarse_cov = csum.map(|v| (v * 4.0).min(1.0));
    let coarse: [Plane; 3] = [0, 1, 2].map(|c| {
        let p = premul[c].box_down();
        Plane {
            w: p.w,
            h: p.h,
            data: p
                .data
                .iter()
                .zip(&csum.data)
                .map(|(v, s)| if *s > 0.0 { v / s } else { 0.0 })
                .collect(),
        }
    });
    let filled = push_pull(&coarse, &coarse_cov);
    [0, 1, 2].map(|c| {
        let up = upsample(&filled[c], cov.w, cov.h);
        Plane {
            w: cov.w,
            h: cov.h,
            data: (0..cov.data.len())
                .map(|i| cov.data[i] * rgb[c].data[i] + (1.0 - cov.data[i]) * up.data[i])
                .collect(),
        }
    })
}

/// 最大全覆盖内接矩形（直方图单调栈，O(W·H)）。
pub(crate) fn max_rect(cov: &[bool], w: usize, h: usize) -> Rect {
    let mut heights = vec![0usize; w];
    let mut best = (0usize, Rect::default());
    for y in 0..h {
        for x in 0..w {
            heights[x] = if cov[y * w + x] { heights[x] + 1 } else { 0 };
        }
        let mut stack: Vec<usize> = Vec::new();
        for x in 0..=w {
            let cur = if x < w { heights[x] } else { 0 };
            while let Some(&top) = stack.last() {
                if heights[top] <= cur {
                    break;
                }
                stack.pop();
                let hgt = heights[top];
                let left = stack.last().map_or(0, |&s| s + 1);
                let area = hgt * (x - left);
                if area > best.0 {
                    best = (
                        area,
                        Rect {
                            x: left as u32,
                            y: (y + 1 - hgt) as u32,
                            width: (x - left) as u32,
                            height: hgt as u32,
                        },
                    );
                }
            }
            stack.push(x);
        }
    }
    best.1
}

/// 在相邻帧的真实重叠带寻找累计色差最小的连续缝。路径沿短基线的法向推进。
fn seam(a: &Layer, b: &Layer, k: usize, pitch: usize, margin: usize, owner: &mut [(f32, usize)]) {
    let x0 = a.x0.max(b.x0);
    let y0 = a.y0.max(b.y0);
    let w = (a.x0 + a.w).min(b.x0 + b.w).saturating_sub(x0);
    let h = (a.y0 + a.h).min(b.y0 + b.h).saturating_sub(y0);
    if w == 0 || h == 0 {
        return;
    }
    let dx = (2 * b.x0 + b.w) as isize - (2 * a.x0 + a.w) as isize;
    let dy = (2 * b.y0 + b.h) as isize - (2 * a.y0 + a.h) as isize;
    let vertical = dx.abs() >= dy.abs();
    let (cols, rows, forward) = if vertical {
        (w, h, dx >= 0)
    } else {
        (h, w, dy >= 0)
    };
    let xy = |u: usize, v: usize| {
        if vertical {
            (x0 + u, y0 + v)
        } else {
            (x0 + v, y0 + u)
        }
    };
    let at = |l: &Layer, x: usize, y: usize| (y - l.y0) * l.w + x - l.x0;
    let mut back = vec![0i8; cols * rows];
    let mut prev = vec![0f32; cols];
    let mut cur = vec![0f32; cols];
    let mut spans = vec![None; rows];
    for v in 0..rows {
        for u in 0..cols {
            let (x, y) = xy(u, v);
            let (i, j) = (at(a, x, y), at(b, x, y));
            let edge = a.wt.data[i].min(b.wt.data[j]);
            let cost = if edge > 0. {
                let (lo, _) = spans[v].unwrap_or((u, u));
                spans[v] = Some((lo, u));
                let mut d = 0.;
                for c in 0..3 {
                    let (p, q) = (a.rgb[c].data[i], b.rgb[c].data[j]);
                    d += (p - q).abs() / (0.05 + p.abs() + q.abs());
                }
                d + 0.4 / (1. + edge)
            } else {
                4.
            };
            let mut best = u;
            if u > 0 && prev[u - 1] + 0.01 < prev[best] {
                best = u - 1;
            }
            if u + 1 < cols && prev[u + 1] + 0.01 < prev[best] {
                best = u + 1;
            }
            back[v * cols + u] = (best as isize - u as isize) as i8;
            cur[u] = prev[best] + cost + if best == u { 0. } else { 0.01 };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let mut cut = (0..cols)
        .min_by(|&i, &j| prev[i].total_cmp(&prev[j]))
        .unwrap();
    for v in (0..rows).rev() {
        if let Some((lo, hi)) = spans[v] {
            for u in lo..=hi {
                let (x, y) = xy(u, v);
                let p = &mut owner[y * pitch + x];
                if p.1 != k - 1 && p.1 != k {
                    continue;
                }
                let aw = a.wt.data[at(a, x, y)];
                let bw = b.wt.data[at(b, x, y)];
                // 接缝在两帧共同有效的内部行进。边缘没有足够的金字塔支持域时，
                // 保留距原图边界更远的采样，避免把推拉填充带回有效区域。
                if aw.min(bw) > margin as f32 {
                    *p = if (u >= cut) == forward {
                        (bw, k)
                    } else {
                        (aw, k - 1)
                    };
                }
            }
        }
        cut = cut.wrapping_add_signed(back[v * cols + cut] as isize);
    }
}

/// 接片。`frames` 须按拍摄顺序（相邻两张有重叠）排列，尺寸可以不同。
pub fn stitch(frames: &[ImageF32], opts: &PanoOptions) -> Result<PanoResult> {
    let n = frames.len();
    if n < 2 {
        return Err(AlbaError::Unsupported(format!(
            "接片至少需要 2 张，收到 {n}"
        )));
    }
    let reference = match opts.reference {
        Some(r) if r < n => r,
        Some(r) => {
            return Err(AlbaError::Unsupported(format!(
                "基准张下标 {r} 超出 {n} 张"
            )));
        }
        None => (n - 1) / 2,
    };
    let projs: Vec<Proj> = frames
        .iter()
        .map(|f| Proj::new(f.width as usize, f.height as usize, opts.projection))
        .collect();

    // 1. 投影后的感知亮度（gamma 2.2，让暗部纹理也能出角点）与有效掩膜 → 特征
    let feats: Vec<Vec<Feature>> = frames
        .par_iter()
        .zip(&projs)
        .map(|(f, pj)| {
            let y = luma(f);
            let mut p = Plane::new(pj.pw, pj.ph);
            let mut m = Plane::new(pj.pw, pj.ph);
            for yy in 0..pj.ph {
                for xx in 0..pj.pw {
                    let (u, v) = pj.unproject(xx as f64, yy as f64);
                    if pj.inside(u, v) {
                        p.data[yy * pj.pw + xx] =
                            y.sample(u as f32, v as f32).max(0.0).powf(1.0 / 2.2);
                        m.data[yy * pj.pw + xx] = 1.0;
                    }
                }
            }
            detect(&p, &m, opts.max_features)
        })
        .collect();

    // 2. 相邻两张匹配 + RANSAC：pair[i] 把第 i+1 张的投影坐标映射到第 i 张
    let mut pairs: Vec<(M3, usize, usize)> = Vec::with_capacity(n - 1);
    for i in 0..n - 1 {
        let (a, b) = (&feats[i], &feats[i + 1]);
        let mm = match_features(a, b, opts.ratio);
        let src: Vec<Pt> = mm
            .iter()
            .map(|&(_, j)| (b[j].x as f64, b[j].y as f64))
            .collect();
        let dst: Vec<Pt> = mm
            .iter()
            .map(|&(k, _)| (a[k].x as f64, a[k].y as f64))
            .collect();
        let Some((m, inl)) = ransac(opts.model, &src, &dst, opts.ransac_threshold as f64) else {
            return Err(AlbaError::Render(format!(
                "第 {} 与第 {} 张之间匹配不足（角点 {} / {}，匹配 {}），请确认两张有足够重叠",
                i + 1,
                i + 2,
                a.len(),
                b.len(),
                mm.len()
            )));
        };
        let ninl = inl.iter().filter(|&&b| b).count();
        if ninl < 8 {
            return Err(AlbaError::Render(format!(
                "第 {} 与第 {} 张之间只有 {ninl} 个一致匹配（共 {}），无法可靠定位",
                i + 1,
                i + 2,
                mm.len()
            )));
        }
        pairs.push((m, mm.len(), ninl));
    }

    // 3. 以基准张为原点链式累积
    let mut t = vec![ID; n];
    for i in reference + 1..n {
        t[i] = mul(&t[i - 1], &pairs[i - 1].0);
    }
    for i in (0..reference).rev() {
        t[i] = mul(&t[i + 1], &inv(&pairs[i].0));
    }
    let bounds: Vec<(f64, f64, f64, f64)> = (0..n)
        .map(|i| {
            projs[i].border().iter().fold(
                (
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                ),
                |b, &(x, y)| {
                    let (px, py) = apply(&t[i], x, y);
                    (b.0.min(px), b.1.min(py), b.2.max(px), b.3.max(py))
                },
            )
        })
        .collect();
    let minx = bounds
        .iter()
        .map(|b| b.0)
        .fold(f64::INFINITY, f64::min)
        .floor();
    let miny = bounds
        .iter()
        .map(|b| b.1)
        .fold(f64::INFINITY, f64::min)
        .floor();
    let maxx = bounds
        .iter()
        .map(|b| b.2)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    let maxy = bounds
        .iter()
        .map(|b| b.3)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    let src_px: f64 = frames
        .iter()
        .map(|f| f.width as f64 * f.height as f64)
        .sum();
    let (spanx, spany) = (maxx - minx + 1.0, maxy - miny + 1.0);
    if !(spanx.is_finite() && spany.is_finite()) || spanx * spany > src_px * 8.0 {
        let (cw, ch) = (spanx, spany);
        return Err(AlbaError::Render(format!(
            "接片变换退化（画布 {cw}×{ch} 远大于输入总面积），请改用平移 / 相似模型或检查拍摄顺序"
        )));
    }
    let (cw, ch) = (spanx as usize, spany as usize);
    let off = translate(-minx, -miny);
    let mats: Vec<M3> = t.iter().map(|m| mul(&off, m)).collect();

    // 4. 渲染每张到自己的画布子块
    let levels = match opts.blend {
        BlendMode::MultiBand { levels } => levels
            .map(|l| l as usize)
            .unwrap_or_else(|| ((cw.min(ch) as f64).log2().floor() as usize).saturating_sub(4))
            .clamp(1, 8),
        _ => 0,
    };
    let unit = 1usize << levels;
    let (pw, ph) = (cw.div_ceil(unit) * unit, ch.div_ceil(unit) * unit);
    let margin = 2 * unit;
    let mut layers: Vec<Layer> = (0..n)
        .into_par_iter()
        .map(|i| {
            let b = bounds[i];
            let x0 = ((b.0 - minx).floor() as usize).saturating_sub(margin) / unit * unit;
            let y0 = ((b.1 - miny).floor() as usize).saturating_sub(margin) / unit * unit;
            let x1 = (((b.2 - minx).ceil() as usize + margin + 1).div_ceil(unit) * unit).min(pw);
            let y1 = (((b.3 - miny).ceil() as usize + margin + 1).div_ceil(unit) * unit).min(ph);
            render_layer(&frames[i], &projs[i], &mats[i], (x0, y0, x1 - x0, y1 - y0))
        })
        .collect();

    // 5. 曝光增益：每对重叠区逐通道中位数，log 域最小二乘，基准张增益固定为 1
    let mut gains = vec![[1.0f32; 3]; n];
    if opts.gain_compensation {
        let mut obs: Vec<GainObs> = Vec::new();
        for i in 0..n {
            for j in i + 1..n {
                let (a, b) = (&layers[i], &layers[j]);
                let ox0 = a.x0.max(b.x0);
                let oy0 = a.y0.max(b.y0);
                let ox1 = (a.x0 + a.w).min(b.x0 + b.w);
                let oy1 = (a.y0 + a.h).min(b.y0 + b.h);
                if ox1 <= ox0 || oy1 <= oy0 {
                    continue;
                }
                let area = (ox1 - ox0) * (oy1 - oy0);
                let step = ((area as f64 / 200_000.0).sqrt().floor() as usize).max(1);
                let mut va: [Vec<f32>; 3] = Default::default();
                let mut vb: [Vec<f32>; 3] = Default::default();
                for y in (oy0..oy1).step_by(step) {
                    for x in (ox0..ox1).step_by(step) {
                        let ia = (y - a.y0) * a.w + (x - a.x0);
                        let ib = (y - b.y0) * b.w + (x - b.x0);
                        // 离各自边缘 2 px 以上，避开插值边界
                        if a.wt.data[ia] > 2.0 && b.wt.data[ib] > 2.0 {
                            for c in 0..3 {
                                va[c].push(a.rgb[c].data[ia]);
                                vb[c].push(b.rgb[c].data[ib]);
                            }
                        }
                    }
                }
                let cnt = va[0].len();
                if cnt < 64 {
                    continue;
                }
                let la = [0, 1, 2].map(|c| (median_in_place(&mut va[c]).max(1e-6) as f64).ln());
                let lb = [0, 1, 2].map(|c| (median_in_place(&mut vb[c]).max(1e-6) as f64).ln());
                obs.push((i, j, (cnt * step * step) as f64, la, lb));
            }
        }
        for c in 0..3 {
            let mut a = vec![0.0; n * n];
            let mut b = vec![0.0; n];
            let total: f64 = obs.iter().map(|o| o.2).sum::<f64>().max(1.0);
            for &(i, j, w, ref la, ref lb) in &obs {
                let w = w / total;
                a[i * n + i] += w;
                a[j * n + j] += w;
                a[i * n + j] -= w;
                a[j * n + i] -= w;
                b[i] += w * (lb[c] - la[c]);
                b[j] += w * (la[c] - lb[c]);
            }
            for k in 0..n {
                a[k * n + k] += 1e-9;
                a[reference * n + k] = 0.0;
                a[k * n + reference] = 0.0;
            }
            a[reference * n + reference] = 1.0;
            b[reference] = 0.0;
            if let Some(x) = solve_linear(a, b) {
                for k in 0..n {
                    gains[k][c] = x[k].exp() as f32;
                }
            }
        }
        layers.par_iter_mut().zip(&gains).for_each(|(l, g)| {
            for c in 0..3 {
                l.rgb[c].data.iter_mut().for_each(|v| *v *= g[c]);
            }
        });
    }

    // 6. 融合
    let mut cov = vec![false; pw * ph];
    for l in &layers {
        for y in 0..l.h {
            for x in 0..l.w {
                if l.wt.data[y * l.w + x] > 0.0 {
                    cov[(l.y0 + y) * pw + l.x0 + x] = true;
                }
            }
        }
    }
    // 每个画布像素离自身边缘最远的那张（硬接缝 / 多频段的接缝掩膜）
    let mut best = vec![(0.0f32, usize::MAX); pw * ph];
    for (k, l) in layers.iter().enumerate() {
        for y in 0..l.h {
            for x in 0..l.w {
                let v = l.wt.data[y * l.w + x];
                let p = (l.y0 + y) * pw + l.x0 + x;
                if v > best[p].0 {
                    best[p] = (v, k);
                }
            }
        }
    }
    if matches!(opts.blend, BlendMode::MultiBand { .. }) {
        for k in 1..layers.len() {
            seam(&layers[k - 1], &layers[k], k, pw, margin, &mut best);
        }
    }
    let mut canvas = [Plane::new(pw, ph), Plane::new(pw, ph), Plane::new(pw, ph)];
    match opts.blend {
        BlendMode::Hard => {
            for (k, l) in layers.iter().enumerate() {
                for y in 0..l.h {
                    for x in 0..l.w {
                        let p = (l.y0 + y) * pw + l.x0 + x;
                        if best[p].1 == k {
                            for c in 0..3 {
                                canvas[c].data[p] = l.rgb[c].data[y * l.w + x];
                            }
                        }
                    }
                }
            }
        }
        BlendMode::Feather => {
            let mut sw = Plane::new(pw, ph);
            for l in &layers {
                for y in 0..l.h {
                    for x in 0..l.w {
                        let i = y * l.w + x;
                        let p = (l.y0 + y) * pw + l.x0 + x;
                        let w = l.wt.data[i];
                        for c in 0..3 {
                            canvas[c].data[p] += w * l.rgb[c].data[i];
                        }
                        sw.data[p] += w;
                    }
                }
            }
            for c in 0..3 {
                canvas[c]
                    .data
                    .par_iter_mut()
                    .zip(&sw.data)
                    .for_each(|(v, w)| {
                        if *w > 0.0 {
                            *v /= w
                        }
                    });
            }
        }
        BlendMode::MultiBand { .. } => {
            let dims: Vec<(usize, usize)> = (0..=levels).map(|l| (pw >> l, ph >> l)).collect();
            let mut acc: Vec<[Plane; 3]> = dims
                .iter()
                .map(|&(w, h)| [Plane::new(w, h), Plane::new(w, h), Plane::new(w, h)])
                .collect();
            let mut accw: Vec<Plane> = dims.iter().map(|&(w, h)| Plane::new(w, h)).collect();
            for (k, l) in layers.iter().enumerate() {
                let covl = Plane {
                    w: l.w,
                    h: l.h,
                    data: l
                        .wt
                        .data
                        .iter()
                        .map(|&v| if v > 0.0 { 1.0 } else { 0.0 })
                        .collect(),
                };
                let mask = Plane {
                    w: l.w,
                    h: l.h,
                    data: (0..l.w * l.h)
                        .map(|i| {
                            let p = (l.y0 + i / l.w) * pw + l.x0 + i % l.w;
                            if best[p].1 == k { 1.0 } else { 0.0 }
                        })
                        .collect(),
                };
                let filled = push_pull(&l.rgb, &covl);
                let mut g: Vec<[Plane; 3]> = vec![filled];
                let mut mk: Vec<Plane> = vec![mask];
                for lv in 0..levels {
                    let next = [0, 1, 2].map(|c| g[lv][c].downsample());
                    g.push(next);
                    let nm = mk[lv].downsample();
                    mk.push(nm);
                }
                for lv in 0..=levels {
                    let (lw, lh) = (l.w >> lv, l.h >> lv);
                    let band: [Plane; 3] = if lv == levels {
                        g[lv].clone()
                    } else {
                        [0, 1, 2].map(|c| {
                            let up = upsample(&g[lv + 1][c], lw, lh);
                            Plane {
                                w: lw,
                                h: lh,
                                data: g[lv][c]
                                    .data
                                    .iter()
                                    .zip(&up.data)
                                    .map(|(a, b)| a - b)
                                    .collect(),
                            }
                        })
                    };
                    let (ox, oy) = (l.x0 >> lv, l.y0 >> lv);
                    let aw = dims[lv].0;
                    let m = &mk[lv];
                    for y in 0..lh {
                        for x in 0..lw {
                            let wv = m.data[y * lw + x];
                            if wv <= 0.0 {
                                continue;
                            }
                            let p = (oy + y) * aw + ox + x;
                            for c in 0..3 {
                                acc[lv][c].data[p] += wv * band[c].data[y * lw + x];
                            }
                            accw[lv].data[p] += wv;
                        }
                    }
                }
            }
            // 每层按权重归一；没有任何一张覆盖的位置用覆盖区外推填满（push-pull），
            // 重建时上采样就不会把画布外的 0 拖进有效区的边缘
            for lv in 0..=levels {
                for c in 0..3 {
                    acc[lv][c]
                        .data
                        .par_iter_mut()
                        .zip(&accw[lv].data)
                        .for_each(|(v, w)| {
                            if *w > 1e-8 {
                                *v /= w
                            }
                        });
                }
                let covp = Plane {
                    w: accw[lv].w,
                    h: accw[lv].h,
                    data: accw[lv].data.iter().map(|&w| (w * 4.0).min(1.0)).collect(),
                };
                if covp.data.iter().any(|&v| v < 1.0) {
                    acc[lv] = push_pull(&acc[lv], &covp);
                }
            }
            let mut cur = acc[levels].clone();
            for lv in (0..levels).rev() {
                let (w, h) = dims[lv];
                cur = [0, 1, 2].map(|c| {
                    let up = upsample(&cur[c], w, h);
                    Plane {
                        w,
                        h,
                        data: acc[lv][c]
                            .data
                            .iter()
                            .zip(&up.data)
                            .map(|(a, b)| a + b)
                            .collect(),
                    }
                });
            }
            canvas = cur;
        }
    }

    let mut full = ImageF32::new(cw as u32, ch as u32, frames[0].domain.clone());
    full.data
        .par_chunks_mut(cw * 3)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..cw {
                if cov[y * pw + x] {
                    for c in 0..3 {
                        row[x * 3 + c] = canvas[c].data[y * pw + x];
                    }
                }
            }
        });
    let (image, crop_rect) = if opts.crop {
        let c: Vec<bool> = (0..cw * ch)
            .map(|i| {
                let p = (i / cw) * pw + i % cw;
                best[p].0 >= 1. && full.data[i * 3..i * 3 + 3].iter().any(|v| *v > 0.)
            })
            .collect();
        let r = max_rect(&c, cw, ch);
        if r.width == 0 {
            return Err(AlbaError::Render("全景无有效内接区域".into()));
        }
        (crop(&full, r), Some(r))
    } else {
        (full, None)
    };
    let post = crop_rect.map_or(ID, |r| translate(-(r.x as f64), -(r.y as f64)));
    let placements = (0..n)
        .map(|i| Placement {
            matrix: mul(&post, &mats[i]),
            gain: gains[i],
            matches: if i == 0 { 0 } else { pairs[i - 1].1 },
            inliers: if i == 0 { 0 } else { pairs[i - 1].2 },
        })
        .collect();
    Ok(PanoResult {
        image,
        reference,
        placements,
        crop: crop_rect,
        canvas: (cw as u32, ch as u32),
        focal_px: projs[0].focal.map(|f| f as f32),
    })
}
