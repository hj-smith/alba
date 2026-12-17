//! 平移配准：多尺度金字塔 + 归一化截断 L1（对增益 / 偏置不敏感、对运动物体稳健）整数搜索，
//! 最后在原分辨率用带偏置 / 增益归一化的 Lucas-Kanade（ESM 对称梯度）求亚像素平移。
//!
//! 约定：`moving(x + dx, y + dy) ≈ reference(x, y)`，按这个位移采样即可把 moving 对齐到 reference。
use crate::plane::{Plane, sample_rgb};
use alba_model::ImageF32;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// 一帧相对参考帧的平移与配准相似度（1 为完全一致，0 为与随机错位无异）。
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Shift {
    pub dx: f32,
    pub dy: f32,
    pub score: f32,
}

impl Shift {
    pub const ZERO: Shift = Shift {
        dx: 0.0,
        dy: 0.0,
        score: 1.0,
    };
}

#[derive(Default, Clone, Copy)]
struct Sums {
    w: f64,
    a: f64,
    b: f64,
    aa: f64,
    bb: f64,
    ab: f64,
}

impl Sums {
    fn add(mut self, o: Sums) -> Sums {
        self.w += o.w;
        self.a += o.a;
        self.b += o.b;
        self.aa += o.aa;
        self.bb += o.bb;
        self.ab += o.ab;
        self
    }
}

#[inline]
fn lw(p: &Option<Vec<Plane>>, l: usize) -> Option<&Plane> {
    p.as_ref().map(|v| &v[l])
}

#[inline]
fn wt(p: Option<&Plane>, x: usize, y: usize) -> f32 {
    p.map_or(1.0, |p| p.at(x, y))
}

/// 截断 L1 的封顶值（单位：归一化后的标准差）。
const TRUNC: f64 = 1.0;

/// 整数平移 (sx, sy) 下的相似度与重叠权重和。
/// 两块重叠区各自零均值、单位方差归一化后，逐像素差的绝对值封顶为 [`TRUNC`] 再取加权平均：
/// 对增益 / 偏置不敏感（同 ZNCC），但运动物体、残余过曝这类离群区的影响有上限。
/// 返回 `1 − 平均代价 / TRUNC`，1 为完全一致。
fn match_at(
    r: &Plane,
    rw: Option<&Plane>,
    m: &Plane,
    mw: Option<&Plane>,
    sx: i32,
    sy: i32,
) -> Option<(f64, f64)> {
    let x0 = 0.max(-sx) as usize;
    let x1 = (r.w as i32).min(m.w as i32 - sx);
    let y0 = 0.max(-sy) as usize;
    let y1 = (r.h as i32).min(m.h as i32 - sy);
    if x1 <= x0 as i32 || y1 <= y0 as i32 {
        return None;
    }
    let (x1, y1) = (x1 as usize, y1 as usize);
    let at = |x: usize, y: usize| {
        let (mx, my) = ((x as i32 + sx) as usize, (y as i32 + sy) as usize);
        (
            (wt(rw, x, y) * wt(mw, mx, my)) as f64,
            r.at(x, y) as f64,
            m.at(mx, my) as f64,
        )
    };
    let s = (y0..y1)
        .into_par_iter()
        .map(|y| {
            let mut s = Sums::default();
            for x in x0..x1 {
                let (w, a, b) = at(x, y);
                if w > 0.0 {
                    s.w += w;
                    s.a += w * a;
                    s.b += w * b;
                    s.aa += w * a * a;
                    s.bb += w * b * b;
                }
            }
            s
        })
        .reduce(Sums::default, Sums::add);
    if s.w < 16.0 {
        return None;
    }
    let (ma, mb) = (s.a / s.w, s.b / s.w);
    let sa = (s.aa / s.w - ma * ma).max(1e-20).sqrt();
    let sb = (s.bb / s.w - mb * mb).max(1e-20).sqrt();
    let cost: f64 = (y0..y1)
        .into_par_iter()
        .map(|y| {
            let mut c = 0.0;
            for x in x0..x1 {
                let (w, a, b) = at(x, y);
                if w > 0.0 {
                    c += w * ((a - ma) / sa - (b - mb) / sb).abs().min(TRUNC);
                }
            }
            c
        })
        .sum();
    Some((1.0 - cost / s.w / TRUNC, s.w))
}

fn best_in(
    r: &Plane,
    rw: Option<&Plane>,
    m: &Plane,
    mw: Option<&Plane>,
    cx: i32,
    cy: i32,
    radius: i32,
) -> Option<(i32, i32, f64)> {
    let cands: Vec<(i32, i32)> = (-radius..=radius)
        .flat_map(|dy| (-radius..=radius).map(move |dx| (cx + dx, cy + dy)))
        .collect();
    let scored: Vec<(i32, i32, f64, f64)> = cands
        .par_iter()
        .filter_map(|&(sx, sy)| match_at(r, rw, m, mw, sx, sy).map(|(s, w)| (sx, sy, s, w)))
        .collect();
    // 只在重叠量接近最大的候选里比分数：极端位移下重叠很小，容易出假峰
    let wmax = scored.iter().map(|c| c.3).fold(0.0, f64::max);
    scored
        .into_iter()
        .filter(|c| c.3 >= 0.5 * wmax)
        .map(|(sx, sy, s, _)| (sx, sy, s))
        .max_by(|a, b| {
            a.2.total_cmp(&b.2)
                // 同分时偏向位移更小者，保证结果确定
                .then_with(|| (b.0.abs() + b.1.abs()).cmp(&(a.0.abs() + a.1.abs())))
        })
}

/// 估计 `moving` 相对 `reference` 的平移（见模块约定）。
/// `ref_w` / `mov_w` 为 0..1 的像素可信度（如 HDR 的非死黑非过曝区），None 表示全可信。
pub fn estimate_shift(
    reference: &Plane,
    ref_w: Option<&Plane>,
    moving: &Plane,
    mov_w: Option<&Plane>,
    max_shift: f32,
) -> Shift {
    let max_shift = max_shift.max(1.0);
    let mut levels = 0usize;
    while max_shift / 2f32.powi(levels as i32 + 1) >= 2.0
        && reference.w.min(reference.h) >> (levels + 1) >= 32
    {
        levels += 1;
    }
    let build = |p: &Plane, down: fn(&Plane) -> Plane| {
        let mut v = vec![p.clone()];
        for _ in 0..levels {
            let next = down(v.last().unwrap());
            v.push(next);
        }
        v
    };
    let rp = build(reference, Plane::downsample);
    let mp = build(moving, Plane::downsample);
    let rwp = ref_w.map(|w| build(w, Plane::box_down));
    let mwp = mov_w.map(|w| build(w, Plane::box_down));

    let radius = (max_shift / 2f32.powi(levels as i32)).ceil() as i32 + 1;
    let Some((mut bx, mut by, mut score)) = best_in(
        &rp[levels],
        lw(&rwp, levels),
        &mp[levels],
        lw(&mwp, levels),
        0,
        0,
        radius,
    ) else {
        return Shift {
            dx: 0.0,
            dy: 0.0,
            score: -1.0,
        };
    };
    for l in (0..levels).rev() {
        if let Some(b) = best_in(&rp[l], lw(&rwp, l), &mp[l], lw(&mwp, l), bx * 2, by * 2, 1) {
            (bx, by, score) = b;
        } else {
            bx *= 2;
            by *= 2;
        }
    }
    let (dx, dy) = refine_lk(reference, ref_w, moving, mov_w, bx as f32, by as f32);
    Shift {
        dx,
        dy,
        score: score as f32,
    }
}

/// 偏置-增益联合 Lucas-Kanade 亚像素精修：模型 `α·moving(x + d) + β ≈ reference(x)`，
/// 平移、增益、偏置四个参数一起解（对称 ESM 梯度，收敛域约 ±1 px）。
/// 每轮用有纹理像素的残差中位数定 Tukey 双权尺度，离群像素（运动物体、残余过曝）连同 2 px 邻域一起剔除，
/// 所以它们既不拉偏平移，也不拉偏增益 / 偏置。
fn refine_lk(
    r: &Plane,
    rw: Option<&Plane>,
    m: &Plane,
    mw: Option<&Plane>,
    x0: f32,
    y0: f32,
) -> (f32, f32) {
    let rs = r.blur(0.8);
    let ms = m.blur(0.8);
    let (rgx, rgy) = rs.gradients();
    let (mgx, mgy) = ms.gradients();
    let g2_mean = rgx
        .data
        .iter()
        .zip(&rgy.data)
        .map(|(a, b)| (a * a + b * b) as f64)
        .sum::<f64>()
        / rgx.data.len().max(1) as f64;
    let textured = |x: usize, y: usize| {
        let (a, b) = (rgx.at(x, y) as f64, rgy.at(x, y) as f64);
        a * a + b * b > 0.05 * g2_mean
    };
    let (mut dx, mut dy) = (x0, y0);
    // 初始增益 / 偏置：重叠区均值与标准差匹配
    let (mut alpha, mut beta) = {
        let s = (1..r.h - 1)
            .into_par_iter()
            .map(|y| {
                let mut s = Sums::default();
                for x in 1..r.w - 1 {
                    let (u, v) = (x as f32 + dx, y as f32 + dy);
                    if u >= 1.0 && v >= 1.0 && u <= (m.w - 2) as f32 && v <= (m.h - 2) as f32 {
                        let (a, b) = (rs.at(x, y) as f64, ms.sample(u, v) as f64);
                        s.w += 1.0;
                        s.a += a;
                        s.b += b;
                        s.aa += a * a;
                        s.bb += b * b;
                    }
                }
                s
            })
            .reduce(Sums::default, Sums::add);
        if s.w < 16.0 {
            return (x0, y0);
        }
        let (ma, mb) = (s.a / s.w, s.b / s.w);
        let sa = (s.aa / s.w - ma * ma).max(1e-20).sqrt();
        let sb = (s.bb / s.w - mb * mb).max(1e-20).sqrt();
        (sa / sb, ma - sa / sb * mb)
    };
    for _ in 0..15 {
        let valid = |x: usize, y: usize| -> Option<(f32, f32, f32)> {
            let u = x as f32 + dx;
            let v = y as f32 + dy;
            if u < 1.0 || v < 1.0 || u > (m.w - 2) as f32 || v > (m.h - 2) as f32 {
                return None;
            }
            let w = wt(rw, x, y) * mw.map_or(1.0, |p| p.sample(u, v));
            (w > 0.0).then_some((w, u, v))
        };
        let resid = |x: usize, y: usize, u: f32, v: f32| {
            alpha * ms.sample(u, v) as f64 + beta - rs.at(x, y) as f64
        };
        let mut abs_res: Vec<f32> = (1..r.h - 1)
            .into_par_iter()
            .step_by(2)
            .flat_map_iter(|y| {
                (1..r.w - 1)
                    .step_by(2)
                    .filter(move |&x| textured(x, y))
                    .filter_map(move |x| {
                        valid(x, y).map(|(_, u, v)| resid(x, y, u, v).abs() as f32)
                    })
            })
            .collect();
        if abs_res.len() < 16 {
            break;
        }
        let mad = crate::plane::median_in_place(&mut abs_res) as f64;
        let c = (4.685 * 1.4826 * mad).max(1e-9);
        let outlier = Plane {
            w: r.w,
            h: r.h,
            data: (0..r.w * r.h)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = (i % r.w, i / r.w);
                    let bad = x > 0
                        && y > 0
                        && x < r.w - 1
                        && y < r.h - 1
                        && valid(x, y).is_some_and(|(_, u, v)| resid(x, y, u, v).abs() >= c);
                    if bad { 1.0 } else { 0.0 }
                })
                .collect(),
        }
        .box_blur(2);
        // 4×4 法方程（上三角 10 项 + 右端 4 项），参数顺序 (dx, dy, α, β)
        let acc = (1..r.h - 1)
            .into_par_iter()
            .map(|y| {
                let mut h = [0.0f64; 14];
                for x in 1..r.w - 1 {
                    let Some((w, u, v)) = valid(x, y) else {
                        continue;
                    };
                    let e = resid(x, y, u, v);
                    if e.abs() >= c || outlier.at(x, y) > 0.0 {
                        continue;
                    }
                    let t = 1.0 - (e / c).powi(2);
                    let w = w as f64 * t * t;
                    let mv = ms.sample(u, v) as f64;
                    let j = [
                        0.5 * (alpha * mgx.sample(u, v) as f64 + rgx.at(x, y) as f64),
                        0.5 * (alpha * mgy.sample(u, v) as f64 + rgy.at(x, y) as f64),
                        mv,
                        1.0,
                    ];
                    let mut k = 0;
                    for a in 0..4 {
                        for b in a..4 {
                            h[k] += w * j[a] * j[b];
                            k += 1;
                        }
                        h[10 + a] += w * j[a] * e;
                    }
                }
                h
            })
            .reduce(
                || [0.0; 14],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                    a
                },
            );
        let mut hm = vec![0.0; 16];
        let mut k = 0;
        for a in 0..4 {
            for b in a..4 {
                hm[a * 4 + b] = acc[k];
                hm[b * 4 + a] = acc[k];
                k += 1;
            }
        }
        let rhs: Vec<f64> = (0..4).map(|a| -acc[10 + a]).collect();
        let Some(delta) = crate::plane::solve_linear(hm, rhs) else {
            break;
        };
        let ux = delta[0].clamp(-1.0, 1.0) as f32;
        let uy = delta[1].clamp(-1.0, 1.0) as f32;
        dx += ux;
        dy += uy;
        alpha += delta[2];
        beta += delta[3];
        if ux.abs() < 1e-3 && uy.abs() < 1e-3 {
            break;
        }
    }
    // 精修应只在整数解附近微调；跑出 ±1.5 px 说明纹理不足以约束亚像素，退回整数解。
    if !(dx - x0).is_finite() || (dx - x0).abs() > 1.5 || (dy - y0).abs() > 1.5 {
        return (x0, y0);
    }
    (dx, dy)
}

/// 按平移重采样整幅 RGB；返回对齐后的图与每像素覆盖度（1 = 源图内，0 = 移出画面）。
pub fn warp_translate(img: &ImageF32, s: Shift) -> (ImageF32, Plane) {
    let w = img.width as usize;
    let h = img.height as usize;
    let mut out = ImageF32::new(img.width, img.height, img.domain.clone());
    let mut cov = Plane::new(w, h);
    let eps = 1e-3;
    out.data
        .par_chunks_mut(w * 3)
        .zip(cov.data.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, (row, crow))| {
            let v = y as f32 + s.dy;
            let vin = v >= -eps && v <= (h - 1) as f32 + eps;
            for x in 0..w {
                let u = x as f32 + s.dx;
                let p = sample_rgb(img, u, v);
                row[x * 3..x * 3 + 3].copy_from_slice(&p);
                crow[x] = if vin && u >= -eps && u <= (w - 1) as f32 + eps {
                    1.0
                } else {
                    0.0
                };
            }
        });
    (out, cov)
}
