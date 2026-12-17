//! 保边 à-trous 和由粗到细的稠密近邻场。
use super::*;
/// 从微观到宏观的五个增益，一为重构。调性权重对应阴影、中间调、高光。
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct WaveletSculpt {
    pub gains: [f32; 5],
    pub tones: [f32; 3],
    pub edge_sigma: f32,
}
impl Default for WaveletSculpt {
    fn default() -> Self {
        Self {
            gains: [1.; 5],
            tones: [1.; 3],
            edge_sigma: 0.15,
        }
    }
}
// B3 样条稀疏核，两轴分别按中心亮度差施加 Cauchy 距离权。
pub(crate) fn guided(a: &[f32], w: usize, h: usize, step: isize, range: f32) -> Vec<f32> {
    let mut tmp = vec![0.; a.len()];
    let mut out = vec![0.; a.len()];
    guided_into(a, &mut tmp, &mut out, w, h, step, range);
    out
}
/// 同 [`guided`]，中间结果与输出写进调用方给的缓冲（五频段循环里反复复用，不再每层分配）。
pub(crate) fn guided_into(
    a: &[f32],
    tmp: &mut [f32],
    out: &mut [f32],
    w: usize,
    h: usize,
    step: isize,
    range: f32,
) {
    let inv_range = 1. / range.max(1e-6);
    let pass = |a: &[f32], b: &mut [f32], dx: isize, dy: isize| {
        b.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                let k = y * w + x;
                let center = a[k];
                let mut num = 6. * center;
                let mut den = 6.;
                for (d, c) in [(-2, 1.), (-1, 4.), (1, 4.), (2, 1.)] {
                    let xx = x.saturating_add_signed(d * dx).min(w - 1);
                    let yy = y.saturating_add_signed(d * dy).min(h - 1);
                    let p = a[yy * w + xx];
                    let weight = c / (1. + ((p - center) * inv_range).powi(2));
                    num += weight * p;
                    den += weight;
                }
                *v = num / den;
            }
        });
    };
    pass(a, tmp, step, 0);
    pass(tmp, out, 0, step);
}
impl WaveletSculpt {
    pub(crate) fn apply(&self, i: &mut ImageF32) -> Result<()> {
        let (w, h) = dims(i);
        let y = lumas(i);
        let weights: Vec<_> = y
            .par_iter()
            .map(|p| {
                let t = p.cbrt().clamp(0., 1.);
                let a = smooth(1. - t * 2.);
                let b = smooth(t * 2. - 1.);
                a * self.tones[0] + (1. - a - b) * self.tones[1] + b * self.tones[2]
            })
            .collect();
        // 低频与临时缓冲各一份，五层之间来回交换
        let mut low = y.clone();
        let mut next = vec![0.; y.len()];
        let mut tmp = vec![0.; y.len()];
        let mut detail = vec![0.; y.len()];
        for (j, g) in self.gains.into_iter().enumerate() {
            guided_into(&low, &mut tmp, &mut next, w, h, 1 << j, self.edge_sigma);
            detail
                .par_iter_mut()
                .enumerate()
                .for_each(|(k, v)| *v += (low[k] - next[k]) * (1. + (g - 1.) * weights[k]));
            std::mem::swap(&mut low, &mut next);
        }
        edit(i, |k, p| p + Vec3::splat(low[k] + detail[k] - y[k]));
        Ok(())
    }
}
/// 归一化多边形或与底片同尺寸的软掩码。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Mask {
    Polygon(Vec<[f32; 2]>),
    Soft(Vec<f32>),
    Full,
}
impl Mask {
    pub(crate) fn raster(&self, w: usize, h: usize) -> Result<Vec<f32>> {
        match self {
            Self::Full => Ok(vec![1.; w * h]),
            Self::Soft(a) if a.len() == w * h && a.iter().all(|x| (0.0..=1.).contains(x)) => {
                Ok(a.clone())
            }
            Self::Polygon(v) if v.len() >= 3 => Ok((0..w * h)
                .into_par_iter()
                .map(|k| {
                    let (x, y) = uv(k, w, h);
                    let mut inside = false;
                    for (&[a, b], &[c, d]) in v.iter().zip(v.iter().cycle().skip(1)) {
                        if (b > y) != (d > y) && x < (c - a) * (y - b) / (d - b) + a {
                            inside = !inside
                        }
                    }
                    u8::from(inside) as f32
                })
                .collect()),
            _ => Err(err("掩码须与底片等大且为 0..1，或给出至少三个顶点")),
        }
    }
}
/// 掩码内执行 PatchMatch，随后求解泊松梯度域拼接。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PatchInpaint {
    pub mask: Mask,
    pub patch_radius: usize,
    pub levels: u8,
    pub passes: u8,
    pub poisson_steps: u16,
}
struct Level {
    w: usize,
    h: usize,
    rgb: Vec<Vec3>,
    hole: Vec<bool>,
    active: Vec<usize>,
}
impl Level {
    fn new(w: usize, h: usize, rgb: Vec<Vec3>, hole: Vec<bool>) -> Self {
        let active = (0..w * h).filter(|&k| hole[k]).collect();
        Self {
            w,
            h,
            rgb,
            hole,
            active,
        }
    }
    fn half(&self) -> Self {
        let (w, h) = (self.w.div_ceil(2), self.h.div_ceil(2));
        let (rgb, hole): (Vec<_>, Vec<_>) = (0..w * h)
            .into_par_iter()
            .map(|k| {
                let j = 2 * (k / w) * self.w + 2 * (k % w);
                let mut color = Vec3::ZERO;
                let mut missing = false;
                for d in [j, j + 1, j + self.w, j + self.w + 1] {
                    let p = if d >= self.rgb.len() || d % self.w < j % self.w {
                        j
                    } else {
                        d
                    };
                    color += self.rgb[p];
                    missing |= self.hole[p];
                }
                (color * 0.25, missing)
            })
            .unzip();
        Self::new(w, h, rgb, hole)
    }
    fn shift(&self, k: usize, x: isize, y: isize) -> usize {
        offset(k, self.w, self.h, x, y)
    }
    fn match_patches(
        &self,
        op: &PatchInpaint,
        parent: Option<(&Level, &[usize])>,
    ) -> Result<Vec<usize>> {
        let (w, h) = (self.w, self.h);
        let mut r = op.patch_radius.min(w.min(h) / 2) as isize;
        // 只允许从完整背景取样。背景过窄时逐级收缩补丁。
        let mut valid = vec![true; w * h];
        loop {
            valid.fill(true);
            for &k in &self.active {
                for dy in -r..=r {
                    for dx in -r..=r {
                        valid[self.shift(k, dx, dy)] = false
                    }
                }
            }
            if valid.contains(&true) {
                break;
            }
            if r == 0 {
                return Err(err("修复需要掩码外的背景"));
            }
            r -= 1;
        }
        let pool: Vec<_> = (0..w * h).filter(|&k| valid[k]).collect();
        let mut nn = vec![0usize; w * h];
        for &k in &self.active {
            let mut candidate = pool[k.wrapping_mul(2654435761) % pool.len()];
            if let Some((coarse, prior)) = parent {
                let p = prior[(k / w / 2) * coarse.w + (k % w / 2)];
                let t = (2 * (p / coarse.w) + (k / w) % 2).min(h - 1) * w
                    + (2 * (p % coarse.w) + k % 2).min(w - 1);
                if valid[t] {
                    candidate = t
                }
            }
            nn[k] = candidate;
        }
        let mut filled = self.rgb.clone();
        // 最粗层只把已有背景和本轮已传播的补丁当作已知值。
        // 细层可用上层的预测作为内部纹理约束。
        let mut known = self
            .hole
            .iter()
            .map(|&h| !h || parent.is_some())
            .collect::<Vec<_>>();
        for &k in &self.active {
            filled[k] = self.rgb[nn[k]]
        }
        for pass in 0..op.passes.max(1) {
            let dir = if pass % 2 == 0 { 1 } else { -1 };
            for j in 0..self.active.len() {
                let k = self.active[if dir > 0 {
                    j
                } else {
                    self.active.len() - 1 - j
                }];
                let mut best = nn[k];
                let mut score = f32::INFINITY;
                let consider = |t: usize, best: &mut usize, score: &mut f32| {
                    if !valid[t] {
                        return;
                    }
                    let mut cost = 0.;
                    for y in -r..=r {
                        for x in -r..=r {
                            let a = self.shift(k, x, y);
                            let b = self.shift(t, x, y);
                            let weight = if self.hole[a] {
                                if known[a] { 0.12 } else { 0. }
                            } else {
                                1.
                            };
                            cost += weight * filled[a].distance_squared(self.rgb[b]);
                            if cost >= *score {
                                return;
                            }
                        }
                    }
                    *best = t;
                    *score = cost;
                };
                consider(nn[k], &mut best, &mut score);
                for (dx, dy) in [(dir, 0), (0, dir)] {
                    let a = self.shift(k, -dx, -dy);
                    if self.hole[a] {
                        consider(self.shift(nn[a], dx, dy), &mut best, &mut score)
                    }
                }
                // 围绕当前最佳位置按二分半径随机搜索，逐像素固定种子。
                let mut seed = (k as u32)
                    .wrapping_mul(747796405)
                    .wrapping_add(pass as u32 + 1);
                let mut radius = w.max(h) as isize;
                while radius > 0 {
                    let mut random = || {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed as usize % (radius as usize * 2 + 1)) as isize - radius
                    };
                    consider(self.shift(best, random(), random()), &mut best, &mut score);
                    radius /= 2;
                }
                nn[k] = best;
                filled[k] = self.rgb[best];
                known[k] = true;
            }
        }
        Ok(nn)
    }
}

impl PatchInpaint {
    pub(crate) fn apply(&self, i: &mut ImageF32) -> Result<()> {
        let (w, h) = dims(i);
        let mask = self.mask.raster(w, h)?;
        let mut pyramid = vec![Level::new(
            w,
            h,
            i.data.par_chunks_exact(3).map(Vec3::from_slice).collect(),
            mask.par_iter().map(|&p| p > 0.).collect(),
        )];
        if pyramid[0].active.is_empty() {
            return Ok(());
        }
        for _ in 1..self.levels {
            let level = pyramid.last().expect("金字塔含原图");
            if level.w.min(level.h) < 12 {
                break;
            }
            let coarse = level.half();
            if coarse.active.len() == coarse.rgb.len() {
                break;
            }
            pyramid.push(coarse);
        }
        let mut nn = Vec::new();
        for j in (0..pyramid.len()).rev() {
            nn = pyramid[j].match_patches(self, pyramid.get(j + 1).map(|p| (p, nn.as_slice())))?;
        }
        let a = &pyramid[0];
        // 解 Δ(output - donor) = 0。边界残差取目标原片减去对应供体邻点。
        // 校正项只在掩码外接框里分配：局部修复不再为整张图开缓冲。
        let (bx0, by0, bx1, by1) =
            a.active
                .iter()
                .fold((usize::MAX, usize::MAX, 0, 0), |(x0, y0, x1, y1), &k| {
                    let (x, y) = (k % w, k / w);
                    (x0.min(x), y0.min(y), x1.max(x), y1.max(y))
                });
        let bw = bx1 - bx0 + 1;
        let at = |k: usize| (k / w - by0) * bw + (k % w - bx0);
        let mut correction = vec![Vec3::ZERO; bw * (by1 - by0 + 1)];
        for _ in 0..self.poisson_steps {
            for &k in &a.active {
                let mut s = Vec3::ZERO;
                for (dx, dy) in [(1, 0), (0, 1), (-1, 0), (0, -1)] {
                    let j = a.shift(k, dx, dy);
                    s += if a.hole[j] {
                        correction[at(j)]
                    } else {
                        a.rgb[j] - a.rgb[a.shift(nn[k], dx, dy)]
                    };
                }
                correction[at(k)] = s * 0.25;
            }
        }
        for &k in &a.active {
            let v = a.rgb[k].lerp(a.rgb[nn[k]] + correction[at(k)], mask[k]);
            i.data[3 * k..3 * k + 3].copy_from_slice(&v.to_array());
        }
        Ok(())
    }
}
