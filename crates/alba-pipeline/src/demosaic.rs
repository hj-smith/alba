//! 独立实现的对色重建和低通比率校正插值。掩码始终来自未乘白平衡的 CFA。
use alba_color::sensor::Mosaic;
use glam::Vec3;
use rayon::prelude::*;

/// 半尺寸 2×2 超像素。两枚绿色平均，忽略边缘不足一组的像素。
pub fn preview(m: &Mosaic) -> Vec<Vec3> {
    let w = m.width / 2;
    (0..w * (m.height / 2))
        .into_par_iter()
        .map(|i| {
            let j = i / w * 2 * m.width + i % w * 2;
            let mut v = Vec3::ZERO;
            for k in 0..4 {
                v[m.phase.0[k]] += m.samples[j + k / 2 * m.width + k % 2]
            }
            v.y *= 0.5;
            v
        })
        .collect()
}
/// 用有效邻居估计对色比。多尺度低通传播可跨过连续饱和区。
/// 只修改被剪的采样点；没有可用对色的全饱和单元保持原值。
pub fn reconstruct(m: &mut Mosaic, strength: f32) {
    if strength <= 0. || !m.masks.iter().any(|x| x.partial()) {
        return;
    }
    let w = m.width.div_ceil(2);
    let h = m.height.div_ceil(2);
    let mut guide = vec![Vec3::ZERO; w * h];
    let mut valid = vec![Vec3::ZERO; w * h];
    for y in 0..m.height {
        for x in 0..m.width {
            if !m.clipped(x, y) {
                let i = y / 2 * w + x / 2;
                let c = m.phase.at(x, y);
                guide[i][c] += m.samples[y * m.width + x];
                valid[i][c] += 1.;
            }
        }
    }
    for (v, n) in guide.iter_mut().zip(&valid) {
        *v /= n.max(Vec3::ONE)
    }
    // 用总量归一化的色度作为低频估计。保留每个单元未剪通道的高频亮度。
    let mut ratios: Vec<Vec3> = guide
        .iter()
        .zip(&valid)
        .map(|(&v, n)| {
            if n.min_element() > 0. && v.min_element() > 0.0001 {
                v / v.element_sum()
            } else {
                Vec3::ZERO
            }
        })
        .collect();
    let mut step = 1;
    while step <= w.max(h) {
        let next: Vec<_> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let mut sum = ratios[i] * 4.;
                for dy in [-(step as isize), 0, step as isize] {
                    for dx in [-(step as isize), 0, step as isize] {
                        let (x, y) = ((i % w) as isize + dx, (i / w) as isize + dy);
                        if x >= 0 && x < w as isize && y >= 0 && y < h as isize {
                            sum += ratios[y as usize * w + x as usize]
                        }
                    }
                }
                if step > 1 && ratios[i] != Vec3::ZERO {
                    ratios[i]
                } else {
                    sum / sum.element_sum().max(0.00001)
                }
            })
            .collect();
        ratios = next;
        if m.masks
            .iter()
            .zip(&ratios)
            .all(|(a, b)| !a.partial() || b.x > 0.)
        {
            break;
        }
        step *= 2;
    }
    for (i, mask) in m.masks.iter().enumerate() {
        if !mask.partial() {
            continue;
        }
        let r = ratios[i];
        let usable = valid[i].min(Vec3::ONE);
        let denominator = r.dot(usable);
        if denominator <= 0. {
            continue;
        }
        let scale = guide[i].element_sum() / denominator;
        for k in 0..4 {
            let x = i % w * 2 + k % 2;
            let y = i / w * 2 + k / 2;
            if mask.0 & (1 << k) != 0 && x < m.width && y < m.height {
                let s = &mut m.samples[y * m.width + x];
                let estimate = scale * r[m.phase.0[k]];
                *s += (estimate - *s).max(0.) * strength.min(1.);
            }
        }
    }
}

fn reflect(x: isize, n: usize) -> usize {
    let d = (n - 1) as isize;
    let a = x.rem_euclid(2 * d);
    a.min(2 * d - a) as usize
}
/// 全尺寸 RCD 变体。镜像边界保留相位，绿色在低通域做方向比率校正，
/// 红蓝在对角线和轴向按色差梯度加权重建，实测点原样保留。
pub fn rcd(m: &Mosaic) -> Vec<Vec3> {
    let (w, h) = (m.width, m.height);
    let idx = |i: usize, dx: isize, dy: isize| {
        reflect(i as isize / w as isize + dy, h) * w + reflect((i % w) as isize + dx, w)
    };
    let raw = &m.samples;
    let low: Vec<f32> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let s = |x, y| raw[idx(i, x, y)];
            (4. * raw[i]
                + 2. * (s(1, 0) + s(-1, 0) + s(0, 1) + s(0, -1))
                + s(1, 1)
                + s(-1, 1)
                + s(1, -1)
                + s(-1, -1))
                / 16.
        })
        .collect();
    let green: Vec<f32> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            if m.phase.at(i % w, i / w) == 1 {
                return raw[i];
            }
            let mut sum = 0.;
            let mut weights = 0.;
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let j = idx(i, dx, dy);
                let k = idx(i, 2 * dx, 2 * dy);
                let gradient = (raw[i] - raw[k]).abs()
                    + (raw[j] - raw[idx(i, -dx, -dy)]).abs()
                    + (raw[j] - raw[idx(i, 3 * dx, 3 * dy)]).abs();
                let wt = 1. / (0.00001 + gradient * gradient);
                let correction = (low[i] - low[j]) / (low[i].abs() + low[j].abs() + 0.0001);
                sum += wt * raw[j] * (1. + correction);
                weights += wt;
            }
            sum / weights
        })
        .collect();
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let c = m.phase.at(i % w, i / w);
            let mut v = Vec3::splat(green[i]);
            v[c] = raw[i];
            for target in [0, 2] {
                if c == target {
                    continue;
                }
                let mut sum = 0.;
                let mut weights = 0.;
                let dirs = if c == 1 {
                    [(1, 0), (-1, 0), (0, 1), (0, -1)]
                } else {
                    [(1, 1), (-1, 1), (1, -1), (-1, -1)]
                };
                for (dx, dy) in dirs {
                    let j = idx(i, dx, dy);
                    if m.phase.at(j % w, j / w) != target {
                        continue;
                    }
                    let opp = idx(i, -dx, -dy);
                    let g = (green[i] - green[j]).abs() + (raw[j] - raw[opp]).abs();
                    let wt = 1. / (0.00001 + g * g);
                    sum += wt * (raw[j] - green[j]);
                    weights += wt;
                }
                v[target] += sum / weights;
            }
            v
        })
        .collect()
}
