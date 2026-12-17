//! 独立实现的对色重建和低通比率校正插值。掩码始终来自未乘白平衡的 CFA。
use alba_color::sensor::Mosaic;
use glam::Vec3;
use rayon::prelude::*;

// 不重建高光时，从相邻两行直接生成超像素，省掉全幅 f32 和掩码缓冲。
pub(crate) fn direct_preview(
    frame: &alba_model::SensorFrame,
    wb: Vec3,
) -> alba_model::Result<Vec<Vec3>> {
    let (phase, white) = alba_color::sensor::calibration(frame)?;
    let black = frame.info.black_level;
    let w = frame.info.width as usize;
    let mut out = vec![Vec3::ZERO; w / 2 * (frame.info.height as usize / 2)];
    out.par_chunks_mut(w / 2)
        .zip(frame.data.par_chunks_exact(2 * w))
        .for_each(|(row, src)| {
            for (x, v) in row.iter_mut().enumerate() {
                for k in 0..4 {
                    let c = phase.0[k];
                    let s = src[2 * x + k % 2 + w * (k / 2)] as f32;
                    v[c] += (s - black[k]) / (white[k] - black[k]).max(1.) * wb[c];
                }
                v.y *= 0.5;
            }
        });
    Ok(out)
}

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
/// 部分饱和单元按对色比恢复色彩纹理；全通道饱和单元按白平衡最大增益做中性白抬升，彻底消除洋红/粉红高光色偏。
pub fn reconstruct(m: &mut Mosaic, strength: f32) {
    reconstruct_with_wb(m, Vec3::ONE, strength);
}

/// 携带白平衡增益的对色高光重建（与 `wgsl/raw.wgsl` 逐分支数学一致）。
/// 要求 `m.samples` 尚未乘白平衡或已乘 `wb` 时使用统一中性上限 `max_wb`（不再反除 `wb[c]`，避免零增益分歧）。
pub fn reconstruct_with_wb(m: &mut Mosaic, wb: Vec3, strength: f32) {
    let strength = strength.min(1.);
    if strength <= 0. || !m.masks.iter().any(|x| x.0 != 0) {
        return;
    }
    let w = m.width.div_ceil(2);
    let h = m.height.div_ceil(2);
    let mut guide = vec![Vec3::ZERO; w * h];
    let mut valid = vec![Vec3::ZERO; w * h];
    guide
        .par_iter_mut()
        .zip(&mut valid)
        .enumerate()
        .for_each(|(i, (v, n))| {
            let x0 = i % w * 2;
            let y0 = i / w * 2;
            for k in 0..4 {
                let (x, y) = (x0 + k % 2, y0 + k / 2);
                if x < m.width && y < m.height && m.masks[i].0 & (1 << k) == 0 {
                    let c = m.phase.0[k];
                    v[c] += m.samples[y * m.width + x];
                    n[c] += 1.;
                }
            }
            *v /= n.max(Vec3::ONE);
        });
    // 用总量归一化的色度作为低频估计。保留每个单元未剪通道的高频亮度。
    let mut ratios: Vec<Vec3> = guide
        .par_iter()
        .zip(&valid)
        .map(|(&v, n)| {
            if n.min_element() > 0. && v.min_element() > 0.0001 {
                v / v.element_sum()
            } else {
                Vec3::ZERO
            }
        })
        .collect();
    if m.masks.iter().any(|x| x.partial()) {
        let mut step = 1;
        while step <= w.max(h) {
            let next: Vec<_> = (0..w * h)
                .into_par_iter()
                .map(|i| {
                    if step > 1 && ratios[i] != Vec3::ZERO {
                        return ratios[i];
                    }
                    let mut sum = ratios[i] * 4.;
                    for dy in [-(step as isize), 0, step as isize] {
                        for dx in [-(step as isize), 0, step as isize] {
                            let (x, y) = ((i % w) as isize + dx, (i / w) as isize + dy);
                            if x >= 0 && x < w as isize && y >= 0 && y < h as isize {
                                sum += ratios[y as usize * w + x as usize]
                            }
                        }
                    }
                    sum / sum.element_sum().max(0.00001)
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
    }
    let max_wb = wb.max_element();
    for (i, mask) in m.masks.iter().enumerate() {
        if mask.0 == 0 {
            continue;
        }
        let r = ratios[i];
        let usable = valid[i].min(Vec3::ONE);
        let denominator = r.dot(usable);
        if mask.partial() && denominator > 0. {
            let scale = guide[i].element_sum() / denominator;
            for k in 0..4 {
                let x = i % w * 2 + k % 2;
                let y = i / w * 2 + k / 2;
                if mask.0 & (1 << k) != 0 && x < m.width && y < m.height {
                    let s = &mut m.samples[y * m.width + x];
                    let estimate = scale * r[m.phase.0[k]];
                    *s += (estimate - *s).max(0.) * strength;
                }
            }
        } else {
            for k in 0..4 {
                let x = i % w * 2 + k % 2;
                let y = i / w * 2 + k / 2;
                if mask.0 & (1 << k) != 0 && x < m.width && y < m.height {
                    let s = &mut m.samples[y * m.width + x];
                    *s += (max_wb - *s).max(0.) * strength;
                }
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
