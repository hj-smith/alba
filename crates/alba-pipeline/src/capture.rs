//! 相机矩阵之后、DCP 非线性映射之前，在同一张线性图上估计噪声和细节。
use glam::{Vec3, Vec4, vec3};
use rayon::prelude::*;
const LUMA: Vec3 = vec3(0.2627, 0.678, 0.0593);

fn smooth(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

/// Z 7II 线性读数（满量程 1）。超像素平均两枚绿色，全幅插值保留更多高频。
pub(super) fn variance_scale(iso: f32, half: bool) -> f32 {
    (iso / 250.).clamp(0.25, 16.) * if half { 0.000032 } else { 0.000053 }
}

pub(super) fn chroma_step(half: bool) -> usize {
    if half { 6 } else { 12 }
}

/// 12×12 面积平均的色度参考。只在局部亮度平坦时使用，亮度仍取全分辨率的双边结果。
struct ChromaGrid {
    cells: Vec<Vec3>,
    width: usize,
    height: usize,
    step: usize,
}

impl ChromaGrid {
    fn new(src: &[Vec3], w: usize, half: bool) -> Self {
        let h = src.len() / w;
        let step = chroma_step(half);
        let width = w.div_ceil(step);
        let height = h.div_ceil(step);
        let cells = (0..width * height)
            .into_par_iter()
            .map(|i| {
                let x = i % width * step;
                let y = i / width * step;
                let mut sum = Vec3::ZERO;
                let mut n = 0;
                for row in y..(y + step).min(h) {
                    for col in x..(x + step).min(w) {
                        sum += src[row * w + col];
                        n += 1;
                    }
                }
                sum / n as f32
            })
            .collect();
        Self {
            cells,
            width,
            height,
            step,
        }
    }

    fn mean(&self, x: usize, y: usize, center: Vec3, noise: f32) -> Vec3 {
        let u = (x as f32 + 0.5) / self.step as f32 - 0.5;
        let v = (y as f32 + 0.5) / self.step as f32 - 0.5;
        let mut acc = Vec4::ZERO;
        for j in (y / self.step).saturating_sub(3)..=(y / self.step + 3).min(self.height - 1) {
            for i in (x / self.step).saturating_sub(3)..=(x / self.step + 3).min(self.width - 1) {
                let c = self.cells[j * self.width + i];
                let d = c - center;
                let dl = d.dot(LUMA);
                let d2 = dl * dl + 0.06 * d.length_squared();
                let r2 = (u - i as f32).powi(2) + (v - j as f32).powi(2);
                let space = (1. - r2 / 12.25).max(0.);
                let weight = space * space * (1. - smooth(1., 3.5, d2 / noise));
                acc += c.extend(1.) * weight;
            }
        }
        if acc.w > 0. {
            acc.truncate() / acc.w
        } else {
            center
        }
    }
}

pub(super) fn filter(src: &[Vec3], w: usize, iso: f32, half: bool, sharpen: bool) -> Vec<Vec3> {
    let h = src.len() / w;
    let grid = ChromaGrid::new(src, w, half);
    let scale = variance_scale(iso, half);
    let amount = if sharpen {
        if half { 0.24 } else { 1.35 }
    } else {
        0.
    };
    src.par_iter()
        .enumerate()
        .map(|(i, &v)| {
            let x = i % w;
            let y = i / w;
            let get = |dx: isize, dy: isize| {
                src[y.saturating_add_signed(dy).min(h - 1) * w
                    + x.saturating_add_signed(dx).min(w - 1)]
            };
            let l = v.dot(LUMA);
            let noise = scale * (l.max(0.) + 0.002);
            // 中心化后累加，避免亮部 E[Y²] - E[Y]² 的浮点消减。
            let mut sum = 0.;
            let mut sq = 0.;
            for dy in -4..=4 {
                for dx in -4..=4 {
                    let d = (get(dx, dy) - v).dot(LUMA);
                    sum += d;
                    sq += d * d;
                }
            }
            let variance = (sq - sum * sum / 81.).max(0.) / 81.;
            let sigma = (variance / noise).sqrt();
            let flat = 1. - smooth(1., 1.35, sigma);
            // 亮度按成对传感器读数的联合方差截断。色度单独按亮度边缘限幅，
            // 让彩色采样点交错造成的细小红青边也能参与局部平均。
            let range_noise = 8. * noise;
            let mut y_sum = 0.;
            let mut weights = 0.;
            let mut chroma = Vec4::ZERO;
            let radius = if flat > 0. { 4 } else { 2 };
            let edge_noise = range_noise + 0.08 * (l * l + 0.0001);
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    let diff = get(dx, dy) - v;
                    let dl = diff.dot(LUMA);
                    let d2 = dl * dl + 0.06 * diff.length_squared();
                    let space = 1. - (dx * dx + dy * dy) as f32 / 50.;
                    let weight = space * (1. - smooth(1., 3.5, d2 / range_noise));
                    y_sum += dl * weight;
                    weights += weight;
                    let cw = space / (1. + d2 / edge_noise);
                    chroma += diff.extend(1.) * cw;
                }
            }
            let dl = flat * y_sum / weights;
            let mut delta = chroma.truncate() / chroma.w;
            if flat > 0. {
                let mean = grid.mean(x, y, v + delta, range_noise);
                // 同一表面保持色度比例。只有色度使用低分辨率估计。
                let scaled = mean * ((l + dl + 0.005) / (mean.dot(LUMA).max(0.) + 0.005));
                delta = delta.lerp(scaled - v, flat);
            }
            let mut out = v + (delta - Vec3::splat(delta.dot(LUMA))) + Vec3::splat(dl);
            if amount > 0. && sigma > 1.35 {
                let cross = get(-1, 0) + get(1, 0) + get(0, -1) + get(0, 1);
                let corners = get(-1, -1) + get(1, -1) + get(-1, 1) + get(1, 1);
                let outer = get(-2, 0) + get(2, 0) + get(0, -2) + get(0, 2);
                let high = l - (4. * v + 2. * cross + corners).dot(LUMA) * 0.0625;
                let medium = l - outer.dot(LUMA) * 0.25;
                let limit = 0.32 * (l.max(0.) + 0.005);
                let detail = (1.35 * high + 0.88 * medium).clamp(-limit, limit);
                let gain =
                    amount * smooth(1.35, 2.4, sigma) * (1. - smooth(0.12, 0.38, variance.sqrt()));
                out *= 1. + detail * gain / (l.max(0.) + 0.005);
            }
            out
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn textured_luma_survives_and_flat_noise_is_isotropic() {
        let base = vec3(0.13, 0.2, 0.31);
        let mut src = vec![base; 17 * 17];
        let i = 8 * 17 + 8;
        src[i] += Vec3::splat(0.004);
        let smooth = filter(&src, 17, 250., false, true);
        assert!((smooth[i] - base).length() < 0.001);
        assert!((smooth[i + 1] - smooth[i + 17]).length() < 1e-6);
        for y in 4..=12 {
            src[y * 17 + 12] += Vec3::splat(0.04);
        }
        let detail = filter(&src, 17, 250., false, false);
        assert!(((detail[i] - src[i]).dot(LUMA)).abs() < 1e-7);
    }
}
