//! 细节、大气散射与感知降噪。
use crate::{ImageF32, filter, lab, luma, rgb, smooth};
use glam::Vec3;
use rayon::prelude::*;

/// 暗房锐化参数。
#[derive(Debug, Clone, Copy)]
pub struct Sharpening {
    /// 强度，0…150。
    pub amount: f32,
    /// 高斯标准差，0.5…3 像素。
    pub radius: f32,
    /// 细小明度差的通过量，0…100。
    pub detail: f32,
    /// Sobel 结构门限，0…100。
    pub masking: f32,
}
impl Default for Sharpening {
    fn default() -> Self {
        Self {
            amount: 0.,
            radius: 1.,
            detail: 25.,
            masking: 0.,
        }
    }
}

fn microcontrast(img: &mut ImageF32, amount: f32, r: usize, eps: f32, midtones: bool) {
    if amount == 0. || img.data.is_empty() {
        return;
    }
    let v: Vec<_> = img.data.par_chunks_exact(3).map(lab).collect();
    let ab = filter::self_guided(&v, img.width as usize, r, eps);
    img.data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(i, p)| {
            let l = v[i].x;
            let [a, b] = ab[i];
            let weight = if midtones {
                4. * l * (1. - l).max(0.)
            } else {
                1.
            };
            // 再以回归斜率抑制山脊等强结构的低频残差。
            let d = (l - a * l - b) * (1. - a).clamp(0., 1.) * weight * amount * 0.01;
            if d != 0. && l > 0. {
                let mut q = v[i];
                q.x += d;
                rgb(q).write_to_slice(p);
            }
        });
}

/// 中间调清晰度，−100…100，半径随短边缩放。
pub fn clarity(img: &mut ImageF32, amount: f32) {
    let radius = (img.width.min(img.height) as usize / 48).max(5);
    microcontrast(img, amount, radius, 0.0025, true);
}
/// 微纹理，−100…100，负向柔化。
pub fn texture(img: &mut ImageF32, amount: f32) {
    microcontrast(img, amount, 2, 0.0009, false)
}

// 暗通道的方形腐蚀，分解成两个一维最小值。
fn dark_channel(img: &ImageF32, white: Vec3) -> Vec<f32> {
    let w = img.width as usize;
    let h = img.height as usize;
    let channel: Vec<_> = img
        .data
        .par_chunks_exact(3)
        .map(|p| (Vec3::from_slice(p) / white).min_element().max(0.))
        .collect();
    let mut tmp = vec![0.; w * h];
    let r = 7;
    tmp.par_chunks_mut(w)
        .zip(channel.par_chunks(w))
        .for_each(|(out, row)| {
            for (x, d) in out.iter_mut().enumerate() {
                *d = row[x.saturating_sub(r)..(x + r + 1).min(w)]
                    .iter()
                    .copied()
                    .fold(f32::INFINITY, f32::min);
            }
        });
    let mut out = channel;
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        row.fill(f32::INFINITY);
        for line in tmp[y.saturating_sub(r) * w..(y + r + 1).min(h) * w].chunks_exact(w) {
            for (v, &m) in row.iter_mut().zip(line) {
                *v = v.min(m);
            }
        }
    });
    out
}

fn atmosphere(img: &ImageF32) -> Vec3 {
    let candidates = dark_channel(img, Vec3::ONE);
    let mut dark = candidates.clone();
    let k = dark.len().div_ceil(1000);
    let threshold = *dark.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a)).1;
    // 在暗通道最高的千分之一中取最亮像素。
    img.data
        .par_chunks_exact(3)
        .enumerate()
        .filter(|(i, _)| candidates[*i] >= threshold)
        .map(|(i, p)| (luma(p), i, Vec3::from_slice(p)))
        .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .expect("非空暗通道至少有一个候选")
        .2
        .max(Vec3::splat(0.01))
}

/// 暗通道散射模型，−100…100。正向反解透射，负向模拟散射。
pub fn dehaze(img: &mut ImageF32, amount: f32) {
    if amount == 0. || img.data.is_empty() {
        return;
    }
    let air = atmosphere(img);
    let mut t = dark_channel(img, air);
    // 方窗的最暗样本跨越深度边界时，侵蚀会把前景透射率带进后景。
    // 用中心暗通道与窗口下界的差异连续收缩支持域，再由引导回归去掉细小纹理。
    t.par_iter_mut()
        .zip(img.data.par_chunks_exact(3))
        .for_each(|(v, p)| {
            let center = (Vec3::from_slice(p) / air).min_element().max(0.);
            let delta = center - *v;
            let local = *v + delta * smooth((delta - 0.04) / 0.10);
            *v = 1. - 0.92 * local.min(1.);
        });
    // 大片浅色物体也会有很高的暗通道。按全图平均透射率限制增益，
    // 防止把同一景深上的物体反射率差误解为雾浓度差而压平层次。
    let avg = (t.iter().map(|&v| f64::from(v)).sum::<f64>() / t.len() as f64) as f32;
    let floor = 0.25 + 0.75 * avg;
    let g = filter::guide(img);
    // 以约 0.5% 的引导强度噪声为正则尺度，避免透射率跨过低反差边界。
    filter::guided(&g, &mut t, img.width as usize, 16, 0.000025);
    img.data.par_chunks_exact_mut(3).zip(t).for_each(|(p, t)| {
        // 平滑最大值和逐像素物理约束，避免反解后暗部通道下穿零。
        let min_t = 1. - (Vec3::from_slice(p) / air).min_element().max(0.);
        let t = (0.5 * (t + floor + ((t - floor).powi(2) + 0.0016).sqrt()))
            .max(min_t)
            .min(1.);
        let gain = if amount > 0. {
            1. + amount * 0.01 * (t.recip() - 1.)
        } else {
            1. + amount * 0.01 * (0.32 + 0.32 * (1. - t))
        };
        let v = Vec3::from_slice(p);
        (v + (v - air) * (gain - 1.)).write_to_slice(p);
    });
}

/// OkLab 联合双边降噪。明度和色度各 0…100，分别计算权重。
pub fn denoise(img: &mut ImageF32, luminance: f32, color: f32) {
    if luminance == 0. && color == 0. {
        return;
    }
    let (w, h) = (img.width as usize, img.height as usize);
    let pixels: Vec<_> = img.data.par_chunks_exact(3).map(lab).collect();
    let (l, c) = (luminance * 0.01, color * 0.01);
    let sigma_l = (0.012 + 0.055 * l).powi(2).recip();
    let sigma_c = (0.04 + 0.14 * c).powi(2).recip();
    img.data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(i, p)| {
            let (x, y) = (i % w, i / w);
            let center = pixels[i];
            let mut sum = Vec3::ZERO;
            let mut norm = Vec3::ZERO;
            for yy in y.saturating_sub(2)..(y + 3).min(h) {
                for xx in x.saturating_sub(2)..(x + 3).min(w) {
                    let q = pixels[yy * w + xx];
                    let d = q - center;
                    let space =
                        1. / (1. + 0.22 * (x.abs_diff(xx).pow(2) + y.abs_diff(yy).pow(2)) as f32);
                    let dl = d.x * d.x;
                    let chroma =
                        space / (1. + dl * 95. + (d.y * d.y + d.z * d.z) * sigma_c).powi(2);
                    let weights = Vec3::new(space / (1. + dl * sigma_l).powi(2), chroma, chroma);
                    norm += weights;
                    sum += weights * q;
                }
            }
            // 相邻梯度越强，低档降噪越少混入邻域均值。满档保留原来的强降噪。
            let gradient = sobel(&pixels, w, i);
            let structure = smooth((gradient - 0.004) / 0.025);
            let blend = l * (1. - (1. - l) * structure);
            rgb(center + (sum / norm - center) * Vec3::new(blend, c, c)).write_to_slice(p);
        });
}

fn gaussian(src: &[Vec3], w: usize, sigma: f32) -> Vec<f32> {
    let h = src.len() / w;
    let r = (3. * sigma).ceil() as usize;
    let mut kernel: Vec<_> = (0..=2 * r)
        .map(|i| (-0.5 * (i.abs_diff(r) as f32 / sigma).powi(2)).exp())
        .collect();
    let norm = kernel.iter().sum::<f32>();
    kernel.iter_mut().for_each(|v| *v /= norm);
    let mut tmp = vec![0.; src.len()];
    tmp.par_chunks_mut(w)
        .zip(src.par_chunks(w))
        .for_each(|(out, row)| {
            for (x, p) in out.iter_mut().enumerate() {
                *p = kernel
                    .iter()
                    .enumerate()
                    .map(|(j, k)| k * row[(x + j).saturating_sub(r).min(w - 1)].x)
                    .sum();
            }
        });
    let mut out = vec![0.; src.len()];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (j, &k) in kernel.iter().enumerate() {
            let yy = (y + j).saturating_sub(r).min(h - 1);
            for (p, v) in row.iter_mut().zip(&tmp[yy * w..]) {
                *p += k * v;
            }
        }
    });
    out
}
fn sobel(src: &[Vec3], w: usize, i: usize) -> f32 {
    let x = i % w;
    let a = if i < w { i } else { i - w };
    let b = if i + w >= src.len() { i } else { i + w };
    let left = usize::from(x > 0);
    let right = usize::from(x < w - 1);
    let dx = |j: usize| src[j + right].x - src[j - left].x;
    let dy = |j: usize| src[b - x + j].x - src[a - x + j].x;
    let gx = dx(a) + 2. * dx(i) + dx(b);
    let gy = dy(x - left) + 2. * dy(x) + dy(x + right);
    (gx * gx + gy * gy).sqrt() * 0.25
}

/// 高斯反锐化掩蔽。只改变 L，遮罩为零的像素逐位保持不变。
pub fn sharpen(img: &mut ImageF32, s: &Sharpening) {
    if s.amount == 0. || img.data.is_empty() {
        return;
    }
    let w = img.width as usize;
    let src: Vec<_> = img.data.par_chunks_exact(3).map(lab).collect();
    let blur = gaussian(&src, w, s.radius);
    img.data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(i, p)| {
            let mask = if s.masking > 0. {
                let t = s.masking * 0.00055;
                smooth((sobel(&src, w, i) - t) / (1.3 * t))
            } else {
                1.
            };
            if mask == 0. {
                return;
            }
            let mut v = src[i];
            let d = v.x - blur[i];
            let fine = s.detail * 0.01;
            let gain = fine + (1. - fine) * smooth(d.abs() / 0.035);
            // 提升弱纹理，对强阶跃限制过冲，避免高光侧出现剪切白线。
            let micro = 1. + 0.35 * (1. - smooth(d.abs() / 0.04));
            let delta = (d * s.amount * 0.01 * gain * mask * micro).clamp(-0.04, 0.04);
            v.x += delta.clamp(-v.x.max(0.), (1. - v.x).max(0.));
            rgb(v).write_to_slice(p);
        });
}
