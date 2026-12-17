//! 可分离滑窗，边界只统计有效样本。纵向按连续行带并行，带宽至少为半径，
//! 故各带初始化的总工作量也为 O(像素数)。多通道合并遍历，累加用 f64。
use crate::{ImageF32, luma};
use rayon::prelude::*;

pub(crate) fn guide(img: &ImageF32) -> Vec<f32> {
    img.data
        .par_chunks_exact(3)
        .map(|p| luma(p).max(0.).sqrt())
        .collect()
}

fn add<const N: usize>(sum: &mut [f64; N], p: [f32; N], sign: f64) {
    for (s, v) in sum.iter_mut().zip(p) {
        *s += sign * v as f64;
    }
}

fn mean<const N: usize>(src: &mut [[f32; N]], w: usize, r: usize) {
    let h = src.len() / w;
    let mut tmp = vec![[0.; N]; src.len()];
    tmp.par_chunks_mut(w)
        .zip(src.par_chunks(w))
        .for_each(|(dst, row)| {
            let mut sum = [0.; N];
            for &v in row.iter().take(r) {
                add(&mut sum, v, 1.);
            }
            for (x, d) in dst.iter_mut().enumerate() {
                if x > r {
                    add(&mut sum, row[x - r - 1], -1.);
                }
                if x + r < w {
                    add(&mut sum, row[x + r], 1.);
                }
                let n = (w.min(x + r + 1) - x.saturating_sub(r)) as f64;
                *d = sum.map(|v| (v / n) as f32);
            }
        });
    let band = r.max(32);
    src.par_chunks_mut(w * band)
        .enumerate()
        .for_each(|(b, rows)| {
            let y0 = b * band;
            let mut sums = vec![[0.; N]; w];
            let update = |sums: &mut [[f64; N]], y: usize, sign: f64| {
                for (s, &v) in sums.iter_mut().zip(&tmp[y * w..]) {
                    add(s, v, sign);
                }
            };
            for y in y0.saturating_sub(r)..h.min(y0 + r) {
                update(&mut sums, y, 1.);
            }
            for (dy, row) in rows.chunks_mut(w).enumerate() {
                let y = y0 + dy;
                if dy > 0 && y > r {
                    update(&mut sums, y - r - 1, -1.);
                }
                if y + r < h {
                    update(&mut sums, y + r, 1.);
                }
                let n = (h.min(y + r + 1) - y.saturating_sub(r)) as f64;
                for (d, s) in row.iter_mut().zip(&sums) {
                    *d = s.map(|v| (v / n) as f32);
                }
            }
        });
}

// 自引导时 I=P，只需求两项矩。复用缓冲区存斜率、截距，避免整图四通道临时量。
pub(crate) fn self_guided(lab: &[glam::Vec3], w: usize, r: usize, eps: f32) -> Vec<[f32; 2]> {
    let mut ab: Vec<_> = lab.par_iter().map(|v| [v.x, v.x * v.x]).collect();
    mean(&mut ab, w, r);
    ab.par_iter_mut().for_each(|point| {
        let [m, mm] = *point;
        let variance = (mm - m * m).max(0.);
        let a = variance / (variance + eps);
        *point = [a, m - a * m];
    });
    mean(&mut ab, w, r);
    ab
}

// 交叉引导时还需要引导与待滤通道的协方差。
fn coefficients(g: &[f32], p: &[f32], w: usize, r: usize, eps: f32) -> Vec<[f32; 2]> {
    let mut moments: Vec<_> = g
        .par_iter()
        .zip(p)
        .map(|(&i, &v)| [i, v, i * i, i * v])
        .collect();
    mean(&mut moments, w, r);
    let mut ab: Vec<_> = moments
        .par_iter()
        .map(|&[i, v, ii, iv]| {
            let a = (iv - i * v) / ((ii - i * i).max(0.) + eps);
            [a, v - a * i]
        })
        .collect();
    drop(moments);
    mean(&mut ab, w, r);
    ab
}

pub(crate) fn guided(g: &[f32], p: &mut [f32], w: usize, r: usize, eps: f32) {
    let ab = coefficients(g, p, w, r, eps);
    p.par_iter_mut()
        .enumerate()
        .for_each(|(i, v)| *v = ab[i][0] * g[i] + ab[i][1]);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sliding_window_matches_exact_rectangle() {
        let (w, h) = (17usize, 113usize);
        let raw: Vec<_> = (0..w * h)
            .map(|i| {
                [
                    ((i * 17 + 3) % 43) as f32 / 42.,
                    ((i * 23 + 4) % 19) as f32 / 18.,
                ]
            })
            .collect();
        for r in [1, 7, 32, 50, 150] {
            let mut filtered = raw.clone();
            mean(&mut filtered, w, r);
            for (i, d) in filtered.iter().enumerate() {
                let (x, y) = (i % w, i / w);
                let mut sum = [0f64; 2];
                let mut n = 0.;
                for yy in y.saturating_sub(r)..h.min(y + r + 1) {
                    for xx in x.saturating_sub(r)..w.min(x + r + 1) {
                        let v = raw[yy * w + xx];
                        sum[0] += v[0] as f64;
                        sum[1] += v[1] as f64;
                        n += 1.;
                    }
                }
                for k in 0..2 {
                    assert!((d[k] as f64 - sum[k] / n).abs() < 1e-7);
                }
            }
        }
    }
}
