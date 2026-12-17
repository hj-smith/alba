//! 单通道浮点平面：配准、特征与金字塔共用的最小图像容器。
use alba_model::{ColorDomain, ImageF32};
use rayon::prelude::*;

#[derive(Debug, Clone, PartialEq)]
pub struct Plane {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl Plane {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0.0; w * h],
        }
    }

    pub fn filled(w: usize, h: usize, v: f32) -> Self {
        Self {
            w,
            h,
            data: vec![v; w * h],
        }
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.w + x]
    }

    #[inline]
    pub fn clamped(&self, x: isize, y: isize) -> f32 {
        let x = x.clamp(0, self.w as isize - 1) as usize;
        let y = y.clamp(0, self.h as isize - 1) as usize;
        self.data[y * self.w + x]
    }

    /// 双线性采样，越界按边缘延拓。
    #[inline]
    pub fn sample(&self, x: f32, y: f32) -> f32 {
        let x = x.clamp(0.0, (self.w - 1) as f32);
        let y = y.clamp(0.0, (self.h - 1) as f32);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let r0 = self.data[y0 * self.w + x0] * (1.0 - fx) + self.data[y0 * self.w + x1] * fx;
        let r1 = self.data[y1 * self.w + x0] * (1.0 - fx) + self.data[y1 * self.w + x1] * fx;
        r0 * (1.0 - fy) + r1 * fy
    }

    pub fn map(&self, f: impl Fn(f32) -> f32 + Sync) -> Plane {
        Plane {
            w: self.w,
            h: self.h,
            data: self.data.par_iter().map(|&v| f(v)).collect(),
        }
    }

    /// 可分离高斯模糊（边缘延拓）。
    pub fn blur(&self, sigma: f32) -> Plane {
        if sigma <= 0.0 {
            return self.clone();
        }
        let k = gaussian_kernel(sigma);
        let tmp = convolve_rows(self, &k);
        convolve_cols(&tmp, &k)
    }

    /// 二项式 [1 4 6 4 1]/16 低通后 2 倍抽取，尺寸向上取整。
    pub fn downsample(&self) -> Plane {
        let k = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
        let blurred = convolve_cols(&convolve_rows(self, &k), &k);
        let w = self.w.div_ceil(2).max(1);
        let h = self.h.div_ceil(2).max(1);
        let mut out = Plane::new(w, h);
        out.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                *v = blurred.at((2 * x).min(self.w - 1), (2 * y).min(self.h - 1));
            }
        });
        out
    }

    /// 2×2 平均缩小（用于权重 / 有效性掩膜）。
    pub fn box_down(&self) -> Plane {
        let w = self.w.div_ceil(2).max(1);
        let h = self.h.div_ceil(2).max(1);
        let mut out = Plane::new(w, h);
        out.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                let xs = [(2 * x).min(self.w - 1), (2 * x + 1).min(self.w - 1)];
                let ys = [(2 * y).min(self.h - 1), (2 * y + 1).min(self.h - 1)];
                *v = (self.at(xs[0], ys[0])
                    + self.at(xs[1], ys[0])
                    + self.at(xs[0], ys[1])
                    + self.at(xs[1], ys[1]))
                    * 0.25;
            }
        });
        out
    }

    /// 中心差分梯度。
    pub fn gradients(&self) -> (Plane, Plane) {
        let mut gx = Plane::new(self.w, self.h);
        let mut gy = Plane::new(self.w, self.h);
        gx.data
            .par_chunks_mut(self.w)
            .zip(gy.data.par_chunks_mut(self.w))
            .enumerate()
            .for_each(|(y, (rx, ry))| {
                let yi = y as isize;
                for x in 0..self.w {
                    let xi = x as isize;
                    rx[x] = 0.5 * (self.clamped(xi + 1, yi) - self.clamped(xi - 1, yi));
                    ry[x] = 0.5 * (self.clamped(xi, yi + 1) - self.clamped(xi, yi - 1));
                }
            });
        (gx, gy)
    }

    /// 方框模糊（半径 r，边缘延拓）。
    pub fn box_blur(&self, r: usize) -> Plane {
        let n = 2 * r + 1;
        let k = vec![1.0 / n as f32; n];
        convolve_cols(&convolve_rows(self, &k), &k)
    }
}

pub fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    let r = (sigma * 3.0).ceil().max(1.0) as isize;
    let mut k: Vec<f32> = (-r..=r)
        .map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp())
        .collect();
    let s: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    k
}

fn convolve_rows(p: &Plane, k: &[f32]) -> Plane {
    let r = (k.len() / 2) as isize;
    let mut out = Plane::new(p.w, p.h);
    out.data
        .par_chunks_mut(p.w)
        .enumerate()
        .for_each(|(y, row)| {
            let src = &p.data[y * p.w..(y + 1) * p.w];
            let last = p.w as isize - 1;
            for (x, o) in row.iter_mut().enumerate() {
                let mut s = 0.0;
                for (j, &kv) in k.iter().enumerate() {
                    let xx = (x as isize + j as isize - r).clamp(0, last) as usize;
                    s += kv * src[xx];
                }
                *o = s;
            }
        });
    out
}

fn convolve_cols(p: &Plane, k: &[f32]) -> Plane {
    let r = (k.len() / 2) as isize;
    let mut out = Plane::new(p.w, p.h);
    let last = p.h as isize - 1;
    out.data
        .par_chunks_mut(p.w)
        .enumerate()
        .for_each(|(y, row)| {
            for (j, &kv) in k.iter().enumerate() {
                let yy = (y as isize + j as isize - r).clamp(0, last) as usize;
                let src = &p.data[yy * p.w..(yy + 1) * p.w];
                for (o, s) in row.iter_mut().zip(src) {
                    *o += kv * s;
                }
            }
        });
    out
}

/// 亮度系数随色彩域选取：Rec.2020 用 BT.2020，其余按 BT.709。
pub fn luma_weights(domain: &ColorDomain) -> [f32; 3] {
    match domain {
        ColorDomain::LinearRec2020 => [0.2627, 0.6780, 0.0593],
        _ => [0.2126, 0.7152, 0.0722],
    }
}

pub fn luma(img: &ImageF32) -> Plane {
    let k = luma_weights(&img.domain);
    Plane {
        w: img.width as usize,
        h: img.height as usize,
        data: img
            .data
            .par_chunks_exact(3)
            .map(|p| k[0] * p[0] + k[1] * p[1] + k[2] * p[2])
            .collect(),
    }
}

/// 交错 RGB 图像的双线性采样（越界按边缘延拓）。
#[inline]
pub fn sample_rgb(img: &ImageF32, x: f32, y: f32) -> [f32; 3] {
    let w = img.width as usize;
    let h = img.height as usize;
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let d = &img.data;
    let mut out = [0.0; 3];
    for (c, o) in out.iter_mut().enumerate() {
        let a = d[(y0 * w + x0) * 3 + c];
        let b = d[(y0 * w + x1) * 3 + c];
        let e = d[(y1 * w + x0) * 3 + c];
        let f = d[(y1 * w + x1) * 3 + c];
        *o = (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (e * (1.0 - fx) + f * fx) * fy;
    }
    out
}

/// 选出切片中位数（会打乱顺序）。
pub fn median_in_place(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let n = v.len();
    let mid = n / 2;
    let (_, m, _) = v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let m = *m;
    if n % 2 == 1 {
        m
    } else {
        let lo = v[..mid].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        0.5 * (lo + m)
    }
}

/// 高斯消元（列主元）解 n×n 线性方程组。
pub fn solve_linear(mut a: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let piv =
            (col..n).max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))?;
        if a[piv * n + col].abs() < 1e-14 {
            return None;
        }
        if piv != col {
            for k in 0..n {
                a.swap(piv * n + k, col * n + k);
            }
            b.swap(piv, col);
        }
        for r in col + 1..n {
            let f = a[r * n + col] / a[col * n + col];
            if f != 0.0 {
                for k in col..n {
                    a[r * n + k] -= f * a[col * n + k];
                }
                b[r] -= f * b[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r * n + k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r * n + r];
    }
    Some(x)
}
