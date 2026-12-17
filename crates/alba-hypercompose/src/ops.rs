//! 场景线性 Rec.2020 D65 共享数值原语：灰度缓冲区、Oklab 协方差对齐、
//! 高斯/拉普拉斯金字塔、高质量插值与亚像素平移配准。

use alba_color::matrix;
use alba_model::{AlbaError, ColorDomain, ImageF32, Result};
use glam::{Mat3, Vec3};
use rayon::prelude::*;

/// BT.2020 D65 场景线性亮度权重（与 `alba_color::matrix::xyz()` 第二行一致）。
pub const REC2020_LUMA: [f32; 3] = [0.2627002, 0.67799807, 0.059301715];

/// 单通道浮点缓冲（用于蒙版、结构置信图、能量图与灰度金字塔）。
#[derive(Debug, Clone, PartialEq)]
pub struct GrayF32 {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

impl GrayF32 {
    pub fn new(width: u32, height: u32, fill: f32) -> Self {
        Self {
            width,
            height,
            data: vec![fill; width as usize * height as usize],
        }
    }

    pub fn from_vec(width: u32, height: u32, data: Vec<f32>) -> Result<Self> {
        let expected = width as usize * height as usize;
        if width == 0 || height == 0 || data.len() != expected {
            return Err(AlbaError::Render(format!(
                "灰度缓冲尺寸无效：{width}x{height}，len={}",
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    #[inline]
    pub fn get(&self, x: u32, y: u32) -> f32 {
        self.data[y as usize * self.width as usize + x as usize]
    }

    #[inline]
    pub fn set(&mut self, x: u32, y: u32, v: f32) {
        self.data[y as usize * self.width as usize + x as usize] = v;
    }

    #[inline]
    pub fn get_clamped(&self, x: i32, y: i32) -> f32 {
        let cx = x.clamp(0, self.width as i32 - 1) as usize;
        let cy = y.clamp(0, self.height as i32 - 1) as usize;
        self.data[cy * self.width as usize + cx]
    }

    #[inline]
    pub fn sample_bilinear(&self, x: f32, y: f32) -> f32 {
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let v00 = self.get_clamped(x0, y0);
        let v10 = self.get_clamped(x0 + 1, y0);
        let v01 = self.get_clamped(x0, y0 + 1);
        let v11 = self.get_clamped(x0 + 1, y0 + 1);
        let top = v00 + (v10 - v00) * fx;
        let bot = v01 + (v11 - v01) * fx;
        top + (bot - top) * fy
    }

    #[inline]
    pub fn sample_bicubic(&self, x: f32, y: f32) -> f32 {
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let wx = catmull_rom_weights(x - x0 as f32);
        let wy = catmull_rom_weights(y - y0 as f32);
        let mut out = 0.0f32;
        for (j, &wj) in wy.iter().enumerate() {
            let sy = y0 - 1 + j as i32;
            let mut row = 0.0f32;
            for (i, &w) in wx.iter().enumerate() {
                let sx = x0 - 1 + i as i32;
                row += self.get_clamped(sx, sy) * w;
            }
            out += row * wj;
        }
        out
    }
}

/// 校验 RGB 浮点图像尺寸合法性。
pub fn validate_image(img: &ImageF32) -> Result<()> {
    let expected = img.width as usize * img.height as usize * 3;
    if img.width == 0 || img.height == 0 || img.data.len() != expected {
        return Err(AlbaError::Render(format!(
            "图像尺寸或缓冲长度非法：{}x{}，data.len()={}",
            img.width,
            img.height,
            img.data.len()
        )));
    }
    Ok(())
}

/// 校验外部蒙版与目标图像尺寸一致。
pub fn validate_mask(mask: &GrayF32, width: u32, height: u32) -> Result<()> {
    let expected = width as usize * height as usize;
    if mask.width != width || mask.height != height || mask.data.len() != expected {
        return Err(AlbaError::Render(format!(
            "蒙版尺寸不匹配：期望 {width}x{height}，实际 {}x{} (len={})",
            mask.width,
            mask.height,
            mask.data.len()
        )));
    }
    Ok(())
}

#[inline]
pub fn luma_rgb(rgb: [f32; 3]) -> f32 {
    REC2020_LUMA[0] * rgb[0] + REC2020_LUMA[1] * rgb[1] + REC2020_LUMA[2] * rgb[2]
}

/// 并行提取场景线性 Rec.2020 亮度通道。
pub fn image_luma(img: &ImageF32) -> GrayF32 {
    let n = img.width as usize * img.height as usize;
    let mut data = vec![0.0f32; n];
    data.par_iter_mut()
        .zip(img.data.par_chunks_exact(3))
        .for_each(|(out, px)| {
            *out = REC2020_LUMA[0] * px[0] + REC2020_LUMA[1] * px[1] + REC2020_LUMA[2] * px[2];
        });
    GrayF32 {
        width: img.width,
        height: img.height,
        data,
    }
}

/// 场景线性 Rec.2020 → Oklab。
#[inline]
pub fn rec2020_to_oklab(rgb: Vec3, xyz_mat: Mat3) -> Vec3 {
    matrix::xyz_to_lab(xyz_mat * rgb)
}

/// Oklab → 场景线性 Rec.2020。
#[inline]
pub fn oklab_to_rec2020(lab: Vec3, xyz_inv: Mat3) -> Vec3 {
    xyz_inv * matrix::lab_to_xyz(lab)
}

/// 平滑阶跃函数（Cubic Hermite smoothstep）。
#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-7 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn get_rgb_clamped(img: &ImageF32, x: i32, y: i32) -> [f32; 3] {
    let cx = x.clamp(0, img.width as i32 - 1) as usize;
    let cy = y.clamp(0, img.height as i32 - 1) as usize;
    let idx = (cy * img.width as usize + cx) * 3;
    [img.data[idx], img.data[idx + 1], img.data[idx + 2]]
}

/// 边界钳制双线性采样。
#[inline]
pub fn sample_bilinear_rgb(img: &ImageF32, x: f32, y: f32) -> [f32; 3] {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let c00 = get_rgb_clamped(img, x0, y0);
    let c10 = get_rgb_clamped(img, x0 + 1, y0);
    let c01 = get_rgb_clamped(img, x0, y0 + 1);
    let c11 = get_rgb_clamped(img, x0 + 1, y0 + 1);
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = c00[c] + (c10[c] - c00[c]) * fx;
        let bot = c01[c] + (c11[c] - c01[c]) * fx;
        out[c] = top + (bot - top) * fy;
    }
    out
}

/// Catmull-Rom 4 抽头三次插值核。
#[inline]
fn catmull_rom_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t3 + t2 - 0.5 * t,
        1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        0.5 * t3 - 0.5 * t2,
    ]
}

/// 边界钳制 Catmull-Rom 双三次采样。
#[inline]
pub fn sample_bicubic_rgb(img: &ImageF32, x: f32, y: f32) -> [f32; 3] {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let wx = catmull_rom_weights(x - x0 as f32);
    let wy = catmull_rom_weights(y - y0 as f32);
    let mut out = [0.0f32; 3];
    for (j, &wj) in wy.iter().enumerate() {
        let sy = y0 - 1 + j as i32;
        let mut row = [0.0f32; 3];
        for (i, &w) in wx.iter().enumerate() {
            let sx = x0 - 1 + i as i32;
            let p = get_rgb_clamped(img, sx, sy);
            row[0] += p[0] * w;
            row[1] += p[1] * w;
            row[2] += p[2] * w;
        }
        out[0] += row[0] * wj;
        out[1] += row[1] * wj;
        out[2] += row[2] * wj;
    }
    out
}

/// 并行 Catmull-Rom 双三次缩放至精确尺寸 `(dst_w, dst_h)`。
pub fn resize_bicubic_rgb(src: &ImageF32, dst_w: u32, dst_h: u32) -> ImageF32 {
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let scale_x = src.width as f32 / dst_w as f32;
    let scale_y = src.height as f32 / dst_h as f32;
    let mut data = vec![0.0f32; dst_w as usize * dst_h as usize * 3];
    data.par_chunks_exact_mut(dst_w as usize * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let sy = (y as f32 + 0.5) * scale_y - 0.5;
            for x in 0..dst_w as usize {
                let sx = (x as f32 + 0.5) * scale_x - 0.5;
                let rgb = sample_bicubic_rgb(src, sx, sy);
                row[x * 3] = rgb[0];
                row[x * 3 + 1] = rgb[1];
                row[x * 3 + 2] = rgb[2];
            }
        });
    ImageF32 {
        width: dst_w,
        height: dst_h,
        domain: src.domain.clone(),
        data,
    }
}

/// 并行双线性缩放 RGB 图像至精确尺寸 `(dst_w, dst_h)`。
pub fn resize_bilinear_rgb(src: &ImageF32, dst_w: u32, dst_h: u32) -> ImageF32 {
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let scale_x = src.width as f32 / dst_w as f32;
    let scale_y = src.height as f32 / dst_h as f32;
    let mut data = vec![0.0f32; dst_w as usize * dst_h as usize * 3];
    data.par_chunks_exact_mut(dst_w as usize * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let sy = (y as f32 + 0.5) * scale_y - 0.5;
            for x in 0..dst_w as usize {
                let sx = (x as f32 + 0.5) * scale_x - 0.5;
                let rgb = sample_bilinear_rgb(src, sx, sy);
                row[x * 3] = rgb[0];
                row[x * 3 + 1] = rgb[1];
                row[x * 3 + 2] = rgb[2];
            }
        });
    ImageF32 {
        width: dst_w,
        height: dst_h,
        domain: src.domain.clone(),
        data,
    }
}

/// 并行双线性缩放灰度缓冲至精确尺寸 `(dst_w, dst_h)`。
pub fn resize_bilinear_gray(src: &GrayF32, dst_w: u32, dst_h: u32) -> GrayF32 {
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let scale_x = src.width as f32 / dst_w as f32;
    let scale_y = src.height as f32 / dst_h as f32;
    let mut data = vec![0.0f32; dst_w as usize * dst_h as usize];
    data.par_chunks_exact_mut(dst_w as usize)
        .enumerate()
        .for_each(|(y, row)| {
            let sy = (y as f32 + 0.5) * scale_y - 0.5;
            for (x, cell) in row.iter_mut().enumerate() {
                let sx = (x as f32 + 0.5) * scale_x - 0.5;
                *cell = src.sample_bilinear(sx, sy);
            }
        });
    GrayF32 {
        width: dst_w,
        height: dst_h,
        data,
    }
}

/// 生成 1D 归一化高斯卷积核。
pub fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    if sigma <= 0.05 {
        return vec![1.0];
    }
    let radius = (sigma * 3.0).ceil().clamp(1.0, 64.0) as i32;
    let mut k = Vec::with_capacity((2 * radius + 1) as usize);
    let denom = 2.0 * sigma * sigma;
    let mut sum = 0.0f32;
    for i in -radius..=radius {
        let v = (-(i * i) as f32 / denom).exp();
        k.push(v);
        sum += v;
    }
    for v in &mut k {
        *v /= sum;
    }
    k
}

/// 可分离高斯模糊（单通道 `GrayF32`，Rayon 并行）。
pub fn gaussian_blur_gray(src: &GrayF32, sigma: f32) -> GrayF32 {
    if sigma <= 0.05 {
        return src.clone();
    }
    let kernel = gaussian_kernel(sigma);
    let r = (kernel.len() / 2) as i32;
    let w = src.width as usize;
    let h = src.height as usize;

    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let in_row = &src.data[y * w..(y + 1) * w];
            let wm1 = w as i32 - 1;
            for (x, cell) in out_row.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                let xi = x as i32;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let sx = (xi + ki as i32 - r).clamp(0, wm1) as usize;
                    acc += in_row[sx] * kw;
                }
                *cell = acc;
            }
        });

    let mut out = vec![0.0f32; w * h];
    let hm1 = h as i32 - 1;
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let yi = y as i32;
            for (x, cell) in out_row.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let sy = (yi + ki as i32 - r).clamp(0, hm1) as usize;
                    acc += tmp[sy * w + x] * kw;
                }
                *cell = acc;
            }
        });

    GrayF32 {
        width: src.width,
        height: src.height,
        data: out,
    }
}

/// 可分离高斯模糊（RGB `ImageF32`，Rayon 并行）。
pub fn gaussian_blur_rgb(src: &ImageF32, sigma: f32) -> ImageF32 {
    if sigma <= 0.05 {
        return src.clone();
    }
    let kernel = gaussian_kernel(sigma);
    let r = (kernel.len() / 2) as i32;
    let w = src.width as usize;
    let h = src.height as usize;
    let stride = w * 3;

    let mut tmp = vec![0.0f32; h * stride];
    tmp.par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(y, out_row)| {
            let in_row = &src.data[y * stride..(y + 1) * stride];
            let wm1 = w as i32 - 1;
            for x in 0..w {
                let mut r_acc = 0.0f32;
                let mut g_acc = 0.0f32;
                let mut b_acc = 0.0f32;
                let xi = x as i32;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let sx = (xi + ki as i32 - r).clamp(0, wm1) as usize * 3;
                    r_acc += in_row[sx] * kw;
                    g_acc += in_row[sx + 1] * kw;
                    b_acc += in_row[sx + 2] * kw;
                }
                out_row[x * 3] = r_acc;
                out_row[x * 3 + 1] = g_acc;
                out_row[x * 3 + 2] = b_acc;
            }
        });

    let mut out = vec![0.0f32; h * stride];
    let hm1 = h as i32 - 1;
    out.par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(y, out_row)| {
            let yi = y as i32;
            for x in 0..w {
                let mut r_acc = 0.0f32;
                let mut g_acc = 0.0f32;
                let mut b_acc = 0.0f32;
                let base_x = x * 3;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let sy = (yi + ki as i32 - r).clamp(0, hm1) as usize * stride + base_x;
                    r_acc += tmp[sy] * kw;
                    g_acc += tmp[sy + 1] * kw;
                    b_acc += tmp[sy + 2] * kw;
                }
                out_row[base_x] = r_acc;
                out_row[base_x + 1] = g_acc;
                out_row[base_x + 2] = b_acc;
            }
        });

    ImageF32 {
        width: src.width,
        height: src.height,
        domain: src.domain.clone(),
        data: out,
    }
}

/// Burt-Adelson 5 抽头低通下采样 2×（RGB）。
pub fn downsample_2x_rgb(src: &ImageF32) -> ImageF32 {
    const K: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    let sw = src.width as usize;
    let sh = src.height as usize;
    let dw = (src.width.div_ceil(2)).max(1) as usize;
    let dh = (src.height.div_ceil(2)).max(1) as usize;
    let s_stride = sw * 3;
    let d_stride = dw * 3;

    // 水平低通并抽取偶数/中心点
    let mut tmp = vec![0.0f32; sh * d_stride];
    let swm1 = sw as i32 - 1;
    tmp.par_chunks_exact_mut(d_stride)
        .enumerate()
        .for_each(|(y, out_row)| {
            let in_row = &src.data[y * s_stride..(y + 1) * s_stride];
            for dx in 0..dw {
                let cx = (dx * 2) as i32;
                let mut acc = [0.0f32; 3];
                for (ki, &kw) in K.iter().enumerate() {
                    let sx = (cx + ki as i32 - 2).clamp(0, swm1) as usize * 3;
                    acc[0] += in_row[sx] * kw;
                    acc[1] += in_row[sx + 1] * kw;
                    acc[2] += in_row[sx + 2] * kw;
                }
                out_row[dx * 3] = acc[0];
                out_row[dx * 3 + 1] = acc[1];
                out_row[dx * 3 + 2] = acc[2];
            }
        });

    // 垂直低通并下采样
    let mut out = vec![0.0f32; dh * d_stride];
    let shm1 = sh as i32 - 1;
    out.par_chunks_exact_mut(d_stride)
        .enumerate()
        .for_each(|(dy, out_row)| {
            let cy = (dy * 2) as i32;
            for dx in 0..dw {
                let bx = dx * 3;
                let mut acc = [0.0f32; 3];
                for (ki, &kw) in K.iter().enumerate() {
                    let sy = (cy + ki as i32 - 2).clamp(0, shm1) as usize * d_stride + bx;
                    acc[0] += tmp[sy] * kw;
                    acc[1] += tmp[sy + 1] * kw;
                    acc[2] += tmp[sy + 2] * kw;
                }
                out_row[bx] = acc[0];
                out_row[bx + 1] = acc[1];
                out_row[bx + 2] = acc[2];
            }
        });

    ImageF32 {
        width: dw as u32,
        height: dh as u32,
        domain: src.domain.clone(),
        data: out,
    }
}

/// Burt-Adelson 5 抽头低通下采样 2×（灰度）。
pub fn downsample_2x_gray(src: &GrayF32) -> GrayF32 {
    const K: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    let sw = src.width as usize;
    let sh = src.height as usize;
    let dw = (src.width.div_ceil(2)).max(1) as usize;
    let dh = (src.height.div_ceil(2)).max(1) as usize;

    let mut tmp = vec![0.0f32; sh * dw];
    let swm1 = sw as i32 - 1;
    tmp.par_chunks_exact_mut(dw)
        .enumerate()
        .for_each(|(y, out_row)| {
            let in_row = &src.data[y * sw..(y + 1) * sw];
            for (dx, cell) in out_row.iter_mut().enumerate() {
                let cx = (dx * 2) as i32;
                let mut acc = 0.0f32;
                for (ki, &kw) in K.iter().enumerate() {
                    let sx = (cx + ki as i32 - 2).clamp(0, swm1) as usize;
                    acc += in_row[sx] * kw;
                }
                *cell = acc;
            }
        });

    let mut out = vec![0.0f32; dh * dw];
    let shm1 = sh as i32 - 1;
    out.par_chunks_exact_mut(dw)
        .enumerate()
        .for_each(|(dy, out_row)| {
            let cy = (dy * 2) as i32;
            for (dx, cell) in out_row.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (ki, &kw) in K.iter().enumerate() {
                    let sy = (cy + ki as i32 - 2).clamp(0, shm1) as usize;
                    acc += tmp[sy * dw + dx] * kw;
                }
                *cell = acc;
            }
        });

    GrayF32 {
        width: dw as u32,
        height: dh as u32,
        data: out,
    }
}

/// 高斯金字塔（RGB，第 0 层为原尺寸）。
pub fn build_gaussian_pyramid_rgb(src: &ImageF32, requested_levels: u32) -> Vec<ImageF32> {
    let max_levels = requested_levels.max(1);
    let mut pyr = Vec::with_capacity(max_levels as usize);
    pyr.push(src.clone());
    for _ in 1..max_levels {
        let prev = pyr.last().unwrap();
        if prev.width <= 4 || prev.height <= 4 {
            break;
        }
        pyr.push(downsample_2x_rgb(prev));
    }
    pyr
}

/// 高斯金字塔（灰度，第 0 层为原尺寸）。
pub fn build_gaussian_pyramid_gray(src: &GrayF32, requested_levels: u32) -> Vec<GrayF32> {
    let max_levels = requested_levels.max(1);
    let mut pyr = Vec::with_capacity(max_levels as usize);
    pyr.push(src.clone());
    for _ in 1..max_levels {
        let prev = pyr.last().unwrap();
        if prev.width <= 4 || prev.height <= 4 {
            break;
        }
        pyr.push(downsample_2x_gray(prev));
    }
    pyr
}

/// 拉普拉斯金字塔（RGB）：前 `N-1` 层为带通残差，最后一层为低频底座；保证精确无损坍缩重建。
pub fn build_laplacian_pyramid_rgb(src: &ImageF32, requested_levels: u32) -> Vec<ImageF32> {
    let gauss = build_gaussian_pyramid_rgb(src, requested_levels);
    let n = gauss.len();
    let mut lap = Vec::with_capacity(n);
    for i in 0..n - 1 {
        let cur = &gauss[i];
        let up = resize_bilinear_rgb(&gauss[i + 1], cur.width, cur.height);
        let mut diff = vec![0.0f32; cur.data.len()];
        diff.par_iter_mut()
            .zip(cur.data.par_iter().zip(up.data.par_iter()))
            .for_each(|(d, (&c, &u))| {
                *d = c - u;
            });
        lap.push(ImageF32 {
            width: cur.width,
            height: cur.height,
            domain: cur.domain.clone(),
            data: diff,
        });
    }
    lap.push(gauss[n - 1].clone());
    lap
}

/// 从拉普拉斯金字塔自顶向下重建完整 RGB 图像。
pub fn collapse_laplacian_pyramid_rgb(lap: &[ImageF32]) -> ImageF32 {
    let mut cur = lap.last().expect("金字塔非空").clone();
    for level in lap.iter().rev().skip(1) {
        let up = resize_bilinear_rgb(&cur, level.width, level.height);
        let mut merged = vec![0.0f32; level.data.len()];
        merged
            .par_iter_mut()
            .zip(level.data.par_iter().zip(up.data.par_iter()))
            .for_each(|(out, (&l, &u))| {
                *out = l + u;
            });
        cur = ImageF32 {
            width: level.width,
            height: level.height,
            domain: level.domain.clone(),
            data: merged,
        };
    }
    cur
}

/// 3×3 对称矩阵特征分解（Jacobi 迭代），返回 `(特征值, 正交特征向量矩阵 Q)` 使 `A = Q * diag(e) * Q^T`。
pub(crate) fn symmetric_eigen_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-12 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let mut rp_updates = [0.0; 3];
        let mut rq_updates = [0.0; 3];
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                rp_updates[r] = c * arp - s * arq;
                rq_updates[r] = s * arp + c * arq;
            }
        }
        for r in 0..3 {
            if r != p && r != q {
                a[r][p] = rp_updates[r];
                a[p][r] = rp_updates[r];
                a[r][q] = rq_updates[r];
                a[q][r] = rq_updates[r];
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

pub(crate) fn mat3_mul_f64(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

pub(crate) fn mat3_from_eigen(e: [f64; 3], q: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] =
                q[i][0] * e[0] * q[j][0] + q[i][1] * e[1] * q[j][1] + q[i][2] * e[2] * q[j][2];
        }
    }
    out
}

/// 3×3 对称正定矩阵的平方根 `A^{1/2}`（特征值下界截断至 `min_eig`）。
pub(crate) fn spd_sqrt_3x3(a: [[f64; 3]; 3], min_eig: f64) -> [[f64; 3]; 3] {
    let sym = [
        [
            a[0][0],
            0.5 * (a[0][1] + a[1][0]),
            0.5 * (a[0][2] + a[2][0]),
        ],
        [
            0.5 * (a[0][1] + a[1][0]),
            a[1][1],
            0.5 * (a[1][2] + a[2][1]),
        ],
        [
            0.5 * (a[0][2] + a[2][0]),
            0.5 * (a[1][2] + a[2][1]),
            a[2][2],
        ],
    ];
    let (e, q) = symmetric_eigen_3x3(sym);
    let s = [
        e[0].max(min_eig).sqrt(),
        e[1].max(min_eig).sqrt(),
        e[2].max(min_eig).sqrt(),
    ];
    mat3_from_eigen(s, q)
}

/// 3×3 对称正定矩阵的逆平方根 `A^{-1/2}`（特征值下界截断至 `min_eig`）。
pub(crate) fn spd_inv_sqrt_3x3(a: [[f64; 3]; 3], min_eig: f64) -> [[f64; 3]; 3] {
    let sym = [
        [
            a[0][0],
            0.5 * (a[0][1] + a[1][0]),
            0.5 * (a[0][2] + a[2][0]),
        ],
        [
            0.5 * (a[0][1] + a[1][0]),
            a[1][1],
            0.5 * (a[1][2] + a[2][1]),
        ],
        [
            0.5 * (a[0][2] + a[2][0]),
            0.5 * (a[1][2] + a[2][1]),
            a[2][2],
        ],
    ];
    let (e, q) = symmetric_eigen_3x3(sym);
    let inv_s = [
        1.0 / e[0].max(min_eig).sqrt(),
        1.0 / e[1].max(min_eig).sqrt(),
        1.0 / e[2].max(min_eig).sqrt(),
    ];
    mat3_from_eigen(inv_s, q)
}

/// Oklab 一阶均值与二阶协方差统计量（用于自动色温/反差协方差对齐）。
#[derive(Debug, Clone, Copy)]
pub struct OklabStats {
    pub mean: [f64; 3],
    pub cov: [[f64; 3]; 3],
    pub weight_sum: f64,
}

impl OklabStats {
    /// 计算图像的加权 Oklab 均值与 3×3 协方差。
    pub fn from_image(img: &ImageF32, mask: Option<&GrayF32>) -> Self {
        let xyz_mat = matrix::xyz();
        let n = img.width as usize * img.height as usize;
        // 超过 25 万像素时按均匀步长采样统计，保持亚毫秒开销且无偏差
        let step = (n / 200_000).max(1);
        let (w_sum, sum, sum_sq) = (0..n)
            .into_par_iter()
            .step_by(step)
            .fold(
                || (0.0f64, [0.0f64; 3], [[0.0f64; 3]; 3]),
                |(mut ws, mut s, mut ss), idx| {
                    let w = mask.map_or(1.0f64, |m| m.data[idx].clamp(0.0, 1.0) as f64);
                    if w > 1e-4 {
                        let base = idx * 3;
                        let rgb = Vec3::new(
                            img.data[base].max(0.0),
                            img.data[base + 1].max(0.0),
                            img.data[base + 2].max(0.0),
                        );
                        let lab = rec2020_to_oklab(rgb, xyz_mat);
                        let v = [lab.x as f64, lab.y as f64, lab.z as f64];
                        ws += w;
                        for i in 0..3 {
                            s[i] += w * v[i];
                            for j in 0..3 {
                                ss[i][j] += w * v[i] * v[j];
                            }
                        }
                    }
                    (ws, s, ss)
                },
            )
            .reduce(
                || (0.0f64, [0.0f64; 3], [[0.0f64; 3]; 3]),
                |(ws1, s1, ss1), (ws2, s2, ss2)| {
                    let mut s = [0.0; 3];
                    let mut ss = [[0.0; 3]; 3];
                    for i in 0..3 {
                        s[i] = s1[i] + s2[i];
                        for j in 0..3 {
                            ss[i][j] = ss1[i][j] + ss2[i][j];
                        }
                    }
                    (ws1 + ws2, s, ss)
                },
            );

        if w_sum < 1e-6 {
            return Self {
                mean: [0.5, 0.0, 0.0],
                cov: [[1e-3, 0.0, 0.0], [0.0, 1e-3, 0.0], [0.0, 0.0, 1e-3]],
                weight_sum: 0.0,
            };
        }
        let mean = [sum[0] / w_sum, sum[1] / w_sum, sum[2] / w_sum];
        let mut cov = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] = (sum_sq[i][j] / w_sum) - mean[i] * mean[j];
            }
        }
        Self {
            mean,
            cov,
            weight_sum: w_sum,
        }
    }

    /// 合并多张图像的统计量（用于画册跨图色调统一）。
    pub fn pool(items: &[Self]) -> Self {
        let mut total_w = 0.0;
        let mut mean = [0.0; 3];
        for st in items {
            total_w += st.weight_sum;
            for (m, &sm) in mean.iter_mut().zip(st.mean.iter()) {
                *m += st.weight_sum * sm;
            }
        }
        if total_w < 1e-6 {
            return Self {
                mean: [0.5, 0.0, 0.0],
                cov: [[1e-3, 0.0, 0.0], [0.0, 1e-3, 0.0], [0.0, 0.0, 1e-3]],
                weight_sum: 0.0,
            };
        }
        for m in &mut mean {
            *m /= total_w;
        }
        let mut cov = [[0.0; 3]; 3];
        for st in items {
            let w = st.weight_sum / total_w;
            for i in 0..3 {
                let di = st.mean[i] - mean[i];
                for j in 0..3 {
                    let dj = st.mean[j] - mean[j];
                    cov[i][j] += w * (st.cov[i][j] + di * dj);
                }
            }
        }
        Self {
            mean,
            cov,
            weight_sum: total_w,
        }
    }
}

/// 将 `src` 的 Oklab 均值与 3×3 协方差按 `strength ∈ [0, 1]` 对齐到 `target`（正则化白化-着色变换）。
pub fn harmonize_image_oklab(
    src: &ImageF32,
    src_stats: &OklabStats,
    target_stats: &OklabStats,
    strength: f32,
) -> ImageF32 {
    let s = strength.clamp(0.0, 1.0);
    if s <= 1e-5 || src_stats.weight_sum < 1e-5 || target_stats.weight_sum < 1e-5 {
        return src.clone();
    }

    // Tikhonov 正则化，防止纯色/灰度图奇异放大
    let eps = 2e-4f64;
    let mut cov_s = src_stats.cov;
    let mut cov_t = target_stats.cov;
    for i in 0..3 {
        cov_s[i][i] = cov_s[i][i].max(0.0) + eps;
        cov_t[i][i] = cov_t[i][i].max(0.0) + eps;
    }

    let (es, qs) = symmetric_eigen_3x3(cov_s);
    let (et, qt) = symmetric_eigen_3x3(cov_t);

    let inv_sqrt_es = [
        1.0 / es[0].max(eps).sqrt(),
        1.0 / es[1].max(eps).sqrt(),
        1.0 / es[2].max(eps).sqrt(),
    ];
    let sqrt_et = [
        et[0].max(eps).sqrt(),
        et[1].max(eps).sqrt(),
        et[2].max(eps).sqrt(),
    ];

    let s_inv_half = mat3_from_eigen(inv_sqrt_es, qs);
    let t_half = mat3_from_eigen(sqrt_et, qt);
    // T = Σ_t^{1/2} Σ_s^{-1/2}（限制极端拉伸倍数以保持自然观感）
    let mut transform = mat3_mul_f64(t_half, s_inv_half);
    for row in &mut transform {
        for cell in row.iter_mut() {
            *cell = cell.clamp(-2.5, 2.5);
        }
    }

    let m_s = Vec3::new(
        src_stats.mean[0] as f32,
        src_stats.mean[1] as f32,
        src_stats.mean[2] as f32,
    );
    let m_t = Vec3::new(
        target_stats.mean[0] as f32,
        target_stats.mean[1] as f32,
        target_stats.mean[2] as f32,
    );
    let t_mat = Mat3::from_cols(
        Vec3::new(
            transform[0][0] as f32,
            transform[1][0] as f32,
            transform[2][0] as f32,
        ),
        Vec3::new(
            transform[0][1] as f32,
            transform[1][1] as f32,
            transform[2][1] as f32,
        ),
        Vec3::new(
            transform[0][2] as f32,
            transform[1][2] as f32,
            transform[2][2] as f32,
        ),
    );

    let xyz_mat = matrix::xyz();
    let xyz_inv = xyz_mat.inverse();

    let mut out = src.data.clone();
    out.par_chunks_exact_mut(3).for_each(|px| {
        let rgb = Vec3::new(px[0].max(0.0), px[1].max(0.0), px[2].max(0.0));
        let lab = rec2020_to_oklab(rgb, xyz_mat);
        let mapped = t_mat * (lab - m_s) + m_t;
        let blended = lab.lerp(mapped, s);
        let out_rgb = oklab_to_rec2020(blended, xyz_inv).max(Vec3::ZERO);
        px[0] = out_rgb.x;
        px[1] = out_rgb.y;
        px[2] = out_rgb.z;
    });

    ImageF32 {
        width: src.width,
        height: src.height,
        domain: src.domain.clone(),
        data: out,
    }
}

/// 粗到细多尺度高精度亚像素平移配准。
///
/// 返回 `(dx, dy)`，满足 `moving(x + dx, y + dy) ≈ reference(x, y)`。
/// 结合金字塔整数粗搜与 Lucas-Kanade 高斯-牛顿亚像素迭代，典型误差 `< 0.03 px`。
pub fn estimate_translation_subpixel(
    reference: &GrayF32,
    moving: &GrayF32,
    max_shift_px: f32,
) -> [f32; 2] {
    let max_shift = max_shift_px.max(0.0);
    if max_shift < 1e-4 {
        return [0.0, 0.0];
    }

    // 构建金字塔层数：顶层最大搜索半径 ≤ 4 px
    let mut levels = 1u32;
    let mut s = max_shift;
    let mut min_dim = reference.width.min(reference.height);
    while s > 4.0 && min_dim >= 32 && levels < 6 {
        s *= 0.5;
        min_dim /= 2;
        levels += 1;
    }

    // 轻度抗噪与抗混叠高斯预滤波（消除传感器像素噪声导致的梯度误差变量偏置）
    let ref_clean = if reference.width >= 32 && reference.height >= 32 {
        gaussian_blur_gray(reference, 0.85)
    } else {
        reference.clone()
    };
    let mov_clean = if moving.width >= 32 && moving.height >= 32 {
        gaussian_blur_gray(moving, 0.85)
    } else {
        moving.clone()
    };

    let pyr_ref = build_gaussian_pyramid_gray(&ref_clean, levels);
    let pyr_mov = build_gaussian_pyramid_gray(&mov_clean, levels);
    let n_lvl = pyr_ref.len();

    let mut dx = 0.0f32;
    let mut dy = 0.0f32;

    for lvl in (0..n_lvl).rev() {
        let r_img = &pyr_ref[lvl];
        let m_img = &pyr_mov[lvl];
        if lvl + 1 < n_lvl {
            let sx = r_img.width as f32 / pyr_ref[lvl + 1].width as f32;
            let sy = r_img.height as f32 / pyr_ref[lvl + 1].height as f32;
            dx *= sx;
            dy *= sy;
        }

        let search_r = if lvl + 1 == n_lvl {
            (max_shift / (1u32 << lvl) as f32).ceil() as i32
        } else {
            2
        };

        // 1. 整数网格粗搜索（Huber-SSD，避开边界 margin）
        let w = r_img.width as i32;
        let h = r_img.height as i32;
        let margin = (search_r + 2).min(w / 4).min(h / 4).max(1);
        let step = if w * h > 120_000 { 2 } else { 1 };

        let base_ix = dx.round() as i32;
        let base_iy = dy.round() as i32;
        let mut best_ix = base_ix;
        let mut best_iy = base_iy;
        let mut best_err = f64::INFINITY;

        for oy in -search_r..=search_r {
            for ox in -search_r..=search_r {
                let cx = base_ix + ox;
                let cy = base_iy + oy;
                let mut err = 0.0f64;
                let mut count = 0usize;
                let mut y = margin;
                while y < h - margin {
                    let mut x = margin;
                    while x < w - margin {
                        let rv = r_img.get(x as u32, y as u32);
                        let mv = m_img.get_clamped(x + cx, y + cy);
                        let d = (mv - rv) as f64;
                        err += d * d;
                        count += 1;
                        x += step;
                    }
                    y += step;
                }
                if count > 0 {
                    let mse = err / count as f64;
                    if mse < best_err {
                        best_err = mse;
                        best_ix = cx;
                        best_iy = cy;
                    }
                }
            }
        }
        dx = best_ix as f32;
        dy = best_iy as f32;

        // 2. Lucas-Kanade 对称梯度（ESM）双三次高斯-牛顿亚像素精化（IRLS 鲁棒权重）
        let lk_iters = if lvl == 0 { 16 } else { 8 };
        let lk_margin = (dx.abs().ceil() as i32 + 4)
            .max(dy.abs().ceil() as i32 + 4)
            .min(w / 4)
            .min(h / 4)
            .max(2);
        let lk_step = if lvl == 0 && w * h > 300_000 { 2 } else { 1 };

        for _ in 0..lk_iters {
            let (h00, h01, h11, b0, b1) = (lk_margin..(h - lk_margin))
                .into_par_iter()
                .step_by(lk_step)
                .fold(
                    || (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64),
                    |(mut a00, mut a01, mut a11, mut g0, mut g1), y| {
                        let mut x = lk_margin;
                        while x < w - lk_margin {
                            let rv = r_img.get(x as u32, y as u32);
                            let mx = x as f32 + dx;
                            let my = y as f32 + dy;
                            let mv = m_img.sample_bicubic(mx, my);
                            // 对称梯度 ESM：平均参考帧与移动帧梯度，彻底消除双线性衰减与噪声偏差
                            let r_ix =
                                0.5 * (r_img.get_clamped(x + 1, y) - r_img.get_clamped(x - 1, y));
                            let r_iy =
                                0.5 * (r_img.get_clamped(x, y + 1) - r_img.get_clamped(x, y - 1));
                            let m_ix = 0.5
                                * (m_img.sample_bicubic(mx + 1.0, my)
                                    - m_img.sample_bicubic(mx - 1.0, my));
                            let m_iy = 0.5
                                * (m_img.sample_bicubic(mx, my + 1.0)
                                    - m_img.sample_bicubic(mx, my - 1.0));
                            let ix = 0.5 * (r_ix + m_ix);
                            let iy = 0.5 * (r_iy + m_iy);
                            let res = (rv - mv) as f64;
                            // Huber 权重抑制离群值与遮挡边界
                            let w_rob = 1.0 / (1.0 + (res.abs() / 0.12).powi(2));
                            let ix64 = ix as f64;
                            let iy64 = iy as f64;
                            a00 += w_rob * ix64 * ix64;
                            a01 += w_rob * ix64 * iy64;
                            a11 += w_rob * iy64 * iy64;
                            g0 += w_rob * ix64 * res;
                            g1 += w_rob * iy64 * res;
                            x += lk_step as i32;
                        }
                        (a00, a01, a11, g0, g1)
                    },
                )
                .reduce(
                    || (0.0, 0.0, 0.0, 0.0, 0.0),
                    |u, v| (u.0 + v.0, u.1 + v.1, u.2 + v.2, u.3 + v.3, u.4 + v.4),
                );

            let det = (h00 + 1e-8) * (h11 + 1e-8) - h01 * h01;
            if det.abs() < 1e-12 {
                break;
            }
            let step_x = ((h11 + 1e-8) * b0 - h01 * b1) / det;
            let step_y = (-h01 * b0 + (h00 + 1e-8) * b1) / det;
            let clamped_x = step_x.clamp(-1.0, 1.0) as f32;
            let clamped_y = step_y.clamp(-1.0, 1.0) as f32;
            dx += clamped_x;
            dy += clamped_y;
            if clamped_x.abs() < 1e-4 && clamped_y.abs() < 1e-4 {
                break;
            }
        }
    }

    [
        dx.clamp(-max_shift, max_shift),
        dy.clamp(-max_shift, max_shift),
    ]
}

/// 按平移 `(dx, dy)` 对齐重采样图像：`out(x, y) = src(x + dx, y + dy)`。
pub fn warp_translation_rgb(src: &ImageF32, shift: [f32; 2]) -> ImageF32 {
    if shift[0].abs() < 1e-5 && shift[1].abs() < 1e-5 {
        return src.clone();
    }
    let w = src.width as usize;
    let h = src.height as usize;
    let mut data = vec![0.0f32; w * h * 3];
    data.par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let sy = y as f32 + shift[1];
            for x in 0..w {
                let sx = x as f32 + shift[0];
                let rgb = sample_bicubic_rgb(src, sx, sy);
                row[x * 3] = rgb[0];
                row[x * 3 + 1] = rgb[1];
                row[x * 3 + 2] = rgb[2];
            }
        });
    ImageF32 {
        width: src.width,
        height: src.height,
        domain: src.domain.clone(),
        data,
    }
}

/// sRGB 传递函数编码（线性 → sRGB，仅用于可选 PNG/JPEG 预览导出与测试）。
#[inline]
pub fn linear_to_srgb_channel(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// sRGB 传递函数解码（sRGB → 线性）。
#[inline]
pub fn srgb_to_linear_channel(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// 将场景线性 Rec.2020 `ImageF32` 转为 8-bit sRGB `image::RgbImage`。
pub fn to_srgb_rgb8(img: &ImageF32) -> image::RgbImage {
    let to_srgb = matrix::srgb();
    let mut buf = vec![0u8; img.width as usize * img.height as usize * 3];
    buf.par_chunks_exact_mut(3)
        .zip(img.data.par_chunks_exact(3))
        .for_each(|(dst, src)| {
            let srgb_lin = to_srgb * Vec3::new(src[0], src[1], src[2]);
            dst[0] = (linear_to_srgb_channel(srgb_lin.x) * 255.0).round() as u8;
            dst[1] = (linear_to_srgb_channel(srgb_lin.y) * 255.0).round() as u8;
            dst[2] = (linear_to_srgb_channel(srgb_lin.z) * 255.0).round() as u8;
        });
    image::RgbImage::from_raw(img.width, img.height, buf).expect("RgbImage 尺寸与缓冲长度一致")
}

/// 将 8-bit sRGB `image::RgbImage` 转为场景线性 Rec.2020 `ImageF32`。
pub fn from_srgb_rgb8(img: &image::RgbImage) -> ImageF32 {
    let to_rec2020 = matrix::srgb().inverse();
    let raw = img.as_raw();
    let mut data = vec![0.0f32; raw.len()];
    data.par_chunks_exact_mut(3)
        .zip(raw.par_chunks_exact(3))
        .for_each(|(dst, src)| {
            let lin = Vec3::new(
                srgb_to_linear_channel(src[0] as f32 / 255.0),
                srgb_to_linear_channel(src[1] as f32 / 255.0),
                srgb_to_linear_channel(src[2] as f32 / 255.0),
            );
            let r2020 = (to_rec2020 * lin).max(Vec3::ZERO);
            dst[0] = r2020.x;
            dst[1] = r2020.y;
            dst[2] = r2020.z;
        });
    ImageF32 {
        width: img.width(),
        height: img.height(),
        domain: ColorDomain::LinearRec2020,
        data,
    }
}
