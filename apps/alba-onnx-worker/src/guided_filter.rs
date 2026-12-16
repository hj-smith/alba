//! 纯 Rust 引导滤波（Guided Filter，He et al. TPAMI 2013）全分辨率保边上采样实现。
//!
//! 特点：
//! - 使用精确的分离滑动窗口盒式均值（O(N) 复杂度，与滤波半径无关）；
//! - 同时提供单通道灰度引导（`guided_filter_gray`）与全 3×3 协方差 RGB 彩色引导（`guided_filter_rgb`）；
//! - 专为 512×512 语义/主体软蒙版在 45–100 MP 原图上的全分辨率保边上采样设计，无边缘光晕与锯齿。

use crate::error::{WorkerError, WorkerResult};

/// 计算二维单通道浮点图的 O(N) 盒式均值（边界按有效窗口像素数精确归一化）。
fn box_mean(src: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    if radius == 0 {
        return src.to_vec();
    }

    let mut horiz = vec![0.0_f64; width * height];
    let mut row_prefix = vec![0.0_f64; width + 1];

    for y in 0..height {
        let row_offset = y * width;
        row_prefix[0] = 0.0;
        for x in 0..width {
            row_prefix[x + 1] = row_prefix[x] + f64::from(src[row_offset + x]);
        }
        for x in 0..width {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(width);
            let count = (x1 - x0) as f64;
            horiz[row_offset + x] = (row_prefix[x1] - row_prefix[x0]) / count;
        }
    }

    let mut out = vec![0.0_f32; width * height];
    let mut col_prefix = vec![0.0_f64; height + 1];

    for x in 0..width {
        col_prefix[0] = 0.0;
        for y in 0..height {
            col_prefix[y + 1] = col_prefix[y] + horiz[y * width + x];
        }
        for y in 0..height {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius + 1).min(height);
            let count = (y1 - y0) as f64;
            out[y * width + x] = ((col_prefix[y1] - col_prefix[y0]) / count) as f32;
        }
    }

    out
}

/// 单通道灰度引导滤波：`guide` 与 `input` 均为长度 `width * height`、`[0, 1]` 浮点数组。
pub fn guided_filter_gray(
    guide: &[f32],
    input: &[f32],
    width: usize,
    height: usize,
    radius: usize,
    eps: f32,
) -> WorkerResult<Vec<f32>> {
    let n = width * height;
    if guide.len() != n || input.len() != n {
        return Err(WorkerError::ImageError(format!(
            "引导滤波输入长度不匹配：期望 {n}，guide={}, input={}",
            guide.len(),
            input.len()
        )));
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let mean_i = box_mean(guide, width, height, radius);
    let mean_p = box_mean(input, width, height, radius);

    let mut ii = vec![0.0_f32; n];
    let mut ip = vec![0.0_f32; n];
    for idx in 0..n {
        ii[idx] = guide[idx] * guide[idx];
        ip[idx] = guide[idx] * input[idx];
    }

    let mean_ii = box_mean(&ii, width, height, radius);
    let mean_ip = box_mean(&ip, width, height, radius);

    let mut a = vec![0.0_f32; n];
    let mut b = vec![0.0_f32; n];
    let eps_safe = eps.max(1e-8);
    for idx in 0..n {
        let var_i = (mean_ii[idx] - mean_i[idx] * mean_i[idx]).max(0.0);
        let cov_ip = mean_ip[idx] - mean_i[idx] * mean_p[idx];
        let ak = cov_ip / (var_i + eps_safe);
        a[idx] = ak;
        b[idx] = mean_p[idx] - ak * mean_i[idx];
    }

    let mean_a = box_mean(&a, width, height, radius);
    let mean_b = box_mean(&b, width, height, radius);

    let mut out = vec![0.0_f32; n];
    for idx in 0..n {
        out[idx] = (mean_a[idx] * guide[idx] + mean_b[idx]).clamp(0.0, 1.0);
    }
    Ok(out)
}

/// RGB 全彩色引导滤波（精确 3×3 对称协方差矩阵求逆）：
/// `guide_rgb` 为交错 RGB `[0, 1]`（长度 `width * height * 3`），`input` 为单通道软蒙版（长度 `width * height`）。
pub fn guided_filter_rgb(
    guide_rgb: &[f32],
    input: &[f32],
    width: usize,
    height: usize,
    radius: usize,
    eps: f32,
) -> WorkerResult<Vec<f32>> {
    let n = width * height;
    if guide_rgb.len() != n * 3 || input.len() != n {
        return Err(WorkerError::ImageError(format!(
            "RGB 引导滤波输入长度不匹配：期望 rgb={}, mask={n}，实际 rgb={}, mask={}",
            n * 3,
            guide_rgb.len(),
            input.len()
        )));
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut ir = vec![0.0_f32; n];
    let mut ig = vec![0.0_f32; n];
    let mut ib = vec![0.0_f32; n];
    for idx in 0..n {
        ir[idx] = guide_rgb[idx * 3];
        ig[idx] = guide_rgb[idx * 3 + 1];
        ib[idx] = guide_rgb[idx * 3 + 2];
    }

    let mean_r = box_mean(&ir, width, height, radius);
    let mean_g = box_mean(&ig, width, height, radius);
    let mean_b = box_mean(&ib, width, height, radius);
    let mean_p = box_mean(input, width, height, radius);

    let mul = |u: &[f32], v: &[f32]| -> Vec<f32> {
        u.iter().zip(v.iter()).map(|(&x, &y)| x * y).collect()
    };

    let mean_rp = box_mean(&mul(&ir, input), width, height, radius);
    let mean_gp = box_mean(&mul(&ig, input), width, height, radius);
    let mean_bp = box_mean(&mul(&ib, input), width, height, radius);

    let mean_rr = box_mean(&mul(&ir, &ir), width, height, radius);
    let mean_rg = box_mean(&mul(&ir, &ig), width, height, radius);
    let mean_rb = box_mean(&mul(&ir, &ib), width, height, radius);
    let mean_gg = box_mean(&mul(&ig, &ig), width, height, radius);
    let mean_gb = box_mean(&mul(&ig, &ib), width, height, radius);
    let mean_bb = box_mean(&mul(&ib, &ib), width, height, radius);

    let mut ar = vec![0.0_f32; n];
    let mut ag = vec![0.0_f32; n];
    let mut ab = vec![0.0_f32; n];
    let mut b_bias = vec![0.0_f32; n];

    let eps_safe = f64::from(eps.max(1e-8));
    for idx in 0..n {
        let mr = f64::from(mean_r[idx]);
        let mg = f64::from(mean_g[idx]);
        let mb = f64::from(mean_b[idx]);
        let mp = f64::from(mean_p[idx]);

        let c_rr = f64::from(mean_rr[idx]) - mr * mr + eps_safe;
        let c_rg = f64::from(mean_rg[idx]) - mr * mg;
        let c_rb = f64::from(mean_rb[idx]) - mr * mb;
        let c_gg = f64::from(mean_gg[idx]) - mg * mg + eps_safe;
        let c_gb = f64::from(mean_gb[idx]) - mg * mb;
        let c_bb = f64::from(mean_bb[idx]) - mb * mb + eps_safe;

        let cov_rp = f64::from(mean_rp[idx]) - mr * mp;
        let cov_gp = f64::from(mean_gp[idx]) - mg * mp;
        let cov_bp = f64::from(mean_bp[idx]) - mb * mp;

        // 3×3 对称正定矩阵 Σ + εI 的伴随矩阵求逆
        let inv00 = c_gg * c_bb - c_gb * c_gb;
        let inv01 = c_rb * c_gb - c_rg * c_bb;
        let inv02 = c_rg * c_gb - c_rb * c_gg;
        let inv11 = c_rr * c_bb - c_rb * c_rb;
        let inv12 = c_rg * c_rb - c_rr * c_gb;
        let inv22 = c_rr * c_gg - c_rg * c_rg;

        let det = c_rr * inv00 + c_rg * inv01 + c_rb * inv02;
        if det.abs() < 1e-18 {
            ar[idx] = 0.0;
            ag[idx] = 0.0;
            ab[idx] = 0.0;
            b_bias[idx] = mp as f32;
            continue;
        }
        let inv_det = 1.0 / det;

        let a_r = (inv00 * cov_rp + inv01 * cov_gp + inv02 * cov_bp) * inv_det;
        let a_g = (inv01 * cov_rp + inv11 * cov_gp + inv12 * cov_bp) * inv_det;
        let a_b = (inv02 * cov_rp + inv12 * cov_gp + inv22 * cov_bp) * inv_det;

        ar[idx] = a_r as f32;
        ag[idx] = a_g as f32;
        ab[idx] = a_b as f32;
        b_bias[idx] = (mp - (a_r * mr + a_g * mg + a_b * mb)) as f32;
    }

    let mean_ar = box_mean(&ar, width, height, radius);
    let mean_ag = box_mean(&ag, width, height, radius);
    let mean_ab = box_mean(&ab, width, height, radius);
    let mean_bias = box_mean(&b_bias, width, height, radius);

    let mut out = vec![0.0_f32; n];
    for idx in 0..n {
        let q = mean_ar[idx] * ir[idx]
            + mean_ag[idx] * ig[idx]
            + mean_ab[idx] * ib[idx]
            + mean_bias[idx];
        out[idx] = q.clamp(0.0, 1.0);
    }
    Ok(out)
}

/// 引导滤波超参数（窗口半径与正则项）。
#[derive(Debug, Clone, Copy)]
pub struct GuidedFilterParams {
    /// 盒式滤波窗口半径（像素）。
    pub radius: usize,
    /// 协方差正则项（避免平坦区除零与放大噪声）。
    pub eps: f32,
}

/// 将低分辨率软蒙版先双线性放大至全分辨率，再以全分辨率 RGB 引导图执行保边引导滤波。
pub fn upsample_mask_guided(
    low_mask: &[f32],
    low_w: usize,
    low_h: usize,
    full_guide_rgb: &[f32],
    full_w: usize,
    full_h: usize,
    params: GuidedFilterParams,
) -> WorkerResult<Vec<f32>> {
    if low_mask.len() != low_w * low_h || low_w == 0 || low_h == 0 {
        return Err(WorkerError::ImageError(format!(
            "低分辨率蒙版尺寸非法：{low_w}x{low_h}，len={}",
            low_mask.len()
        )));
    }
    if full_w == 0 || full_h == 0 {
        return Ok(Vec::new());
    }

    let coarse = bilinear_resize_mask(low_mask, low_w, low_h, full_w, full_h);
    guided_filter_rgb(
        full_guide_rgb,
        &coarse,
        full_w,
        full_h,
        params.radius,
        params.eps,
    )
}

/// 精确半像素对齐双线性单通道缩放。
pub fn bilinear_resize_mask(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let mut dst = vec![0.0_f32; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    for y in 0..dst_h {
        let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = sy - y0 as f32;

        for x in 0..dst_w {
            let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = sx - x0 as f32;

            let v00 = src[y0 * src_w + x0];
            let v10 = src[y0 * src_w + x1];
            let v01 = src[y1 * src_w + x0];
            let v11 = src[y1 * src_w + x1];

            let top = v00 + wx * (v10 - v00);
            let bot = v01 + wx * (v11 - v01);
            dst[y * dst_w + x] = top + wy * (bot - top);
        }
    }
    dst
}
