//! Tier 3 · 前向能量内容感知无缝重定向（`SeamCarvingRetarget`）。
//!
//! 实现 Rubinstein et al. (SIGGRAPH 2008) **前向能量（Forward Energy）** 动态规划接缝裁剪与插入：
//! - 不同于传统梯度后向能量，前向能量显式度量「移除某像素后新相邻像素产生的伪影边能量」
//!   （$C_L / C_U / C_R$），显著抑制建筑直线弯折与主体撕裂；
//! - 支持外部显著性保护掩码（`protection_mask`）与自动多尺度视觉显著性保护，将 3:2 自由缩/扩至
//!   16:9 或 4:5，同时完整保护主体几何比例而不裁丢风景构图。

use alba_model::{AlbaError, Extra, ImageF32, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ops::{GrayF32, gaussian_blur_gray, image_luma, validate_image, validate_mask};

/// 前向能量内容感知重定向配置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RetargetConfig {
    /// 目标输出宽度（像素；`>= 4`）。
    pub target_width: u32,
    /// 目标输出高度（像素；`>= 4`）。
    pub target_height: u32,
    /// 外部显著性保护掩码的能量罚权重（越大越严格绕开保护区）。
    pub protection_weight: f32,
    /// 无外部掩码或协同保护时的自动视觉显著性强度（`0.0..=2.0`）。
    pub auto_saliency_strength: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for RetargetConfig {
    fn default() -> Self {
        Self {
            target_width: 0,
            target_height: 0,
            protection_weight: 10.0,
            auto_saliency_strength: 0.35,
            extra: Extra::new(),
        }
    }
}

/// 内容感知重定向输出与诊断统计。
#[derive(Debug, Clone)]
pub struct RetargetResult {
    pub image: ImageF32,
    pub seams_removed_x: usize,
    pub seams_inserted_x: usize,
    pub seams_removed_y: usize,
    pub seams_inserted_y: usize,
    /// 若提供了保护掩码，返回高保护区（`mask >= 0.5`）的像素保留率（`0.0..=1.0`）；未提供时为 `1.0`。
    pub protected_preservation_ratio: f32,
}

/// 前向能量 Seam Carving 重定向引擎。
pub struct SeamCarvingRetarget;

impl SeamCarvingRetarget {
    /// 将 `src` 重定向至 `config.target_width × config.target_height`。
    ///
    /// 若 `target_width` 或 `target_height` 为 `0`，则保持对应维度的原始尺寸。
    pub fn retarget(
        src: &ImageF32,
        protection_mask: Option<&GrayF32>,
        config: &RetargetConfig,
    ) -> Result<RetargetResult> {
        validate_image(src)?;
        if let Some(m) = protection_mask {
            validate_mask(m, src.width, src.height)?;
        }

        let dst_w = if config.target_width == 0 {
            src.width
        } else {
            config.target_width
        };
        let dst_h = if config.target_height == 0 {
            src.height
        } else {
            config.target_height
        };
        if dst_w < 4 || dst_h < 4 {
            return Err(AlbaError::Render(format!(
                "重定向目标尺寸过小：{dst_w}x{dst_h}（至少 4x4）"
            )));
        }

        // 组装初始保护权重图（外部主体掩码 + 可选自动视觉显著性）
        let mut prot = build_protection_map(src, protection_mask, config);
        // 同步追踪原始高保护掩码（用于精确度量主体保留率）
        let mut ref_mask = protection_mask.cloned();
        let initial_prot_count = ref_mask
            .as_ref()
            .map_or(0usize, |m| m.data.iter().filter(|&&v| v >= 0.5).count());

        let mut cur = src.clone();
        let mut seams_removed_x = 0usize;
        let mut seams_inserted_x = 0usize;
        let mut seams_removed_y = 0usize;
        let mut seams_inserted_y = 0usize;

        // 1. 水平方向重定向（移除或插入竖直接缝）
        if dst_w != cur.width {
            if dst_w < cur.width {
                seams_removed_x = (cur.width - dst_w) as usize;
            } else {
                seams_inserted_x = (dst_w - cur.width) as usize;
            }
            let (img, p, m) = carve_axis(&cur, &prot, ref_mask.as_ref(), dst_w);
            cur = img;
            prot = p;
            ref_mask = m;
        }

        // 2. 垂直方向重定向（转置 → 复用竖直接缝引擎 → 转置还原）
        if dst_h != cur.height {
            if dst_h < cur.height {
                seams_removed_y = (cur.height - dst_h) as usize;
            } else {
                seams_inserted_y = (dst_h - cur.height) as usize;
            }
            let cur_t = transpose_rgb(&cur);
            let prot_t = transpose_gray(&prot);
            let mask_t = ref_mask.as_ref().map(transpose_gray);
            let (img, _, m) = carve_axis(&cur_t, &prot_t, mask_t.as_ref(), dst_h);
            cur = transpose_rgb(&img);
            ref_mask = m.as_ref().map(transpose_gray);
        }

        let protected_preservation_ratio = if initial_prot_count > 0 {
            let remaining = ref_mask
                .as_ref()
                .map_or(0usize, |m| m.data.iter().filter(|&&v| v >= 0.5).count());
            (remaining as f32 / initial_prot_count as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };

        Ok(RetargetResult {
            image: cur,
            seams_removed_x,
            seams_inserted_x,
            seams_removed_y,
            seams_inserted_y,
            protected_preservation_ratio,
        })
    }
}

/// 构造综合像素保护图：外部用户/AI 保护掩码 + 自动局部对比度/中心先验显著性。
fn build_protection_map(
    src: &ImageF32,
    ext_mask: Option<&GrayF32>,
    config: &RetargetConfig,
) -> GrayF32 {
    let w = src.width;
    let h = src.height;
    let n = w as usize * h as usize;
    let mut data = vec![0.0f32; n];

    let auto_s = config.auto_saliency_strength.clamp(0.0, 3.0);
    if auto_s > 1e-4 {
        let luma = image_luma(src);
        let smooth_local = gaussian_blur_gray(&luma, 1.5);
        let smooth_broad = gaussian_blur_gray(&luma, 8.0);
        data.par_iter_mut().enumerate().for_each(|(idx, cell)| {
            // 频率调谐显著性（Achanta 等思想）：局部细节相对宽域背景的显著差异
            let sal = (smooth_local.data[idx] - smooth_broad.data[idx]).abs();
            *cell = sal * auto_s;
        });
    }

    let pw = config.protection_weight.max(0.0);
    if let Some(m) = ext_mask
        && pw > 1e-5
    {
        data.par_iter_mut()
            .zip(m.data.par_iter())
            .for_each(|(cell, &mv)| {
                *cell += mv.clamp(0.0, 1.0) * pw;
            });
    }

    GrayF32 {
        width: w,
        height: h,
        data,
    }
}

/// 接缝搜索代理图的长边上限。大图先在代理图上求接缝，得到逐行“输出列 → 源列”映射，
/// 再按相邻代理行插值映射、在全分辨率上一次重采样：2400 px 级大图也只需一次全图读写。
const PROXY_MAX: u32 = 720;

/// 面积平均缩放灰度图。
fn area_resize_gray(src: &GrayF32, w: usize, h: usize) -> Vec<f32> {
    let (sw, sh) = (src.width as usize, src.height as usize);
    if sw == w && sh == h {
        return src.data.clone();
    }
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(oy, row)| {
        let y0 = oy * sh / h;
        let y1 = ((oy + 1) * sh / h).max(y0 + 1).min(sh);
        for (ox, cell) in row.iter_mut().enumerate() {
            let x0 = ox * sw / w;
            let x1 = ((ox + 1) * sw / w).max(x0 + 1).min(sw);
            let mut acc = 0.0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    acc += src.data[y * sw + x];
                }
            }
            *cell = acc / ((y1 - y0) * (x1 - x0)) as f32;
        }
    });
    out
}

/// 在固定行跨度 `stride` 的缓冲里求当前宽 `w` 的最小前向能量竖直接缝（Rubinstein 前向能量）。
fn find_seam(
    luma: &[f32],
    prot: &[f32],
    stride: usize,
    w: usize,
    h: usize,
    dp: &mut [f32],
    back: &mut [i8],
) -> Vec<usize> {
    for x in 0..w {
        let xl = x.saturating_sub(1);
        let xr = (x + 1).min(w - 1);
        dp[x] = (luma[xr] - luma[xl]).abs() + prot[x];
    }
    for y in 1..h {
        let row = y * stride;
        let prev = (y - 1) * stride;
        for x in 0..w {
            let xl = x.saturating_sub(1);
            let xr = (x + 1).min(w - 1);
            let l_left = luma[row + xl];
            let l_right = luma[row + xr];
            let l_up = luma[prev + x];
            let cu = (l_right - l_left).abs();
            let mut best = dp[prev + x] + cu;
            let mut dir = 0i8;
            if x > 0 {
                let c = dp[prev + x - 1] + cu + (l_up - l_left).abs();
                if c < best {
                    best = c;
                    dir = -1;
                }
            }
            if x + 1 < w {
                let c = dp[prev + x + 1] + cu + (l_up - l_right).abs();
                if c < best {
                    best = c;
                    dir = 1;
                }
            }
            dp[row + x] = best + prot[row + x];
            back[row + x] = dir;
        }
    }
    let last = (h - 1) * stride;
    let mut bx = 0usize;
    for x in 1..w {
        if dp[last + x] < dp[last + bx] {
            bx = x;
        }
    }
    let mut seam = vec![0usize; h];
    seam[h - 1] = bx;
    for y in (1..h).rev() {
        let d = back[y * stride + seam[y]];
        seam[y - 1] = (seam[y] as isize + d as isize).clamp(0, w as isize - 1) as usize;
    }
    seam
}

/// 在代理图上移除 `count` 条接缝（行内原地左移，不重新分配），返回逐行保留下来的源列号。
fn remove_positions(luma: &[f32], prot: &[f32], w: usize, h: usize, count: usize) -> Vec<Vec<f32>> {
    let mut l = luma.to_vec();
    let mut p = prot.to_vec();
    let mut cols: Vec<f32> = (0..h).flat_map(|_| (0..w).map(|x| x as f32)).collect();
    let mut dp = vec![0.0f32; w * h];
    let mut back = vec![0i8; w * h];
    let mut cw = w;
    for _ in 0..count {
        if cw <= 2 {
            break;
        }
        let seam = find_seam(&l, &p, w, cw, h, &mut dp, &mut back);
        l.par_chunks_mut(w)
            .zip(p.par_chunks_mut(w))
            .zip(cols.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, ((lr, pr), cr))| {
                let sx = seam[y];
                lr.copy_within(sx + 1..cw, sx);
                pr.copy_within(sx + 1..cw, sx);
                cr.copy_within(sx + 1..cw, sx);
            });
        cw -= 1;
    }
    cols.chunks(w).map(|r| r[..cw].to_vec()).collect()
}

/// 逐行线性插值取位置表（j 为输出列的连续坐标）。
fn lookup(pos: &[f32], j: f32) -> f32 {
    let n = pos.len();
    if n == 1 {
        return pos[0];
    }
    let j = j.clamp(0.0, (n - 1) as f32);
    let i = (j.floor() as usize).min(n - 2);
    let t = j - i as f32;
    pos[i] + (pos[i + 1] - pos[i]) * t
}

fn sample_row(row: &[f32], x: f32) -> f32 {
    let n = row.len();
    let x = x.clamp(0.0, (n - 1) as f32);
    let i = (x.floor() as usize).min(n.saturating_sub(2));
    let t = x - i as f32;
    if n == 1 {
        row[0]
    } else {
        row[i] + (row[i + 1] - row[i]) * t
    }
}

/// 在代理图上分批插入 `count` 条接缝（Avidan–Shamir 分批，防止单缝反复拉伸），
/// 返回逐行“输出列 → 源列（插入列取两邻居之间 +0.5）”位置表。
fn insert_positions(luma: &[f32], prot: &[f32], w: usize, h: usize, count: usize) -> Vec<Vec<f32>> {
    let mut pos: Vec<Vec<f32>> = (0..h).map(|_| (0..w).map(|x| x as f32).collect()).collect();
    let mut remaining = count;
    while remaining > 0 {
        let cw = pos[0].len();
        let batch = remaining.min((cw / 3).max(1));
        // 当前展开后的代理亮度/保护图
        let cur_l: Vec<f32> = (0..h)
            .flat_map(|y| {
                let src = &luma[y * w..(y + 1) * w];
                pos[y]
                    .iter()
                    .map(move |&x| sample_row(src, x))
                    .collect::<Vec<_>>()
            })
            .collect();
        let cur_p: Vec<f32> = (0..h)
            .flat_map(|y| {
                let src = &prot[y * w..(y + 1) * w];
                let ln = &luma[y * w..(y + 1) * w];
                // 已插入过的位置（非整数）略加权，避免反复在同一处扩张
                pos[y]
                    .iter()
                    .map(move |&x| {
                        sample_row(src, x)
                            + if x.fract() > 0.0 {
                                0.05 * sample_row(ln, x)
                            } else {
                                0.0
                            }
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let chosen = remove_positions(&cur_l, &cur_p, cw, h, batch);
        // chosen 是保留列；被移除的列就是本批要在其旁插入的列
        for y in 0..h {
            let mut keep = vec![false; cw];
            for &c in &chosen[y] {
                keep[c as usize] = true;
            }
            let old = &pos[y];
            let mut next = Vec::with_capacity(cw + batch);
            for x in 0..cw {
                next.push(old[x]);
                if !keep[x] {
                    let right = if x + 1 < cw { old[x + 1] } else { old[x] };
                    next.push(0.5 * (old[x] + right));
                }
            }
            pos[y] = next;
        }
        remaining -= batch;
    }
    pos
}

/// 把图像（及保护图、参考掩码）沿横向重定向到 `out_w`：代理图求接缝，全分辨率按插值映射一次重采样。
fn carve_axis(
    img: &ImageF32,
    prot: &GrayF32,
    mask: Option<&GrayF32>,
    out_w: u32,
) -> (ImageF32, GrayF32, Option<GrayF32>) {
    let (w, h) = (img.width as usize, img.height as usize);
    let f = (w.max(h) as f32 / PROXY_MAX as f32).max(1.0);
    let (pw, ph) = if f <= 1.0 {
        (w, h)
    } else {
        (
            ((w as f32 / f).round() as usize).max(4),
            ((h as f32 / f).round() as usize).max(2),
        )
    };
    let luma = image_luma(img);
    let lp = area_resize_gray(&luma, pw, ph);
    let pp = area_resize_gray(prot, pw, ph);
    let fx = w as f32 / pw as f32;
    let out_wp = ((out_w as f32 / fx).round() as usize).clamp(2, usize::MAX);
    let pos = if out_wp < pw {
        remove_positions(&lp, &pp, pw, ph, pw - out_wp)
    } else if out_wp > pw {
        insert_positions(&lp, &pp, pw, ph, out_wp - pw)
    } else {
        (0..ph)
            .map(|_| (0..pw).map(|x| x as f32).collect())
            .collect()
    };
    let out_wp = pos[0].len();
    let fo = out_w as f32 / out_wp as f32;
    let fy = h as f32 / ph as f32;
    let ow = out_w as usize;
    // 全分辨率逐行源列坐标：相邻代理行的映射按行插值，避免阶梯状错位
    let src_x = |y: usize, x: usize| -> f32 {
        let py = ((y as f32 + 0.5) / fy - 0.5).clamp(0.0, (ph - 1) as f32);
        let r0 = (py.floor() as usize).min(ph - 1);
        let r1 = (r0 + 1).min(ph - 1);
        let t = py - r0 as f32;
        let j = (x as f32 + 0.5) / fo - 0.5;
        let a = lookup(&pos[r0], j);
        let b = lookup(&pos[r1], j);
        ((a + (b - a) * t) + 0.5) * fx - 0.5
    };
    let mut out = ImageF32 {
        width: out_w,
        height: h as u32,
        domain: img.domain.clone(),
        data: vec![0.0; ow * h * 3],
    };
    let mut out_p = vec![0.0f32; ow * h];
    let mut out_m = mask.map(|_| vec![0.0f32; ow * h]);
    out.data
        .par_chunks_mut(ow * 3)
        .zip(out_p.par_chunks_mut(ow))
        .enumerate()
        .for_each(|(y, (row, prow))| {
            let src = &img.data[y * w * 3..(y + 1) * w * 3];
            let psrc = &prot.data[y * w..(y + 1) * w];
            for x in 0..ow {
                let sx = src_x(y, x).clamp(0.0, (w - 1) as f32);
                let i = (sx.floor() as usize).min(w.saturating_sub(2));
                let t = if w == 1 { 0.0 } else { sx - i as f32 };
                let j = (i + 1).min(w - 1);
                for c in 0..3 {
                    row[x * 3 + c] = src[i * 3 + c] + (src[j * 3 + c] - src[i * 3 + c]) * t;
                }
                prow[x] = psrc[i] + (psrc[j] - psrc[i]) * t;
            }
        });
    if let (Some(m), Some(om)) = (mask, out_m.as_mut()) {
        om.par_chunks_mut(ow).enumerate().for_each(|(y, row)| {
            for (x, cell) in row.iter_mut().enumerate() {
                let sx = src_x(y, x).round().clamp(0.0, (w - 1) as f32) as usize;
                *cell = m.data[y * w + sx];
            }
        });
    }
    (
        out,
        GrayF32 {
            width: out_w,
            height: h as u32,
            data: out_p,
        },
        out_m.map(|data| GrayF32 {
            width: out_w,
            height: h as u32,
            data,
        }),
    )
}

fn transpose_rgb(src: &ImageF32) -> ImageF32 {
    let w = src.width as usize;
    let h = src.height as usize;
    let mut data = vec![0.0f32; w * h * 3];
    data.par_chunks_exact_mut(h * 3)
        .enumerate()
        .for_each(|(tx, dst_row)| {
            for ty in 0..h {
                let s = (ty * w + tx) * 3;
                dst_row[ty * 3] = src.data[s];
                dst_row[ty * 3 + 1] = src.data[s + 1];
                dst_row[ty * 3 + 2] = src.data[s + 2];
            }
        });
    ImageF32 {
        width: src.height,
        height: src.width,
        domain: src.domain.clone(),
        data,
    }
}

fn transpose_gray(src: &GrayF32) -> GrayF32 {
    let w = src.width as usize;
    let h = src.height as usize;
    let mut data = vec![0.0f32; w * h];
    data.par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(tx, dst_row)| {
            for (ty, cell) in dst_row.iter_mut().enumerate() {
                *cell = src.data[ty * w + tx];
            }
        });
    GrayF32 {
        width: src.height,
        height: src.width,
        data,
    }
}
