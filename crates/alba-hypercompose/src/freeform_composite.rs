//! 模块 2：多图自由组合与多频金字塔无缝拼贴（`FreeformComposite`）。
//!
//! 支持任意 $N$ 个图层叠加，每层自带独立场景线性 Rec.2020 `ImageF32`、
//! 归一化仿射变换（位置/缩放/旋转）、软蒙版（线性渐变/径向椭圆/亮度门限/外部灰度掩码）、
//! 5 种混合模式、Oklab 协方差自动和谐对齐，以及 Burt-Adelson 多频拉普拉斯金字塔无缝融合。

use alba_model::{Extra, ImageF32, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ops::{
    GrayF32, OklabStats, build_gaussian_pyramid_gray, build_laplacian_pyramid_rgb,
    collapse_laplacian_pyramid_rgb, gaussian_blur_gray, harmonize_image_oklab, luma_rgb,
    sample_bicubic_rgb, smoothstep, validate_image, validate_mask,
};

/// 图层混合模式（场景线性安全实现）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    #[default]
    Normal,
    Screen,
    Multiply,
    SoftLight,
    LinearDodge,
}

/// 图层软蒙版规格。
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LayerMaskSpec {
    /// 整层有效，可选边界羽化像素宽度。
    #[default]
    Full,
    /// 归一化坐标线性渐变蒙版（`start` 为 1.0，`end` 为 0.0）。
    LinearGradient {
        start: [f32; 2],
        end: [f32; 2],
        #[serde(default)]
        invert: bool,
    },
    /// 归一化坐标径向椭圆蒙版。
    RadialEllipse {
        center: [f32; 2],
        radii: [f32; 2],
        /// 羽化过渡比例（`0.0..=1.0`）。
        #[serde(default = "default_radial_feather")]
        feather: f32,
        #[serde(default)]
        invert: bool,
    },
    /// 基于图层（或画布）亮度的门限蒙版。
    LumaThreshold {
        low: f32,
        high: f32,
        #[serde(default = "default_luma_softness")]
        softness: f32,
        #[serde(default)]
        invert: bool,
    },
    /// 外部灰度蒙版（需随图层传入 `external_mask`）。
    External {
        #[serde(default)]
        feather_px: f32,
        #[serde(default)]
        invert: bool,
    },
}

fn default_radial_feather() -> f32 {
    0.35
}

fn default_luma_softness() -> f32 {
    0.1
}

/// 单个组合图层的序列化参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompositeLayerParams {
    pub name: String,
    /// 图层中心在画布中的归一化坐标 `[cx, cy]`（`[0.5, 0.5]` 为画布正中）。
    pub center: [f32; 2],
    /// 缩放因子 `[sx, sy]`（`1.0` 表示保持图层相对画布宽高的 1:1 像素尺寸）。
    pub scale: [f32; 2],
    /// 顺时针旋转角度（度）。
    pub rotation_deg: f32,
    /// 可选透视四角目标坐标（画布归一化 `[左上, 右上, 右下, 左下]`）；若提供则启用精确 8-DOF 单应透视映射替代仿射。
    pub perspective_corners: Option<[[f32; 2]; 4]>,
    /// 总体不透明度（`0.0..=1.0`）。
    pub opacity: f32,
    /// 图层边界反锯齿/羽化像素宽度。
    pub edge_feather_px: f32,
    pub blend_mode: BlendMode,
    pub mask: LayerMaskSpec,
    /// 自动对齐底图色温/反差 Oklab 协方差的强度（`0.0..=1.0`）。
    pub auto_harmonize_oklab: f32,
    /// Burt-Adelson 多频拉普拉斯金字塔层数（`0` 或 `1` 为直接 Alpha 混合，`>= 2` 启用多频无缝融合）。
    pub pyramid_blend_levels: u32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for CompositeLayerParams {
    fn default() -> Self {
        Self {
            name: String::new(),
            center: [0.5, 0.5],
            scale: [1.0, 1.0],
            rotation_deg: 0.0,
            perspective_corners: None,
            opacity: 1.0,
            edge_feather_px: 2.0,
            blend_mode: BlendMode::Normal,
            mask: LayerMaskSpec::Full,
            auto_harmonize_oklab: 0.0,
            pyramid_blend_levels: 5,
            extra: Extra::new(),
        }
    }
}

/// 单个图层输入数据（图像 + 参数 + 可选外部蒙版）。
#[derive(Debug, Clone)]
pub struct CompositeLayerInput<'a> {
    pub image: &'a ImageF32,
    pub params: CompositeLayerParams,
    /// 当 `params.mask` 为 `LayerMaskSpec::External` 时提供（图层坐标系或画布坐标系均可，自动适配）。
    pub external_mask: Option<&'a GrayF32>,
}

/// 自由组合顶层配置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FreeformCompositeConfig {
    /// 最终是否将负值钳制至 `0.0`（防止金字塔过冲产生非法负辐射值）。
    pub clamp_non_negative: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for FreeformCompositeConfig {
    fn default() -> Self {
        Self {
            clamp_non_negative: true,
            extra: Extra::new(),
        }
    }
}

/// 多图自由组合结果。
#[derive(Debug, Clone)]
pub struct FreeformCompositeResult {
    pub image: ImageF32,
    pub applied_layers: usize,
}

/// 多图自由组合与多频金字塔无缝拼贴引擎。
pub struct FreeformComposite;

impl FreeformComposite {
    /// 以 `base` 为底图，依次叠加 `layers` 生成无缝合成成片。
    pub fn compose(
        base: &ImageF32,
        layers: &[CompositeLayerInput<'_>],
        config: &FreeformCompositeConfig,
    ) -> Result<FreeformCompositeResult> {
        validate_image(base)?;
        for layer in layers {
            validate_image(layer.image)?;
            if let Some(em) = layer.external_mask {
                let valid_layer = em.width == layer.image.width && em.height == layer.image.height;
                let valid_canvas = em.width == base.width && em.height == base.height;
                if !valid_layer && !valid_canvas {
                    validate_mask(em, base.width, base.height)?;
                }
            }
        }

        let mut canvas = base.clone();
        let mut applied = 0usize;

        for layer in layers {
            let opacity = layer.params.opacity.clamp(0.0, 1.0);
            if opacity <= 1e-5 {
                continue;
            }

            // 1. 仿射变换图层至画布坐标，并生成有效边界 + 蒙版权重图
            let (mut warped_fg, mask_map) = warp_and_mask_layer(&canvas, layer, opacity);

            // 2. 自动 Oklab 色温/反差协方差对齐（仅在蒙版覆盖区统计）
            if layer.params.auto_harmonize_oklab > 1e-4 {
                let fg_stats = OklabStats::from_image(&warped_fg, Some(&mask_map));
                let bg_stats = OklabStats::from_image(&canvas, Some(&mask_map));
                warped_fg = harmonize_image_oklab(
                    &warped_fg,
                    &fg_stats,
                    &bg_stats,
                    layer.params.auto_harmonize_oklab,
                );
            }

            // 3. 混合模式运算：构造满不透明度前景目标 `blended_fg`
            let blended_fg = apply_blend_mode(&canvas, &warped_fg, layer.params.blend_mode);

            // 4. Burt-Adelson 多频拉普拉斯金字塔融合或直接 Alpha 混合
            let levels = layer.params.pyramid_blend_levels;
            if levels >= 2 {
                canvas = pyramid_blend_pair(&canvas, &blended_fg, &mask_map, levels.min(8));
            } else {
                canvas
                    .data
                    .par_chunks_exact_mut(3)
                    .zip(blended_fg.data.par_chunks_exact(3))
                    .zip(mask_map.data.par_iter())
                    .for_each(|((bg, fg), &a)| {
                        let inv = 1.0 - a;
                        bg[0] = bg[0] * inv + fg[0] * a;
                        bg[1] = bg[1] * inv + fg[1] * a;
                        bg[2] = bg[2] * inv + fg[2] * a;
                    });
            }

            if config.clamp_non_negative {
                canvas.data.par_iter_mut().for_each(|v| {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                });
            }
            applied += 1;
        }

        Ok(FreeformCompositeResult {
            image: canvas,
            applied_layers: applied,
        })
    }
}

/// 将单层按仿射参数映射到画布网格，同时求值软蒙版（含图层边界反锯齿羽化）。
fn warp_and_mask_layer(
    canvas: &ImageF32,
    layer: &CompositeLayerInput<'_>,
    opacity: f32,
) -> (ImageF32, GrayF32) {
    let cw = canvas.width as usize;
    let ch = canvas.height as usize;
    let lw = layer.image.width as f32;
    let lh = layer.image.height as f32;

    let p = &layer.params;
    let cx = p.center[0] * cw as f32;
    let cy = p.center[1] * ch as f32;
    let sx = p.scale[0].abs().max(1e-4);
    let sy = p.scale[1].abs().max(1e-4);
    let rad = p.rotation_deg.to_radians();
    let cos_r = rad.cos();
    let sin_r = rad.sin();
    let half_lw = 0.5 * lw;
    let half_lh = 0.5 * lh;
    let feather = p.edge_feather_px.max(0.0);

    // 若指定透视四角，预求「画布像素 → 图层局部像素」的 3×3 单应矩阵
    let inv_homography = p.perspective_corners.and_then(|corners| {
        let dst = [
            [corners[0][0] * cw as f32, corners[0][1] * ch as f32],
            [corners[1][0] * cw as f32, corners[1][1] * ch as f32],
            [corners[2][0] * cw as f32, corners[2][1] * ch as f32],
            [corners[3][0] * cw as f32, corners[3][1] * ch as f32],
        ];
        let src = [[0.0, 0.0], [lw, 0.0], [lw, lh], [0.0, lh]];
        solve_homography_quad(&dst, &src)
    });

    let ext_is_canvas = layer
        .external_mask
        .is_some_and(|em| em.width == canvas.width && em.height == canvas.height);

    let mut fg_data = vec![0.0f32; cw * ch * 3];
    let mut mask_data = vec![0.0f32; cw * ch];

    fg_data
        .par_chunks_exact_mut(cw * 3)
        .zip(mask_data.par_chunks_exact_mut(cw))
        .enumerate()
        .for_each(|(y, (fg_row, m_row))| {
            let yn = (y as f32 + 0.5) / ch as f32;
            let dy = (y as f32 + 0.5) - cy;
            for x in 0..cw {
                let xn = (x as f32 + 0.5) / cw as f32;
                let dx = (x as f32 + 0.5) - cx;

                // 逆透视或逆仿射回图层局部坐标
                let (u, v) = if let Some(h) = inv_homography {
                    let px = x as f32 + 0.5;
                    let py = y as f32 + 0.5;
                    let denom = h[6] * px + h[7] * py + h[8];
                    if denom.abs() < 1e-6 {
                        let bg_idx = (y * cw + x) * 3;
                        fg_row[x * 3] = canvas.data[bg_idx];
                        fg_row[x * 3 + 1] = canvas.data[bg_idx + 1];
                        fg_row[x * 3 + 2] = canvas.data[bg_idx + 2];
                        m_row[x] = 0.0;
                        continue;
                    }
                    let su = (h[0] * px + h[1] * py + h[2]) / denom - 0.5;
                    let sv = (h[3] * px + h[4] * py + h[5]) / denom - 0.5;
                    (su, sv)
                } else {
                    let rx = dx * cos_r + dy * sin_r;
                    let ry = -dx * sin_r + dy * cos_r;
                    (rx / sx + half_lw - 0.5, ry / sy + half_lh - 0.5)
                };

                // 计算距图层四条边的最近距离，用于边界软裁剪
                let dist_edge = (u + 0.5).min(lw - 0.5 - u).min(v + 0.5).min(lh - 0.5 - v);
                if dist_edge < -0.5 {
                    // 在图层外侧用画布像素占位，防止多频金字塔在图层边缘引入黑边渗色！
                    let bg_idx = (y * cw + x) * 3;
                    fg_row[x * 3] = canvas.data[bg_idx];
                    fg_row[x * 3 + 1] = canvas.data[bg_idx + 1];
                    fg_row[x * 3 + 2] = canvas.data[bg_idx + 2];
                    m_row[x] = 0.0;
                    continue;
                }

                let edge_alpha = if feather > 0.05 {
                    smoothstep(0.0, feather, dist_edge + 0.5)
                } else {
                    smoothstep(-0.5, 0.5, dist_edge)
                };

                let rgb = sample_bicubic_rgb(layer.image, u, v);
                let rgb_clamped = [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)];
                fg_row[x * 3] = rgb_clamped[0];
                fg_row[x * 3 + 1] = rgb_clamped[1];
                fg_row[x * 3 + 2] = rgb_clamped[2];

                let spec_alpha = match &p.mask {
                    LayerMaskSpec::Full => 1.0,
                    LayerMaskSpec::LinearGradient { start, end, invert } => {
                        let vx = end[0] - start[0];
                        let vy = end[1] - start[1];
                        let len2 = (vx * vx + vy * vy).max(1e-6);
                        let t =
                            (((xn - start[0]) * vx + (yn - start[1]) * vy) / len2).clamp(0.0, 1.0);
                        let a = 1.0 - (t * t * (3.0 - 2.0 * t));
                        if *invert { 1.0 - a } else { a }
                    }
                    LayerMaskSpec::RadialEllipse {
                        center,
                        radii,
                        feather,
                        invert,
                    } => {
                        let rx_n = (xn - center[0]) / radii[0].abs().max(1e-4);
                        let ry_n = (yn - center[1]) / radii[1].abs().max(1e-4);
                        let dist = rx_n.hypot(ry_n);
                        let f = feather.clamp(0.01, 1.0);
                        let a = 1.0 - smoothstep((1.0 - f).max(0.0), 1.0, dist);
                        if *invert { 1.0 - a } else { a }
                    }
                    LayerMaskSpec::LumaThreshold {
                        low,
                        high,
                        softness,
                        invert,
                    } => {
                        let lum = luma_rgb(rgb_clamped);
                        let s = softness.max(1e-4);
                        let a_lo = smoothstep(*low - s, *low + s, lum);
                        let a_hi = 1.0 - smoothstep(*high - s, *high + s, lum);
                        let a = (a_lo * a_hi).clamp(0.0, 1.0);
                        if *invert { 1.0 - a } else { a }
                    }
                    LayerMaskSpec::External { invert, .. } => {
                        let raw_a = if let Some(em) = layer.external_mask {
                            if ext_is_canvas {
                                em.get(x as u32, y as u32)
                            } else {
                                em.sample_bilinear(u, v)
                            }
                        } else {
                            1.0
                        }
                        .clamp(0.0, 1.0);
                        if *invert { 1.0 - raw_a } else { raw_a }
                    }
                };

                m_row[x] = (edge_alpha * spec_alpha * opacity).clamp(0.0, 1.0);
            }
        });

    let mut mask_img = GrayF32 {
        width: canvas.width,
        height: canvas.height,
        data: mask_data,
    };
    if let LayerMaskSpec::External { feather_px, .. } = p.mask
        && feather_px > 0.1
    {
        mask_img = gaussian_blur_gray(&mask_img, feather_px * 0.5);
    }

    (
        ImageF32 {
            width: canvas.width,
            height: canvas.height,
            domain: canvas.domain.clone(),
            data: fg_data,
        },
        mask_img,
    )
}

#[inline]
fn blend_channel(b: f32, f: f32, mode: BlendMode) -> f32 {
    match mode {
        BlendMode::Normal => f,
        BlendMode::Multiply => b * f,
        BlendMode::LinearDodge => b + f,
        BlendMode::Screen => {
            // HDR 安全滤色：对 [0, 1] 与经典 1-(1-b)(1-f) 完全等价，>1 时平滑保持单调增
            let bc = b.clamp(0.0, 1.0);
            let fc = f.clamp(0.0, 1.0);
            let base = 1.0 - (1.0 - bc) * (1.0 - fc);
            base + (b - bc).max(0.0) + (f - fc).max(0.0)
        }
        BlendMode::SoftLight => {
            // W3C Pegtop 柔光公式（[0,1] 平滑无折点，保留超 1.0 高光尾）
            let bc = b.clamp(0.0, 1.0);
            let fc = f.clamp(0.0, 1.0);
            let res = (1.0 - 2.0 * fc) * bc * bc + 2.0 * fc * bc;
            res + (b - bc).max(0.0)
        }
    }
}

fn apply_blend_mode(bg: &ImageF32, fg: &ImageF32, mode: BlendMode) -> ImageF32 {
    if mode == BlendMode::Normal {
        return fg.clone();
    }
    let mut data = vec![0.0f32; bg.data.len()];
    data.par_iter_mut()
        .zip(bg.data.par_iter().zip(fg.data.par_iter()))
        .for_each(|(dst, (&b, &f))| {
            *dst = blend_channel(b, f, mode);
        });
    ImageF32 {
        width: bg.width,
        height: bg.height,
        domain: bg.domain.clone(),
        data,
    }
}

/// Burt-Adelson 多频拉普拉斯金字塔无缝融合。
pub fn pyramid_blend_pair(bg: &ImageF32, fg: &ImageF32, mask: &GrayF32, levels: u32) -> ImageF32 {
    let lap_bg = build_laplacian_pyramid_rgb(bg, levels);
    let lap_fg = build_laplacian_pyramid_rgb(fg, levels);
    let g_mask = build_gaussian_pyramid_gray(mask, lap_bg.len() as u32);

    let mut lap_out = Vec::with_capacity(lap_bg.len());
    for i in 0..lap_bg.len() {
        let lb = &lap_bg[i];
        let lf = &lap_fg[i];
        let gm = &g_mask[i];
        let mut merged = vec![0.0f32; lb.data.len()];
        merged
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(idx, dst)| {
                let a = gm.data[idx].clamp(0.0, 1.0);
                let inv = 1.0 - a;
                let base = idx * 3;
                dst[0] = lb.data[base] * inv + lf.data[base] * a;
                dst[1] = lb.data[base + 1] * inv + lf.data[base + 1] * a;
                dst[2] = lb.data[base + 2] * inv + lf.data[base + 2] * a;
            });
        lap_out.push(ImageF32 {
            width: lb.width,
            height: lb.height,
            domain: bg.domain.clone(),
            data: merged,
        });
    }
    collapse_laplacian_pyramid_rgb(&lap_out)
}

/// 由四对对应点求解 3×3 透视单应矩阵 `H`（行主序，`H[8] = 1`），满足 `dst_i ~ H * src_i`。
fn solve_homography_quad(src: &[[f32; 2]; 4], dst: &[[f32; 2]; 4]) -> Option<[f32; 9]> {
    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let sx = src[i][0] as f64;
        let sy = src[i][1] as f64;
        let dx = dst[i][0] as f64;
        let dy = dst[i][1] as f64;
        let r0 = i * 2;
        let r1 = r0 + 1;
        a[r0] = [sx, sy, 1.0, 0.0, 0.0, 0.0, -dx * sx, -dx * sy, dx];
        a[r1] = [0.0, 0.0, 0.0, sx, sy, 1.0, -dy * sx, -dy * sy, dy];
    }

    // 列主元高斯-若尔当消元
    for col in 0..8 {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                pivot = r;
            }
        }
        if best < 1e-10 {
            return None;
        }
        a.swap(col, pivot);
        let div = a[col][col];
        for cell in a[col].iter_mut().skip(col) {
            *cell /= div;
        }
        let pivot_row = a[col];
        for (r, row) in a.iter_mut().enumerate() {
            if r != col {
                let factor = row[col];
                if factor.abs() > 1e-14 {
                    for (cell, &pv) in row.iter_mut().zip(pivot_row.iter()).skip(col) {
                        *cell -= factor * pv;
                    }
                }
            }
        }
    }

    Some([
        a[0][8] as f32,
        a[1][8] as f32,
        a[2][8] as f32,
        a[3][8] as f32,
        a[4][8] as f32,
        a[5][8] as f32,
        a[6][8] as f32,
        a[7][8] as f32,
        1.0,
    ])
}
