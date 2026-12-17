//! 局部蒙版。坐标归一化，渐变方向与 alba-model 的 GraduatedShape 一致。
use crate::{ImageF32, detail, falloff, filter, lab, luma, rgb, smooth};
use glam::{Vec2, Vec3};
use rayon::prelude::*;

/// 一个连续笔触。折线各段在同一笔内只覆盖一次，多笔叠加流量。
#[derive(Debug, Clone)]
pub struct BrushStroke {
    /// 归一化折线顶点，一个顶点表示点按。
    pub points: Vec<[f32; 2]>,
    /// 在当前图像上的像素半径。
    pub radius_px: f32,
    /// 实心半径比例 0…1。
    pub hardness: f32,
    /// 笔触不透明度 0…1。
    pub flow: f32,
    /// 为真时擦除本画笔内之前的笔触。
    pub erase: bool,
}
/// 蒙版来源。几何坐标按图像宽高归一化。
#[derive(Debug, Clone)]
pub enum MaskSource {
    /// 起点全选，终点不选，中间作三次平滑。
    LinearGradient { start: [f32; 2], end: [f32; 2] },
    /// 椭圆半轴分别相对宽、高，顺时针角度，羽化比例 0…1。
    RadialGradient {
        center: [f32; 2],
        rx: f32,
        ry: f32,
        angle_deg: f32,
        feather: f32,
        invert: bool,
    },
    /// 顺序绘制的画笔。
    BrushMask { strokes: Vec<BrushStroke> },
    /// 闭区间及两边的羽化宽度，单位为 OkLab L。
    LuminanceRange {
        min_l: f32,
        max_l: f32,
        feather: f32,
    },
    /// 以 OkLCh 指定目标，容差和羽化为 ab 平面距离。
    ColorRange {
        hue_deg: f32,
        chroma: f32,
        tolerance: f32,
        feather: f32,
    },
    /// 天空高度和蓝色/亮度先验，羽化比例 0…1。
    AiSky { feather: f32 },
    /// 主体中心与椭圆半径均相对图像宽高，羽化比例 0…1。
    AiSubject {
        center: [f32; 2],
        radius: [f32; 2],
        feather: f32,
    },
    /// 行优先灰度，双线性上采样，细化半径为输出像素，零关闭。
    RasterMask {
        width: u32,
        height: u32,
        data: Vec<u8>,
        refine_radius_px: usize,
    },
}
/// 软选区按顺序合成。
#[derive(Debug, Clone, Copy)]
pub enum MaskOp {
    /// 合并 a + b − ab。
    Add,
    /// 扣除 a(1 − b)。
    Subtract,
    /// 交集 ab。
    Intersect,
}
/// 白盒增量。曝光以 EV 为单位，降噪 0…100，其余 −100…100。
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct LocalAdjustments {
    /// 线性曝光档数。
    pub exposure_ev: f32,
    /// 以中灰为支点的反差。
    pub contrast: f32,
    /// 高光。
    pub highlights: f32,
    /// 阴影。
    pub shadows: f32,
    /// 白场。
    pub whites: f32,
    /// 黑场。
    pub blacks: f32,
    /// 蓝黄偏移，正值偏暖。
    pub temperature_shift: f32,
    /// 绿品偏移，正值偏品。
    pub tint_shift: f32,
    /// 优先调整低饱和色。
    pub vibrance: f32,
    /// 饱和度。
    pub saturation: f32,
    /// 中尺度局部反差。
    pub clarity: f32,
    /// 大气散射强度。
    pub dehaze: f32,
    /// 正值锐化，负值柔化纹理。
    pub sharpness: f32,
    /// 明度和色度降噪。
    pub denoise: f32,
}
/// 一层选区及其局部白盒调整。
#[derive(Debug, Clone)]
pub struct LocalMaskLayer {
    /// 空画布开始，通常先添加形状。
    pub shapes: Vec<(MaskOp, MaskSource)>,
    /// 合成后反选。
    pub invert: bool,
    /// 图层不透明度 0…1。
    pub opacity: f32,
    /// 此层的增量。
    pub adjust: LocalAdjustments,
}
impl Default for LocalMaskLayer {
    fn default() -> Self {
        Self {
            shapes: Vec::new(),
            invert: false,
            opacity: 1.,
            adjust: LocalAdjustments::default(),
        }
    }
}

/// 按图像明度细化同尺寸的软选区，半径为像素。
pub fn guided_filter_refine(img: &ImageF32, alpha: &mut [f32], radius_px: usize) {
    if radius_px == 0 || alpha.is_empty() {
        return;
    }
    filter::guided(
        &filter::guide(img),
        alpha,
        img.width as usize,
        radius_px,
        0.00015,
    );
    alpha.par_iter_mut().for_each(|a| *a = a.clamp(0., 1.));
}

fn brush(out: &mut [f32], w: usize, extent: Vec2, strokes: &[BrushStroke]) {
    for stroke in strokes {
        let r = stroke.radius_px;
        let pts: Vec<_> = stroke
            .points
            .iter()
            .map(|p| Vec2::from(*p) * extent)
            .collect();
        if pts.is_empty() {
            continue;
        }
        let segments: Vec<_> = pts
            .iter()
            .zip(pts.iter().skip(1).chain(pts.last()))
            .map(|(&a, &b)| {
                let d = b - a;
                (
                    a,
                    d,
                    d.length_squared().max(f32::EPSILON).recip(),
                    a.min(b) - r,
                    a.max(b) + r,
                )
            })
            .collect();
        out.par_chunks_mut(w).enumerate().for_each_init(
            || vec![0f32; w],
            |coverage, (y, row)| {
                let y = y as f32;
                let (mut lo, mut hi) = (w, 0);
                for &(a, d, inv, min, max) in &segments {
                    if y < min.y || y > max.y {
                        continue;
                    }
                    let left = (min.x.ceil() as usize).min(w);
                    let right = ((max.x.floor() as usize) + 1).min(w);
                    lo = lo.min(left);
                    hi = hi.max(right);
                    for (j, v) in coverage[left..right].iter_mut().enumerate() {
                        let p = Vec2::new((left + j) as f32, y) - a;
                        let distance = (p - d * (p.dot(d) * inv).clamp(0., 1.)).length();
                        *v = v.max(falloff(distance, r, r * (1. - stroke.hardness)));
                    }
                }
                for x in lo..hi {
                    let a = coverage[x] * stroke.flow;
                    row[x] += a * (f32::from(!stroke.erase) - row[x]);
                    coverage[x] = 0.;
                }
            },
        );
    }
}

fn raster(data: &[u8], w: usize, h: usize, uv: Vec2) -> f32 {
    let p = uv * Vec2::new((w - 1) as f32, (h - 1) as f32);
    let (x, y) = (p.x as usize, p.y as usize);
    let sample = |row: usize| {
        let a = data[row * w + x] as f32;
        a + (data[row * w + (x + 1).min(w - 1)] as f32 - a) * p.x.fract()
    };
    let a = sample(y);
    (a + (sample((y + 1).min(h - 1)) - a) * p.y.fract()) / 255.
}

fn source(img: &ImageF32, shape: &MaskSource, out: &mut [f32]) {
    let (w, h) = (img.width as usize, img.height as usize);
    let extent = Vec2::new((w - 1) as f32, (h - 1) as f32);
    let inv = extent.max(Vec2::ONE).recip();
    let mut fill = |f: &(dyn Fn(Vec2, usize) -> f32 + Sync)| {
        out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                *v = f(Vec2::new(x as f32, y as f32), y * w + x);
            }
        });
    };
    match *shape {
        MaskSource::LinearGradient { start, end } => {
            let a = Vec2::from(start) * extent;
            let d = Vec2::from(end) * extent - a;
            let normal = d / d.length_squared().max(f32::EPSILON);
            fill(&|p, _| 1. - smooth((p - a).dot(normal)));
        }
        MaskSource::RadialGradient {
            center,
            rx,
            ry,
            angle_deg,
            feather,
            invert,
        } => {
            let c = Vec2::from(center) * extent;
            let axes = (Vec2::new(rx, ry) * extent.max(Vec2::ONE)).max(Vec2::splat(f32::EPSILON));
            let angle = Vec2::from_angle(-angle_deg.to_radians());
            fill(&|p, _| {
                let d = (angle.rotate(p - c) / axes).length();
                let a = falloff(d, 1., feather);
                if invert { 1. - a } else { a }
            });
        }
        MaskSource::BrushMask { ref strokes } => {
            out.fill(0.);
            brush(out, w, extent, strokes)
        }
        MaskSource::LuminanceRange {
            min_l,
            max_l,
            feather,
        } => fill(&|_, i| {
            let l = lab(&img.data[3 * i..]).x;
            falloff((min_l - l).max(l - max_l), feather, feather)
        }),
        MaskSource::ColorRange {
            hue_deg,
            chroma,
            tolerance,
            feather,
        } => {
            let target = Vec2::from_angle(hue_deg.to_radians()) * chroma;
            fill(&|_, i| {
                let v = lab(&img.data[3 * i..]);
                falloff(
                    Vec2::new(v.y, v.z).distance(target),
                    tolerance + feather,
                    feather,
                )
            });
        }
        MaskSource::AiSky { .. } | MaskSource::AiSubject { .. } => {
            // 用线性亮度引导先验 alpha 的局部线性回归。与画布共用 3×3 窗口和正则项。
            let mut prior = vec![0.; w * h];
            prior.par_iter_mut().enumerate().for_each(|(i, a)| {
                let uv = Vec2::new((i % w) as f32, (i / w) as f32) * inv;
                let rgb = (alba_color::matrix::srgb() * Vec3::from_slice(&img.data[3 * i..]))
                    .clamp(Vec3::ZERO, Vec3::ONE)
                    .map(alba_color::lut::encode_srgb);
                let y = rgb.dot(Vec3::new(0.2126, 0.7152, 0.0722));
                *a = match *shape {
                    MaskSource::AiSky { feather } => {
                        let top = 1. - smooth((uv.y - 0.32) / 0.4);
                        let blue =
                            ((rgb.z - rgb.y * 0.45 - rgb.x * 0.25) * 2.2 + y * 0.75).clamp(0., 1.);
                        let feature = blue.max(smooth((y - 0.24) / 0.44) * 0.92);
                        smooth(
                            (top * (0.45 + 0.55 * feature) - 0.18)
                                / (feather.clamp(0.08, 1.) * 0.6),
                        )
                    }
                    MaskSource::AiSubject {
                        center,
                        radius,
                        feather,
                    } => {
                        let d = ((uv - Vec2::from(center))
                            / Vec2::from(radius).max(Vec2::splat(0.001)))
                        .length();
                        let radial = 1. - smooth((d - 0.18 / 0.68) / (0.5 / 0.68));
                        let salience =
                            smooth((uv.y - 0.14) / 0.28) * (1. - smooth((y - 0.86) / 0.13));
                        smooth(
                            (radial * (0.42 + 0.58 * salience) - 0.12)
                                / (feather.clamp(0.08, 1.) * 0.55),
                        )
                    }
                    _ => unreachable!(),
                };
            });
            fill(&|_, i| {
                let (x, y) = (i % w, i / w);
                let mut sums = glam::Vec4::ZERO;
                let mut n = 0.;
                for yy in y.saturating_sub(1)..(y + 2).min(h) {
                    for xx in x.saturating_sub(1)..(x + 2).min(w) {
                        let j = yy * w + xx;
                        let l = luma(&img.data[j * 3..]);
                        sums += glam::vec4(l, prior[j], l * l, l * prior[j]);
                        n += 1.;
                    }
                }
                let m = sums / n;
                let slope = (m.w - m.x * m.y) / ((m.z - m.x * m.x).max(0.) + 0.0004);
                (m.y + slope * (luma(&img.data[i * 3..]) - m.x)).clamp(0., 1.)
            });
        }
        MaskSource::RasterMask {
            width,
            height,
            ref data,
            refine_radius_px,
        } => {
            if width == img.width && height == img.height {
                fill(&|_, i| data[i] as f32 / 255.);
            } else {
                fill(&|p, _| raster(data, width as usize, height as usize, p * inv));
            }
            guided_filter_refine(img, out, refine_radius_px);
        }
    }
}

/// 输出行优先 alpha，宽高须与传入的工作图一致。叠色预览使用相同的图层输入。
pub fn render_mask_alpha(
    width: u32,
    height: u32,
    img: &ImageF32,
    layer: &LocalMaskLayer,
) -> Vec<f32> {
    assert_eq!(
        (width, height),
        (img.width, img.height),
        "蒙版和引导图必须同尺寸"
    );
    let mut alpha = vec![0.; width as usize * height as usize];
    if alpha.is_empty() {
        return alpha;
    }
    let mut tmp = vec![0.; alpha.len()];
    for (op, shape) in &layer.shapes {
        source(img, shape, &mut tmp);
        alpha.par_iter_mut().zip(&tmp).for_each(|(a, &b)| match op {
            MaskOp::Add => *a += b * (1. - *a),
            MaskOp::Subtract => *a *= 1. - b,
            MaskOp::Intersect => *a *= b,
        });
    }
    alpha
        .par_iter_mut()
        .for_each(|v| *v = layer.opacity * if layer.invert { 1. - *v } else { *v });
    alpha
}

fn tone(mut q: Vec3, a: &LocalAdjustments) -> Vec3 {
    if [a.contrast, a.highlights, a.shadows, a.whites, a.blacks]
        .iter()
        .any(|&v| v != 0.)
    {
        let y = luma(&q.to_array()).max(0.);
        let l = y.cbrt();
        let high = smooth((l - 0.52) / 0.3);
        let low = smooth((0.6 - l) / 0.35);
        let black = smooth((0.4 - l) / 0.28);
        let white = smooth((l - 0.75) / 0.25);
        let ev = a.contrast * (l - 0.18f32.cbrt()).clamp(-0.6, 0.6) * 2.
            + a.highlights * high * (1. - 0.6 * white)
            + a.shadows * low * (1. - 0.6 * black)
            + a.whites * white
            + a.blacks * black;
        q *= (ev * 0.01).exp2();
    }
    if a.vibrance != 0. || a.saturation != 0. {
        let mut v = lab(&q.to_array());
        let scale = (1. + a.saturation * 0.01)
            * (1. + a.vibrance * 0.01 * (1. - smooth(v.y.hypot(v.z) / 0.25)));
        v.y *= scale;
        v.z *= scale;
        q = rgb(v);
    }
    q
}

/// 图层按顺序处理。空间滤镜先取得完整邻域，最后在场景线性域仅混合选中像素。
pub fn apply_local_masks(img: &mut ImageF32, layers: &[LocalMaskLayer]) {
    for layer in layers {
        let a = &layer.adjust;
        if layer.opacity == 0. || *a == LocalAdjustments::default() {
            continue;
        }
        let alpha = render_mask_alpha(img.width, img.height, img, layer);
        let spatial = a.clarity != 0. || a.denoise != 0. || a.dehaze != 0. || a.sharpness != 0.;
        let mut filtered = spatial.then(|| img.clone());
        if let Some(src) = filtered.as_mut() {
            detail::denoise(src, a.denoise, a.denoise);
            detail::dehaze(src, a.dehaze);
            detail::clarity(src, a.clarity);
            if a.sharpness > 0. {
                detail::sharpen(
                    src,
                    &detail::Sharpening {
                        amount: a.sharpness,
                        ..Default::default()
                    },
                );
            } else {
                detail::texture(src, a.sharpness);
            }
        }
        let warm = a.temperature_shift * 0.005;
        let tint = a.tint_shift * 0.003;
        let gain = (Vec3::new(warm + tint, -tint, -warm + tint) + a.exposure_ev).map(f32::exp2);
        img.data
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(i, p)| {
                let weight = alpha[i];
                if weight == 0. {
                    return;
                }
                let v = Vec3::from_slice(p);
                let src = filtered
                    .as_ref()
                    .map_or(v, |f| Vec3::from_slice(&f.data[3 * i..]));
                v.lerp(tone(src * gain, a), weight).write_to_slice(p);
            });
    }
}
