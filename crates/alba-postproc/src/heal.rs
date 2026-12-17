//! 污点笔。通过圆盘 Poisson 核延拓边界残差，修复区内保留源补丁的拉普拉斯。
use crate::{ImageF32, falloff};
use glam::{Vec2, Vec3};
use rayon::prelude::*;

/// 修复笔类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpotMode {
    /// 仿制并羽化。
    Clone,
    /// 融合源梯度和目标边界。
    Heal,
}
/// 圆形笔印。长线可连续叠放，后一个笔印读取前一笔的结果。
#[derive(Debug, Clone, Copy)]
pub struct Spot {
    /// 仿制或修复。
    pub mode: SpotMode,
    /// 归一化目标中心。
    pub target_xy: [f32; 2],
    /// 归一化源中心，省略时自动搜索。
    pub source_xy: Option<[f32; 2]>,
    /// 笔印半径，像素。
    pub radius_px: f32,
    /// 边缘羽化比例 0…1。
    pub feather: f32,
    /// 强度 0…1。
    pub opacity: f32,
}

fn pixel(img: &ImageF32, p: Vec2) -> Vec3 {
    let x = p.x.clamp(0., (img.width - 1) as f32);
    let y = p.y.clamp(0., (img.height - 1) as f32);
    let row = |j| {
        let a = Vec3::from(img.pixel(x as u32, j));
        a.lerp(
            Vec3::from(img.pixel((x as u32 + 1).min(img.width - 1), j)),
            x.fract(),
        )
    };
    row(y as u32).lerp(row((y as u32 + 1).min(img.height - 1)), y.fract())
}

fn find_patch(img: &ImageF32, dst: Vec2, r: f32, extent: Vec2) -> Option<Vec2> {
    let ring: Vec<_> = (0..32)
        .map(|i| {
            let d = Vec2::from_angle(i as f32 * std::f32::consts::TAU / 32.) * r;
            (d, pixel(img, dst + d))
        })
        .collect();
    let mut best = None;
    let mut cost = f32::INFINITY;
    let radius_norm = r / img.width.min(img.height).max(1) as f32;
    let target = dst / extent.max(Vec2::ONE);
    let front = (radius_norm * 2.2).max(0.05);
    let candidate = if target.x + front <= 0.96 {
        target.x + front
    } else {
        (target.x - front).max(0.04)
    };
    for k in [0., 2.2, 3., 4., 5.5] {
        for i in 0..32 {
            if k == 0. && i != 0 {
                break;
            }
            let uv = if k == 0. {
                Vec2::new(candidate, target.y)
            } else {
                target
                    + Vec2::from_angle(i as f32 * std::f32::consts::TAU / 32.)
                        * (k * radius_norm)
                        * extent.min_element()
                        / extent.max(Vec2::ONE)
            };
            let src = (uv * 10000.).round() * 0.0001 * extent;
            let offset = src - dst;
            if src.min_element() < r
                || (extent - src).min_element() < r
                || offset.length() <= 2. * r
            {
                continue;
            }
            let mut mean = Vec3::ZERO;
            let mut m2 = 0.;
            let mut count = 0.;
            let step = r / 6.;
            let n = 6;
            for y in -n..=n {
                for x in -n..=n {
                    let d = Vec2::new(x as f32, y as f32) * step;
                    if d.length_squared() > r * r {
                        continue;
                    }
                    let q = pixel(img, src + d);
                    count += 1.;
                    let delta = q - mean;
                    mean += delta / count;
                    m2 += delta.dot(q - mean);
                }
            }
            let mut diff = Vec3::ZERO;
            let mut square = 0.;
            for &(d, p) in &ring {
                let error = pixel(img, src + d) - p;
                diff += error;
                square += error.length_squared();
            }
            // 去掉常量偏色后比较环上的纹理，保留少量色差代价来打破平局。
            let shift = (diff / 32.).length_squared();
            let score = m2 / count + 3. * (square / 32. - shift).max(0.) + 0.08 * shift;
            if score < cost {
                cost = score;
                best = Some(src);
            }
        }
    }
    best
}

/// 无手动供体时把搜索结果存进配方即可在代理与全幅上精确重用。
pub fn resolve_spot_source(img: &ImageF32, s: &Spot) -> Option<[f32; 2]> {
    let extent = Vec2::new((img.width - 1) as f32, (img.height - 1) as f32);
    s.source_xy.or_else(|| {
        find_patch(img, Vec2::from(s.target_xy) * extent, s.radius_px, extent)
            .map(|v| (v / extent.max(Vec2::ONE)).to_array())
    })
}

fn apply_spot(img: &mut ImageF32, s: &Spot) {
    let extent = Vec2::new((img.width - 1) as f32, (img.height - 1) as f32);
    let dst = Vec2::from(s.target_xy) * extent;
    let r = s.radius_px;
    let src = resolve_spot_source(img, s).map(|uv| Vec2::from(uv) * extent);
    // 整幅图都容不下第二块圆盘时，用零源梯度做调和插值。
    let patch = |d| src.map_or(Vec3::ZERO, |p| pixel(img, p + d));
    let heal = s.mode == SpotMode::Heal || src.is_none();
    let mut boundary = Vec::new();
    if heal {
        let n = ((std::f32::consts::TAU * r).ceil() as usize).clamp(32, 512);
        for j in 0..n {
            let d = Vec2::from_angle(j as f32 * std::f32::consts::TAU / n as f32) * r;
            boundary.push((d, pixel(img, dst + d) - patch(d)));
        }
    }
    let lo = (dst - r).ceil().max(Vec2::ZERO).as_uvec2();
    let hi = (dst + r).floor().min(extent).as_uvec2();
    if lo.x > hi.x || lo.y > hi.y {
        return;
    }
    let w = (hi.x - lo.x + 1) as usize;
    let h = (hi.y - lo.y + 1) as usize;
    // 只暂存脏矩形，重叠仿制时读到的是同一笔开始前的源像素。
    let mut region = vec![Vec3::ZERO; w * h];
    region.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, v) in row.iter_mut().enumerate() {
            let xy = lo.as_vec2() + Vec2::new(x as f32, y as f32);
            let d = xy - dst;
            let original = Vec3::from(img.pixel(xy.x as u32, xy.y as u32));
            let a = falloff(d.length(), r, s.feather * r) * s.opacity;
            if a == 0. {
                *v = original;
                continue;
            }
            let mut q = patch(d);
            if heal {
                // Poisson 权重 (r²−|d|²)/|u−d|² 中的公共因子在归一化时约去。
                let mut sum = Vec3::ZERO;
                let mut total = 0.;
                for &(u, residual) in &boundary {
                    let weight = u.distance_squared(d).max(1e-8).recip();
                    sum += weight * residual;
                    total += weight;
                }
                q += sum / total;
            }
            *v = original.lerp(q, a);
        }
    });
    for (y, row) in region.chunks_exact(w).enumerate() {
        let start = ((lo.y as usize + y) * img.width as usize + lo.x as usize) * 3;
        for (v, p) in row.iter().zip(img.data[start..].as_chunks_mut::<3>().0) {
            v.write_to_slice(p);
        }
    }
}

/// 依次处理仿制和修复笔印。
pub fn apply_spots(img: &mut ImageF32, spots: &[Spot]) {
    if img.data.is_empty() {
        return;
    }
    for s in spots {
        apply_spot(img, s);
    }
}
