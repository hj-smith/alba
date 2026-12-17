//! 构图坐标系从左上角开始。透视、缩放和拉直绕原图中心，最后在校正画布上裁切。
use crate::ImageF32;
use glam::{DMat3, DVec3, Vec3};
use rayon::prelude::*;

/// 几何参数。裁切相对校正后的画布，输出尺寸按最近整数取整。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeometryParams {
    /// 左、上、宽、高，均为 0…1。
    pub crop_rect: Option<[f32; 4]>,
    /// 顺时针拉直角度 −45…45。
    pub straighten_deg: f32,
    /// 保持比例裁出四角都在原片内的实际像素，不放大。
    pub auto_inscribe: bool,
    /// 垂直梯形 −100…100，正值使下部展宽。
    pub vertical_keystone: f32,
    /// 水平梯形 −100…100，正值使右侧增高。
    pub horizontal_keystone: f32,
    /// 等比倍率，1 为原始尺寸。
    pub scale: f32,
    /// 额外水平倍率，1 为原比例。
    pub aspect: f32,
    /// 在校正画布水平镜像。
    pub flip_h: bool,
    /// 在校正画布垂直镜像。
    pub flip_v: bool,
}
impl Default for GeometryParams {
    fn default() -> Self {
        Self {
            crop_rect: None,
            straighten_deg: 0.,
            auto_inscribe: false,
            vertical_keystone: 0.,
            horizontal_keystone: 0.,
            scale: 1.,
            aspect: 1.,
            flip_h: false,
            flip_v: false,
        }
    }
}

fn inverse_map(w: u32, h: u32, p: &GeometryParams) -> (DMat3, u32, u32) {
    let center = DVec3::new((w - 1) as f64 * 0.5, (h - 1) as f64 * 0.5, 0.);
    let sx = if p.flip_h { -1. } else { 1. } / (p.scale as f64 * p.aspect as f64);
    let sy = if p.flip_v { -1. } else { 1. } / p.scale as f64;
    let perspective = DMat3::from_cols(
        DVec3::new(
            1.,
            0.,
            0.0035 * p.horizontal_keystone as f64 / center.x.max(0.5),
        ),
        DVec3::new(
            0.,
            1.,
            0.0035 * p.vertical_keystone as f64 / center.y.max(0.5),
        ),
        DVec3::Z,
    );
    let m = DMat3::from_rotation_z(-(p.straighten_deg as f64).to_radians())
        * perspective
        * DMat3::from_diagonal(DVec3::new(sx, sy, 1.));
    let mut zoom = 1f64;
    if p.auto_inscribe {
        // 对四角分别解 |s X| ≤ cx (1+s Z)，Y 同理。画布是凸集，四角约束足够。
        for x in [-center.x, center.x] {
            for y in [-center.y, center.y] {
                let q = m * DVec3::new(x, y, 0.);
                zoom = zoom
                    .max(q.x.abs() / center.x.max(0.5) - q.z)
                    .max(q.y.abs() / center.y.max(0.5) - q.z);
            }
        }
    }
    let inner = |n: u32| ((n - 1) as f64 / zoom).floor() as u32 + 1;
    let (width, height) = (inner(w), inner(h));
    let origin = glam::dvec2((width - 1) as f64, (height - 1) as f64) * 0.5;
    (
        DMat3::from_translation(center.truncate()) * m * DMat3::from_translation(-origin),
        width,
        height,
    )
}

fn weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    [
        -0.5 * t * (1. - t) * (1. - t),
        1. + t2 * (1.5 * t - 2.5),
        t * (0.5 + t * (2. - 1.5 * t)),
        0.5 * t2 * (t - 1.),
    ]
}
fn sample(img: &ImageF32, x: f64, y: f64) -> Vec3 {
    let x = x.clamp(0., (img.width - 1) as f64);
    let y = y.clamp(0., (img.height - 1) as f64);
    let (u, v) = (x as usize, y as usize);
    let w = img.width as usize;
    if x.fract() == 0. && y.fract() == 0. {
        return Vec3::from_slice(&img.data[3 * (v * w + u)..]);
    }
    let wx = weights(x.fract() as f32);
    let wy = weights(y.fract() as f32);
    let mut color = Vec3::ZERO;
    for (j, ky) in wy.into_iter().enumerate() {
        let row = (v + j).saturating_sub(1).min(img.height as usize - 1) * w;
        let mut line = Vec3::ZERO;
        for (i, kx) in wx.into_iter().enumerate() {
            let index = row + (u + i).saturating_sub(1).min(w - 1);
            line += kx * Vec3::from_slice(&img.data[3 * index..]);
        }
        color += ky * line;
    }
    color
}

/// 单次 Catmull–Rom 逆采样，未启用内接时画布外填黑。
pub fn apply_geometry(img: ImageF32, p: &GeometryParams) -> ImageF32 {
    if *p == GeometryParams::default() || img.data.is_empty() {
        return img;
    }
    let [x, y, w, h] = p.crop_rect.unwrap_or([0., 0., 1., 1.]);
    let crop = |origin: f32, length: f32, n: u32| {
        let size = ((length * n as f32).round() as u32).clamp(1, n);
        (((origin * n as f32).round() as u32).min(n - size), size)
    };
    let (m, canvas_w, canvas_h) = inverse_map(img.width, img.height, p);
    let (x0, width) = crop(x, w, canvas_w);
    let (y0, height) = crop(y, h, canvas_h);
    let mut dst = ImageF32::new(width, height, img.domain.clone());
    dst.data
        .par_chunks_exact_mut(3 * width as usize)
        .enumerate()
        .for_each(|(j, row)| {
            let start = m * DVec3::new(x0 as f64, (y0 as usize + j) as f64, 1.);
            for (i, d) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let q = start + m.x_axis * i as f64;
                let (x, y) = (q.x / q.z, q.y / q.z);
                if q.z > 0.
                    && x >= -1e-8
                    && y >= -1e-8
                    && x <= img.width as f64 - 1. + 1e-8
                    && y <= img.height as f64 - 1. + 1e-8
                {
                    sample(&img, x, y).write_to_slice(d);
                }
            }
        });
    dst
}
