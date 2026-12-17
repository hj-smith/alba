//! 共用参数打包与 CPU f32 参照。矩阵在 CPU 预计算，WGSL 直接使用相同列向量。
use alba_color::{
    lut::{Cube, encode_srgb},
    matrix, tonemap,
};
use alba_model::{ColorDomain, GlobalWhiteboxParams, ToneMapper};
use glam::{Mat3, Vec3, vec3};
use rayon::prelude::*;

/// 一次末段运算。白平衡为相对线性增益，已在相机域应用拍摄白平衡时取 ONE。
pub struct Finish<'a> {
    pub global: &'a GlobalWhiteboxParams,
    pub balance: Vec3,
    pub look: Option<&'a Cube>,
    pub strength: f32,
    pub display: Option<&'a Cube>,
}
impl<'a> Finish<'a> {
    pub fn new(global: &'a GlobalWhiteboxParams) -> Self {
        Self {
            global,
            balance: Vec3::ONE,
            look: None,
            strength: 1.,
            display: None,
        }
    }
    pub(crate) fn pack(&self) -> Packed {
        let mut p = Packed {
            u: [[0.; 4]; 42],
            points: vec![],
        };
        let g = self.global;
        p.u[0] = self.balance.extend(g.exposure_ev.exp2()).to_array();
        p.u[1] = [g.contrast, g.highlights, g.shadows, g.whites].map(|x| x * 0.01);
        p.u[2] = [
            g.blacks * 0.01,
            g.saturation * 0.01,
            g.vibrance * 0.01,
            match g.tone_mapper {
                ToneMapper::Agx => 1.,
                ToneMapper::Sigmoid => 2.,
                ToneMapper::Filmic => 3.,
                _ => 0.,
            },
        ];
        p.u[3] = tonemap::AGX;
        let grading = &g.color_grading;
        let centers = [28., 55., 100., 145., 195., 260., 300., 340.];
        for (i, b) in g.hsl.iter().enumerate() {
            p.u[4 + i] = [
                b.hue_shift_deg.clamp(-30., 30.).to_radians(),
                b.chroma * 0.01,
                b.lightness * 0.002,
                centers[i],
            ]
        }
        for (i, w) in [
            &grading.shadows,
            &grading.midtones,
            &grading.highlights,
            &grading.global,
        ]
        .into_iter()
        .enumerate()
        {
            let a = w.hue_deg.to_radians();
            p.u[12 + i] = [
                w.luminance * 0.002,
                w.chroma * 0.0015 * a.cos(),
                w.chroma * 0.0015 * a.sin(),
                0.,
            ]
        }
        let grade = p.u[4..16].iter().any(|v| v[..3] != [0.; 3]);
        p.u[16] = [
            grading.balance * 0.002,
            0.05 + grading.blending * 0.0025,
            grade as u8 as f32,
            self.display.map_or(0., |d| d.size as f32),
        ];
        if let Some(c) = self.look {
            p.u[17] = [
                c.size as f32,
                self.strength.clamp(0., 1.),
                match c.domain {
                    ColorDomain::AdobeRgb => 1.,
                    ColorDomain::Rec709 if c.gamma24 => 4.,
                    ColorDomain::Rec709 => 2.,
                    ColorDomain::LinearRec2020 => 3.,
                    _ => 0.,
                },
                0.,
            ];
            p.u[18] = c.min.extend(0.).to_array();
            p.u[19] = c.max.extend(0.).to_array();
            p.mat(20, c.gamut());
            p.mat(23, c.gamut().inverse())
        }
        let inset = tonemap::inset();
        p.mat(26, inset);
        p.mat(29, tonemap::outset());
        let lms = matrix::lms() * matrix::xyz();
        p.mat(32, lms);
        p.mat(35, lms.inverse());
        p.mat(38, matrix::srgb());
        let c = &g.tone_curve;
        for (k, pts) in [&c.luma, &c.red, &c.green, &c.blue].into_iter().enumerate() {
            if !pts.is_empty() && pts.as_slice() != [[0., 0.], [1., 1.]] {
                p.u[41][k] = 256.;
                bake_curve(pts, &mut p.points);
            }
        }
        p
    }
    /// 交错输出以 [R,G,B,1] 对齐，和显存布局一致。
    pub fn cpu(&self, input: &[[f32; 4]]) -> Vec<[f32; 4]> {
        let p = self.pack();
        input
            .par_iter()
            .map(|v| self.pixel(&p, Vec3::from_slice(v)).extend(1.).to_array())
            .collect()
    }
    /// 场景线性 Rec.2020，保留负噪点及白点以上的曲线延展，不做显示编码。
    pub fn apply_creative_grade_linear(&self, rgb: &mut [f32]) {
        let p = self.pack();
        // 内置黑白表带 1% 蓝色调，HDR 全强度黑白输出须落在精确灰轴。
        let mono = self.strength >= 1.
            && self.look.is_some_and(|c| {
                c.values
                    .iter()
                    .all(|v| (v.x - v.y).abs() < 1e-6 && (v.x - v.z).abs() < 0.015)
            });
        rgb.par_chunks_exact_mut(3).for_each(|pixel| {
            let mut v = Self::creative_tone(&p, Vec3::from_slice(pixel));
            if p.u[16][2] > 0. {
                v = grade(&p, v);
            }
            if let Some(cube) = self.look
                && self.strength > 0.
            {
                let scale = v.max_element().max(1.);
                v = cube.apply(v / scale, self.strength) * scale;
            }
            if mono || p.u[2][1] <= -1. {
                v = Vec3::splat(v.dot(vec3(0.2627002, 0.67799807, 0.059301715)));
            }
            pixel.copy_from_slice(&v.to_array());
        });
    }
    fn creative_tone(p: &Packed, v: Vec3) -> Vec3 {
        let u = &p.u;
        let luma = vec3(0.2627002, 0.67799807, 0.059301715);
        let mut v = v * p.v(0) * u[0][3];
        let y = v.dot(luma).max(0.);
        let l = y / (y + 0.18);
        let [contrast, hi, sh, white] = u[1];
        let ev =
            contrast * (l - 0.5) * 2. + hi * l * l + sh * (1. - l) * (1. - l) + white * l.powi(4);
        v = v * ev.exp2() + Vec3::splat(u[2][0] * 0.04 * (1. - l));
        let y = v.dot(luma);
        let sat = (1. + u[2][1]).max(0.)
            * (1. + u[2][2] * (1. - (v.max_element() - v.min_element()).clamp(0., 1.)));
        v = Vec3::splat(y) + (v - Vec3::splat(y)) * sat;
        let mut off = 0;
        for k in 0..4 {
            let n = u[41][k] as usize;
            if n > 0 {
                let points = &p.points[off..off + n];
                if k == 0 {
                    let y = v.dot(luma);
                    v += Vec3::splat(curve(points, y) - y)
                } else {
                    v[k - 1] = curve(points, v[k - 1])
                }
                off += n;
            }
        }
        v
    }
    // SDR 与既有 WGSL 同序，色轮权重按映射后的明度计算。
    fn pixel(&self, p: &Packed, v: Vec3) -> Vec3 {
        let u = &p.u;
        let v = Self::creative_tone(p, v);
        let mut v = match u[2][3] as u32 {
            1 => tonemap::agx(v),
            2 => tonemap::sigmoid(v),
            3 => v.map(|x| x.max(0.) / (1. + x.max(0.))),
            _ => v,
        };
        if u[16][2] > 0. {
            v = grade(p, v)
        }
        if let Some(c) = self.look {
            v = c.apply(v, self.strength)
        }
        let encoded = if let Some(display) = self.display {
            display.sample(v.map(encode_srgb))
        } else {
            (matrix::srgb() * v).map(encode_srgb)
        };
        let encoded = encoded.clamp(Vec3::ZERO, Vec3::ONE);
        if u[2][1] <= -1. {
            Vec3::splat(encoded.dot(vec3(0.2126, 0.7152, 0.0722)))
        } else {
            encoded
        }
    }
}
pub(crate) struct Packed {
    pub u: [[f32; 4]; 42],
    pub points: Vec<[f32; 2]>,
}
impl Packed {
    fn mat(&mut self, start: usize, m: Mat3) {
        for i in 0..3 {
            self.u[start + i] = m.col(i).extend(0.).to_array()
        }
    }
    fn v(&self, i: usize) -> Vec3 {
        Vec3::from_slice(&self.u[i])
    }
}
// 画布 toneCurveMath.ts 使用相同的单调 Hermite 切线与 256 级量化。
fn bake_curve(points: &[[f32; 2]], out: &mut Vec<[f32; 2]>) {
    let mut p: Vec<_> = points.iter().map(|v| v.map(f64::from)).collect();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let n = p.len();
    let h: Vec<_> = p
        .windows(2)
        .map(|v| (v[1][0] - v[0][0]).max(1e-5))
        .collect();
    let d: Vec<_> = p
        .windows(2)
        .zip(&h)
        .map(|(v, h)| (v[1][1] - v[0][1]) / h)
        .collect();
    let mut m = vec![0.; n];
    if n > 1 {
        m[0] = d[0];
        m[n - 1] = d[n - 2];
        for i in 1..n - 1 {
            if d[i - 1] * d[i] > 0. {
                let a = 2. * h[i] + h[i - 1];
                let b = h[i] + 2. * h[i - 1];
                m[i] = (a + b) / (a / d[i - 1] + b / d[i]);
            }
        }
        for i in 0..n - 1 {
            if d[i].abs() < 1e-6 {
                m[i] = 0.;
                m[i + 1] = 0.;
            } else {
                let norm = (m[i] / d[i]).hypot(m[i + 1] / d[i]);
                if norm > 3. {
                    m[i] *= 3. / norm;
                    m[i + 1] *= 3. / norm;
                }
            }
        }
    }
    for j in 0..256 {
        let x = j as f64 / 255.;
        let y = if x <= p[0][0] {
            p[0][1]
        } else if x >= p[n - 1][0] {
            p[n - 1][1]
        } else {
            let i = p.partition_point(|v| v[0] < x) - 1;
            let t = (x - p[i][0]) / h[i];
            // 与画布按相同运算顺序求值，避免恰落在 RGBA8 半码值时舍入相反。
            let t2 = t * t;
            let t3 = t2 * t;
            (2. * t3 - 3. * t2 + 1.) * p[i][1]
                + (t3 - 2. * t2 + t) * h[i] * m[i]
                + (-2. * t3 + 3. * t2) * p[i + 1][1]
                + (t3 - t2) * h[i] * m[i + 1]
        };
        out.push([x as f32, (y.clamp(0., 1.) * 255.).round() as f32 / 255.]);
    }
}

fn curve(pts: &[[f32; 2]], x: f32) -> f32 {
    let t = x.clamp(0., 1.) * 255.;
    let i = (t as usize).min(254);
    let a = pts[i][1];
    a + (t - i as f32) * (pts[i + 1][1] - a) + (x - x.clamp(0., 1.))
}
fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}
fn grade(p: &Packed, v: Vec3) -> Vec3 {
    let mut lch = matrix::polar(matrix::xyz_to_lab(matrix::xyz() * v));
    let mut h = lch.z.to_degrees().rem_euclid(360.);
    if h < 28. {
        h += 360.
    }
    let mut k = 4;
    while k < 11 && h > p.u[k + 1][3] {
        k += 1
    }
    let next = if k == 11 { 4 } else { k + 1 };
    let end = if k == 11 { 388. } else { p.u[next][3] };
    let change = p.v(k).lerp(p.v(next), smooth(p.u[k][3], end, h)) * smooth(0.005, 0.05, lch.y);
    lch.z += change.x;
    lch.y *= 1. + change.y;
    lch.x += change.z;
    let x = lch.x - p.u[16][0];
    let w = p.u[16][1];
    let s = 1. - smooth(0.3 - w, 0.3 + w, x);
    let hi = smooth(0.7 - w, 0.7 + w, x);
    let lab =
        matrix::cartesian(lch) + p.v(12) * s + p.v(13) * (1. - s - hi) + p.v(14) * hi + p.v(15);
    matrix::xyz().inverse() * matrix::lab_to_xyz(lab)
}
