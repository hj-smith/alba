//! 线性光叠加。由亮度估计表面和遮挡，无需深度图。
use super::*;
/// 光源坐标以画幅归一化，方向指向光源，颜色为线性工作域辐照度。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Light {
    DirectionalSun {
        direction: [f32; 3],
        color: [f32; 3],
    },
    PointLight {
        position: [f32; 3],
        radius: f32,
        color: [f32; 3],
    },
    VolumetricSunbeam {
        origin: [f32; 2],
        decay: f32,
        steps: u8,
        color: [f32; 3],
    },
    RimLight {
        direction: [f32; 3],
        color: [f32; 3],
    },
}
/// 最多八盏光，法线斜率由 relief 控制。
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct VirtualLightRig {
    pub lights: Vec<Light>,
    pub relief: f32,
}
impl VirtualLightRig {
    pub(crate) fn apply(&self, i: &mut ImageF32) -> Result<()> {
        if self.lights.len() > 8 {
            return Err(err("每组最多八盏灯"));
        }
        let (w, h) = dims(i);
        let y = lumas(i);
        let base = crate::frequency::guided(&y, w, h, 1, 0.025);
        // 法线使用低通后的结构亮度，光束遮挡仍取原来的边缘保持亮度。
        let surface = blur(&base, w, h, 1.3);
        let trans: Vec<_> = base
            .par_iter()
            .map(|&a| smooth((a - 0.02) / 0.65))
            .collect();
        let aspect = w as f32 / h as f32;
        edit(i, |k, p| {
            let (u, v) = uv(k, w, h);
            let (dx, dy) = grad(&surface, k, w, h);
            let normal = vec3(-dx * self.relief, -dy * self.relief, 1.).normalize();
            let mut out = p;
            for light in &self.lights {
                match *light {
                    Light::DirectionalSun { direction, color } => {
                        out += p
                            * Vec3::from(color)
                            * normal
                                .dot(Vec3::from(direction).normalize_or_zero())
                                .max(0.)
                    }
                    Light::RimLight { direction, color } => {
                        let grazing = (1. - normal.z).powi(2);
                        out += Vec3::from(color)
                            * grazing
                            * normal
                                .dot(Vec3::from(direction).normalize_or_zero())
                                .max(0.);
                    }
                    Light::PointLight {
                        position: [x, y, z],
                        radius,
                        color,
                    } => {
                        let d = vec3((x - u) * aspect, y - v, z);
                        out += p * Vec3::from(color) * normal.dot(d.normalize_or_zero()).max(0.)
                            / (1. + d.length_squared() / radius.powi(2).max(1e-8));
                    }
                    Light::VolumetricSunbeam {
                        origin: [x, y],
                        decay,
                        steps,
                        color,
                    } => {
                        let n = steps.max(1) as usize;
                        let mut energy = 0.;
                        let mut throughput = 1.;
                        let atten = (-decay.max(0.) / n as f32).exp();
                        let mut xx = (k % w) as f32;
                        let mut yy = (k / w) as f32;
                        let sx = (x * (w - 1) as f32 - xx) / n as f32;
                        let sy = (y * (h - 1) as f32 - yy) / n as f32;
                        for _ in 0..n {
                            xx += sx;
                            yy += sy;
                            if xx < 0. || yy < 0. || xx > w as f32 - 1. || yy > h as f32 - 1. {
                                break;
                            }
                            let a = xx as usize;
                            let b = yy as usize;
                            let sample = |row: usize| {
                                let line = &trans[row * w..];
                                line[a] + (xx - a as f32) * (line[(a + 1).min(w - 1)] - line[a])
                            };
                            let top = sample(b);
                            let visibility =
                                top + (yy - b as f32) * (sample((b + 1).min(h - 1)) - top);
                            energy += visibility * throughput;
                            throughput *= atten * (1. - (1. - visibility) * 0.8 / n as f32);
                        }
                        out += Vec3::from(color) * (energy / n as f32)
                            / (1. + ((x - u) * aspect).powi(2) + (y - v).powi(2));
                    }
                }
            }
            let chroma = (p.max_element() - p.min_element()) / (p.max_element().abs() + 0.001);
            let neutral = 1. - smooth(chroma / 0.08);
            let skin = smooth((p.x - p.y) / 0.08)
                * smooth((p.y - p.z) / 0.06)
                * (1. - smooth((chroma - 0.6) / 0.3));
            let light = out - p;
            let intensity = light.dot(vec3(0.2627, 0.678, 0.0593));
            out.lerp(p + Vec3::splat(intensity), neutral.max(skin * 0.6))
        });
        Ok(())
    }
}
/// 暗通道与垂直透视混合，density 为光学厚度。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DepthFog {
    pub air: [f32; 3],
    pub density: f32,
    pub vertical: f32,
}
/// 双高斯半径以像素为单位，阈值为场景线性 Y。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Halation {
    pub threshold: f32,
    pub radii_px: [f32; 2],
    pub amount: f32,
}
/// 黑柔扩散，只散射高于阈值的能量。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProMistBloom {
    pub threshold: f32,
    pub sigma_px: f32,
    pub amount: f32,
}
/// 雾、乳剂红晕和柔光可分别启用。
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AtmosphereAndOptics {
    pub fog: Option<DepthFog>,
    pub halation: Option<Halation>,
    pub bloom: Option<ProMistBloom>,
}
impl AtmosphereAndOptics {
    pub(crate) fn apply(&self, i: &mut ImageF32) -> Result<()> {
        let (w, h) = dims(i);
        if let Some(f) = &self.fog {
            let dark: Vec<_> = i
                .data
                .par_chunks_exact(3)
                .map(|p| Vec3::from_slice(p).min_element())
                .collect();
            let min_pass = |a: &[f32], x: isize, y: isize| {
                (0..a.len())
                    .into_par_iter()
                    .map(|k| {
                        (-3isize..=3)
                            .map(|d| a[offset(k, w, h, d * x, d * y)])
                            .fold(f32::INFINITY, f32::min)
                    })
                    .collect::<Vec<_>>()
            };
            let depth = blur(&min_pass(&min_pass(&dark, 1, 0), 0, 1), w, h, 2.);
            edit(i, |k, p| {
                let v = uv(k, w, h).1;
                let d = (1. - f.vertical) * smooth(depth[k] / 0.6) + f.vertical * (1. - v);
                p.lerp(f.air.into(), 1. - (-f.density * d.max(0.)).exp())
            });
        }
        if let Some(a) = &self.halation {
            let mut bright = lumas(i);
            bright
                .par_iter_mut()
                .for_each(|p| *p = (*p - a.threshold).max(0.));
            let (near, far) = rayon::join(
                || blur(&bright, w, h, a.radii_px[0]),
                || blur(&bright, w, h, a.radii_px[1]),
            );
            edit(i, |k, p| {
                p + a.amount
                    * (vec3(0.65, 0.18, 0.025) * near[k] + vec3(0.35, 0.027, 0.004) * far[k])
            });
        }
        if let Some(a) = &self.bloom {
            let mut bright = lumas(i);
            bright
                .par_iter_mut()
                .for_each(|p| *p = (*p - a.threshold).max(0.));
            let soft = blur(&bright, w, h, a.sigma_px);
            edit(i, |k, p| {
                p + Vec3::splat(soft[k] * a.amount * smooth(lum(p) / 0.12))
            });
        }
        Ok(())
    }
}
