//! OkLab 上的颜色变形、空间调色和高斯最优传输。
use super::*;
use alba_color::lut::Cube;
use glam::{DMat3, DVec3};

/// OkLab 目标和影响半径。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Anchor {
    pub src_lab: [f32; 3],
    pub dst_lab: [f32; 3],
    pub sigma: f32,
}
/// 平滑项为核矩阵对角正则。
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RbfColorWarp {
    pub anchors: Vec<Anchor>,
    pub smoothing: f32,
}
/// 33³ 位移表。scale 小于一表示为避免折叠压缩了位移。
pub struct BakedWarp {
    lut: Cube,
    pub scale: f32,
}
impl BakedWarp {
    /// 四面体插值，超域只夹取位移查询坐标。
    pub fn map(&self, lab: Vec3) -> Vec3 {
        lab + self.lut.sample(lab) * self.scale
    }
}
impl RbfColorWarp {
    /// 在烘焙后的基函数上配点，避免锚点偏离格点带来的插值误差。
    pub fn bake(&self) -> Result<BakedWarp> {
        let mut lut = Cube::identity(33);
        lut.min = vec3(0., -0.5, -0.5);
        lut.max = vec3(1.25, 0.5, 0.5);
        let n = self.anchors.len();
        let mut b = Vec::with_capacity(n);
        for a in &self.anchors {
            let s = Vec3::from(a.src_lab);
            if a.sigma <= 0.
                || !a.sigma.is_finite()
                || !s.is_finite()
                || !Vec3::from(a.dst_lab).is_finite()
            {
                return Err(err("RBF 半径须为正，锚点须有限"));
            }
            lut.min = lut.min.min(s);
            lut.max = lut.max.max(s);
            b.push((Vec3::from(a.dst_lab) - s).as_dvec3());
        }
        let step = (lut.max - lut.min) / 32.;
        let grid: Vec<_> = lut
            .values
            .iter()
            .map(|p| lut.min + *p * (lut.max - lut.min))
            .collect();
        let mut m = vec![vec![0.; n]; n];
        let kernel = |a: &Anchor, p: Vec3| {
            (-0.5 * p.distance_squared(a.src_lab.into()) / a.sigma.powi(2)).exp()
        };
        for (j, a) in self.anchors.iter().enumerate() {
            for (v, p) in lut.values.iter_mut().zip(&grid) {
                v.x = kernel(a, *p)
            }
            for (i, q) in self.anchors.iter().enumerate() {
                m[i][j] = lut.sample(q.src_lab.into()).x as f64;
            }
            m[j][j] += self.smoothing.max(1e-9) as f64;
        }
        // 变带宽核非对称，列主元消去，同时求三个右端。
        for j in 0..n {
            let k = (j..n)
                .max_by(|&x, &y| m[x][j].abs().total_cmp(&m[y][j].abs()))
                .expect("主元列非空");
            m.swap(k, j);
            b.swap(k, j);
            let pivot = m[j][j];
            if pivot.abs() < 1e-13 {
                return Err(err("RBF 锚点退化"));
            }
            let row = &mut m[j];
            row[j..].iter_mut().for_each(|x| *x /= pivot);
            b[j] /= pivot;
            let bj = b[j];
            let row = row.clone();
            for (i, r) in m.iter_mut().enumerate() {
                if i != j {
                    let a = r[j];
                    for (t, v) in r[j..].iter_mut().zip(&row[j..]) {
                        *t -= a * v
                    }
                    b[i] -= bj * a;
                }
            }
        }
        lut.values.par_iter_mut().zip(grid).for_each(|(v, p)| {
            *v = self
                .anchors
                .iter()
                .zip(&b)
                .map(|(a, c)| *c * kernel(a, p) as f64)
                .sum::<DVec3>()
                .as_vec3()
        });
        // 每个单形的偏导都是轴向边差。Frobenius 上界小于 1 保证 I+位移不折叠。
        let mut bound = 0.;
        for (axis, stride) in [1, 33, 1089].into_iter().enumerate() {
            let max = (0..lut.values.len())
                .filter(|i| i / stride % 33 != 32)
                .map(|i| lut.values[i].distance_squared(lut.values[i + stride]))
                .fold(0., f32::max);
            bound += max / step[axis].powi(2);
        }
        Ok(BakedWarp {
            lut,
            scale: (0.98 / bound.sqrt()).min(1.),
        })
    }
    /// 同一组锚点只烘焙一次：批量里多张图共用同一配方时直接复用 33³ 表（进程内保留最近 16 组）。
    pub fn bake_cached(&self) -> Result<std::sync::Arc<BakedWarp>> {
        use std::sync::{Arc, Mutex, OnceLock};
        type Cache = Mutex<Vec<(Vec<u32>, Arc<BakedWarp>)>>;
        static CACHE: OnceLock<Cache> = OnceLock::new();
        let key: Vec<u32> = std::iter::once(self.smoothing)
            .chain(
                self.anchors
                    .iter()
                    .flat_map(|a| a.src_lab.into_iter().chain(a.dst_lab).chain([a.sigma])),
            )
            .map(f32::to_bits)
            .collect();
        let cache = CACHE.get_or_init(Default::default);
        if let Some((_, hit)) = cache
            .lock()
            .expect("RBF 缓存")
            .iter()
            .find(|(k, _)| *k == key)
        {
            return Ok(hit.clone());
        }
        let baked = Arc::new(self.bake()?);
        let mut c = cache.lock().expect("RBF 缓存");
        if c.len() >= 16 {
            c.remove(0);
        }
        c.push((key, baked.clone()));
        Ok(baked)
    }
    pub(crate) fn apply(&self, i: &mut ImageF32) -> Result<()> {
        if !self.anchors.is_empty() {
            let lut = self.bake_cached()?;
            edit(i, |_, p| from_lab(lut.map(to_lab(p))))
        }
        Ok(())
    }
}
/// 空间坐标归一化，二次曲面系数为常数、x、y、xx、xy、yy。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum FieldShape {
    Linear([f32; 3]),
    Radial { center: [f32; 2], radius: f32 },
    Quadratic([f32; 6]),
    LumaBand { center: f32, width: f32 },
}
/// 场的四个分量，色温为 OkLab b 偏移，色相为弧度，饱和度和反差为相对增量。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FieldStop {
    pub shape: FieldShape,
    pub temperature: f32,
    pub hue: f32,
    pub saturation: f32,
    pub contrast: f32,
}
/// 光色场，重叠分量累加后只变换一次。
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SpatialColorField {
    pub stops: Vec<FieldStop>,
}
impl SpatialColorField {
    pub(crate) fn apply(&self, i: &mut ImageF32) -> Result<()> {
        let (w, h) = dims(i);
        edit(i, |k, p| {
            let (x, y) = uv(k, w, h);
            let l = to_lab(p);
            let (mut t, mut hue, mut s, mut c) = (0., 0., 1., 1.);
            for stop in &self.stops {
                let a = smooth(match stop.shape {
                    FieldShape::Linear([a, b, d]) => a * x + b * y + d,
                    FieldShape::Radial {
                        center: [a, b],
                        radius,
                    } => 1. - (x - a).hypot(y - b) / radius.max(1e-6),
                    FieldShape::Quadratic([a, b, c, d, e, f]) => {
                        a + b * x + c * y + d * x * x + e * x * y + f * y * y
                    }
                    FieldShape::LumaBand { center, width } => {
                        1. - (l.x - center).abs() / width.max(1e-6)
                    }
                });
                t += a * stop.temperature;
                hue += a * stop.hue;
                s += a * stop.saturation;
                c += a * stop.contrast;
            }
            let (sn, cs) = hue.sin_cos();
            from_lab(vec3(
                0.5 + (l.x - 0.5) * c,
                (l.y * cs - l.z * sn) * s,
                (l.z * cs + l.y * sn) * s + t,
            ))
        });
        Ok(())
    }
}

/// OkLab 均值和对称协方差，矩阵按行。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColorStats {
    pub mean: [f64; 3],
    pub covariance: [[f64; 3]; 3],
}
/// 色板等权。参考图通过 from_reference 采样为色板。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ColorTarget {
    Palette(Vec<[f32; 3]>),
    Gaussian(ColorStats),
}
/// 先做二次代价最优高斯传输，再沿球面方向做经验分位传输。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OptimalTransportTransfer {
    pub target: ColorTarget,
    pub strength: f32,
    pub preserve_luma: bool,
    pub slices: u16,
}

fn samples(i: &ImageF32) -> Vec<Vec3> {
    let n = i.data.len() / 3;
    let m = n.min(32768);
    (0..m)
        .map(|k| to_lab(px(i, ((2 * k + 1) * n) / (2 * m))))
        .collect()
}
impl ColorStats {
    /// 计算总体矩，不对超白或有符号色度截断。
    pub fn measure(lab: &[Vec3]) -> Result<Self> {
        if lab.is_empty() {
            return Err(err("目标色板为空"));
        }
        let mean = lab.iter().map(|p| p.as_dvec3()).sum::<DVec3>() / lab.len() as f64;
        let mut cov = DMat3::ZERO;
        for p in lab {
            let d = p.as_dvec3() - mean;
            cov += DMat3::from_cols(d * d.x, d * d.y, d * d.z)
        }
        Ok(Self {
            mean: mean.to_array(),
            covariance: (cov * (1. / lab.len() as f64)).to_cols_array_2d(),
        })
    }
    fn matrix(&self) -> DMat3 {
        DMat3::from_cols_array_2d(&self.covariance) + DMat3::IDENTITY * 1e-9
    }
}
fn chol(a: DMat3) -> Result<DMat3> {
    let x = a.x_axis / a.x_axis.x.sqrt();
    let mut y = a.y_axis - x * x.y;
    y.x = 0.;
    y /= y.y.sqrt();
    let z = DVec3::Z * (a.z_axis.z - x.z * x.z - y.z * y.z).sqrt();
    let l = DMat3::from_cols(x, y, z);
    if !l.is_finite() || l.determinant() <= 0. {
        return Err(err("协方差矩阵须半正定"));
    }
    Ok(l)
}
// 正交 Jacobi 旋转分解对称正定矩阵，直接开特征根。
fn sqrt_spd(mut a: DMat3) -> DMat3 {
    let mut v = DMat3::IDENTITY;
    for _ in 0..12 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let b = a.col(p)[q];
            if b.abs() < 1e-24 {
                continue;
            }
            let angle = 0.5 * (2. * b).atan2(a.col(p)[p] - a.col(q)[q]);
            let (s, c) = angle.sin_cos();
            let mut j = DMat3::IDENTITY;
            j.col_mut(p)[p] = c;
            j.col_mut(q)[q] = c;
            j.col_mut(p)[q] = s;
            j.col_mut(q)[p] = -s;
            a = j.transpose() * a * j;
            v *= j;
        }
    }
    let d = DVec3::new(a.x_axis.x, a.y_axis.y, a.z_axis.z)
        .max(DVec3::ZERO)
        .map(f64::sqrt);
    v * DMat3::from_diagonal(d) * v.transpose()
}
struct Slice {
    axis: Vec3,
    knots: Vec<(f32, f32)>,
}
impl Slice {
    fn fit(src: &[Vec3], dst: &[Vec3], axis: Vec3) -> Self {
        let project = |v: &[Vec3]| {
            let mut x: Vec<_> = v.iter().map(|p| p.dot(axis)).collect();
            x.sort_unstable_by(f32::total_cmp);
            x
        };
        let a = project(src);
        let b = project(dst);
        let mut knots = Vec::new();
        let mut k = 0;
        while k < a.len() {
            let mut j = k + 1;
            while j < a.len() && a[j] == a[k] {
                j += 1
            }
            let q = (((k + j) as f32 * 0.5 / a.len() as f32) * b.len() as f32 - 0.5).max(0.);
            let t = q as usize;
            let y = b[t] + q.fract() * (b[(t + 1).min(b.len() - 1)] - b[t]);
            knots.push((a[k], y));
            k = j;
        }
        Self { axis, knots }
    }
    fn map(&self, p: Vec3) -> Vec3 {
        let x = self.axis.dot(p);
        let k = self.knots.partition_point(|v| v.0 < x);
        let y = if k == 0 {
            self.knots[0].1
        } else if k == self.knots.len() {
            self.knots[k - 1].1
        } else {
            let (a, b) = self.knots[k - 1];
            let (c, d) = self.knots[k];
            b + (d - b) * ((x - a) / (c - a))
        };
        p + self.axis * (y - x)
    }
}
impl OptimalTransportTransfer {
    /// 参考图直接提取工作域色板，保留经验分布。
    pub fn from_reference(i: &ImageF32) -> Result<Self> {
        check(i)?;
        Ok(Self {
            target: ColorTarget::Palette(samples(i).into_iter().map(|p| p.to_array()).collect()),
            strength: 1.,
            preserve_luma: false,
            slices: 6,
        })
    }
    pub(crate) fn apply(&self, i: &mut ImageF32) -> Result<()> {
        if self.strength == 0. {
            return Ok(());
        }
        let mut src = samples(i);
        let a = ColorStats::measure(&src)?;
        let (b, dst) = match &self.target {
            ColorTarget::Gaussian(g) => (g.clone(), Vec::new()),
            ColorTarget::Palette(p) => {
                let v: Vec<_> = p.iter().copied().map(Vec3::from).collect();
                (ColorStats::measure(&v)?, v)
            }
        };
        let l = chol(a.matrix())?;
        let inv = l.inverse();
        chol(b.matrix())?;
        // A=L⁻ᵀ (Lᵀ C_target L)¹ᐟ² L⁻¹ 满足 A C_source Aᵀ=C_target 且对称正定。
        let mat = (inv.transpose() * sqrt_spd(l.transpose() * b.matrix() * l) * inv).as_mat3();
        let center = DVec3::from(a.mean).as_vec3();
        let target = DVec3::from(b.mean).as_vec3();
        let affine = |p: Vec3| mat * (p - center) + target;
        let mut slices = Vec::new();
        if !dst.is_empty() && self.slices > 0 {
            for p in &mut src {
                *p = affine(*p)
            }
            for j in 0..self.slices {
                let z = 1. - (2. * j as f32 + 1.) / self.slices as f32;
                let r = (1. - z * z).sqrt();
                let (s, c) = (2.3999631 * j as f32).sin_cos();
                let slice = Slice::fit(&src, &dst, vec3(r * c, r * s, z));
                for p in &mut src {
                    *p = slice.map(*p)
                }
                slices.push(slice);
            }
        }
        edit(i, |_, p| {
            let lab = to_lab(p);
            let mut q = affine(lab);
            for s in &slices {
                q = s.map(q)
            }
            if self.preserve_luma {
                q.x = lab.x
            }
            from_lab(lab.lerp(q, self.strength.clamp(0., 1.)))
        });
        Ok(())
    }
}
