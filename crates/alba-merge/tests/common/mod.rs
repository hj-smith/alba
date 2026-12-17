//! 测试共用：确定性随机数、连续的程序化场景（可在任意亚像素位置求值）、PSNR。
#![allow(dead_code)]
use alba_model::{ColorDomain, ImageF32};

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.uniform()
    }
    /// Box-Muller 标准正态。
    pub fn gauss(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn hash(ix: i64, iy: i64, seed: u64) -> f32 {
    let mut r = Rng::new(
        (ix as u64).wrapping_mul(0x8DA6_B343) ^ (iy as u64).wrapping_mul(0xD816_3841) ^ seed,
    );
    r.uniform()
}

/// 平滑值噪声（连续，可亚像素求值）。
pub fn vnoise(x: f32, y: f32, scale: f32, seed: u64) -> f32 {
    let (fx, fy) = (x / scale, y / scale);
    let (ix, iy) = (fx.floor() as i64, fy.floor() as i64);
    let (tx, ty) = (fx - fx.floor(), fy - fy.floor());
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (s(tx), s(ty));
    let a = hash(ix, iy, seed);
    let b = hash(ix + 1, iy, seed);
    let c = hash(ix, iy + 1, seed);
    let d = hash(ix + 1, iy + 1, seed);
    (a * (1.0 - sx) + b * sx) * (1.0 - sy) + (c * (1.0 - sx) + d * sx) * sy
}

/// 多尺度纹理，均值约 0.5。
pub fn fbm(x: f32, y: f32, seed: u64) -> f32 {
    0.40 * vnoise(x, y, 40.0, seed)
        + 0.30 * vnoise(x, y, 16.0, seed + 1)
        + 0.20 * vnoise(x, y, 7.0, seed + 2)
        + 0.10 * vnoise(x, y, 3.5, seed + 3)
}

#[derive(Clone)]
pub struct Blocks(pub Vec<(f32, f32, f32, f32, [f32; 3])>);

impl Blocks {
    /// 随机彩色方块（给角点检测提供清晰拐角）。
    pub fn random(n: usize, w: f32, h: f32, seed: u64) -> Self {
        let mut r = Rng::new(seed);
        Blocks(
            (0..n)
                .map(|_| {
                    let (bw, bh) = (r.range(5.0, 22.0), r.range(5.0, 22.0));
                    let (x, y) = (r.range(0.0, w - bw), r.range(0.0, h - bh));
                    (
                        x,
                        y,
                        bw,
                        bh,
                        [r.range(0.35, 1.9), r.range(0.35, 1.9), r.range(0.35, 1.9)],
                    )
                })
                .collect(),
        )
    }
    pub fn tint(&self, x: f32, y: f32) -> [f32; 3] {
        let mut t = [1.0f32; 3];
        for &(bx, by, bw, bh, c) in &self.0 {
            if x >= bx && x < bx + bw && y >= by && y < by + bh {
                for k in 0..3 {
                    t[k] *= c[k];
                }
            }
        }
        t
    }
}

/// 2×2 超采样渲染 `f(x, y)`（像素中心为整数坐标）。
pub fn render(w: u32, h: u32, f: impl Fn(f32, f32) -> [f32; 3] + Sync) -> ImageF32 {
    let mut img = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (ox, oy) in [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)] {
                let v = f(x as f32 + ox, y as f32 + oy);
                for c in 0..3 {
                    acc[c] += 0.25 * v[c];
                }
            }
            img.set_pixel(x, y, acc);
        }
    }
    img
}

pub fn luma(p: [f32; 3]) -> f32 {
    0.2627 * p[0] + 0.6780 * p[1] + 0.0593 * p[2]
}

/// 在矩形区域内的 PSNR（峰值 1.0）。
pub fn psnr(a: &ImageF32, b: &ImageF32, x0: u32, y0: u32, x1: u32, y1: u32) -> f64 {
    let mut se = 0.0f64;
    let mut n = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let (p, q) = (a.pixel(x, y), b.pixel(x, y));
            for c in 0..3 {
                se += ((p[c] - q[c]) as f64).powi(2);
                n += 1;
            }
        }
    }
    10.0 * (1.0 / (se / n as f64)).log10()
}

pub fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}
