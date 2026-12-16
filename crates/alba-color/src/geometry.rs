//! Adobe DNG 1.6 第七章。OpcodeList3 内部字节序恒为大端。
use alba_model::{AlbaError, Result};
use glam::{Vec2, Vec3, vec2};
use rayon::prelude::*;
/// 一组公共系数或每平面一组，中心相对首末像素。
#[derive(Clone, Debug)]
pub struct WarpRectilinear {
    pub center: Vec2,
    pub coefficients: Vec<[f32; 6]>,
}
impl WarpRectilinear {
    /// 输出像素坐标 → 畸变原图坐标。extent 为 (宽−1, 高−1)。
    pub fn source(&self, p: Vec2, extent: Vec2, c: usize) -> Vec2 {
        let center = self.center * extent;
        let m = center.max(extent - center).length().max(f32::EPSILON);
        let d = (p - center) / m;
        let r = d.length_squared();
        let [a, b, k, l, t, u] = self.coefficients[c.min(self.coefficients.len() - 1)];
        let radial = a + r * (b + r * (k + l * r));
        let tang = 2. * d.x * d.y * vec2(t, u) + (Vec2::splat(r) + 2. * d * d) * vec2(u, t);
        center + m * (radial * d + tang)
    }
}
/// DNG 区域、平面、采样间距以及行优先交错增益表。
#[derive(Clone, Debug)]
pub struct GainMap {
    pub area: [u32; 4],
    pub plane: u32,
    pub planes: u32,
    pub pitch: [u32; 2],
    pub width: usize,
    pub height: usize,
    pub spacing: Vec2,
    pub origin: Vec2,
    pub channels: usize,
    pub gains: Vec<f32>,
}
impl GainMap {
    /// 像素中心采样，图外复制最近的增益。
    pub fn gain(&self, p: Vec2, size: Vec2, c: u32) -> f32 {
        let [top, left, bottom, right] = self.area;
        let x = p.x.round() as u32;
        let y = p.y.round() as u32;
        if !(top..bottom).contains(&y)
            || !(left..right).contains(&x)
            || c < self.plane
            || c - self.plane >= self.planes
            || !(y - top).is_multiple_of(self.pitch[0])
            || !(x - left).is_multiple_of(self.pitch[1])
        {
            return 1.;
        }
        let q = (((p + 0.5) / size - self.origin) / self.spacing).clamp(
            Vec2::ZERO,
            vec2((self.width - 1) as f32, (self.height - 1) as f32),
        );
        let a = q.floor();
        let t = q - a;
        let x = a.x as usize;
        let y = a.y as usize;
        let at = |x: usize, y: usize| {
            self.gains[(y * self.width + x) * self.channels
                + ((c - self.plane) as usize).min(self.channels - 1)]
        };
        let row = |j| at(x, j) * (1. - t.x) + at((x + 1).min(self.width - 1), j) * t.x;
        row(y) * (1. - t.y) + row((y + 1).min(self.height - 1)) * t.y
    }
}
/// 所支持的 OpcodeList3 操作。
#[derive(Debug)]
pub enum Opcode {
    Warp(WarpRectilinear),
    Gain(GainMap),
}
struct Reader<'a>(&'a [u8]);
fn invalid() -> AlbaError {
    AlbaError::Decode("DNG OpcodeList3 长度或参数错误".into())
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n).ok_or_else(invalid)?;
        self.0 = b;
        Ok(a)
    }
    fn u(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(
            self.take(4)?.try_into().expect("四字节"),
        ))
    }
    fn d(&mut self) -> Result<f32> {
        Ok(f64::from_be_bytes(self.take(8)?.try_into().expect("八字节")) as f32)
    }
}
/// 解析标签 51022 的原始载荷，跳过未知可选项。
pub fn parse(bytes: &[u8]) -> Result<Vec<Opcode>> {
    let mut all = Reader(bytes);
    let mut ops = vec![];
    for _ in 0..all.u()? {
        let id = all.u()?;
        let _version = all.u()?;
        let flags = all.u()?;
        let length = all.u()?;
        let mut r = Reader(all.take(length as usize)?);
        match id {
            1 => {
                let n = r.u()?;
                if n == 0 || n == 2 {
                    return Err(invalid());
                }
                let mut coefficients = vec![];
                for _ in 0..n {
                    coefficients.push([r.d()?, r.d()?, r.d()?, r.d()?, r.d()?, r.d()?]);
                }
                ops.push(Opcode::Warp(WarpRectilinear {
                    center: vec2(r.d()?, r.d()?),
                    coefficients,
                }))
            }
            9 => {
                let area = [r.u()?, r.u()?, r.u()?, r.u()?];
                let plane = r.u()?;
                let planes = r.u()?;
                let pitch = [r.u()?, r.u()?];
                let height = r.u()? as usize;
                let width = r.u()? as usize;
                let sy = r.d()?;
                let sx = r.d()?;
                let oy = r.d()?;
                let ox = r.d()?;
                let channels = r.u()? as usize;
                let n = width
                    .checked_mul(height)
                    .and_then(|a| a.checked_mul(channels))
                    .ok_or_else(invalid)?;
                if n == 0 || pitch.contains(&0) || n != r.0.len() / 4 || sx <= 0. || sy <= 0. {
                    return Err(invalid());
                }
                let gains = (0..n)
                    .map(|_| r.u().map(f32::from_bits))
                    .collect::<Result<_>>()?;
                ops.push(Opcode::Gain(GainMap {
                    area,
                    plane,
                    planes,
                    pitch,
                    width,
                    height,
                    spacing: vec2(sx, sy),
                    origin: vec2(ox, oy),
                    channels,
                    gains,
                }))
            }
            _ if flags & 1 != 0 => continue,
            _ => return Err(AlbaError::Unsupported(format!("DNG opcode {id}"))),
        }
        if !r.0.is_empty() {
            return Err(invalid());
        }
    }
    Ok(ops)
}
/// 按相反顺序累计逆映射，只读取一次双线性邻域。源端 GainMap 对四个采样点分别作用。
pub fn resample(input: &[Vec3], w: usize, h: usize, ops: &[Opcode]) -> Vec<Vec3> {
    let size = vec2(w as f32, h as f32);
    let extent = size - 1.;
    let split = ops
        .iter()
        .position(|op| matches!(op, Opcode::Warp(_)))
        .unwrap_or(ops.len());
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let mut rgb = Vec3::ZERO;
            for c in 0..3 {
                let mut p = vec2((i % w) as f32, (i / w) as f32);
                let mut gain = 1.;
                for op in ops[split..].iter().rev() {
                    match op {
                        Opcode::Warp(k) => p = k.source(p, extent, c),
                        Opcode::Gain(g) => gain *= g.gain(p, size, c as u32),
                    }
                }
                let p = p.clamp(Vec2::ZERO, extent);
                let a = p.floor();
                let t = p - a;
                let at = |x: usize, y: usize| {
                    let mut value = input[y * w + x][c];
                    for op in &ops[..split] {
                        if let Opcode::Gain(g) = op {
                            value *= g.gain(vec2(x as f32, y as f32), size, c as u32)
                        }
                    }
                    value
                };
                let x = a.x as usize;
                let y = a.y as usize;
                let row = |j| at(x, j) * (1. - t.x) + at((x + 1).min(w - 1), j) * t.x;
                rgb[c] = gain * (row(y) * (1. - t.y) + row((y + 1).min(h - 1)) * t.y)
            }
            rgb
        })
        .collect()
}
