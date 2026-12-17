//! .cube 文件按 R 最快、B 最慢排列。插值不裁切输出。
use crate::matrix;
use alba_model::{AlbaError, ColorDomain, Result};
use glam::{Mat3, Vec3, vec3};
/// 线性光到 sRGB 编码。
pub fn encode_srgb(x: f32) -> f32 {
    if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1. / 2.4) - 0.055
    }
}
/// sRGB 解码。
pub fn decode_srgb(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}
/// 3D 外观表。未标色域的外观预设按 sRGB 处理。
#[derive(Debug)]
pub struct Cube {
    pub size: usize,
    pub min: Vec3,
    pub max: Vec3,
    pub domain: ColorDomain,
    pub gamma24: bool,
    pub values: Vec<Vec3>,
}
impl Cube {
    /// 单位表。
    pub fn identity(size: usize) -> Self {
        let values = (0..size.pow(3))
            .map(|i| {
                vec3(
                    (i % size) as f32,
                    (i / size % size) as f32,
                    (i / size / size) as f32,
                ) / (size - 1) as f32
            })
            .collect();
        Self {
            size,
            min: Vec3::ZERO,
            max: Vec3::ONE,
            domain: ColorDomain::Srgb,
            gamma24: false,
            values,
        }
    }
    /// 解析 IRIDAS DOMAIN_MIN/MAX 与 Resolve LUT_3D_INPUT_RANGE。
    pub fn parse(data: &str) -> Result<Self> {
        let mut out = Self {
            size: 0,
            min: Vec3::ZERO,
            max: Vec3::ONE,
            domain: ColorDomain::Srgb,
            gamma24: false,
            values: vec![],
        };
        for (i, line) in data.trim_start_matches('\u{feff}').lines().enumerate() {
            let err = || AlbaError::Decode(format!(".cube 第 {} 行：{line}", i + 1));
            let (body, comment) = line.split_once('#').unwrap_or((line, ""));
            let tag = comment
                .to_ascii_lowercase()
                .replace([' ', '.', '_', '-'], "");
            if tag.contains("adobergb") {
                out.domain = ColorDomain::AdobeRgb
            } else if tag.contains("rec709") || tag.contains("bt709") {
                out.domain = ColorDomain::Rec709;
                out.gamma24 = tag.contains("gamma24")
            } else if tag.contains("srgb") {
                out.domain = ColorDomain::Srgb
            }
            let mut words = body.split_whitespace();
            let Some(first) = words.next() else { continue };
            let number = |t: Option<&str>| {
                t.and_then(|s| s.parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .ok_or_else(err)
            };
            match first {
                "TITLE" => continue,
                "LUT_3D_SIZE" => {
                    out.size = words.next().and_then(|s| s.parse().ok()).ok_or_else(err)?
                }
                "LUT_3D_INPUT_RANGE" => {
                    out.min = Vec3::splat(number(words.next())?);
                    out.max = Vec3::splat(number(words.next())?)
                }
                "DOMAIN_MIN" | "DOMAIN_MAX" => {
                    let v = vec3(
                        number(words.next())?,
                        number(words.next())?,
                        number(words.next())?,
                    );
                    if first == "DOMAIN_MIN" {
                        out.min = v
                    } else {
                        out.max = v
                    }
                }
                _ => out.values.push(vec3(
                    number(Some(first))?,
                    number(words.next())?,
                    number(words.next())?,
                )),
            }
        }
        if out.size < 2
            || out.size.checked_pow(3) != Some(out.values.len())
            || !out.min.cmplt(out.max).all()
        {
            return Err(AlbaError::Decode(format!(
                "LUT 边长 {}，实际节点 {}，域 {:?} 到 {:?}",
                out.size,
                out.values.len(),
                out.min,
                out.max
            )));
        }
        Ok(out)
    }
    fn cell(&self, v: Vec3) -> (usize, Vec3) {
        let p = ((v - self.min) / (self.max - self.min)).clamp(Vec3::ZERO, Vec3::ONE)
            * (self.size - 1) as f32;
        let a = p.floor().min(Vec3::splat((self.size - 2) as f32));
        (
            a.x as usize + self.size * (a.y as usize + self.size * a.z as usize),
            p - a,
        )
    }
    /// 四面体插值，沿小立方体主对角线划分六个单形。
    pub fn sample(&self, v: Vec3) -> Vec3 {
        let (base, f) = self.cell(v);
        let n = self.size;
        let mut order = [(f.x, 1), (f.y, n), (f.z, n * n)];
        order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut prev = self.values[base];
        let mut result = prev;
        let mut i = base;
        for (t, stride) in order {
            i += stride;
            let next = self.values[i];
            result += t * (next - prev);
            prev = next
        }
        result
    }
    /// 三线性参照。
    pub fn trilinear(&self, v: Vec3) -> Vec3 {
        let (i, f) = self.cell(v);
        let n = self.size;
        let row = |j: usize| self.values[j].lerp(self.values[j + 1], f.x);
        let plane = |j| row(j).lerp(row(j + n), f.y);
        plane(i).lerp(plane(i + n * n), f.z)
    }
    /// 烘焙外观前使用的线性基色矩阵。
    pub fn gamut(&self) -> Mat3 {
        match self.domain {
            ColorDomain::AdobeRgb => matrix::adobe(),
            ColorDomain::LinearRec2020 => Mat3::IDENTITY,
            _ => matrix::srgb(),
        }
    }
    /// 以工作域线性 RGB 混入预设残差。强度取 0…1，保留表域外原始颜色。
    pub fn apply(&self, v: Vec3, strength: f32) -> Vec3 {
        if strength <= 0. {
            return v;
        }
        let m = self.gamut();
        let input = (m * v).clamp(Vec3::ZERO, Vec3::ONE);
        let encoded = input.map(|x| match self.domain {
            ColorDomain::AdobeRgb => x.powf(1. / 2.1992188),
            ColorDomain::Rec709 if self.gamma24 => x.powf(1. / 2.4),
            ColorDomain::Rec709 => {
                if x < 0.018 {
                    4.5 * x
                } else {
                    1.099 * x.powf(0.45) - 0.099
                }
            }
            ColorDomain::LinearRec2020 => x,
            _ => encode_srgb(x),
        });
        let mapped = self.sample(encoded).map(|x| match self.domain {
            ColorDomain::AdobeRgb => x.max(0.).powf(2.1992188),
            ColorDomain::Rec709 if self.gamma24 => x.max(0.).powf(2.4),
            ColorDomain::Rec709 => {
                if x < 0.081 {
                    x / 4.5
                } else {
                    ((x + 0.099) / 1.099).powf(1. / 0.45)
                }
            }
            ColorDomain::LinearRec2020 => x,
            _ => decode_srgb(x),
        });
        v + m.inverse() * (mapped - input) * strength.min(1.)
    }
}

/// 与画布 buildProceduralLut3D 同序、同一 RGBA8 量化的 17³ sRGB 内置表。
/// none 表示关闭 LUT，未知 ID 交由外部资源解析器处理。
pub fn builtin_lut(id: &str) -> Option<Cube> {
    use std::f64::consts::PI;
    if !matches!(
        id,
        "kodak-2383" | "classic-chrome" | "alpine-dawn" | "velvia-deep" | "leica-mono"
    ) {
        return None;
    }
    let mut table = Cube::identity(17);
    for node in &mut table.values {
        let [r, g, b] = node.to_array().map(f64::from);
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let mapped = match id {
            "kodak-2383" => {
                let film = |x: f64| x + 0.07 * (x * PI * 2. - PI).sin();
                [
                    film(r) * 1.04 + 0.02 * y,
                    film(g) + 0.005,
                    film(b) * 0.93 + 0.045 * (1. - y),
                ]
            }
            "classic-chrome" => [
                y + (r - y) * 0.78 + 0.015 * y,
                y + (g - y) * 0.78 + 0.012 * (1. - y),
                y + (b - y) * 0.78 * 0.95 + 0.02 * (1. - y),
            ]
            .map(|x| (x.clamp(0., 1.) - 0.5) * 1.12 + 0.5),
            "alpine-dawn" => [
                r + 0.06 * y.powf(1.4),
                g + 0.025 * y.powf(1.2) + 0.012 * (1. - y),
                b - 0.02 * y + 0.055 * (1. - y).powf(1.5),
            ],
            "velvia-deep" => [y + (r - y) * 1.24, y + (g - y) * 1.22, y + (b - y) * 1.28],
            "leica-mono" => {
                let mono = (0.28 * r + 0.58 * g + 0.14 * b).clamp(0., 1.);
                let tone = ((mono - 0.5) * 1.26 + 0.5).clamp(0., 1.);
                [tone, tone, tone * 1.01]
            }
            _ => unreachable!(),
        };
        *node = Vec3::from_array(mapped.map(|x| (x.clamp(0., 1.) * 255.).round() as f32 / 255.));
    }
    Some(table)
}

#[test]
fn builtin_lut_canvas_bytes() {
    // 对 syntheticAssets.ts 实际生成的每个 RGB8 节点按 R 最快顺序计算 FNV-1a。
    for (id, expected) in [
        ("kodak-2383", 3823227503),
        ("classic-chrome", 1222883771),
        ("alpine-dawn", 54856879),
        ("velvia-deep", 2026639887),
        ("leica-mono", 2716455398),
    ] {
        let cube = builtin_lut(id).unwrap();
        assert_eq!(cube.size, 17);
        let hash = cube
            .values
            .iter()
            .flat_map(|v| v.to_array())
            .fold(2166136261u32, |a, x| {
                (a ^ (x * 255.).round() as u32).wrapping_mul(16777619)
            });
        assert_eq!(hash, expected, "{id}");
    }
    assert!(builtin_lut("unknown").is_none());
    assert!(builtin_lut("none").is_none());
}
