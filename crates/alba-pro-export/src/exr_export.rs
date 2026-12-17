//! OpenEXR 场景线性导出（纯 Rust `exr` crate）：16 位半浮点 / 32 位浮点，
//! 原样保留 >1.0 的高光与负值（不做任何截断或色调映射），支持 ZIP / PIZ / RLE 等无损压缩与 PXR24。
//!
//! Alba 工作域是线性 Rec.2020；可在导出时换算到 Rec.709、ACEScg（AP1）或 ACES2065-1（AP0）原色
//! （白点不同时用 Bradford 色适应），并把对应 `chromaticities` 属性写进文件头，合成软件据此自动识别色彩空间。
use crate::{check_size, write_bytes, write_bytes_atomic};
use alba_model::{AlbaError, ColorDomain, ImageF32, Result};
use exr::meta::attribute::Chromaticities;
use exr::prelude::{
    Blocks, Encoding, Image, IntoSample, Layer, LayerAttributes, LineOrder, ReadChannels,
    ReadLayers, SpecificChannels, Vec2, WritableImage, f16,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::Cursor;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ExrPrecision {
    /// 16 位半浮点（VFX 素材的行业惯例，±65504，约 3 位有效数字）。
    #[default]
    Half,
    /// 32 位浮点（数据 / 中间结果，完全无损）。
    Float,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ExrCompression {
    None,
    Rle,
    /// ZIP，16 行一块（通用首选）。
    #[default]
    Zip,
    /// ZIP，单行一块（逐行读取快）。
    ZipScanline,
    /// 小波 + Huffman（带颗粒的照片素材压得最好）。
    Piz,
    /// 32 位浮点舍入到 24 位后 ZIP（有损，仅影响 Float；Half 无损）。
    Pxr24,
}

impl ExrCompression {
    fn to_exr(self) -> exr::prelude::Compression {
        use exr::prelude::Compression as C;
        match self {
            Self::None => C::Uncompressed,
            Self::Rle => C::RLE,
            Self::Zip => C::ZIP16,
            Self::ZipScanline => C::ZIP1,
            Self::Piz => C::PIZ,
            Self::Pxr24 => C::PXR24,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ExrPrimaries {
    /// 线性 Rec.2020（Alba 工作域，不换算）。
    #[default]
    Rec2020,
    /// 线性 Rec.709 / sRGB 原色。
    Rec709,
    /// ACEScg（AP1，ACES 白点）。
    AcesCg,
    /// ACES2065-1（AP0，存档交换）。
    Aces2065,
}

/// 原色与白点的 CIE xy。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Chroma {
    pub r: (f64, f64),
    pub g: (f64, f64),
    pub b: (f64, f64),
    pub w: (f64, f64),
}

pub const REC2020: Chroma = Chroma {
    r: (0.708, 0.292),
    g: (0.170, 0.797),
    b: (0.131, 0.046),
    w: (0.3127, 0.3290),
};
pub const REC709: Chroma = Chroma {
    r: (0.64, 0.33),
    g: (0.30, 0.60),
    b: (0.15, 0.06),
    w: (0.3127, 0.3290),
};
pub const ACES_AP1: Chroma = Chroma {
    r: (0.713, 0.293),
    g: (0.165, 0.830),
    b: (0.128, 0.044),
    w: (0.32168, 0.33767),
};
pub const ACES_AP0: Chroma = Chroma {
    r: (0.7347, 0.2653),
    g: (0.0, 1.0),
    b: (0.0001, -0.0770),
    w: (0.32168, 0.33767),
};

impl ExrPrimaries {
    pub fn chroma(self) -> Chroma {
        match self {
            Self::Rec2020 => REC2020,
            Self::Rec709 => REC709,
            Self::AcesCg => ACES_AP1,
            Self::Aces2065 => ACES_AP0,
        }
    }
}

type M = [[f64; 3]; 3];

fn mul(a: &M, b: &M) -> M {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

fn inv(m: &M) -> M {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    [
        [
            (e * i - f * h) / det,
            (c * h - b * i) / det,
            (b * f - c * e) / det,
        ],
        [
            (f * g - d * i) / det,
            (a * i - c * g) / det,
            (c * d - a * f) / det,
        ],
        [
            (d * h - e * g) / det,
            (b * g - a * h) / det,
            (a * e - b * d) / det,
        ],
    ]
}

fn mulv(m: &M, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

fn xyz(xy: (f64, f64)) -> [f64; 3] {
    [xy.0 / xy.1, 1.0, (1.0 - xy.0 - xy.1) / xy.1]
}

/// RGB → XYZ（SMPTE RP 177 推导）。
pub fn rgb_to_xyz(c: &Chroma) -> [[f64; 3]; 3] {
    let p = [xyz(c.r), xyz(c.g), xyz(c.b)];
    let pm = [
        [p[0][0], p[1][0], p[2][0]],
        [p[0][1], p[1][1], p[2][1]],
        [p[0][2], p[1][2], p[2][2]],
    ];
    let s = mulv(&inv(&pm), xyz(c.w));
    [0, 1, 2].map(|i| [pm[i][0] * s[0], pm[i][1] * s[1], pm[i][2] * s[2]])
}

/// 线性 RGB 之间的换算矩阵；白点不同时插入 Bradford 色适应。
pub fn rgb_to_rgb(src: &Chroma, dst: &Chroma) -> [[f64; 3]; 3] {
    let to = rgb_to_xyz(src);
    let from = inv(&rgb_to_xyz(dst));
    if (src.w.0 - dst.w.0).abs() < 1e-9 && (src.w.1 - dst.w.1).abs() < 1e-9 {
        return mul(&from, &to);
    }
    let brad: M = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    let (ws, wd) = (mulv(&brad, xyz(src.w)), mulv(&brad, xyz(dst.w)));
    let d: M = [
        [wd[0] / ws[0], 0.0, 0.0],
        [0.0, wd[1] / ws[1], 0.0],
        [0.0, 0.0, wd[2] / ws[2]],
    ];
    let cat = mul(&inv(&brad), &mul(&d, &brad));
    mul(&from, &mul(&cat, &to))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ExrOptions {
    pub precision: ExrPrecision,
    pub compression: ExrCompression,
    pub primaries: ExrPrimaries,
}

fn to_exr_chroma(c: &Chroma) -> Chromaticities {
    let v = |p: (f64, f64)| Vec2(p.0 as f32, p.1 as f32);
    Chromaticities {
        red: v(c.r),
        green: v(c.g),
        blue: v(c.b),
        white: v(c.w),
    }
}

fn write_layer<T: IntoSample + Copy + Sync>(
    w: usize,
    h: usize,
    data: &[f32],
    conv: fn(f32) -> T,
    opts: &ExrOptions,
) -> Result<Vec<u8>> {
    let channels = SpecificChannels::rgb(move |p: Vec2<usize>| {
        let i = (p.y() * w + p.x()) * 3;
        (conv(data[i]), conv(data[i + 1]), conv(data[i + 2]))
    });
    let attrs = LayerAttributes {
        software_name: Some("Alba".into()),
        ..Default::default()
    };
    let layer = Layer::new(
        (w, h),
        attrs,
        Encoding {
            compression: opts.compression.to_exr(),
            blocks: Blocks::ScanLines,
            line_order: LineOrder::Increasing,
        },
        channels,
    );
    let mut image = Image::from_layer(layer);
    image.attributes.chromaticities = Some(to_exr_chroma(&opts.primaries.chroma()));
    let mut buf = Vec::new();
    image
        .write()
        .to_buffered(Cursor::new(&mut buf))
        .map_err(|e| AlbaError::Render(format!("EXR 编码失败：{e}")))?;
    Ok(buf)
}

/// 编码 OpenEXR。输入须是场景线性（Alba 工作域 Rec.2020）；数值原样写入，不截断。
pub fn encode_exr(img: &ImageF32, opts: &ExrOptions) -> Result<Vec<u8>> {
    check_size(img, "EXR")?;
    if img.domain != ColorDomain::LinearRec2020 {
        return Err(AlbaError::Unsupported(format!(
            "EXR 只写场景线性数据，收到 {:?}；请在色调映射 / 显示编码之前导出",
            img.domain
        )));
    }
    let data: std::borrow::Cow<[f32]> = if opts.primaries == ExrPrimaries::Rec2020 {
        std::borrow::Cow::Borrowed(&img.data)
    } else {
        let m = rgb_to_rgb(&REC2020, &opts.primaries.chroma());
        std::borrow::Cow::Owned(
            img.data
                .par_chunks_exact(3)
                .flat_map_iter(|p| {
                    mulv(&m, [p[0] as f64, p[1] as f64, p[2] as f64]).map(|v| v as f32)
                })
                .collect(),
        )
    };
    let (w, h) = (img.width as usize, img.height as usize);
    match opts.precision {
        ExrPrecision::Half => write_layer(w, h, &data, f16::from_f32, opts),
        ExrPrecision::Float => write_layer(w, h, &data, |v| v, opts),
    }
}

/// 写 OpenEXR 文件（临时文件刷盘后原子替换，不会留下半截文件），返回字节数。
pub fn write_exr(path: impl AsRef<Path>, img: &ImageF32, opts: &ExrOptions) -> Result<u64> {
    write_bytes(path.as_ref(), &encode_exr(img, opts)?)
}

/// 写 OpenEXR 文件，绝不覆盖已有文件：同名时自动编号（`名-1`…），返回实际路径。
pub fn write_exr_atomic(
    path: impl AsRef<Path>,
    img: &ImageF32,
    opts: &ExrOptions,
) -> Result<PathBuf> {
    write_bytes_atomic(path.as_ref(), &encode_exr(img, opts)?)
}

/// 读回 OpenEXR 的 RGB 层（第一个有效层、最高分辨率）。
/// 返回原样数值与文件里的 chromaticities（无此属性时按规范视为 Rec.709）；
/// `to_working = true` 时换算到 Alba 工作域线性 Rec.2020。
pub fn read_exr(bytes: &[u8], to_working: bool) -> Result<(ImageF32, Chroma)> {
    let image = exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .rgb_channels(
            |res, _| (res.width(), vec![0f32; res.width() * res.height() * 3]),
            |(w, v): &mut (usize, Vec<f32>), p: Vec2<usize>, (r, g, b): (f32, f32, f32)| {
                let i = (p.y() * *w + p.x()) * 3;
                v[i] = r;
                v[i + 1] = g;
                v[i + 2] = b;
            },
        )
        .first_valid_layer()
        .all_attributes()
        .from_buffered(Cursor::new(bytes))
        .map_err(|e| AlbaError::Decode(format!("EXR 解码失败：{e}")))?;
    let size = image.layer_data.size;
    let chroma = image.attributes.chromaticities.map_or(REC709, |c| {
        let f = |v: Vec2<f32>| (v.0 as f64, v.1 as f64);
        Chroma {
            r: f(c.red),
            g: f(c.green),
            b: f(c.blue),
            w: f(c.white),
        }
    });
    let mut data = image.layer_data.channel_data.pixels.1;
    let same = |a: &Chroma, b: &Chroma| {
        [(a.r, b.r), (a.g, b.g), (a.b, b.b), (a.w, b.w)]
            .iter()
            .all(|(p, q)| (p.0 - q.0).abs() < 1e-4 && (p.1 - q.1).abs() < 1e-4)
    };
    // 文件里按 f32 存，认出标准原色后换回精确常量
    let chroma = [REC2020, REC709, ACES_AP1, ACES_AP0]
        .into_iter()
        .find(|k| same(k, &chroma))
        .unwrap_or(chroma);
    if to_working && !same(&chroma, &REC2020) {
        let m = rgb_to_rgb(&chroma, &REC2020);
        data.par_chunks_exact_mut(3).for_each(|p| {
            let v = mulv(&m, [p[0] as f64, p[1] as f64, p[2] as f64]);
            p.copy_from_slice(&v.map(|x| x as f32));
        });
    }
    let domain = if to_working || same(&chroma, &REC2020) {
        ColorDomain::LinearRec2020
    } else {
        ColorDomain::Other("linear_exr_chromaticities".into())
    };
    Ok((
        ImageF32 {
            width: size.0 as u32,
            height: size.1 as u32,
            domain,
            data,
        },
        chroma,
    ))
}

/// 与 OpenEXR HALF 使用相同的 IEEE binary16，输出纹理按小端 RGBA 排列。
pub fn rgba16f_le(image: &ImageF32) -> Vec<u8> {
    use rayon::prelude::*;
    let mut out = vec![0; image.data.len() / 3 * 8];
    out.par_chunks_exact_mut(8)
        .zip(image.data.par_chunks_exact(3))
        .for_each(|(dst, p)| {
            for (c, v) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip([p[0], p[1], p[2], 1.])
            {
                c.copy_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        });
    out
}
