//! Adobe Photoshop `.psd` 洁净室实现（按 Adobe Photoshop File Formats Specification 编写，未参考任何第三方代码）。
//!
//! 写出的文件结构：
//! 1. File Header：`8BPS`、版本 1、6 字节保留、3 通道、高、宽、位深 16（或 8）、颜色模式 3 = RGB；
//! 2. Color Mode Data：长度 0；
//! 3. Image Resources：`8BIM` 0x03ED 分辨率（16.16 定点，像素 / 英寸）与 0x040F ICC 特性文件；
//! 4. Layer and Mask Information：长度 0（单层平铺图，Photoshop 打开后为"背景"图层）；
//! 5. Image Data：压缩方式 0 = 未压缩 / 1 = PackBits RLE，平面顺序（整幅 R、整幅 G、整幅 B），16 位大端。
//!
//! [`read_psd`] 是对应的完整解析器，测试里用它逐字节回读校验头字段、ICC 块与像素。
use crate::{check_size, display_encode16, write_bytes, write_bytes_atomic};
use alba_model::{AlbaError, ColorDomain, ImageF32, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// PSD 版本 1 的单边像素上限（更大需要 PSB）。
pub const PSD_MAX_DIM: u32 = 30_000;
const RES_RESOLUTION: u16 = 0x03ED;
const RES_ICC: u16 = 0x040F;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PsdCompression {
    /// 未压缩（Photoshop 读写最快）。
    Raw,
    /// PackBits 行程编码（平滑天空、纯色背景能明显变小；16 位噪声多时反而会变大）。
    PackBits,
    /// 两种都算，取更小的（默认）。
    #[default]
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PsdDepth {
    Eight,
    #[default]
    Sixteen,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PsdOptions {
    /// 目标色彩空间（ICC 同时嵌入）：sRGB / Display P3 / Adobe RGB / ProPhoto RGB / 线性 Rec.2020。
    pub domain: ColorDomain,
    pub depth: PsdDepth,
    pub compression: PsdCompression,
    /// 写入的分辨率（像素 / 英寸），出版常用 300。
    pub dpi: f64,
}

impl Default for PsdOptions {
    fn default() -> Self {
        Self {
            domain: ColorDomain::AdobeRgb,
            depth: PsdDepth::Sixteen,
            compression: PsdCompression::PackBits,
            dpi: 300.0,
        }
    }
}

/// 解析出的 PSD。
#[derive(Debug, Clone, PartialEq)]
pub struct PsdFile {
    pub version: u16,
    pub channels: u16,
    pub width: u32,
    pub height: u32,
    pub depth: u16,
    pub color_mode: u16,
    /// 所有图像资源块（ID, 数据）。
    pub resources: Vec<(u16, Vec<u8>)>,
    pub icc: Option<Vec<u8>>,
    /// (水平, 垂直) 像素 / 英寸。
    pub resolution: Option<(f64, f64)>,
    pub layer_mask_len: u32,
    pub compression: u16,
    /// 交错样本（8 位文件的值域 0–255）。
    pub pixels: Vec<u16>,
}

// ------------------------------------------------------------------ PackBits

/// PackBits 编码一行：控制字节 n ∈ [0,127] 后跟 n+1 个字面字节；n ∈ [-127,-1] 后跟 1 个重复 1−n 次的字节。
pub fn packbits_encode(src: &[u8], out: &mut Vec<u8>) {
    let n = src.len();
    let mut i = 0;
    while i < n {
        // 当前位置开始的重复长度
        let mut run = 1;
        while i + run < n && run < 128 && src[i + run] == src[i] {
            run += 1;
        }
        if run >= 3 || (run == 2 && i + 2 == n) {
            out.push((1i16 - run as i16) as i8 as u8);
            out.push(src[i]);
            i += run;
            continue;
        }
        // 字面段：直到遇到 ≥3 的重复或满 128
        let start = i;
        while i < n && i - start < 128 {
            if i + 2 < n && src[i] == src[i + 1] && src[i] == src[i + 2] {
                break;
            }
            i += 1;
        }
        out.push((i - start - 1) as u8);
        out.extend_from_slice(&src[start..i]);
    }
}

/// PackBits 解码，期望得到 `expect` 字节。
pub fn packbits_decode(src: &[u8], expect: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(expect);
    let mut i = 0;
    while i < src.len() && out.len() < expect {
        let c = src[i] as i8;
        i += 1;
        if c >= 0 {
            let len = c as usize + 1;
            let lit = src
                .get(i..i + len)
                .ok_or_else(|| AlbaError::Decode("PackBits 字面段越界".into()))?;
            out.extend_from_slice(lit);
            i += len;
        } else if c != -128 {
            let b = *src
                .get(i)
                .ok_or_else(|| AlbaError::Decode("PackBits 重复段越界".into()))?;
            out.extend(std::iter::repeat_n(b, (1 - c as isize) as usize));
            i += 1;
        }
    }
    if out.len() != expect {
        return Err(AlbaError::Decode(format!(
            "PackBits 行长 {} ≠ {expect}",
            out.len()
        )));
    }
    Ok(out)
}

// ------------------------------------------------------------------ 写

fn put16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_be_bytes());
}
fn put32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_be_bytes());
}

fn resource(out: &mut Vec<u8>, id: u16, data: &[u8]) {
    out.extend_from_slice(b"8BIM");
    put16(out, id);
    out.extend_from_slice(&[0, 0]); // 空 Pascal 名（长度 0 + 补齐到偶数）
    put32(out, data.len() as u32);
    out.extend_from_slice(data);
    if data.len() % 2 == 1 {
        out.push(0);
    }
}

/// 由交错样本直接拼出 PSD。`samples` 为 16 位（`depth = 16`）或 0–255（`depth = 8`）。
pub fn build_psd(
    width: u32,
    height: u32,
    depth: PsdDepth,
    samples: &[u16],
    icc: Option<&[u8]>,
    dpi: f64,
    compression: PsdCompression,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || width > PSD_MAX_DIM || height > PSD_MAX_DIM {
        return Err(AlbaError::Unsupported(format!(
            "PSD 单边须在 1–{PSD_MAX_DIM} 像素之间（{width}×{height}），更大的图请导出 TIFF / EXR"
        )));
    }
    let (w, h) = (width as usize, height as usize);
    let bps = match depth {
        PsdDepth::Eight => 1,
        PsdDepth::Sixteen => 2,
    };
    let mut out = Vec::with_capacity(w * h * 3 * bps + 4096);
    // 1. File Header
    out.extend_from_slice(b"8BPS");
    put16(&mut out, 1);
    out.extend_from_slice(&[0; 6]);
    put16(&mut out, 3);
    put32(&mut out, height);
    put32(&mut out, width);
    put16(&mut out, (bps * 8) as u16);
    put16(&mut out, 3);
    // 2. Color Mode Data
    put32(&mut out, 0);
    // 3. Image Resources
    let mut res = Vec::new();
    let fixed = (dpi * 65536.0).round() as u32;
    let mut ri = Vec::with_capacity(16);
    put32(&mut ri, fixed);
    put16(&mut ri, 1); // hResUnit：像素 / 英寸
    put16(&mut ri, 1); // widthUnit：英寸
    put32(&mut ri, fixed);
    put16(&mut ri, 1);
    put16(&mut ri, 1);
    resource(&mut res, RES_RESOLUTION, &ri);
    if let Some(icc) = icc {
        resource(&mut res, RES_ICC, icc);
    }
    put32(&mut out, res.len() as u32);
    out.extend_from_slice(&res);
    // 4. Layer and Mask Information：单层平铺图
    put32(&mut out, 0);
    // 5. Image Data：平面顺序，每行大端
    let rows: Vec<Vec<u8>> = (0..3 * h)
        .into_par_iter()
        .map(|k| {
            let (c, y) = (k / h, k % h);
            let mut row = Vec::with_capacity(w * bps);
            for x in 0..w {
                let v = samples[(y * w + x) * 3 + c];
                match depth {
                    PsdDepth::Eight => row.push(v as u8),
                    PsdDepth::Sixteen => row.extend_from_slice(&v.to_be_bytes()),
                }
            }
            row
        })
        .collect();
    let packed: Option<Vec<Vec<u8>>> = (compression != PsdCompression::Raw).then(|| {
        rows.par_iter()
            .map(|r| {
                let mut p = Vec::with_capacity(r.len() + r.len() / 128 + 2);
                packbits_encode(r, &mut p);
                p
            })
            .collect()
    });
    let use_rle = match (&packed, compression) {
        (Some(_), PsdCompression::PackBits) => true,
        // 行长表每行 2 字节也算进去
        (Some(p), _) => p.iter().map(|r| r.len() + 2).sum::<usize>() < w * h * 3 * bps,
        (None, _) => false,
    };
    match packed {
        Some(packed) if use_rle => {
            put16(&mut out, 1);
            for p in &packed {
                put16(&mut out, p.len() as u16);
            }
            for p in &packed {
                out.extend_from_slice(p);
            }
        }
        _ => {
            put16(&mut out, 0);
            for r in &rows {
                out.extend_from_slice(r);
            }
        }
    }
    Ok(out)
}

/// 编码 PSD：场景线性 Rec.2020 → 目标色彩空间（嵌入其 ICC）。
pub fn encode_psd(img: &ImageF32, opts: &PsdOptions) -> Result<Vec<u8>> {
    check_size(img, "PSD")?;
    let (mut q, icc) = display_encode16(img, &opts.domain)?;
    if opts.depth == PsdDepth::Eight {
        q.par_iter_mut()
            .for_each(|v| *v = ((*v as u32 * 255 + 32767) / 65535) as u16);
    }
    build_psd(
        img.width,
        img.height,
        opts.depth,
        &q,
        Some(&icc),
        opts.dpi,
        opts.compression,
    )
}

/// 写 PSD 文件（临时文件刷盘后原子替换，不会留下半截文件），返回字节数。
pub fn write_psd(path: impl AsRef<Path>, img: &ImageF32, opts: &PsdOptions) -> Result<u64> {
    write_bytes(path.as_ref(), &encode_psd(img, opts)?)
}

/// 写 PSD 文件，绝不覆盖已有文件：同名时自动编号（`名-1`…），返回实际路径。
pub fn write_psd_atomic(
    path: impl AsRef<Path>,
    img: &ImageF32,
    opts: &PsdOptions,
) -> Result<PathBuf> {
    write_bytes_atomic(path.as_ref(), &encode_psd(img, opts)?)
}

// ------------------------------------------------------------------ 读

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self.b.get(self.p..self.p + n).ok_or_else(|| {
            AlbaError::Decode(format!("PSD 在偏移 {} 处提前结束（还需 {n} 字节）", self.p))
        })?;
        self.p += n;
        Ok(s)
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }
}

/// 解析 PSD（版本 1，RGB / 灰度等任意通道数，8 / 16 位，未压缩或 PackBits）。
pub fn read_psd(bytes: &[u8]) -> Result<PsdFile> {
    let mut c = Cur { b: bytes, p: 0 };
    if c.take(4)? != b"8BPS" {
        return Err(AlbaError::Decode("不是 PSD：缺少 8BPS 签名".into()));
    }
    let version = c.u16()?;
    if version != 1 {
        return Err(AlbaError::Unsupported(format!(
            "PSD 版本 {version}（2 = PSB 暂不解析）"
        )));
    }
    c.take(6)?;
    let channels = c.u16()?;
    let height = c.u32()?;
    let width = c.u32()?;
    let depth = c.u16()?;
    let color_mode = c.u16()?;
    let cm_len = c.u32()? as usize;
    c.take(cm_len)?;
    let res_len = c.u32()? as usize;
    let res_end = c.p + res_len;
    let mut resources = Vec::new();
    while c.p < res_end {
        if c.take(4)? != b"8BIM" {
            return Err(AlbaError::Decode(format!(
                "图像资源块签名错误（偏移 {}）",
                c.p - 4
            )));
        }
        let id = c.u16()?;
        let name_len = c.take(1)?[0] as usize;
        // Pascal 名：长度字节 + 名字，整体补齐到偶数
        c.take(name_len + (name_len + 1) % 2)?;
        let size = c.u32()? as usize;
        let data = c.take(size)?.to_vec();
        if size % 2 == 1 {
            c.take(1)?;
        }
        resources.push((id, data));
    }
    let icc = resources
        .iter()
        .find(|r| r.0 == RES_ICC)
        .map(|r| r.1.clone());
    let resolution = resources
        .iter()
        .find(|r| r.0 == RES_RESOLUTION)
        .and_then(|r| {
            (r.1.len() >= 16).then(|| {
                let f = |o: usize| {
                    u32::from_be_bytes(r.1[o..o + 4].try_into().unwrap()) as f64 / 65536.0
                };
                (f(0), f(8))
            })
        });
    let layer_mask_len = c.u32()?;
    c.take(layer_mask_len as usize)?;
    let compression = c.u16()?;
    let (w, h, n) = (width as usize, height as usize, channels as usize);
    let bps = match depth {
        8 => 1,
        16 => 2,
        d => return Err(AlbaError::Unsupported(format!("PSD 位深 {d}"))),
    };
    let row_bytes = w * bps;
    let rows: Vec<Vec<u8>> = match compression {
        0 => (0..n * h)
            .map(|_| c.take(row_bytes).map(<[u8]>::to_vec))
            .collect::<Result<_>>()?,
        1 => {
            let counts: Vec<usize> = (0..n * h)
                .map(|_| c.u16().map(|v| v as usize))
                .collect::<Result<_>>()?;
            counts
                .iter()
                .map(|&len| packbits_decode(c.take(len)?, row_bytes))
                .collect::<Result<_>>()?
        }
        m => {
            return Err(AlbaError::Unsupported(format!(
                "PSD 压缩方式 {m}（2/3 = ZIP 暂不解析）"
            )));
        }
    };
    let mut pixels = vec![0u16; w * h * n];
    for ch in 0..n {
        for y in 0..h {
            let r = &rows[ch * h + y];
            for x in 0..w {
                pixels[(y * w + x) * n + ch] = if bps == 2 {
                    u16::from_be_bytes([r[2 * x], r[2 * x + 1]])
                } else {
                    r[x] as u16
                };
            }
        }
    }
    Ok(PsdFile {
        version,
        channels,
        width,
        height,
        depth,
        color_mode,
        resources,
        icc,
        resolution,
        layer_mask_len,
        compression,
        pixels,
    })
}
