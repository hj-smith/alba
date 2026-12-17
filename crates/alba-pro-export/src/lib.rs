//! Alba（晨曦）L3 专业出版与 VFX 导出编码器（纯 Rust，零 C/C++ 依赖）。
//!
//! - [`psd`]：16 / 8 位 Adobe Photoshop `.psd`（洁净室实现，内嵌 ICC 与 DPI，未压缩或 PackBits RLE），附完整解析器；
//! - [`avif`]：AVIF 8 / 10 位，sRGB、Display P3 与 BT.2020 PQ / HLG 高动态（rav1e + avif-serialize），附结构与码流检查器；
//! - [`exr_export`]：OpenEXR 16F / 32F 场景线性（保留 >1.0 高光与负值），ZIP / PIZ 等无损压缩，
//!   可换算到 Rec.709、ACEScg、ACES2065-1 原色并写入 chromaticities 属性。
//!
//! 输入统一是 Alba 管线的 [`ImageF32`]：场景线性 Rec.2020（`ColorDomain::LinearRec2020`）；
//! 已经是目标显示编码的图（如 sRGB 编码的 0–1 值）也可直接写入 PSD / SDR AVIF。
pub mod avif;
pub mod exr_export;
pub mod psd;

pub use avif::{
    AvifBitDepth, AvifColor, AvifEncodeStats, AvifOptions, AvifSummary, encode_avif,
    encode_avif_with_stats, inspect_avif, write_avif, write_avif_atomic,
};
pub use exr_export::{
    ExrCompression, ExrOptions, ExrPrecision, ExrPrimaries, encode_exr, read_exr, write_exr,
    write_exr_atomic,
};
pub use psd::{
    PsdCompression, PsdDepth, PsdFile, PsdOptions, build_psd, encode_psd, read_psd, write_psd,
    write_psd_atomic,
};

use alba_model::{AlbaError, ColorDomain, ImageF32, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;

/// 把图像编码为目标显示色彩域的 16 位整数（交错 RGB）与可嵌入的 ICC。
/// 场景线性 Rec.2020 输入经 moxcms 做色域 + 传递函数转换；已是目标编码的输入直接量化。
pub(crate) fn display_encode16(
    img: &ImageF32,
    domain: &ColorDomain,
) -> Result<(Vec<u16>, Vec<u8>)> {
    if img.domain == ColorDomain::WORKING {
        return alba_color::icc::encode16(&img.data, domain.clone());
    }
    if &img.domain == domain {
        let icc = alba_color::icc::profile(domain.clone())?
            .encode()
            .map_err(|e| AlbaError::Render(e.to_string()))?;
        let q = img
            .data
            .iter()
            .map(|v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
            .collect();
        return Ok((q, icc));
    }
    Err(AlbaError::Unsupported(format!(
        "输入色彩域 {:?} 无法直接导出为 {domain:?}：请传场景线性 Rec.2020 或已编码为 {domain:?} 的图",
        img.domain
    )))
}

fn temp_beside(path: &Path, bytes: &[u8]) -> Result<NamedTempFile> {
    let dir = match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    let mut f = tempfile::Builder::new()
        .prefix(".alba-")
        .suffix(".part")
        .tempfile_in(dir)
        .map_err(|e| AlbaError::io(dir, e))?;
    f.write_all(bytes).map_err(|e| AlbaError::io(f.path(), e))?;
    f.as_file()
        .sync_all()
        .map_err(|e| AlbaError::io(f.path(), e))?;
    Ok(f)
}

/// 原子写（同目录临时文件 → 刷盘 → 改名替换），旧 `write_*` 用：目标名要么是旧内容要么是完整新内容。
pub(crate) fn write_bytes(path: &Path, bytes: &[u8]) -> Result<u64> {
    temp_beside(path, bytes)?
        .persist(path)
        .map_err(|e| AlbaError::io(path, e.error))?;
    Ok(bytes.len() as u64)
}

/// 原子且不覆盖地写字节：同目录临时文件刷盘后用操作系统的不覆盖改名发布；
/// 目标已存在（包括多个任务同时写同一个名字）就依次试 `名-1`、`名-2`…，返回实际写入的路径。
pub fn write_bytes_atomic(requested: &Path, bytes: &[u8]) -> Result<PathBuf> {
    let mut file = temp_beside(requested, bytes)?;
    let mut target = requested.to_owned();
    let mut seq = 0u64;
    loop {
        match file.persist_noclobber(&target) {
            Ok(_) => return Ok(target),
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
                file = e.file;
                seq += 1;
                let mut name = requested.file_stem().unwrap_or_default().to_os_string();
                name.push(format!("-{seq}"));
                if let Some(ext) = requested.extension() {
                    name.push(".");
                    name.push(ext);
                }
                target = requested.with_file_name(name);
            }
            Err(e) => return Err(AlbaError::io(target, e.error)),
        }
    }
}

pub(crate) fn check_size(img: &ImageF32, what: &str) -> Result<()> {
    if img.width == 0
        || img.height == 0
        || img.data.len() != img.width as usize * img.height as usize * 3
    {
        return Err(AlbaError::Unsupported(format!(
            "{what}：图像尺寸 {}×{} 与像素数 {} 不符",
            img.width,
            img.height,
            img.data.len()
        )));
    }
    Ok(())
}
