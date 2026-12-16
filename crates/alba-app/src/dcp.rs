//! 纯 Rust Adobe `.dcp`（DNG Camera Profile）二进制解析与本机自动发现。
//!
//! 绝不向代码仓打包任何商业 `.dcp` 文件；仅按用户授权读取本机已安装的通用 DNG 相机配置文件，
//! 严格解析公开 DNG TIFF 规范标签（ColorMatrix1/2、ForwardMatrix1/2、CalibrationIlluminant1/2、
//! UniqueCameraModel、ProfileName、ProfileToneCurve 等）。

use std::path::{Path, PathBuf};

use alba_model::{AlbaError, RawInfo, Result};
use serde::{Deserialize, Serialize};

const TAG_UNIQUE_CAMERA_MODEL: u16 = 50708;
const TAG_COLOR_MATRIX_1: u16 = 50721;
const TAG_COLOR_MATRIX_2: u16 = 50722;
const TAG_CALIBRATION_ILLUMINANT_1: u16 = 50778;
const TAG_CALIBRATION_ILLUMINANT_2: u16 = 50779;
const TAG_PROFILE_NAME: u16 = 50936;
const TAG_PROFILE_TONE_CURVE: u16 = 50940;
const TAG_FORWARD_MATRIX_1: u16 = 50964;
const TAG_FORWARD_MATRIX_2: u16 = 50965;

/// 从 `.dcp` 文件解析出的标准 DNG 相机色彩配置。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DcpProfile {
    pub profile_name: String,
    pub unique_camera_model: String,
    pub source_path: Option<PathBuf>,
    pub calibration_illuminant_1: Option<u16>,
    pub calibration_illuminant_2: Option<u16>,
    pub color_matrix_1: Option<[f32; 9]>,
    pub color_matrix_2: Option<[f32; 9]>,
    pub forward_matrix_1: Option<[f32; 9]>,
    pub forward_matrix_2: Option<[f32; 9]>,
    /// DNG 配置文件内置色调曲线控制点（输入, 输出）
    pub tone_curve: Vec<[f32; 2]>,
}

impl DcpProfile {
    /// 将 `.dcp` 矩阵补齐或覆盖到 [`RawInfo`] 上（保留原传感器尺寸与黑白电平）。
    pub fn apply_to_raw_info(&self, info: &mut RawInfo) {
        if let Some(m) = self.color_matrix_1 {
            info.color_matrix_1 = Some(m);
        }
        if let Some(m) = self.color_matrix_2 {
            info.color_matrix_2 = Some(m);
        }
        if let Some(m) = self.forward_matrix_1 {
            info.forward_matrix_1 = Some(m);
        }
        if let Some(m) = self.forward_matrix_2 {
            info.forward_matrix_2 = Some(m);
        }
        if let Some(id) = self.calibration_illuminant_1 {
            info.calibration_illuminant_1 = Some(id);
        }
        if let Some(id) = self.calibration_illuminant_2 {
            info.calibration_illuminant_2 = Some(id);
        }
    }
}

/// 从磁盘读取并解析一个 `.dcp` 相机配置文件。
pub fn parse_dcp_file(path: &Path) -> Result<DcpProfile> {
    let bytes = std::fs::read(path).map_err(|e| AlbaError::io(path, e))?;
    let mut profile = parse_dcp_bytes(&bytes)?;
    profile.source_path = Some(path.to_path_buf());
    Ok(profile)
}

/// 解析内存中的 `.dcp`（TIFF-like，magic = `0x4352` "CR"）字节流。
pub fn parse_dcp_bytes(bytes: &[u8]) -> Result<DcpProfile> {
    if bytes.len() < 8 {
        return Err(AlbaError::Decode("DCP 文件过短，无法解析文件头".into()));
    }
    let little_endian = match &bytes[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => {
            return Err(AlbaError::Decode(
                "DCP 字节序标记非法（应为 II 或 MM）".into(),
            ));
        }
    };

    let read_u16 = |off: usize| -> Result<u16> {
        let slice = bytes
            .get(off..off + 2)
            .ok_or_else(|| AlbaError::Decode("DCP 越界读取 u16".into()))?;
        let arr: [u8; 2] = slice.try_into().expect("2 bytes");
        Ok(if little_endian {
            u16::from_le_bytes(arr)
        } else {
            u16::from_be_bytes(arr)
        })
    };
    let read_u32 = |off: usize| -> Result<u32> {
        let slice = bytes
            .get(off..off + 4)
            .ok_or_else(|| AlbaError::Decode("DCP 越界读取 u32".into()))?;
        let arr: [u8; 4] = slice.try_into().expect("4 bytes");
        Ok(if little_endian {
            u32::from_le_bytes(arr)
        } else {
            u32::from_be_bytes(arr)
        })
    };
    let read_i32 = |off: usize| -> Result<i32> { Ok(read_u32(off)? as i32) };
    let read_f32 = |off: usize| -> Result<f32> { Ok(f32::from_bits(read_u32(off)?)) };

    let magic = read_u16(2)?;
    if magic != 0x4352 && magic != 42 {
        return Err(AlbaError::Decode(format!(
            "非 DCP/TIFF 魔数：0x{magic:04x}"
        )));
    }

    let ifd_offset = read_u32(4)? as usize;
    let entry_count = read_u16(ifd_offset)? as usize;
    let mut profile = DcpProfile::default();

    for idx in 0..entry_count {
        let base = ifd_offset + 2 + idx * 12;
        if base + 12 > bytes.len() {
            break;
        }
        let tag = read_u16(base)?;
        let ty = read_u16(base + 2)?;
        let count = read_u32(base + 4)? as usize;
        let val_or_off = read_u32(base + 8)? as usize;

        let type_size = match ty {
            1 | 2 | 6 | 7 => 1usize,
            3 | 8 => 2,
            4 | 9 | 11 => 4,
            5 | 10 | 12 => 8,
            _ => continue,
        };
        let total_bytes = count.saturating_mul(type_size);
        let data_off = if total_bytes <= 4 {
            base + 8
        } else {
            val_or_off
        };
        if data_off.saturating_add(total_bytes) > bytes.len() {
            continue;
        }

        match tag {
            TAG_UNIQUE_CAMERA_MODEL if ty == 2 => {
                profile.unique_camera_model = read_ascii(bytes, data_off, count);
            }
            TAG_PROFILE_NAME if ty == 2 => {
                profile.profile_name = read_ascii(bytes, data_off, count);
            }
            TAG_CALIBRATION_ILLUMINANT_1 if ty == 3 && count >= 1 => {
                profile.calibration_illuminant_1 = Some(read_u16(data_off)?);
            }
            TAG_CALIBRATION_ILLUMINANT_2 if ty == 3 && count >= 1 => {
                profile.calibration_illuminant_2 = Some(read_u16(data_off)?);
            }
            TAG_COLOR_MATRIX_1 if ty == 10 && count >= 9 => {
                profile.color_matrix_1 = Some(read_srational_mat3(data_off, &read_i32)?);
            }
            TAG_COLOR_MATRIX_2 if ty == 10 && count >= 9 => {
                profile.color_matrix_2 = Some(read_srational_mat3(data_off, &read_i32)?);
            }
            TAG_FORWARD_MATRIX_1 if ty == 10 && count >= 9 => {
                profile.forward_matrix_1 = Some(read_srational_mat3(data_off, &read_i32)?);
            }
            TAG_FORWARD_MATRIX_2 if ty == 10 && count >= 9 => {
                profile.forward_matrix_2 = Some(read_srational_mat3(data_off, &read_i32)?);
            }
            TAG_PROFILE_TONE_CURVE if ty == 11 && count >= 4 && count.is_multiple_of(2) => {
                let mut pts = Vec::with_capacity(count / 2);
                for i in (0..count).step_by(2) {
                    let x = read_f32(data_off + i * 4)?;
                    let y = read_f32(data_off + (i + 1) * 4)?;
                    pts.push([x, y]);
                }
                profile.tone_curve = pts;
            }
            _ => {}
        }
    }

    Ok(profile)
}

fn read_ascii(bytes: &[u8], off: usize, count: usize) -> String {
    let raw = &bytes[off..off + count];
    let trimmed = raw.split(|&b| b == 0).next().unwrap_or(raw);
    String::from_utf8_lossy(trimmed).trim().to_owned()
}

fn read_srational_mat3(off: usize, read_i32: &impl Fn(usize) -> Result<i32>) -> Result<[f32; 9]> {
    let mut out = [0.0_f32; 9];
    for (i, slot) in out.iter_mut().enumerate() {
        let num = read_i32(off + i * 8)?;
        let den = read_i32(off + i * 8 + 4)?;
        *slot = if den == 0 {
            0.0
        } else {
            (num as f64 / den as f64) as f32
        };
    }
    Ok(out)
}

/// 返回当前操作系统默认的标准 `.dcp` 搜索目录。
pub fn default_dcp_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(windows)]
    {
        dirs.push(PathBuf::from(
            r"C:\ProgramData\Adobe\CameraRaw\CameraProfiles\Adobe Standard",
        ));
        dirs.push(PathBuf::from(
            r"C:\ProgramData\Adobe\CameraRaw\CameraProfiles\Camera",
        ));
    }
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from(
            "/Library/Application Support/Adobe/CameraRaw/CameraProfiles/Adobe Standard",
        ));
        dirs.push(PathBuf::from(
            "/Library/Application Support/Adobe/CameraRaw/CameraProfiles/Camera",
        ));
    }
    dirs
}

/// 标准化机型名称（忽略大小写、下划线、连字符与多余空格，便于匹配 `NIKON Z 7_2` ↔ `Nikon Z 7 2`）。
fn normalize_camera_token(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// 在给定目录（或本机默认目录）中查找匹配指定机型的 `.dcp` 配置文件，优先 `Adobe Standard`。
pub fn discover_dcp_for_camera(camera_model: &str, extra_dirs: &[PathBuf]) -> Option<DcpProfile> {
    let target = normalize_camera_token(camera_model);
    if target.is_empty() {
        return None;
    }

    let mut dirs: Vec<PathBuf> = extra_dirs.to_vec();
    dirs.extend(default_dcp_search_dirs());

    let mut candidates = Vec::new();
    for dir in dirs {
        if dir.is_dir() {
            collect_dcp_candidates(&dir, &target, &mut candidates, 0);
        }
    }
    // 优先 Adobe Standard，其次路径短者
    candidates.sort_by_key(|p| {
        let lower = p.to_string_lossy().to_ascii_lowercase();
        let pref = if lower.contains("adobe standard") {
            0usize
        } else if lower.contains("neutral") || lower.contains("flat") {
            1
        } else {
            2
        };
        (pref, lower.len())
    });

    for path in candidates {
        if let Ok(profile) = parse_dcp_file(&path) {
            let model_norm = normalize_camera_token(&profile.unique_camera_model);
            if model_norm == target || model_norm.contains(&target) || target.contains(&model_norm)
            {
                return Some(profile);
            }
        }
    }
    None
}

fn collect_dcp_candidates(dir: &Path, target: &str, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 3 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_dcp_candidates(&path, target, out, depth + 1);
        } else if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("dcp"))
        {
            let stem = path
                .file_stem()
                .map(|s| normalize_camera_token(&s.to_string_lossy()))
                .unwrap_or_default();
            if stem.contains(target) {
                out.push(path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_dcp() -> Vec<u8> {
        // 构造一个最小合法小端 DCP：包含 4 个标签
        // UniqueCameraModel, ProfileName, CalibrationIlluminant1=17, ColorMatrix1=I
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&0x4352u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // IFD offset

        let count: u16 = 4;
        buf.extend_from_slice(&count.to_le_bytes());

        let data_start = 8 + 2 + (count as usize) * 12 + 4;
        let model = b"TEST CAM\0";
        let name = b"Alba Standard\0";
        let model_off = data_start as u32;
        let name_off = model_off + model.len() as u32;
        let mat_off = name_off + name.len() as u32;

        // Entry 1: UniqueCameraModel (50708, ASCII=2)
        buf.extend_from_slice(&TAG_UNIQUE_CAMERA_MODEL.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&(model.len() as u32).to_le_bytes());
        buf.extend_from_slice(&model_off.to_le_bytes());

        // Entry 2: ColorMatrix1 (50721, SRATIONAL=10, count=9)
        buf.extend_from_slice(&TAG_COLOR_MATRIX_1.to_le_bytes());
        buf.extend_from_slice(&10u16.to_le_bytes());
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&mat_off.to_le_bytes());

        // Entry 3: CalibrationIlluminant1 (50778, SHORT=3, count=1, inline=17)
        buf.extend_from_slice(&TAG_CALIBRATION_ILLUMINANT_1.to_le_bytes());
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&17u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());

        // Entry 4: ProfileName (50936, ASCII=2)
        buf.extend_from_slice(&TAG_PROFILE_NAME.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
        buf.extend_from_slice(&name_off.to_le_bytes());

        // next IFD = 0
        buf.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(buf.len(), data_start);

        buf.extend_from_slice(model);
        buf.extend_from_slice(name);
        let identity: [i32; 9] = [10000, 0, 0, 0, 10000, 0, 0, 0, 10000];
        for num in identity {
            buf.extend_from_slice(&num.to_le_bytes());
            buf.extend_from_slice(&10000i32.to_le_bytes());
        }
        buf
    }

    #[test]
    fn parses_synthetic_dcp_and_applies_to_raw_info() {
        let bytes = build_synthetic_dcp();
        let dcp = parse_dcp_bytes(&bytes).expect("应成功解析合成 DCP");
        assert_eq!(dcp.unique_camera_model, "TEST CAM");
        assert_eq!(dcp.profile_name, "Alba Standard");
        assert_eq!(dcp.calibration_illuminant_1, Some(17));
        assert_eq!(
            dcp.color_matrix_1,
            Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        );

        let mut raw = RawInfo::default();
        dcp.apply_to_raw_info(&mut raw);
        assert_eq!(raw.color_matrix_1, dcp.color_matrix_1);
        assert_eq!(raw.calibration_illuminant_1, Some(17));
    }

    #[test]
    fn parses_installed_nikon_z7_2_dcp_if_present() {
        if let Some(dcp) = discover_dcp_for_camera("NIKON Z 7_2", &[]) {
            assert!(dcp.color_matrix_1.is_some());
            assert!(dcp.color_matrix_2.is_some());
            assert!(dcp.forward_matrix_1.is_some());
            assert!(!dcp.profile_name.is_empty());
        }
    }
}
