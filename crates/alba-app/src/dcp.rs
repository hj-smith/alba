//! 纯 Rust Adobe `.dcp`（DNG Camera Profile）二进制解析与本机自动发现。
//!
//! 绝不向代码仓打包任何商业 `.dcp` 文件；仅按用户授权读取本机已安装的通用 DNG 相机配置文件，
//! 严格解析公开 DNG TIFF 规范标签（ColorMatrix1/2、ForwardMatrix1/2、CalibrationIlluminant1/2、
//! UniqueCameraModel、ProfileName、ProfileToneCurve 等）。

use std::path::{Path, PathBuf};

use alba_model::{AlbaError, DcpTable, RawInfo, Result};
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
    /// 配置文件提供的曝光补偿（EV）
    #[serde(default)]
    pub baseline_exposure_ev: Option<f32>,
    /// DNG 配置文件内置色调曲线控制点（输入, 输出）
    pub tone_curve: Vec<[f32; 2]>,
    #[serde(default)]
    pub hue_sat_maps: [DcpTable; 2],
    #[serde(default)]
    pub look_table: DcpTable,
}

impl DcpProfile {
    pub(crate) fn apply_render_tags(&self, info: &mut RawInfo) {
        // 机身基线曝光属于底片，配置偏移与 HSV 表必须整套替换。
        for key in [
            "dcp_baseline_exposure_ev",
            "dcp_tone_curve",
            "dcp_camera_render",
            "dcp_illuminants",
            "dcp_hsm1",
            "dcp_hsm2",
            "dcp_look",
        ] {
            info.extra.remove(key);
        }
        for (key, table) in [
            ("dcp_hsm1", &self.hue_sat_maps[0]),
            ("dcp_hsm2", &self.hue_sat_maps[1]),
            ("dcp_look", &self.look_table),
        ] {
            if table.valid() {
                info.extra.insert(key.into(), serde_json::json!(table));
            }
        }
        if self.hue_sat_maps[0].valid() {
            info.extra.insert(
                "dcp_illuminants".into(),
                serde_json::json!([
                    self.calibration_illuminant_1.unwrap_or(17),
                    self.calibration_illuminant_2.unwrap_or(21)
                ]),
            );
        }
        if self.profile_name.eq_ignore_ascii_case("Camera Standard") && !self.tone_curve.is_empty()
        {
            info.extra
                .insert("dcp_camera_render".into(), serde_json::json!(true));
        }
        if info.model == "NIKON Z 7_2" {
            info.extra
                .insert("capture_detail".into(), serde_json::json!(true));
        }
        if let Some(ev) = self.baseline_exposure_ev {
            info.extra
                .insert("dcp_baseline_exposure_ev".into(), serde_json::json!(ev));
        }
        if !self.tone_curve.is_empty() {
            info.extra
                .insert("dcp_tone_curve".into(), serde_json::json!(self.tone_curve));
        }
    }

    /// 将 `.dcp` 矩阵补齐或覆盖到 [`RawInfo`] 上（保留原传感器尺寸与黑白电平）。
    pub fn apply_to_raw_info(&self, info: &mut RawInfo) {
        self.apply_render_tags(info);
        if self.color_matrix_1.is_some() || self.color_matrix_2.is_some() {
            info.color_matrix_1 = self.color_matrix_1;
            info.color_matrix_2 = self.color_matrix_2;
            info.forward_matrix_1 = self.forward_matrix_1;
            info.forward_matrix_2 = self.forward_matrix_2;
        } else if self.forward_matrix_1.is_some() || self.forward_matrix_2.is_some() {
            info.forward_matrix_1 = self.forward_matrix_1;
            info.forward_matrix_2 = self.forward_matrix_2;
        }
        if self.calibration_illuminant_1.is_some() || self.calibration_illuminant_2.is_some() {
            info.calibration_illuminant_1 = self.calibration_illuminant_1;
            info.calibration_illuminant_2 = self.calibration_illuminant_2;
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
            50937 | 50981 if ty == 4 && count == 3 => {
                let dims = [
                    read_u32(data_off)? as usize,
                    read_u32(data_off + 4)? as usize,
                    read_u32(data_off + 8)? as usize,
                ];
                if tag == 50937 {
                    for m in &mut profile.hue_sat_maps {
                        m.dims = dims;
                    }
                } else {
                    profile.look_table.dims = dims;
                }
            }
            50938 | 50939 | 50982 if ty == 11 && count.is_multiple_of(3) => {
                let table = if tag == 50982 {
                    &mut profile.look_table
                } else {
                    &mut profile.hue_sat_maps[(tag - 50938) as usize]
                };
                for i in (data_off..data_off + total_bytes).step_by(12) {
                    let v = [read_f32(i)?, read_f32(i + 4)?, read_f32(i + 8)?];
                    if !v.iter().all(|x| x.is_finite()) {
                        return Err(AlbaError::Decode("DCP HSV 表包含非法浮点值".into()));
                    }
                    table.data.push(v);
                }
            }
            51107 | 51108 if ty == 4 && count == 1 => {
                let srgb = read_u32(data_off)? == 1;
                if tag == 51107 {
                    for m in &mut profile.hue_sat_maps {
                        m.srgb = srgb;
                    }
                } else {
                    profile.look_table.srgb = srgb;
                }
            }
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
            // BaselineExposure 与 DCP 的 BaselineExposureOffset（SRATIONAL）
            50730 | 51109 if ty == 10 && count == 1 => {
                let den = read_i32(data_off + 4)?;
                if den != 0 {
                    profile.baseline_exposure_ev = Some(
                        profile.baseline_exposure_ev.unwrap_or_default()
                            + read_i32(data_off)? as f32 / den as f32,
                    );
                }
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

    for table in profile.hue_sat_maps.iter().chain([&profile.look_table]) {
        if !table.data.is_empty() && !table.valid() {
            return Err(AlbaError::Decode("DCP HSV 表维度与数据长度不符".into()));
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
    let lower = name.trim().to_ascii_lowercase();
    let name = [
        "nikon",
        "canon",
        "sony",
        "fujifilm",
        "hasselblad",
        "panasonic",
        "leica",
        "olympus",
        "pentax",
        "dji",
    ]
    .iter()
    .find_map(|brand| {
        lower
            .strip_prefix(brand)
            .filter(|s| s.starts_with([' ', '_', '-']))
    })
    .unwrap_or(&lower);
    name.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// 优先相机匹配标准，其次 Adobe 标准，其余风格须显式指定。
pub fn discover_dcp_for_camera(camera_model: &str, extra_dirs: &[PathBuf]) -> Option<DcpProfile> {
    discover_named_dcp(camera_model, extra_dirs, None)
}

/// 指定名称时只接受匹配的 ProfileName。
pub fn discover_named_dcp(
    camera_model: &str,
    extra_dirs: &[PathBuf],
    name: Option<&str>,
) -> Option<DcpProfile> {
    let target = normalize_camera_token(camera_model);
    if target.is_empty() {
        return None;
    }

    let mut candidates = Vec::new();
    for dir in extra_dirs {
        collect_dcp_candidates(dir, &target, &mut candidates, 0);
    }
    // Camera Matching 以机型分目录，先按目录名过滤，避免每次冷启动打开数千个文件夹。
    for dir in default_dcp_search_dirs() {
        if dir.ends_with("Camera") {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for e in entries.flatten() {
                    if normalize_camera_token(&e.file_name().to_string_lossy()) == target {
                        collect_dcp_candidates(&e.path(), &target, &mut candidates, 0);
                    }
                }
            }
        } else {
            collect_dcp_candidates(&dir, &target, &mut candidates, 0);
        }
    }
    let preferred = name.unwrap_or("Camera Standard");
    let suffix = preferred.to_ascii_lowercase();
    candidates.sort_by_key(|path| {
        let stem = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .to_ascii_lowercase();
        (!stem.ends_with(&suffix), !stem.ends_with("adobe standard"))
    });
    let mut adobe = None;
    for path in candidates {
        if let Ok(profile) = parse_dcp_file(&path)
            && normalize_camera_token(&profile.unique_camera_model) == target
        {
            if profile.profile_name.eq_ignore_ascii_case(preferred) {
                return Some(profile);
            }
            if name.is_none()
                && adobe.is_none()
                && profile.profile_name.eq_ignore_ascii_case("Adobe Standard")
            {
                adobe = Some(profile);
            }
        }
    }
    adobe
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
        if entry.file_type().is_ok_and(|ty| ty.is_dir()) {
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

    #[test]
    fn nikon_z7ii_profile_priority() {
        assert_eq!(
            normalize_camera_token("NIKON Z 7_2"),
            normalize_camera_token("Z  7-2")
        );
        let adobe = Path::new(
            r"C:\ProgramData\Adobe\CameraRaw\CameraProfiles\Adobe Standard\Nikon Z 7 2 Adobe Standard.dcp",
        );
        if adobe.exists() {
            let p = discover_named_dcp("NIKON Z 7_2", &[], Some("Adobe Standard")).unwrap();
            assert_eq!(p.source_path.as_deref(), Some(adobe));
            assert!(p.hue_sat_maps.iter().all(DcpTable::valid));
        }
        let camera = Path::new(
            r"C:\ProgramData\Adobe\CameraRaw\CameraProfiles\Camera\Nikon Z 7 2\Nikon Z 7 2 Camera Standard.dcp",
        );
        if camera.exists() {
            let p = discover_dcp_for_camera("NIKON Z 7_2", &[]).unwrap();
            assert_eq!(p.source_path.as_deref(), Some(camera));
            assert_eq!(p.look_table.dims, [90, 16, 16]);
            assert!(p.look_table.srgb);
            assert_eq!(p.baseline_exposure_ev, Some(-0.35));
            assert!(!p.tone_curve.is_empty());
        }
    }
    #[test]
    fn replacing_profile_preserves_only_sensor_baseline() {
        let mut raw = RawInfo::default();
        raw.extra
            .insert("baseline_exposure_ev".into(), serde_json::json!(0.5));
        raw.extra.insert("dcp_hsm1".into(), serde_json::json!({}));
        let p = DcpProfile {
            profile_name: "Camera Standard".into(),
            tone_curve: vec![[0., 0.], [1., 1.]],
            baseline_exposure_ev: Some(-0.35),
            ..Default::default()
        };
        p.apply_to_raw_info(&mut raw);
        assert!(!raw.extra.contains_key("dcp_hsm1"));
        DcpProfile::default().apply_to_raw_info(&mut raw);
        assert_eq!(raw.extra["baseline_exposure_ev"], 0.5);
        assert!(!raw.extra.keys().any(|k| k.starts_with("dcp_")));
    }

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
    fn baseline_and_tone_curve_enter_render_metadata() {
        let mut buf = b"IIRC\x08\0\0\0\x02\0".to_vec();
        for (tag, ty, count, off) in [(50730u16, 10u16, 1u32, 38u32), (50940, 11, 4, 46)] {
            buf.extend(tag.to_le_bytes());
            buf.extend(ty.to_le_bytes());
            buf.extend(count.to_le_bytes());
            buf.extend(off.to_le_bytes());
        }
        buf.extend(0u32.to_le_bytes());
        buf.extend((-1i32).to_le_bytes());
        buf.extend(2i32.to_le_bytes());
        for n in [0f32, 0., 1., 0.75] {
            buf.extend(n.to_le_bytes());
        }
        let mut info = RawInfo::default();
        parse_dcp_bytes(&buf).unwrap().apply_to_raw_info(&mut info);
        assert_eq!(info.extra["dcp_baseline_exposure_ev"], -0.5);
        assert_eq!(info.extra["dcp_tone_curve"][1][1], 0.75);
    }

    #[test]
    fn hsv_tables_preserve_axis_order_and_encoding() {
        let mut buf = b"IIRC\x08\0\0\0\x07\0".to_vec();
        for (tag, ty, count, off) in [
            (50937u16, 4u16, 3u32, 98u32),
            (50938, 11, 6, 110),
            (50939, 11, 6, 134),
            (50981, 4, 3, 98),
            (50982, 11, 6, 158),
            (51107, 4, 1, 0),
            (51108, 4, 1, 1),
        ] {
            buf.extend(tag.to_le_bytes());
            buf.extend(ty.to_le_bytes());
            buf.extend(count.to_le_bytes());
            buf.extend(off.to_le_bytes());
        }
        for value in [0u32, 1, 2, 1] {
            buf.extend(value.to_le_bytes());
        }
        for hue in [-2f32, 2., 4.] {
            for x in [0., 1., 1., hue, 1.2, 0.9] {
                buf.extend(x.to_le_bytes());
            }
        }
        let profile = parse_dcp_bytes(&buf).unwrap();
        assert_eq!(profile.hue_sat_maps[0].data[1], [-2., 1.2, 0.9]);
        assert_eq!(profile.hue_sat_maps[1].data[1], [2., 1.2, 0.9]);
        assert!(!profile.hue_sat_maps[0].srgb);
        assert_eq!(profile.look_table.dims, [1, 2, 1]);
        assert_eq!(profile.look_table.data[1], [4., 1.2, 0.9]);
        assert!(profile.look_table.srgb);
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
            if dcp.profile_name == "Adobe Standard" {
                assert!(dcp.hue_sat_maps.iter().all(DcpTable::valid));
                assert!(dcp.look_table.valid());
            }
        }
    }
}
