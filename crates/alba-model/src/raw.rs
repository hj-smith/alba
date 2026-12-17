use serde::{Deserialize, Serialize};

use crate::Extra;

/// 传感器排布。颜色编号：0 = R，1 = G，2 = B（与 DNG CFAPattern 一致）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SensorLayout {
    /// 马赛克阵列：拜耳为 2×2，X-Trans 为 6×6；`colors` 按行优先排列。
    Cfa {
        width: u8,
        height: u8,
        colors: Vec<u8>,
    },
    /// 已去马赛克的线性数据（Linear DNG），每像素 `channels` 个样本。
    Linear { channels: u8 },
}

impl SensorLayout {
    pub fn rggb() -> Self {
        Self::Cfa {
            width: 2,
            height: 2,
            colors: vec![0, 1, 1, 2],
        }
    }

    /// 每像素样本数。
    pub fn samples_per_pixel(&self) -> usize {
        match self {
            Self::Cfa { .. } => 1,
            Self::Linear { channels } => *channels as usize,
        }
    }
}

impl Default for SensorLayout {
    fn default() -> Self {
        Self::rggb()
    }
}

/// 一张 RAW 的元数据：解码器 `probe` 的结果，也存进目录库。
///
/// 数值保持文件原值：电平是传感器码值，矩阵是 DNG 约定的 XYZ→相机 3×3（行优先）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RawInfo {
    pub make: String,
    pub model: String,
    pub lens: Option<String>,
    /// 解码数据的宽高（像素），即 [`SensorFrame::data`] 的尺寸
    pub width: u32,
    pub height: u32,
    /// 有效成像区（上、左、下、右，像素）；`None` 表示整幅有效
    pub active_area: Option<[u32; 4]>,
    pub bits_per_sample: u8,
    pub layout: SensorLayout,
    /// 黑电平，按 CFA 2×2 位置（或线性通道）给出
    pub black_level: [f32; 4],
    /// 白电平（饱和码值）。DNG 取 WhiteLevel 原值；其余由解码器按堆积峰检测给出
    pub white_level: [f32; 4],
    /// 拍摄时白平衡（相机 RGB 中性点）
    pub as_shot_neutral: Option<[f32; 3]>,
    pub color_matrix_1: Option<[f32; 9]>,
    pub color_matrix_2: Option<[f32; 9]>,
    pub forward_matrix_1: Option<[f32; 9]>,
    pub forward_matrix_2: Option<[f32; 9]>,
    /// EXIF LightSource 编码（17 = A 光，21 = D65 …）
    pub calibration_illuminant_1: Option<u16>,
    pub calibration_illuminant_2: Option<u16>,
    /// EXIF 方向 1–8
    pub orientation: u8,
    pub iso: Option<f32>,
    /// 快门时间（秒）
    pub exposure_time_s: Option<f32>,
    pub f_number: Option<f32>,
    pub focal_length_mm: Option<f32>,
    /// EXIF DateTimeOriginal 原文
    pub capture_time: Option<String>,
    /// DNG OpcodeList3 里带 WarpRectilinear（大疆等需要做几何校正）
    pub has_warp_rectilinear: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 解码后的传感器数据（未做任何归一化的原始码值）。
#[derive(Debug, Clone, PartialEq)]
pub struct SensorFrame {
    pub info: RawInfo,
    /// 行优先；长度 = width × height × 每像素样本数
    pub data: Vec<u16>,
}

/// RAW 内嵌的 JPEG 预览（目录浏览与进暗房首帧直接用它）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddedPreview {
    pub width: u32,
    pub height: u32,
    pub jpeg: Vec<u8>,
}

/// DNG 相机配置的 HSV 校正表，饱和度为最内层，依次为色相、明度。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DcpTable {
    pub dims: [usize; 3],
    pub srgb: bool,
    pub data: Vec<[f32; 3]>,
}

impl DcpTable {
    pub fn valid(&self) -> bool {
        let [h, s, v] = self.dims;
        h > 0
            && s >= 2
            && v > 0
            && h.checked_mul(s).and_then(|n| n.checked_mul(v)) == Some(self.data.len())
    }
}
