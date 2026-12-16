//! 标准 JSON-Lines 与单次批处理 CLI 通信协议定义。
//!
//! 所有持久化/跨进程结构均携带 `#[serde(default)]` 与 `#[serde(flatten)] extra`，
//! 保证未来增字段时旧版本无损透传、向后兼容。

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::manifest::ModelManifestEntry;

/// 未知扩展字段容器。
pub type ExtraMap = BTreeMap<String, serde_json::Value>;

/// 执行设备偏好。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DevicePreference {
    /// 优先 CUDA，其次 DirectML，最后自动降级 CPU。
    #[default]
    Auto,
    /// 优先 CUDA，不可用时自动降级 CPU。
    Cuda,
    /// 优先 DirectML，不可用时自动降级 CPU。
    DirectMl,
    /// 强制纯 CPU Execution Provider（0 MB 显存）。
    Cpu,
}

/// 语义与主体分割模型类别。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentModelKind {
    /// 主体精抠（BiRefNet-lite，MIT）。
    BirefnetLite,
    /// 自然风光语义分割（SegFormer-B0，MIT，输出天空/山体/植被/水体/建筑软蒙版）。
    SegformerB0,
}

/// 语义目标蒙版选择器。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskTarget {
    /// 前景主体（BiRefNet-lite）。
    Subject,
    /// 天空（SegFormer-B0 ADE20K 类别 2）。
    Sky,
    /// 山体（SegFormer-B0 ADE20K 类别 16）。
    Mountain,
    /// 植被/树木/草地（SegFormer-B0 ADE20K 类别 4, 9, 17）。
    Vegetation,
    /// 水体/河流/湖泊/海（SegFormer-B0 ADE20K 类别 21, 26, 60, 128）。
    Water,
    /// 建筑（SegFormer-B0 ADE20K 类别 1, 25）。
    Building,
}

/// 自适应 3D LUT 模型类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LutModelKind {
    /// FedPAIE 紧凑 20-基 CLUT 残差增强器（Apache-2.0，输出 20 维基权重）。
    FedpaieClut,
    /// PrefLUT 查询条件化 17³ 残差 LUT 解码器（输入 260 字节画像 + 查询图）。
    PreflutQuery,
}

/// 批量 SigLIP-2 视觉嵌入请求。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EmbedSiglipRequest {
    /// 待提取嵌入的图像路径列表。
    pub image_paths: Vec<PathBuf>,
    /// `siglip2` 视觉编码器 `.onnx` 模型路径。
    pub model_path: PathBuf,
    /// 可选输入边长（像素，默认 384）。
    pub input_size_px: u32,
    /// 可选动态库路径。
    pub ort_dylib_path: Option<PathBuf>,
    /// 执行设备偏好。
    pub device: DevicePreference,
    /// 未知扩展字段。
    #[serde(flatten)]
    pub extra: ExtraMap,
}

/// 单张图像的 768-D SigLIP-2 视觉嵌入结果。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageEmbedding {
    /// 源图像路径。
    pub image_path: PathBuf,
    /// L2 归一化后的视觉特征向量（SigLIP-2 Base 为 768 维）。
    pub embedding: Vec<f32>,
    /// 向量维度。
    pub dim: usize,
}

/// 批量 SigLIP-2 响应。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedSiglipResponse {
    /// 实际使用的执行提供程序名称（如 `CUDAExecutionProvider` / `CPUExecutionProvider`）。
    pub execution_provider: String,
    /// 总耗时（毫秒）。
    pub elapsed_ms: f64,
    /// 各图像嵌入结果。
    pub items: Vec<ImageEmbedding>,
}

/// 语义蒙版推理与引导滤波保边上采样请求。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SegmentMaskRequest {
    /// 输入源图像路径。
    pub image_path: PathBuf,
    /// ONNX 分割模型路径。
    pub model_path: PathBuf,
    /// 输出全分辨率单通道 8-bit 蒙版 PNG 路径。
    pub output_mask_path: PathBuf,
    /// 分割模型类别。
    pub model_kind: SegmentModelKind,
    /// 目标语义类别。
    pub target: MaskTarget,
    /// 模型推理输入边长（默认 512）。
    pub input_size_px: u32,
    /// 引导滤波窗口半径（像素，默认 8）。
    pub guided_radius_px: usize,
    /// 引导滤波正则项 eps（默认 1e-4）。
    pub guided_eps: f32,
    /// 可选动态库路径。
    pub ort_dylib_path: Option<PathBuf>,
    /// 执行设备偏好。
    pub device: DevicePreference,
    /// 未知扩展字段。
    #[serde(flatten)]
    pub extra: ExtraMap,
}

impl Default for SegmentMaskRequest {
    fn default() -> Self {
        Self {
            image_path: PathBuf::new(),
            model_path: PathBuf::new(),
            output_mask_path: PathBuf::new(),
            model_kind: SegmentModelKind::BirefnetLite,
            target: MaskTarget::Subject,
            input_size_px: 512,
            guided_radius_px: 8,
            guided_eps: 1e-4,
            ort_dylib_path: None,
            device: DevicePreference::Auto,
            extra: ExtraMap::new(),
        }
    }
}

/// 语义蒙版响应。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentMaskResponse {
    /// 实际使用的执行提供程序。
    pub execution_provider: String,
    /// 输出蒙版路径。
    pub output_mask_path: PathBuf,
    /// 全分辨率宽度（像素）。
    pub width_px: u32,
    /// 全分辨率高度（像素）。
    pub height_px: u32,
    /// 蒙版覆盖率均值 `[0, 1]`。
    pub mean_coverage: f32,
    /// 总耗时（毫秒）。
    pub elapsed_ms: f64,
}

/// 自适应 3D LUT 预测请求。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PredictLutRequest {
    /// 查询图像路径。
    pub image_path: PathBuf,
    /// ONNX 模型路径（`fedpaie_clut_enhancer.onnx` 或 `preflut_query_decoder.onnx`）。
    pub model_path: PathBuf,
    /// 输出 `.cube` 路径。
    pub output_cube_path: PathBuf,
    /// LUT 模型类型。
    pub model_kind: LutModelKind,
    /// 目标导出 LUT 网格尺寸（17 或 33，默认 33）。
    pub target_lut_size: usize,
    /// PrefLUT 260 字节紧凑画像的十六进制字符串（520 个十六进制字符，PreflutQuery 时可选/推荐传入）。
    pub profile_260b_hex: Option<String>,
    /// 可选手动覆盖强度 `[0, 1]`；不传则使用模型预测强度。
    pub strength_override: Option<f32>,
    /// 可选动态库路径。
    pub ort_dylib_path: Option<PathBuf>,
    /// 执行设备偏好。
    pub device: DevicePreference,
    /// 未知扩展字段。
    #[serde(flatten)]
    pub extra: ExtraMap,
}

impl Default for PredictLutRequest {
    fn default() -> Self {
        Self {
            image_path: PathBuf::new(),
            model_path: PathBuf::new(),
            output_cube_path: PathBuf::new(),
            model_kind: LutModelKind::FedpaieClut,
            target_lut_size: 33,
            profile_260b_hex: None,
            strength_override: None,
            ort_dylib_path: None,
            device: DevicePreference::Auto,
            extra: ExtraMap::new(),
        }
    }
}

/// 自适应 3D LUT 预测响应。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictLutResponse {
    /// 实际使用的执行提供程序。
    pub execution_provider: String,
    /// 输出 `.cube` 文件路径。
    pub output_cube_path: PathBuf,
    /// 输出 LUT 尺寸（17 或 33）。
    pub lut_size: usize,
    /// 推荐编辑强度 `s ∈ [0, 1]`。
    pub recommended_strength: f32,
    /// 若为 FedPAIE 模型，返回预测的 20 维基 LUT 系数。
    pub basis_weights: Option<Vec<f32>>,
    /// 总耗时（毫秒）。
    pub elapsed_ms: f64,
}

/// 模型清单响应。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifestResponse {
    /// 清单规范版本。
    pub schema_version: u32,
    /// 内置支持的全部宽松许可 ONNX 模型。
    pub models: Vec<ModelManifestEntry>,
}

/// JSON-Lines 请求信封。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "kebab-case")]
pub enum WorkerRequest {
    /// 存活探测。
    Ping,
    /// 返回内置支持的 ONNX 模型清单与校验规范。
    ModelManifest,
    /// 批量 SigLIP-2 视觉嵌入。
    EmbedSiglip(EmbedSiglipRequest),
    /// 语义/主体蒙版与引导滤波保边上采样。
    SegmentMask(SegmentMaskRequest),
    /// 自适应 3D LUT 预测。
    PredictLut(PredictLutRequest),
    /// 测试或诊断用可控休眠（毫秒），用于宿主管家超时与 Job Object 清理验证。
    SleepForTest {
        /// 休眠时长（毫秒）。
        duration_ms: u64,
    },
    /// 主动优雅退出子进程以立刻释放 OS/GPU 资源。
    Shutdown,
}

/// JSON-Lines 响应信封。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WorkerResponse {
    /// 请求执行成功。
    Ok {
        /// 对应请求结果载荷。
        payload: WorkerPayload,
    },
    /// 请求执行失败（携带完整可读错误与处理指引）。
    Err {
        /// 错误码标识。
        code: String,
        /// 可读错误说明。
        message: String,
    },
}

/// 成功响应载荷。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum WorkerPayload {
    /// 存活响应（携带子进程 PID）。
    Pong {
        /// 子进程操作系统 PID。
        pid: u32,
    },
    /// 模型清单响应。
    ModelManifest(ModelManifestResponse),
    /// SigLIP-2 嵌入响应。
    EmbedSiglip(EmbedSiglipResponse),
    /// 语义蒙版响应。
    SegmentMask(SegmentMaskResponse),
    /// 3D LUT 预测响应。
    PredictLut(PredictLutResponse),
    /// 测试休眠完成。
    Slept {
        /// 实际休眠毫秒数。
        duration_ms: u64,
    },
    /// 已收到退出指令。
    Bye,
}
