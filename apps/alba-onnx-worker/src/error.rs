//! `alba-onnx-worker` 统一错误类型定义。

use std::path::PathBuf;
use thiserror::Error;

/// ONNX 推理子进程与宿主管家错误。
#[derive(Debug, Error)]
pub enum WorkerError {
    /// 未找到动态加载所需的 `onnxruntime.dll`（或平台对应动态库）。
    #[error(
        "未找到 ONNX Runtime 动态库（期望 `onnxruntime.dll`）。\
         已检索路径：{searched}。\n\
         处理指引：\n\
         1) 请从 https://github.com/microsoft/onnxruntime/releases 下载对应版本的 onnxruntime（CPU 或 CUDA/DirectML 版）；\n\
         2) 将 `onnxruntime.dll` 放到 `alba-onnx-worker.exe` 同级目录，或设置环境变量 `ORT_DYLIB_PATH`，或传入 `--ort-dylib <路径>`；\n\
         3) 如仅需纯 CPU 推理，也可放置官方 CPU 版 `onnxruntime.dll` 并传入 `--device cpu`。"
    )]
    MissingOrtDylib {
        /// 已尝试查找的候选路径摘要。
        searched: String,
    },

    /// 未找到请求使用的 `.onnx` 模型文件。
    #[error(
        "未找到模型文件 `{path}`（模型标识：{model_id}）。\n\
         处理指引：请运行 `alba-onnx-worker model-manifest` 查看宽松许可模型下载清单与 SHA-256 校验规范，下载后放置到目标路径。"
    )]
    MissingModelFile {
        /// 模型标识。
        model_id: String,
        /// 期望的文件路径。
        path: PathBuf,
    },

    /// SHA-256 校验不匹配。
    #[error("模型文件 `{path}` SHA-256 校验失败：期望 `{expected}`，实际 `{actual}`")]
    Sha256Mismatch {
        /// 文件路径。
        path: PathBuf,
        /// 期望摘要。
        expected: String,
        /// 实际摘要。
        actual: String,
    },

    /// PrefLUT 260 字节画像编解码错误。
    #[error("PrefLUT 画像格式非法：{0}")]
    InvalidProfile(String),

    /// 3D LUT 数据或 `.cube` 文件非法。
    #[error("3D LUT 数据非法：{0}")]
    InvalidLut(String),

    /// 图像读写、缩放或蒙版尺寸参数非法。
    #[error("图像处理失败：{0}")]
    ImageError(String),

    /// ONNX Runtime 初始化、会话构建或推理执行失败。
    #[error("ONNX Runtime 执行失败：{0}")]
    OrtRuntime(String),

    /// 请求参数或协议报文非法。
    #[error("协议参数非法：{0}")]
    Protocol(String),

    /// 子进程启动、Win32 Job Object 绑定或通信失败。
    #[error("子进程托管失败：{0}")]
    Launcher(String),

    /// 子进程推理超时并已触发强制清理。
    #[error("子进程推理超时（>{timeout_ms} ms），已通过进程组/Job Object 强制终止并回收显存")]
    Timeout {
        /// 超时阈值（毫秒）。
        timeout_ms: u64,
    },

    /// 底层文件或管道 I/O 错误。
    #[error("I/O 错误：{0}")]
    Io(#[from] std::io::Error),
}

/// 统一返回类型。
pub type WorkerResult<T> = std::result::Result<T, WorkerError>;
