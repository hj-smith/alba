//! `alba-onnx-worker`：Alba（晨曦）短命 GPU/CPU ONNX 批推理子进程与宿主管家库。
//!
//! 架构守则：
//! - 主进程常驻 0 MB AI 显存；需要批量 GPU ONNX 推理时通过 [`launcher::WorkerLauncher`] 按需拉起本进程；
//! - Windows 下以 `CREATE_NO_WINDOW` + Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) 托管；
//! - 任务完成或空闲超时立即退出，由操作系统 100% 物理回收 RTX 3090 VRAM；
//! - 零 C++/Clang 静态编译依赖（`ort = "=2.0.0-rc.15"` 的 `load-dynamic` 特性），缺 DLL/模型时优雅指引并支持 CPU 降级。

pub mod error;
pub mod guided_filter;
pub mod launcher;
pub mod lut;
pub mod manifest;
pub mod protocol;
pub mod runtime;

use std::thread;
use std::time::Duration;

use crate::error::WorkerError;
use crate::manifest::builtin_model_manifest;
use crate::protocol::{WorkerPayload, WorkerRequest, WorkerResponse};

/// 统一分发处理一条协议请求并返回结构化响应信封。
pub fn dispatch_request(req: WorkerRequest) -> (WorkerResponse, bool) {
    match req {
        WorkerRequest::Ping => (
            WorkerResponse::Ok {
                payload: WorkerPayload::Pong {
                    pid: std::process::id(),
                },
            },
            false,
        ),
        WorkerRequest::ModelManifest => (
            WorkerResponse::Ok {
                payload: WorkerPayload::ModelManifest(builtin_model_manifest()),
            },
            false,
        ),
        WorkerRequest::EmbedSiglip(r) => (
            wrap_result(runtime::run_embed_siglip(&r).map(WorkerPayload::EmbedSiglip)),
            false,
        ),
        WorkerRequest::SegmentMask(r) => (
            wrap_result(runtime::run_segment_mask(&r).map(WorkerPayload::SegmentMask)),
            false,
        ),
        WorkerRequest::PredictLut(r) => (
            wrap_result(runtime::run_predict_lut(&r).map(WorkerPayload::PredictLut)),
            false,
        ),
        WorkerRequest::SleepForTest { duration_ms } => {
            thread::sleep(Duration::from_millis(duration_ms));
            (
                WorkerResponse::Ok {
                    payload: WorkerPayload::Slept { duration_ms },
                },
                false,
            )
        }
        WorkerRequest::Shutdown => (
            WorkerResponse::Ok {
                payload: WorkerPayload::Bye,
            },
            true,
        ),
    }
}

fn wrap_result(res: Result<WorkerPayload, WorkerError>) -> WorkerResponse {
    match res {
        Ok(payload) => WorkerResponse::Ok { payload },
        Err(err) => {
            let code = match &err {
                WorkerError::MissingOrtDylib { .. } => "missing_ort_dylib",
                WorkerError::MissingModelFile { .. } => "missing_model_file",
                WorkerError::Sha256Mismatch { .. } => "sha256_mismatch",
                WorkerError::InvalidProfile(_) => "invalid_profile",
                WorkerError::InvalidLut(_) => "invalid_lut",
                WorkerError::ImageError(_) => "image_error",
                WorkerError::OrtRuntime(_) => "ort_runtime_error",
                WorkerError::Protocol(_) => "protocol_error",
                WorkerError::Launcher(_) => "launcher_error",
                WorkerError::Timeout { .. } => "timeout",
                WorkerError::Io(_) => "io_error",
            };
            WorkerResponse::Err {
                code: code.to_string(),
                message: err.to_string(),
            }
        }
    }
}
