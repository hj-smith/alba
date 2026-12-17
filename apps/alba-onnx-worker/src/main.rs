//! `alba-onnx-worker` 命令行与 JSON-Lines 短命推理服务入口。

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};

use alba_onnx_worker::dispatch_request;
use alba_onnx_worker::manifest::builtin_model_manifest;
use alba_onnx_worker::protocol::{
    DevicePreference, EmbedSiglipRequest, LutModelKind, MaskTarget, PredictLutRequest,
    SegmentMaskRequest, SegmentModelKind, WorkerRequest, WorkerResponse,
};

/// Alba（晨曦）短命 GPU/CPU ONNX 推理子进程。
#[derive(Debug, Parser)]
#[command(name = "alba-onnx-worker", version, about)]
struct Cli {
    /// 可选 `onnxruntime.dll` 显式路径（不传则自动查 ORT_DYLIB_PATH 与可执行文件同目录）。
    #[arg(long, global = true)]
    ort_dylib: Option<PathBuf>,

    /// 执行设备偏好（默认 auto：CUDA -> DirectML -> CPU 自动降级）。
    #[arg(long, value_enum, default_value_t = CliDevice::Auto, global = true)]
    device: CliDevice,

    /// 子命令。
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliDevice {
    Auto,
    Cuda,
    Directml,
    Cpu,
}

impl From<CliDevice> for DevicePreference {
    fn from(value: CliDevice) -> Self {
        match value {
            CliDevice::Auto => Self::Auto,
            CliDevice::Cuda => Self::Cuda,
            CliDevice::Directml => Self::DirectMl,
            CliDevice::Cpu => Self::Cpu,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSegmentModel {
    BirefnetLite,
    SegformerB0,
}

impl From<CliSegmentModel> for SegmentModelKind {
    fn from(value: CliSegmentModel) -> Self {
        match value {
            CliSegmentModel::BirefnetLite => Self::BirefnetLite,
            CliSegmentModel::SegformerB0 => Self::SegformerB0,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMaskTarget {
    Subject,
    Sky,
    Mountain,
    Vegetation,
    Water,
    Building,
}

impl From<CliMaskTarget> for MaskTarget {
    fn from(value: CliMaskTarget) -> Self {
        match value {
            CliMaskTarget::Subject => Self::Subject,
            CliMaskTarget::Sky => Self::Sky,
            CliMaskTarget::Mountain => Self::Mountain,
            CliMaskTarget::Vegetation => Self::Vegetation,
            CliMaskTarget::Water => Self::Water,
            CliMaskTarget::Building => Self::Building,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliLutModel {
    FedpaieClut,
    PreflutQuery,
}

impl From<CliLutModel> for LutModelKind {
    fn from(value: CliLutModel) -> Self {
        match value {
            CliLutModel::FedpaieClut => Self::FedpaieClut,
            CliLutModel::PreflutQuery => Self::PreflutQuery,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// 批量计算 768-D SigLIP-2 视觉嵌入。
    EmbedSiglip {
        /// `siglip2` ONNX 模型路径。
        #[arg(long)]
        model: PathBuf,
        /// 模型输入边长（像素，默认 384）。
        #[arg(long, default_value_t = 384)]
        input_size_px: u32,
        /// 待计算嵌入的一张或多张图像路径。
        #[arg(required = true)]
        images: Vec<PathBuf>,
    },

    /// 运行 BiRefNet-lite / SegFormer-B0 语义蒙版推理 + 纯 Rust 引导滤波全分辨率保边上采样。
    SegmentMask {
        /// 输入图像路径。
        #[arg(long)]
        image: PathBuf,
        /// 分割 ONNX 模型路径。
        #[arg(long)]
        model: PathBuf,
        /// 输出全分辨率蒙版 PNG 路径。
        #[arg(long)]
        output: PathBuf,
        /// 分割模型类型。
        #[arg(long, value_enum, default_value_t = CliSegmentModel::BirefnetLite)]
        model_kind: CliSegmentModel,
        /// 目标语义类别。
        #[arg(long, value_enum, default_value_t = CliMaskTarget::Subject)]
        target: CliMaskTarget,
        /// 模型推理输入边长（默认 512）。
        #[arg(long, default_value_t = 512)]
        input_size_px: u32,
        /// 引导滤波窗口半径（像素，默认 8）。
        #[arg(long, default_value_t = 8)]
        guided_radius_px: usize,
        /// 引导滤波正则项 eps（默认 1e-4）。
        #[arg(long, default_value_t = 1e-4)]
        guided_eps: f32,
    },

    /// 运行 FedPAIE CLUT 或 PrefLUT Query 解码器预测 17³/33³ 3D LUT 与推荐强度 s。
    PredictLut {
        /// 查询图像路径。
        #[arg(long)]
        image: PathBuf,
        /// ONNX 模型路径（`fedpaie_clut_enhancer.onnx` 或 `preflut_query_decoder.onnx`）。
        #[arg(long)]
        model: PathBuf,
        /// 输出 `.cube` 路径。
        #[arg(long)]
        output: PathBuf,
        /// LUT 模型类型。
        #[arg(long, value_enum, default_value_t = CliLutModel::FedpaieClut)]
        model_kind: CliLutModel,
        /// 导出 `.cube` 网格尺寸（17 或 33，默认 33）。
        #[arg(long, default_value_t = 33)]
        target_lut_size: usize,
        /// 可选 PrefLUT 260 字节画像十六进制文本（520 hex 字符）。
        #[arg(long)]
        profile_260b_hex: Option<String>,
        /// 可选手动覆盖强度 `[0, 1]`。
        #[arg(long)]
        strength_override: Option<f32>,
    },

    /// 检查 ONNX Runtime 和模型文件，逐一显示 SHA-256 状态。
    Status {
        #[arg(long, default_value = "models")]
        models_dir: PathBuf,
    },
    /// 下载并校验清单里的公开模型。个性化模型由本地训练器提供。
    SetupModels {
        #[arg(long, default_value = "models")]
        models_dir: PathBuf,
        /// 仅安装指定 model_id。
        #[arg(long)]
        model_id: Option<String>,
    },
    /// 输出内置支持的全部宽松许可 ONNX 模型下载清单与 SHA-256 校验规范。
    ModelManifest {
        /// 输出紧凑单行 JSON（默认美化多行 JSON）。
        #[arg(long)]
        compact: bool,
    },

    /// 标准 JSON-Lines 批处理短命服务模式（供宿主管家管道调用，空闲超时或 EOF 立刻退出释放显存）。
    ServeJsonl {
        /// 空闲自动退出超时（毫秒，默认 15,000 ms）。
        #[arg(long, default_value_t = 15_000)]
        idle_timeout_ms: u64,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let device: DevicePreference = cli.device.into();

    match cli.command {
        Commands::Status { models_dir } => model_status(&models_dir, cli.ort_dylib.as_deref()),
        Commands::SetupModels {
            models_dir,
            model_id,
        } => {
            setup_models(&models_dir, model_id.as_deref())?;
            model_status(&models_dir, cli.ort_dylib.as_deref())
        }
        Commands::ModelManifest { compact } => {
            let manifest = builtin_model_manifest();
            let text = if compact {
                serde_json::to_string(&manifest)?
            } else {
                serde_json::to_string_pretty(&manifest)?
            };
            println!("{text}");
            Ok(())
        }
        Commands::EmbedSiglip {
            model,
            input_size_px,
            images,
        } => {
            let req = WorkerRequest::EmbedSiglip(EmbedSiglipRequest {
                image_paths: images,
                model_path: model,
                input_size_px,
                ort_dylib_path: cli.ort_dylib,
                device,
                extra: Default::default(),
            });
            run_single_cli_request(req)
        }
        Commands::SegmentMask {
            image,
            model,
            output,
            model_kind,
            target,
            input_size_px,
            guided_radius_px,
            guided_eps,
        } => {
            let req = WorkerRequest::SegmentMask(SegmentMaskRequest {
                image_path: image,
                model_path: model,
                output_mask_path: output,
                model_kind: model_kind.into(),
                target: target.into(),
                input_size_px,
                guided_radius_px,
                guided_eps,
                ort_dylib_path: cli.ort_dylib,
                device,
                extra: Default::default(),
            });
            run_single_cli_request(req)
        }
        Commands::PredictLut {
            image,
            model,
            output,
            model_kind,
            target_lut_size,
            profile_260b_hex,
            strength_override,
        } => {
            let req = WorkerRequest::PredictLut(PredictLutRequest {
                image_path: image,
                model_path: model,
                output_cube_path: output,
                model_kind: model_kind.into(),
                target_lut_size,
                profile_260b_hex,
                strength_override,
                ort_dylib_path: cli.ort_dylib,
                device,
                extra: Default::default(),
            });
            run_single_cli_request(req)
        }
        Commands::ServeJsonl { idle_timeout_ms } => run_jsonl_loop(idle_timeout_ms),
    }
}

fn run_single_cli_request(req: WorkerRequest) -> Result<()> {
    let (resp, _) = dispatch_request(req);
    let json = serde_json::to_string_pretty(&resp)?;
    println!("{json}");
    match resp {
        WorkerResponse::Ok { .. } => Ok(()),
        WorkerResponse::Err { code, message } => {
            anyhow::bail!("[{code}] {message}")
        }
    }
}

fn run_jsonl_loop(idle_timeout_ms: u64) -> Result<()> {
    let (tx, rx) = mpsc::channel::<io::Result<Option<String>>>();
    thread::spawn(move || {
        let stdin = io::stdin();
        let mut lock = stdin.lock();
        loop {
            let mut line = String::new();
            match lock.read_line(&mut line) {
                Ok(0) => {
                    let _ = tx.send(Ok(None));
                    break;
                }
                Ok(_) => {
                    if tx.send(Ok(Some(line))).is_err() {
                        break;
                    }
                }
                Err(err) => {
                    let _ = tx.send(Err(err));
                    break;
                }
            }
        }
    });

    let stdout = io::stdout();
    let mut out = stdout.lock();
    let timeout = Duration::from_millis(idle_timeout_ms.max(100));

    loop {
        match rx.recv_timeout(timeout) {
            Ok(Ok(Some(raw_line))) => {
                let trimmed = raw_line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let (resp, should_exit) = match serde_json::from_str::<WorkerRequest>(trimmed) {
                    Ok(req) => dispatch_request(req),
                    Err(e) => (
                        WorkerResponse::Err {
                            code: "protocol_error".to_string(),
                            message: format!("无法解析 JSON-Lines 请求: {e}"),
                        },
                        false,
                    ),
                };
                let encoded = serde_json::to_string(&resp).context("序列化响应失败")?;
                writeln!(out, "{encoded}")?;
                out.flush()?;
                if should_exit {
                    break;
                }
            }
            Ok(Ok(None)) | Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => {
                // EOF 或空闲超时：立刻退出以让 OS 100% 物理回收全部显存
                break;
            }
            Ok(Err(err)) => {
                return Err(err.into());
            }
        }
    }

    Ok(())
}

fn model_status(dir: &Path, dylib: Option<&Path>) -> Result<()> {
    use alba_onnx_worker::{manifest::compute_file_sha256, runtime};
    match runtime::resolve_ort_dylib(dylib) {
        Ok(path) if path.is_file() => println!("ONNX Runtime 已找到 {}", path.display()),
        _ => println!(
            "未找到 {}，请将匹配本机架构的 ONNX Runtime 动态库放到程序旁，或用 --ort-dylib 指定路径。",
            runtime::default_ort_dylib_filename()
        ),
    }
    let mut missing = 0;
    for model in builtin_model_manifest().models {
        let local = model.download_url.starts_with("local://");
        let path = if local {
            dir.join("personalized")
        } else {
            dir.to_owned()
        }
        .join(&model.filename);
        if !path.is_file() {
            println!(
                "{} 缺失 {}{}",
                model.model_id,
                path.display(),
                if local {
                    "（本地训练或插件提供）"
                } else {
                    ""
                }
            );
            if !local {
                missing += 1;
            }
            continue;
        }
        let actual = compute_file_sha256(&path)?;
        let expected = match model.sha256 {
            Some(hash) => Some(hash),
            None => {
                let side = path.with_extension("onnx.sha256");
                let metrics = path.with_file_name("metrics.json");
                if side.is_file() {
                    std::fs::read_to_string(side)?
                        .split_whitespace()
                        .next()
                        .map(str::to_owned)
                } else if model.model_id == "fedpaie-clut-enhancer" && metrics.is_file() {
                    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(metrics)?)?;
                    v.pointer("/artifacts/onnx_sha256")
                        .and_then(|v| v.as_str())
                        .map(str::to_owned)
                } else {
                    None
                }
            }
        };
        let status = match expected {
            Some(expected) if expected.eq_ignore_ascii_case(&actual) => "校验通过",
            Some(_) => {
                missing += 1;
                "校验失败，请移走损坏的文件后重新安装"
            }
            None => "已计算，缺少可比对的 .onnx.sha256",
        };
        println!("{} {status} SHA-256 {actual}", model.model_id);
    }
    if missing > 0 {
        println!(
            "请执行 alba-onnx-worker setup-models --models-dir \"{}\" 安装公开模型。",
            dir.display()
        );
    }
    Ok(())
}

fn setup_models(dir: &Path, selected: Option<&str>) -> Result<()> {
    use alba_onnx_worker::manifest::verify_file_sha256;
    let manifest = builtin_model_manifest();
    if let Some(id) = selected
        && !manifest.models.iter().any(|m| m.model_id == id)
    {
        anyhow::bail!("未找到模型 {id}，请用 model-manifest 查看清单");
    }
    std::fs::create_dir_all(dir)?;
    for model in manifest
        .models
        .into_iter()
        .filter(|m| selected.is_none_or(|id| m.model_id == id))
    {
        let Some(hash) = model.sha256 else {
            if selected.is_some() {
                anyhow::bail!(
                    "{} 是个性化模型，请由 alba-trainer 或本地插件提供",
                    model.model_id
                );
            }
            continue;
        };
        let dst = dir.join(&model.filename);
        if dst.exists() {
            verify_file_sha256(&dst, &hash).context("已存在文件校验失败，未覆盖原文件")?;
            continue;
        }
        let part = dir.join(format!(".{}.{}.part", model.filename, std::process::id()));
        let file = std::fs::File::create_new(&part)?;
        println!(
            "正在下载 {}（约 {:.1} MiB）",
            model.model_id, model.approx_size_mib
        );
        let result = (|| -> Result<()> {
            let status = std::process::Command::new("curl")
                .args([
                    "--disable",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "1200",
                ])
                .arg(&model.download_url)
                .stdout(file)
                .status()
                .context("无法启动 curl，请先安装 curl")?;
            anyhow::ensure!(status.success(), "下载 {} 失败：{status}", model.model_id);
            verify_file_sha256(&part, &hash)?;
            std::fs::hard_link(&part, &dst)?;
            Ok(())
        })();
        let cleanup = std::fs::remove_file(&part);
        result?;
        cleanup?;
    }
    Ok(())
}
