//! 基于 `ort 2.0.0-rc.15` (`load-dynamic`) 的短命 ONNX 推理引擎实现。
//!
//! 关键工程约束：
//! - 零静态链接 C++/Clang 依赖，运行时动态加载 `onnxruntime.dll`；
//! - 若未安装 `onnxruntime.dll` 或未下载对应 `.onnx` 模型，优雅输出清晰可读指引并支持 CPU 降级；
//! - 由短命子进程独占执行，任务结束或空闲超时进程立刻退出，由 OS 100% 物理回收 VRAM。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::{GrayImage, RgbImage};
use ndarray::{Array2, Array4};
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::value::TensorRef;

use crate::error::{WorkerError, WorkerResult};
use crate::guided_filter::{GuidedFilterParams, upsample_mask_guided};
use crate::lut::{
    FEDPAIE_NUM_BASIS, Lut3D, PREFLUT_PROFILE_DIM, PrefLutCompactProfile, compose_fedpaie_basis_lut,
};
use crate::protocol::{
    DevicePreference, EmbedSiglipRequest, EmbedSiglipResponse, ImageEmbedding, LutModelKind,
    MaskTarget, PredictLutRequest, PredictLutResponse, SegmentMaskRequest, SegmentMaskResponse,
    SegmentModelKind,
};

/// 进程级 ONNX Runtime 环境缓存（`ort::init_from` 仅允许加载动态库一次）。
static ORT_ENV_CACHE: OnceLock<Environment> = OnceLock::new();

/// 返回当前平台的 ONNX Runtime 动态库标准文件名。
pub fn default_ort_dylib_filename() -> &'static str {
    #[cfg(windows)]
    {
        "onnxruntime.dll"
    }
    #[cfg(target_os = "macos")]
    {
        "libonnxruntime.dylib"
    }
    #[cfg(all(not(windows), not(target_os = "macos")))]
    {
        "libonnxruntime.so"
    }
}

/// 按优先级查找 ONNX Runtime 动态库路径：
/// 1) 请求显式传入的 `ort_dylib_path`；
/// 2) 环境变量 `ORT_DYLIB_PATH`；
/// 3) 当前可执行文件所在目录；
/// 4) 当前工作目录。
pub fn resolve_ort_dylib(explicit: Option<&Path>) -> WorkerResult<PathBuf> {
    let mut searched = Vec::new();
    let lib_name = default_ort_dylib_filename();

    if let Some(p) = explicit
        && !p.as_os_str().is_empty()
    {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        searched.push(format!("explicit({})", p.display()));
    }

    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH")
        && !env_path.trim().is_empty()
    {
        let p = PathBuf::from(env_path.trim());
        if p.exists() {
            return Ok(p);
        }
        searched.push(format!("ORT_DYLIB_PATH({})", p.display()));
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let candidate = dir.join(lib_name);
        if candidate.exists() {
            return Ok(candidate);
        }
        searched.push(candidate.display().to_string());
    }

    if let Ok(cwd) = std::env::current_dir() {
        let candidate = cwd.join(lib_name);
        if candidate.exists() {
            return Ok(candidate);
        }
        searched.push(candidate.display().to_string());
    }

    Err(WorkerError::MissingOrtDylib {
        searched: searched.join("; "),
    })
}

/// 检查模型文件是否存在，不存在时返回明确可读指引。
pub fn ensure_model_exists(path: &Path, model_id: &str) -> WorkerResult<()> {
    if path.as_os_str().is_empty() || !path.exists() {
        return Err(WorkerError::MissingModelFile {
            model_id: model_id.to_string(),
            path: path.to_path_buf(),
        });
    }
    Ok(())
}

/// 初始化或获取进程级 `ort::Environment`（动态加载 DLL）。
fn init_ort_env(explicit_dylib: Option<&Path>) -> WorkerResult<Environment> {
    if let Some(env) = ORT_ENV_CACHE.get() {
        return Ok(env.clone());
    }
    let dylib = resolve_ort_dylib(explicit_dylib)?;
    let env = ort::init_from(&dylib)
        .map_err(|e| WorkerError::OrtRuntime(format!("加载 `{}` 失败: {e}", dylib.display())))?
        .with_name("alba-onnx-worker")
        .build()
        .map_err(|e| WorkerError::OrtRuntime(format!("初始化 ORT Environment 失败: {e}")))?;
    let _ = ORT_ENV_CACHE.set(env.clone());
    Ok(env)
}

/// 按设备偏好构建 ONNX Session，并在 GPU EP 不可用时优雅回退至 CPU EP。
fn build_session(
    env: &Environment,
    model_path: &Path,
    device: DevicePreference,
) -> WorkerResult<(Session, String)> {
    let ep_candidates: Vec<(String, Vec<ep::ExecutionProviderDispatch>)> = match device {
        DevicePreference::Cpu => {
            vec![(
                "CPUExecutionProvider".to_string(),
                vec![ep::CPU::default().build()],
            )]
        }
        DevicePreference::Cuda => vec![
            (
                "CUDAExecutionProvider".to_string(),
                vec![ep::CUDA::default().build(), ep::CPU::default().build()],
            ),
            (
                "CPUExecutionProvider".to_string(),
                vec![ep::CPU::default().build()],
            ),
        ],
        DevicePreference::DirectMl => vec![
            (
                "DmlExecutionProvider".to_string(),
                vec![ep::DirectML::default().build(), ep::CPU::default().build()],
            ),
            (
                "CPUExecutionProvider".to_string(),
                vec![ep::CPU::default().build()],
            ),
        ],
        DevicePreference::Auto => vec![
            (
                "CUDAExecutionProvider".to_string(),
                vec![
                    ep::CUDA::default().build(),
                    ep::DirectML::default().build(),
                    ep::CPU::default().build(),
                ],
            ),
            (
                "CPUExecutionProvider".to_string(),
                vec![ep::CPU::default().build()],
            ),
        ],
    };

    let mut last_err = String::new();
    for (label, eps) in ep_candidates {
        let builder = Session::builder(env)
            .map_err(|e| WorkerError::OrtRuntime(format!("创建 SessionBuilder 失败: {e}")))?;
        let mut configured = match builder.with_execution_providers(eps) {
            Ok(b) => b,
            Err(e) => {
                last_err = format!("{label}: {e}");
                continue;
            }
        };
        match configured.commit_from_file(model_path) {
            Ok(session) => return Ok((session, label)),
            Err(e) => {
                last_err = format!("{label}: {e}");
            }
        }
    }

    Err(WorkerError::OrtRuntime(format!(
        "无法加载模型 `{}`（含 CPU 降级均失败）：{last_err}",
        model_path.display()
    )))
}

/// 使用 `fast_image_resize` 将 `RgbImage` SIMD 缩放到目标尺寸。
pub fn resize_rgb_fast(img: &RgbImage, dst_w: u32, dst_h: u32) -> WorkerResult<RgbImage> {
    if img.width() == dst_w && img.height() == dst_h {
        return Ok(img.clone());
    }
    let src = FirImage::from_vec_u8(
        img.width(),
        img.height(),
        img.as_raw().clone(),
        PixelType::U8x3,
    )
    .map_err(|e| WorkerError::ImageError(format!("构建源图像缓冲失败: {e}")))?;
    let mut dst = FirImage::new(dst_w, dst_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(
        fast_image_resize::FilterType::Bilinear,
    ));
    resizer
        .resize(&src, &mut dst, Some(&opts))
        .map_err(|e| WorkerError::ImageError(format!("fast_image_resize 缩放失败: {e}")))?;
    RgbImage::from_raw(dst_w, dst_h, dst.into_vec())
        .ok_or_else(|| WorkerError::ImageError("重建缩放后 RgbImage 失败".to_string()))
}

/// 将 `RgbImage` 转为 NCHW `Array4<f32>`，按给定 `mean`/`std` 归一化。
fn rgb_to_nchw(img: &RgbImage, mean: [f32; 3], std: [f32; 3]) -> Array4<f32> {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let mut arr = Array4::<f32>::zeros((1, 3, h, w));
    let raw = img.as_raw();
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 3;
            for c in 0..3 {
                let v = f32::from(raw[off + c]) / 255.0;
                arr[[0, c, y, x]] = (v - mean[c]) / std[c];
            }
        }
    }
    arr
}

/// 执行批量 SigLIP-2 768-D 视觉嵌入提取。
pub fn run_embed_siglip(req: &EmbedSiglipRequest) -> WorkerResult<EmbedSiglipResponse> {
    if req.image_paths.is_empty() {
        return Err(WorkerError::Protocol("image_paths 不能为空".to_string()));
    }
    ensure_model_exists(&req.model_path, "siglip2-base-patch16-384")?;
    let env = init_ort_env(req.ort_dylib_path.as_deref())?;
    let (mut session, ep_name) = build_session(&env, &req.model_path, req.device)?;

    let size = if req.input_size_px == 0 {
        384
    } else {
        req.input_size_px
    };
    let start = Instant::now();
    let mut items = Vec::with_capacity(req.image_paths.len());

    for img_path in &req.image_paths {
        let dyn_img = image::open(img_path).map_err(|e| {
            WorkerError::ImageError(format!("打开 `{}` 失败: {e}", img_path.display()))
        })?;
        let rgb = dyn_img.to_rgb8();
        let resized = resize_rgb_fast(&rgb, size, size)?;
        let tensor = rgb_to_nchw(&resized, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);

        let input_ref = TensorRef::from_array_view(tensor.view())
            .map_err(|e| WorkerError::OrtRuntime(format!("构造输入张量失败: {e}")))?;
        let outputs = session
            .run(ort::inputs![input_ref])
            .map_err(|e| WorkerError::OrtRuntime(format!("SigLIP-2 推理失败: {e}")))?;
        let out_arr = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| WorkerError::OrtRuntime(format!("提取嵌入张量失败: {e}")))?;

        let mut vec: Vec<f32> = out_arr.iter().copied().collect();
        let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 1e-8 {
            for v in &mut vec {
                *v /= norm;
            }
        }
        let dim = vec.len();
        items.push(ImageEmbedding {
            image_path: img_path.clone(),
            embedding: vec,
            dim,
        });
    }

    Ok(EmbedSiglipResponse {
        execution_provider: ep_name,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        items,
    })
}

/// ADE20K 类别索引映射到 `MaskTarget`。
fn ade20k_class_indices(target: MaskTarget) -> &'static [usize] {
    match target {
        MaskTarget::Sky => &[2],
        MaskTarget::Mountain => &[16],
        MaskTarget::Vegetation => &[4, 9, 17, 66, 72],
        MaskTarget::Water => &[21, 26, 60, 128],
        MaskTarget::Building => &[1, 25],
        MaskTarget::Subject => &[12, 15, 20],
    }
}

/// 执行语义/主体蒙版 ONNX 推理 + 纯 Rust 引导滤波全分辨率保边上采样。
pub fn run_segment_mask(req: &SegmentMaskRequest) -> WorkerResult<SegmentMaskResponse> {
    let model_id = match req.model_kind {
        SegmentModelKind::BirefnetLite => "birefnet-lite",
        SegmentModelKind::SegformerB0 => "segformer-b0-ade20k",
    };
    ensure_model_exists(&req.model_path, model_id)?;
    let env = init_ort_env(req.ort_dylib_path.as_deref())?;
    let (mut session, ep_name) = build_session(&env, &req.model_path, req.device)?;

    let start = Instant::now();
    let dyn_img = image::open(&req.image_path).map_err(|e| {
        WorkerError::ImageError(format!("打开 `{}` 失败: {e}", req.image_path.display()))
    })?;
    let full_rgb = dyn_img.to_rgb8();
    let (full_w, full_h) = full_rgb.dimensions();

    let size = if req.input_size_px == 0 {
        512
    } else {
        req.input_size_px
    };
    let resized = resize_rgb_fast(&full_rgb, size, size)?;
    let tensor = rgb_to_nchw(&resized, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);

    let input_ref = TensorRef::from_array_view(tensor.view())
        .map_err(|e| WorkerError::OrtRuntime(format!("构造分割输入张量失败: {e}")))?;
    let outputs = session
        .run(ort::inputs![input_ref])
        .map_err(|e| WorkerError::OrtRuntime(format!("语义分割推理失败: {e}")))?;
    let out_arr = outputs[0]
        .try_extract_array::<f32>()
        .map_err(|e| WorkerError::OrtRuntime(format!("提取分割输出张量失败: {e}")))?;

    let shape = out_arr.shape();
    let (low_h, low_w, low_mask) = match req.model_kind {
        SegmentModelKind::BirefnetLite => {
            if shape.len() < 2 {
                return Err(WorkerError::OrtRuntime(format!(
                    "BiRefNet 输出维度异常：{shape:?}"
                )));
            }
            let h = shape[shape.len() - 2];
            let w = shape[shape.len() - 1];
            let flat: Vec<f32> = out_arr
                .iter()
                .take(h * w)
                .map(|&logit| 1.0 / (1.0 + (-logit).exp()))
                .collect();
            (h, w, flat)
        }
        SegmentModelKind::SegformerB0 => {
            if shape.len() != 4 {
                return Err(WorkerError::OrtRuntime(format!(
                    "SegFormer-B0 输出需为 [1, C, H, W]，实际：{shape:?}"
                )));
            }
            let classes = shape[1];
            let h = shape[2];
            let w = shape[3];
            let wanted = ade20k_class_indices(req.target);
            let mut mask = vec![0.0_f32; h * w];
            for y in 0..h {
                for x in 0..w {
                    let mut max_logit = f32::NEG_INFINITY;
                    for c in 0..classes {
                        max_logit = max_logit.max(out_arr[[0, c, y, x]]);
                    }
                    let mut sum_exp = 0.0_f32;
                    let mut target_exp = 0.0_f32;
                    for c in 0..classes {
                        let e = (out_arr[[0, c, y, x]] - max_logit).exp();
                        sum_exp += e;
                        if wanted.contains(&c) {
                            target_exp += e;
                        }
                    }
                    mask[y * w + x] = if sum_exp > 1e-8 {
                        (target_exp / sum_exp).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
            }
            (h, w, mask)
        }
    };

    let guide_rgb_f32: Vec<f32> = full_rgb
        .as_raw()
        .iter()
        .map(|&v| f32::from(v) / 255.0)
        .collect();
    let refined = upsample_mask_guided(
        &low_mask,
        low_w,
        low_h,
        &guide_rgb_f32,
        full_w as usize,
        full_h as usize,
        GuidedFilterParams {
            radius: req.guided_radius_px,
            eps: req.guided_eps,
        },
    )?;

    let mean_coverage = if refined.is_empty() {
        0.0
    } else {
        refined.iter().sum::<f32>() / refined.len() as f32
    };

    let bytes: Vec<u8> = refined
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let gray = GrayImage::from_raw(full_w, full_h, bytes)
        .ok_or_else(|| WorkerError::ImageError("构造全分辨率输出蒙版失败".to_string()))?;

    if let Some(parent) = req.output_mask_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = req.output_mask_path.with_file_name(format!(
        ".alba_mask_tmp_{}_{}",
        std::process::id(),
        req.output_mask_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("mask.png")
    ));
    gray.save(&tmp_path)
        .map_err(|e| WorkerError::ImageError(format!("保存蒙版失败: {e}")))?;
    fs::rename(&tmp_path, &req.output_mask_path)?;

    Ok(SegmentMaskResponse {
        execution_provider: ep_name,
        output_mask_path: req.output_mask_path.clone(),
        width_px: full_w,
        height_px: full_h,
        mean_coverage,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}

/// 执行 FedPAIE 20-基 CLUT 或 PrefLUT 17³→33³ 自适应 3D LUT 推理并原子写入 `.cube`。
pub fn run_predict_lut(req: &PredictLutRequest) -> WorkerResult<PredictLutResponse> {
    let model_id = match req.model_kind {
        LutModelKind::FedpaieClut => "fedpaie-clut-enhancer",
        LutModelKind::PreflutQuery => "preflut-query-decoder",
    };
    ensure_model_exists(&req.model_path, model_id)?;
    let env = init_ort_env(req.ort_dylib_path.as_deref())?;
    let (mut session, ep_name) = build_session(&env, &req.model_path, req.device)?;

    let target_size = if req.target_lut_size == 0 {
        33
    } else {
        req.target_lut_size
    };
    let start = Instant::now();

    let dyn_img = image::open(&req.image_path).map_err(|e| {
        WorkerError::ImageError(format!("打开 `{}` 失败: {e}", req.image_path.display()))
    })?;
    let rgb = dyn_img.to_rgb8();
    let resized = resize_rgb_fast(&rgb, 256, 256)?;
    let query_tensor = rgb_to_nchw(&resized, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);

    let (lut_final, recommended_strength, basis_weights) = match req.model_kind {
        LutModelKind::FedpaieClut => {
            let input_ref = TensorRef::from_array_view(query_tensor.view())
                .map_err(|e| WorkerError::OrtRuntime(format!("构造 FedPAIE 输入失败: {e}")))?;
            let outputs = session
                .run(ort::inputs![input_ref])
                .map_err(|e| WorkerError::OrtRuntime(format!("FedPAIE 推理失败: {e}")))?;
            let weights_arr = outputs[0]
                .try_extract_array::<f32>()
                .map_err(|e| WorkerError::OrtRuntime(format!("提取 20-基权重失败: {e}")))?;
            let weights: Vec<f32> = weights_arr
                .iter()
                .take(FEDPAIE_NUM_BASIS)
                .copied()
                .collect();
            let raw_lut = compose_fedpaie_basis_lut(&weights, target_size)?;
            let strength = req.strength_override.unwrap_or(1.0).clamp(0.0, 1.0);
            let final_lut = raw_lut.apply_identity_residual(strength)?;
            (final_lut, strength, Some(weights))
        }
        LutModelKind::PreflutQuery => {
            let profile_vec = match &req.profile_260b_hex {
                Some(hex) if !hex.trim().is_empty() => {
                    PrefLutCompactProfile::from_hex(hex)?.dequantize()
                }
                _ => [0.0_f32; PREFLUT_PROFILE_DIM],
            };
            let profile_arr =
                Array2::from_shape_vec((1, PREFLUT_PROFILE_DIM), profile_vec.to_vec())
                    .map_err(|e| WorkerError::OrtRuntime(format!("构造画像张量失败: {e}")))?;

            let q_ref = TensorRef::from_array_view(query_tensor.view())
                .map_err(|e| WorkerError::OrtRuntime(format!("构造查询图张量失败: {e}")))?;
            let p_ref = TensorRef::from_array_view(profile_arr.view())
                .map_err(|e| WorkerError::OrtRuntime(format!("构造画像张量引用失败: {e}")))?;
            let outputs = session
                .run(ort::inputs![q_ref, p_ref])
                .map_err(|e| WorkerError::OrtRuntime(format!("PrefLUT 推理失败: {e}")))?;

            let lut_arr = outputs[0]
                .try_extract_array::<f32>()
                .map_err(|e| WorkerError::OrtRuntime(format!("提取 17³ LUT 张量失败: {e}")))?;
            let flat: Vec<f32> = lut_arr.iter().copied().collect();
            let node_count = flat.len() / 3;
            let inferred_size = (node_count as f64).cbrt().round() as usize;
            if inferred_size * inferred_size * inferred_size * 3 != flat.len() {
                return Err(WorkerError::InvalidLut(format!(
                    "PrefLUT 输出元素数量 {} 不是合法 N³×3 网格",
                    flat.len()
                )));
            }
            let table: Vec<[f32; 3]> = flat
                .as_chunks::<3>()
                .0
                .iter()
                .map(|c| {
                    [
                        c[0].clamp(0.0, 1.0),
                        c[1].clamp(0.0, 1.0),
                        c[2].clamp(0.0, 1.0),
                    ]
                })
                .collect();
            let lut_raw = Lut3D::from_table(inferred_size, table)?;
            let model_strength = if outputs.len() >= 2 {
                outputs[1]
                    .try_extract_array::<f32>()
                    .ok()
                    .and_then(|a| a.iter().next().copied())
                    .unwrap_or(1.0)
            } else {
                1.0
            };
            let strength = req
                .strength_override
                .unwrap_or(model_strength)
                .clamp(0.0, 1.0);
            let blended = lut_raw.apply_identity_residual(strength)?;
            let upsampled = blended.upsample_tetrahedral(target_size)?;
            (upsampled, strength, None)
        }
    };

    lut_final.write_cube_atomic(&req.output_cube_path, "Alba Personalized Adaptive LUT")?;

    Ok(PredictLutResponse {
        execution_provider: ep_name,
        output_cube_path: req.output_cube_path.clone(),
        lut_size: target_size,
        recommended_strength,
        basis_weights,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}
