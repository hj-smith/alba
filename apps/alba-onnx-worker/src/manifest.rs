//! 内置宽松许可 ONNX 模型下载清单与 SHA-256 校验规范。

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{WorkerError, WorkerResult};
use crate::protocol::ModelManifestResponse;

/// 单个 ONNX 模型的来源、许可、输入输出与校验元数据。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifestEntry {
    /// 模型唯一标识。
    pub model_id: String,
    /// 所属子命令（`embed-siglip` / `segment-mask` / `predict-lut`）。
    pub task: String,
    /// SPDX 许可证标识。
    pub spdx_license: String,
    /// 是否符合商用开源安全底盘要求（MIT / Apache-2.0）。
    pub commercial_safe: bool,
    /// 推荐本地文件名。
    pub filename: String,
    /// 上游官方或社区下载链接。
    pub download_url: String,
    /// 预期输入张量规格说明。
    pub input_spec: String,
    /// 预期输出张量规格说明。
    pub output_spec: String,
    /// 预期体积（MiB）。
    pub approx_size_mib: f32,
    /// SHA-256 校验规范（64 位小写 hex；若为自训或本地产物则标记 `local-self-distilled`）。
    pub sha256_policy: String,
    /// 远程模型的 LFS SHA-256，和清单中的版本一并固定。
    #[serde(default)]
    pub sha256: Option<String>,
    /// 简明用途说明。
    pub notes: String,
}

/// 返回 Alba 内置支持的全部宽松许可 ONNX 模型清单。
pub fn builtin_model_manifest() -> ModelManifestResponse {
    ModelManifestResponse {
        schema_version: 1,
        models: vec![
            ModelManifestEntry {
                model_id: "siglip2-base-patch16-384".to_string(),
                task: "embed-siglip".to_string(),
                spdx_license: "Apache-2.0".to_string(),
                commercial_safe: true,
                filename: "siglip2_base_patch16_384_vision.onnx".to_string(),
                download_url: "https://huggingface.co/onnx-community/siglip2-base-patch16-384-ONNX/resolve/99f5d40afb5331b81eecee4bb02c360fbb9cdf8a/onnx/vision_model_fp16.onnx".to_string(),
                input_spec: "pixel_values: float32[N, 3, 384, 384] normalized to [-1, 1]".to_string(),
                output_spec: "image_embeds: float32[N, 768] (L2-normalized)".to_string(),
                approx_size_mib: 180.0,
                sha256:Some("8ee87a1e594525050f45b5c82a56ef7bdfe328d421dc696b8d28583171954d0c".into()),
                sha256_policy:"pinned-sha256".into(),
                notes: "768-D 视觉嵌入主力模型，用于场景分桶、连拍聚类、灵感库检索与品味 BT 特征".to_string(),
            },
            ModelManifestEntry {
                model_id: "birefnet-lite".to_string(),
                task: "segment-mask".to_string(),
                spdx_license: "MIT".to_string(),
                commercial_safe: true,
                filename: "birefnet_lite_fp16.onnx".to_string(),
                download_url: "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/de15b22ba131738a16dff04aab8bdf8dc32e3ac1/onnx/model_fp16.onnx".to_string(),
                input_spec: "input_image: float32[1, 3, 1024, 1024] ImageNet-normalized".to_string(),
                output_spec: "output_mask: float32[1, 1, 1024, 1024] logits -> sigmoid".to_string(),
                approx_size_mib: 109.2,
                sha256:Some("d39b897ceb16ae654c1731f3dba0cf9b368d9cae74b5a57459b455cc8bfec402".into()),
                sha256_policy:"pinned-sha256".into(),
                notes: "MIT 许可主体精抠模型，规避 RMBG-2.0 非商用限制；输出经纯 Rust 引导滤波保边上采样至全分辨率".to_string(),
            },
            ModelManifestEntry {
                model_id: "segformer-b0-ade20k".to_string(),
                task: "segment-mask".to_string(),
                spdx_license: "MIT".to_string(),
                commercial_safe: true,
                filename: "segformer_b0_ade20k_512.onnx".to_string(),
                download_url: "https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/resolve/d3e5499fa8701ff0453ca940a8dfeae39b2f1504/onnx/model.onnx".to_string(),
                input_spec: "pixel_values: float32[1, 3, 512, 512] ImageNet-normalized".to_string(),
                output_spec: "logits: float32[1, 150, 128, 128] ADE20K classes (Sky=2, Mountain=16, Veg=4/9/17, Water=21/26/60/128)".to_string(),
                approx_size_mib: 14.5,
                sha256:Some("3e5c18a4be395f16646438d54c42377ddc202edfa33d5eced0c9506de75c44c2".into()),
                sha256_policy:"pinned-sha256".into(),
                notes: "超轻量自然风光语义分割模型，一次推理提取天空/山体/植被/水体/建筑软蒙版".to_string(),
            },
            ModelManifestEntry {
                model_id: "fedpaie-clut-enhancer".to_string(),
                task: "predict-lut".to_string(),
                spdx_license: "Apache-2.0".to_string(),
                commercial_safe: true,
                filename: "fedpaie_clut_enhancer.onnx".to_string(),
                download_url: "local://models/personalized/fedpaie_clut_enhancer.onnx".to_string(),
                input_spec: "query_image: float32[1, 3, 256, 256] in [0, 1]".to_string(),
                output_spec: "lut_weights: float32[1, 20] (20-basis CLUT residual weights)".to_string(),
                approx_size_mib: 1.17,
                sha256:None,
                sha256_policy: "local-self-distilled (verified by alba-trainer metrics.json sha256)".to_string(),
                notes: "由 alba-trainer 错峰自蒸馏产出的 ~0.293M 极速个性化 CLUT 增强器".to_string(),
            },
            ModelManifestEntry {
                model_id: "preflut-query-decoder".to_string(),
                task: "predict-lut".to_string(),
                spdx_license: "Apache-2.0".to_string(),
                commercial_safe: true,
                filename: "preflut_query_decoder.onnx".to_string(),
                download_url: "local://models/personalized/preflut_query_decoder.onnx".to_string(),
                input_spec: "query_image: float32[1, 3, 256, 256], profile_fp32: float32[1, 256]".to_string(),
                output_spec: "lut_17: float32[1, 17, 17, 17, 3], edit_strength: float32[1]".to_string(),
                approx_size_mib: 41.0,
                sha256:None,
                sha256_policy: "local-self-distilled-or-user-plugin (verified via sha256)".to_string(),
                notes: "支持 260 字节无梯度画像条件化预测 17³ 残差 LUT 与推荐强度 s，Rust 侧四面体升采样至 33³".to_string(),
            },
        ],
    }
}

/// 流式计算任意本地文件的 SHA-256 小写十六进制摘要。
pub fn compute_file_sha256(path: &Path) -> WorkerResult<String> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

/// 校验本地模型文件是否与预期 SHA-256 摘要严格一致。
pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> WorkerResult<String> {
    let expected = expected_hex.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(WorkerError::Protocol(format!(
            "无效的 SHA-256 期望摘要（需 64 位十六进制字符）：`{expected_hex}`"
        )));
    }
    let actual = compute_file_sha256(path)?;
    if actual != expected {
        return Err(WorkerError::Sha256Mismatch {
            path: path.to_path_buf(),
            expected,
            actual,
        });
    }
    Ok(actual)
}
