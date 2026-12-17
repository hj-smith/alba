//! 本机 Codex 生图、按配方生成参考图，以及在全分辨率原片上重建光学细节。
use std::path::{Path, PathBuf};
use std::time::Instant;

use alba_hypercompose::{
    GenerativeSuperFusion, SuperFusionConfig, ops::resize_bicubic_rgb, to_srgb_rgb8,
};
use alba_llm::{
    CancellationToken, CodexImageGenRequest, EventSink, ExecutorKind, ExecutorProvider, LlmError,
    LlmProvider, ThinkingLevel,
};
use alba_model::{AlbaEditRecipe, AlbaError, Result};
use serde::{Deserialize, Serialize};

use crate::{
    DevelopOptions, develop_raw_to_edited_linear, develop_raw_to_photo, encode_jpeg_preview,
    hypercompose_ops::load_photo_linear_with_exif,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CodexPhotoGenRequest {
    pub source_path: Option<PathBuf>,
    pub recipe: Option<AlbaEditRecipe>,
    pub prompt: String,
    pub model: Option<String>,
    pub thinking: ThinkingLevel,
    pub aspect_ratio: Option<String>,
    pub pin_notes: Vec<String>,
    pub super_fuse_with_original: bool,
    pub fusion_detail_strength: f32,
    /// 留空时写入原片旁的 Alba 目录，纯文生图写到用户图片目录下的 Alba。
    pub output_dir: Option<PathBuf>,
}

impl Default for CodexPhotoGenRequest {
    fn default() -> Self {
        Self {
            source_path: None,
            recipe: None,
            prompt: String::new(),
            model: None,
            thinking: ThinkingLevel::default(),
            aspect_ratio: None,
            pin_notes: Vec::new(),
            super_fuse_with_original: true,
            fusion_detail_strength: 0.78,
            output_dir: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodexPhotoGenReport {
    pub generated_path: PathBuf,
    pub final_path: PathBuf,
    pub fused_with_original: bool,
    pub generated_width: u32,
    pub generated_height: u32,
    pub final_width: u32,
    pub final_height: u32,
    pub model_used: String,
    pub assistant_note: String,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutorModelChoice {
    pub id: String,
    pub display_name: String,
    pub supports_image_generation: bool,
}

fn executor_error(e: LlmError) -> AlbaError {
    AlbaError::Render(e.to_string())
}

pub async fn list_local_executor_models(kind: ExecutorKind) -> Result<Vec<ExecutorModelChoice>> {
    let provider = ExecutorProvider::new(kind, None).map_err(executor_error)?;
    let models = provider.list_models().await.map_err(executor_error)?;
    Ok(models
        .into_iter()
        .map(|m| ExecutorModelChoice {
            supports_image_generation: m
                .extra
                .get("supports_image_generation")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            display_name: m.display_name.unwrap_or_else(|| m.id.clone()),
            id: m.id,
        })
        .collect())
}

pub async fn generate_codex_photo(request: &CodexPhotoGenRequest) -> Result<CodexPhotoGenReport> {
    let provider = ExecutorProvider::new(ExecutorKind::CodexCli, None).map_err(executor_error)?;
    generate_codex_photo_with_provider(&provider, request, None, &CancellationToken::new()).await
}

fn output_dir(req: &CodexPhotoGenRequest) -> Result<PathBuf> {
    if let Some(dir) = &req.output_dir {
        return Ok(dir.clone());
    }
    if let Some(dir) = req.source_path.as_deref().and_then(Path::parent) {
        return Ok(dir.join("Alba"));
    }
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(|p| PathBuf::from(p).join("Pictures").join("Alba"))
        .ok_or_else(|| AlbaError::Invalid("请选择生图保存目录".into()))
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| AlbaError::Render(e.to_string()))?
}

fn reference(path: &Path, recipe: &AlbaEditRecipe) -> Result<tempfile::TempDir> {
    let opts = DevelopOptions {
        max_long_edge: Some(1536),
        ..Default::default()
    };
    let photo = develop_raw_to_photo(path, recipe, &opts)?;
    let jpeg = encode_jpeg_preview(&photo, 1536, 94)?;
    let temp = tempfile::Builder::new()
        .prefix("alba-codex-ref-")
        .tempdir()
        .map_err(|e| AlbaError::io(std::env::temp_dir(), e))?;
    let file = temp.path().join("reference.jpg");
    std::fs::write(&file, jpeg).map_err(|e| AlbaError::io(file, e))?;
    Ok(temp)
}

/// 只向 CLI 提交显影后的 JPEG。显影和全幅融合都在阻塞线程池执行。
pub async fn generate_codex_photo_with_provider(
    provider: &ExecutorProvider,
    req: &CodexPhotoGenRequest,
    sink: Option<EventSink>,
    cancel: &CancellationToken,
) -> Result<CodexPhotoGenReport> {
    let model =
        alba_llm::resolve_codex_image_model(req.model.as_deref()).map_err(executor_error)?;
    let start = Instant::now();
    let recipe = std::sync::Arc::new(req.recipe.clone().unwrap_or_default());
    let temp = if let Some(path) = req.source_path.clone() {
        let recipe = recipe.clone();
        Some(blocking(move || reference(&path, &recipe)).await?)
    } else {
        None
    };
    let mut prompt = req.prompt.clone();
    if !req.pin_notes.is_empty() {
        prompt.push_str("\n画布标注（位置与编辑要求）：\n");
        prompt.push_str(&req.pin_notes.join("\n"));
    }
    let request = CodexImageGenRequest {
        prompt,
        model: Some(model),
        thinking: req.thinking,
        aspect_ratio: req.aspect_ratio.clone(),
        reference_images: temp
            .iter()
            .map(|d| d.path().join("reference.jpg"))
            .collect(),
        quality: Some("high".into()),
        output_dir: Some(output_dir(req)?),
    };
    let result = provider
        .generate_image(&request, sink, cancel)
        .await
        .map_err(executor_error)?;
    drop(temp);
    let generated_path = result
        .output_path
        .ok_or_else(|| AlbaError::Store("Codex 未保存成图".into()))?;
    let mut report = CodexPhotoGenReport {
        final_path: generated_path.clone(),
        generated_path,
        fused_with_original: false,
        generated_width: result.width,
        generated_height: result.height,
        final_width: result.width,
        final_height: result.height,
        model_used: result.model_used,
        assistant_note: result.assistant_note,
        elapsed_ms: 0,
    };
    if req.super_fuse_with_original
        && let Some(source) = req.source_path.clone()
    {
        let strength = req.fusion_detail_strength;
        let generated = report.generated_path.clone();
        (report.final_path, report.final_width, report.final_height) =
            blocking(move || fuse(&source, &recipe, &generated, strength))
                .await
                .map_err(|e| {
                    AlbaError::Render(format!(
                        "原始生成图已保存至 {}，融合失败：{e}",
                        report.generated_path.display()
                    ))
                })?;
        report.fused_with_original = true;
    }
    report.elapsed_ms = start.elapsed().as_millis() as u64;
    Ok(report)
}

fn fuse(
    source: &Path,
    recipe: &AlbaEditRecipe,
    generated: &Path,
    strength: f32,
) -> Result<(PathBuf, u32, u32)> {
    let hi = develop_raw_to_edited_linear(source, recipe, &DevelopOptions::default())?;
    let (mut lo, _) = load_photo_linear_with_exif(generated, None)?;
    // 引擎会自动将像素更多的输入作为基准，因此先确保基准始终是显影后的原片。
    if lo.width as u64 * lo.height as u64 > hi.width as u64 * hi.height as u64 {
        lo = resize_bicubic_rgb(&lo, hi.width, hi.height);
    }
    let config = SuperFusionConfig {
        detail_transplant_strength: strength.clamp(0., 1.),
        ..Default::default()
    };
    let image = GenerativeSuperFusion::fuse(&hi, &lo, None, &config)?.image;
    drop(hi);
    drop(lo);
    let path = generated.with_extension("fused.png");
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())
        .map_err(|e| AlbaError::io(&path, e))?;
    to_srgb_rgb8(&image)
        .write_to(tmp.as_file_mut(), image::ImageFormat::Png)
        .map_err(|e| AlbaError::Render(e.to_string()))?;
    tmp.persist_noclobber(&path)
        .map_err(|e| AlbaError::io(&path, e.error))?;
    Ok((path, image.width, image.height))
}

#[cfg(test)]
mod tests;
