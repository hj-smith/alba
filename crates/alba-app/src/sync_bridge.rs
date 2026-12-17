//! 手机端灵感分享 → 电脑端大模型（`alba-llm`）深度品味卡片提取适配器。
//!
//! 实现 `alba_sync::StyleAnalyzerHook`：当手机端（Android / iPhone / `/share` 网页）分享一张好看的图片并勾选
//! `trigger_llm_analysis` 时，桌面端后台异步调用当前配置的多模态模型提取摄影美学特征与显式品味规则。

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use alba_llm::{
    CancellationToken, ContentPart, ImageDetail, ImageInput, Message, ModelSlot, build_provider,
};
use alba_model::{AlbaEditRecipe, AlbaError, Result, ToneMapper};
use alba_sync::store::{
    Filter, GalleryEntry, Inspiration, StudioCommand, StudioCommandHook, StyleAnalyzerHook,
    StyleCard, SyncStore,
};
use async_trait::async_trait;
use serde_json::{Value, json};

const STYLE_CARD_PROMPT: &str = "\
你是 Alba（晨曦）摄影美学与色彩风格分析师。\n\
请结合摄影师在手机端随手分享的这张灵感照片、其备注与喜好标签，以及我们已算出的 OkLab 客观色板，\
提取精炼的色彩与光影美学规律，并以严格 JSON 对象回复：\n\
{\n\
  \"summary\": \"一句话概括画面色调、反差、光影与氛围（中文，不超过 45 字）\",\n\
  \"memory_rules\": [\"可在后续 RAW 调色中复用的 2-4 条简短白盒倾向规则（中文）\"],\n\
  \"mood\": \"情绪关键词\",\n\
  \"lighting\": \"光线类型（如：侧逆光/漫射阴天/黄金时段/蓝调夜景）\"\n\
}";

/// 将 `alba-llm` 的任意多模态插槽适配为 `alba-sync` 离线风格卡片提取钩子。
pub struct LlmStyleAnalyzer {
    slot: ModelSlot,
    store: Option<Arc<dyn SyncStore>>,
}

impl LlmStyleAnalyzer {
    pub fn new(slot: ModelSlot) -> Self {
        Self { slot, store: None }
    }

    /// 绑定同步存储，便于遇到 HEIC/HEIF 等特殊原件容器时自动回退读取已方向矫正的 WebP 预览图。
    pub fn with_store(mut self, store: Arc<dyn SyncStore>) -> Self {
        self.store = Some(store);
        self
    }
}

#[async_trait]
impl StyleAnalyzerHook for LlmStyleAnalyzer {
    async fn analyze(&self, item: &Inspiration, original: &[u8]) -> Result<StyleCard> {
        let provider = build_provider(&self.slot)
            .map_err(|e| AlbaError::Render(format!("构建模型驱动失败：{e}")))?;

        // 若原件为 HEIC/HEIF 容器，优先使用入库时已做 EXIF 方向矫正的 WebP 缩略图
        let source_bytes = if original.get(4..8) == Some(b"ftyp")
            && let Some(store) = &self.store
        {
            let store = Arc::clone(store);
            let item_id = item.id.clone();
            tokio::task::spawn_blocking(move || store.thumb(&item_id))
                .await
                .ok()
                .and_then(|r| r.ok())
                .unwrap_or_else(|| original.to_vec())
        } else {
            original.to_vec()
        };

        // 将大图在阻塞线程池内按 EXIF 方向矫正并缩放至 ≤ 1024px JPEG，同时并发执行纯 Rust DeepReverseGrade 逆向拆解白盒配方
        let bytes_for_rev = source_bytes.clone();
        let (jpeg_bytes, reversed_compact) = tokio::task::spawn_blocking(move || {
            let jpeg = compress_for_vlm(&source_bytes)?;
            let reversed = crate::masterlab_ops::reverse_grade_from_bytes(&bytes_for_rev)
                .ok()
                .map(|rep| crate::masterlab_ops::reversed_report_to_compact_json(&rep));
            Ok::<_, AlbaError>((jpeg, reversed))
        })
        .await
        .map_err(|e| AlbaError::Render(format!("图像预处理线程异常：{e}")))??;

        let mut req = self.slot.request_template();
        req.system = Some(STYLE_CARD_PROMPT.to_owned());
        req.max_output_tokens = 1024;
        req.messages = vec![Message::user(vec![
            ContentPart::text(format!(
                "文件名：{}\n用户备注：{}\n标签：{:?}\n喜好度：{:?}\nOkLab 五色板：{:?}\n冷暖轴：{:+.2}，反差轴：{:.2}",
                item.filename,
                item.note,
                item.tags,
                item.sentiment,
                item.palette_hex,
                item.oklab_summary.warmth,
                item.oklab_summary.contrast,
            )),
            ContentPart::image(
                ImageInput::from_bytes("image/jpeg", &jpeg_bytes).with_detail(ImageDetail::Low),
            ),
        ])];

        let cancel = CancellationToken::new();
        let mut card = match provider.complete(&req, None, &cancel).await {
            Ok(resp) => parse_style_card(&resp.actual_model, &resp.text()),
            Err(e) => {
                // 若 VLM 离线但纯 Rust 逆向拆解已成功，依然返回带白盒基因的 StyleCard，不让手机端空手而归
                if let Some(rev) = &reversed_compact {
                    let summary = rev
                        .get("summary")
                        .and_then(Value::as_str)
                        .unwrap_or("纯 Rust 逆向白盒风格基因已提取")
                        .to_owned();
                    StyleCard {
                        analyzer: "rust:deep-reverse-grade".into(),
                        summary,
                        memory_rules: vec![
                            "已通过纯 Rust DeepReverseGrade 自动反推可编辑白盒参数".into(),
                        ],
                        ..StyleCard::default()
                    }
                } else {
                    return Err(AlbaError::Render(format!("多模态品味分析调用失败：{e}")));
                }
            }
        };
        if let Some(rev) = reversed_compact {
            card.extra.insert("reversed_recipe".into(), rev);
        }
        Ok(card)
    }
}

fn compress_for_vlm(original: &[u8]) -> Result<Vec<u8>> {
    use image::{DynamicImage, ImageDecoder as _, ImageReader};
    use std::io::Cursor;

    let reader = ImageReader::new(Cursor::new(original))
        .with_guessed_format()
        .map_err(|e| AlbaError::Decode(format!("识别灵感图格式失败：{e}")))?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| AlbaError::Decode(format!("构建灵感图解码器失败：{e}")))?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(decoder)
        .map_err(|e| AlbaError::Decode(format!("灵感图解码失败：{e}")))?;
    img.apply_orientation(orientation);
    let resized = if img.width().max(img.height()) > 1024 {
        img.thumbnail(1024, 1024)
    } else {
        img
    };
    let rgb = resized.to_rgb8();
    let mut out = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 82);
    enc.encode(
        rgb.as_raw(),
        rgb.width(),
        rgb.height(),
        image::ExtendedColorType::Rgb8,
    )
    .map_err(|e| AlbaError::Render(format!("灵感图压缩 JPEG 失败：{e}")))?;
    Ok(out)
}

/// 宽容解析模型输出：使用流式 JSON 解析提取首个有效对象，避免多对象输出截断失败；无法解析时保留全文不截断。
pub fn parse_style_card(model_id: &str, text: &str) -> StyleCard {
    let trimmed = text.trim();
    if let Some(val) = extract_first_json_object(trimmed) {
        let summary = val
            .get("summary")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(trimmed)
            .to_owned();
        let memory_rules: Vec<String> = val
            .get("memory_rules")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let mut card = StyleCard {
            analyzer: format!("llm:{model_id}"),
            summary,
            memory_rules,
            ..StyleCard::default()
        };
        if let Some(mood) = val.get("mood").and_then(Value::as_str) {
            card.extra.insert("mood".into(), json!(mood));
        }
        if let Some(lighting) = val.get("lighting").and_then(Value::as_str) {
            card.extra.insert("lighting".into(), json!(lighting));
        }
        return card;
    }

    let mut card = StyleCard {
        analyzer: format!("llm:{model_id}"),
        summary: trimmed.to_owned(),
        memory_rules: Vec::new(),
        ..StyleCard::default()
    };
    card.extra
        .insert("raw_unstructured_reply".into(), json!(trimmed));
    card
}

fn extract_first_json_object(s: &str) -> Option<Value> {
    for (idx, ch) in s.char_indices() {
        if ch != '{' {
            continue;
        }
        let mut stream = serde_json::Deserializer::from_str(&s[idx..]).into_iter::<Value>();
        if let Some(Ok(val)) = stream.next()
            && val.is_object()
        {
            return Some(val);
        }
    }
    None
}

/// 手机端「随身暗房遥控器 & 沙发审片台」远程指令真实执行器。
///
/// 接收手机发来的 `redevelop`（按中文指令在电脑 3090 重算单张并回传新成片）、
/// `apply_inspiration`（提取手机分享灵感的逆向白盒配方并落盘待套用）、
/// `hetero_batch`（触发目录级千图千面批修并推送成片到沙发审片台）。
pub struct AlbaStudioCommandExecutor {
    store: Arc<dyn SyncStore>,
    output_dir: PathBuf,
    active_folder: Arc<Mutex<Option<PathBuf>>>,
}

impl AlbaStudioCommandExecutor {
    pub fn new(store: Arc<dyn SyncStore>, output_dir: PathBuf) -> Self {
        Self {
            store,
            output_dir,
            active_folder: Arc::new(Mutex::new(None)),
        }
    }

    /// 手机批处理只能访问桌面端绑定的活动目录。
    pub fn with_active_folder(mut self, folder: Arc<Mutex<Option<PathBuf>>>) -> Self {
        self.active_folder = folder;
        self
    }
}

fn recipe_from_remote_prompt(mut r: AlbaEditRecipe, prompt: &str) -> AlbaEditRecipe {
    let p = prompt.trim();
    r.label = if p.is_empty() {
        "手机遥控重算".into()
    } else {
        format!("遥控 · {p}")
    };
    if p.contains("压暗") || p.contains("高光") || p.contains("雪") {
        r.global.highlights = -58.0;
        r.global.exposure_ev -= 0.15;
    }
    if p.contains("提亮") || p.contains("暗部") || p.contains("通透") {
        r.global.shadows = 46.0;
        r.global.exposure_ev += 0.25;
        r.global.clarity = 18.0;
        r.global.dehaze = 12.0;
    }
    if p.contains("2383") || p.contains("青橙") || p.contains("电影") {
        r.global.tone_mapper = ToneMapper::Filmic;
        r.global.contrast = 24.0;
        r.global.highlights = -32.0;
        r.global.shadows = 18.0;
        r.global.vibrance = 16.0;
    }
    if p.contains("黑白") || p.contains("银盐") {
        r.global.saturation = -100.0;
        r.global.contrast = 38.0;
        r.global.clarity = 28.0;
        r.effects.grain_amount = 24.0;
    }
    if p.contains("暖") || p.contains("黄金") || p.contains("夕阳") {
        r.global.temperature_k = Some(6400.0);
        r.global.vibrance = 20.0;
    }
    if p.contains("冷") || p.contains("蓝调") {
        r.global.temperature_k = Some(4600.0);
        r.global.shadows = 36.0;
    }
    r
}

#[async_trait]
impl StudioCommandHook for AlbaStudioCommandExecutor {
    fn snapshot(&self, cmd: &StudioCommand) -> Result<Option<alba_sync::BatchSnapshot>> {
        if cmd.command != "hetero_batch" {
            return Ok(None);
        }
        let folder = self
            .active_folder
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_default();
        let files = if folder.is_dir() {
            crate::pro_ops::discover_batch(&folder)?
        } else {
            vec![]
        };
        Ok(Some(alba_sync::BatchSnapshot { folder, files }))
    }
    async fn execute(&self, cmd: &StudioCommand) -> Result<String> {
        let mut bound = cmd.clone();
        if bound.snapshot.is_none() {
            bound.snapshot = self.snapshot(cmd)?;
        }
        self.execute_report(&bound).await.map(|r| r.summary)
    }
    async fn execute_report(&self, cmd: &StudioCommand) -> Result<alba_sync::CommandReport> {
        let store = Arc::clone(&self.store);
        let out_dir = self.output_dir.clone();
        let cmd = cmd.clone();
        tokio::task::spawn_blocking(move || execute_studio_command(store.as_ref(), &out_dir, &cmd))
            .await
            .map_err(|e| AlbaError::Render(format!("远程暗房指令线程异常：{e}")))?
    }
}

fn execute_studio_command(
    store: &dyn SyncStore,
    out_dir: &std::path::Path,
    cmd: &StudioCommand,
) -> Result<alba_sync::CommandReport> {
    match cmd.command.as_str() {
        "redevelop" => {
            let target_id = cmd.target_id.as_deref().unwrap_or("");
            let recent = store.recent()?;
            let entry = recent
                .iter()
                .find(|e| e.id == target_id)
                .ok_or_else(|| AlbaError::NotFound("目标照片不存在或已移除".into()))?;
            let raw_path = entry
                .raw_path
                .as_deref()
                .map(std::path::PathBuf::from)
                .filter(|p| p.is_file())
                .ok_or_else(|| AlbaError::NotFound("目标照片不存在或已移除".into()))?;
            let recipe = recipe_from_remote_prompt(
                crate::engine::branch_from_head(&raw_path, "remote")?,
                &cmd.prompt,
            );
            let opts = crate::engine::DevelopOptions {
                max_long_edge: Some(2048),
                prefer_gpu: true,
                ..Default::default()
            };
            let dev = crate::engine::develop_raw_to_photo(&raw_path, &recipe, &opts)?;
            let thumb = crate::engine::encode_jpeg_preview(&dev, 720, 86)?;
            let full_jpg = crate::engine::encode_jpeg_preview(&dev, 2048, 92)?;
            let stem = raw_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("photo");
            let dst = alba_export::write_bytes_noclobber(
                &out_dir.join(format!("{stem}_remote.jpg")),
                &full_jpg,
            )?;
            crate::write_sidecar_atomic(&raw_path, &recipe)?;
            let new_id = format!("remote-{}", cmd.id);
            let updated = GalleryEntry {
                id: new_id.clone(),
                filename: dst
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&entry.filename)
                    .to_owned(),
                finished_at: alba_sync::now(),
                raw_path: Some(raw_path.display().to_string()),
                recipe_label: Some(recipe.label.clone()),
                scene_bucket: entry.scene_bucket.clone(),
                thumbnail_url: Some(format!("/api/gallery/{new_id}/thumb")),
                rating: entry.rating,
                flag: entry.flag,
                revision: 1,
                extra: Default::default(),
            };
            store.publish_gallery(updated, Some(&thumb))?;
            Ok(format!(
                "已按「{}」在电脑端重算 {}（{:.0} ms），新成片已回传至沙发审片台",
                cmd.prompt, entry.filename, dev.develop_ms
            )
            .into())
        }
        "apply_inspiration" => {
            let target_id = cmd.target_id.as_deref().unwrap_or("");
            let items = store.list(Filter::default())?;
            let insp = items
                .iter()
                .find(|i| i.id == target_id)
                .ok_or_else(|| AlbaError::NotFound(format!("未找到灵感 {target_id}")))?;
            let has_rev = insp.style_card.extra.contains_key("reversed_recipe");
            store.enqueue_pending_inspiration(&insp.id)?;
            Ok(format!(
                "已将灵感「{}」{}同步至桌面端待套用工作台",
                insp.filename,
                if has_rev {
                    "（已附上调色参数）"
                } else {
                    ""
                }
            )
            .into())
        }
        "hetero_batch" => {
            let persona = cmd.persona.as_deref().unwrap_or("film-art");
            let div = cmd.diversity.unwrap_or(0.85).clamp(0.0, 1.0);
            let no_folder = || AlbaError::NotFound("请先在电脑上打开要修的照片目录".into());
            let snapshot = cmd
                .snapshot
                .as_ref()
                .filter(|s| s.folder.is_dir() && !s.files.is_empty())
                .ok_or_else(no_folder)?;
            let taste = match persona {
                "commercial" => alba_ai_ops::TasteBias {
                    warmth: 0.1,
                    contrast: 0.2,
                    atmosphere: 0.15,
                },
                "editorial" => alba_ai_ops::TasteBias {
                    warmth: -0.15,
                    contrast: 0.55,
                    atmosphere: 0.35,
                },
                "sandbox" => alba_ai_ops::TasteBias {
                    warmth: 0.0,
                    contrast: 0.0,
                    atmosphere: 0.85,
                },
                _ => alba_ai_ops::TasteBias {
                    warmth: 0.25,
                    contrast: -0.1,
                    atmosphere: 0.65,
                },
            };
            let batch = crate::pro_ops::run_batch_files(
                snapshot.files.clone(),
                &out_dir.join("mobile_hetero_batch"),
                taste,
                div,
                1600,
                None,
                true,
            )?;
            if batch.total == 0 || batch.items.iter().all(|item| item.intent.is_empty()) {
                return Err(no_folder());
            }
            if batch.succeeded == 0 {
                return Err(AlbaError::Render(
                    batch
                        .items
                        .iter()
                        .find_map(|i| i.error.clone())
                        .unwrap_or_else(|| "批修没有产出".into()),
                ));
            }
            let mut outputs = Vec::new();
            for (bi, item) in batch.items.iter().enumerate() {
                if let Some(out_p) = &item.output_path {
                    let bytes = std::fs::read(out_p).map_err(|e| AlbaError::io(out_p, e))?;
                    let thumb = compress_for_vlm(&bytes)?;
                    let id = format!("batch-{}-{bi}", cmd.id);
                    outputs.push(
                        out_p
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned(),
                    );
                    store.publish_gallery(
                        GalleryEntry {
                            id: id.clone(),
                            filename: out_p
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("batch.jpg")
                                .to_owned(),
                            finished_at: alba_sync::now(),
                            raw_path: Some(item.raw_path.display().to_string()),
                            recipe_label: Some(format!("智能批修 · {}", item.intent)),
                            scene_bucket: None,
                            thumbnail_url: Some(format!("/api/gallery/{id}/thumb")),
                            rating: 0,
                            flag: 0,
                            revision: 1,
                            extra: Default::default(),
                        },
                        Some(&thumb),
                    )?;
                }
            }
            let failures: Vec<_> = batch
                .items
                .iter()
                .filter(|it| it.error.is_some())
                .map(|it| {
                    it.raw_path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                })
                .collect();
            Ok(alba_sync::CommandReport {
                succeeded: batch.succeeded,
                failed: batch.failed,
                skipped: batch.discovered_count - batch.total,
                summary: format!(
                    "千图千面批修完成（人格 {persona}，成功 {}/{} 张，失败 {} 张，{:.0} ms），成片：{}，失败文件：{}",
                    batch.succeeded,
                    batch.total,
                    batch.failed,
                    batch.total_ms,
                    outputs.join("、"),
                    failures.join("、")
                ),
            })
        }
        other => Err(AlbaError::Unsupported(format!("未知远程指令：{other}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn remote_requires_active_raw_folder_and_exact_target() {
        let temp = tempfile::tempdir().unwrap();
        let store = Arc::new(alba_sync::store::FileSyncStore::open(temp.path()).unwrap());
        let folder = Arc::new(Mutex::new(None));
        let executor = AlbaStudioCommandExecutor::new(store, temp.path().to_owned())
            .with_active_folder(folder.clone());
        let mut cmd = StudioCommand {
            command: "hetero_batch".into(),
            ..Default::default()
        };
        for dir in [None, Some(temp.path().to_owned())] {
            *folder.lock().unwrap() = dir;
            assert!(
                executor
                    .execute(&cmd)
                    .await
                    .unwrap_err()
                    .to_string()
                    .contains("请先在电脑上打开要修的照片目录")
            );
        }
        cmd.command = "redevelop".into();
        assert!(
            executor
                .execute(&cmd)
                .await
                .unwrap_err()
                .to_string()
                .contains("目标照片不存在或已移除")
        );
    }

    #[test]
    fn parses_fenced_style_card_json_and_falls_back_gracefully() {
        let fenced = "```json\n{\"summary\":\"冷青雪山晨光，柔和胶片反差\",\"memory_rules\":[\"保留高光微青滚降\",\"暗部轻提保细节\"],\"mood\":\"克制清冷\",\"lighting\":\"黄金时段侧逆光\"}\n```";
        let card = parse_style_card("gpt-6.3-astra", fenced);
        assert_eq!(card.analyzer, "llm:gpt-6.3-astra");
        assert_eq!(card.summary, "冷青雪山晨光，柔和胶片反差");
        assert_eq!(card.memory_rules.len(), 2);
        assert_eq!(card.extra.get("mood"), Some(&json!("克制清冷")));

        let plain = parse_style_card("fallback-vlm", "暖调胶片质感，低反差通透");
        assert_eq!(plain.summary, "暖调胶片质感，低反差通透");
        assert!(plain.memory_rules.is_empty());
    }
}
