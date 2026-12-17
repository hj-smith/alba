//! Codex 本地目录、原生图像生成与结果回收。
use super::*;
use crate::types::{Message, join_text};
use std::fs;
use std::time::SystemTime;

mod image;
pub(super) use image::{Image, message_text, recover};
#[cfg(test)]
mod tests;

pub(super) fn home() -> Option<PathBuf> {
    std::env::var_os("CODEX_HOME")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("USERPROFILE")
                .or_else(|| std::env::var_os("HOME"))
                .map(|p| PathBuf::from(p).join(".codex"))
        })
}

fn normalize(id: &str) -> &str {
    let id = id.trim();
    id.strip_prefix("codex/").unwrap_or(id).trim()
}

/// 本机 Codex 生图目录与实际执行共用的模型能力判据。
pub fn model_supports_image_generation(model_id: &str) -> bool {
    let id = normalize(model_id).to_ascii_lowercase();
    ["gpt-6", "gpt-5", "gpt-4o", "gpt-image"]
        .iter()
        .any(|prefix| id.starts_with(prefix))
        && !id.contains('/')
        && ![
            "stt",
            "speech",
            "tts",
            "whisper",
            "audio",
            "realtime",
            "transcribe",
            "embed",
            "rerank",
        ]
        .iter()
        .any(|excluded| id.contains(excluded))
}

/// 只为未指定模型的请求选默认项，避免普通对话配置接收参考图；
/// 若用户显式配置了 `model_catalog_json`，只允许目录文件明确存在且支持生图的模型，
/// 目录文件缺失、无法读取或 JSON 损坏时明确报错并禁用生图。
pub fn resolve_codex_image_model(model: Option<&str>) -> Result<String> {
    resolve_codex_image_model_in_home(model, home().as_deref())
}

pub(super) fn resolve_codex_image_model_in_home(
    model: Option<&str>,
    codex_home: Option<&Path>,
) -> Result<String> {
    let state = catalog_state(codex_home);
    if let Some(id) = model.map(str::trim).filter(|id| !id.is_empty()) {
        if !model_supports_image_generation(id) {
            return Err(LlmError::Config(format!(
                "模型 `{id}` 不支持原生生图，请选择支持生图的 Codex GPT 模型"
            )));
        }
        let normalized = normalize(id);
        if let Some(err) = state.catalog_error {
            return Err(LlmError::Config(err));
        }
        if state.explicit_catalog {
            let exists = state.models.iter().any(|m| {
                m.id.eq_ignore_ascii_case(normalized)
                    && m.extra
                        .get("supports_image_generation")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
            });
            if !exists {
                return Err(LlmError::Config(format!(
                    "当前本机 Codex 模型目录中未找到支持生图的模型 `{normalized}`，请检查 Codex 模型配置"
                )));
            }
        }
        return Ok(normalized.to_owned());
    }
    if let Some(err) = state.catalog_error {
        return Err(LlmError::Config(err));
    }
    state
        .models
        .into_iter()
        .find(|m| {
            m.extra
                .get("supports_image_generation")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        })
        .map(|m| m.id)
        .ok_or_else(|| {
            LlmError::Config(
                "当前本机 Codex 模型目录中未找到支持生图的 GPT 模型，请检查 Codex 模型配置".into(),
            )
        })
}

// 使用标准 TOML 1.1 解析器读取顶层键（完整支持裸键、双引号/单引号键名、多行字符串、转义与注释），
// 自动忽略 `[profiles.*]` 等子表中的同名键。
fn parse_config_table(raw: &str) -> std::result::Result<toml::Table, toml::de::Error> {
    toml::from_str::<toml::Table>(raw.trim_start_matches('\u{feff}'))
}

#[cfg(test)]
fn setting(config: &str, key: &str) -> Option<String> {
    parse_config_table(config)
        .ok()?
        .get(key)
        .and_then(toml::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

#[cfg(test)]
fn config(home: Option<&Path>) -> String {
    home.and_then(|p| fs::read_to_string(p.join("config.toml")).ok())
        .unwrap_or_default()
}

struct CatalogState {
    models: Vec<ModelInfo>,
    explicit_catalog: bool,
    catalog_error: Option<String>,
}

fn catalog_state(home: Option<&Path>) -> CatalogState {
    let mut explicit_catalog = false;
    let mut catalog_error: Option<String> = None;
    let mut rows_opt: Option<Vec<Value>> = None;
    let mut default: Option<String> = None;

    if let Some(dir) = home {
        let cfg_path = dir.join("config.toml");
        if cfg_path.exists() {
            match fs::read_to_string(&cfg_path) {
                Err(err) => {
                    explicit_catalog = true;
                    catalog_error = Some(format!(
                        "无法读取本机 Codex 配置文件 `{}`：{err}，已禁用生图",
                        cfg_path.display()
                    ));
                }
                Ok(raw) => match parse_config_table(&raw) {
                    Err(err) => {
                        explicit_catalog = true;
                        catalog_error = Some(format!(
                            "解析本机 Codex 配置文件 `{}` 失败：{err}，已禁用生图",
                            cfg_path.display()
                        ));
                    }
                    Ok(table) => {
                        default = table
                            .get("model")
                            .and_then(toml::Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned);
                        if let Some(val) = table.get("model_catalog_json") {
                            explicit_catalog = true;
                            match val.as_str().filter(|s| !s.trim().is_empty()) {
                                None => {
                                    catalog_error = Some(
                                        "Codex 配置项 `model_catalog_json` 不是有效的路径字符串，已禁用生图"
                                            .into(),
                                    );
                                }
                                Some(name) => {
                                    let path = dir.join(name);
                                    match fs::read_to_string(&path) {
                                        Err(err) => {
                                            catalog_error = Some(format!(
                                                "无法读取 Codex 模型目录 `{}`：{err}，已禁用生图",
                                                path.display()
                                            ));
                                        }
                                        Ok(json_raw) => match serde_json::from_str::<Value>(
                                            json_raw.trim_start_matches('\u{feff}'),
                                        ) {
                                            Err(err) => {
                                                catalog_error = Some(format!(
                                                    "解析 Codex 模型目录 `{}` 失败：{err}，已禁用生图",
                                                    path.display()
                                                ));
                                            }
                                            Ok(json_val) => {
                                                if let Some(arr) = json_val["models"]
                                                    .as_array()
                                                    .or_else(|| json_val.as_array())
                                                {
                                                    rows_opt = Some(arr.clone());
                                                } else {
                                                    catalog_error = Some(format!(
                                                        "Codex 模型目录 `{}` 缺少 models 数组，已禁用生图",
                                                        path.display()
                                                    ));
                                                }
                                            }
                                        },
                                    }
                                }
                            }
                        }
                    }
                },
            }
        }
    }

    let mut list: Vec<ModelInfo> = Vec::new();
    // 大小写不敏感去重；同一 ID 若任一条目显式声明 supports_image_generation = false，false 绝对优先。
    fn add(
        list: &mut Vec<ModelInfo>,
        id: &str,
        label: Option<&str>,
        explicit_support: Option<bool>,
    ) {
        let id = normalize(id);
        if id.is_empty() {
            return;
        }
        let supported = match explicit_support {
            Some(false) => false,
            _ => model_supports_image_generation(id),
        };
        if let Some(existing) = list.iter_mut().find(|m| m.id.eq_ignore_ascii_case(id)) {
            if explicit_support == Some(false) {
                existing
                    .extra
                    .insert("supports_image_generation".into(), json!(false));
            }
            if existing.display_name.is_none() && label.is_some() {
                existing.display_name = label.map(str::to_owned);
            }
            return;
        }
        let mut info = ModelInfo::new(id);
        info.display_name = label.map(str::to_owned);
        info.extra
            .insert("supports_image_generation".into(), json!(supported));
        list.push(info);
    }

    if let Some(rows) = &rows_opt {
        for row in rows {
            if let Some(id) = row["slug"].as_str().or(row["id"].as_str()).or(row.as_str()) {
                let explicit_support = row
                    .get("supports_image_generation")
                    .and_then(Value::as_bool);
                add(
                    &mut list,
                    id,
                    row["display_name"].as_str(),
                    explicit_support,
                );
            }
        }
    }

    let default_norm = default.as_deref().map(normalize).filter(|s| !s.is_empty());

    // 仅在未显式配置 model_catalog_json 时才提供内置默认 GPT 列表并把全局 model 加入列表；
    // 显式配置了 model_catalog_json 时，目录文件是唯一真源：
    // 绝不将遗留的 config.toml 默认模型或回退三项当成生图模型注入目录！
    if !explicit_catalog {
        if list.is_empty() {
            for id in ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-5.4"] {
                add(&mut list, id, None, None);
            }
        }
        if let Some(id) = default_norm {
            add(&mut list, id, None, None);
        }
    }

    list.sort_by_key(|m| {
        let is_default = default_norm.is_some_and(|d| m.id.eq_ignore_ascii_case(d));
        (!m.id.to_ascii_lowercase().starts_with("gpt-"), !is_default)
    });

    CatalogState {
        models: list,
        explicit_catalog,
        catalog_error,
    }
}

pub(super) fn models(home: Option<&Path>) -> Vec<ModelInfo> {
    catalog_state(home).models
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CodexImageGenRequest {
    pub prompt: String,
    pub model: Option<String>,
    pub thinking: ThinkingLevel,
    pub reference_images: Vec<PathBuf>,
    pub aspect_ratio: Option<String>,
    pub quality: Option<String>,
    pub output_dir: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct CodexImageGenResponse {
    pub bytes: Vec<u8>,
    pub mime_type: String,
    pub width: u32,
    pub height: u32,
    pub output_path: Option<PathBuf>,
    pub model_used: String,
    pub assistant_note: String,
    pub elapsed_ms: u64,
}

impl CodexImageGenRequest {
    fn as_request(&self, model: String) -> Result<LlmRequest> {
        let mut prompt = String::from(
            "必须调用内置 image_generation 工具完成生图。Use the built-in image_generation tool to generate the final image. Save it as alba_codex_output.png in the current working directory. 工具直接返回的图像也会被自动接收。请简短说明结果与保存路径。\n",
        );
        if !self.reference_images.is_empty() {
            prompt.push_str("基于附图编辑，保持原构图、主体与未指定区域一致。Edit the reference image, preserving framing and subject identity.\n");
        }
        if let Some(ratio) = &self.aspect_ratio {
            prompt.push_str(&format!("宽高比：{ratio}\n"));
        }
        if let Some(quality) = &self.quality {
            prompt.push_str(&format!("画质：{quality}\n"));
        }
        prompt.push_str(&format!("用户要求：{}", self.prompt));
        let mut parts = vec![ContentPart::text(prompt)];
        for p in &self.reference_images {
            parts.push(ContentPart::Image(ImageInput::from_path(
                std::path::absolute(p)?,
            )));
        }
        let mut request = LlmRequest::new(model, vec![Message::user(parts)]);
        request.thinking = self.thinking;
        Ok(request)
    }
}

impl ExecutorProvider {
    pub(super) fn codex_args(
        &self,
        req: &LlmRequest,
        task: &TaskFiles,
        image: bool,
    ) -> Vec<String> {
        let mut args = vec!["exec", "--skip-git-repo-check", "--ephemeral"];
        if image {
            args.extend([
                "--enable",
                "image_generation",
                "--sandbox",
                "workspace-write",
            ]);
        }
        args.extend(["--json", "-C"]);
        let mut args: Vec<String> = args.into_iter().map(str::to_owned).collect();
        args.push(task.dir.display().to_string());
        let model = normalize(&req.model);
        if !model.is_empty() {
            args.extend(["-m".into(), model.to_owned()]);
        }
        args.extend([
            "-c".into(),
            format!("model_reasoning_effort={}", self.effort(req.thinking)),
        ]);
        args.extend(
            task.images
                .iter()
                .map(|p| format!("--image={}", p.display())),
        );
        args
    }

    pub async fn generate_image(
        &self,
        request: &CodexImageGenRequest,
        sink: Option<EventSink>,
        cancel: &CancellationToken,
    ) -> Result<CodexImageGenResponse> {
        let model = resolve_codex_image_model(request.model.as_deref())?;
        if self.kind != ExecutorKind::CodexCli {
            return Err(LlmError::Config(
                "当前仅本机 Codex CLI 的 GPT 模型支持原生生图，请在设置中切换到 Codex".into(),
            ));
        }
        let started = Instant::now();
        let req = request.as_request(model)?;
        let task = self.prepare(&req).await?;
        let mut args = self.codex_args(&req, &task, true);
        args.extend(self.extra_args.iter().cloned());
        args.push("-".into());
        let since = SystemTime::now();
        let output = self
            .run(&args, &task.prompt, &task.dir, sink.as_ref(), cancel)
            .await?;
        let fail = |message: &str| LlmError::Executor {
            executor: self.name.clone(),
            code: output.code,
            message: clip(format!("{message}\n{}", output.stderr.trim()).trim()),
        };
        if output.code != Some(0) {
            return Err(fail("Codex 生图失败：执行器未成功退出"));
        }
        let (parsed, image) = parse_codex_events(&output.lines, Some((&task, since)))
            .map_err(|message| fail(&message))?;
        let assistant_note = join_text(&parsed.content);
        let image = image.ok_or_else(|| {
            fail(&format!(
                "Codex 未返回有效的最终生成图像（PNG、JPEG 或 WebP）。{assistant_note}"
            ))
        })?;
        let output_path = request
            .output_dir
            .as_ref()
            .map(|dir| image.persist(dir, &task.dir))
            .transpose()?;
        let model_used = parsed.actual_model.unwrap_or(req.model);
        Ok(CodexImageGenResponse {
            bytes: image.bytes,
            mime_type: image.mime.into(),
            width: image.width,
            height: image.height,
            output_path,
            model_used,
            assistant_note,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }
}

pub(super) fn image_event(event: &Value) -> Option<&str> {
    let item = event.get("item").unwrap_or(event);
    ["type", "item_type", "name", "tool"]
        .iter()
        .filter_map(|key| item[*key].as_str())
        .find(|kind| matches!(*kind, "image_generation_call" | "image_generation"))
}
