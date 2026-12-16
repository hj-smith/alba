//! 多模态消息、工具契约与响应。各协议驱动都只认这里的类型。

use std::ops::AddAssign;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::Extra;
use crate::config::{ModelCapabilities, ThinkingLevel};
use crate::error::{LlmError, Result};

// ───────────────────────────── 图像 ─────────────────────────────

/// 图像字节从哪来：直接给 base64，或给本地路径（发请求时再读）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageData {
    Base64(String),
    Path(PathBuf),
}

open_enum! {
    /// 看图精度（OpenAI `detail`；其他协议忽略，由图像本身的尺寸决定）。
    #[derive(Default)]
    pub enum ImageDetail(Custom) {
        #[default]
        Auto = "auto",
        Low = "low",
        High = "high",
        Original = "original",
    }
}

/// 一张给模型看的图：预览、拼图、裁片、直方图截图都用它。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageInput {
    /// `image/webp`、`image/jpeg`……留空则按字节特征 / 扩展名判断。
    #[serde(default)]
    pub mime_type: String,
    pub base64_or_path: ImageData,
    #[serde(default)]
    pub detail: ImageDetail,
}

impl ImageInput {
    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        Self {
            mime_type: String::new(),
            base64_or_path: ImageData::Path(path.into()),
            detail: ImageDetail::Auto,
        }
    }

    pub fn from_bytes(mime_type: impl Into<String>, bytes: &[u8]) -> Self {
        Self {
            mime_type: mime_type.into(),
            base64_or_path: ImageData::Base64(
                base64::engine::general_purpose::STANDARD.encode(bytes),
            ),
            detail: ImageDetail::Auto,
        }
    }

    pub fn with_detail(mut self, detail: ImageDetail) -> Self {
        self.detail = detail;
        self
    }

    /// 读出 `(mime, base64)`。路径图在这里才读盘。
    pub async fn resolve(&self) -> Result<(String, String)> {
        match &self.base64_or_path {
            ImageData::Base64(data) => {
                let mime = if self.mime_type.is_empty() {
                    let head = base64::engine::general_purpose::STANDARD
                        .decode(data.get(..64.min(data.len()) / 4 * 4).unwrap_or(""))
                        .unwrap_or_default();
                    sniff_mime(&head, None)
                } else {
                    self.mime_type.clone()
                };
                Ok((mime, data.clone()))
            }
            ImageData::Path(path) => {
                let bytes = tokio::fs::read(path)
                    .await
                    .map_err(|source| LlmError::Image {
                        path: path.clone(),
                        source,
                    })?;
                let mime = if self.mime_type.is_empty() {
                    sniff_mime(&bytes, Some(path))
                } else {
                    self.mime_type.clone()
                };
                Ok((
                    mime,
                    base64::engine::general_purpose::STANDARD.encode(&bytes),
                ))
            }
        }
    }

    /// 简短描述（看不了图的模型收到这段文字代替图像）。
    pub fn describe(&self) -> String {
        match &self.base64_or_path {
            ImageData::Path(path) => format!("[图像：{}]", path.display()),
            ImageData::Base64(data) => format!(
                "[图像：{}，约 {} KB]",
                if self.mime_type.is_empty() {
                    "内嵌"
                } else {
                    &self.mime_type
                },
                data.len() * 3 / 4 / 1024
            ),
        }
    }
}

/// 按文件头判断图像类型，其次看扩展名，都不认识当 JPEG。
pub(crate) fn sniff_mime(bytes: &[u8], path: Option<&Path>) -> String {
    let mime = if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        "image/png"
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else if bytes.starts_with(b"GIF8") {
        "image/gif"
    } else {
        match path
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref()
        {
            Some("png") => "image/png",
            Some("webp") => "image/webp",
            Some("gif") => "image/gif",
            Some("avif") => "image/avif",
            _ => "image/jpeg",
        }
    };
    mime.to_owned()
}

// ───────────────────────────── 消息 ─────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    User,
    Assistant,
}

/// 模型要调的一个工具。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// 参数（JSON 对象；模型写坏了的 JSON 原文保留成字符串）。
    #[serde(default)]
    pub arguments: Value,
    /// Gemini 的 `thoughtSignature`，多轮工具循环时必须原样带回。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
}

/// 工具执行结果。`content` 里可以放图像——暗房工具直接回渲染预览 / 裁片，模型接着看图反思。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolResult {
    pub call_id: String,
    pub name: String,
    pub content: Vec<ContentPart>,
    #[serde(default)]
    pub is_error: bool,
}

impl ToolResult {
    pub fn text(&self) -> String {
        join_text(&self.content)
    }

    pub fn images(&self) -> impl Iterator<Item = &ImageInput> {
        self.content.iter().filter_map(|part| match part {
            ContentPart::Image(image) => Some(image),
            _ => None,
        })
    }
}

/// 消息里的一段内容。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text {
        text: String,
    },
    Image(ImageInput),
    /// 思考链。Anthropic 的 `signature` 在带思考的工具循环里必须原样带回。
    Thinking {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    /// Anthropic 加密思考块，原样带回。
    RedactedThinking {
        data: String,
    },
    ToolCall(ToolCall),
    ToolResult(ToolResult),
}

impl ContentPart {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    pub fn image(image: ImageInput) -> Self {
        Self::Image(image)
    }
}

pub(crate) fn join_text(parts: &[ContentPart]) -> String {
    let mut out = String::new();
    for part in parts {
        if let ContentPart::Text { text } = part {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(text);
        }
    }
    out
}

/// 一条消息。系统提示词不在这里，单独放在 [`LlmRequest::system`]。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentPart>,
}

impl Message {
    pub fn user(content: Vec<ContentPart>) -> Self {
        Self {
            role: Role::User,
            content,
        }
    }

    pub fn user_text(text: impl Into<String>) -> Self {
        Self::user(vec![ContentPart::text(text)])
    }

    pub fn assistant(content: Vec<ContentPart>) -> Self {
        Self {
            role: Role::Assistant,
            content,
        }
    }

    pub fn text(&self) -> String {
        join_text(&self.content)
    }
}

/// 工具定义：名字、说明、参数的 JSON Schema。直接来自 Alba 命令总线的注册表。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema（`{"type":"object","properties":{…}}`）
    pub parameters: Value,
}

// ───────────────────────────── 请求与响应 ─────────────────────────────

/// 一次大模型请求。通常由 [`crate::ModelSlot::request_template`] 生成，再填消息。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmRequest {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolSpec>,
    #[serde(default)]
    pub thinking: ThinkingLevel,
    pub max_output_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub prompt_cache: bool,
    /// 模型能看图就发图；不能看图时图像换成一段文字说明。
    #[serde(default = "yes")]
    pub allow_images: bool,
    /// 结构化输出：最终回答要符合的 JSON Schema。解析结果放在 [`LlmResponse::structured`]。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<Value>,
    /// 合并进请求体的任意字段（最后合并；值为 `null` 表示删掉该字段）。
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra_body: serde_json::Map<String, Value>,
}

fn yes() -> bool {
    true
}

impl LlmRequest {
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> Self {
        Self {
            model: model.into(),
            system: None,
            messages,
            tools: Vec::new(),
            thinking: ThinkingLevel::Off,
            max_output_tokens: 4_096,
            temperature: None,
            prompt_cache: false,
            allow_images: true,
            json_schema: None,
            extra_body: serde_json::Map::new(),
        }
    }
}

open_enum! {
    /// 为什么停下。
    #[derive(Default)]
    pub enum StopReason(Other) {
        #[default]
        EndTurn = "end_turn",
        ToolUse = "tool_use",
        MaxTokens = "max_tokens",
        StopSequence = "stop_sequence",
        ContentFilter = "content_filter",
    }
}

/// token 用量。`input_tokens` 是没命中缓存的输入；命中 / 写入缓存的单独记。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    /// 输出里属于思考的部分（已含在 output_tokens 里，单列出来方便看）
    #[serde(default)]
    pub reasoning_tokens: u64,
    #[serde(default)]
    pub cache_read_tokens: u64,
    #[serde(default)]
    pub cache_write_tokens: u64,
}

impl TokenUsage {
    /// 全部输入（含缓存）+ 输出。
    pub fn total(&self) -> u64 {
        self.input_tokens + self.cache_read_tokens + self.cache_write_tokens + self.output_tokens
    }
}

impl AddAssign for TokenUsage {
    fn add_assign(&mut self, other: Self) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.reasoning_tokens += other.reasoning_tokens;
        self.cache_read_tokens += other.cache_read_tokens;
        self.cache_write_tokens += other.cache_write_tokens;
    }
}

/// 一次请求的完整结果与遥测。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmResponse {
    /// 按模型输出顺序：思考、文字、工具调用。直接作为助手消息写回历史（见 [`Self::assistant_message`]）。
    pub content: Vec<ContentPart>,
    /// 思考链全文（方便显示；同样内容也在 `content` 的 Thinking 段里）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default)]
    pub usage: TokenUsage,
    #[serde(default)]
    pub stop_reason: StopReason,
    /// 来源显示名（Magpie / Anthropic / Claude Code……）
    pub provider: String,
    pub requested_model: String,
    /// 服务端报告的实际模型（网关路由、别名展开后的真名）。
    pub actual_model: String,
    pub elapsed_ms: u64,
    /// 结构化输出解析结果（请求带了 `json_schema` 时）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured: Option<Value>,
    /// 执行器的会话 ID（可用来续聊）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

impl LlmResponse {
    pub fn text(&self) -> String {
        join_text(&self.content)
    }

    pub fn assistant_message(&self) -> Message {
        Message::assistant(self.content.clone())
    }
}

/// 流式事件：前台实时显示用。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LlmEvent {
    TextDelta {
        text: String,
    },
    ThinkingDelta {
        text: String,
    },
    ToolCallStart {
        id: String,
        name: String,
    },
    ToolCallDelta {
        id: String,
        arguments_delta: String,
    },
    /// 执行器的进度说明（例如“正在读取图像”“调用工具 Read”）
    Status {
        message: String,
    },
    Usage {
        usage: TokenUsage,
    },
}

/// 流式事件回调。前台接 UI 通道，后台可以不给（走非流式）。
pub type EventSink = Arc<dyn Fn(LlmEvent) + Send + Sync>;

// ───────────────────────────── 模型列表 ─────────────────────────────

/// `/models` 发现的一个模型。网关给了能力元数据（Magpie 会给）就一起收下。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owned_by: Option<String>,
    /// 原始条目里的其余字段（modalities、reasoning_levels、context_window……）
    #[serde(flatten)]
    pub extra: Extra,
}

impl ModelInfo {
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            display_name: None,
            owned_by: None,
            extra: Extra::new(),
        }
    }

    /// 从网关元数据读能力；没有任何能力字段时返回 `None`（交给按 ID 推断）。
    pub fn capabilities(&self) -> Option<ModelCapabilities> {
        let inputs = self
            .extra
            .get("modalities")
            .and_then(|m| m.get("input"))
            .and_then(Value::as_array);
        let levels = self
            .extra
            .get("reasoning_levels")
            .and_then(Value::as_array)
            .map(|levels| {
                levels
                    .iter()
                    .filter_map(Value::as_str)
                    .map(ThinkingLevel::from_text)
                    .collect::<Vec<_>>()
            });
        let tools = self
            .extra
            .get("tool_call")
            .and_then(Value::as_bool)
            .or_else(|| {
                self.extra
                    .get("supported_parameters")
                    .and_then(Value::as_array)
                    .map(|params| params.iter().any(|p| p.as_str() == Some("tools")))
            });
        if inputs.is_none() && levels.is_none() && tools.is_none() {
            return None;
        }
        let vision =
            inputs.is_some_and(|inputs| inputs.iter().any(|kind| kind.as_str() == Some("image")));
        let mut thinking = levels.unwrap_or_default();
        let reasoning = self
            .extra
            .get("reasoning")
            .and_then(Value::as_bool)
            .unwrap_or(!thinking.is_empty());
        if reasoning && !thinking.is_empty() && !thinking.contains(&ThinkingLevel::Off) {
            // 网关列出的档位都是“开着”的档；不发思考参数就是关。
            thinking.push(ThinkingLevel::Off);
        }
        thinking.sort();
        thinking.dedup();
        let max_output_tokens = self
            .extra
            .get("max_output_tokens")
            .and_then(Value::as_u64)
            .map(|n| n.min(u32::MAX as u64) as u32)
            .unwrap_or(8_192);
        Some(ModelCapabilities {
            vision,
            tools: tools.unwrap_or(true),
            thinking,
            max_output_tokens,
        })
    }
}

/// 从模型回答里抠出 JSON（结构化输出）：先整段解析，再找 ```json 代码块，再找第一个 `{` 到最后一个 `}`。
pub fn extract_json(text: &str) -> Option<Value> {
    let trimmed = text.trim();
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        return Some(value);
    }
    if let Some(start) = trimmed.find("```") {
        let after = &trimmed[start + 3..];
        let body_start = after.find('\n').map(|i| i + 1).unwrap_or(0);
        if let Some(end) = after[body_start..].find("```")
            && let Ok(value) =
                serde_json::from_str::<Value>(after[body_start..body_start + end].trim())
        {
            return Some(value);
        }
    }
    let (start, end) = (trimmed.find('{')?, trimmed.rfind('}')?);
    (start < end)
        .then(|| serde_json::from_str::<Value>(&trimmed[start..=end]).ok())
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_part_wire_format() {
        let part = ContentPart::Image(ImageInput::from_bytes("image/webp", b"RIFF0000WEBP"));
        let value = serde_json::to_value(&part).unwrap();
        assert_eq!(value["type"], "image");
        assert_eq!(value["mime_type"], "image/webp");
        assert!(value["base64_or_path"]["base64"].is_string());
        let back: ContentPart = serde_json::from_value(value).unwrap();
        assert_eq!(back, part);
    }

    #[tokio::test]
    async fn base64_without_mime_is_sniffed() {
        let png = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0];
        let mut image = ImageInput::from_bytes("", &png);
        image.mime_type.clear();
        let (mime, _) = image.resolve().await.unwrap();
        assert_eq!(mime, "image/png");
    }

    #[test]
    fn magpie_model_metadata_gives_capabilities() {
        let info: ModelInfo = serde_json::from_value(serde_json::json!({
            "id": "codex/gpt-6.3-astra",
            "modalities": {"input": ["text", "image"], "output": ["text"]},
            "reasoning": true,
            "reasoning_levels": ["low", "medium", "high", "xhigh", "max", "ultra", "persistent"],
            "max_output_tokens": 128000,
            "tool_call": true
        }))
        .unwrap();
        let caps = info.capabilities().unwrap();
        assert!(caps.vision && caps.tools);
        assert_eq!(caps.thinking, ThinkingLevel::ALL.to_vec());
        assert_eq!(caps.max_output_tokens, 128_000);
        assert!(ModelInfo::new("plain").capabilities().is_none());
    }

    #[test]
    fn extract_json_from_fenced_answer() {
        let text = "好的，结果如下：\n```json\n{\"rating\": 4, \"tags\": [\"夜景\"]}\n```\n";
        assert_eq!(extract_json(text).unwrap()["rating"], 4);
        assert_eq!(
            extract_json("评分 {\"rating\": 5} 完").unwrap()["rating"],
            5
        );
        assert!(extract_json("没有 JSON").is_none());
    }
}
