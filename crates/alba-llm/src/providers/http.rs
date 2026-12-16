//! HTTP 多源驱动：OpenAI 兼容（Magpie / 本地网关 / OpenAI / DeepSeek / OpenRouter）、
//! Anthropic Messages、Google Gemini。三种协议共用一个 [`HttpProvider`]、一套 SSE 解析与收尾逻辑。

mod anthropic;
mod gemini;
mod openai;

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::StreamExt;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::config::{GatewayKind, ModelSlot, OfficialApiKind, ProviderSource, WireProtocol};
use crate::error::{LlmError, Result, clip};
use crate::provider::LlmProvider;
use crate::types::{
    ContentPart, EventSink, LlmRequest, LlmResponse, ModelInfo, StopReason, TokenUsage, ToolCall,
    extract_json,
};

/// OpenAI 兼容协议下各家对思考参数、输出上限字段的不同写法。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenAiFlavor {
    /// Magpie：`thinking: {type}` + `reasoning_effort` 透传给后端
    Magpie,
    /// llama-swap / Ollama / LM Studio / OneAPI / LiteLLM / 自定义网关：`reasoning_effort`
    Gateway,
    /// OpenAI 官方：`reasoning_effort` + `max_completion_tokens`
    OpenAi,
    /// DeepSeek 官方：`thinking: {type: enabled|disabled}`
    DeepSeek,
    /// OpenRouter：`reasoning: {effort}`
    OpenRouter,
}

impl OpenAiFlavor {
    fn of(source: &ProviderSource) -> Self {
        match source {
            ProviderSource::LocalGateway {
                gateway: GatewayKind::Magpie,
                ..
            } => Self::Magpie,
            ProviderSource::OfficialApi {
                api: OfficialApiKind::OpenAi,
                ..
            } => Self::OpenAi,
            ProviderSource::OfficialApi {
                api: OfficialApiKind::DeepSeek,
                ..
            } => Self::DeepSeek,
            ProviderSource::OfficialApi {
                api: OfficialApiKind::OpenRouter,
                ..
            } => Self::OpenRouter,
            _ => Self::Gateway,
        }
    }
}

/// 一个 HTTP 端点的驱动。
pub struct HttpProvider {
    name: String,
    wire: WireProtocol,
    flavor: OpenAiFlavor,
    base_url: String,
    api_key: Option<String>,
    headers: BTreeMap<String, String>,
    client: reqwest::Client,
}

impl HttpProvider {
    /// 直接指定端点（测试、临时端点用）。
    pub fn new(
        name: impl Into<String>,
        wire: WireProtocol,
        base_url: impl Into<String>,
        api_key: Option<String>,
    ) -> Result<Self> {
        Ok(Self {
            name: name.into(),
            wire,
            flavor: OpenAiFlavor::Gateway,
            base_url: base_url.into().trim_end_matches('/').to_owned(),
            api_key,
            headers: BTreeMap::new(),
            client: build_client(900)?,
        })
    }

    pub fn with_flavor(mut self, flavor: OpenAiFlavor) -> Self {
        self.flavor = flavor;
        self
    }

    pub fn from_slot(slot: &ModelSlot) -> Result<Self> {
        let base_url = slot.source.base_url().ok_or_else(|| {
            LlmError::Config(format!(
                "「{}」是自定义端点，需要填写 base_url",
                slot.source.display_name()
            ))
        })?;
        let api_key = slot.resolve_api_key();
        if api_key.is_none()
            && let Some(var) = slot
                .api_key_env
                .as_deref()
                .or(slot.source.default_api_key_env())
        {
            return Err(LlmError::Config(format!(
                "{} 需要 API 密钥：在插槽里填写，或设置环境变量 {var}",
                slot.source.display_name()
            )));
        }
        Ok(Self {
            name: slot.source.display_name(),
            wire: slot.wire(),
            flavor: OpenAiFlavor::of(&slot.source),
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key,
            headers: slot.headers.clone(),
            client: build_client(slot.timeout_secs.unwrap_or(900))?,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn authorize(&self, mut builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self.wire {
            WireProtocol::AnthropicMessages => {
                builder = builder.header("anthropic-version", "2023-06-01");
                if let Some(key) = &self.api_key {
                    builder = builder.header("x-api-key", key);
                }
            }
            WireProtocol::GeminiGenerateContent => {
                if let Some(key) = &self.api_key {
                    builder = builder.header("x-goog-api-key", key);
                }
            }
            _ => {
                if let Some(key) = &self.api_key {
                    builder = builder.bearer_auth(key);
                }
            }
        }
        for (name, value) in &self.headers {
            builder = builder.header(name, value);
        }
        builder
    }

    async fn send(&self, request: &LlmRequest, sink: Option<EventSink>) -> Result<Parsed> {
        let stream = sink.is_some();
        let (url, body) = match self.wire {
            WireProtocol::OpenAiChat => (
                format!("{}/chat/completions", self.base_url),
                openai::build_body(request, stream, self.flavor).await?,
            ),
            WireProtocol::AnthropicMessages => (
                format!("{}/messages", self.base_url),
                anthropic::build_body(request, stream).await?,
            ),
            WireProtocol::GeminiGenerateContent => {
                let model = request.model.trim_start_matches("models/");
                let action = if stream {
                    "streamGenerateContent?alt=sse"
                } else {
                    "generateContent"
                };
                (
                    format!("{}/models/{model}:{action}", self.base_url),
                    gemini::build_body(request).await?,
                )
            }
            ref other => return Err(LlmError::Config(format!("HTTP 驱动不支持协议 {other}"))),
        };
        let response = self
            .authorize(self.client.post(url).json(&body))
            .send()
            .await?;
        let response = self.check_status(response).await?;
        match (sink, &self.wire) {
            (None, WireProtocol::OpenAiChat) => {
                openai::parse_response(&self.decode(response).await?, &self.name)
            }
            (None, WireProtocol::AnthropicMessages) => {
                anthropic::parse_response(&self.decode(response).await?, &self.name)
            }
            (None, _) => gemini::parse_response(&self.decode(response).await?, &self.name),
            (Some(sink), WireProtocol::OpenAiChat) => {
                let mut acc = openai::StreamAcc::default();
                read_sse(response, |event, data| {
                    acc.on_event(event, data, &sink, &self.name)
                })
                .await?;
                Ok(acc.finish())
            }
            (Some(sink), WireProtocol::AnthropicMessages) => {
                let mut acc = anthropic::StreamAcc::default();
                read_sse(response, |event, data| {
                    acc.on_event(event, data, &sink, &self.name)
                })
                .await?;
                Ok(acc.finish())
            }
            (Some(sink), _) => {
                let mut acc = gemini::StreamAcc::default();
                read_sse(response, |event, data| {
                    acc.on_event(event, data, &sink, &self.name)
                })
                .await?;
                Ok(acc.finish())
            }
        }
    }

    async fn check_status(&self, response: reqwest::Response) -> Result<reqwest::Response> {
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let body = response.text().await.unwrap_or_default();
        Err(LlmError::Status {
            provider: self.name.clone(),
            status: status.as_u16(),
            body: clip(&body),
        })
    }

    async fn decode(&self, response: reqwest::Response) -> Result<Value> {
        let text = response.text().await?;
        serde_json::from_str(&text).map_err(|err| LlmError::Decode {
            provider: self.name.clone(),
            message: format!("{err}；原文：{}", clip(&text)),
        })
    }
}

fn build_client(timeout_secs: u64) -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(timeout_secs))
        .user_agent(concat!("alba-llm/", env!("CARGO_PKG_VERSION")))
        .build()?)
}

#[async_trait]
impl LlmProvider for HttpProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(
        &self,
        request: &LlmRequest,
        sink: Option<EventSink>,
        cancel: &CancellationToken,
    ) -> Result<LlmResponse> {
        let started = Instant::now();
        let parsed = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(LlmError::Cancelled),
            parsed = self.send(request, sink) => parsed?,
        };
        Ok(parsed.into_response(&self.name, request, started.elapsed()))
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let url = match self.wire {
            WireProtocol::GeminiGenerateContent => {
                format!("{}/models?pageSize=1000", self.base_url)
            }
            _ => format!("{}/models", self.base_url),
        };
        let response = self.authorize(self.client.get(url)).send().await?;
        let body = self.decode(self.check_status(response).await?).await?;
        let mut models = Vec::new();
        if let Some(list) = body.get("data").and_then(Value::as_array) {
            for item in list {
                let mut info: ModelInfo =
                    serde_json::from_value(item.clone()).map_err(|err| LlmError::Decode {
                        provider: self.name.clone(),
                        message: err.to_string(),
                    })?;
                if info.display_name.is_none() {
                    info.display_name = item.get("name").and_then(Value::as_str).map(str::to_owned);
                }
                models.push(info);
            }
        } else if let Some(list) = body.get("models").and_then(Value::as_array) {
            for item in list {
                let name = item.get("name").and_then(Value::as_str).unwrap_or_default();
                let mut info = ModelInfo::new(name.trim_start_matches("models/"));
                info.display_name = item
                    .get("displayName")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                if let Some(object) = item.as_object() {
                    info.extra = object.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                }
                if let Some(limit) = item.get("outputTokenLimit").cloned() {
                    info.extra.insert("max_output_tokens".into(), limit);
                }
                models.push(info);
            }
        }
        Ok(models)
    }
}

// ───────────────────────────── 共用：解析结果与收尾 ─────────────────────────────

/// 各协议解析后的统一中间结果。
#[derive(Debug, Default)]
pub(crate) struct Parsed {
    pub content: Vec<ContentPart>,
    pub usage: TokenUsage,
    pub stop_reason: Option<StopReason>,
    pub actual_model: Option<String>,
    pub session_id: Option<String>,
    pub structured: Option<Value>,
}

impl Parsed {
    pub(crate) fn into_response(
        self,
        provider: &str,
        request: &LlmRequest,
        elapsed: Duration,
    ) -> LlmResponse {
        let tool_calls: Vec<ToolCall> = self
            .content
            .iter()
            .filter_map(|part| match part {
                ContentPart::ToolCall(call) => Some(call.clone()),
                _ => None,
            })
            .collect();
        let thinking: Vec<String> = self
            .content
            .iter()
            .filter_map(|part| match part {
                ContentPart::Thinking { text, .. } if !text.is_empty() => Some(text.clone()),
                _ => None,
            })
            .collect();
        let mut stop_reason = self.stop_reason.unwrap_or_default();
        if !tool_calls.is_empty() && stop_reason == StopReason::EndTurn {
            stop_reason = StopReason::ToolUse;
        }
        let mut response = LlmResponse {
            content: self.content,
            thinking: (!thinking.is_empty()).then(|| thinking.join("\n")),
            tool_calls,
            usage: self.usage,
            stop_reason,
            provider: provider.to_owned(),
            requested_model: request.model.clone(),
            actual_model: self
                .actual_model
                .filter(|m| !m.is_empty())
                .unwrap_or_else(|| request.model.clone()),
            elapsed_ms: elapsed.as_millis() as u64,
            structured: self.structured,
            session_id: self.session_id,
        };
        if response.structured.is_none() && request.json_schema.is_some() {
            response.structured = extract_json(&response.text());
        }
        response
    }
}

/// 把插槽 / 请求里的 `extra_body` 合并进请求体：同名覆盖，`null` 删除。
pub(crate) fn merge_extra(body: &mut Value, extra: &serde_json::Map<String, Value>) {
    if let Some(object) = body.as_object_mut() {
        for (key, value) in extra {
            if value.is_null() {
                object.remove(key);
            } else {
                object.insert(key.clone(), value.clone());
            }
        }
    }
}

/// 结构化输出的文字约定（协议没有原生 JSON Schema 约束时，写进系统提示词）。
pub(crate) fn json_schema_instruction(schema: &Value) -> String {
    format!(
        "最终回答只输出一个 JSON 对象，不要任何多余文字，必须符合下面的 JSON Schema：\n{}",
        serde_json::to_string_pretty(schema).unwrap_or_default()
    )
}

/// 工具参数：对象原样；字符串尝试按 JSON 解析（模型写坏了就保留原文）。
pub(crate) fn parse_arguments(raw: &str) -> Value {
    if raw.trim().is_empty() {
        return Value::Object(Default::default());
    }
    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_owned()))
}

pub(crate) fn arguments_text(arguments: &Value) -> String {
    match arguments {
        Value::String(text) => text.clone(),
        Value::Null => "{}".to_owned(),
        other => other.to_string(),
    }
}

pub(crate) fn u64_at(value: &Value, pointer: &str) -> u64 {
    value.pointer(pointer).and_then(Value::as_u64).unwrap_or(0)
}

// ───────────────────────────── 共用：SSE ─────────────────────────────

/// 逐个事件读 SSE。回调收到 `(event 名, data 的 JSON)`；`[DONE]` 与空 data 跳过。
async fn read_sse(
    response: reqwest::Response,
    mut on_event: impl FnMut(Option<&str>, &Value) -> Result<()>,
) -> Result<()> {
    let mut stream = response.bytes_stream();
    let mut buffer: Vec<u8> = Vec::new();
    while let Some(chunk) = stream.next().await {
        buffer.extend(chunk?.iter().copied().filter(|byte| *byte != b'\r'));
        while let Some(end) = find_blank_line(&buffer) {
            let raw: Vec<u8> = buffer.drain(..end + 2).collect();
            dispatch_sse_event(&raw, &mut on_event)?;
        }
    }
    if !buffer.is_empty() {
        dispatch_sse_event(&buffer, &mut on_event)?;
    }
    Ok(())
}

fn find_blank_line(buffer: &[u8]) -> Option<usize> {
    buffer.windows(2).position(|pair| pair == b"\n\n")
}

pub(crate) fn dispatch_sse_event(
    raw: &[u8],
    on_event: &mut impl FnMut(Option<&str>, &Value) -> Result<()>,
) -> Result<()> {
    let text = String::from_utf8_lossy(raw);
    let mut event: Option<&str> = None;
    let mut data = String::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("event:") {
            event = Some(rest.trim());
        } else if let Some(rest) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(rest.strip_prefix(' ').unwrap_or(rest));
        }
    }
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        return Ok(());
    }
    let value: Value = serde_json::from_str(data).map_err(|err| LlmError::Decode {
        provider: "SSE".into(),
        message: format!("{err}；原文：{}", clip(data)),
    })?;
    on_event(event, &value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_event_parsing_joins_data_lines_and_skips_done() {
        let mut seen = Vec::new();
        let mut collect = |event: Option<&str>, data: &Value| {
            seen.push((event.map(str::to_owned), data.clone()));
            Ok(())
        };
        dispatch_sse_event(
            b"event: message_start\ndata: {\"a\":\ndata: 1}\n",
            &mut collect,
        )
        .unwrap();
        dispatch_sse_event(b"data: [DONE]\n", &mut collect).unwrap();
        dispatch_sse_event(b": keep-alive comment\n", &mut collect).unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].0.as_deref(), Some("message_start"));
        assert_eq!(seen[0].1["a"], 1);
    }

    #[test]
    fn extra_body_overrides_and_deletes() {
        let mut body =
            serde_json::json!({"model": "m", "thinking": {"type": "disabled"}, "max_tokens": 10});
        let extra =
            serde_json::json!({"thinking": null, "max_tokens": 99, "service_tier": "priority"});
        merge_extra(&mut body, extra.as_object().unwrap());
        assert_eq!(
            body,
            serde_json::json!({"model": "m", "max_tokens": 99, "service_tier": "priority"})
        );
    }
}
