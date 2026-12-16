//! Google Gemini API（`generateContent` / `streamGenerateContent?alt=sse`）：
//! `inlineData` 图像、`functionDeclarations` / `functionCall` / `functionResponse`、`thoughtSignature` 回传。

use serde_json::{Value, json};

use super::{Parsed, merge_extra, u64_at};
use crate::config::ThinkingLevel;
use crate::error::{LlmError, Result};
use crate::types::{
    ContentPart, EventSink, ImageInput, LlmEvent, LlmRequest, Role, StopReason, TokenUsage,
    ToolCall,
};

/// 我们给没有 id 的 functionCall 起的编号前缀；回传时不带 id 字段。
const SYNTHETIC_ID: &str = "gemini_call_";

pub(crate) async fn build_body(request: &LlmRequest) -> Result<Value> {
    let mut contents: Vec<Value> = Vec::new();
    for message in &request.messages {
        let mut parts: Vec<Value> = Vec::new();
        match message.role {
            Role::User => {
                let mut tool_images: Vec<Value> = Vec::new();
                for part in &message.content {
                    if let ContentPart::ToolResult(result) = part {
                        let key = if result.is_error { "error" } else { "result" };
                        let mut response =
                            json!({"name": result.name, "response": {key: result.text()}});
                        if !result.call_id.starts_with(SYNTHETIC_ID) {
                            response["id"] = json!(result.call_id);
                        }
                        parts.push(json!({"functionResponse": response}));
                        let images: Vec<&ImageInput> = result.images().collect();
                        if !images.is_empty() {
                            tool_images.push(json!({"text": format!("工具 {} 返回的图像（{} 张）：", result.name, images.len())}));
                            for image in images {
                                tool_images.push(image_part(image, request.allow_images).await?);
                            }
                        }
                    }
                }
                parts.extend(tool_images);
                for part in &message.content {
                    match part {
                        ContentPart::Text { text } if !text.is_empty() => {
                            parts.push(json!({"text": text}))
                        }
                        ContentPart::Image(image) => {
                            parts.push(image_part(image, request.allow_images).await?)
                        }
                        _ => {}
                    }
                }
            }
            Role::Assistant => {
                for part in &message.content {
                    match part {
                        ContentPart::Text { text } if !text.is_empty() => {
                            parts.push(json!({"text": text}))
                        }
                        ContentPart::ToolCall(call) => {
                            let mut function_call =
                                json!({"name": call.name, "args": call.arguments});
                            if !call.id.starts_with(SYNTHETIC_ID) && !call.id.is_empty() {
                                function_call["id"] = json!(call.id);
                            }
                            let mut entry = json!({"functionCall": function_call});
                            if let Some(signature) = &call.signature {
                                entry["thoughtSignature"] = json!(signature);
                            }
                            parts.push(entry);
                        }
                        _ => {}
                    }
                }
            }
        }
        if !parts.is_empty() {
            let role = if message.role == Role::User {
                "user"
            } else {
                "model"
            };
            contents.push(json!({"role": role, "parts": parts}));
        }
    }

    let mut generation = json!({"maxOutputTokens": request.max_output_tokens});
    if let Some(temperature) = request.temperature {
        generation["temperature"] = json!(temperature);
    }
    let legacy = request.model.contains("gemini-2") || request.model.contains("gemini-1");
    generation["thinkingConfig"] = match (request.thinking, legacy) {
        (ThinkingLevel::Off, true) => json!({"thinkingBudget": 0}),
        (level, true) => json!({"thinkingBudget": level.budget_tokens(), "includeThoughts": true}),
        (ThinkingLevel::Off, false) => json!({"includeThoughts": false}),
        (level, false) => json!({
            "thinkingLevel": match level { ThinkingLevel::Low => "low", ThinkingLevel::Medium => "medium", _ => "high" },
            "includeThoughts": true,
        }),
    };
    if let Some(schema) = &request.json_schema {
        generation["responseMimeType"] = json!("application/json");
        generation["responseJsonSchema"] = schema.clone();
    }

    let mut body = json!({"contents": contents, "generationConfig": generation});
    if let Some(system) = request.system.as_deref().filter(|s| !s.is_empty()) {
        body["systemInstruction"] = json!({"parts": [{"text": system}]});
    }
    if !request.tools.is_empty() {
        let declarations: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| json!({"name": tool.name, "description": tool.description, "parametersJsonSchema": tool.parameters}))
            .collect();
        body["tools"] = json!([{"functionDeclarations": declarations}]);
    }
    merge_extra(&mut body, &request.extra_body);
    Ok(body)
}

async fn image_part(image: &ImageInput, allow: bool) -> Result<Value> {
    if !allow {
        return Ok(json!({"text": image.describe()}));
    }
    let (mime, data) = image.resolve().await?;
    Ok(json!({"inlineData": {"mimeType": mime, "data": data}}))
}

fn stop_reason(text: &str) -> StopReason {
    match text {
        "STOP" => StopReason::EndTurn,
        "MAX_TOKENS" => StopReason::MaxTokens,
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" | "IMAGE_SAFETY" => {
            StopReason::ContentFilter
        }
        other => StopReason::Other(other.to_ascii_lowercase()),
    }
}

fn usage(meta: &Value) -> TokenUsage {
    let cached = u64_at(meta, "/cachedContentTokenCount");
    let thoughts = u64_at(meta, "/thoughtsTokenCount");
    TokenUsage {
        input_tokens: u64_at(meta, "/promptTokenCount").saturating_sub(cached),
        output_tokens: u64_at(meta, "/candidatesTokenCount") + thoughts,
        reasoning_tokens: thoughts,
        cache_read_tokens: cached,
        cache_write_tokens: 0,
    }
}

fn check_error(body: &Value, provider: &str) -> Result<()> {
    match body.get("error") {
        Some(error) => Err(LlmError::Decode {
            provider: provider.to_owned(),
            message: error
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| error.to_string()),
        }),
        None => Ok(()),
    }
}

pub(crate) fn parse_response(body: &Value, provider: &str) -> Result<Parsed> {
    check_error(body, provider)?;
    let mut acc = StreamAcc::default();
    acc.absorb(body, None);
    Ok(acc.finish())
}

/// 流式累加器（每个 SSE 块都是一份完整的 GenerateContentResponse 增量）。非流式也复用它。
#[derive(Default)]
pub(crate) struct StreamAcc {
    content: Vec<ContentPart>,
    calls: usize,
    usage: TokenUsage,
    finish: Option<String>,
    model: Option<String>,
}

impl StreamAcc {
    pub(crate) fn on_event(
        &mut self,
        _event: Option<&str>,
        data: &Value,
        sink: &EventSink,
        provider: &str,
    ) -> Result<()> {
        check_error(data, provider)?;
        self.absorb(data, Some(sink));
        Ok(())
    }

    fn absorb(&mut self, data: &Value, sink: Option<&EventSink>) {
        let emit = |event: LlmEvent| {
            if let Some(sink) = sink {
                sink(event);
            }
        };
        if let Some(model) = data.get("modelVersion").and_then(Value::as_str) {
            self.model = Some(model.to_owned());
        }
        if let Some(meta) = data.get("usageMetadata") {
            self.usage = usage(meta);
            emit(LlmEvent::Usage { usage: self.usage });
        }
        let Some(candidate) = data.pointer("/candidates/0") else {
            return;
        };
        if let Some(reason) = candidate.get("finishReason").and_then(Value::as_str) {
            self.finish = Some(reason.to_owned());
        }
        for part in candidate
            .pointer("/content/parts")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let signature = part
                .get("thoughtSignature")
                .and_then(Value::as_str)
                .map(str::to_owned);
            if let Some(call) = part.get("functionCall") {
                let id = call
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("{SYNTHETIC_ID}{}", self.calls));
                self.calls += 1;
                let name = call["name"].as_str().unwrap_or_default().to_owned();
                emit(LlmEvent::ToolCallStart {
                    id: id.clone(),
                    name: name.clone(),
                });
                self.content.push(ContentPart::ToolCall(ToolCall {
                    id,
                    name,
                    arguments: call.get("args").cloned().unwrap_or_else(|| json!({})),
                    signature,
                }));
            } else if let Some(text) = part.get("text").and_then(Value::as_str) {
                if part.get("thought").and_then(Value::as_bool) == Some(true) {
                    emit(LlmEvent::ThinkingDelta {
                        text: text.to_owned(),
                    });
                    match self.content.last_mut() {
                        Some(ContentPart::Thinking { text: existing, .. }) => {
                            existing.push_str(text)
                        }
                        _ => self.content.push(ContentPart::Thinking {
                            text: text.to_owned(),
                            signature,
                        }),
                    }
                } else {
                    emit(LlmEvent::TextDelta {
                        text: text.to_owned(),
                    });
                    match self.content.last_mut() {
                        Some(ContentPart::Text { text: existing }) => existing.push_str(text),
                        _ => self.content.push(ContentPart::Text {
                            text: text.to_owned(),
                        }),
                    }
                }
            }
        }
    }

    pub(crate) fn finish(self) -> Parsed {
        Parsed {
            content: self.content,
            usage: self.usage,
            stop_reason: self.finish.as_deref().map(stop_reason),
            actual_model: self.model,
            ..Parsed::default()
        }
    }
}
