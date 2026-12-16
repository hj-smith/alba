//! OpenAI Chat Completions 兼容协议（Magpie / 本地网关 / OpenAI / DeepSeek / OpenRouter）。

use serde_json::{Value, json};

use super::{OpenAiFlavor, Parsed, arguments_text, merge_extra, parse_arguments, u64_at};
use crate::config::ThinkingLevel;
use crate::error::{LlmError, Result};
use crate::types::{
    ContentPart, EventSink, ImageDetail, ImageInput, LlmEvent, LlmRequest, Role, StopReason,
    TokenUsage, ToolCall, join_text,
};

pub(crate) async fn build_body(
    request: &LlmRequest,
    stream: bool,
    flavor: OpenAiFlavor,
) -> Result<Value> {
    let mut messages: Vec<Value> = Vec::new();
    if let Some(system) = request.system.as_deref().filter(|s| !s.is_empty()) {
        messages.push(json!({"role": "system", "content": system}));
    }
    for message in &request.messages {
        match message.role {
            Role::User => {
                // 工具结果必须紧跟在助手的 tool_calls 之后，单独成 `tool` 消息；
                // 工具返回的图像（tool 消息只收文字）放进随后的一条 user 消息里。
                let mut user_parts: Vec<Value> = Vec::new();
                for part in &message.content {
                    match part {
                        ContentPart::ToolResult(result) => {
                            let mut text = result.text();
                            let images: Vec<&ImageInput> = result.images().collect();
                            if text.is_empty() && !images.is_empty() {
                                text = format!("（返回了 {} 张图像，见下一条消息）", images.len());
                            }
                            if result.is_error {
                                text = format!("[工具报错] {text}");
                            }
                            messages.push(json!({"role": "tool", "tool_call_id": result.call_id, "content": text}));
                            if !images.is_empty() {
                                user_parts.push(json!({"type": "text", "text": format!("工具 {} 返回的图像（{} 张）：", result.name, images.len())}));
                                for image in images {
                                    user_parts.push(image_part(image, request.allow_images).await?);
                                }
                            }
                        }
                        ContentPart::Text { text } => {
                            user_parts.push(json!({"type": "text", "text": text}))
                        }
                        ContentPart::Image(image) => {
                            user_parts.push(image_part(image, request.allow_images).await?)
                        }
                        _ => {}
                    }
                }
                if !user_parts.is_empty() {
                    messages.push(json!({"role": "user", "content": user_parts}));
                }
            }
            Role::Assistant => {
                let text = join_text(&message.content);
                let reasoning: Vec<&str> = message
                    .content
                    .iter()
                    .filter_map(|part| match part {
                        ContentPart::Thinking { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect();
                let tool_calls: Vec<Value> = message
                    .content
                    .iter()
                    .filter_map(|part| match part {
                        ContentPart::ToolCall(call) => Some(json!({
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": arguments_text(&call.arguments)},
                        })),
                        _ => None,
                    })
                    .collect();
                let mut entry = json!({
                    "role": "assistant",
                    "content": if text.is_empty() { Value::Null } else { Value::String(text) },
                });
                if !tool_calls.is_empty() {
                    entry["tool_calls"] = Value::Array(tool_calls);
                }
                // DeepSeek 思考模式的工具循环要求把 reasoning_content 带回；OpenAI 官方不收这个字段。
                if flavor != OpenAiFlavor::OpenAi && !reasoning.is_empty() {
                    entry["reasoning_content"] = Value::String(reasoning.join("\n"));
                }
                messages.push(entry);
            }
        }
    }

    let mut body = json!({"model": request.model, "messages": messages});
    let token_key = if flavor == OpenAiFlavor::OpenAi {
        "max_completion_tokens"
    } else {
        "max_tokens"
    };
    body[token_key] = json!(request.max_output_tokens);
    if !request.tools.is_empty() {
        body["tools"] = request
            .tools
            .iter()
            .map(|tool| json!({"type": "function", "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters}}))
            .collect();
    }
    if let Some(temperature) = request.temperature {
        body["temperature"] = json!(temperature);
    }
    apply_thinking(&mut body, request.thinking, flavor);
    if let Some(schema) = &request.json_schema {
        body["response_format"] = json!({
            "type": "json_schema",
            "json_schema": {"name": "alba_output", "strict": false, "schema": schema},
        });
    }
    if stream {
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
    }
    merge_extra(&mut body, &request.extra_body);
    Ok(body)
}

fn effort(level: ThinkingLevel, flavor: OpenAiFlavor) -> &'static str {
    match (level, flavor) {
        (ThinkingLevel::Max, OpenAiFlavor::OpenAi) => "xhigh",
        (ThinkingLevel::XHigh | ThinkingLevel::Max, OpenAiFlavor::OpenRouter) => "high",
        _ => level.as_str(),
    }
}

fn apply_thinking(body: &mut Value, level: ThinkingLevel, flavor: OpenAiFlavor) {
    let on = level != ThinkingLevel::Off;
    match flavor {
        OpenAiFlavor::Magpie => {
            if on {
                body["thinking"] = json!({"type": "enabled"});
                body["reasoning_effort"] = json!(effort(level, flavor));
            } else {
                body["thinking"] = json!({"type": "disabled"});
            }
        }
        OpenAiFlavor::DeepSeek => {
            body["thinking"] = json!({"type": if on { "enabled" } else { "disabled" }});
        }
        OpenAiFlavor::OpenRouter => {
            if on {
                body["reasoning"] = json!({"effort": effort(level, flavor)});
            }
        }
        OpenAiFlavor::OpenAi | OpenAiFlavor::Gateway => {
            if on {
                body["reasoning_effort"] = json!(effort(level, flavor));
            }
        }
    }
}

async fn image_part(image: &ImageInput, allow: bool) -> Result<Value> {
    if !allow {
        return Ok(json!({"type": "text", "text": image.describe()}));
    }
    let (mime, data) = image.resolve().await?;
    let detail = match image.detail {
        ImageDetail::Original => "high",
        ref other => other.as_str(),
    };
    Ok(
        json!({"type": "image_url", "image_url": {"url": format!("data:{mime};base64,{data}"), "detail": detail}}),
    )
}

fn stop_reason(text: &str) -> StopReason {
    match text {
        "stop" => StopReason::EndTurn,
        "tool_calls" | "function_call" => StopReason::ToolUse,
        "length" => StopReason::MaxTokens,
        "content_filter" => StopReason::ContentFilter,
        other => StopReason::from_text(other),
    }
}

fn usage(value: &Value) -> TokenUsage {
    let prompt = u64_at(value, "/prompt_tokens");
    // OpenAI：prompt_tokens 含缓存命中；DeepSeek：单列 prompt_cache_hit_tokens
    let cached = value
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| u64_at(value, "/prompt_cache_hit_tokens"));
    TokenUsage {
        input_tokens: prompt.saturating_sub(cached),
        output_tokens: u64_at(value, "/completion_tokens"),
        reasoning_tokens: u64_at(value, "/completion_tokens_details/reasoning_tokens"),
        cache_read_tokens: cached,
        cache_write_tokens: 0,
    }
}

fn content_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn reasoning_text(message: &Value) -> Option<&str> {
    message
        .get("reasoning_content")
        .or_else(|| message.get("reasoning"))
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
}

pub(crate) fn parse_response(body: &Value, provider: &str) -> Result<Parsed> {
    if let Some(error) = body.get("error") {
        return Err(LlmError::Decode {
            provider: provider.to_owned(),
            message: error.to_string(),
        });
    }
    let choice = body.pointer("/choices/0").ok_or_else(|| LlmError::Decode {
        provider: provider.to_owned(),
        message: format!("响应里没有 choices：{body}"),
    })?;
    let message = &choice["message"];
    let mut content = Vec::new();
    if let Some(reasoning) = reasoning_text(message) {
        content.push(ContentPart::Thinking {
            text: reasoning.to_owned(),
            signature: None,
        });
    }
    let text = content_text(&message["content"]);
    if !text.is_empty() {
        content.push(ContentPart::Text { text });
    }
    for call in message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        content.push(ContentPart::ToolCall(ToolCall {
            id: call["id"].as_str().unwrap_or_default().to_owned(),
            name: call
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            arguments: parse_arguments(
                call.pointer("/function/arguments")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
            ),
            signature: None,
        }));
    }
    Ok(Parsed {
        content,
        usage: body.get("usage").map(usage).unwrap_or_default(),
        stop_reason: choice["finish_reason"].as_str().map(stop_reason),
        actual_model: body["model"].as_str().map(str::to_owned),
        ..Parsed::default()
    })
}

/// 流式累加器。
#[derive(Default)]
pub(crate) struct StreamAcc {
    text: String,
    reasoning: String,
    tools: Vec<(String, String, String)>,
    finish: Option<String>,
    usage: Option<TokenUsage>,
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
        if let Some(error) = data.get("error") {
            return Err(LlmError::Decode {
                provider: provider.to_owned(),
                message: error.to_string(),
            });
        }
        if let Some(model) = data.get("model").and_then(Value::as_str) {
            self.model = Some(model.to_owned());
        }
        for choice in data
            .get("choices")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let delta = &choice["delta"];
            if let Some(text) = delta
                .get("content")
                .and_then(Value::as_str)
                .filter(|t| !t.is_empty())
            {
                self.text.push_str(text);
                sink(LlmEvent::TextDelta {
                    text: text.to_owned(),
                });
            }
            if let Some(text) = reasoning_text(delta) {
                self.reasoning.push_str(text);
                sink(LlmEvent::ThinkingDelta {
                    text: text.to_owned(),
                });
            }
            for call in delta
                .get("tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let index = call
                    .get("index")
                    .and_then(Value::as_u64)
                    .unwrap_or(self.tools.len() as u64) as usize;
                while self.tools.len() <= index {
                    self.tools.push(Default::default());
                }
                let slot = &mut self.tools[index];
                if let Some(id) = call
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    slot.0 = id.to_owned();
                }
                if let Some(name) = call
                    .pointer("/function/name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    let first = slot.1.is_empty();
                    slot.1.push_str(name);
                    if first {
                        sink(LlmEvent::ToolCallStart {
                            id: slot.0.clone(),
                            name: slot.1.clone(),
                        });
                    }
                }
                if let Some(args) = call
                    .pointer("/function/arguments")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    slot.2.push_str(args);
                    sink(LlmEvent::ToolCallDelta {
                        id: slot.0.clone(),
                        arguments_delta: args.to_owned(),
                    });
                }
            }
            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                self.finish = Some(reason.to_owned());
            }
        }
        if let Some(raw) = data.get("usage").filter(|u| u.is_object()) {
            let parsed = usage(raw);
            sink(LlmEvent::Usage { usage: parsed });
            self.usage = Some(parsed);
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Parsed {
        let mut content = Vec::new();
        if !self.reasoning.is_empty() {
            content.push(ContentPart::Thinking {
                text: self.reasoning,
                signature: None,
            });
        }
        if !self.text.is_empty() {
            content.push(ContentPart::Text { text: self.text });
        }
        for (index, (id, name, args)) in self.tools.into_iter().enumerate() {
            content.push(ContentPart::ToolCall(ToolCall {
                id: if id.is_empty() {
                    format!("call_{index}")
                } else {
                    id
                },
                name,
                arguments: parse_arguments(&args),
                signature: None,
            }));
        }
        Parsed {
            content,
            usage: self.usage.unwrap_or_default(),
            stop_reason: self.finish.as_deref().map(stop_reason),
            actual_model: self.model,
            ..Parsed::default()
        }
    }
}
