//! Anthropic Messages API（`/v1/messages`）：图像 base64、`tool_use` / `tool_result`（结果可含图）、
//! `thinking` 块（带签名原样回传）、`cache_control` Prompt Caching。

use serde_json::{Value, json};

use super::{Parsed, json_schema_instruction, merge_extra, u64_at};
use crate::config::ThinkingLevel;
use crate::error::{LlmError, Result};
use crate::types::{
    ContentPart, EventSink, ImageInput, LlmEvent, LlmRequest, Role, StopReason, TokenUsage,
    ToolCall,
};

const CACHE: fn() -> Value = || json!({"type": "ephemeral"});

pub(crate) async fn build_body(request: &LlmRequest, stream: bool) -> Result<Value> {
    let mut system_text = request.system.clone().unwrap_or_default();
    if let Some(schema) = &request.json_schema {
        if !system_text.is_empty() {
            system_text.push_str("\n\n");
        }
        system_text.push_str(&json_schema_instruction(schema));
    }

    let mut messages: Vec<Value> = Vec::new();
    for message in &request.messages {
        let mut blocks: Vec<Value> = Vec::new();
        match message.role {
            Role::User => {
                // tool_result 必须排在用户内容最前面
                for part in &message.content {
                    if let ContentPart::ToolResult(result) = part {
                        let mut inner: Vec<Value> = Vec::new();
                        for item in &result.content {
                            match item {
                                ContentPart::Text { text } if !text.is_empty() => {
                                    inner.push(json!({"type": "text", "text": text}))
                                }
                                ContentPart::Image(image) => {
                                    inner.push(image_block(image, request.allow_images).await?)
                                }
                                _ => {}
                            }
                        }
                        let mut block = json!({"type": "tool_result", "tool_use_id": result.call_id, "content": inner});
                        if result.is_error {
                            block["is_error"] = json!(true);
                        }
                        blocks.push(block);
                    }
                }
                for part in &message.content {
                    match part {
                        ContentPart::Text { text } if !text.is_empty() => {
                            blocks.push(json!({"type": "text", "text": text}))
                        }
                        ContentPart::Image(image) => {
                            blocks.push(image_block(image, request.allow_images).await?)
                        }
                        _ => {}
                    }
                }
            }
            Role::Assistant => {
                for part in &message.content {
                    match part {
                        // 没有签名的思考（来自别家模型）不能回传给 Anthropic，跳过
                        ContentPart::Thinking { text, signature: Some(signature) } => {
                            blocks.push(json!({"type": "thinking", "thinking": text, "signature": signature}))
                        }
                        ContentPart::RedactedThinking { data } => blocks.push(json!({"type": "redacted_thinking", "data": data})),
                        ContentPart::Text { text } if !text.is_empty() => blocks.push(json!({"type": "text", "text": text})),
                        ContentPart::ToolCall(call) => blocks.push(json!({
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.name,
                            "input": if call.arguments.is_object() { call.arguments.clone() } else { json!({"value": call.arguments}) },
                        })),
                        _ => {}
                    }
                }
            }
        }
        if !blocks.is_empty() {
            let role = if message.role == Role::User {
                "user"
            } else {
                "assistant"
            };
            messages.push(json!({"role": role, "content": blocks}));
        }
    }

    let thinking_on = request.thinking != ThinkingLevel::Off;
    let budget = request.thinking.budget_tokens();
    let max_tokens = if thinking_on {
        request.max_output_tokens.max(budget + 4_096)
    } else {
        request.max_output_tokens
    };
    let mut body = json!({"model": request.model, "max_tokens": max_tokens, "messages": messages});

    if !system_text.is_empty() {
        let mut block = json!({"type": "text", "text": system_text});
        if request.prompt_cache {
            block["cache_control"] = CACHE();
        }
        body["system"] = json!([block]);
    }
    if !request.tools.is_empty() {
        let mut tools: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| json!({"name": tool.name, "description": tool.description, "input_schema": tool.parameters}))
            .collect();
        if request.prompt_cache
            && let Some(last) = tools.last_mut()
        {
            last["cache_control"] = CACHE();
        }
        body["tools"] = Value::Array(tools);
    }
    // 第三个缓存断点：最后一条用户消息的最后一块，让多轮看图循环的历史前缀命中缓存
    if request.prompt_cache
        && let Some(last) = body["messages"].as_array_mut().and_then(|m| m.last_mut())
        && last["role"] == "user"
        && let Some(block) = last["content"].as_array_mut().and_then(|b| b.last_mut())
    {
        block["cache_control"] = CACHE();
    }
    if thinking_on {
        body["thinking"] = json!({"type": "enabled", "budget_tokens": budget});
    } else if let Some(temperature) = request.temperature {
        body["temperature"] = json!(temperature);
    }
    if stream {
        body["stream"] = json!(true);
    }
    merge_extra(&mut body, &request.extra_body);
    Ok(body)
}

async fn image_block(image: &ImageInput, allow: bool) -> Result<Value> {
    if !allow {
        return Ok(json!({"type": "text", "text": image.describe()}));
    }
    let (mime, data) = image.resolve().await?;
    Ok(json!({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}}))
}

fn usage(value: &Value) -> TokenUsage {
    TokenUsage {
        input_tokens: u64_at(value, "/input_tokens"),
        output_tokens: u64_at(value, "/output_tokens"),
        reasoning_tokens: 0,
        cache_read_tokens: u64_at(value, "/cache_read_input_tokens"),
        cache_write_tokens: u64_at(value, "/cache_creation_input_tokens"),
    }
}

fn block_to_part(block: &Value) -> Option<ContentPart> {
    match block["type"].as_str()? {
        "text" => Some(ContentPart::Text {
            text: block["text"].as_str().unwrap_or_default().to_owned(),
        }),
        "thinking" => Some(ContentPart::Thinking {
            text: block["thinking"].as_str().unwrap_or_default().to_owned(),
            signature: block["signature"].as_str().map(str::to_owned),
        }),
        "redacted_thinking" => Some(ContentPart::RedactedThinking {
            data: block["data"].as_str().unwrap_or_default().to_owned(),
        }),
        "tool_use" => Some(ContentPart::ToolCall(ToolCall {
            id: block["id"].as_str().unwrap_or_default().to_owned(),
            name: block["name"].as_str().unwrap_or_default().to_owned(),
            arguments: block.get("input").cloned().unwrap_or_else(|| json!({})),
            signature: None,
        })),
        _ => None,
    }
}

fn api_error(provider: &str, body: &Value) -> LlmError {
    LlmError::Decode {
        provider: provider.to_owned(),
        message: body
            .pointer("/error/message")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| body.to_string()),
    }
}

pub(crate) fn parse_response(body: &Value, provider: &str) -> Result<Parsed> {
    if body["type"] == "error" {
        return Err(api_error(provider, body));
    }
    Ok(Parsed {
        content: body["content"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(block_to_part)
            .collect(),
        usage: usage(&body["usage"]),
        stop_reason: body["stop_reason"].as_str().map(StopReason::from_text),
        actual_model: body["model"].as_str().map(str::to_owned),
        ..Parsed::default()
    })
}

#[derive(Default)]
struct Block {
    kind: String,
    text: String,
    signature: Option<String>,
    id: String,
    name: String,
    json: String,
}

/// 流式累加器。
#[derive(Default)]
pub(crate) struct StreamAcc {
    blocks: Vec<Block>,
    usage: TokenUsage,
    stop: Option<String>,
    model: Option<String>,
}

impl StreamAcc {
    pub(crate) fn on_event(
        &mut self,
        event: Option<&str>,
        data: &Value,
        sink: &EventSink,
        provider: &str,
    ) -> Result<()> {
        let kind = data["type"].as_str().or(event).unwrap_or_default();
        match kind {
            "message_start" => {
                self.model = data
                    .pointer("/message/model")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                self.usage = usage(&data["message"]["usage"]);
            }
            "content_block_start" => {
                let index = data["index"].as_u64().unwrap_or(self.blocks.len() as u64) as usize;
                while self.blocks.len() <= index {
                    self.blocks.push(Block::default());
                }
                let start = &data["content_block"];
                let block = &mut self.blocks[index];
                block.kind = start["type"].as_str().unwrap_or_default().to_owned();
                block.id = start["id"].as_str().unwrap_or_default().to_owned();
                block.name = start["name"].as_str().unwrap_or_default().to_owned();
                block.text = start["text"]
                    .as_str()
                    .or(start["thinking"].as_str())
                    .or(start["data"].as_str())
                    .unwrap_or_default()
                    .to_owned();
                if block.kind == "tool_use" {
                    sink(LlmEvent::ToolCallStart {
                        id: block.id.clone(),
                        name: block.name.clone(),
                    });
                }
            }
            "content_block_delta" => {
                let index = data["index"].as_u64().unwrap_or(0) as usize;
                let Some(block) = self.blocks.get_mut(index) else {
                    return Ok(());
                };
                let delta = &data["delta"];
                match delta["type"].as_str().unwrap_or_default() {
                    "text_delta" => {
                        let text = delta["text"].as_str().unwrap_or_default();
                        block.text.push_str(text);
                        sink(LlmEvent::TextDelta {
                            text: text.to_owned(),
                        });
                    }
                    "thinking_delta" => {
                        let text = delta["thinking"].as_str().unwrap_or_default();
                        block.text.push_str(text);
                        sink(LlmEvent::ThinkingDelta {
                            text: text.to_owned(),
                        });
                    }
                    "signature_delta" => {
                        block
                            .signature
                            .get_or_insert_with(String::new)
                            .push_str(delta["signature"].as_str().unwrap_or_default());
                    }
                    "input_json_delta" => {
                        let part = delta["partial_json"].as_str().unwrap_or_default();
                        block.json.push_str(part);
                        sink(LlmEvent::ToolCallDelta {
                            id: block.id.clone(),
                            arguments_delta: part.to_owned(),
                        });
                    }
                    _ => {}
                }
            }
            "message_delta" => {
                if let Some(stop) = data.pointer("/delta/stop_reason").and_then(Value::as_str) {
                    self.stop = Some(stop.to_owned());
                }
                let usage_delta = &data["usage"];
                if let Some(output) = usage_delta["output_tokens"].as_u64() {
                    self.usage.output_tokens = output;
                }
                // 新版接口在 message_delta 里给累计输入
                if let Some(input) = usage_delta["input_tokens"].as_u64() {
                    self.usage.input_tokens = input;
                }
                sink(LlmEvent::Usage { usage: self.usage });
            }
            "error" => return Err(api_error(provider, data)),
            _ => {}
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Parsed {
        let content = self
            .blocks
            .into_iter()
            .filter_map(|block| match block.kind.as_str() {
                "text" => Some(ContentPart::Text { text: block.text }),
                "thinking" => Some(ContentPart::Thinking {
                    text: block.text,
                    signature: block.signature,
                }),
                "redacted_thinking" => Some(ContentPart::RedactedThinking { data: block.text }),
                "tool_use" => Some(ContentPart::ToolCall(ToolCall {
                    id: block.id,
                    name: block.name,
                    arguments: super::parse_arguments(&block.json),
                    signature: None,
                })),
                _ => None,
            })
            .collect();
        Parsed {
            content,
            usage: self.usage,
            stop_reason: self.stop.as_deref().map(StopReason::from_text),
            actual_model: self.model,
            ..Parsed::default()
        }
    }
}
