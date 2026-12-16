//! HTTP 三协议：请求序列化快照、非流式 / 流式解析、模型列表、报错原文。全部打本机 Mock 服务器，不花推理额度。

mod common;

use std::sync::{Arc, Mutex};

use alba_llm::{
    CancellationToken, ContentPart, HttpProvider, ImageDetail, LlmError, LlmEvent, LlmProvider,
    LlmRequest, Message, OpenAiFlavor, StopReason, ThinkingLevel, ToolCall, ToolResult, ToolSpec,
    WireProtocol,
};
use common::{Canned, MockServer, tiny_webp};
use serde_json::json;

/// 一份覆盖所有要素的多模态多轮请求：系统提示、原图、带签名的思考、工具调用、含图的工具结果、工具表、思考档、缓存、结构化输出。
fn rich_request(model: &str) -> LlmRequest {
    let mut request = LlmRequest::new(
        model,
        vec![
            Message::user(vec![
                ContentPart::text("这张夜景高光有点溢出，帮我修。"),
                ContentPart::Image(tiny_webp().with_detail(ImageDetail::Low)),
            ]),
            Message::assistant(vec![
                ContentPart::Thinking {
                    text: "先看直方图和预览。".into(),
                    signature: Some("sig-abc".into()),
                },
                ContentPart::text("我先渲染一张预览。"),
                ContentPart::ToolCall(ToolCall {
                    id: "call_1".into(),
                    name: "render_preview".into(),
                    arguments: json!({"size": 1024}),
                    signature: Some("gem-sig-1".into()),
                }),
            ]),
            Message::user(vec![ContentPart::ToolResult(ToolResult {
                call_id: "call_1".into(),
                name: "render_preview".into(),
                content: vec![
                    ContentPart::text("曝光 +0.0 EV 的预览"),
                    ContentPart::Image(tiny_webp()),
                ],
                is_error: false,
            })]),
        ],
    );
    request.system = Some("你是 Alba 暗房主创。".into());
    request.tools = vec![ToolSpec {
        name: "set_exposure".into(),
        description: "设置曝光（EV）".into(),
        parameters: json!({"type": "object", "properties": {"ev": {"type": "number"}}, "required": ["ev"]}),
    }];
    request.thinking = ThinkingLevel::High;
    request.max_output_tokens = 8_000;
    request.prompt_cache = true;
    request.json_schema = Some(json!({"type": "object", "properties": {"ev": {"type": "number"}}}));
    request
        .extra_body
        .insert("service_tier".into(), json!("priority"));
    request
}

fn collect_events() -> (alba_llm::EventSink, Arc<Mutex<Vec<LlmEvent>>>) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink_events = events.clone();
    (
        Arc::new(move |e| sink_events.lock().unwrap().push(e)),
        events,
    )
}

// ───────────────────────────── OpenAI 兼容 / Magpie ─────────────────────────────

#[tokio::test]
async fn openai_magpie_request_snapshot_and_tool_call_parse() {
    let server = MockServer::start().await;
    server.push(Canned::json(json!({
        "model": "codex/gpt-6.3-astra-2026-12",
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": null,
                "reasoning_content": "高光压一点。",
                "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "set_exposure", "arguments": "{\"ev\": -0.3}"}}]
            }
        }],
        "usage": {"prompt_tokens": 1500, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 1200}, "completion_tokens_details": {"reasoning_tokens": 25}}
    })));
    let provider = HttpProvider::new(
        "Magpie",
        WireProtocol::OpenAiChat,
        format!("{}/v1", server.base_url),
        None,
    )
    .unwrap()
    .with_flavor(OpenAiFlavor::Magpie);
    let response = provider
        .complete(
            &rich_request("codex/gpt-6.3-astra"),
            None,
            &CancellationToken::new(),
        )
        .await
        .unwrap();

    let recorded = server.recorded();
    assert_eq!(recorded[0].path, "/v1/chat/completions");
    insta::assert_json_snapshot!("openai_magpie_request", recorded[0].body);

    assert_eq!(response.actual_model, "codex/gpt-6.3-astra-2026-12");
    assert_eq!(response.requested_model, "codex/gpt-6.3-astra");
    assert_eq!(response.stop_reason, StopReason::ToolUse);
    assert_eq!(response.tool_calls[0].arguments, json!({"ev": -0.3}));
    assert_eq!(response.thinking.as_deref(), Some("高光压一点。"));
    assert_eq!(response.usage.input_tokens, 300);
    assert_eq!(response.usage.cache_read_tokens, 1200);
    assert_eq!(response.usage.reasoning_tokens, 25);
}

#[tokio::test]
async fn openai_official_uses_max_completion_tokens_and_no_reasoning_echo() {
    let server = MockServer::start().await;
    server.push(Canned::json(json!({"model": "gpt-6", "choices": [{"finish_reason": "stop", "message": {"content": "{\"ev\": -0.3}"}}]})));
    let provider = HttpProvider::new(
        "OpenAI",
        WireProtocol::OpenAiChat,
        &server.base_url,
        Some("sk-test".into()),
    )
    .unwrap()
    .with_flavor(OpenAiFlavor::OpenAi);
    let mut request = rich_request("gpt-6");
    request.thinking = ThinkingLevel::Max;
    let response = provider
        .complete(&request, None, &CancellationToken::new())
        .await
        .unwrap();
    let recorded = &server.recorded()[0];
    assert_eq!(recorded.header("authorization"), Some("Bearer sk-test"));
    assert_eq!(recorded.body["max_completion_tokens"], 8000);
    assert!(recorded.body.get("max_tokens").is_none());
    assert_eq!(recorded.body["reasoning_effort"], "xhigh");
    assert!(
        recorded.body["messages"][2]
            .get("reasoning_content")
            .is_none()
    );
    assert_eq!(response.structured, Some(json!({"ev": -0.3})));
}

#[tokio::test]
async fn openai_stream_accumulates_text_reasoning_and_tool_deltas() {
    let server = MockServer::start().await;
    server.push(Canned::sse(&[
        (None, json!({"model": "deepseek-v4.1-flash", "choices": [{"delta": {"reasoning_content": "想"}}]})),
        (None, json!({"choices": [{"delta": {"content": "曝光"}}]})),
        (None, json!({"choices": [{"delta": {"content": "偏高"}}]})),
        (None, json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c9", "function": {"name": "set_exposure", "arguments": "{\"ev\""}}]}}]})),
        (None, json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": -0.5}"}}]}, "finish_reason": "tool_calls"}]})),
        (None, json!({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 7}})),
    ]));
    let provider = HttpProvider::new("Magpie", WireProtocol::OpenAiChat, &server.base_url, None)
        .unwrap()
        .with_flavor(OpenAiFlavor::Magpie);
    let (sink, events) = collect_events();
    let mut request = LlmRequest::new(
        "opencode-go/deepseek-v4.1-flash",
        vec![Message::user_text("看看")],
    );
    request.thinking = ThinkingLevel::Off;
    let response = provider
        .complete(&request, Some(sink), &CancellationToken::new())
        .await
        .unwrap();

    let body = &server.recorded()[0].body;
    assert_eq!(body["stream"], true);
    assert_eq!(body["stream_options"]["include_usage"], true);
    assert_eq!(body["thinking"]["type"], "disabled");
    assert_eq!(response.text(), "曝光偏高");
    assert_eq!(response.thinking.as_deref(), Some("想"));
    assert_eq!(response.tool_calls[0].arguments, json!({"ev": -0.5}));
    assert_eq!(response.usage.output_tokens, 7);
    assert_eq!(response.actual_model, "deepseek-v4.1-flash");
    let events = events.lock().unwrap();
    assert!(events.contains(&LlmEvent::TextDelta {
        text: "曝光".into()
    }));
    assert!(events.contains(&LlmEvent::ToolCallStart {
        id: "c9".into(),
        name: "set_exposure".into()
    }));
}

#[tokio::test]
async fn images_become_text_when_model_cannot_see() {
    let server = MockServer::start().await;
    server.push(Canned::json(
        json!({"choices": [{"finish_reason": "stop", "message": {"content": "好"}}]}),
    ));
    let provider = HttpProvider::new("DeepSeek", WireProtocol::OpenAiChat, &server.base_url, None)
        .unwrap()
        .with_flavor(OpenAiFlavor::DeepSeek);
    let mut request = rich_request("deepseek-v4.1-flash");
    request.allow_images = false;
    provider
        .complete(&request, None, &CancellationToken::new())
        .await
        .unwrap();
    let body = serde_json::to_string(&server.recorded()[0].body).unwrap();
    assert!(!body.contains("image_url"));
    assert!(body.contains("[图像：image/webp"));
    assert!(body.contains("\"thinking\":{\"type\":\"enabled\"}"));
}

// ───────────────────────────── Anthropic ─────────────────────────────

#[tokio::test]
async fn anthropic_request_snapshot_and_parse() {
    let server = MockServer::start().await;
    server.push(Canned::json(json!({
        "type": "message",
        "model": "claude-opus-5-5-20261201",
        "stop_reason": "tool_use",
        "content": [
            {"type": "thinking", "thinking": "压高光", "signature": "sig-xyz"},
            {"type": "text", "text": "调低曝光。"},
            {"type": "tool_use", "id": "toolu_1", "name": "set_exposure", "input": {"ev": -0.3}}
        ],
        "usage": {"input_tokens": 20, "output_tokens": 60, "cache_read_input_tokens": 4000, "cache_creation_input_tokens": 300}
    })));
    let provider = HttpProvider::new(
        "Anthropic",
        WireProtocol::AnthropicMessages,
        format!("{}/v1", server.base_url),
        Some("sk-ant".into()),
    )
    .unwrap();
    let response = provider
        .complete(
            &rich_request("claude-opus-5-5"),
            None,
            &CancellationToken::new(),
        )
        .await
        .unwrap();

    let recorded = &server.recorded()[0];
    assert_eq!(recorded.path, "/v1/messages");
    assert_eq!(recorded.header("x-api-key"), Some("sk-ant"));
    assert_eq!(recorded.header("anthropic-version"), Some("2023-06-01"));
    insta::assert_json_snapshot!("anthropic_request", recorded.body);

    assert_eq!(response.actual_model, "claude-opus-5-5-20261201");
    assert_eq!(response.tool_calls[0].name, "set_exposure");
    assert_eq!(response.usage.cache_read_tokens, 4000);
    assert_eq!(response.usage.cache_write_tokens, 300);
    // 思考签名进了历史，下一轮可原样回传
    assert!(
        response
            .assistant_message()
            .content
            .contains(&ContentPart::Thinking {
                text: "压高光".into(),
                signature: Some("sig-xyz".into())
            })
    );
}

#[tokio::test]
async fn anthropic_stream_events() {
    let server = MockServer::start().await;
    server.push(Canned::sse(&[
        (Some("message_start"), json!({"type": "message_start", "message": {"model": "claude-sonnet-5-5", "usage": {"input_tokens": 11, "cache_read_input_tokens": 900}}})),
        (Some("content_block_start"), json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}})),
        (Some("content_block_delta"), json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "看高光"}})),
        (Some("content_block_delta"), json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG"}})),
        (Some("content_block_start"), json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}})),
        (Some("content_block_delta"), json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "好的"}})),
        (Some("content_block_start"), json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_9", "name": "render_preview"}})),
        (Some("content_block_delta"), json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"size\":"}})),
        (Some("content_block_delta"), json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": " 512}"}})),
        (Some("message_delta"), json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 33}})),
        (Some("message_stop"), json!({"type": "message_stop"})),
    ]));
    let provider = HttpProvider::new(
        "Anthropic",
        WireProtocol::AnthropicMessages,
        &server.base_url,
        Some("k".into()),
    )
    .unwrap();
    let (sink, events) = collect_events();
    let response = provider
        .complete(
            &LlmRequest::new("claude-sonnet-5-5", vec![Message::user_text("修图")]),
            Some(sink),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        response.content[0],
        ContentPart::Thinking {
            text: "看高光".into(),
            signature: Some("SIG".into())
        }
    );
    assert_eq!(response.text(), "好的");
    assert_eq!(response.tool_calls[0].arguments, json!({"size": 512}));
    assert_eq!(response.stop_reason, StopReason::ToolUse);
    assert_eq!(
        (
            response.usage.input_tokens,
            response.usage.cache_read_tokens,
            response.usage.output_tokens
        ),
        (11, 900, 33)
    );
    assert!(events.lock().unwrap().contains(&LlmEvent::ThinkingDelta {
        text: "看高光".into()
    }));
}

#[tokio::test]
async fn anthropic_stream_error_event_is_reported() {
    let server = MockServer::start().await;
    server.push(Canned::sse(&[(
        Some("error"),
        json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}),
    )]));
    let provider = HttpProvider::new(
        "Anthropic",
        WireProtocol::AnthropicMessages,
        &server.base_url,
        Some("k".into()),
    )
    .unwrap();
    let (sink, _) = collect_events();
    let err = provider
        .complete(
            &LlmRequest::new("claude-opus-5-5", vec![Message::user_text("x")]),
            Some(sink),
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("Overloaded"), "{err}");
}

// ───────────────────────────── Gemini ─────────────────────────────

#[tokio::test]
async fn gemini_request_snapshot_and_function_call_parse() {
    let server = MockServer::start().await;
    server.push(Canned::json(json!({
        "modelVersion": "gemini-4-pro-001",
        "candidates": [{
            "finishReason": "STOP",
            "content": {"role": "model", "parts": [
                {"text": "看了预览，", "thought": true},
                {"text": "压一点曝光。"},
                {"functionCall": {"name": "set_exposure", "args": {"ev": -0.3}}, "thoughtSignature": "TS1"}
            ]}
        }],
        "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 30, "thoughtsTokenCount": 70, "cachedContentTokenCount": 600}
    })));
    let provider = HttpProvider::new(
        "Gemini",
        WireProtocol::GeminiGenerateContent,
        format!("{}/v1beta", server.base_url),
        Some("g-key".into()),
    )
    .unwrap();
    let response = provider
        .complete(
            &rich_request("gemini-4-pro"),
            None,
            &CancellationToken::new(),
        )
        .await
        .unwrap();

    let recorded = &server.recorded()[0];
    assert_eq!(recorded.path, "/v1beta/models/gemini-4-pro:generateContent");
    assert_eq!(recorded.header("x-goog-api-key"), Some("g-key"));
    insta::assert_json_snapshot!("gemini_request", recorded.body);

    assert_eq!(response.actual_model, "gemini-4-pro-001");
    assert_eq!(response.stop_reason, StopReason::ToolUse);
    assert_eq!(response.tool_calls[0].signature.as_deref(), Some("TS1"));
    assert_eq!(response.tool_calls[0].id, "gemini_call_0");
    assert_eq!(response.usage.input_tokens, 400);
    assert_eq!(response.usage.output_tokens, 100);
    assert_eq!(response.usage.reasoning_tokens, 70);
    assert_eq!(response.thinking.as_deref(), Some("看了预览，"));
}

#[tokio::test]
async fn gemini_stream_merges_text_chunks() {
    let server = MockServer::start().await;
    server.push(Canned::sse(&[
        (None, json!({"candidates": [{"content": {"parts": [{"text": "天空"}]}}]})),
        (None, json!({"candidates": [{"content": {"parts": [{"text": "偏青"}]}, "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2}, "modelVersion": "gemini-4-flash"})),
    ]));
    let provider = HttpProvider::new(
        "Gemini",
        WireProtocol::GeminiGenerateContent,
        &server.base_url,
        Some("k".into()),
    )
    .unwrap();
    let (sink, events) = collect_events();
    let response = provider
        .complete(
            &LlmRequest::new("gemini-4-flash", vec![Message::user_text("x")]),
            Some(sink),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        server.recorded()[0].path,
        "/models/gemini-4-flash:streamGenerateContent?alt=sse"
    );
    assert_eq!(response.content, vec![ContentPart::text("天空偏青")]);
    assert_eq!(response.stop_reason, StopReason::EndTurn);
    assert_eq!(
        events
            .lock()
            .unwrap()
            .iter()
            .filter(|e| matches!(e, LlmEvent::TextDelta { .. }))
            .count(),
        2
    );
}

// ───────────────────────────── 模型列表与报错 ─────────────────────────────

#[tokio::test]
async fn magpie_model_list_carries_capabilities() {
    let server = MockServer::start().await;
    server.push(Canned::json(json!({"object": "list", "data": [
        {"id": "codex/gpt-6.3-astra", "display_name": "Astra", "owned_by": "codex", "modalities": {"input": ["text", "image"]}, "reasoning_levels": ["low", "high"], "max_output_tokens": 128000, "tool_call": true},
        {"id": "opencode-go/deepseek-v4.1-flash", "owned_by": "opencode-go"}
    ]})));
    let provider =
        HttpProvider::new("Magpie", WireProtocol::OpenAiChat, &server.base_url, None).unwrap();
    let models = provider.list_models().await.unwrap();
    assert_eq!(server.recorded()[0].method, "GET");
    assert_eq!(models.len(), 2);
    let caps = models[0].capabilities().unwrap();
    assert!(caps.vision);
    assert_eq!(
        caps.thinking,
        vec![ThinkingLevel::Off, ThinkingLevel::Low, ThinkingLevel::High]
    );
    assert!(models[1].capabilities().is_none());
}

#[tokio::test]
async fn gemini_model_list_strips_prefix() {
    let server = MockServer::start().await;
    server.push(Canned::json(json!({"models": [{"name": "models/gemini-4-pro", "displayName": "Gemini 4 Pro", "outputTokenLimit": 65536}]})));
    let provider = HttpProvider::new(
        "Gemini",
        WireProtocol::GeminiGenerateContent,
        &server.base_url,
        Some("k".into()),
    )
    .unwrap();
    let models = provider.list_models().await.unwrap();
    assert_eq!(models[0].id, "gemini-4-pro");
    assert_eq!(models[0].extra["max_output_tokens"], 65536);
}

#[tokio::test]
async fn http_error_keeps_original_body() {
    let server = MockServer::start().await;
    server.push(Canned::status(
        429,
        r#"{"error":{"message":"rate limited: try again in 20s"}}"#,
    ));
    let provider =
        HttpProvider::new("Magpie", WireProtocol::OpenAiChat, &server.base_url, None).unwrap();
    let err = provider
        .complete(
            &LlmRequest::new("m", vec![Message::user_text("x")]),
            None,
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();
    match err {
        LlmError::Status { status, body, .. } => {
            assert_eq!(status, 429);
            assert!(body.contains("try again in 20s"));
        }
        other => panic!("{other}"),
    }
}

#[tokio::test]
async fn cancelled_before_send_returns_cancelled() {
    let provider = HttpProvider::new(
        "Magpie",
        WireProtocol::OpenAiChat,
        "http://127.0.0.1:9",
        None,
    )
    .unwrap();
    let cancel = CancellationToken::new();
    cancel.cancel();
    let err = provider
        .complete(
            &LlmRequest::new("m", vec![Message::user_text("x")]),
            None,
            &cancel,
        )
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::Cancelled));
}

#[tokio::test]
async fn slot_with_path_image_reads_file_at_send_time() {
    let dir = std::env::temp_dir().join(format!("alba-llm-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("crop.png");
    std::fs::write(&path, [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]).unwrap();
    let server = MockServer::start().await;
    server.push(Canned::json(
        json!({"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}),
    ));
    let provider =
        HttpProvider::new("Magpie", WireProtocol::OpenAiChat, &server.base_url, None).unwrap();
    let request = LlmRequest::new(
        "m",
        vec![Message::user(vec![ContentPart::Image(
            alba_llm::ImageInput::from_path(&path),
        )])],
    );
    provider
        .complete(&request, None, &CancellationToken::new())
        .await
        .unwrap();
    let url = server.recorded()[0].body["messages"][0]["content"][0]["image_url"]["url"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(url, "data:image/png;base64,iVBORw0KGgo=");
    std::fs::remove_dir_all(&dir).unwrap();
}
