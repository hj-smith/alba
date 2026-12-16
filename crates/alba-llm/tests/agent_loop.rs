//! 暗房 Agent 多轮多模态工具循环：看图 → 调工具 → 收预览图 → 自我修正 → 最终回答。

mod common;

use std::sync::{Arc, Mutex};

use alba_llm::{
    AgentEvent, AgentSession, CancellationToken, ContentPart, HttpProvider, LlmRequest,
    OpenAiFlavor, Role, ThinkingLevel, TurnStop, WireProtocol, jsonl_log_sink,
};
use common::{Canned, MockDarkroom, MockServer, ScriptedProvider, call, tiny_webp};
use serde_json::json;

fn template(model: &str) -> LlmRequest {
    let mut request = LlmRequest::new(model, vec![]);
    request.thinking = ThinkingLevel::High;
    request
}

#[tokio::test]
async fn multi_round_look_adjust_look_again_then_answer() {
    let provider = ScriptedProvider::new(vec![
        vec![
            ContentPart::text("先看当前效果。"),
            call("c1", "render_preview", json!({"size": 1024})),
        ],
        vec![
            call("c2", "set_exposure", json!({})),
            call("c3", "set_exposure", json!({"ev": -0.3})),
        ],
        vec![call("c4", "render_preview", json!({}))],
        vec![ContentPart::text("高光已压回，曝光 -0.3 EV。")],
    ]);
    let darkroom = MockDarkroom::new();
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink_events = events.clone();
    let mut session = AgentSession::new(
        provider.clone(),
        template("codex/gpt-6.3-astra"),
        darkroom.clone(),
    )
    .with_system("你是 Alba 暗房主创。")
    .with_events(Arc::new(move |e| sink_events.lock().unwrap().push(e)), true);

    let report = session
        .run_turn(
            vec![
                ContentPart::text("修这张夜景"),
                ContentPart::Image(tiny_webp()),
            ],
            &CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(report.stop, TurnStop::Completed);
    assert_eq!(report.final_text, "高光已压回，曝光 -0.3 EV。");
    assert_eq!(report.steps, 4);
    assert_eq!(report.tool_calls, 4);
    assert_eq!(report.tool_errors, 1, "缺参数的那次报错回给了模型");
    assert_eq!(report.usage.input_tokens, 400);
    assert_eq!(report.actual_model, "codex/gpt-6.3-astra-actual");
    assert_eq!(*darkroom.exposure.lock().unwrap(), -0.3);
    assert_eq!(
        *darkroom.calls.lock().unwrap(),
        vec![
            "render_preview",
            "set_exposure",
            "set_exposure",
            "render_preview"
        ]
    );

    // 第二次请求：带着工具表、系统提示，历史里有含预览图的工具结果
    let requests = provider.requests.lock().unwrap();
    assert_eq!(requests.len(), 4);
    assert_eq!(requests[1].tools.len(), 2);
    assert_eq!(requests[1].system.as_deref(), Some("你是 Alba 暗房主创。"));
    let ContentPart::ToolResult(result) = &requests[1].messages[2].content[0] else {
        panic!("应是工具结果")
    };
    assert_eq!(result.images().count(), 1);
    assert_eq!(result.text(), "曝光 +0.0 EV 的预览");
    // 第三次请求：两个工具结果，一个报错
    let results = &requests[2].messages[4].content;
    assert!(
        matches!(&results[0], ContentPart::ToolResult(r) if r.is_error && r.text() == "缺少参数 ev")
    );
    assert!(matches!(&results[1], ContentPart::ToolResult(r) if !r.is_error));

    // 历史：用户、助手、工具结果……交替，最后是助手的最终回答
    let roles: Vec<Role> = session.history().iter().map(|m| m.role).collect();
    assert_eq!(
        roles,
        vec![
            Role::User,
            Role::Assistant,
            Role::User,
            Role::Assistant,
            Role::User,
            Role::Assistant,
            Role::User,
            Role::Assistant
        ]
    );

    // 事件：前台流式 + 步骤级
    let events = events.lock().unwrap();
    assert!(matches!(
        events.first(),
        Some(AgentEvent::TurnStarted { .. })
    ));
    assert!(
        matches!(events.last(), Some(AgentEvent::TurnFinished { report }) if report.stop == TurnStop::Completed)
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentEvent::Llm { step: 1, .. }))
    );
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolFinished { name, image_count: 1, .. } if name == "render_preview")));
}

#[tokio::test]
async fn second_turn_continues_history_and_old_previews_are_pruned() {
    let mut replies = Vec::new();
    for i in 0..8 {
        replies.push(vec![call(&format!("p{i}"), "render_preview", json!({}))]);
    }
    replies.push(vec![ContentPart::text("完成")]);
    replies.push(vec![ContentPart::text("第二轮回答")]);
    let provider = ScriptedProvider::new(replies);
    let mut session = AgentSession::new(provider.clone(), template("m"), MockDarkroom::new());
    session.keep_recent_images = 3;
    session
        .run_turn(
            vec![ContentPart::text("修"), ContentPart::Image(tiny_webp())],
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    let report = session
        .run_turn(
            vec![ContentPart::text("再暖一点？")],
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(report.final_text, "第二轮回答");

    let last = provider.requests.lock().unwrap().last().unwrap().clone();
    let image_count: usize = last
        .messages
        .iter()
        .map(|m| {
            m.content
                .iter()
                .map(|p| match p {
                    ContentPart::Image(_) => 1,
                    ContentPart::ToolResult(r) => r.images().count(),
                    _ => 0,
                })
                .sum::<usize>()
        })
        .sum();
    assert_eq!(image_count, 4, "原图 1 张 + 最近 3 张预览");
    assert_eq!(last.messages.last().unwrap().text(), "再暖一点？");
    // 会话历史本身不丢图（只在发请求时省略）
    assert_eq!(session.history().len(), 20);
}

#[tokio::test]
async fn max_steps_and_cancel() {
    let provider = ScriptedProvider::new(
        (0..5)
            .map(|i| vec![call(&format!("c{i}"), "render_preview", json!({}))])
            .collect(),
    );
    let mut session = AgentSession::new(provider, template("m"), MockDarkroom::new());
    session.max_steps = 3;
    let report = session
        .run_turn(vec![ContentPart::text("修")], &CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(report.stop, TurnStop::MaxSteps);
    assert_eq!(report.steps, 3);

    let cancel = CancellationToken::new();
    cancel.cancel();
    let provider = ScriptedProvider::new(vec![]);
    let mut session = AgentSession::new(provider, template("m"), MockDarkroom::new());
    let report = session
        .run_turn(vec![ContentPart::text("修")], &cancel)
        .await
        .unwrap();
    assert_eq!(report.stop, TurnStop::Cancelled);
}

#[tokio::test]
async fn background_log_sink_writes_jsonl_without_image_bytes() {
    let dir = std::env::temp_dir().join(format!("alba-llm-log-{}", std::process::id()));
    let path = dir.join("photo-1.jsonl");
    let provider = ScriptedProvider::new(vec![
        vec![call("c1", "render_preview", json!({}))],
        vec![ContentPart::text("好了")],
    ]);
    let mut session = AgentSession::new(provider, template("m"), MockDarkroom::new())
        .with_events(jsonl_log_sink(&path).unwrap(), false);
    session
        .run_turn(
            vec![ContentPart::text("修"), ContentPart::Image(tiny_webp())],
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    let log = std::fs::read_to_string(&path).unwrap();
    let kinds: Vec<String> = log
        .lines()
        .map(|l| {
            serde_json::from_str::<serde_json::Value>(l).unwrap()["event"]["type"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(
        kinds,
        vec![
            "turn_started",
            "step_started",
            "model_replied",
            "tool_started",
            "tool_finished",
            "step_started",
            "model_replied",
            "turn_finished"
        ]
    );
    assert!(!log.contains("RIFF"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// 端到端：真实 HTTP 驱动 + Mock 网关，两轮工具循环，第二次请求里工具结果按 OpenAI 协议序列化（tool 消息 + 随后带图的 user 消息）。
#[tokio::test]
async fn http_backed_loop_sends_tool_images_back() {
    let server = MockServer::start().await;
    server.push(Canned::json(json!({"model": "gw", "choices": [{"finish_reason": "tool_calls", "message": {"content": null, "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "render_preview", "arguments": "{}"}}]}}]})));
    server.push(Canned::json(json!({"model": "gw", "choices": [{"finish_reason": "stop", "message": {"content": "看完了，构图很好。"}}]})));
    let provider = Arc::new(
        HttpProvider::new("Magpie", WireProtocol::OpenAiChat, &server.base_url, None)
            .unwrap()
            .with_flavor(OpenAiFlavor::Magpie),
    );
    let mut session =
        AgentSession::new(provider, template("codex/gpt-6.2-sol"), MockDarkroom::new());
    let report = session
        .run_turn(vec![ContentPart::text("评一下")], &CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(report.final_text, "看完了，构图很好。");

    let second = &server.recorded()[1].body;
    let messages = second["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[1]["tool_calls"][0]["id"], "t1");
    assert_eq!(messages[2]["role"], "tool");
    assert_eq!(messages[2]["tool_call_id"], "t1");
    assert_eq!(messages[3]["role"], "user");
    assert!(
        messages[3]["content"][1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/webp;base64,")
    );
    assert_eq!(second["tools"].as_array().unwrap().len(), 2);
}
