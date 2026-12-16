//! 测试共用：极简 Mock HTTP 服务器 + 脚本化模型驱动 + 脚本化暗房工具。
#![allow(dead_code)]

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use alba_llm::{
    ContentPart, EventSink, ImageInput, LlmProvider, LlmRequest, LlmResponse, ModelInfo, Result,
    StopReason, TokenUsage, ToolCall, ToolContext, ToolExecutor, ToolOutput, ToolSpec,
};
use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

// ───────────────────────────── Mock HTTP ─────────────────────────────

#[derive(Debug, Clone)]
pub struct Recorded {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

impl Recorded {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

pub struct Canned {
    pub status: u16,
    pub content_type: &'static str,
    pub body: String,
}

impl Canned {
    pub fn json(value: Value) -> Self {
        Self {
            status: 200,
            content_type: "application/json",
            body: value.to_string(),
        }
    }

    /// SSE：每个元素是一个 `data:` 事件（可带 event 名）。
    pub fn sse(events: &[(Option<&str>, Value)]) -> Self {
        let mut body = String::new();
        for (name, data) in events {
            if let Some(name) = name {
                body.push_str(&format!("event: {name}\r\n"));
            }
            body.push_str(&format!("data: {data}\r\n\r\n"));
        }
        body.push_str("data: [DONE]\r\n\r\n");
        Self {
            status: 200,
            content_type: "text/event-stream",
            body,
        }
    }

    pub fn status(status: u16, body: &str) -> Self {
        Self {
            status,
            content_type: "application/json",
            body: body.to_owned(),
        }
    }
}

pub struct MockServer {
    pub base_url: String,
    pub requests: Arc<Mutex<Vec<Recorded>>>,
    responses: Arc<Mutex<VecDeque<Canned>>>,
}

impl MockServer {
    pub async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let responses: Arc<Mutex<VecDeque<Canned>>> = Arc::new(Mutex::new(VecDeque::new()));
        let (req_log, queue) = (requests.clone(), responses.clone());
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let req_log = req_log.clone();
                let queue = queue.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 8192];
                    let header_end = loop {
                        let n = socket.read(&mut chunk).await.unwrap();
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                    };
                    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
                    let mut lines = head.lines();
                    let mut first = lines.next().unwrap().split_whitespace();
                    let method = first.next().unwrap().to_owned();
                    let path = first.next().unwrap().to_owned();
                    let headers: Vec<(String, String)> = lines
                        .filter_map(|l| {
                            l.split_once(':')
                                .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
                        })
                        .collect();
                    let length: usize = headers
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                        .map(|(_, v)| v.parse().unwrap())
                        .unwrap_or(0);
                    while buf.len() < header_end + length {
                        let n = socket.read(&mut chunk).await.unwrap();
                        buf.extend_from_slice(&chunk[..n]);
                    }
                    let body = serde_json::from_slice(&buf[header_end..header_end + length])
                        .unwrap_or(Value::Null);
                    req_log.lock().unwrap().push(Recorded {
                        method,
                        path,
                        headers,
                        body,
                    });
                    let canned = queue.lock().unwrap().pop_front().unwrap_or_else(|| {
                        Canned::status(500, "{\"error\":\"no canned response\"}")
                    });
                    let reply = format!(
                        "HTTP/1.1 {} X\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        canned.status,
                        canned.content_type,
                        canned.body.len(),
                        canned.body
                    );
                    let _ = socket.write_all(reply.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        Self {
            base_url,
            requests,
            responses,
        }
    }

    pub fn push(&self, canned: Canned) {
        self.responses.lock().unwrap().push_back(canned);
    }

    pub fn recorded(&self) -> Vec<Recorded> {
        self.requests.lock().unwrap().clone()
    }
}

// ───────────────────────────── 脚本化模型 ─────────────────────────────

/// 按顺序吐出预设回复，并记下每次收到的请求。
pub struct ScriptedProvider {
    replies: Mutex<VecDeque<Vec<ContentPart>>>,
    pub requests: Mutex<Vec<LlmRequest>>,
}

impl ScriptedProvider {
    pub fn new(replies: Vec<Vec<ContentPart>>) -> Arc<Self> {
        Arc::new(Self {
            replies: Mutex::new(replies.into()),
            requests: Mutex::new(Vec::new()),
        })
    }
}

#[async_trait]
impl LlmProvider for ScriptedProvider {
    fn name(&self) -> &str {
        "scripted"
    }

    async fn complete(
        &self,
        request: &LlmRequest,
        sink: Option<EventSink>,
        cancel: &CancellationToken,
    ) -> Result<LlmResponse> {
        if cancel.is_cancelled() {
            return Err(alba_llm::LlmError::Cancelled);
        }
        self.requests.lock().unwrap().push(request.clone());
        let content = self
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .expect("脚本回复不够");
        if let Some(sink) = sink {
            for part in &content {
                if let ContentPart::Text { text } = part {
                    sink(alba_llm::LlmEvent::TextDelta { text: text.clone() });
                }
            }
        }
        let tool_calls: Vec<ToolCall> = content
            .iter()
            .filter_map(|p| match p {
                ContentPart::ToolCall(c) => Some(c.clone()),
                _ => None,
            })
            .collect();
        let text = alba_llm::Message::assistant(content.clone()).text();
        Ok(LlmResponse {
            stop_reason: if tool_calls.is_empty() {
                StopReason::EndTurn
            } else {
                StopReason::ToolUse
            },
            structured: request
                .json_schema
                .as_ref()
                .and_then(|_| alba_llm::extract_json(&text)),
            content,
            thinking: None,
            tool_calls,
            usage: TokenUsage {
                input_tokens: 100,
                output_tokens: 10,
                ..Default::default()
            },
            provider: "scripted".into(),
            requested_model: request.model.clone(),
            actual_model: format!("{}-actual", request.model),
            elapsed_ms: 1,
            session_id: None,
        })
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        Ok(vec![])
    }
}

pub fn call(id: &str, name: &str, args: Value) -> ContentPart {
    ContentPart::ToolCall(ToolCall {
        id: id.into(),
        name: name.into(),
        arguments: args,
        signature: None,
    })
}

// ───────────────────────────── 脚本化暗房工具 ─────────────────────────────

/// 模拟暗房：曝光参数 + 渲染预览（回一张小 WebP）。
pub struct MockDarkroom {
    pub exposure: Mutex<f64>,
    pub calls: Mutex<Vec<String>>,
}

impl MockDarkroom {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            exposure: Mutex::new(0.0),
            calls: Mutex::new(Vec::new()),
        })
    }
}

pub fn tiny_webp() -> ImageInput {
    ImageInput::from_bytes(
        "image/webp",
        b"RIFF\x1a\0\0\0WEBPVP8L\x0d\0\0\0\x2f\0\0\0\x10\x07\x10\x11\x11\x88\x88\xfe\x07\0",
    )
}

#[async_trait]
impl ToolExecutor for MockDarkroom {
    fn tools(&self) -> Vec<ToolSpec> {
        vec![
            ToolSpec {
                name: "render_preview".into(),
                description: "渲染当前配方的预览图".into(),
                parameters: json!({"type": "object", "properties": {"size": {"type": "integer"}}}),
            },
            ToolSpec {
                name: "set_exposure".into(),
                description: "设置曝光（EV）".into(),
                parameters: json!({"type": "object", "properties": {"ev": {"type": "number"}}, "required": ["ev"]}),
            },
        ]
    }

    async fn execute(&self, call: &ToolCall, _ctx: &ToolContext) -> ToolOutput {
        self.calls.lock().unwrap().push(call.name.clone());
        match call.name.as_str() {
            "render_preview" => ToolOutput::text(format!(
                "曝光 {:+.1} EV 的预览",
                *self.exposure.lock().unwrap()
            ))
            .with_image(tiny_webp()),
            "set_exposure" => match call.arguments.get("ev").and_then(Value::as_f64) {
                Some(ev) => {
                    *self.exposure.lock().unwrap() = ev;
                    ToolOutput::text(format!("曝光已设为 {ev:+.1} EV"))
                }
                None => ToolOutput::error("缺少参数 ev"),
            },
            other => ToolOutput::error(format!("没有工具 {other}")),
        }
    }
}
