//! 全权限暗房 Agent 循环。
//!
//! Alba 主程序实现 [`ToolExecutor`]（背后是与人共用的同一条命令总线：看图、测数、调参、蒙版、分支、对比、导出……），
//! [`AgentSession::run_turn`] 驱动云端 / 网关模型多轮“看图 → 思考 → 调工具 → 收渲染预览 / 裁片 → 自我修正”，
//! 直到模型不再调工具。每一步都通过事件回调推出去：前台接 UI 实时看调，后台写 JSONL 日志静默托管。

use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::config::ModelSlot;
use crate::error::{LlmError, Result};
use crate::provider::{LlmProvider, build_provider};
use crate::types::{
    ContentPart, EventSink, ImageInput, LlmEvent, LlmRequest, Message, Role, TokenUsage, ToolCall,
    ToolResult, ToolSpec,
};

// ───────────────────────────── 工具执行 ─────────────────────────────

/// 一次工具调用的上下文。
#[derive(Debug, Clone)]
pub struct ToolContext {
    pub session_id: String,
    pub step: usize,
    pub cancel: CancellationToken,
}

/// 工具执行结果：文字、图像（渲染预览、裁片、直方图截图……）任意组合。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolOutput {
    pub content: Vec<ContentPart>,
    /// 工具报错。报错照样回给模型，让它自己修正参数再试。
    pub is_error: bool,
}

impl ToolOutput {
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            content: vec![ContentPart::text(text)],
            is_error: false,
        }
    }

    pub fn error(message: impl Into<String>) -> Self {
        Self {
            content: vec![ContentPart::text(message)],
            is_error: true,
        }
    }

    pub fn json(value: &Value) -> Self {
        Self::text(value.to_string())
    }

    pub fn with_image(mut self, image: ImageInput) -> Self {
        self.content.push(ContentPart::Image(image));
        self
    }
}

/// 由 Alba 主程序注入的工具执行器。实现它，云端模型就拥有与人 100% 对等的暗房能力。
#[async_trait]
pub trait ToolExecutor: Send + Sync {
    /// 当前可用的工具（来自命令总线注册表）。
    fn tools(&self) -> Vec<ToolSpec>;

    /// 执行一个工具调用。不认识的工具、参数不对，都用 [`ToolOutput::error`] 回给模型。
    async fn execute(&self, call: &ToolCall, ctx: &ToolContext) -> ToolOutput;
}

/// 没有工具（纯对话 / 只看图打分）。
pub struct NoTools;

#[async_trait]
impl ToolExecutor for NoTools {
    fn tools(&self) -> Vec<ToolSpec> {
        Vec::new()
    }

    async fn execute(&self, call: &ToolCall, _ctx: &ToolContext) -> ToolOutput {
        ToolOutput::error(format!("没有工具 {}", call.name))
    }
}

// ───────────────────────────── 事件 ─────────────────────────────

/// Agent 循环事件。前台据此逐步刷新界面，后台写进日志。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    TurnStarted {
        session_id: String,
    },
    StepStarted {
        step: usize,
    },
    /// 模型流式输出（只在前台流式模式下有）
    Llm {
        step: usize,
        event: LlmEvent,
    },
    ModelReplied {
        step: usize,
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thinking: Option<String>,
        tool_calls: Vec<ToolCall>,
        usage: TokenUsage,
        actual_model: String,
        elapsed_ms: u64,
    },
    ToolStarted {
        step: usize,
        call: ToolCall,
    },
    ToolFinished {
        step: usize,
        call_id: String,
        name: String,
        is_error: bool,
        /// 工具返回文字的前 300 字
        summary: String,
        image_count: usize,
        elapsed_ms: u64,
    },
    TurnFinished {
        report: TurnReport,
    },
}

pub type AgentEventSink = Arc<dyn Fn(AgentEvent) + Send + Sync>;

/// 后台托管用：每个事件写一行 JSON（带 Unix 毫秒时间戳 `ts_ms`），流式增量不写。
pub fn jsonl_log_sink(path: impl AsRef<Path>) -> Result<AgentEventSink> {
    if let Some(parent) = path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let file = Mutex::new(file);
    Ok(Arc::new(move |event: AgentEvent| {
        if matches!(event, AgentEvent::Llm { .. }) {
            return;
        }
        let mut line = serde_json::json!({"ts_ms": now_ms(), "event": event});
        // 日志里不存图像字节
        strip_image_bytes(&mut line);
        if let Ok(mut file) = file.lock() {
            let _ = writeln!(file, "{line}");
        }
    }))
}

/// 前台用：事件送进通道，UI 线程收。
pub fn channel_sink(sender: tokio::sync::mpsc::UnboundedSender<AgentEvent>) -> AgentEventSink {
    Arc::new(move |event| {
        let _ = sender.send(event);
    })
}

fn strip_image_bytes(value: &mut Value) {
    match value {
        Value::Object(map) => {
            if let Some(Value::Object(data)) = map.get_mut("base64_or_path")
                && let Some(Value::String(b64)) = data.get_mut("base64")
            {
                *b64 = format!("<{} 字节>", b64.len() * 3 / 4);
            }
            map.values_mut().for_each(strip_image_bytes);
        }
        Value::Array(items) => items.iter_mut().for_each(strip_image_bytes),
        _ => {}
    }
}

pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

// ───────────────────────────── 会话 ─────────────────────────────

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnStop {
    /// 模型给出了最终回答（不再调工具）
    #[default]
    Completed,
    /// 达到步数上限
    MaxSteps,
    Cancelled,
}

/// 一轮的结果。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TurnReport {
    pub final_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured: Option<Value>,
    pub stop: TurnStop,
    pub steps: usize,
    pub tool_calls: usize,
    pub tool_errors: usize,
    pub usage: TokenUsage,
    pub actual_model: String,
    pub elapsed_ms: u64,
}

/// 一个暗房 Agent 会话：一个模型、一套工具、一段历史。
pub struct AgentSession {
    provider: Arc<dyn LlmProvider>,
    template: LlmRequest,
    tools: Arc<dyn ToolExecutor>,
    send_tools: bool,
    history: Vec<Message>,
    events: Option<AgentEventSink>,
    stream: bool,
    session_id: String,
    /// 每轮最多调几步（模型回复次数），默认 30。
    pub max_steps: usize,
    /// 历史里保留最近多少张图（更早的换成文字说明，防止上下文爆掉），默认 6；首条用户消息里的图始终保留。
    pub keep_recent_images: usize,
}

impl AgentSession {
    /// `template` 一般来自 [`ModelSlot::request_template`]。
    pub fn new(
        provider: Arc<dyn LlmProvider>,
        template: LlmRequest,
        tools: Arc<dyn ToolExecutor>,
    ) -> Self {
        Self {
            provider,
            template,
            tools,
            send_tools: true,
            history: Vec::new(),
            events: None,
            stream: false,
            session_id: format!("agent-{}", now_ms()),
            max_steps: 30,
            keep_recent_images: 6,
        }
    }

    /// 按插槽建会话：驱动、思考档、看图能力都按插槽来；模型不会调工具时不发工具表。
    pub fn from_slot(slot: &ModelSlot, tools: Arc<dyn ToolExecutor>) -> Result<Self> {
        let mut session = Self::new(build_provider(slot)?, slot.request_template(), tools);
        session.send_tools = slot.capabilities().tools;
        Ok(session)
    }

    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.template.system = Some(system.into());
        self
    }

    /// 事件回调。`stream` 为真时模型逐字流式输出（前台看调）；为假时只推步骤级事件（后台托管）。
    pub fn with_events(mut self, sink: AgentEventSink, stream: bool) -> Self {
        self.events = Some(sink);
        self.stream = stream;
        self
    }

    pub fn with_history(mut self, history: Vec<Message>) -> Self {
        self.history = history;
        self
    }

    pub fn with_session_id(mut self, id: impl Into<String>) -> Self {
        self.session_id = id.into();
        self
    }

    pub fn with_json_schema(mut self, schema: Value) -> Self {
        self.template.json_schema = Some(schema);
        self
    }

    pub fn history(&self) -> &[Message] {
        &self.history
    }

    pub fn template_mut(&mut self) -> &mut LlmRequest {
        &mut self.template
    }

    fn emit(&self, event: AgentEvent) {
        if let Some(sink) = &self.events {
            sink(event);
        }
    }

    /// 跑一轮：用户说一句（可带图），模型循环调工具直到给出最终回答。
    pub async fn run_turn(
        &mut self,
        user: Vec<ContentPart>,
        cancel: &CancellationToken,
    ) -> Result<TurnReport> {
        let started = Instant::now();
        self.history.push(Message::user(user));
        let tool_specs = if self.send_tools {
            self.tools.tools()
        } else {
            Vec::new()
        };
        let mut report = TurnReport::default();
        self.emit(AgentEvent::TurnStarted {
            session_id: self.session_id.clone(),
        });

        report.stop = TurnStop::MaxSteps;
        for step in 1..=self.max_steps {
            if cancel.is_cancelled() {
                report.stop = TurnStop::Cancelled;
                break;
            }
            self.emit(AgentEvent::StepStarted { step });
            let mut request = self.template.clone();
            request.messages = prune_images(&self.history, self.keep_recent_images);
            request.tools = tool_specs.clone();
            let sink: Option<EventSink> = match (&self.events, self.stream) {
                (Some(events), true) => {
                    let events = events.clone();
                    Some(Arc::new(move |event: LlmEvent| {
                        events(AgentEvent::Llm { step, event })
                    }))
                }
                _ => None,
            };
            let response = match self.provider.complete(&request, sink, cancel).await {
                Ok(response) => response,
                Err(LlmError::Cancelled) => {
                    report.stop = TurnStop::Cancelled;
                    break;
                }
                Err(err) => return Err(err),
            };
            report.steps = step;
            report.usage += response.usage;
            report.actual_model = response.actual_model.clone();
            self.history.push(response.assistant_message());
            self.emit(AgentEvent::ModelReplied {
                step,
                text: response.text(),
                thinking: response.thinking.clone(),
                tool_calls: response.tool_calls.clone(),
                usage: response.usage,
                actual_model: response.actual_model.clone(),
                elapsed_ms: response.elapsed_ms,
            });

            if response.tool_calls.is_empty() {
                report.final_text = response.text();
                report.structured = response.structured.clone();
                report.stop = TurnStop::Completed;
                break;
            }

            // 每个工具调用都要有结果（取消了也要回一条），否则下一次请求历史不完整
            let mut results = Vec::new();
            for call in &response.tool_calls {
                let output = if cancel.is_cancelled() {
                    ToolOutput::error("用户已取消")
                } else {
                    self.emit(AgentEvent::ToolStarted {
                        step,
                        call: call.clone(),
                    });
                    let tool_started = Instant::now();
                    let ctx = ToolContext {
                        session_id: self.session_id.clone(),
                        step,
                        cancel: cancel.clone(),
                    };
                    let output = self.tools.execute(call, &ctx).await;
                    let text = crate::types::join_text(&output.content);
                    self.emit(AgentEvent::ToolFinished {
                        step,
                        call_id: call.id.clone(),
                        name: call.name.clone(),
                        is_error: output.is_error,
                        summary: text.chars().take(300).collect(),
                        image_count: output
                            .content
                            .iter()
                            .filter(|p| matches!(p, ContentPart::Image(_)))
                            .count(),
                        elapsed_ms: tool_started.elapsed().as_millis() as u64,
                    });
                    report.tool_calls += 1;
                    output
                };
                if output.is_error {
                    report.tool_errors += 1;
                }
                results.push(ContentPart::ToolResult(ToolResult {
                    call_id: call.id.clone(),
                    name: call.name.clone(),
                    content: output.content,
                    is_error: output.is_error,
                }));
            }
            self.history.push(Message::user(results));
        }

        report.elapsed_ms = started.elapsed().as_millis() as u64;
        self.emit(AgentEvent::TurnFinished {
            report: report.clone(),
        });
        Ok(report)
    }
}

/// 只保留最近 `keep` 张图（首条用户消息里的原图始终保留），更早的换成一句文字说明。
fn prune_images(history: &[Message], keep: usize) -> Vec<Message> {
    let mut out = history.to_vec();
    let first_user = out.iter().position(|m| m.role == Role::User);
    let mut seen = 0usize;
    for (index, message) in out.iter_mut().enumerate().rev() {
        if Some(index) == first_user {
            continue;
        }
        for part in message.content.iter_mut().rev() {
            match part {
                ContentPart::Image(image) => {
                    seen += 1;
                    if seen > keep {
                        *part = ContentPart::text(format!(
                            "（较早的图像已省略：{}）",
                            image.describe()
                        ));
                    }
                }
                ContentPart::ToolResult(result) => {
                    for inner in result.content.iter_mut().rev() {
                        if let ContentPart::Image(image) = inner {
                            seen += 1;
                            if seen > keep {
                                *inner = ContentPart::text(format!(
                                    "（较早的预览图已省略：{}）",
                                    image.describe()
                                ));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ImageInput;

    #[test]
    fn prune_keeps_first_user_images_and_recent_previews() {
        let image = || ContentPart::Image(ImageInput::from_bytes("image/webp", b"x"));
        let preview = |n: usize| {
            Message::user(vec![ContentPart::ToolResult(ToolResult {
                call_id: format!("c{n}"),
                name: "render_preview".into(),
                content: vec![ContentPart::text(format!("预览 {n}")), image()],
                is_error: false,
            })])
        };
        let mut history = vec![Message::user(vec![ContentPart::text("修这张"), image()])];
        for n in 0..4 {
            history.push(Message::assistant(vec![ContentPart::text("看看")]));
            history.push(preview(n));
        }
        let pruned = prune_images(&history, 2);
        let count = |m: &Message| {
            m.content
                .iter()
                .map(|p| match p {
                    ContentPart::Image(_) => 1,
                    ContentPart::ToolResult(r) => r.images().count(),
                    _ => 0,
                })
                .sum::<usize>()
        };
        assert_eq!(count(&pruned[0]), 1, "原图保留");
        let previews: Vec<usize> = pruned
            .iter()
            .skip(1)
            .filter(|m| m.role == Role::User)
            .map(count)
            .collect();
        assert_eq!(previews, vec![0, 0, 1, 1], "只留最近两张预览");
    }
}
