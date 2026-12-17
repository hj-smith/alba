//! Alba（晨曦）L4 一等核心大脑接入层 `alba-llm`。
//!
//! 一套契约接通三类大脑来源：
//! - **本地网关**：Magpie（默认 `http://127.0.0.1:3425/v1`）、llama-swap、Ollama、LM Studio、OneAPI、LiteLLM、任意 OpenAI 兼容端点；
//! - **官方云端 API**：Anthropic Messages、OpenAI Chat Completions、Google Gemini、DeepSeek、OpenRouter（BYOK）；
//! - **本地订阅执行器**：本机已登录的 `claude` / `codex` / `agy` / `pi` CLI，以及自定义命令，复用用户现有订阅额度。
//!
//! 在此之上：
//! - [`AgentSession`]：看图 → 思考 → 调暗房工具 → 收渲染预览 → 自我修正的多轮循环，前台实时推事件、后台写日志；
//! - [`BackgroundBatchRunner`]：整批照片后台有界并发处理，JSON / SQLite 检查点断点续跑，单张失败不拖垮整批。
//!
//! 兼容原则与 `alba-model` 一致：配置缺字段取默认值，未知字段收进 `extra` 原样写回，
//! 开放枚举遇到新取值保留原文。

#[macro_use]
mod open_enum;

pub mod agent;
pub mod batch;
pub mod config;
mod error;
pub mod provider;
pub mod providers;
pub mod types;

pub use agent::{
    AgentEvent, AgentEventSink, AgentSession, NoTools, ToolContext, ToolExecutor, ToolOutput,
    TurnReport, TurnStop, channel_sink, jsonl_log_sink,
};
#[cfg(feature = "sqlite")]
pub use batch::SqliteCheckpointStore;
pub use batch::{
    AgentPhotoJob, BackgroundBatchRunner, BatchProgress, BatchReport, CheckpointStore, ItemStatus,
    JsonCheckpointStore, PhotoJob, PhotoOutcome, PhotoRecord, ProgressSink,
};
pub use config::{
    ApiKey, ExecutorKind, GatewayKind, ImageQualityTier, LlmSettings, ModelCapabilities, ModelSlot,
    ModelSlotRole, OfficialApiKind, ProviderSource, ThinkingLevel, WireProtocol,
};
pub use error::{LlmError, Result};
pub use provider::{LlmProvider, build_provider};
pub use providers::executor::{
    CREATE_NO_WINDOW, CodexImageGenRequest, CodexImageGenResponse, ExecutorProbe, ExecutorProvider,
    McpConnection, McpTransport, detect_executors, find_executor_binary,
    model_supports_image_generation, resolve_codex_image_model,
};
pub use providers::http::{HttpProvider, OpenAiFlavor};
pub use types::{
    ContentPart, EventSink, ImageData, ImageDetail, ImageInput, LlmEvent, LlmRequest, LlmResponse,
    Message, ModelInfo, Role, StopReason, TokenUsage, ToolCall, ToolResult, ToolSpec, extract_json,
};

/// 取消信号：前台“停止”按钮、后台批处理取消都用它。
pub use tokio_util::sync::CancellationToken;

/// 未知字段的收纳袋：按键名排序，写回时原样输出。
pub type Extra = std::collections::BTreeMap<String, serde_json::Value>;
