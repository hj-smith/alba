//! 统一驱动接口与工厂：一个插槽 → 一个驱动。

use std::sync::Arc;

use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use crate::config::{ModelSlot, ProviderSource, WireProtocol};
use crate::error::Result;
use crate::providers::executor::ExecutorProvider;
use crate::providers::http::HttpProvider;
use crate::types::{EventSink, LlmRequest, LlmResponse, Message, ModelInfo};

/// 所有大脑来源的统一驱动。
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// 来源显示名（Magpie / Anthropic / Claude Code……）
    fn name(&self) -> &str;

    /// 发一次请求。给了 `sink` 就流式（前台实时看），不给就一次性返回（后台托管）。
    async fn complete(
        &self,
        request: &LlmRequest,
        sink: Option<EventSink>,
        cancel: &CancellationToken,
    ) -> Result<LlmResponse>;

    /// 列出可用模型（网关 `/models`、Gemini `models`、`agy models`……）。只读，不花推理额度。
    async fn list_models(&self) -> Result<Vec<ModelInfo>>;
}

/// 按插槽造驱动。
pub fn build_provider(slot: &ModelSlot) -> Result<Arc<dyn LlmProvider>> {
    match (&slot.source, slot.wire()) {
        (ProviderSource::LocalExecutor { .. }, _) | (_, WireProtocol::Executor) => {
            Ok(Arc::new(ExecutorProvider::from_slot(slot)?))
        }
        _ => Ok(Arc::new(HttpProvider::from_slot(slot)?)),
    }
}

impl ModelSlot {
    /// 按插槽生成请求模板：模型、就近取档后的思考强度、输出上限、能否看图、缓存、透传字段都填好，
    /// 调用方只需填系统提示词、消息和工具。
    pub fn request_template(&self) -> LlmRequest {
        self.request_template_with(None)
    }

    /// 同上，能力以网关发现的元数据为准。
    pub fn request_template_with(&self, discovered: Option<&ModelInfo>) -> LlmRequest {
        let caps = self.capabilities_with(discovered);
        let thinking = self.thinking.clamp_to(&caps.thinking);
        let default_out = if thinking == crate::ThinkingLevel::Off {
            8_192
        } else {
            32_000
        };
        LlmRequest {
            model: self.model_id.clone(),
            system: None,
            messages: Vec::<Message>::new(),
            tools: Vec::new(),
            thinking,
            max_output_tokens: self
                .max_output_tokens
                .unwrap_or(default_out)
                .min(caps.max_output_tokens.max(1_024)),
            temperature: self.temperature,
            prompt_cache: self.prompt_cache,
            allow_images: caps.vision,
            json_schema: None,
            extra_body: self.extra_body.clone(),
        }
    }
}
