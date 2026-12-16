//! 统一模型与角色插槽配置。
//!
//! 一个 [`ModelSlot`] = 一个角色（暗房主创大脑 / 快速副驾 / 批量选片打标 / 美学复核官 / 自定义）
//! 绑定 `来源 + 端点 + model_id + 思考档 + 看图档`。插槽随时换绑、热切换，不需要重启。
//! 全部 BYOK：密钥要么直接写在插槽里，要么从环境变量读。

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::Extra;

// ───────────────────────────── 来源 ─────────────────────────────

open_enum! {
    /// 本地聚合 / 推理网关。不认识的名字一律按“自定义 OpenAI 兼容端点”处理（需要 `base_url`）。
    pub enum GatewayKind(CustomOpenAiCompat) {
        Magpie = "magpie",
        LlamaSwap = "llama_swap",
        Ollama = "ollama",
        LmStudio = "lm_studio",
        OneApi = "one_api",
        LiteLlm = "lite_llm",
    }
}

open_enum! {
    /// 官方云端直连 API。不认识的名字按自定义端点处理（默认走 OpenAI 协议，可用 `wire` 改成 Anthropic / Gemini 协议）。
    pub enum OfficialApiKind(Custom) {
        Anthropic = "anthropic",
        OpenAi = "openai",
        Gemini = "gemini",
        DeepSeek = "deepseek",
        OpenRouter = "openrouter",
    }
}

open_enum! {
    /// 本机已登录的订阅执行器 CLI。不认识的名字是自定义命令（`program` + `args`）。
    pub enum ExecutorKind(CustomCommand) {
        ClaudeCodeCli = "claude_code_cli",
        CodexCli = "codex_cli",
        AntigravityCli = "antigravity_cli",
        PiCli = "pi_cli",
    }
}

/// 大脑来源。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProviderSource {
    /// 本地网关（OpenAI 兼容协议）。`base_url` 留空用该网关的默认地址。
    LocalGateway {
        gateway: GatewayKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        base_url: Option<String>,
    },
    /// 官方云端 API。`base_url` 留空用官方地址；填了就是代理 / 中转 / 自建兼容端点。
    OfficialApi {
        api: OfficialApiKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        base_url: Option<String>,
    },
    /// 本地执行器 CLI。`program` 留空自动在 PATH 与常见安装目录里找；
    /// `args` 对已知执行器是附加参数，对自定义命令是完整参数（`{model}` 会替换成 model_id）。
    LocalExecutor {
        executor: ExecutorKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        program: Option<PathBuf>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        args: Vec<String>,
    },
}

impl ProviderSource {
    /// Magpie 本地网关，默认地址。
    pub fn magpie() -> Self {
        Self::LocalGateway {
            gateway: GatewayKind::Magpie,
            base_url: None,
        }
    }

    /// 这个来源默认说哪种协议。
    pub fn default_wire(&self) -> WireProtocol {
        match self {
            Self::LocalGateway { .. } => WireProtocol::OpenAiChat,
            Self::OfficialApi { api, .. } => match api {
                OfficialApiKind::Anthropic => WireProtocol::AnthropicMessages,
                OfficialApiKind::Gemini => WireProtocol::GeminiGenerateContent,
                _ => WireProtocol::OpenAiChat,
            },
            Self::LocalExecutor { .. } => WireProtocol::Executor,
        }
    }

    /// 端点地址：填了用填的，没填用默认值。自定义网关 / 自定义 API 没填时返回 `None`。
    pub fn base_url(&self) -> Option<String> {
        match self {
            Self::LocalGateway { gateway, base_url } => base_url.clone().or_else(|| {
                let url = match gateway {
                    GatewayKind::Magpie => "http://127.0.0.1:3425/v1",
                    GatewayKind::LlamaSwap => "http://127.0.0.1:8080/v1",
                    GatewayKind::Ollama => "http://127.0.0.1:11434/v1",
                    GatewayKind::LmStudio => "http://127.0.0.1:1234/v1",
                    GatewayKind::OneApi => "http://127.0.0.1:3000/v1",
                    GatewayKind::LiteLlm => "http://127.0.0.1:4000/v1",
                    GatewayKind::CustomOpenAiCompat(_) => return None,
                };
                Some(url.to_owned())
            }),
            Self::OfficialApi { api, base_url } => base_url.clone().or_else(|| {
                let url = match api {
                    OfficialApiKind::Anthropic => "https://api.anthropic.com/v1",
                    OfficialApiKind::OpenAi => "https://api.openai.com/v1",
                    OfficialApiKind::Gemini => "https://generativelanguage.googleapis.com/v1beta",
                    OfficialApiKind::DeepSeek => "https://api.deepseek.com/v1",
                    OfficialApiKind::OpenRouter => "https://openrouter.ai/api/v1",
                    OfficialApiKind::Custom(_) => return None,
                };
                Some(url.to_owned())
            }),
            Self::LocalExecutor { .. } => None,
        }
    }

    /// 默认从哪个环境变量读密钥。
    pub fn default_api_key_env(&self) -> Option<&'static str> {
        match self {
            Self::OfficialApi { api, .. } => match api {
                OfficialApiKind::Anthropic => Some("ANTHROPIC_API_KEY"),
                OfficialApiKind::OpenAi => Some("OPENAI_API_KEY"),
                OfficialApiKind::Gemini => Some("GEMINI_API_KEY"),
                OfficialApiKind::DeepSeek => Some("DEEPSEEK_API_KEY"),
                OfficialApiKind::OpenRouter => Some("OPENROUTER_API_KEY"),
                OfficialApiKind::Custom(_) => None,
            },
            _ => None,
        }
    }

    /// 给人看的来源名，例如 `Magpie`、`Anthropic`、`Claude Code`。
    pub fn display_name(&self) -> String {
        match self {
            Self::LocalGateway { gateway, .. } => match gateway {
                GatewayKind::Magpie => "Magpie".into(),
                GatewayKind::LlamaSwap => "llama-swap".into(),
                GatewayKind::Ollama => "Ollama".into(),
                GatewayKind::LmStudio => "LM Studio".into(),
                GatewayKind::OneApi => "OneAPI".into(),
                GatewayKind::LiteLlm => "LiteLLM".into(),
                GatewayKind::CustomOpenAiCompat(name) => name.clone(),
            },
            Self::OfficialApi { api, .. } => match api {
                OfficialApiKind::Anthropic => "Anthropic".into(),
                OfficialApiKind::OpenAi => "OpenAI".into(),
                OfficialApiKind::Gemini => "Gemini".into(),
                OfficialApiKind::DeepSeek => "DeepSeek".into(),
                OfficialApiKind::OpenRouter => "OpenRouter".into(),
                OfficialApiKind::Custom(name) => name.clone(),
            },
            Self::LocalExecutor { executor, .. } => match executor {
                ExecutorKind::ClaudeCodeCli => "Claude Code".into(),
                ExecutorKind::CodexCli => "Codex".into(),
                ExecutorKind::AntigravityCli => "Antigravity".into(),
                ExecutorKind::PiCli => "Pi".into(),
                ExecutorKind::CustomCommand(name) => name.clone(),
            },
        }
    }
}

open_enum! {
    /// 线上协议。来源决定默认值，自定义端点可以改。
    pub enum WireProtocol(Other) {
        OpenAiChat = "openai_chat",
        AnthropicMessages = "anthropic_messages",
        GeminiGenerateContent = "gemini_generate_content",
        Executor = "executor",
    }
}

// ───────────────────────────── 思考档 ─────────────────────────────

/// 思考强度。各家叫法不同（`reasoning_effort` / `thinking.budget_tokens` / `thinkingLevel` / `--effort`），
/// 这里统一成六档，发请求时按模型能力就近取档（见 [`ThinkingLevel::clamp_to`]）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ThinkingLevel {
    Off,
    Low,
    #[default]
    Medium,
    High,
    XHigh,
    Max,
}

impl ThinkingLevel {
    pub const ALL: [ThinkingLevel; 6] = [
        Self::Off,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    /// 读各家写法：`none`/`disabled` 当 Off，`minimal` 当 Low，`ultra`/`persistent` 当 Max；
    /// 完全不认识的文本当 Medium。
    pub fn from_text(text: &str) -> Self {
        match text
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_', ' '], "")
            .as_str()
        {
            "off" | "none" | "disabled" | "false" | "0" => Self::Off,
            "low" | "minimal" => Self::Low,
            "medium" | "auto" | "default" => Self::Medium,
            "high" => Self::High,
            "xhigh" | "extrahigh" | "veryhigh" => Self::XHigh,
            "max" | "maximum" | "ultra" | "persistent" => Self::Max,
            _ => Self::Medium,
        }
    }

    /// 就近取档：支持就用原档；不支持就取不高于它的最高档；都比它高就取最低档。
    /// 支持列表为空（模型不会思考）时为 Off。
    pub fn clamp_to(self, supported: &[ThinkingLevel]) -> ThinkingLevel {
        if supported.contains(&self) {
            return self;
        }
        supported
            .iter()
            .copied()
            .filter(|level| *level <= self)
            .max()
            .or_else(|| supported.iter().copied().min())
            .unwrap_or(Self::Off)
    }

    /// Anthropic `thinking.budget_tokens` 与 Gemini 2.x `thinkingBudget` 的预算。
    pub fn budget_tokens(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Low => 2_048,
            Self::Medium => 8_192,
            Self::High => 16_384,
            Self::XHigh => 32_768,
            Self::Max => 63_999,
        }
    }
}

impl fmt::Display for ThinkingLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for ThinkingLevel {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ThinkingLevel {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = <std::borrow::Cow<'de, str>>::deserialize(deserializer)?;
        Ok(Self::from_text(&text))
    }
}

// ───────────────────────────── 能力 ─────────────────────────────

/// 一个模型能做什么。来源有三：网关 `/models` 返回的元数据（最准）、按 model_id 的经验推断、插槽里的手动覆盖。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    pub vision: bool,
    pub tools: bool,
    /// 支持的思考档（升序）。空 = 不会思考。
    pub thinking: Vec<ThinkingLevel>,
    pub max_output_tokens: u32,
}

impl ModelCapabilities {
    /// 按 model_id 推断（网关没给元数据时用）。前缀 `provider/` 会先去掉。
    pub fn infer(source: &ProviderSource, model_id: &str) -> Self {
        use ThinkingLevel::*;
        if let ProviderSource::LocalExecutor { executor, .. } = source {
            return match executor {
                // CLI 没有关思考的开关，最低 low（Praxis 实测）
                ExecutorKind::ClaudeCodeCli => {
                    Self::new(true, true, &[Low, Medium, High, XHigh, Max], 64_000)
                }
                ExecutorKind::CodexCli => {
                    Self::new(true, true, &[Low, Medium, High, XHigh], 64_000)
                }
                // agy 的 --effort: none|low|medium|high|xhigh|max；图像经 --add-dir 让它自己读文件
                ExecutorKind::AntigravityCli => Self::new(true, true, &ThinkingLevel::ALL, 65_536),
                ExecutorKind::PiCli => Self::new(true, true, &ThinkingLevel::ALL, 64_000),
                ExecutorKind::CustomCommand(_) => Self::new(false, false, &[], 16_384),
            };
        }
        let id = model_id
            .rsplit('/')
            .next()
            .unwrap_or(model_id)
            .to_ascii_lowercase();
        let has = |needle: &str| id.contains(needle);
        if has("claude") || has("opus") || has("sonnet") || has("haiku") || has("fable") {
            Self::new(true, true, &ThinkingLevel::ALL, 64_000)
        } else if has("gpt") || id.starts_with("o3") || id.starts_with("o4") || has("codex") {
            Self::new(true, true, &[Off, Low, Medium, High, XHigh], 64_000)
        } else if has("gemini") {
            Self::new(true, true, &[Off, Low, Medium, High], 65_536)
        } else if has("grok") {
            Self::new(true, true, &[Off, Low, Medium, High, XHigh], 32_768)
        } else if has("deepseek") {
            Self::new(false, true, &[Off, High], 32_768)
        } else {
            let vision = [
                "-vl",
                "vl-",
                "vision",
                "llava",
                "pixtral",
                "gemma-3",
                "gemma3",
                "gemma-4",
                "minicpm-v",
                "internvl",
                "qwen2.5-vl",
                "glm-4v",
            ]
            .iter()
            .any(|needle| has(needle));
            let thinking: &[ThinkingLevel] =
                if has("qwen3") || has("qwen4") || has("r1") || has("thinking") {
                    &[Off, Medium]
                } else {
                    &[]
                };
            Self::new(vision, true, thinking, 8_192)
        }
    }

    fn new(vision: bool, tools: bool, thinking: &[ThinkingLevel], max_output_tokens: u32) -> Self {
        Self {
            vision,
            tools,
            thinking: thinking.to_vec(),
            max_output_tokens,
        }
    }
}

// ───────────────────────────── 插槽 ─────────────────────────────

open_enum! {
    /// 角色插槽。四个预设之外可以自己起名（原文保留）。
    pub enum ModelSlotRole(Custom) {
        /// 暗房主创大脑：看图、诊断、全权调修，默认云端旗舰多模态
        DarkroomMaster = "darkroom_master",
        /// 快速自然语言副驾：一句话改参数、解释、命名
        FastCopilot = "fast_copilot",
        /// 批量选片与打标：后台整批跑，便宜、快、能看图
        BatchCullTagger = "batch_cull_tagger",
        /// 美学复核官：成片质检与对比打分，最好与主创不同家族
        AestheticReviewer = "aesthetic_reviewer",
    }
}

open_enum! {
    /// 给模型看图的档位：轻（2×2 拼图 ≤145 KB）、中（长边 1024）、高（2K）、原生裁片。
    #[derive(Default)]
    pub enum ImageQualityTier(Custom) {
        #[default]
        Light = "light",
        Medium = "medium",
        High = "high",
        Original = "original",
    }
}

impl ImageQualityTier {
    /// 对应的 API 看图精度（OpenAI `detail`）。
    pub fn detail(&self) -> crate::types::ImageDetail {
        use crate::types::ImageDetail;
        match self {
            Self::Light => ImageDetail::Low,
            Self::Medium => ImageDetail::Auto,
            Self::High | Self::Original => ImageDetail::High,
            Self::Custom(_) => ImageDetail::Auto,
        }
    }
}

/// API 密钥。`Debug` 只显示前 4 位，避免进日志。
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ApiKey(pub String);

impl ApiKey {
    pub fn new(text: impl Into<String>) -> Self {
        Self(text.into())
    }

    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let head: String = self.0.chars().take(4).collect();
        write!(f, "ApiKey({head}…)")
    }
}

/// 一个角色插槽的完整配置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSlot {
    pub role: ModelSlotRole,
    /// 用户给这个插槽起的名字（界面上显示）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub source: ProviderSource,
    /// 模型 ID。执行器可留空（用 CLI 自己的默认模型）。
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub thinking: ThinkingLevel,
    #[serde(default)]
    pub image_quality_tier: ImageQualityTier,
    /// 强制开 / 关看图（自定义端点推断不出来时用）。留空 = 自动。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permit_images: Option<bool>,
    /// 强制开 / 关工具调用。留空 = 自动。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permit_tools: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Prompt Caching（Anthropic `cache_control`；其他协议由服务端自动缓存）。默认开。
    #[serde(default = "yes")]
    pub prompt_cache: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<ApiKey>,
    /// 从哪个环境变量读密钥；留空用来源的默认变量名（如 `ANTHROPIC_API_KEY`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// 额外 HTTP 头（OpenRouter 的 `HTTP-Referer`、中转站的自定义鉴权等）。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    /// 改协议（自定义端点说 Anthropic / Gemini 协议时用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire: Option<WireProtocol>,
    /// 单次请求超时（秒），默认 900。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    /// 合并进请求体的任意字段（最后合并，覆盖同名字段；值为 `null` 表示删掉该字段）。
    /// 新出的参数不用等升级，直接写在这里。
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra_body: serde_json::Map<String, serde_json::Value>,
    /// 不认识的字段原样保留、原样写回。
    #[serde(flatten)]
    pub extra: Extra,
}

fn yes() -> bool {
    true
}

impl ModelSlot {
    pub fn new(role: ModelSlotRole, source: ProviderSource, model_id: impl Into<String>) -> Self {
        Self {
            role,
            label: None,
            source,
            model_id: model_id.into(),
            thinking: ThinkingLevel::Medium,
            image_quality_tier: ImageQualityTier::Light,
            permit_images: None,
            permit_tools: None,
            max_output_tokens: None,
            temperature: None,
            prompt_cache: true,
            api_key: None,
            api_key_env: None,
            headers: BTreeMap::new(),
            wire: None,
            timeout_secs: None,
            extra_body: serde_json::Map::new(),
            extra: Extra::new(),
        }
    }

    pub fn with_thinking(mut self, level: ThinkingLevel) -> Self {
        self.thinking = level;
        self
    }

    pub fn with_image_tier(mut self, tier: ImageQualityTier) -> Self {
        self.image_quality_tier = tier;
        self
    }

    pub fn wire(&self) -> WireProtocol {
        self.wire
            .clone()
            .unwrap_or_else(|| self.source.default_wire())
    }

    /// 能力：推断值，再叠插槽里的手动覆盖。
    pub fn capabilities(&self) -> ModelCapabilities {
        self.capabilities_from(ModelCapabilities::infer(&self.source, &self.model_id))
    }

    /// 能力：以网关 `/models` 发现的元数据为底，再叠手动覆盖。
    pub fn capabilities_with(
        &self,
        discovered: Option<&crate::types::ModelInfo>,
    ) -> ModelCapabilities {
        let base = discovered
            .and_then(|info| info.capabilities())
            .unwrap_or_else(|| ModelCapabilities::infer(&self.source, &self.model_id));
        self.capabilities_from(base)
    }

    fn capabilities_from(&self, mut caps: ModelCapabilities) -> ModelCapabilities {
        if let Some(vision) = self.permit_images {
            caps.vision = vision;
        }
        if let Some(tools) = self.permit_tools {
            caps.tools = tools;
        }
        caps
    }

    /// 密钥：插槽里写的优先，其次环境变量。
    pub fn resolve_api_key(&self) -> Option<String> {
        if let Some(key) = &self.api_key {
            return Some(key.expose().to_owned());
        }
        let var = self
            .api_key_env
            .as_deref()
            .or_else(|| self.source.default_api_key_env())?;
        std::env::var(var)
            .ok()
            .filter(|value| !value.trim().is_empty())
    }
}

/// 全部插槽。缺哪个角色就用默认值补上（见 [`LlmSettings::slot`]）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmSettings {
    #[serde(default)]
    pub slots: Vec<ModelSlot>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for LlmSettings {
    fn default() -> Self {
        Self {
            slots: Self::default_slots(),
            extra: Extra::new(),
        }
    }
}

impl LlmSettings {
    /// 开箱即用的四个预设插槽，全部走本机 Magpie 网关（12-16 实测 `/v1/models` 在列、带视觉）：
    /// 主创 = GPT-6.3 Astra 高思考 + 中档看图；副驾 = DeepSeek V4.1 Flash 不思考；
    /// 批量 = GPT-6.2 Sol 低思考 + 轻拼图；复核 = Grok 4.7（与主创不同家族）。
    pub fn default_slots() -> Vec<ModelSlot> {
        vec![
            ModelSlot::new(
                ModelSlotRole::DarkroomMaster,
                ProviderSource::magpie(),
                "codex/gpt-6.3-astra",
            )
            .with_thinking(ThinkingLevel::High)
            .with_image_tier(ImageQualityTier::Medium),
            ModelSlot::new(
                ModelSlotRole::FastCopilot,
                ProviderSource::magpie(),
                "opencode-go/deepseek-v4.1-flash",
            )
            .with_thinking(ThinkingLevel::Off),
            ModelSlot::new(
                ModelSlotRole::BatchCullTagger,
                ProviderSource::magpie(),
                "codex/gpt-6.2-sol",
            )
            .with_thinking(ThinkingLevel::Low)
            .with_image_tier(ImageQualityTier::Light),
            ModelSlot::new(
                ModelSlotRole::AestheticReviewer,
                ProviderSource::magpie(),
                "grok/grok-4.7@500k",
            )
            .with_thinking(ThinkingLevel::Medium)
            .with_image_tier(ImageQualityTier::Medium),
        ]
    }

    /// 取某个角色的插槽；没配就用默认预设；自定义角色没配则返回 `None`。
    pub fn slot(&self, role: &ModelSlotRole) -> Option<ModelSlot> {
        self.slots
            .iter()
            .find(|slot| &slot.role == role)
            .cloned()
            .or_else(|| {
                Self::default_slots()
                    .into_iter()
                    .find(|slot| &slot.role == role)
            })
    }

    /// 换绑（热切换）：同角色的插槽替换，没有就追加。
    pub fn bind(&mut self, slot: ModelSlot) {
        match self
            .slots
            .iter_mut()
            .find(|existing| existing.role == slot.role)
        {
            Some(existing) => *existing = slot,
            None => self.slots.push(slot),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ThinkingLevel::*;

    #[test]
    fn thinking_clamps_to_nearest_supported() {
        assert_eq!(Max.clamp_to(&[Low, Medium, High, XHigh]), XHigh);
        assert_eq!(Off.clamp_to(&[Low, Medium, High]), Low);
        assert_eq!(Medium.clamp_to(&[Off, High]), Off);
        assert_eq!(High.clamp_to(&[]), Off);
        assert_eq!(Medium.clamp_to(&ThinkingLevel::ALL), Medium);
    }

    #[test]
    fn thinking_reads_vendor_spellings() {
        assert_eq!(ThinkingLevel::from_text("none"), Off);
        assert_eq!(ThinkingLevel::from_text("minimal"), Low);
        assert_eq!(ThinkingLevel::from_text("x-high"), XHigh);
        assert_eq!(ThinkingLevel::from_text("ultra"), Max);
        assert_eq!(ThinkingLevel::from_text("something-new"), Medium);
    }

    #[test]
    fn slot_roundtrips_unknown_fields_and_values() {
        let text = r#"{
            "role": "night_scene_specialist",
            "source": {"kind": "local_gateway", "gateway": "my-vllm", "base_url": "http://10.0.0.2:8000/v1"},
            "model_id": "qwen4-vl",
            "thinking": "minimal",
            "permit_images": true,
            "future_field": {"a": 1}
        }"#;
        let slot: ModelSlot = serde_json::from_str(text).unwrap();
        assert_eq!(
            slot.role,
            ModelSlotRole::Custom("night_scene_specialist".into())
        );
        assert_eq!(slot.thinking, Low);
        assert!(slot.prompt_cache);
        assert_eq!(
            slot.source.base_url().as_deref(),
            Some("http://10.0.0.2:8000/v1")
        );
        assert_eq!(slot.extra["future_field"]["a"], 1);
        let back = serde_json::to_value(&slot).unwrap();
        assert_eq!(back["future_field"]["a"], 1);
        assert_eq!(back["source"]["gateway"], "my-vllm");
    }

    #[test]
    fn permit_images_forces_vision_on_unknown_endpoint() {
        let mut slot = ModelSlot::new(
            ModelSlotRole::FastCopilot,
            ProviderSource::LocalGateway {
                gateway: GatewayKind::CustomOpenAiCompat("lab".into()),
                base_url: Some("http://x/v1".into()),
            },
            "mystery-model",
        );
        assert!(!slot.capabilities().vision);
        slot.permit_images = Some(true);
        assert!(slot.capabilities().vision);
    }

    #[test]
    fn api_key_debug_is_redacted() {
        let key = ApiKey::new("sk-ant-very-secret");
        assert_eq!(format!("{key:?}"), "ApiKey(sk-a…)");
    }

    #[test]
    fn default_slots_cover_four_roles_on_magpie() {
        let settings = LlmSettings::default();
        for role in [
            ModelSlotRole::DarkroomMaster,
            ModelSlotRole::FastCopilot,
            ModelSlotRole::BatchCullTagger,
            ModelSlotRole::AestheticReviewer,
        ] {
            let slot = settings.slot(&role).unwrap();
            assert_eq!(
                slot.source.base_url().as_deref(),
                Some("http://127.0.0.1:3425/v1")
            );
        }
        // 空配置也能补出默认插槽（老文件 / 新装）
        let empty: LlmSettings = serde_json::from_str("{}").unwrap();
        assert!(empty.slot(&ModelSlotRole::DarkroomMaster).is_some());
    }
}
