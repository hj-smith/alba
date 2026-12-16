//! Alba 统一命令与事件契约，以及供一键反馈使用的尾部日志环形缓冲。

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Mutex;

use alba_model::{AlbaEditRecipe, AssetId, GlobalWhiteboxParams, RecipeId, SceneBucket};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 全系统统一命令：桌面壳、CLI、MCP、云端大模型调用同一套动作语义。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum AppCommand {
    ScanFolder {
        folder: PathBuf,
        recursive: bool,
    },
    CullFolder {
        folder: PathBuf,
        threshold: f32,
    },
    OpenAsset {
        asset_id: AssetId,
    },
    UpdateGlobalParams {
        asset_id: AssetId,
        recipe_id: RecipeId,
        global: GlobalWhiteboxParams,
    },
    BranchRecipe {
        asset_id: AssetId,
        parent_recipe_id: RecipeId,
        label: String,
    },
    ApplyRecipe {
        recipe: AlbaEditRecipe,
    },
    SetHeadRecipe {
        asset_id: AssetId,
        recipe_id: RecipeId,
    },
    TrashRecipe {
        recipe_id: RecipeId,
    },
    RestoreRecipe {
        recipe_id: RecipeId,
    },
    ImportPresets {
        folder: PathBuf,
    },
    RecordPreference {
        scene: SceneBucket,
        chosen: AlbaEditRecipe,
        rejected: Vec<AlbaEditRecipe>,
    },
    ExportAsset {
        asset_id: AssetId,
        recipe_id: Option<RecipeId>,
        output_path: PathBuf,
        format: String,
        quality: u8,
    },
    RunAiEdit {
        asset_id: AssetId,
        prompt: String,
        slot: String,
        background: bool,
    },
    RunAiBatch {
        asset_ids: Vec<AssetId>,
        prompt: String,
        slot: String,
        concurrency: usize,
    },
}

/// 命令统一返回结构。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandResponse {
    pub ok: bool,
    pub message: String,
    pub data: Value,
}

impl CommandResponse {
    pub fn ok(message: impl Into<String>, data: Value) -> Self {
        Self {
            ok: true,
            message: message.into(),
            data,
        }
    }

    pub fn err(message: impl Into<String>) -> Self {
        Self {
            ok: false,
            message: message.into(),
            data: Value::Null,
        }
    }
}

/// 广播给 UI 活窗 / MCP 订阅者 / 后台日志的实时事件。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum AppEvent {
    RecipeUpdated {
        asset_id: AssetId,
        recipe_id: RecipeId,
        author: String,
    },
    AiStep {
        job_id: String,
        asset_id: AssetId,
        stage: String,
        detail: String,
    },
    BatchProgress {
        job_id: String,
        done: usize,
        total: usize,
        failed: usize,
    },
    ExportProgress {
        job_id: String,
        done: usize,
        total: usize,
    },
    Notice {
        level: String,
        text: String,
    },
}

/// 内存尾部日志环形缓冲（默认保留最近 200 行，一键反馈自动附带脱敏尾部日志）。
pub struct LogRingBuffer {
    cap: usize,
    lines: Mutex<VecDeque<String>>,
}

impl LogRingBuffer {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            lines: Mutex::new(VecDeque::with_capacity(cap.max(1))),
        }
    }

    pub fn push(&self, line: impl Into<String>) {
        if let Ok(mut guard) = self.lines.lock() {
            if guard.len() == self.cap {
                guard.pop_front();
            }
            guard.push_back(line.into());
        }
    }

    pub fn snapshot(&self) -> Vec<String> {
        self.lines
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default()
    }
}

impl Default for LogRingBuffer {
    fn default() -> Self {
        Self::new(200)
    }
}
