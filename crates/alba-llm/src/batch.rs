//! 后台静默批量托管：用户扔进一整批照片，后台有界并发逐张处理，用户不用盯着看。
//!
//! - 每张照片的状态随时写进检查点（JSON 文件或 SQLite），程序关掉、断电后再跑同一个作业，已完成的直接跳过；
//! - 单张失败（报错、甚至 panic）只记在那一张上，不拖垮整批；
//! - 取消后正在跑的那几张回到“待处理”，下次接着跑；
//! - 结束时交一份汇总报告：完成多少、失败哪些及原因、用了多少 token、花了多久。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use async_trait::async_trait;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::agent::{AgentSession, ToolExecutor, TurnStop, jsonl_log_sink, now_ms};
use crate::config::ModelSlot;
use crate::error::{LlmError, Result};
use crate::provider::{LlmProvider, build_provider};
use crate::types::{ContentPart, TokenUsage};

// ───────────────────────────── 记录 ─────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemStatus {
    Pending,
    Running,
    Done,
    Failed,
}

/// 一张照片在作业里的状态。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhotoRecord {
    pub photo_id: String,
    pub status: ItemStatus,
    #[serde(default)]
    pub attempts: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// 结构化结果（评分、标签、配方增量……）
    #[serde(default)]
    pub data: Value,
    #[serde(default)]
    pub usage: TokenUsage,
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default)]
    pub updated_at_ms: u64,
}

impl PhotoRecord {
    fn pending(photo_id: &str) -> Self {
        Self {
            photo_id: photo_id.to_owned(),
            status: ItemStatus::Pending,
            attempts: 0,
            error: None,
            summary: None,
            data: Value::Null,
            usage: TokenUsage::default(),
            elapsed_ms: 0,
            updated_at_ms: now_ms(),
        }
    }
}

/// 一张照片处理成功的结果。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PhotoOutcome {
    pub summary: String,
    pub data: Value,
    pub usage: TokenUsage,
}

/// 处理一张照片的活。批处理器只管调度，具体干什么由它定。
#[async_trait]
pub trait PhotoJob: Send + Sync {
    async fn process(&self, photo_id: &str, cancel: &CancellationToken) -> Result<PhotoOutcome>;
}

// ───────────────────────────── 检查点 ─────────────────────────────

/// 检查点存储。
pub trait CheckpointStore: Send + Sync {
    fn load(&self, job_id: &str) -> Result<Vec<PhotoRecord>>;
    fn save(&self, job_id: &str, record: &PhotoRecord) -> Result<()>;
}

/// 一个作业一个 JSON 文件（`<目录>/<作业>.checkpoint.json`），每次更新整文件先写临时文件再替换。
pub struct JsonCheckpointStore {
    dir: PathBuf,
    jobs: Mutex<HashMap<String, BTreeMap<String, PhotoRecord>>>,
}

#[derive(Serialize, Deserialize)]
struct JsonCheckpointFile {
    job_id: String,
    items: Vec<PhotoRecord>,
}

impl JsonCheckpointStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            jobs: Mutex::new(HashMap::new()),
        }
    }

    pub fn path_for(&self, job_id: &str) -> PathBuf {
        self.dir
            .join(format!("{}.checkpoint.json", file_safe(job_id)))
    }

    fn read_file(&self, job_id: &str) -> Result<BTreeMap<String, PhotoRecord>> {
        let path = self.path_for(job_id);
        if !path.exists() {
            return Ok(BTreeMap::new());
        }
        let file: JsonCheckpointFile = serde_json::from_slice(&std::fs::read(&path)?)?;
        Ok(file
            .items
            .into_iter()
            .map(|r| (r.photo_id.clone(), r))
            .collect())
    }
}

impl CheckpointStore for JsonCheckpointStore {
    fn load(&self, job_id: &str) -> Result<Vec<PhotoRecord>> {
        let items = self.read_file(job_id)?;
        let records = items.values().cloned().collect();
        self.jobs
            .lock()
            .expect("checkpoint lock")
            .insert(job_id.to_owned(), items);
        Ok(records)
    }

    fn save(&self, job_id: &str, record: &PhotoRecord) -> Result<()> {
        let mut jobs = self.jobs.lock().expect("checkpoint lock");
        if !jobs.contains_key(job_id) {
            let items = self.read_file(job_id)?;
            jobs.insert(job_id.to_owned(), items);
        }
        let items = jobs.get_mut(job_id).expect("just inserted");
        items.insert(record.photo_id.clone(), record.clone());
        let file = JsonCheckpointFile {
            job_id: job_id.to_owned(),
            items: items.values().cloned().collect(),
        };
        std::fs::create_dir_all(&self.dir)?;
        let path = self.path_for(job_id);
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&file)?)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }
}

/// SQLite 检查点（WAL）：表 `llm_batch_items`，主键 `(job_id, photo_id)`。可以与目录库放同一个文件。
#[cfg(feature = "sqlite")]
pub struct SqliteCheckpointStore {
    conn: Mutex<rusqlite::Connection>,
}

#[cfg(feature = "sqlite")]
impl SqliteCheckpointStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        if let Some(parent) = path.as_ref().parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = rusqlite::Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS llm_batch_items (
                job_id TEXT NOT NULL,
                photo_id TEXT NOT NULL,
                status TEXT NOT NULL,
                record_json TEXT NOT NULL,
                updated_at_ms INTEGER NOT NULL,
                PRIMARY KEY (job_id, photo_id)
            );",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }
}

#[cfg(feature = "sqlite")]
impl CheckpointStore for SqliteCheckpointStore {
    fn load(&self, job_id: &str) -> Result<Vec<PhotoRecord>> {
        let conn = self.conn.lock().expect("sqlite lock");
        let mut statement = conn.prepare(
            "SELECT record_json FROM llm_batch_items WHERE job_id = ?1 ORDER BY photo_id",
        )?;
        let rows = statement.query_map([job_id], |row| row.get::<_, String>(0))?;
        let mut records = Vec::new();
        for row in rows {
            records.push(serde_json::from_str(&row?)?);
        }
        Ok(records)
    }

    fn save(&self, job_id: &str, record: &PhotoRecord) -> Result<()> {
        let status = serde_json::to_value(record.status)?
            .as_str()
            .unwrap_or_default()
            .to_owned();
        self.conn.lock().expect("sqlite lock").execute(
            "INSERT INTO llm_batch_items (job_id, photo_id, status, record_json, updated_at_ms)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(job_id, photo_id) DO UPDATE SET
               status = excluded.status, record_json = excluded.record_json, updated_at_ms = excluded.updated_at_ms",
            rusqlite::params![job_id, record.photo_id, status, serde_json::to_string(record)?, record.updated_at_ms as i64],
        )?;
        Ok(())
    }
}

fn file_safe(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

// ───────────────────────────── 调度 ─────────────────────────────

/// 进度（每张照片结束时推一次）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchProgress {
    pub job_id: String,
    pub photo_id: String,
    pub status: ItemStatus,
    pub finished: usize,
    pub failed: usize,
    pub total: usize,
}

/// 批量完成汇总报告。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BatchReport {
    pub job_id: String,
    pub total: usize,
    /// 本次新完成的
    pub newly_done: usize,
    /// 之前已经完成、这次跳过的
    pub skipped_done: usize,
    /// 失败的 (照片, 原因)
    pub failed: Vec<(String, String)>,
    /// 因取消而没跑完、留待下次的
    pub pending: Vec<String>,
    pub cancelled: bool,
    pub usage: TokenUsage,
    pub elapsed_ms: u64,
    /// 全部照片的最终记录（按提交顺序）
    pub records: Vec<PhotoRecord>,
}

impl BatchReport {
    pub fn done(&self) -> usize {
        self.newly_done + self.skipped_done
    }

    /// 一段给人看的中文汇总。
    pub fn summary_text(&self) -> String {
        let mut text = format!(
            "作业「{}」：共 {} 张，完成 {} 张（本次 {}，之前已完成 {}），失败 {} 张",
            self.job_id,
            self.total,
            self.done(),
            self.newly_done,
            self.skipped_done,
            self.failed.len()
        );
        if !self.pending.is_empty() {
            text.push_str(&format!(
                "，未处理 {} 张（已取消，下次接着跑）",
                self.pending.len()
            ));
        }
        text.push_str(&format!(
            "；耗时 {:.1} 秒；token：输入 {}（缓存命中 {}）、输出 {}。",
            self.elapsed_ms as f64 / 1000.0,
            self.usage.input_tokens + self.usage.cache_read_tokens + self.usage.cache_write_tokens,
            self.usage.cache_read_tokens,
            self.usage.output_tokens
        ));
        for (photo, reason) in &self.failed {
            text.push_str(&format!("\n- 失败 {photo}：{reason}"));
        }
        text
    }
}

pub type ProgressSink = Arc<dyn Fn(BatchProgress) + Send + Sync>;

/// 后台批处理调度器。
pub struct BackgroundBatchRunner {
    job_id: String,
    concurrency: usize,
    store: Arc<dyn CheckpointStore>,
    retry_failed: bool,
    progress: Option<ProgressSink>,
}

impl BackgroundBatchRunner {
    /// 同一个 `job_id` 再跑一次就是断点续跑。
    pub fn new(job_id: impl Into<String>, store: Arc<dyn CheckpointStore>) -> Self {
        Self {
            job_id: job_id.into(),
            concurrency: 4,
            store,
            retry_failed: true,
            progress: None,
        }
    }

    /// 同时处理几张（默认 4）。
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency.max(1);
        self
    }

    /// 续跑时是否重试之前失败的（默认是）。
    pub fn retry_failed(mut self, retry: bool) -> Self {
        self.retry_failed = retry;
        self
    }

    pub fn with_progress(mut self, sink: ProgressSink) -> Self {
        self.progress = Some(sink);
        self
    }

    pub async fn run(
        &self,
        photo_ids: Vec<String>,
        job: Arc<dyn PhotoJob>,
        cancel: CancellationToken,
    ) -> Result<BatchReport> {
        let started = Instant::now();
        let mut seen = HashSet::new();
        let photo_ids: Vec<String> = photo_ids
            .into_iter()
            .filter(|id| seen.insert(id.clone()))
            .collect();
        let existing: HashMap<String, PhotoRecord> = self
            .store
            .load(&self.job_id)?
            .into_iter()
            .map(|r| (r.photo_id.clone(), r))
            .collect();

        let mut report = BatchReport {
            job_id: self.job_id.clone(),
            total: photo_ids.len(),
            ..BatchReport::default()
        };
        let mut finals: HashMap<String, PhotoRecord> = HashMap::new();
        let mut todo: Vec<PhotoRecord> = Vec::new();
        for id in &photo_ids {
            match existing.get(id) {
                Some(record) if record.status == ItemStatus::Done => {
                    report.skipped_done += 1;
                    finals.insert(id.clone(), record.clone());
                }
                Some(record) if record.status == ItemStatus::Failed && !self.retry_failed => {
                    report
                        .failed
                        .push((id.clone(), record.error.clone().unwrap_or_default()));
                    finals.insert(id.clone(), record.clone());
                }
                Some(record) => todo.push(record.clone()),
                None => {
                    let record = PhotoRecord::pending(id);
                    self.store.save(&self.job_id, &record)?;
                    todo.push(record);
                }
            }
        }

        let total = report.total;
        let counters = Arc::new(Mutex::new((report.skipped_done, report.failed.len())));
        let results: Vec<Result<PhotoRecord>> = futures::stream::iter(todo)
            .map(|record| {
                let job = job.clone();
                let cancel = cancel.clone();
                let store = self.store.clone();
                let job_id = self.job_id.clone();
                let progress = self.progress.clone();
                let counters = counters.clone();
                async move {
                    if cancel.is_cancelled() {
                        return Ok(record);
                    }
                    let mut record = record;
                    record.status = ItemStatus::Running;
                    record.attempts += 1;
                    record.updated_at_ms = now_ms();
                    store.save(&job_id, &record)?;

                    let item_started = Instant::now();
                    let photo_id = record.photo_id.clone();
                    let task_cancel = cancel.clone();
                    // 单独起任务：一张照片 panic 也只算这一张失败
                    let outcome =
                        tokio::spawn(async move { job.process(&photo_id, &task_cancel).await })
                            .await;
                    record.elapsed_ms = item_started.elapsed().as_millis() as u64;
                    match outcome {
                        Ok(Ok(outcome)) => {
                            record.status = ItemStatus::Done;
                            record.error = None;
                            record.summary = Some(outcome.summary);
                            record.data = outcome.data;
                            record.usage = outcome.usage;
                        }
                        Ok(Err(LlmError::Cancelled)) => {
                            record.status = ItemStatus::Pending;
                            record.attempts = record.attempts.saturating_sub(1);
                        }
                        Ok(Err(err)) => {
                            record.status = ItemStatus::Failed;
                            record.error = Some(err.to_string());
                        }
                        Err(join) => {
                            record.status = ItemStatus::Failed;
                            record.error = Some(format!("处理时崩溃：{}", panic_message(join)));
                        }
                    }
                    record.updated_at_ms = now_ms();
                    store.save(&job_id, &record)?;
                    if let Some(progress) = progress {
                        let (finished, failed) = {
                            let mut c = counters.lock().expect("counter lock");
                            match record.status {
                                ItemStatus::Done => c.0 += 1,
                                ItemStatus::Failed => c.1 += 1,
                                _ => {}
                            }
                            *c
                        };
                        progress(BatchProgress {
                            job_id: job_id.clone(),
                            photo_id: record.photo_id.clone(),
                            status: record.status,
                            finished,
                            failed,
                            total,
                        });
                    }
                    Ok(record)
                }
            })
            .buffer_unordered(self.concurrency)
            .collect()
            .await;

        for result in results {
            let record = result?;
            match record.status {
                ItemStatus::Done => {
                    report.newly_done += 1;
                    report.usage += record.usage;
                }
                ItemStatus::Failed => report.failed.push((
                    record.photo_id.clone(),
                    record.error.clone().unwrap_or_default(),
                )),
                ItemStatus::Pending | ItemStatus::Running => {
                    report.pending.push(record.photo_id.clone())
                }
            }
            finals.insert(record.photo_id.clone(), record);
        }
        report.records = photo_ids
            .iter()
            .filter_map(|id| finals.remove(id))
            .collect();
        report
            .failed
            .sort_by_key(|(id, _)| photo_ids.iter().position(|p| p == id));
        report
            .pending
            .sort_by_key(|id| photo_ids.iter().position(|p| p == id));
        report.cancelled = cancel.is_cancelled();
        report.elapsed_ms = started.elapsed().as_millis() as u64;
        Ok(report)
    }
}

fn panic_message(err: tokio::task::JoinError) -> String {
    if err.is_cancelled() {
        return "任务被中止".into();
    }
    match err.try_into_panic() {
        Ok(payload) => payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "未知 panic".into()),
        Err(_) => "未知错误".into(),
    }
}

// ───────────────────────────── 用 Agent 处理每张照片 ─────────────────────────────

type InputFactory = Arc<dyn Fn(&str) -> Vec<ContentPart> + Send + Sync>;
type ToolsFactory = Arc<dyn Fn(&str) -> Arc<dyn ToolExecutor> + Send + Sync>;

/// 每张照片开一个暗房 Agent 会话：按照片生成首条消息（预览图 + 目标），按照片生成工具执行器（绑定这张照片），
/// 后台静默跑完，最终回答（或结构化输出）记进检查点；每张一份 JSONL 过程日志。
pub struct AgentPhotoJob {
    provider: Arc<dyn LlmProvider>,
    slot: ModelSlot,
    system: String,
    json_schema: Option<Value>,
    make_input: InputFactory,
    make_tools: ToolsFactory,
    max_steps: usize,
    log_dir: Option<PathBuf>,
}

impl AgentPhotoJob {
    pub fn new(
        slot: &ModelSlot,
        system: impl Into<String>,
        make_input: impl Fn(&str) -> Vec<ContentPart> + Send + Sync + 'static,
        make_tools: impl Fn(&str) -> Arc<dyn ToolExecutor> + Send + Sync + 'static,
    ) -> Result<Self> {
        Ok(Self::with_provider(
            build_provider(slot)?,
            slot,
            system,
            make_input,
            make_tools,
        ))
    }

    /// 指定驱动（测试或共享连接池时用）。
    pub fn with_provider(
        provider: Arc<dyn LlmProvider>,
        slot: &ModelSlot,
        system: impl Into<String>,
        make_input: impl Fn(&str) -> Vec<ContentPart> + Send + Sync + 'static,
        make_tools: impl Fn(&str) -> Arc<dyn ToolExecutor> + Send + Sync + 'static,
    ) -> Self {
        Self {
            provider,
            slot: slot.clone(),
            system: system.into(),
            json_schema: None,
            make_input: Arc::new(make_input),
            make_tools: Arc::new(make_tools),
            max_steps: 20,
            log_dir: None,
        }
    }

    pub fn with_json_schema(mut self, schema: Value) -> Self {
        self.json_schema = Some(schema);
        self
    }

    pub fn with_max_steps(mut self, steps: usize) -> Self {
        self.max_steps = steps;
        self
    }

    /// 每张照片的过程日志写到 `<目录>/<照片>.jsonl`。
    pub fn with_log_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.log_dir = Some(dir.as_ref().to_path_buf());
        self
    }
}

#[async_trait]
impl PhotoJob for AgentPhotoJob {
    async fn process(&self, photo_id: &str, cancel: &CancellationToken) -> Result<PhotoOutcome> {
        let mut session = AgentSession::new(
            self.provider.clone(),
            self.slot.request_template(),
            (self.make_tools)(photo_id),
        )
        .with_system(self.system.clone())
        .with_session_id(format!("batch-{photo_id}"));
        session.max_steps = self.max_steps;
        if let Some(schema) = &self.json_schema {
            session = session.with_json_schema(schema.clone());
        }
        if let Some(dir) = &self.log_dir {
            session = session.with_events(
                jsonl_log_sink(dir.join(format!("{}.jsonl", file_safe(photo_id))))?,
                false,
            );
        }
        let report = session
            .run_turn((self.make_input)(photo_id), cancel)
            .await?;
        match report.stop {
            TurnStop::Cancelled => Err(LlmError::Cancelled),
            TurnStop::MaxSteps => Err(LlmError::Executor {
                executor: "agent".into(),
                code: None,
                message: format!("{} 步内没有给出最终结果", report.steps),
            }),
            TurnStop::Completed => Ok(PhotoOutcome {
                data: report
                    .structured
                    .clone()
                    .unwrap_or_else(|| Value::String(report.final_text.clone())),
                summary: report.final_text,
                usage: report.usage,
            }),
        }
    }
}
