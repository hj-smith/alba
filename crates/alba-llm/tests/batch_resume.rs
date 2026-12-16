//! 后台静默批处理：有界并发、失败隔离（报错 / panic）、取消、JSON 与 SQLite 检查点断点续跑、Agent 逐张处理。

mod common;

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use alba_llm::{
    AgentPhotoJob, BackgroundBatchRunner, BatchProgress, CancellationToken, CheckpointStore,
    ContentPart, ItemStatus, JsonCheckpointStore, LlmError, ModelSlot, ModelSlotRole, PhotoJob,
    PhotoOutcome, ProviderSource, Result, SqliteCheckpointStore, TokenUsage,
};
use async_trait::async_trait;
use common::{MockDarkroom, ScriptedProvider, call, tiny_webp};
use serde_json::json;

/// 模拟一张张处理：`bad*` 报错，`boom` panic，其余成功；记录每张被处理的次数与最大并发。
struct FakeJob {
    calls: Mutex<HashMap<String, usize>>,
    running: AtomicUsize,
    peak: AtomicUsize,
    delay: Duration,
}

impl FakeJob {
    fn new(delay_ms: u64) -> Arc<Self> {
        Arc::new(Self {
            calls: Mutex::new(HashMap::new()),
            running: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            delay: Duration::from_millis(delay_ms),
        })
    }

    fn calls_for(&self, id: &str) -> usize {
        self.calls.lock().unwrap().get(id).copied().unwrap_or(0)
    }
}

#[async_trait]
impl PhotoJob for FakeJob {
    async fn process(&self, photo_id: &str, cancel: &CancellationToken) -> Result<PhotoOutcome> {
        *self
            .calls
            .lock()
            .unwrap()
            .entry(photo_id.to_owned())
            .or_default() += 1;
        let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        let result = tokio::select! {
            _ = tokio::time::sleep(self.delay) => Ok(()),
            _ = cancel.cancelled() => Err(LlmError::Cancelled),
        };
        self.running.fetch_sub(1, Ordering::SeqCst);
        result?;
        if photo_id == "boom" {
            panic!("解码器崩了");
        }
        if photo_id.starts_with("bad") {
            return Err(LlmError::Config(format!("{photo_id} 的 RAW 打不开")));
        }
        Ok(PhotoOutcome {
            summary: format!("{photo_id} 完成"),
            data: json!({"rating": 4}),
            usage: TokenUsage {
                input_tokens: 1000,
                output_tokens: 50,
                ..Default::default()
            },
        })
    }
}

fn ids(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| (*s).to_owned()).collect()
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("alba-llm-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

async fn failures_are_isolated_and_resume_skips_done(store: Arc<dyn CheckpointStore>) {
    let job = FakeJob::new(20);
    let photos = ids(&["p1", "p2", "bad1", "p3", "boom", "p4", "p2"]);
    let runner = BackgroundBatchRunner::new("night-set", store.clone()).with_concurrency(2);
    let report = runner
        .run(photos.clone(), job.clone(), CancellationToken::new())
        .await
        .unwrap();

    assert_eq!(report.total, 6, "重复的 p2 只算一次");
    assert_eq!(report.newly_done, 4);
    assert_eq!(report.failed.len(), 2);
    assert_eq!(report.failed[0].0, "bad1");
    assert!(report.failed[0].1.contains("RAW 打不开"));
    assert_eq!(report.failed[1].0, "boom");
    assert!(
        report.failed[1].1.contains("解码器崩了"),
        "{}",
        report.failed[1].1
    );
    assert_eq!(report.usage.input_tokens, 4000);
    assert!(job.peak.load(Ordering::SeqCst) <= 2, "有界并发");
    assert_eq!(
        report
            .records
            .iter()
            .map(|r| r.photo_id.as_str())
            .collect::<Vec<_>>(),
        vec!["p1", "p2", "bad1", "p3", "boom", "p4"]
    );
    assert!(report.summary_text().contains("失败 2 张"));

    // 续跑：不重试失败 → 一张都不再跑
    let again = BackgroundBatchRunner::new("night-set", store.clone()).retry_failed(false);
    let report = again
        .run(photos.clone(), job.clone(), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(
        (report.skipped_done, report.newly_done, report.failed.len()),
        (4, 0, 2)
    );
    assert_eq!(job.calls_for("p1"), 1);

    // 续跑：重试失败 → 只重跑两张失败的
    let report = BackgroundBatchRunner::new("night-set", store.clone())
        .run(photos, job.clone(), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(report.skipped_done, 4);
    assert_eq!(job.calls_for("bad1"), 2);
    assert_eq!(job.calls_for("p3"), 1);
    let boom = store
        .load("night-set")
        .unwrap()
        .into_iter()
        .find(|r| r.photo_id == "boom")
        .unwrap();
    assert_eq!((boom.status, boom.attempts), (ItemStatus::Failed, 2));
}

#[tokio::test]
async fn json_checkpoint_isolation_and_resume() {
    let dir = temp_dir("json-ckpt");
    let store = Arc::new(JsonCheckpointStore::new(&dir));
    failures_are_isolated_and_resume_skips_done(store.clone()).await;
    assert!(store.path_for("night-set").exists());
    // 换一个新实例（模拟程序重启）也能读回
    let reopened = JsonCheckpointStore::new(&dir);
    assert_eq!(
        reopened
            .load("night-set")
            .unwrap()
            .iter()
            .filter(|r| r.status == ItemStatus::Done)
            .count(),
        4
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test]
async fn sqlite_checkpoint_isolation_and_resume() {
    let dir = temp_dir("sqlite-ckpt");
    let path = dir.join("catalog.db");
    let store = Arc::new(SqliteCheckpointStore::open(&path).unwrap());
    failures_are_isolated_and_resume_skips_done(store).await;
    let reopened = SqliteCheckpointStore::open(&path).unwrap();
    assert_eq!(reopened.load("night-set").unwrap().len(), 6);
    drop(reopened);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test]
async fn cancel_midway_then_resume_finishes_the_rest_once() {
    let dir = temp_dir("cancel-ckpt");
    let store: Arc<dyn CheckpointStore> = Arc::new(JsonCheckpointStore::new(&dir));
    let job = FakeJob::new(60);
    let photos: Vec<String> = (1..=10).map(|i| format!("img{i:02}")).collect();
    let cancel = CancellationToken::new();
    let trigger = cancel.clone();
    let progress_log = Arc::new(Mutex::new(Vec::<BatchProgress>::new()));
    let log = progress_log.clone();
    let runner = BackgroundBatchRunner::new("wedding", store.clone())
        .with_concurrency(2)
        .with_progress(Arc::new(move |p| {
            if p.finished >= 3 {
                trigger.cancel();
            }
            log.lock().unwrap().push(p);
        }));
    let report = runner
        .run(photos.clone(), job.clone(), cancel)
        .await
        .unwrap();
    assert!(report.cancelled);
    assert!(
        report.newly_done >= 3 && report.newly_done < 10,
        "{}",
        report.newly_done
    );
    assert_eq!(report.newly_done + report.pending.len(), 10);
    assert!(report.summary_text().contains("下次接着跑"));
    assert!(progress_log.lock().unwrap().iter().all(|p| p.total == 10));

    // 重新打开存储（模拟重启）后续跑
    let store: Arc<dyn CheckpointStore> = Arc::new(JsonCheckpointStore::new(&dir));
    let first_done = report.newly_done;
    let report = BackgroundBatchRunner::new("wedding", store)
        .with_concurrency(3)
        .run(photos.clone(), job.clone(), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(report.skipped_done, first_done);
    assert_eq!(report.done(), 10);
    assert!(report.pending.is_empty());
    for id in &photos {
        let done_runs = job.calls_for(id);
        assert!((1..=2).contains(&done_runs), "{id} 跑了 {done_runs} 次");
    }
    // 每张都只成功跑过一次（被取消的那次不计次数）
    assert!(
        report
            .records
            .iter()
            .all(|r| r.attempts == 1 && r.status == ItemStatus::Done)
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test]
async fn agent_photo_job_runs_darkroom_session_per_photo_with_structured_output() {
    let dir = temp_dir("agent-batch");
    let store: Arc<dyn CheckpointStore> = Arc::new(JsonCheckpointStore::new(dir.join("ckpt")));
    // 两张照片共用一个脚本化模型：每张 = 看预览 → 给 JSON 结论
    let provider = ScriptedProvider::new(vec![
        vec![call("a1", "render_preview", json!({}))],
        vec![ContentPart::text(
            r#"{"rating": 5, "tags": ["夜景", "城市"]}"#,
        )],
        vec![call("b1", "render_preview", json!({}))],
        vec![ContentPart::text(
            "评分如下 {\"rating\": 3, \"tags\": [\"人像\"]}",
        )],
    ]);
    let slot = ModelSlot::new(
        ModelSlotRole::BatchCullTagger,
        ProviderSource::magpie(),
        "codex/gpt-6.2-sol",
    );
    let job = AgentPhotoJob::with_provider(
        provider.clone(),
        &slot,
        "你负责批量选片打标。",
        |photo_id| vec![ContentPart::text(format!("照片 {photo_id}")), ContentPart::Image(tiny_webp())],
        |_photo_id| MockDarkroom::new() as Arc<dyn alba_llm::ToolExecutor>,
    )
    .with_json_schema(json!({"type": "object", "properties": {"rating": {"type": "integer"}, "tags": {"type": "array"}}}))
    .with_log_dir(dir.join("logs"));

    let report = BackgroundBatchRunner::new("cull", store)
        .with_concurrency(1)
        .run(ids(&["A", "B"]), Arc::new(job), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(report.newly_done, 2);
    assert_eq!(report.records[0].data["rating"], 5);
    assert_eq!(report.records[1].data["tags"][0], "人像");
    assert!(dir.join("logs").join("A.jsonl").exists());
    let requests = provider.requests.lock().unwrap();
    assert!(requests[0].json_schema.is_some());
    assert_eq!(requests[0].system.as_deref(), Some("你负责批量选片打标。"));
    std::fs::remove_dir_all(&dir).unwrap();
}
