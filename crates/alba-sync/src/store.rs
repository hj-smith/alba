//! 可替换的同步存储。文件后端使用单写者，HTTP 层在阻塞线程池调用。
use crate::{
    atomic_write,
    ingest::{Metadata, OkLabSummary, Patch, Prepared, Sentiment},
    now, read_json, write_json,
};
use alba_model::{AlbaError, AssetId, Extra, Result, SceneBucket};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Mutex,
};
use uuid::Uuid;

/// 规则摘要或宿主提取的深度卡片。
#[derive(Default, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct StyleCard {
    pub analyzer: String,
    pub summary: String,
    pub memory_rules: Vec<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 一个内容哈希对应一条灵感。
#[derive(Default, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct Inspiration {
    pub id: String,
    pub sha256: String,
    pub asset_id: AssetId,
    pub filename: String,
    pub source_app: String,
    pub source_url: String,
    pub scene_bucket: Option<SceneBucket>,
    pub note: String,
    pub tags: Vec<String>,
    pub sentiment: Sentiment,
    pub palette_hex: [String; 5],
    pub oklab_summary: OkLabSummary,
    pub style_card: StyleCard,
    pub created_at: String,
    pub updated_at: String,
    pub trashed_at: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}
impl Inspiration {
    fn apply(&mut self, p: Patch) {
        if let Some(v) = p.note {
            self.note = v;
        }
        if let Some(v) = p.tags {
            self.tags = v;
        }
        if let Some(v) = p.sentiment {
            self.sentiment = v;
        }
        if let Some(v) = p.scene_bucket {
            self.scene_bucket = Some(v);
        }
        self.updated_at = now();
    }
}

/// 宿主可调用 alba-llm，并将显式规则交给品味记忆后端。
#[async_trait]
pub trait StyleAnalyzerHook: Send + Sync {
    async fn analyze(&self, item: &Inspiration, original: &[u8]) -> Result<StyleCard>;
}
/// 无网络时即时提取，避免把客观色彩误记成个人偏好。
pub struct RuleAnalyzer;
impl RuleAnalyzer {
    pub fn card(s: &OkLabSummary) -> StyleCard {
        let temperature = if s.warmth > 0.08 {
            "暖调"
        } else if s.warmth < -0.08 {
            "冷调"
        } else {
            "中性"
        };
        let contrast = if s.contrast > 0.65 {
            "高反差"
        } else if s.contrast < 0.3 {
            "低反差"
        } else {
            "中等反差"
        };
        StyleCard {
            analyzer: "oklab".into(),
            summary: format!(
                "{temperature} · {contrast} · 中位明度 {:.0}%",
                100. * s.lightness_percentiles[2]
            ),
            ..StyleCard::default()
        }
    }
}
#[async_trait]
impl StyleAnalyzerHook for RuleAnalyzer {
    async fn analyze(&self, item: &Inspiration, _: &[u8]) -> Result<StyleCard> {
        Ok(Self::card(&item.oklab_summary))
    }
}

/// 导入返回值，同一 SHA-256 只更新显式提交的字段。
#[derive(Serialize)]
pub struct Receipt {
    #[serde(flatten)]
    pub item: Inspiration,
    pub deduplicated: bool,
    /// 只有服务接了 AI 分析钩子、任务真正会被处理时才为 true。
    pub llm_analysis_queued: bool,
    /// 已排队但当前没有分析钩子（如 NAS 独立运行），等电脑端接上后再分析。
    #[serde(default)]
    pub llm_analysis_deferred: bool,
}

/// 等电脑端认领的新灵感（持久化在 sync.json，重启不丢；电脑端处理后 ack 移除）。
#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PendingInspiration {
    pub id: String,
    pub inspiration_id: String,
    pub sha256: String,
    pub filename: String,
    pub source_app: String,
    pub received_at: String,
    #[serde(flatten)]
    pub extra: Extra,
}

fn default_revision_one() -> u64 {
    1
}
/// 等电脑端写回图库的星级 / 旗标改动；同一张成片未认领的改动合并成一条（最后一次为准）。
#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PendingReview {
    #[serde(default = "default_revision_one")]
    pub revision: u64,
    pub id: String,
    pub entry_id: String,
    pub device_id: String,
    pub rating: Option<u8>,
    pub flag: Option<i8>,
    pub reviewed_at: String,
    #[serde(default)]
    pub asset_id: Option<String>,
    /// 本机 RAW 路径只给电脑端宿主进程用，不随 HTTP 输出
    #[serde(default, skip_serializing, alias = "local_raw_path")]
    pub raw_path: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}
/// 可见性范围。
#[derive(Default, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    #[default]
    Live,
    Trashed,
    All,
}
/// 场景精确匹配，全文关键词包含文件名、来源、备注及标签。
#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Filter {
    pub scope: Scope,
    pub scene: Option<String>,
    pub q: Option<String>,
}
/// 回收站操作与元数据更新分开。
pub enum Change {
    Patch(Patch),
    Trash,
    Restore,
}

/// 盲选记录以图片 ID 关联原件，宿主可映射为 L0 PreferenceEvent。
#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Vote {
    pub id: String,
    pub device_id: String,
    pub chosen: String,
    pub rejected: Vec<String>,
    pub scene: Option<SceneBucket>,
    pub created_at: String,
    #[serde(flatten)]
    pub extra: Extra,
}
/// 请求持久化后，只有模型适配器成功返回才记为完成。
#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Job {
    pub id: String,
    pub inspiration_id: String,
    pub status: String,
    pub error: Option<String>,
    pub created_at: String,
    #[serde(flatten)]
    pub extra: Extra,
}
/// 最近导出成片，由宿主写入（支持手机沙发审片打星、留用/排除旗标与远程重算）。
#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GalleryEntry {
    pub id: String,
    pub filename: String,
    pub finished_at: String,
    /// 本机 RAW 路径：只给电脑端宿主进程用，任何 JSON 输出（手机 API、sync.json 条目）都不带它；
    /// 存储内部另存在 `gallery_raw_paths`，`recent()` 读回时补上。
    #[serde(skip_serializing)]
    pub raw_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recipe_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scene_bucket: Option<SceneBucket>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thumbnail_url: Option<String>,
    pub rating: u8,
    /// `1` 留用，`0` 未标，`-1` 排除
    pub flag: i8,
    /// 每次审片写入递增的修订号，用于双端并发乐观锁与防旧状态回写。
    #[serde(default = "default_revision_one")]
    pub revision: u64,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 手机端沙发审片提交（1–5 星评分 + 留用/排除旗标）。
#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct StudioReview {
    #[serde(alias = "entry_id")]
    pub entry_id: String,
    #[serde(alias = "device_id")]
    pub device_id: String,
    pub rating: Option<u8>,
    pub flag: Option<i8>,
    #[serde(default, alias = "expected_revision")]
    pub expected_revision: Option<u64>,
    #[serde(alias = "reviewed_at")]
    pub reviewed_at: String,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 审片写入结果：正常更新或版本冲突（返回当前最新条目）。
#[derive(Clone)]
pub enum GalleryReviewResult {
    Updated(GalleryEntry),
    Conflict(GalleryEntry),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandStatus {
    Queued,
    Running,
    Done,
    Failed,
    PartialFailed,
}
impl CommandStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::PartialFailed => "partial_failed",
        }
    }
}
#[derive(Default, Clone, Serialize, Deserialize)]
pub struct BatchSnapshot {
    pub folder: PathBuf,
    pub files: Vec<PathBuf>,
}
pub struct CommandReport {
    pub summary: String,
    pub succeeded: usize,
    pub failed: usize,
    pub skipped: usize,
}
impl From<String> for CommandReport {
    fn from(summary: String) -> Self {
        Self {
            summary,
            succeeded: 1,
            failed: 0,
            skipped: 0,
        }
    }
}
/// 手机端发往电脑暗房的远程遥控指令（重算单张 / 套用灵感白盒基因 / 触发千图千面批修）。
#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct StudioCommand {
    #[serde(skip)]
    pub snapshot: Option<BatchSnapshot>,
    #[serde(default, rename = "succeeded_count", alias = "succeededCount")]
    pub succeeded_count: usize,
    #[serde(default, rename = "failed_count", alias = "failedCount")]
    pub failed_count: usize,
    #[serde(default, rename = "skipped_count", alias = "skippedCount")]
    pub skipped_count: usize,
    pub id: String,
    #[serde(alias = "device_id")]
    pub device_id: String,
    /// `"redevelop"` / `"apply_inspiration"` / `"hetero_batch"`
    pub command: String,
    #[serde(alias = "target_id", skip_serializing_if = "Option::is_none")]
    pub target_id: Option<String>,
    #[serde(default)]
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub persona: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diversity: Option<f32>,
    /// `"queued"` / `"running"` / `"done"` / `"failed"`
    pub status: String,
    #[serde(alias = "result_summary", skip_serializing_if = "Option::is_none")]
    pub result_summary: Option<String>,
    #[serde(alias = "created_at")]
    pub created_at: String,
    #[serde(alias = "updated_at")]
    pub updated_at: String,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 宿主可选注入的远程遥控指令执行钩子（例如接到电脑端 3090 实时重算或触发批修）。
#[async_trait]
pub trait StudioCommandHook: Send + Sync {
    fn snapshot(&self, _cmd: &StudioCommand) -> Result<Option<BatchSnapshot>> {
        Ok(None)
    }
    async fn execute(&self, cmd: &StudioCommand) -> Result<String>;
    async fn execute_report(&self, cmd: &StudioCommand) -> Result<CommandReport> {
        self.execute(cmd).await.map(Into::into)
    }
}

/// 每次 take_job 取一张原图，重启后可重新领取未完成任务。
pub struct AnalysisInput {
    pub job_id: String,
    pub item: Inspiration,
    pub original: Vec<u8>,
}

/// 同步接口在 spawn_blocking 内执行，分析期间不持有存储锁。
pub trait SyncStore: Send + Sync {
    fn ingest(&self, image: Prepared, meta: Metadata) -> Result<Receipt>;
    fn ingest_with_policy(
        &self,
        image: Prepared,
        meta: Metadata,
        _allow_update_existing: bool,
    ) -> Result<Receipt> {
        self.ingest(image, meta)
    }
    fn list(&self, filter: Filter) -> Result<Vec<Inspiration>>;
    fn thumb(&self, id: &str) -> Result<Vec<u8>>;
    fn change(&self, id: &str, change: Change) -> Result<Inspiration>;
    fn vote(&self, vote: Vote) -> Result<Vote>;
    fn jobs(&self) -> Result<Vec<Job>>;
    fn take_job(&self) -> Result<Option<AnalysisInput>>;
    fn finish_job(&self, job_id: &str, outcome: Result<StyleCard>) -> Result<()>;
    fn recent(&self) -> Result<Vec<GalleryEntry>>;

    fn publish_gallery(&self, _entry: GalleryEntry, _thumb_bytes: Option<&[u8]>) -> Result<()> {
        Err(AlbaError::Unsupported("当前存储不支持发布最近成片".into()))
    }
    fn gallery_thumb(&self, id: &str) -> Result<Vec<u8>> {
        Err(AlbaError::NotFound(format!("找不到成片缩略图：{id}")))
    }
    fn review_gallery(&self, _review: StudioReview) -> Result<GalleryEntry> {
        Err(AlbaError::Unsupported("当前存储不支持沙发审片更新".into()))
    }
    fn review_gallery_checked(&self, review: StudioReview) -> Result<GalleryReviewResult> {
        self.review_gallery(review)
            .map(GalleryReviewResult::Updated)
    }
    fn enqueue_command(&self, _cmd: StudioCommand) -> Result<StudioCommand> {
        Err(AlbaError::Unsupported("当前存储不支持远程暗房指令".into()))
    }
    fn list_commands(&self, _limit: usize) -> Result<Vec<StudioCommand>> {
        Ok(Vec::new())
    }
    fn take_command(&self) -> Result<Option<StudioCommand>> {
        Ok(None)
    }
    fn finish_command_report(&self, id: &str, outcome: Result<CommandReport>) -> Result<()> {
        self.finish_command(id, outcome.map(|r| r.summary))
    }
    fn finish_command(&self, _id: &str, _outcome: Result<String>) -> Result<()> {
        Ok(())
    }
    fn enqueue_pending_inspiration(&self, _inspiration_id: &str) -> Result<PendingInspiration> {
        Err(AlbaError::Unsupported(
            "当前存储不支持灵感待处理队列".into(),
        ))
    }
    fn list_pending_inspirations(&self) -> Result<Vec<PendingInspiration>> {
        Ok(Vec::new())
    }
    fn ack_pending_inspiration(&self, _id: &str) -> Result<bool> {
        Ok(false)
    }
    fn list_pending_reviews(&self) -> Result<Vec<PendingReview>> {
        Ok(Vec::new())
    }
    fn ack_pending_review_with_revision(
        &self,
        id: &str,
        expected_revision: Option<u64>,
    ) -> Result<bool> {
        if expected_revision.is_none() {
            self.ack_pending_review(id)
        } else {
            Ok(false)
        }
    }
    fn ack_pending_review(&self, _id: &str) -> Result<bool> {
        Ok(false)
    }
}

#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default)]
struct Index {
    generation: u64,
    items: Vec<Inspiration>,
    votes: Vec<Vote>,
    jobs: Vec<Job>,
    gallery: Vec<GalleryEntry>,
    gallery_raw_paths: std::collections::BTreeMap<String, String>,
    commands: Vec<StudioCommand>,
    snapshots: std::collections::BTreeMap<String, BatchSnapshot>,
    pending_inspirations: Vec<PendingInspiration>,
    #[serde(serialize_with = "serialize_local_reviews")]
    pending_reviews: Vec<PendingReview>,
    #[serde(flatten)]
    extra: Extra,
}
// 本地索引和增量日志持久化路径，HTTP 直接序列化 PendingReview 时省略路径。
fn serialize_local_reviews<S: serde::Serializer>(
    reviews: &[PendingReview],
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct LocalReview<'a> {
        #[serde(flatten)]
        review: &'a PendingReview,
        #[serde(rename = "local_raw_path")]
        raw_path: &'a Option<String>,
    }
    serializer.collect_seq(reviews.iter().map(|review| LocalReview {
        review,
        raw_path: &review.raw_path,
    }))
}

impl Index {
    fn put_gallery(&mut self, mut entry: GalleryEntry) {
        let prev_rev = self
            .gallery
            .iter()
            .find(|e| e.id == entry.id)
            .map(|e| e.revision)
            .unwrap_or(0);
        entry.revision = entry.revision.max(prev_rev).max(1);
        match &entry.raw_path {
            Some(p) => {
                self.gallery_raw_paths.insert(entry.id.clone(), p.clone());
            }
            None => {
                self.gallery_raw_paths.remove(&entry.id);
            }
        }
        self.gallery.retain(|e| e.id != entry.id);
        self.gallery.insert(0, entry);
        if self.gallery.len() > 100 {
            for e in self.gallery.drain(100..) {
                self.gallery_raw_paths.remove(&e.id);
            }
        }
    }
    fn push_pending_inspiration(&mut self, item: &Inspiration) -> PendingInspiration {
        if let Some(p) = self
            .pending_inspirations
            .iter()
            .find(|p| p.inspiration_id == item.id)
        {
            return p.clone();
        }
        let p = PendingInspiration {
            id: Uuid::new_v4().to_string(),
            inspiration_id: item.id.clone(),
            sha256: item.sha256.clone(),
            filename: item.filename.clone(),
            source_app: item.source_app.clone(),
            received_at: now(),
            ..Default::default()
        };
        self.pending_inspirations.push(p.clone());
        p
    }
    fn item(&mut self, id: &str) -> Result<&mut Inspiration> {
        self.items
            .iter_mut()
            .find(|x| x.id == id)
            .ok_or_else(|| AlbaError::NotFound(id.into()))
    }
}

// 高频审片只替换审片表；下一次全量写入把它合入主索引。代次避免崩溃时回放过时的审片。
#[derive(Serialize, Deserialize)]
struct ReviewDelta {
    generation: u64,
    gallery: Vec<GalleryEntry>,
    #[serde(serialize_with = "serialize_local_reviews")]
    pending_reviews: Vec<PendingReview>,
}
/// 目录包含 sync.json、originals 和 thumbs，原图不用用户文件名拼路径。
pub struct FileSyncStore {
    root: PathBuf,
    index: Mutex<Index>,
    _session: fs::File,
}
impl FileSyncStore {
    pub fn ack_pending_review_with_revision(
        &self,
        id: &str,
        expected_revision: Option<u64>,
    ) -> Result<bool> {
        self.update_review(|db| {
            let Some(pos) = db
                .pending_reviews
                .iter()
                .position(|p| p.id == id && expected_revision.unwrap_or(1) == p.revision)
            else {
                return Ok(false);
            };
            db.pending_reviews.remove(pos);
            Ok(true)
        })
    }
    fn read_index(root: &Path) -> Result<Index> {
        let mut index: Index = read_json(&root.join("sync.json"))?;
        if let Some(delta) = read_json::<Option<ReviewDelta>>(&root.join("reviews.json"))?
            && delta.generation == index.generation
        {
            index.gallery = delta.gallery;
            index.pending_reviews = delta.pending_reviews;
        }
        for e in &mut index.gallery {
            if let Some(p) = e.raw_path.take() {
                index.gallery_raw_paths.insert(e.id.clone(), p);
            }
            e.raw_path = index.gallery_raw_paths.get(&e.id).cloned();
        }
        // 旧记录迁移时从尚未淘汰的图库条目恢复身份。
        for p in &mut index.pending_reviews {
            if p.asset_id.is_none()
                && p.raw_path.is_none()
                && let Some(entry) = index.gallery.iter().find(|e| e.id == p.entry_id)
            {
                p.asset_id = entry
                    .extra
                    .get("asset_id")
                    .and_then(|id| id.as_str())
                    .map(str::to_owned);
                p.raw_path = entry.raw_path.clone();
            }
        }
        Ok(index)
    }
    fn lock(root: &Path) -> Result<std::fs::File> {
        let path = root.join("sync.lock");
        std::fs::create_dir_all(root).map_err(|e| AlbaError::io(root, e))?;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| AlbaError::io(&path, e))?;
        file.lock().map_err(|e| AlbaError::io(&path, e))?;
        Ok(file)
    }
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_owned();
        let _lock = Self::lock(&root)?;
        let mut index = Self::read_index(&root)?;
        let path = root.join("session.lock");
        let session = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| AlbaError::io(&path, e))?;
        let first = match session.try_lock() {
            Ok(()) => {
                session.unlock().map_err(|e| AlbaError::io(&path, e))?;
                true
            }
            Err(std::fs::TryLockError::WouldBlock) => false,
            Err(std::fs::TryLockError::Error(e)) => return Err(AlbaError::io(&path, e)),
        };
        session.lock_shared().map_err(|e| AlbaError::io(&path, e))?;
        let mut recovered = false;
        for job in &mut index.jobs {
            if first && job.status == "running" {
                recovered = true;
                job.status = "queued".into();
            }
        }
        for cmd in &mut index.commands {
            if first && cmd.status == "running" {
                recovered = true;
                cmd.status = "queued".into();
            }
        }
        if recovered {
            write_json(&root.join("sync.json"), &index)?;
        }
        Ok(Self {
            root,
            index: Mutex::new(index),
            _session: session,
        })
    }
    fn data(&self) -> std::sync::MutexGuard<'_, Index> {
        self.index.lock().expect("索引写入线程异常退出")
    }
    fn update<T>(&self, change: impl FnOnce(&mut Index) -> Result<T>) -> Result<T> {
        let mut data = self.data();
        let _lock = Self::lock(&self.root)?;
        let mut next = Self::read_index(&self.root)?;
        let result = change(&mut next)?;
        next.generation += 1;
        write_json(&self.root.join("sync.json"), &next)?;
        *data = next;
        Ok(result)
    }
    fn update_review<T>(&self, change: impl FnOnce(&mut Index) -> Result<T>) -> Result<T> {
        let mut data = self.data();
        let _lock = Self::lock(&self.root)?;
        let mut next = Self::read_index(&self.root)?;
        let result = change(&mut next)?;
        let delta = ReviewDelta {
            generation: next.generation,
            gallery: std::mem::take(&mut next.gallery),
            pending_reviews: std::mem::take(&mut next.pending_reviews),
        };
        write_json(&self.root.join("reviews.json"), &delta)?;
        next.gallery = delta.gallery;
        next.pending_reviews = delta.pending_reviews;
        *data = next;
        Ok(result)
    }
    pub fn get_gallery_item(&self, id: &str) -> Option<GalleryEntry> {
        self.data().gallery.iter().find(|e| e.id == id).cloned()
    }
    pub fn votes(&self) -> Vec<Vote> {
        self.data().votes.clone()
    }
    pub fn publish(&self, entry: GalleryEntry) -> Result<()> {
        self.update(|db| {
            db.put_gallery(entry);
            Ok(())
        })
    }
    fn read(&self, path: PathBuf) -> Result<Vec<u8>> {
        fs::read(&path).map_err(|e| AlbaError::io(path, e))
    }
}
impl SyncStore for FileSyncStore {
    fn ingest(&self, image: Prepared, meta: Metadata) -> Result<Receipt> {
        self.ingest_with_policy(image, meta, true)
    }
    fn ingest_with_policy(
        &self,
        image: Prepared,
        meta: Metadata,
        allow_update_existing: bool,
    ) -> Result<Receipt> {
        self.update(|db| {
            let existing = db.items.iter().position(|x| x.sha256 == image.sha256);
            if let Some(i) = existing
                && !allow_update_existing
            {
                return Ok(Receipt {
                    item: db.items[i].clone(),
                    deduplicated: true,
                    llm_analysis_queued: false,
                    llm_analysis_deferred: false,
                });
            }
            let item = if let Some(i) = existing {
                &mut db.items[i]
            } else {
                let id = image.sha256.clone();
                atomic_write(&self.root.join("originals").join(&id), &image.bytes)?;
                atomic_write(
                    &self.root.join("thumbs").join(format!("{id}.webp")),
                    &image.thumb,
                )?;
                let style_card = RuleAnalyzer::card(&image.oklab_summary);
                db.items.push(Inspiration {
                    id,
                    sha256: image.sha256,
                    asset_id: image.asset_id,
                    created_at: now(),
                    palette_hex: image.palette_hex,
                    oklab_summary: image.oklab_summary,
                    style_card,
                    ..Default::default()
                });
                db.items.last_mut().expect("刚插入灵感")
            };
            item.apply(meta.patch);
            if let Some(v) = meta.filename {
                item.filename = v;
            }
            if let Some(v) = meta.source_url {
                item.source_url = v;
            }
            if let Some(v) = meta.source_app {
                item.source_app = v;
            }
            if meta.trigger_llm_analysis
                && !db.jobs.iter().any(|j| {
                    j.inspiration_id == item.id && matches!(j.status.as_str(), "queued" | "running")
                })
            {
                db.jobs.push(Job {
                    id: Uuid::new_v4().to_string(),
                    inspiration_id: item.id.clone(),
                    status: "queued".into(),
                    created_at: now(),
                    ..Default::default()
                });
            }
            let item = item.clone();
            if existing.is_none() {
                db.push_pending_inspiration(&item);
            }
            Ok(Receipt {
                item,
                deduplicated: existing.is_some(),
                llm_analysis_queued: meta.trigger_llm_analysis,
                llm_analysis_deferred: false,
            })
        })
    }
    fn list(&self, filter: Filter) -> Result<Vec<Inspiration>> {
        let q = filter.q.unwrap_or_default().to_lowercase();
        let mut items =
            self.data()
                .items
                .iter()
                .filter(|x| {
                    let scope = match filter.scope {
                        Scope::Live => x.trashed_at.is_none(),
                        Scope::Trashed => x.trashed_at.is_some(),
                        Scope::All => true,
                    };
                    scope
                        && filter.scene.as_deref().is_none_or(|s| {
                            x.scene_bucket.as_ref().map(SceneBucket::as_str) == Some(s)
                        })
                        && (q.is_empty()
                            || [&x.note, &x.filename, &x.source_app, &x.source_url]
                                .into_iter()
                                .chain(&x.tags)
                                .any(|s| s.to_lowercase().contains(&q)))
                })
                .cloned()
                .collect::<Vec<_>>();
        items.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        Ok(items)
    }
    fn thumb(&self, id: &str) -> Result<Vec<u8>> {
        let hash = self.data().item(id)?.sha256.clone();
        self.read(self.root.join("thumbs").join(format!("{hash}.webp")))
    }
    fn change(&self, id: &str, change: Change) -> Result<Inspiration> {
        self.update(|db| {
            let item = db.item(id)?;
            match change {
                Change::Patch(p) => item.apply(p),
                Change::Trash => item.trashed_at = Some(now()),
                Change::Restore => item.trashed_at = None,
            }
            item.updated_at = now();
            Ok(item.clone())
        })
    }
    fn vote(&self, mut vote: Vote) -> Result<Vote> {
        self.update(|db| {
            // 幂等去重：同事件 ID 重传直接返回已存结果，避免重复计票
            if !vote.id.is_empty()
                && let Some(existing) = db.votes.iter().find(|v| v.id == vote.id)
            {
                return Ok(existing.clone());
            }
            let mut ids = std::collections::HashSet::new();
            for id in std::iter::once(&vote.chosen).chain(&vote.rejected) {
                if !ids.insert(id) || db.item(id)?.trashed_at.is_some() {
                    return Err(AlbaError::Unsupported("请选择不同的在库图片".into()));
                }
            }
            if !matches!(vote.rejected.len(), 1 | 3) {
                return Err(AlbaError::Unsupported("请选择二选一或四选一".into()));
            }
            if vote.scene.is_none() {
                vote.scene = db.item(&vote.chosen)?.scene_bucket.clone();
            }
            db.votes.push(vote.clone());
            Ok(vote)
        })
    }
    fn jobs(&self) -> Result<Vec<Job>> {
        Ok(self.data().jobs.clone())
    }
    fn take_job(&self) -> Result<Option<AnalysisInput>> {
        if !self.data().jobs.iter().any(|j| j.status == "queued") {
            return Ok(None);
        }
        self.update(|db| {
            let Some(job) = db.jobs.iter_mut().find(|j| j.status == "queued") else {
                return Ok(None);
            };
            job.status = "running".into();
            let job_id = job.id.clone();
            let id = job.inspiration_id.clone();
            let item = db.item(&id)?.clone();
            let original = self.read(self.root.join("originals").join(&item.sha256))?;
            Ok(Some(AnalysisInput {
                job_id,
                item,
                original,
            }))
        })
    }
    fn finish_job(&self, id: &str, outcome: Result<StyleCard>) -> Result<()> {
        self.update(|db| {
            let job = db
                .jobs
                .iter_mut()
                .find(|j| j.id == id)
                .ok_or_else(|| AlbaError::NotFound(id.into()))?;
            match outcome {
                Ok(card) => {
                    job.status = "done".into();
                    let item_id = job.inspiration_id.clone();
                    db.item(&item_id)?.style_card = card;
                }
                Err(e) => {
                    job.status = "failed".into();
                    job.error = Some(e.to_string());
                }
            }
            Ok(())
        })
    }
    fn recent(&self) -> Result<Vec<GalleryEntry>> {
        Ok(self.data().gallery.iter().take(50).cloned().collect())
    }
    fn publish_gallery(&self, mut entry: GalleryEntry, thumb_bytes: Option<&[u8]>) -> Result<()> {
        if let Some(bytes) = thumb_bytes {
            let safe_id: String = entry
                .id
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            atomic_write(
                &self
                    .root
                    .join("gallery_thumbs")
                    .join(format!("{safe_id}.jpg")),
                bytes,
            )?;
            if entry.thumbnail_url.is_none() {
                entry.thumbnail_url = Some(format!("/api/gallery/{}/thumb", entry.id));
            }
        }
        self.update(|db| {
            db.put_gallery(entry);
            Ok(())
        })
    }
    fn gallery_thumb(&self, id: &str) -> Result<Vec<u8>> {
        let safe_id: String = id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        self.read(
            self.root
                .join("gallery_thumbs")
                .join(format!("{safe_id}.jpg")),
        )
    }
    fn review_gallery(&self, review: StudioReview) -> Result<GalleryEntry> {
        match self.review_gallery_checked(review)? {
            GalleryReviewResult::Updated(entry) => Ok(entry),
            GalleryReviewResult::Conflict(_) => Err(AlbaError::Invalid(
                "成片审片修订号冲突，请刷新后重试".into(),
            )),
        }
    }
    fn review_gallery_checked(&self, review: StudioReview) -> Result<GalleryReviewResult> {
        self.update_review(|db| {
            let entry = db
                .gallery
                .iter_mut()
                .find(|e| e.id == review.entry_id)
                .ok_or_else(|| AlbaError::NotFound(format!("找不到成片：{}", review.entry_id)))?;
            let current_rev = entry.revision.max(1);
            entry.revision = current_rev;
            if let Some(expected) = review.expected_revision
                && expected != current_rev
            {
                return Ok(GalleryReviewResult::Conflict(entry.clone()));
            }
            let mutated = review.rating.is_some() || review.flag.is_some();
            if let Some(r) = review.rating {
                entry.rating = r.min(5);
            }
            if let Some(f) = review.flag {
                entry.flag = f.clamp(-1, 1);
            }
            if mutated {
                entry.revision = current_rev.saturating_add(1);
            }
            entry.extra.insert(
                "last_reviewed_at".into(),
                serde_json::json!(review.reviewed_at),
            );
            entry.extra.insert(
                "last_reviewed_device".into(),
                serde_json::json!(review.device_id),
            );
            let entry = entry.clone();
            if mutated {
                let rating = review.rating.map(|_| entry.rating);
                let flag = review.flag.map(|_| entry.flag);
                if let Some(p) = db
                    .pending_reviews
                    .iter_mut()
                    .find(|p| p.entry_id == entry.id)
                {
                    p.revision += 1;
                    p.rating = rating.or(p.rating);
                    p.flag = flag.or(p.flag);
                    p.device_id = review.device_id.clone();
                    p.reviewed_at = review.reviewed_at.clone();
                } else {
                    db.pending_reviews.push(PendingReview {
                        revision: 1,
                        id: Uuid::new_v4().to_string(),
                        entry_id: entry.id.clone(),
                        device_id: review.device_id.clone(),
                        rating,
                        flag,
                        reviewed_at: review.reviewed_at.clone(),
                        asset_id: entry
                            .extra
                            .get("asset_id")
                            .and_then(|id| id.as_str())
                            .map(str::to_owned),
                        raw_path: entry.raw_path.clone(),
                        ..Default::default()
                    });
                }
            }
            Ok(GalleryReviewResult::Updated(entry))
        })
    }
    fn enqueue_command(&self, mut cmd: StudioCommand) -> Result<StudioCommand> {
        if cmd.id.trim().is_empty() {
            cmd.id = Uuid::new_v4().to_string();
        }
        let ts = now();
        if cmd.created_at.is_empty() {
            cmd.created_at = ts.clone();
        }
        cmd.updated_at = ts;
        if cmd.status.is_empty() {
            cmd.status = "queued".into();
        }
        self.update(|db| {
            if let Some(snapshot) = cmd.snapshot.take() {
                db.snapshots.insert(cmd.id.clone(), snapshot);
            }
            db.commands.insert(0, cmd.clone());
            let mut completed = 0;
            db.commands.retain(|c| {
                if matches!(c.status.as_str(), "queued" | "running") {
                    return true;
                }
                completed += 1;
                completed <= 80
            });
            Ok(cmd)
        })
    }
    fn list_commands(&self, limit: usize) -> Result<Vec<StudioCommand>> {
        Ok(self
            .data()
            .commands
            .iter()
            .take(limit.clamp(1, 80))
            .cloned()
            .collect())
    }
    fn take_command(&self) -> Result<Option<StudioCommand>> {
        if !self.data().commands.iter().any(|c| c.status == "queued") {
            return Ok(None);
        }
        self.update(|db| {
            let Some(cmd) = db.commands.iter_mut().rev().find(|c| c.status == "queued") else {
                return Ok(None);
            };
            cmd.status = "running".into();
            cmd.updated_at = now();
            let mut claimed = cmd.clone();
            claimed.snapshot = db.snapshots.get(&cmd.id).cloned();
            Ok(Some(claimed))
        })
    }
    fn enqueue_pending_inspiration(&self, inspiration_id: &str) -> Result<PendingInspiration> {
        self.update(|db| {
            let item = db.item(inspiration_id)?.clone();
            Ok(db.push_pending_inspiration(&item))
        })
    }
    fn list_pending_inspirations(&self) -> Result<Vec<PendingInspiration>> {
        Ok(self.data().pending_inspirations.clone())
    }
    fn ack_pending_inspiration(&self, id: &str) -> Result<bool> {
        if !self.data().pending_inspirations.iter().any(|p| p.id == id) {
            return Ok(false);
        }
        self.update(|db| {
            db.pending_inspirations.retain(|p| p.id != id);
            Ok(true)
        })
    }
    fn list_pending_reviews(&self) -> Result<Vec<PendingReview>> {
        let _lock = Self::lock(&self.root)?;
        let db = Self::read_index(&self.root)?;
        Ok(db.pending_reviews)
    }
    fn ack_pending_review(&self, id: &str) -> Result<bool> {
        self.ack_pending_review_with_revision(id, None)
    }
    fn ack_pending_review_with_revision(
        &self,
        id: &str,
        expected_revision: Option<u64>,
    ) -> Result<bool> {
        FileSyncStore::ack_pending_review_with_revision(self, id, expected_revision)
    }
    fn finish_command(&self, id: &str, outcome: Result<String>) -> Result<()> {
        self.finish_command_report(id, outcome.map(Into::into))
    }
    fn finish_command_report(&self, id: &str, outcome: Result<CommandReport>) -> Result<()> {
        self.update(|db| {
            let cmd = db
                .commands
                .iter_mut()
                .find(|c| c.id == id)
                .ok_or_else(|| AlbaError::NotFound(id.into()))?;
            match outcome {
                Ok(report) => {
                    cmd.succeeded_count = report.succeeded;
                    cmd.failed_count = report.failed;
                    cmd.skipped_count = report.skipped;
                    cmd.status = if report.failed == 0 {
                        CommandStatus::Done
                    } else if report.succeeded == 0 {
                        CommandStatus::Failed
                    } else {
                        CommandStatus::PartialFailed
                    }
                    .as_str()
                    .into();
                    cmd.result_summary = Some(report.summary);
                }
                Err(e) => {
                    cmd.failed_count = db.snapshots.get(id).map_or(1, |s| s.files.len().max(1));
                    cmd.status = "failed".into();
                    cmd.result_summary = Some(e.to_string());
                }
            }
            db.snapshots.remove(id);
            cmd.updated_at = now();
            Ok(())
        })
    }
}
