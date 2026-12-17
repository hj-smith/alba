//! 联机拍摄与热文件夹全自动暗房引擎。
//!
//! 后台线程轮询目录；一个文件的（大小, 修改时间）连续 `stable_checks` 次轮询不变且大小 > 0，
//! 才认为写完并交给回调（选片 / 显影 / 落盘）。处理过的（路径, 大小, 修改时间）不再处理；
//! 同名文件被新内容覆盖会作为新版本再处理一次。停止时线程立即醒来、退出并被 join。
//!
//! 防自循环：输出目录与输入目录是同一个（按 canonicalize 比较）时，成片改落到 `<out>/alba_delivered/`
//! （轮询不进子目录）；回调报告的输出文件进 `emitted_outputs`，再出现在输入目录里也不处理；
//! 文件名以 `_alba` 结尾的 Alba 成片同样跳过。
//!
//! 计数分开：启动时已存在而跳过、成功、失败、待稳定，外加最近处理记录（文件名、状态、耗时、错误原文）。

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use alba_model::{AlbaError, Extra, Result};
use serde::{Deserialize, Serialize};

/// 热文件夹参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WatchConfig {
    pub dir: PathBuf,
    /// 轮询间隔（毫秒）
    pub poll_interval_ms: u64,
    /// 大小 + 修改时间需连续不变的轮询次数
    pub stable_checks: u32,
    /// 只处理这些扩展名（小写、不带点）；空 = 全部
    pub extensions: Vec<String>,
    /// 启动时文件夹里已有的文件视为已处理
    pub ignore_existing: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 输入与输出是同一文件夹时的成片子目录名。
pub const DELIVERY_SUBDIR: &str = "alba_delivered";

fn canonical(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

/// 成片应写到的目录：输出目录就是输入目录（按 canonicalize 比较）时改为其下 `alba_delivered`。
pub fn delivery_dir_for(input_dir: &Path, output_dir: &Path) -> PathBuf {
    if canonical(output_dir) == canonical(input_dir) {
        output_dir.join(DELIVERY_SUBDIR)
    } else {
        output_dir.to_path_buf()
    }
}

impl Default for WatchConfig {
    fn default() -> Self {
        Self {
            dir: PathBuf::new(),
            poll_interval_ms: 500,
            stable_checks: 2,
            extensions: Vec::new(),
            ignore_existing: false,
            extra: Extra::new(),
        }
    }
}

/// 交给回调的一个稳定文件。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchJob {
    pub path: PathBuf,
    pub size_bytes: u64,
    /// 修改时间（Unix 毫秒）
    pub modified_ms: i64,
}

/// 事件种类。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WatchEventKind {
    Started,
    Detected,
    Stable,
    Processed,
    Failed,
    Stopped,
}

/// 回调的结果：给人看的说明与这次写出的文件（这些文件即使落在输入目录里也不会再被当作输入）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WatchOutcome {
    pub message: String,
    pub outputs: Vec<PathBuf>,
}

/// 一条处理记录的状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WatchItemStatus {
    Succeeded,
    Failed,
    /// Alba 自己写出的成片，出现在输入目录里，跳过
    SkippedOwnOutput,
}

/// 最近一张的处理记录。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WatchRecent {
    pub at_ms: i64,
    pub file_name: String,
    pub status: WatchItemStatus,
    pub elapsed_ms: f64,
    /// 成功时为回调说明，失败时为错误原文
    pub detail: String,
}

/// 分开的计数：界面显示"已出片"只用 `succeeded`。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WatchStats {
    /// 启动时就在文件夹里、按设置跳过的文件数
    pub seen_existing_skipped: usize,
    pub succeeded: usize,
    pub failed: usize,
    /// 已发现、还在等写完（大小 / 时间未稳定）的文件数
    pub pending: usize,
    /// 跳过的 Alba 自己的成片
    pub skipped_own_outputs: usize,
    /// 最近 50 条处理记录，新的在后
    pub recent_events: Vec<WatchRecent>,
}

#[derive(Default)]
struct Shared {
    /// 已处理（成功或失败）的签名，同签名不再处理
    done: BTreeMap<PathBuf, (u64, i64)>,
    succeeded: BTreeSet<PathBuf>,
    emitted: HashSet<PathBuf>,
    stats: WatchStats,
    recent: VecDeque<WatchRecent>,
}

impl Shared {
    fn record(&mut self, path: &Path, status: WatchItemStatus, elapsed_ms: f64, detail: String) {
        if self.recent.len() >= 50 {
            self.recent.pop_front();
        }
        self.recent.push_back(WatchRecent {
            at_ms: now_ms(),
            file_name: path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            status,
            elapsed_ms,
            detail,
        });
    }
}

/// 事件日志一条。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WatchEvent {
    pub at_ms: i64,
    pub kind: WatchEventKind,
    pub path: Option<PathBuf>,
    pub detail: String,
}

/// 热文件夹引擎。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WatchFolderEngine {
    pub config: WatchConfig,
    /// 已处理过的文件（例如上次会话留下的），不再处理
    pub already_processed: BTreeSet<PathBuf>,
    /// 成片输出目录；与输入目录相同时实际写到 `<out>/alba_delivered/`，见 [`WatchFolderEngine::delivery_dir`]
    pub output_dir: Option<PathBuf>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 运行中的引擎句柄；`stop` 或析构时优雅停止并回收线程。
pub struct WatchHandle {
    stop_tx: Option<Sender<()>>,
    thread: Option<JoinHandle<()>>,
    log: Arc<Mutex<Vec<WatchEvent>>>,
    shared: Arc<Mutex<Shared>>,
    delivery_dir: Option<PathBuf>,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

fn push(log: &Mutex<Vec<WatchEvent>>, kind: WatchEventKind, path: Option<&Path>, detail: String) {
    log.lock().expect("日志锁未中毒").push(WatchEvent {
        at_ms: now_ms(),
        kind,
        path: path.map(Path::to_path_buf),
        detail,
    });
}

/// Alba 成片的命名（`<原名>_alba.<扩展名>`）。
fn is_alba_output(path: &Path) -> bool {
    path.file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.to_ascii_lowercase().ends_with("_alba"))
}

/// 写入中的临时文件与隐藏文件不看。
fn wanted(path: &Path, exts: &[String]) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if name.starts_with('.') || name.starts_with('~') {
        return false;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if matches!(
        ext.as_str(),
        "tmp" | "part" | "partial" | "crdownload" | "download"
    ) {
        return false;
    }
    exts.is_empty()
        || exts
            .iter()
            .any(|e| e.trim_start_matches('.').eq_ignore_ascii_case(&ext))
}

fn scan(dir: &Path, exts: &[String]) -> std::io::Result<BTreeMap<PathBuf, (u64, i64)>> {
    let mut out = BTreeMap::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let Ok(meta) = entry.metadata() else { continue };
        if !meta.is_file() || !wanted(&path, exts) {
            continue;
        }
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_millis() as i64);
        out.insert(path, (meta.len(), mtime));
    }
    Ok(out)
}

impl WatchFolderEngine {
    pub fn new(config: WatchConfig) -> Self {
        Self {
            config,
            already_processed: BTreeSet::new(),
            output_dir: None,
            extra: Extra::new(),
        }
    }

    /// 指定成片输出目录。
    pub fn with_output_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.output_dir = Some(dir.into());
        self
    }

    /// 成片应写到的目录；没配输出目录时为 None。
    pub fn delivery_dir(&self) -> Option<PathBuf> {
        self.output_dir
            .as_deref()
            .map(|o| delivery_dir_for(&self.config.dir, o))
    }

    /// 启动后台监控，立即返回句柄。回调返回的文本写进事件日志。
    pub fn start<F>(&self, mut callback: F) -> Result<WatchHandle>
    where
        F: FnMut(&WatchJob) -> Result<String> + Send + 'static,
    {
        self.start_with_outputs(move |job| {
            callback(job).map(|message| WatchOutcome {
                message,
                outputs: Vec::new(),
            })
        })
    }

    /// 同 [`start`](Self::start)，回调同时报告写出的文件；它们不会被再当作输入。
    /// 配了输出目录时先建好 [`WatchFolderEngine::delivery_dir`]。
    pub fn start_with_outputs<F>(&self, mut callback: F) -> Result<WatchHandle>
    where
        F: FnMut(&WatchJob) -> Result<WatchOutcome> + Send + 'static,
    {
        let cfg = self.config.clone();
        let delivery_dir = self.delivery_dir();
        if let Some(d) = &delivery_dir {
            std::fs::create_dir_all(d).map_err(|e| AlbaError::io(d, e))?;
        }
        let first = scan(&cfg.dir, &cfg.extensions).map_err(|e| AlbaError::io(&cfg.dir, e))?;
        let canon_dir = canonical(&cfg.dir);
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut init = Shared::default();
        for (p, sig) in &first {
            if cfg.ignore_existing || self.already_processed.contains(p) {
                init.done.insert(p.clone(), *sig);
                init.stats.seen_existing_skipped += 1;
            }
        }
        let shared = Arc::new(Mutex::new(init));
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let (log2, sh) = (Arc::clone(&log), Arc::clone(&shared));
        push(
            &log,
            WatchEventKind::Started,
            Some(&cfg.dir),
            format!(
                "轮询 {} ms，连续稳定 {} 次触发{}",
                cfg.poll_interval_ms,
                cfg.stable_checks,
                delivery_dir
                    .as_ref()
                    .map(|d| format!("，成片写到 {}", d.display()))
                    .unwrap_or_default()
            ),
        );
        let thread = std::thread::Builder::new()
            .name("alba-watch-folder".into())
            .spawn(move || {
                // 路径 → (上次签名, 已连续稳定次数)
                let mut pending: BTreeMap<PathBuf, ((u64, i64), u32)> = BTreeMap::new();
                let interval = Duration::from_millis(cfg.poll_interval_ms.max(1));
                let lock = || sh.lock().expect("热文件夹状态锁未中毒");
                loop {
                    match scan(&cfg.dir, &cfg.extensions) {
                        Ok(now) => {
                            pending.retain(|p, _| now.contains_key(p));
                            for (path, sig) in now {
                                {
                                    let mut st = lock();
                                    if st.done.get(&path) == Some(&sig) {
                                        continue;
                                    }
                                    let canon = path
                                        .file_name()
                                        .map_or_else(|| path.clone(), |n| canon_dir.join(n));
                                    if st.emitted.contains(&canon) || is_alba_output(&path) {
                                        st.done.insert(path.clone(), sig);
                                        st.stats.skipped_own_outputs += 1;
                                        st.record(
                                            &path,
                                            WatchItemStatus::SkippedOwnOutput,
                                            0.,
                                            "Alba 写出的成片，不再当作输入".into(),
                                        );
                                        pending.remove(&path);
                                        continue;
                                    }
                                }
                                let ready = match pending.get_mut(&path) {
                                    None => {
                                        push(
                                            &log2,
                                            WatchEventKind::Detected,
                                            Some(&path),
                                            format!("{} 字节", sig.0),
                                        );
                                        pending.insert(path.clone(), (sig, 0));
                                        false
                                    }
                                    Some(e) => {
                                        if e.0 == sig {
                                            e.1 += 1;
                                        } else {
                                            *e = (sig, 0);
                                        }
                                        e.1 >= cfg.stable_checks && sig.0 > 0
                                    }
                                };
                                lock().stats.pending = pending.len();
                                if !ready {
                                    continue;
                                }
                                pending.remove(&path);
                                lock().stats.pending = pending.len();
                                push(
                                    &log2,
                                    WatchEventKind::Stable,
                                    Some(&path),
                                    format!("{} 字节连续 {} 次不变", sig.0, cfg.stable_checks),
                                );
                                let job = WatchJob {
                                    path: path.clone(),
                                    size_bytes: sig.0,
                                    modified_ms: sig.1,
                                };
                                let t0 = Instant::now();
                                let result = callback(&job);
                                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.;
                                let mut st = lock();
                                match result {
                                    Ok(out) => {
                                        for o in &out.outputs {
                                            st.emitted.insert(canonical(o));
                                        }
                                        st.stats.succeeded += 1;
                                        st.succeeded.insert(path.clone());
                                        st.record(
                                            &path,
                                            WatchItemStatus::Succeeded,
                                            elapsed_ms,
                                            out.message.clone(),
                                        );
                                        push(
                                            &log2,
                                            WatchEventKind::Processed,
                                            Some(&path),
                                            out.message,
                                        )
                                    }
                                    Err(e) => {
                                        st.stats.failed += 1;
                                        st.record(
                                            &path,
                                            WatchItemStatus::Failed,
                                            elapsed_ms,
                                            e.to_string(),
                                        );
                                        push(
                                            &log2,
                                            WatchEventKind::Failed,
                                            Some(&path),
                                            e.to_string(),
                                        )
                                    }
                                }
                                st.done.insert(path, sig);
                            }
                        }
                        Err(e) => push(
                            &log2,
                            WatchEventKind::Failed,
                            Some(&cfg.dir),
                            format!("读目录失败：{e}"),
                        ),
                    }
                    match stop_rx.recv_timeout(interval) {
                        Err(RecvTimeoutError::Timeout) => continue,
                        Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                    }
                }
                push(
                    &log2,
                    WatchEventKind::Stopped,
                    Some(&cfg.dir),
                    "已停止".into(),
                );
            })
            .map_err(|e| AlbaError::io(&self.config.dir, e))?;
        Ok(WatchHandle {
            stop_tx: Some(stop_tx),
            thread: Some(thread),
            log,
            shared,
            delivery_dir,
        })
    }
}

impl WatchHandle {
    /// 事件日志快照。
    pub fn events(&self) -> Vec<WatchEvent> {
        self.log.lock().expect("日志锁未中毒").clone()
    }

    /// 成功出片数（不含启动时跳过的、失败的、跳过的自家成片）。
    pub fn processed_count(&self) -> usize {
        self.stats().succeeded
    }

    /// 成功出片的输入文件路径。
    pub fn processed_paths(&self) -> Vec<PathBuf> {
        self.shared
            .lock()
            .expect("热文件夹状态锁未中毒")
            .succeeded
            .iter()
            .cloned()
            .collect()
    }

    /// 分开的计数与最近处理记录。
    pub fn stats(&self) -> WatchStats {
        let st = self.shared.lock().expect("热文件夹状态锁未中毒");
        WatchStats {
            recent_events: st.recent.iter().cloned().collect(),
            ..st.stats.clone()
        }
    }

    /// 成片应写到的目录（见 [`WatchFolderEngine::delivery_dir`]）。
    pub fn delivery_dir(&self) -> Option<&Path> {
        self.delivery_dir.as_deref()
    }

    /// 后台线程是否仍在运行。
    pub fn is_running(&self) -> bool {
        self.thread.as_ref().is_some_and(|t| !t.is_finished())
    }

    /// 优雅停止：唤醒线程、等它退出，返回完整事件日志。
    pub fn stop(mut self) -> Vec<WatchEvent> {
        self.shutdown();
        self.events()
    }

    fn shutdown(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for WatchHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}
