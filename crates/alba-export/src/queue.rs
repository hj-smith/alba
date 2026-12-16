//! 每个槽只在开始任务后加载像素。调用者提供可序列化的轻量任务描述。
use super::temp;
use alba_model::{AlbaError, Extra, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::{Condvar, Mutex},
};

/// 持久化一项任务，描述建议包含原片路径、配方版本、导出参数与目标路径。
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportJob {
    /// 交由调用者解释的完整任务描述。
    pub spec: Value,
    /// 已发布的实际文件名，空值表示待处理。
    pub output: Option<PathBuf>,
    /// 上一轮错误原文，续跑时重新尝试。
    pub error: Option<String>,
    /// 未来字段。
    #[serde(flatten)]
    pub extra: Extra,
}
/// 只含任务描述与结果，不持有像素。
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Snapshot {
    /// 文件版本。
    pub version: u32,
    /// 原始顺序。
    pub jobs: Vec<ExportJob>,
    /// 未来字段。
    #[serde(flatten)]
    pub extra: Extra,
}
impl Snapshot {
    /// 从断点恢复任务描述。
    pub fn load(path: &Path) -> Result<Self> {
        Ok(serde_json::from_slice(
            &fs::read(path).map_err(|e| AlbaError::io(path, e))?,
        )?)
    }
    fn save(&self, path: &Path, create: bool) -> Result<()> {
        let file = temp(path, &serde_json::to_vec(self)?)?;
        if create {
            file.persist_noclobber(path)
        } else {
            file.persist(path)
        }
        .map_err(|e| AlbaError::io(path, e.error))?;
        Ok(())
    }
    /// 成功发布的文件数。
    pub fn completed(&self) -> usize {
        self.jobs.iter().filter(|j| j.output.is_some()).count()
    }
}

/// 线程调度优先级，仅调整 Windows 专用线程。
#[derive(Clone, Copy, Debug, Default)]
pub enum Priority {
    /// 沿用系统默认。
    #[default]
    Normal,
    /// 低于正常优先级。
    BelowNormal,
    /// 空闲时运行。
    Idle,
}
#[cfg(windows)]
fn set_priority(priority: Priority) -> Result<()> {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_IDLE,
    };
    let level = match priority {
        Priority::Normal => return Ok(()),
        Priority::BelowNormal => THREAD_PRIORITY_BELOW_NORMAL,
        Priority::Idle => THREAD_PRIORITY_IDLE,
    };
    // SAFETY: 伪句柄只在当前专用线程立即使用，优先级取 Win32 常量。
    if unsafe { SetThreadPriority(GetCurrentThread(), level) } == 0 {
        return Err(AlbaError::Store(
            std::io::Error::last_os_error().to_string(),
        ));
    }
    Ok(())
}

/// 与各任务开始和结束一一对应的进度通知。
#[derive(Clone, Debug)]
pub enum ExportProgress {
    /// 本轮开始执行该索引的任务，索引从零起。
    Started { index: usize, total: usize },
    /// 文件发布、快照更新完成。
    Finished {
        index: usize,
        completed: usize,
        total: usize,
        path: PathBuf,
    },
    /// 单张失败，后续图片继续。
    Failed { index: usize, error: String },
}
#[derive(Default, PartialEq)]
enum State {
    #[default]
    Running,
    Paused,
    Cancelled,
}
/// 一次运行一个批次，暂停和取消在任务边界生效。
pub struct BoundedExportQueue {
    pool: rayon::ThreadPool,
    state: Mutex<State>,
    wake: Condvar,
    batch: Mutex<()>,
}
impl BoundedExportQueue {
    /// 45 MP 任务的默认估算字节数。
    pub const RESERVATION_45MP: u64 = 1536 * 1024 * 1024;
    /// 槽数为线程数与预算可容纳任务数的较小值。
    pub fn new(
        threads: usize,
        budget_bytes: u64,
        reservation_bytes: u64,
        priority: Priority,
    ) -> Result<Self> {
        let slots = threads.min(budget_bytes.checked_div(reservation_bytes).unwrap_or(0) as usize);
        if slots == 0 {
            return Err(AlbaError::Store("线程数或内存预算不足一个导出槽".into()));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(slots)
            .thread_name(|i| format!("alba-export-{i}"))
            .build()
            .map_err(|e| AlbaError::Store(e.to_string()))?;
        #[cfg(windows)]
        for result in pool.broadcast(|_| set_priority(priority)) {
            result?
        }
        #[cfg(not(windows))]
        let _ = priority;
        Ok(Self {
            pool,
            state: Mutex::default(),
            wake: Condvar::new(),
            batch: Mutex::new(()),
        })
    }
    /// 实际并发上限。
    pub fn slots(&self) -> usize {
        self.pool.current_num_threads()
    }
    /// 暂停派发，保留在途任务。
    pub fn pause(&self) {
        let mut s = self.state.lock().expect("队列互斥");
        if *s == State::Running {
            *s = State::Paused
        }
    }
    /// 继续派发。
    pub fn resume(&self) {
        let mut s = self.state.lock().expect("队列互斥");
        if *s == State::Paused {
            *s = State::Running;
            self.wake.notify_all()
        }
    }
    /// 停止领取新任务，已开始的任务落盘后本轮返回。
    pub fn cancel(&self) {
        *self.state.lock().expect("队列互斥") = State::Cancelled;
        self.wake.notify_all()
    }
    /// 同步执行或续跑。首次传入任务，续跑可传空数组；回调可能在多个线程同时触发。
    /// 每次成功或失败都原子写入快照。掉电发生在发布与记录之间时，续跑可能多出带序号的副本。
    pub fn run(
        &self,
        path: &Path,
        specs: Vec<Value>,
        execute: impl Fn(usize, &Value) -> Result<PathBuf> + Sync,
        progress: impl Fn(ExportProgress) + Sync,
    ) -> Result<Snapshot> {
        let _batch = self
            .batch
            .try_lock()
            .map_err(|_| AlbaError::Store("此队列已有批次在执行".into()))?;
        let mut snapshot = match Snapshot::load(path) {
            Ok(saved) => {
                if !specs.is_empty() && !saved.jobs.iter().map(|j| &j.spec).eq(&specs) {
                    return Err(AlbaError::Store(format!(
                        "{} 已有另一批任务",
                        path.display()
                    )));
                }
                saved
            }
            Err(AlbaError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
                let fresh = Snapshot {
                    version: 1,
                    jobs: specs
                        .into_iter()
                        .map(|spec| ExportJob {
                            spec,
                            ..Default::default()
                        })
                        .collect(),
                    ..Default::default()
                };
                fresh.save(path, true)?;
                fresh
            }
            Err(e) => return Err(e),
        };
        for job in &mut snapshot.jobs {
            if let Some(output) = &job.output
                && !output.try_exists().map_err(|e| AlbaError::io(output, e))?
            {
                job.output = None
            }
        }
        let total = snapshot.jobs.len();
        let pending = snapshot
            .jobs
            .iter()
            .enumerate()
            .filter_map(|(i, j)| j.output.is_none().then_some(i))
            .collect::<Vec<_>>();
        let cursor = std::sync::atomic::AtomicUsize::new(0);
        let saved = Mutex::new(snapshot);
        let statuses = self.pool.broadcast(|_| -> Result<()> {
            loop {
                let pos = {
                    let state = self.state.lock().expect("队列互斥");
                    let state = self
                        .wake
                        .wait_while(state, |s| {
                            *s == State::Paused
                                && cursor.load(std::sync::atomic::Ordering::Relaxed) < pending.len()
                        })
                        .expect("暂停唤醒");
                    if *state == State::Cancelled {
                        return Ok(());
                    }
                    cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                };
                let Some(&index) = pending.get(pos) else {
                    return Ok(());
                };
                let spec = saved.lock().expect("快照互斥").jobs[index].spec.clone();
                progress(ExportProgress::Started { index, total });
                let result = execute(index, &spec);
                let event = {
                    let mut snapshot = saved.lock().expect("快照互斥");
                    let job = &mut snapshot.jobs[index];
                    let event = match result {
                        Ok(path) => {
                            job.output = Some(path.clone());
                            job.error = None;
                            ExportProgress::Finished {
                                index,
                                completed: snapshot.completed(),
                                total,
                                path,
                            }
                        }
                        Err(e) => {
                            let error = e.to_string();
                            job.error = Some(error.clone());
                            ExportProgress::Failed { index, error }
                        }
                    };
                    if let Err(e) = snapshot.save(path, false) {
                        self.cancel();
                        return Err(e);
                    }
                    event
                };
                progress(event);
            }
        });
        *self.state.lock().expect("队列互斥") = State::Running;
        for status in statuses {
            status?
        }
        Ok(saved.into_inner().expect("快照互斥"))
    }
}
