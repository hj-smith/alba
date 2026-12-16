//! Alba（晨曦）L3 可选主机资源与 GPU 租约礼让插件。
//!
//! 默认配置全空（关闭状态），跨机零侵入、不触碰磁盘；
//! 配置本机资源调度状态路径后，只读解析 `份额.json`、`GPU租约状态.json` 与 `GPU队列状态.json`，
//! 状态心跳过期超阈值（默认 4 秒）时自动切换至保守模式，确保不与主机交互或其他 GPU 主线任务争抢资源。

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use alba_model::Extra;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 后台计算进程建议的操作系统调度优先级。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProcessPriority {
    /// 正常优先级（主机空闲且资源充裕）
    #[default]
    Normal,
    /// 低于正常优先级（有人使用主机或后台份额受限）
    BelowNormal,
    /// 空闲优先级（内存紧张或界面卡顿）
    Idle,
}

/// 主机礼让插件配置（默认全空即关闭，跨机零侵入）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HostShareConfig {
    /// 本机资源管家发布的 `份额.json` 路径；`None` 表示不启用
    pub quota_path: Option<PathBuf>,
    /// 本机 GPU 租约状态文件 `GPU租约状态.json` 路径；`None` 表示不启用
    pub gpu_lease_path: Option<PathBuf>,
    /// 本机 GPU 队列状态文件 `GPU队列状态.json` 路径；`None` 表示不启用
    pub gpu_queue_path: Option<PathBuf>,
    /// 心跳状态最大有效时长（秒），超过即进入保守模式
    pub stale_after_s: f64,
    /// 允许使用的最大 CPU 线程上限；`None` 时自动取本机逻辑核数
    pub max_cpu_threads: Option<usize>,
    /// 未知配置字段透传保留
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for HostShareConfig {
    fn default() -> Self {
        Self {
            quota_path: None,
            gpu_lease_path: None,
            gpu_queue_path: None,
            stale_after_s: 4.0,
            max_cpu_threads: None,
            extra: Extra::new(),
        }
    }
}

impl HostShareConfig {
    /// 是否已启用任意一项主机礼让观测路径。
    pub fn is_enabled(&self) -> bool {
        self.quota_path.is_some() || self.gpu_lease_path.is_some() || self.gpu_queue_path.is_some()
    }
}

/// 当前时刻的本机算力礼让预算。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostBudget {
    /// 是否允许前台交互式 GPU 显影与渲染
    pub allow_gpu_interactive: bool,
    /// 是否允许后台批量 GPU 推理或导出
    pub allow_gpu_batch: bool,
    /// 建议后台 CPU 线程池并发线程数（至少 1）
    pub recommended_cpu_threads: usize,
    /// 是否允许启动新的重负载后台作业
    pub allow_new_heavy_job: bool,
    /// 建议后台任务进程优先级
    pub process_priority: ProcessPriority,
    /// 状态文件是否因过期或读取失败而回落保守模式
    pub stale: bool,
    /// 面向日志与诊断的中文判定说明
    pub reason: String,
}

#[derive(Debug, Deserialize)]
struct QuotaSnapshot {
    #[serde(rename = "有人", default)]
    someone_present: bool,
    #[serde(rename = "界面卡顿", default)]
    ui_jank: bool,
    #[serde(rename = "传感器正常", default = "default_true")]
    sensor_ok: bool,
    #[serde(rename = "后台CPU份额", default = "default_half")]
    bg_cpu_share: f64,
    #[serde(rename = "内存紧张", default)]
    mem_tight: bool,
    #[serde(rename = "可新起大作业", default = "default_true")]
    can_start_heavy: bool,
    #[serde(rename = "发布Unix")]
    published_unix: Option<f64>,
    #[serde(rename = "GPU租约")]
    gpu_lease: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct GpuLeaseSnapshot {
    #[serde(default)]
    phase: String,
    expires_unix: Option<f64>,
    released_unix: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct GpuQueueSnapshot {
    unix: Option<f64>,
    #[serde(default)]
    busy: bool,
    #[serde(default)]
    held: bool,
    #[serde(default)]
    dft_waiting: bool,
    #[serde(default, rename = "unsafe")]
    unsafe_reasons: Vec<Value>,
}

fn default_true() -> bool {
    true
}

fn default_half() -> f64 {
    0.5
}

fn now_unix_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Option<T> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn host_threads(cap: Option<usize>) -> usize {
    cap.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
    })
    .max(1)
}

fn conservative_budget(total_threads: usize, reason: impl Into<String>) -> HostBudget {
    HostBudget {
        allow_gpu_interactive: false,
        allow_gpu_batch: false,
        recommended_cpu_threads: (total_threads / 4).max(1),
        allow_new_heavy_job: false,
        process_priority: ProcessPriority::BelowNormal,
        stale: true,
        reason: reason.into(),
    }
}

/// 按当前系统时间读取主机调度状态并计算算力预算。
pub fn evaluate_budget(config: &HostShareConfig) -> HostBudget {
    evaluate_budget_at(config, now_unix_s())
}

/// 在指定 Unix 秒时间戳下评估主机算力预算（便于确定性测试与离线回放）。
pub fn evaluate_budget_at(config: &HostShareConfig, now_unix: f64) -> HostBudget {
    let total_threads = host_threads(config.max_cpu_threads);
    if !config.is_enabled() {
        return HostBudget {
            allow_gpu_interactive: true,
            allow_gpu_batch: true,
            recommended_cpu_threads: total_threads,
            allow_new_heavy_job: true,
            process_priority: ProcessPriority::Normal,
            stale: false,
            reason: "未配置礼让路径（默认关闭，全速放行）".into(),
        };
    }

    let stale_limit = config.stale_after_s.max(0.5);
    let mut someone_present = false;
    let mut ui_jank = false;
    let mut mem_tight = false;
    let mut can_start_heavy = true;
    let mut bg_cpu_share = 1.0_f64;
    let mut gpu_lease_active = false;
    let mut gpu_queue_busy = false;
    let mut gpu_queue_held = false;
    let mut notes: Vec<&'static str> = Vec::new();

    if let Some(path) = &config.quota_path {
        let Some(quota) = read_json::<QuotaSnapshot>(path) else {
            return conservative_budget(total_threads, "份额.json 不可读或解析失败，走保守模式");
        };
        let age = quota
            .published_unix
            .map(|t| (now_unix - t).abs())
            .unwrap_or(f64::INFINITY);
        if age > stale_limit {
            return conservative_budget(
                total_threads,
                format!("份额.json 过期 {age:.2}s（阈值 {stale_limit:.1}s），走保守模式"),
            );
        }
        if !quota.sensor_ok {
            return conservative_budget(total_threads, "份额.json 报告传感器异常，走保守模式");
        }
        someone_present = quota.someone_present;
        ui_jank = quota.ui_jank;
        mem_tight = quota.mem_tight;
        can_start_heavy = quota.can_start_heavy;
        bg_cpu_share = quota.bg_cpu_share.clamp(0.1, 1.0);
        if quota.gpu_lease.as_ref().is_some_and(|v| !v.is_null()) {
            gpu_lease_active = true;
            notes.push("份额.json显示GPU租约占用");
        }
    }

    if let Some(path) = &config.gpu_lease_path {
        let Some(lease) = read_json::<GpuLeaseSnapshot>(path) else {
            return conservative_budget(
                total_threads,
                "GPU租约状态.json 不可读或解析失败，走保守模式",
            );
        };
        let phase = lease.phase.to_ascii_lowercase();
        let released = matches!(phase.as_str(), "" | "released" | "expired" | "idle")
            || lease.released_unix.is_some();
        let unexpired = lease.expires_unix.is_none_or(|exp| exp > now_unix);
        if !released && unexpired {
            gpu_lease_active = true;
            notes.push("GPU独占租约生效");
        }
    }

    if let Some(path) = &config.gpu_queue_path {
        let Some(queue) = read_json::<GpuQueueSnapshot>(path) else {
            return conservative_budget(
                total_threads,
                "GPU队列状态.json 不可读或解析失败，走保守模式",
            );
        };
        let age = queue
            .unix
            .map(|t| (now_unix - t).abs())
            .unwrap_or(f64::INFINITY);
        if age > stale_limit {
            return conservative_budget(
                total_threads,
                format!("GPU队列状态.json 过期 {age:.2}s（阈值 {stale_limit:.1}s），走保守模式"),
            );
        }
        gpu_queue_held = queue.held;
        gpu_queue_busy =
            queue.busy || queue.held || queue.dft_waiting || !queue.unsafe_reasons.is_empty();
        if gpu_queue_busy {
            notes.push("GPU队列繁忙或有主线等待");
        }
    }

    let allow_gpu_interactive = !gpu_lease_active && !gpu_queue_held && !ui_jank;
    let allow_gpu_batch =
        !gpu_lease_active && !gpu_queue_busy && !mem_tight && can_start_heavy && !ui_jank;
    let allow_new_heavy_job = can_start_heavy && !mem_tight && !ui_jank;

    let mut threads = ((total_threads as f64) * bg_cpu_share).round() as usize;
    if ui_jank || mem_tight {
        threads /= 2;
    }
    let recommended_cpu_threads = threads.clamp(1, total_threads);

    let process_priority = if ui_jank || mem_tight {
        notes.push("界面卡顿或内存紧张");
        ProcessPriority::Idle
    } else if someone_present || bg_cpu_share < 0.75 {
        if someone_present {
            notes.push("检测到有人使用主机");
        }
        ProcessPriority::BelowNormal
    } else {
        ProcessPriority::Normal
    };

    let reason = if notes.is_empty() {
        "主机空闲且GPU无冲突，正常调度".into()
    } else {
        notes.join("；")
    };

    HostBudget {
        allow_gpu_interactive,
        allow_gpu_batch,
        recommended_cpu_threads,
        allow_new_heavy_job,
        process_priority,
        stale: false,
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("alba_hostshare_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn disabled_config_is_zero_intrusion() {
        let cfg = HostShareConfig {
            max_cpu_threads: Some(16),
            ..HostShareConfig::default()
        };
        assert!(!cfg.is_enabled());
        let budget = evaluate_budget_at(&cfg, 1_700_000_000.0);
        assert!(budget.allow_gpu_interactive);
        assert!(budget.allow_gpu_batch);
        assert_eq!(budget.recommended_cpu_threads, 16);
        assert!(budget.allow_new_heavy_job);
        assert_eq!(budget.process_priority, ProcessPriority::Normal);
        assert!(!budget.stale);
    }

    #[test]
    fn active_gpu_lease_blocks_gpu_and_respects_cpu_share() {
        let dir = temp_dir("lease");
        let quota_path = dir.join("份额.json");
        let lease_path = dir.join("GPU租约状态.json");
        let queue_path = dir.join("GPU队列状态.json");

        let now = 1_797_435_600.0;
        fs::write(
            &quota_path,
            format!(
                r#"{{"有人":true,"界面卡顿":false,"传感器正常":true,"后台CPU份额":0.5,"内存紧张":false,"可新起大作业":true,"发布Unix":{},"GPU租约":null}}"#,
                now - 1.0
            ),
        )
        .unwrap();
        fs::write(
            &lease_path,
            format!(
                r#"{{"phase":"active","expires_unix":{},"released_unix":null}}"#,
                now + 300.0
            ),
        )
        .unwrap();
        fs::write(
            &queue_path,
            format!(
                r#"{{"unix":{},"busy":false,"held":false,"dft_waiting":false,"unsafe":[]}}"#,
                now - 0.5
            ),
        )
        .unwrap();

        let cfg = HostShareConfig {
            quota_path: Some(quota_path),
            gpu_lease_path: Some(lease_path),
            gpu_queue_path: Some(queue_path),
            stale_after_s: 4.0,
            max_cpu_threads: Some(16),
            extra: Extra::new(),
        };
        let budget = evaluate_budget_at(&cfg, now);
        assert!(!budget.stale);
        assert!(!budget.allow_gpu_interactive);
        assert!(!budget.allow_gpu_batch);
        assert_eq!(budget.recommended_cpu_threads, 8);
        assert!(budget.allow_new_heavy_job);
        assert_eq!(budget.process_priority, ProcessPriority::BelowNormal);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_quota_over_4s_falls_back_to_conservative_mode() {
        let dir = temp_dir("stale");
        let quota_path = dir.join("份额.json");
        let now = 1_797_435_600.0;
        fs::write(
            &quota_path,
            format!(
                r#"{{"有人":false,"界面卡顿":false,"传感器正常":true,"后台CPU份额":1.0,"内存紧张":false,"可新起大作业":true,"发布Unix":{}}}"#,
                now - 6.5
            ),
        )
        .unwrap();

        let cfg = HostShareConfig {
            quota_path: Some(quota_path),
            stale_after_s: 4.0,
            max_cpu_threads: Some(20),
            ..HostShareConfig::default()
        };
        let budget = evaluate_budget_at(&cfg, now);
        assert!(budget.stale);
        assert!(!budget.allow_gpu_interactive);
        assert!(!budget.allow_gpu_batch);
        assert!(!budget.allow_new_heavy_job);
        assert_eq!(budget.recommended_cpu_threads, 5);
        assert_eq!(budget.process_priority, ProcessPriority::BelowNormal);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_real_local_host_quota_file_readonly() {
        let Ok(quota_env) = std::env::var("ALBA_HOST_QUOTA_PATH") else {
            return;
        };
        let quota_path = PathBuf::from(quota_env);
        if !quota_path.exists() {
            return;
        }
        let parent = quota_path.parent().unwrap_or_else(|| Path::new("."));
        let lease_path = parent.join("GPU租约状态.json");
        let queue_path = parent.join("GPU队列状态.json");

        // 严格只读验证真实文件结构与新鲜/过期两种状态
        let raw_text = fs::read_to_string(&quota_path).unwrap();
        let parsed: QuotaSnapshot = serde_json::from_str(&raw_text).unwrap();
        let published = parsed.published_unix.expect("真实份额.json应含发布Unix");
        assert!(parsed.bg_cpu_share > 0.0 && parsed.bg_cpu_share <= 1.0);

        let cfg = HostShareConfig {
            quota_path: Some(quota_path),
            gpu_lease_path: lease_path.exists().then_some(lease_path),
            gpu_queue_path: queue_path.exists().then_some(queue_path),
            stale_after_s: 4.0,
            max_cpu_threads: Some(24),
            extra: Extra::new(),
        };

        // 模拟在真实发布后 1 秒内评估（确保仅测试份额+租约，不因队列文件时间戳错位误报过期）
        let cfg_quota_lease = HostShareConfig {
            gpu_queue_path: None,
            ..cfg.clone()
        };
        let fresh_budget = evaluate_budget_at(&cfg_quota_lease, published + 1.0);
        assert!(!fresh_budget.stale);
        assert!(fresh_budget.recommended_cpu_threads >= 1);
        assert!(fresh_budget.recommended_cpu_threads <= 24);

        // 模拟过期 10 秒后评估，必然触发保守模式
        let stale_budget = evaluate_budget_at(&cfg_quota_lease, published + 10.0);
        assert!(stale_budget.stale);
        assert!(!stale_budget.allow_gpu_batch);
        assert!(!stale_budget.allow_new_heavy_job);

        // 实测实时时钟评估（无论当时主机管家是否刚更新，结构均合法不 panic）
        let live_budget = evaluate_budget(&cfg);
        assert!(live_budget.recommended_cpu_threads >= 1);
    }
}
