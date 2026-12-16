//! Win32 Job Object 短命子进程宿主管家库模块（供 Alba 主进程调用）。
//!
//! 核心保证：
//! 1. Windows 下始终附加 `CREATE_NO_WINDOW` 静默无弹窗启动；
//! 2. 绑定 Win32 Job Object（`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`），无论主进程正常结束、
//!    超时中止、Drop 句柄还是异常崩溃，Windows 内核都会立刻杀死整棵子进程树并 100% 物理回收 VRAM；
//! 3. 支持单次批推理（`run_once`，用完即退）与带空闲超时（`idle_timeout_ms`）的短命 JSON-Lines 会话。

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::error::{WorkerError, WorkerResult};
use crate::protocol::{DevicePreference, WorkerPayload, WorkerRequest, WorkerResponse};

/// 宿主管家启动配置。
#[derive(Debug, Clone)]
pub struct WorkerLaunchConfig {
    /// `alba-onnx-worker.exe` 可执行文件路径。
    pub worker_exe: PathBuf,
    /// 可选 `onnxruntime.dll` 显式路径（透传至子进程 `ORT_DYLIB_PATH`）。
    pub ort_dylib_path: Option<PathBuf>,
    /// 执行设备偏好（`Auto` 支持 GPU 不可用时自动降级 CPU）。
    pub device: DevicePreference,
    /// 单次请求超时阈值（毫秒，超时后强制终止子进程并归还显存）。
    pub request_timeout_ms: u64,
    /// 子进程侧空闲自动退出超时（毫秒，默认 15,000 ms）。
    pub idle_timeout_ms: u64,
}

impl WorkerLaunchConfig {
    /// 以指定可执行文件路径构造默认配置。
    pub fn new(worker_exe: impl Into<PathBuf>) -> Self {
        Self {
            worker_exe: worker_exe.into(),
            ort_dylib_path: None,
            device: DevicePreference::Auto,
            request_timeout_ms: 30_000,
            idle_timeout_ms: 15_000,
        }
    }
}

#[cfg(windows)]
mod win_job {
    use std::mem::size_of;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;
    use std::ptr;

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, STILL_ACTIVE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    use crate::error::{WorkerError, WorkerResult};

    /// RAII Win32 Job Object 句柄：Drop 时关闭句柄，触发 `KILL_ON_JOB_CLOSE` 瞬间清场。
    pub struct JobObjectGuard {
        handle: HANDLE,
    }

    // SAFETY: Win32 HANDLE 为内核对象引用，不绑定特定线程，仅在 Drop 中调用 CloseHandle 一次。
    unsafe impl Send for JobObjectGuard {}

    impl JobObjectGuard {
        /// 创建配置了 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` 的匿名 Job Object 并绑定子进程。
        pub fn attach_child(child: &Child) -> WorkerResult<Self> {
            // SAFETY: CreateJobObjectW 传入空安全属性与空名称，创建有效匿名内核 Job 对象或返回空句柄。
            let handle = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
            if handle.is_null() {
                return Err(WorkerError::Launcher(format!(
                    "CreateJobObjectW 失败: {}",
                    std::io::Error::last_os_error()
                )));
            }

            let guard = Self { handle };

            // SAFETY: JOBOBJECT_EXTENDED_LIMIT_INFORMATION 为纯 POD C 结构体，全零初始化合法。
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

            // SAFETY: handle 为刚创建的有效 Job 句柄，info 尺寸与指针严格对应 JobObjectExtendedLimitInformation。
            let ok = unsafe {
                SetInformationJobObject(
                    guard.handle,
                    JobObjectExtendedLimitInformation,
                    (&raw const info).cast(),
                    size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
            };
            if ok == 0 {
                return Err(WorkerError::Launcher(format!(
                    "SetInformationJobObject(KILL_ON_JOB_CLOSE) 失败: {}",
                    std::io::Error::last_os_error()
                )));
            }

            let proc_handle = child.as_raw_handle() as HANDLE;
            // SAFETY: guard.handle 为有效 Job 句柄，proc_handle 为活子进程句柄。
            let assigned = unsafe { AssignProcessToJobObject(guard.handle, proc_handle) };
            if assigned == 0 {
                return Err(WorkerError::Launcher(format!(
                    "AssignProcessToJobObject 失败: {}",
                    std::io::Error::last_os_error()
                )));
            }

            Ok(guard)
        }
    }

    impl Drop for JobObjectGuard {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: 仅在此处关闭一次我们独占持有的有效内核句柄，触发 KILL_ON_JOB_CLOSE。
                unsafe {
                    CloseHandle(self.handle);
                }
                self.handle = ptr::null_mut();
            }
        }
    }

    /// 检查指定操作系统 PID 是否仍处于存活状态（供超时/清理单测精确验证无残留进程）。
    pub fn is_process_alive(pid: u32) -> bool {
        // SAFETY: OpenProcess 仅请求只读有限查询权限，查询完毕立即关闭句柄。
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return false;
        }
        let mut exit_code: u32 = 0;
        // SAFETY: handle 有效且 exit_code 为有效可写 u32 指针。
        let ok = unsafe { GetExitCodeProcess(handle, &raw mut exit_code) };
        // SAFETY: 立刻释放刚才打开的进程查询句柄。
        unsafe {
            CloseHandle(handle);
        }
        ok != 0 && exit_code == STILL_ACTIVE as u32
    }
}

#[cfg(not(windows))]
mod win_job {
    use std::process::Child;

    use crate::error::WorkerResult;

    pub struct JobObjectGuard;

    impl JobObjectGuard {
        pub fn attach_child(_child: &Child) -> WorkerResult<Self> {
            Ok(Self)
        }
    }

    pub fn is_process_alive(_pid: u32) -> bool {
        false
    }
}

/// 检查指定 PID 在操作系统中是否仍存活（Windows 下直接查询内核进程退出码）。
pub fn is_process_alive(pid: u32) -> bool {
    win_job::is_process_alive(pid)
}

/// 面向 Alba 主进程的短命子进程启动器。
#[derive(Debug, Clone)]
pub struct WorkerLauncher {
    config: WorkerLaunchConfig,
}

impl WorkerLauncher {
    /// 创建宿主管家实例。
    pub fn new(config: WorkerLaunchConfig) -> Self {
        Self { config }
    }

    /// 拉起一个受 Win32 Job Object 托管的短命 JSON-Lines 会话。
    pub fn spawn_session(&self) -> WorkerResult<WorkerSession> {
        WorkerSession::spawn(&self.config)
    }

    /// 按需拉起子进程执行单次请求，完成后立刻退出并回收子进程及全部 VRAM。
    pub fn run_once(&self, request: &WorkerRequest) -> WorkerResult<WorkerPayload> {
        let mut session = self.spawn_session()?;
        let result = session.send(request);
        let _ = session.shutdown();
        result
    }
}

/// 受 Win32 Job Object 托管的活动短命子进程会话。
///
/// 离开作用域（`Drop`）时自动关闭 Job Object 句柄并收割子进程，确保零孤儿进程、零常驻 VRAM。
pub struct WorkerSession {
    child: Child,
    pid: u32,
    stdin: Option<ChildStdin>,
    rx: Receiver<std::io::Result<Option<String>>>,
    reader_thread: Option<JoinHandle<()>>,
    job_guard: Option<win_job::JobObjectGuard>,
    request_timeout: Duration,
}

impl WorkerSession {
    /// 启动受托管子进程。
    pub fn spawn(config: &WorkerLaunchConfig) -> WorkerResult<Self> {
        let mut cmd = Command::new(&config.worker_exe);
        cmd.arg("serve-jsonl")
            .arg("--idle-timeout-ms")
            .arg(config.idle_timeout_ms.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if let Some(dylib) = &config.ort_dylib_path {
            cmd.env("ORT_DYLIB_PATH", dylib);
        }
        cmd.env(
            "ALBA_ONNX_DEVICE",
            match config.device {
                DevicePreference::Auto => "auto",
                DevicePreference::Cuda => "cuda",
                DevicePreference::DirectMl => "direct_ml",
                DevicePreference::Cpu => "cpu",
            },
        );

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd.spawn().map_err(|e| {
            WorkerError::Launcher(format!(
                "无法启动子进程 `{}`: {e}",
                config.worker_exe.display()
            ))
        })?;
        let pid = child.id();

        let job_guard = match win_job::JobObjectGuard::attach_child(&child) {
            Ok(g) => Some(g),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
        };

        let stdin = child.stdin.take();
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| WorkerError::Launcher("无法获取子进程 stdout 管道".to_string()))?;

        let (tx, rx) = mpsc::channel();
        let reader_thread = thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        let _ = tx.send(Ok(None));
                        break;
                    }
                    Ok(_) => {
                        if tx.send(Ok(Some(line))).is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(Err(err));
                        break;
                    }
                }
            }
        });

        Ok(Self {
            child,
            pid,
            stdin,
            rx,
            reader_thread: Some(reader_thread),
            job_guard,
            request_timeout: Duration::from_millis(config.request_timeout_ms.max(50)),
        })
    }

    /// 返回托管子进程的操作系统 PID。
    pub fn pid(&self) -> u32 {
        self.pid
    }

    /// 向子进程发送一条 JSON-Lines 请求并等待结构化响应（严格受超时保护）。
    pub fn send(&mut self, request: &WorkerRequest) -> WorkerResult<WorkerPayload> {
        let mut encoded = serde_json::to_string(request)
            .map_err(|e| WorkerError::Protocol(format!("序列化请求失败: {e}")))?;
        encoded.push('\n');

        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| WorkerError::Launcher("子进程 stdin 已关闭".to_string()))?;
        stdin.write_all(encoded.as_bytes())?;
        stdin.flush()?;

        match self.rx.recv_timeout(self.request_timeout) {
            Ok(Ok(Some(line))) => {
                let resp: WorkerResponse = serde_json::from_str(line.trim()).map_err(|e| {
                    WorkerError::Protocol(format!("解析子进程响应失败: {e}；原始行: `{line}`"))
                })?;
                match resp {
                    WorkerResponse::Ok { payload } => Ok(payload),
                    WorkerResponse::Err { code, message } => {
                        Err(WorkerError::OrtRuntime(format!("[{code}] {message}")))
                    }
                }
            }
            Ok(Ok(None)) => {
                self.force_terminate();
                Err(WorkerError::Launcher(
                    "子进程在返回响应前意外退出（stdout EOF）".to_string(),
                ))
            }
            Ok(Err(io_err)) => {
                self.force_terminate();
                Err(WorkerError::Io(io_err))
            }
            Err(RecvTimeoutError::Timeout) => {
                let timeout_ms = self.request_timeout.as_millis() as u64;
                self.force_terminate();
                Err(WorkerError::Timeout { timeout_ms })
            }
            Err(RecvTimeoutError::Disconnected) => {
                self.force_terminate();
                Err(WorkerError::Launcher("子进程读取通道已断开".to_string()))
            }
        }
    }

    /// 优雅通知子进程退出并确认完全收割（超时则立刻通过 Job Object 强杀）。
    pub fn shutdown(mut self) -> WorkerResult<()> {
        if let Some(mut stdin) = self.stdin.take() {
            if let Ok(mut line) = serde_json::to_string(&WorkerRequest::Shutdown) {
                line.push('\n');
                let _ = stdin.write_all(line.as_bytes());
                let _ = stdin.flush();
            }
            drop(stdin);
        }
        let _ = self.rx.recv_timeout(Duration::from_millis(500));
        self.force_terminate();
        Ok(())
    }

    /// 立即释放 Job Object 句柄并强杀收割子进程，确保零残留。
    fn force_terminate(&mut self) {
        self.stdin.take();
        // 先关闭 Job Object 触发 OS 级 KILL_ON_JOB_CLOSE，再兜底 kill/wait
        self.job_guard.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(handle) = self.reader_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for WorkerSession {
    fn drop(&mut self) {
        self.force_terminate();
    }
}
