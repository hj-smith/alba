//! 本地执行器订阅桥（借鉴 Praxis `src/agent/claude-code`、`antigravity`）。
//!
//! 直接拉起本机已登录的 `claude` / `codex` / `agy` / `pi` CLI，复用用户现有订阅额度：
//! - 探测：PATH + 常见安装目录里找二进制，可选跑一次 `--version`（纯只读，不推理）；
//! - 拉起：Windows 上 `CREATE_NO_WINDOW` 静默无弹窗，超时 / 取消时整棵进程树一起结束；
//! - 输入：提示词走 stdin（不受命令行长度限制），图像落成文件交给 CLI（`--add-dir` / `-i` / `@文件`），
//!   Alba MCP 连接信息写成 CLI 认识的配置，结构化输出用 CLI 原生的 JSON Schema 开关；
//! - 输出：解析各 CLI 的 JSON / JSONL 事件流，回流成标准 [`LlmResponse`]（正文、思考、用量、实际模型、会话 ID）。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio_util::sync::CancellationToken;

use super::http::{Parsed, json_schema_instruction};
mod codex;
use crate::config::{ExecutorKind, ModelSlot, ProviderSource, ThinkingLevel};
use crate::error::{LlmError, Result, clip};
use crate::provider::LlmProvider;
use crate::types::{
    ContentPart, EventSink, ImageData, ImageInput, LlmEvent, LlmRequest, LlmResponse, ModelInfo,
    Role, TokenUsage, ToolCall, sniff_mime,
};
pub use codex::{
    CodexImageGenRequest, CodexImageGenResponse, model_supports_image_generation,
    resolve_codex_image_model,
};

/// Windows `CREATE_NO_WINDOW`：子进程不弹黑框。
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

// ───────────────────────────── 探测 ─────────────────────────────

/// 一个执行器的探测结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutorProbe {
    pub kind: ExecutorKind,
    pub binary: Option<PathBuf>,
    pub version: Option<String>,
}

impl ExecutorProbe {
    pub fn available(&self) -> bool {
        self.binary.is_some()
    }
}

fn command_name(kind: &ExecutorKind) -> &str {
    match kind {
        ExecutorKind::ClaudeCodeCli => "claude",
        ExecutorKind::CodexCli => "codex",
        ExecutorKind::AntigravityCli => "agy",
        ExecutorKind::PiCli => "pi",
        ExecutorKind::CustomCommand(name) => name,
    }
}

fn search_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|path| std::env::split_paths(&path).collect())
        .unwrap_or_default();
    let home =
        std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
    if let Some(home) = &home {
        dirs.push(home.join(".local").join("bin"));
        dirs.push(home.join(".claude").join("local"));
        dirs.push(home.join(".npm-global").join("bin"));
    }
    if cfg!(windows) {
        if let Some(appdata) = std::env::var_os("APPDATA").map(PathBuf::from) {
            dirs.push(appdata.join("npm"));
        }
        if let Some(local) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
            dirs.push(local.join("agy").join("bin"));
            dirs.push(
                local
                    .join("Programs")
                    .join("OpenAI")
                    .join("Codex")
                    .join("bin"),
            );
        }
    } else {
        dirs.push(PathBuf::from("/opt/homebrew/bin"));
        dirs.push(PathBuf::from("/usr/local/bin"));
    }
    dirs
}

/// 在 PATH 与常见安装目录里找执行器（Windows 上 `.exe` 优先于 `.cmd` / `.bat`）。只看文件是否存在。
pub fn find_executor_binary(kind: &ExecutorKind) -> Option<PathBuf> {
    find_binary(command_name(kind))
}

fn find_binary(name: &str) -> Option<PathBuf> {
    let direct = Path::new(name);
    if direct.is_absolute() && direct.is_file() {
        return Some(direct.to_path_buf());
    }
    let candidates: Vec<String> = if cfg!(windows) {
        ["exe", "cmd", "bat"]
            .iter()
            .map(|ext| format!("{name}.{ext}"))
            .collect()
    } else {
        vec![name.to_owned()]
    };
    let dirs = search_dirs();
    candidates
        .iter()
        .flat_map(|file| dirs.iter().map(move |dir| dir.join(file)))
        .find(|path| path.is_file())
}

/// 探测本机四个执行器。`probe_versions` 为真时各跑一次 `--version`（只读，15 秒上限，不弹窗）。
pub async fn detect_executors(probe_versions: bool) -> Vec<ExecutorProbe> {
    let kinds = [
        ExecutorKind::ClaudeCodeCli,
        ExecutorKind::CodexCli,
        ExecutorKind::AntigravityCli,
        ExecutorKind::PiCli,
    ];
    let mut probes = Vec::new();
    for kind in kinds {
        let binary = find_executor_binary(&kind);
        let version = match (&binary, probe_versions) {
            (Some(binary), true) => read_version(binary).await,
            _ => None,
        };
        probes.push(ExecutorProbe {
            kind,
            binary,
            version,
        });
    }
    probes
}

async fn read_version(binary: &Path) -> Option<String> {
    let mut command = quiet_command(binary);
    command
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let output = tokio::time::timeout(Duration::from_secs(15), command.output())
        .await
        .ok()?
        .ok()?;
    let text = if output.stdout.is_empty() {
        output.stderr
    } else {
        output.stdout
    };
    String::from_utf8_lossy(&text)
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_owned)
}

// ───────────────────────────── 拉起与收尾 ─────────────────────────────

fn quiet_command(program: &Path) -> Command {
    let mut command = Command::new(program);
    command.kill_on_drop(true);
    #[cfg(windows)]
    command.creation_flags(CREATE_NO_WINDOW);
    command
}

/// 结束整棵进程树（`.cmd` 壳 → node → 真正的 CLI，只杀壳会留下孤儿进程）。
async fn kill_tree(child: &mut Child) {
    #[cfg(windows)]
    if let Some(pid) = child.id() {
        let mut taskkill = quiet_command(Path::new("taskkill"));
        taskkill
            .args(["/T", "/F", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let _ = taskkill.status().await;
    }
    let _ = child.kill().await;
    // 等它真正退出，否则任务目录还被当作工作目录占着、删不掉
    let _ = child.wait().await;
}

struct RunOutput {
    lines: Vec<String>,
    stderr: String,
    code: Option<i32>,
}

// ───────────────────────────── MCP ─────────────────────────────

/// 交给执行器的 Alba MCP 服务器连接信息（`alba-mcp` 暴露的活窗操控面）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpConnection {
    /// 服务器名（工具名前缀，如 `mcp__alba__render_preview`）
    pub name: String,
    #[serde(flatten)]
    pub transport: McpTransport,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "transport", rename_all = "snake_case")]
pub enum McpTransport {
    /// Streamable HTTP
    Http {
        url: String,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        headers: BTreeMap<String, String>,
    },
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        env: BTreeMap<String, String>,
    },
}

impl McpConnection {
    pub fn http(name: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            transport: McpTransport::Http {
                url: url.into(),
                headers: BTreeMap::new(),
            },
        }
    }

    /// Claude Code `--mcp-config` 文件内容。
    fn claude_config(&self) -> Value {
        let server = match &self.transport {
            McpTransport::Http { url, headers } => {
                json!({"type": "http", "url": url, "headers": headers})
            }
            McpTransport::Stdio { command, args, env } => {
                json!({"type": "stdio", "command": command, "args": args, "env": env})
            }
        };
        json!({"mcpServers": {self.name.clone(): server}})
    }

    /// Codex `-c mcp_servers.<name>.…=…` 覆盖项（值写成 TOML 字面量）。
    fn codex_overrides(&self) -> Vec<String> {
        let prefix = format!("mcp_servers.{}", self.name);
        let toml = |value: &Value| value.to_string();
        match &self.transport {
            McpTransport::Http { url, headers } => {
                let mut out = vec![format!("{prefix}.url={}", toml(&json!(url)))];
                if !headers.is_empty() {
                    let pairs: Vec<String> = headers
                        .iter()
                        .map(|(k, v)| format!("{}={}", toml(&json!(k)), toml(&json!(v))))
                        .collect();
                    out.push(format!("{prefix}.http_headers={{{}}}", pairs.join(",")));
                }
                out
            }
            McpTransport::Stdio { command, args, env } => {
                let mut out = vec![
                    format!("{prefix}.command={}", toml(&json!(command))),
                    format!("{prefix}.args={}", toml(&json!(args))),
                ];
                if !env.is_empty() {
                    let pairs: Vec<String> = env
                        .iter()
                        .map(|(k, v)| format!("{}={}", toml(&json!(k)), toml(&json!(v))))
                        .collect();
                    out.push(format!("{prefix}.env={{{}}}", pairs.join(",")));
                }
                out
            }
        }
    }
}

// ───────────────────────────── 驱动 ─────────────────────────────

static TASK_COUNTER: AtomicU64 = AtomicU64::new(0);

/// 本地执行器驱动。
pub struct ExecutorProvider {
    kind: ExecutorKind,
    name: String,
    program: PathBuf,
    extra_args: Vec<String>,
    timeout: Duration,
    workdir_root: PathBuf,
    mcp: Option<McpConnection>,
    keep_workdir: bool,
}

impl ExecutorProvider {
    /// `program` 留空自动探测。
    pub fn new(kind: ExecutorKind, program: Option<PathBuf>) -> Result<Self> {
        let program = match program {
            Some(program) if program.is_absolute() => program,
            Some(program) => find_binary(&program.to_string_lossy())
                .ok_or_else(|| LlmError::ExecutorNotFound(program.display().to_string()))?,
            None => find_executor_binary(&kind)
                .ok_or_else(|| LlmError::ExecutorNotFound(command_name(&kind).to_owned()))?,
        };
        let name = ProviderSource::LocalExecutor {
            executor: kind.clone(),
            program: None,
            args: Vec::new(),
        }
        .display_name();
        Ok(Self {
            kind,
            name,
            program,
            extra_args: Vec::new(),
            timeout: Duration::from_secs(1_800),
            workdir_root: std::env::temp_dir().join("alba-llm"),
            mcp: None,
            keep_workdir: false,
        })
    }

    pub fn from_slot(slot: &ModelSlot) -> Result<Self> {
        let ProviderSource::LocalExecutor {
            executor,
            program,
            args,
        } = &slot.source
        else {
            return Err(LlmError::Config("执行器驱动只接本地执行器插槽".into()));
        };
        let mut provider = Self::new(executor.clone(), program.clone())?;
        provider.extra_args = args.clone();
        if let Some(secs) = slot.timeout_secs {
            provider.timeout = Duration::from_secs(secs);
        }
        if let Some(mcp) = slot
            .extra
            .get("mcp")
            .and_then(|v| serde_json::from_value::<McpConnection>(v.clone()).ok())
        {
            provider.mcp = Some(mcp);
        }
        Ok(provider)
    }

    pub fn with_mcp(mut self, mcp: McpConnection) -> Self {
        self.mcp = Some(mcp);
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_args(mut self, args: Vec<String>) -> Self {
        self.extra_args = args;
        self
    }

    /// 任务临时目录的上级（默认系统临时目录下的 `alba-llm`）。
    pub fn with_workdir_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.workdir_root = root.into();
        self
    }

    /// 跑完保留任务目录（排查用）。
    pub fn keep_workdir(mut self, keep: bool) -> Self {
        self.keep_workdir = keep;
        self
    }

    pub fn program(&self) -> &Path {
        &self.program
    }

    pub fn kind(&self) -> &ExecutorKind {
        &self.kind
    }

    async fn run(
        &self,
        args: &[String],
        stdin_text: &str,
        cwd: &Path,
        sink: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> Result<RunOutput> {
        let mut command = quiet_command(&self.program);
        command
            .args(args)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if self.kind == ExecutorKind::ClaudeCodeCli {
            // 嵌套在 Claude Code 里拉起时清掉会话变量；去掉 API 密钥，确保走订阅额度
            for (key, _) in std::env::vars_os() {
                let key_text = key.to_string_lossy();
                if key_text.starts_with("CLAUDE_CODE_")
                    || key_text == "CLAUDECODE"
                    || key_text == "ANTHROPIC_API_KEY"
                {
                    command.env_remove(&key);
                }
            }
        }
        let mut child = command.spawn().map_err(|err| LlmError::Executor {
            executor: self.name.clone(),
            code: None,
            message: format!("启动 {} 失败：{err}", self.program.display()),
        })?;

        let mut stdin = child.stdin.take().expect("stdin piped");
        let input = stdin_text.to_owned();
        let writer = tokio::spawn(async move {
            let _ = stdin.write_all(input.as_bytes()).await;
            let _ = stdin.shutdown().await;
        });
        let mut stderr_pipe = child.stderr.take().expect("stderr piped");
        let stderr_task = tokio::spawn(async move {
            let mut buffer = Vec::new();
            let _ = stderr_pipe.read_to_end(&mut buffer).await;
            String::from_utf8_lossy(&buffer).into_owned()
        });
        // 按字节读行再宽松解码：Windows 上有的程序按本地代码页（GBK）输出，不能要求一定是 UTF-8
        let mut stdout = BufReader::new(child.stdout.take().expect("stdout piped"));
        let kind = self.kind.clone();
        let reading = async {
            let mut lines = Vec::new();
            let mut raw = Vec::new();
            loop {
                raw.clear();
                if stdout.read_until(b'\n', &mut raw).await? == 0 {
                    break;
                }
                let line = String::from_utf8_lossy(&raw)
                    .trim_end_matches(['\r', '\n'])
                    .to_owned();
                if let Some(sink) = sink {
                    stream_line(&kind, &line, sink);
                }
                lines.push(line);
            }
            Ok::<_, std::io::Error>(lines)
        };

        enum Outcome {
            Done(std::io::Result<Vec<String>>),
            Timeout,
            Cancelled,
        }
        let outcome = tokio::select! {
            lines = reading => Outcome::Done(lines),
            _ = tokio::time::sleep(self.timeout) => Outcome::Timeout,
            _ = cancel.cancelled() => Outcome::Cancelled,
        };
        let lines = match outcome {
            Outcome::Done(Ok(lines)) => lines,
            Outcome::Done(Err(err)) => {
                kill_tree(&mut child).await;
                writer.abort();
                return Err(err.into());
            }
            Outcome::Timeout => {
                kill_tree(&mut child).await;
                writer.abort();
                return Err(LlmError::Timeout(self.timeout.as_secs()));
            }
            Outcome::Cancelled => {
                kill_tree(&mut child).await;
                writer.abort();
                return Err(LlmError::Cancelled);
            }
        };
        let status = match tokio::time::timeout(Duration::from_secs(30), child.wait()).await {
            Ok(status) => Some(status?),
            Err(_) => {
                kill_tree(&mut child).await;
                None
            }
        };
        let _ = writer.await;
        let stderr = stderr_task.await.unwrap_or_default();
        Ok(RunOutput {
            lines,
            stderr,
            code: status.and_then(|s| s.code()),
        })
    }

    fn effort(&self, level: ThinkingLevel) -> &'static str {
        match (&self.kind, level) {
            (ExecutorKind::ClaudeCodeCli | ExecutorKind::CodexCli, ThinkingLevel::Off) => "low",
            (ExecutorKind::AntigravityCli, ThinkingLevel::Off) => "none",
            (_, level) => level.as_str(),
        }
    }

    /// 生成命令行参数（不含提示词，提示词走 stdin）。
    fn build_args(
        &self,
        request: &LlmRequest,
        task: &TaskFiles,
        stream: bool,
    ) -> Result<Vec<String>> {
        let mut args: Vec<String> = Vec::new();
        let push = |args: &mut Vec<String>, items: &[&str]| {
            args.extend(items.iter().map(|s| (*s).to_owned()))
        };
        let model = request.model.trim();
        match &self.kind {
            ExecutorKind::ClaudeCodeCli => {
                push(&mut args, &["-p", "--output-format"]);
                if stream {
                    push(
                        &mut args,
                        &["stream-json", "--verbose", "--include-partial-messages"],
                    );
                } else {
                    push(&mut args, &["json"]);
                }
                if !model.is_empty() {
                    push(&mut args, &["--model", model]);
                }
                push(
                    &mut args,
                    &[
                        "--effort",
                        self.effort(request.thinking),
                        "--no-session-persistence",
                    ],
                );
                let mut allowed: Vec<String> = Vec::new();
                if !task.image_dirs.is_empty() {
                    args.push("--add-dir".into());
                    args.extend(task.image_dirs.iter().map(|d| d.display().to_string()));
                    allowed.push("Read".into());
                }
                if let Some(mcp) = &self.mcp {
                    let file = task.dir.join("mcp.json");
                    std::fs::write(&file, serde_json::to_vec_pretty(&mcp.claude_config())?)?;
                    args.extend([
                        "--mcp-config".into(),
                        file.display().to_string(),
                        "--strict-mcp-config".into(),
                    ]);
                    allowed.push(format!("mcp__{}", mcp.name));
                }
                if !allowed.is_empty() {
                    args.push("--allowedTools".into());
                    args.extend(allowed);
                }
                if let Some(schema) = &request.json_schema {
                    args.extend(["--json-schema".into(), schema.to_string()]);
                }
            }
            ExecutorKind::CodexCli => {
                args = self.codex_args(request, task, false);
                if let Some(mcp) = &self.mcp {
                    for item in mcp.codex_overrides() {
                        args.extend(["-c".into(), item]);
                    }
                }
                if let Some(schema) = &request.json_schema {
                    let file = task.dir.join("output-schema.json");
                    std::fs::write(&file, serde_json::to_vec_pretty(schema)?)?;
                    args.extend(["--output-schema".into(), file.display().to_string()]);
                }
            }
            ExecutorKind::AntigravityCli => {
                // agy 的 print 模式从参数收提示词（stdin 要走它的 NDJSON 协议），提示词放在 -p 之后
                push(
                    &mut args,
                    &["--output-format", "stream-json", "--disable-slash-commands"],
                );
                if !model.is_empty() {
                    push(&mut args, &["--model", model]);
                }
                let has_effort_suffix = ["-low", "-medium", "-high", "-xhigh"]
                    .iter()
                    .any(|s| model.ends_with(s));
                if !has_effort_suffix {
                    push(&mut args, &["--effort", self.effort(request.thinking)]);
                }
                args.extend([
                    "--print-timeout".into(),
                    format!("{}s", self.timeout.as_secs()),
                ]);
                for dir in &task.image_dirs {
                    args.extend(["--add-dir".into(), dir.display().to_string()]);
                }
                if let Some(schema) = &request.json_schema {
                    args.extend(["--json-schema".into(), schema.to_string()]);
                }
            }
            ExecutorKind::PiCli => {
                push(&mut args, &["-p", "--mode", "json", "--no-session"]);
                if !model.is_empty() {
                    push(&mut args, &["--model", model]);
                }
                push(&mut args, &["--thinking", self.effort(request.thinking)]);
            }
            ExecutorKind::CustomCommand(_) => {}
        }
        if let ExecutorKind::CustomCommand(_) = self.kind {
            args.extend(self.extra_args.iter().map(|arg| {
                arg.replace("{model}", model)
                    .replace("{workdir}", &task.dir.display().to_string())
                    .replace("{prompt_file}", &task.prompt_file.display().to_string())
            }));
        } else {
            args.extend(self.extra_args.iter().cloned());
        }
        match &self.kind {
            ExecutorKind::AntigravityCli => args.extend(["-p".into(), task.prompt.clone()]),
            ExecutorKind::PiCli => args.extend(
                task.images
                    .iter()
                    .map(|image| format!("@{}", image.display())),
            ),
            ExecutorKind::CodexCli => args.push("-".into()),
            _ => {}
        }
        Ok(args)
    }
}

/// 一次任务落在磁盘上的文件。
struct TaskFiles {
    dir: PathBuf,
    prompt: String,
    prompt_file: PathBuf,
    images: Vec<PathBuf>,
    image_dirs: Vec<PathBuf>,
    keep: bool,
}

impl Drop for TaskFiles {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

struct DirCleanupGuard {
    dir: PathBuf,
    armed: bool,
}

impl Drop for DirCleanupGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

impl ExecutorProvider {
    async fn prepare(&self, request: &LlmRequest) -> Result<TaskFiles> {
        let index = TASK_COUNTER.fetch_add(1, Ordering::Relaxed);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let root = std::path::absolute(&self.workdir_root)?;
        tokio::fs::create_dir_all(&root).await?;
        let dir = root.join(format!("task-{}-{stamp}-{index}", std::process::id()));
        tokio::fs::create_dir(&dir).await?;
        let mut cleanup = DirCleanupGuard {
            dir: dir.clone(),
            armed: !self.keep_workdir,
        };

        // 收集所有图像：路径图直接用原路径，base64 图写成文件
        let mut images: Vec<PathBuf> = Vec::new();
        let write_image = |image: &ImageInput, images: &mut Vec<PathBuf>| -> Result<PathBuf> {
            let path = match &image.base64_or_path {
                ImageData::Path(path) => path.clone(),
                ImageData::Base64(data) => {
                    let bytes = base64::engine::general_purpose::STANDARD
                        .decode(data)
                        .map_err(|err| LlmError::Decode {
                            provider: "image".into(),
                            message: err.to_string(),
                        })?;
                    let mime = if image.mime_type.is_empty() {
                        sniff_mime(&bytes, None)
                    } else {
                        image.mime_type.clone()
                    };
                    let ext = mime
                        .rsplit('/')
                        .next()
                        .unwrap_or("jpg")
                        .replace("jpeg", "jpg");
                    let path = dir.join(format!("image_{:02}.{ext}", images.len() + 1));
                    std::fs::write(&path, bytes)?;
                    path
                }
            };
            images.push(path.clone());
            Ok(path)
        };

        let wants_images = request.allow_images;
        let mut transcript = String::new();
        let multi_turn = request.messages.len() > 1;
        for message in &request.messages {
            if multi_turn {
                transcript.push_str(if message.role == Role::User {
                    "\n### 用户\n"
                } else {
                    "\n### 助手\n"
                });
            }
            for part in &message.content {
                match part {
                    ContentPart::Text { text } => {
                        transcript.push_str(text);
                        transcript.push('\n');
                    }
                    ContentPart::Image(image) if wants_images => {
                        let path = write_image(image, &mut images)?;
                        transcript.push_str(&format!(
                            "[图像 {}：{}]\n",
                            images.len(),
                            path.display()
                        ));
                    }
                    ContentPart::Image(image) => {
                        transcript.push_str(&image.describe());
                        transcript.push('\n');
                    }
                    ContentPart::ToolCall(ToolCall {
                        name, arguments, ..
                    }) => {
                        transcript.push_str(&format!("[调用工具 {name}：{arguments}]\n"));
                    }
                    ContentPart::ToolResult(result) => {
                        transcript.push_str(&format!(
                            "[工具 {} 的结果{}]\n{}\n",
                            result.name,
                            if result.is_error { "（报错）" } else { "" },
                            result.text()
                        ));
                        for image in result.images() {
                            if wants_images {
                                let path = write_image(image, &mut images)?;
                                transcript.push_str(&format!(
                                    "[图像 {}：{}]\n",
                                    images.len(),
                                    path.display()
                                ));
                            }
                        }
                    }
                    ContentPart::Thinking { .. } | ContentPart::RedactedThinking { .. } => {}
                }
            }
        }

        let mut prompt = String::new();
        if let Some(system) = request.system.as_deref().filter(|s| !s.is_empty()) {
            prompt.push_str("## 任务要求\n");
            prompt.push_str(system);
            prompt.push_str("\n\n");
        }
        prompt.push_str(transcript.trim());
        if !images.is_empty() {
            let how = match self.kind {
                ExecutorKind::CodexCli | ExecutorKind::PiCli => "这些图像已按顺序随消息附上",
                _ => "请用读取文件的工具逐张查看这些图像",
            };
            prompt.push_str(&format!("\n\n## 图像（共 {} 张，{how}）\n", images.len()));
            for (i, path) in images.iter().enumerate() {
                prompt.push_str(&format!("{}. {}\n", i + 1, path.display()));
            }
        }
        let native_schema = matches!(
            self.kind,
            ExecutorKind::ClaudeCodeCli | ExecutorKind::CodexCli | ExecutorKind::AntigravityCli
        );
        if let (Some(schema), false) = (&request.json_schema, native_schema) {
            prompt.push_str("\n\n");
            prompt.push_str(&json_schema_instruction(schema));
        }
        let prompt_file = dir.join("prompt.md");
        tokio::fs::write(&prompt_file, &prompt).await?;

        let mut image_dirs: Vec<PathBuf> = images
            .iter()
            .filter_map(|p| p.parent().map(Path::to_path_buf))
            .collect();
        image_dirs.sort();
        image_dirs.dedup();
        cleanup.armed = false;
        Ok(TaskFiles {
            dir,
            prompt,
            prompt_file,
            images,
            image_dirs,
            keep: self.keep_workdir,
        })
    }
}

#[async_trait]
impl LlmProvider for ExecutorProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(
        &self,
        request: &LlmRequest,
        sink: Option<EventSink>,
        cancel: &CancellationToken,
    ) -> Result<LlmResponse> {
        let started = Instant::now();
        let task = self.prepare(request).await?;
        let stream = sink.is_some();
        let result = async {
            let args = self.build_args(request, &task, stream)?;
            let stdin_text = match self.kind {
                ExecutorKind::AntigravityCli => String::new(),
                _ => task.prompt.clone(),
            };
            let output = self
                .run(&args, &stdin_text, &task.dir, sink.as_ref(), cancel)
                .await?;
            let parsed = parse_output(&self.kind, &output.lines);
            match parsed {
                Ok(parsed) => Ok(parsed),
                Err(message) => Err(LlmError::Executor {
                    executor: self.name.clone(),
                    code: output.code,
                    message: clip(format!("{message}\n{}", output.stderr.trim()).trim()),
                }),
            }
        }
        .await;
        drop(task);
        Ok(result?.into_response(&self.name, request, started.elapsed()))
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let (args, static_ids): (&[&str], &[&str]) = match self.kind {
            ExecutorKind::CodexCli => return Ok(codex::models(codex::home().as_deref())),
            ExecutorKind::ClaudeCodeCli => (&[], &["opus", "sonnet", "haiku", "fable"]),
            ExecutorKind::AntigravityCli => (&["models"], &[]),
            ExecutorKind::PiCli => (&["--list-models"], &[]),
            _ => (&[], &[]),
        };
        if args.is_empty() {
            return Ok(static_ids.iter().map(|id| ModelInfo::new(*id)).collect());
        }
        let mut command = quiet_command(&self.program);
        command
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let output = tokio::time::timeout(Duration::from_secs(60), command.output())
            .await
            .map_err(|_| LlmError::Timeout(60))??;
        Ok(parse_model_list(
            &self.kind,
            &String::from_utf8_lossy(&output.stdout),
        ))
    }
}

/// `agy models` 每行 `id<TAB>名称`；`pi --list-models` 为表格，取含 `/` 或首列的模型名。
fn parse_model_list(kind: &ExecutorKind, text: &str) -> Vec<ModelInfo> {
    let mut models = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        match kind {
            ExecutorKind::AntigravityCli => {
                let mut cols = line.splitn(2, '\t');
                let id = cols.next().unwrap_or_default().trim();
                if id.is_empty() || id.contains(' ') {
                    continue;
                }
                let mut info = ModelInfo::new(id);
                info.display_name = cols.next().map(|s| s.trim().to_owned());
                models.push(info);
            }
            _ => {
                let cols: Vec<&str> = line.split_whitespace().collect();
                if cols.len() >= 2
                    && !cols[0].eq_ignore_ascii_case("provider")
                    && !cols[0].starts_with('-')
                {
                    let id = if cols[1].contains('/') {
                        cols[1].to_owned()
                    } else {
                        format!("{}/{}", cols[0], cols[1])
                    };
                    models.push(ModelInfo::new(id));
                }
            }
        }
    }
    models
}

// ───────────────────────────── 输出解析 ─────────────────────────────

fn json_lines(lines: &[String]) -> impl Iterator<Item = Value> + '_ {
    lines.iter().filter_map(|line| {
        let line = line.trim();
        line.starts_with('{')
            .then(|| serde_json::from_str::<Value>(line).ok())
            .flatten()
    })
}

fn u64_of(value: &Value, key: &str) -> u64 {
    value.get(key).and_then(Value::as_u64).unwrap_or(0)
}

/// 前台实时：逐行把执行器事件转成 [`LlmEvent`]。
fn stream_line(kind: &ExecutorKind, line: &str, sink: &EventSink) {
    let Ok(event) = serde_json::from_str::<Value>(line.trim()) else {
        return;
    };
    match kind {
        ExecutorKind::ClaudeCodeCli => match event["type"].as_str() {
            Some("stream_event") => {
                let delta = &event["event"]["delta"];
                match delta["type"].as_str() {
                    Some("text_delta") => sink(LlmEvent::TextDelta {
                        text: delta["text"].as_str().unwrap_or_default().to_owned(),
                    }),
                    Some("thinking_delta") => sink(LlmEvent::ThinkingDelta {
                        text: delta["thinking"].as_str().unwrap_or_default().to_owned(),
                    }),
                    _ => {}
                }
            }
            Some("assistant") => {
                for block in event["message"]["content"].as_array().into_iter().flatten() {
                    if block["type"] == "tool_use" {
                        sink(LlmEvent::Status {
                            message: format!(
                                "调用工具 {}",
                                block["name"].as_str().unwrap_or_default()
                            ),
                        });
                    }
                }
            }
            _ => {}
        },
        ExecutorKind::CodexCli => {
            if codex::image_event(&event).is_some() {
                sink(LlmEvent::Status {
                    message: "正在用 Codex GPT 生成图像...".into(),
                });
                return;
            }
            let item = &event["item"];
            let item_type = item["type"]
                .as_str()
                .or(item["item_type"].as_str())
                .unwrap_or_default();
            match (event["type"].as_str(), item_type) {
                (Some("item.completed"), "agent_message" | "assistant_message") => {
                    sink(LlmEvent::TextDelta {
                        text: item["text"].as_str().unwrap_or_default().to_owned(),
                    })
                }
                (Some("item.completed"), "reasoning") => sink(LlmEvent::ThinkingDelta {
                    text: item["text"].as_str().unwrap_or_default().to_owned(),
                }),
                (Some("item.started"), "command_execution") => sink(LlmEvent::Status {
                    message: format!("执行命令 {}", item["command"].as_str().unwrap_or_default()),
                }),
                (Some("item.started"), "mcp_tool_call") => sink(LlmEvent::Status {
                    message: format!("调用工具 {}", item["tool"].as_str().unwrap_or_default()),
                }),
                _ => {}
            }
        }
        ExecutorKind::AntigravityCli => {
            if event["event"] == "step_update" {
                let step = &event["step_update"];
                if let Some(text) = step["text_delta"].as_str().filter(|t| !t.is_empty())
                    && step["step_type"] == "agent_response"
                {
                    sink(LlmEvent::TextDelta {
                        text: text.to_owned(),
                    });
                }
            }
        }
        ExecutorKind::PiCli => {
            if event["type"] == "message_update" {
                let inner = &event["assistantMessageEvent"];
                match inner["type"].as_str() {
                    Some("text_delta") => sink(LlmEvent::TextDelta {
                        text: inner["delta"].as_str().unwrap_or_default().to_owned(),
                    }),
                    Some("thinking_delta") => sink(LlmEvent::ThinkingDelta {
                        text: inner["delta"].as_str().unwrap_or_default().to_owned(),
                    }),
                    Some("toolcall_start") => sink(LlmEvent::Status {
                        message: format!(
                            "调用工具 {}",
                            inner["toolName"].as_str().unwrap_or_default()
                        ),
                    }),
                    _ => {}
                }
            }
        }
        ExecutorKind::CustomCommand(_) => sink(LlmEvent::TextDelta {
            text: format!("{line}\n"),
        }),
    }
}

/// 解析执行器的完整输出。`Err` 是给用户看的失败原因（会再拼上 stderr 尾部）。
pub(crate) fn parse_output(
    kind: &ExecutorKind,
    lines: &[String],
) -> std::result::Result<Parsed, String> {
    match kind {
        ExecutorKind::ClaudeCodeCli => parse_claude(lines),
        ExecutorKind::CodexCli => parse_codex(lines),
        ExecutorKind::AntigravityCli => parse_agy(lines),
        ExecutorKind::PiCli => parse_pi(lines),
        ExecutorKind::CustomCommand(_) => parse_custom(lines),
    }
}

fn text_parsed(thinking: String, text: String) -> Vec<ContentPart> {
    let mut content = Vec::new();
    if !thinking.is_empty() {
        content.push(ContentPart::Thinking {
            text: thinking,
            signature: None,
        });
    }
    if !text.is_empty() {
        content.push(ContentPart::Text { text });
    }
    content
}

fn parse_claude(lines: &[String]) -> std::result::Result<Parsed, String> {
    let mut parsed = Parsed::default();
    let mut thinking = String::new();
    let mut result: Option<Value> = None;
    for event in json_lines(lines) {
        match event["type"].as_str() {
            Some("system") if event["subtype"] == "init" => {
                parsed.actual_model = event["model"].as_str().map(str::to_owned);
                parsed.session_id = event["session_id"].as_str().map(str::to_owned);
            }
            Some("assistant") => {
                for block in event["message"]["content"].as_array().into_iter().flatten() {
                    if block["type"] == "thinking" {
                        thinking.push_str(block["thinking"].as_str().unwrap_or_default());
                    }
                }
                if let Some(model) = event["message"]["model"].as_str() {
                    parsed.actual_model = Some(model.to_owned());
                }
            }
            Some("result") => result = Some(event),
            _ => {}
        }
    }
    let result = result.ok_or_else(|| "Claude Code 没有输出结果".to_owned())?;
    let text = result["result"].as_str().unwrap_or_default().to_owned();
    if result["is_error"].as_bool() == Some(true) {
        return Err(format!(
            "Claude Code 报错（{}）：{text}",
            result["subtype"].as_str().unwrap_or("error")
        ));
    }
    let usage = &result["usage"];
    parsed.usage = TokenUsage {
        input_tokens: u64_of(usage, "input_tokens"),
        output_tokens: u64_of(usage, "output_tokens"),
        reasoning_tokens: 0,
        cache_read_tokens: u64_of(usage, "cache_read_input_tokens"),
        cache_write_tokens: u64_of(usage, "cache_creation_input_tokens"),
    };
    // 多个模型参与时（主模型 + 小模型做摘要），取输出最多的那个当实际模型
    if let Some(models) = result["modelUsage"].as_object()
        && let Some((name, _)) = models.iter().max_by_key(|(_, u)| u64_of(u, "outputTokens"))
    {
        parsed.actual_model = Some(name.clone());
    }
    if parsed.session_id.is_none() {
        parsed.session_id = result["session_id"].as_str().map(str::to_owned);
    }
    parsed.structured = result
        .get("structured_output")
        .filter(|v| !v.is_null())
        .cloned();
    parsed.content = text_parsed(thinking, text);
    Ok(parsed)
}

fn parse_codex(lines: &[String]) -> std::result::Result<Parsed, String> {
    parse_codex_events(lines, None).map(|(parsed, _)| parsed)
}

// 生图任务可只输出工作目录文件，普通对话仍要求实际回答或生图事件。
fn parse_codex_events(
    lines: &[String],
    workspace: Option<(&TaskFiles, std::time::SystemTime)>,
) -> std::result::Result<(Parsed, Option<codex::Image>), String> {
    let mut parsed = Parsed::default();
    let mut thinking: Vec<String> = Vec::new();
    let mut answer: Option<String> = None;
    let mut error: Option<String> = None;
    let mut images = Vec::new();
    for event in json_lines(lines) {
        if let Some(model) = event["model"].as_str().or(event["item"]["model"].as_str()) {
            parsed.actual_model = Some(model.to_owned());
        }
        if codex::image_event(&event).is_some() {
            images.push(event);
            continue;
        }
        match event["type"].as_str() {
            Some("agent_message") => answer = codex::message_text(&event).map(str::to_owned),
            Some("thread.started") => {
                parsed.session_id = event["thread_id"].as_str().map(str::to_owned)
            }
            Some("item.completed") => {
                let item = &event["item"];
                match item["type"].as_str().or(item["item_type"].as_str()) {
                    Some("agent_message" | "assistant_message") => {
                        answer = codex::message_text(&event).map(str::to_owned)
                    }
                    Some("reasoning") => thinking.extend(item["text"].as_str().map(str::to_owned)),
                    _ => {}
                }
            }
            Some("turn.completed") => {
                let usage = &event["usage"];
                let cached = u64_of(usage, "cached_input_tokens");
                parsed.usage = TokenUsage {
                    input_tokens: u64_of(usage, "input_tokens").saturating_sub(cached),
                    output_tokens: u64_of(usage, "output_tokens"),
                    reasoning_tokens: u64_of(usage, "reasoning_output_tokens"),
                    cache_read_tokens: cached,
                    cache_write_tokens: 0,
                };
            }
            Some("turn.failed") => {
                let reason = event
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("本轮执行失败");
                return Err(format!("Codex 报错：{reason}"));
            }
            Some("error") => error = event["message"].as_str().map(str::to_owned),
            _ => {}
        }
    }
    if let Some(error) = error
        && (workspace.is_some() || answer.is_none())
    {
        return Err(format!("Codex 报错：{error}"));
    }
    let image = codex::recover(workspace, &images, answer.as_deref().unwrap_or_default())?;
    if let Some(text) = answer {
        parsed.content = text_parsed(thinking.join("\n"), text);
    } else if workspace.is_none() && image.is_none() {
        return Err("Codex 没有输出回答".to_owned());
    }
    Ok((parsed, image))
}

fn parse_agy(lines: &[String]) -> std::result::Result<Parsed, String> {
    let mut parsed = Parsed::default();
    let mut streamed = String::new();
    let mut result: Option<Value> = None;
    for event in json_lines(lines) {
        match event["event"].as_str() {
            Some("init") => {
                parsed.session_id = event["conversation_id"].as_str().map(str::to_owned)
            }
            Some("step_update") if event["step_update"]["step_type"] == "agent_response" => {
                streamed.push_str(
                    event["step_update"]["text_delta"]
                        .as_str()
                        .unwrap_or_default(),
                );
            }
            Some("result") => result = Some(event["result"].clone()),
            _ => {}
        }
    }
    let result = result.ok_or_else(|| "Antigravity 没有输出结果".to_owned())?;
    let response = result["response"]
        .as_str()
        .map(str::to_owned)
        .filter(|r| !r.is_empty())
        .unwrap_or(streamed);
    if result["status"].as_str() != Some("SUCCESS") && response.is_empty() {
        return Err(format!(
            "Antigravity 报错（{}）：{}",
            result["status"].as_str().unwrap_or("未知"),
            result["error"].as_str().unwrap_or_default()
        ));
    }
    let usage = &result["usage"];
    parsed.usage = TokenUsage {
        input_tokens: u64_of(usage, "input_tokens"),
        output_tokens: u64_of(usage, "output_tokens"),
        reasoning_tokens: 0,
        cache_read_tokens: u64_of(usage, "cache_read_tokens"),
        cache_write_tokens: u64_of(usage, "cache_write_tokens"),
    };
    if let Some(id) = result["conversation_id"].as_str() {
        parsed.session_id = Some(id.to_owned());
    }
    parsed.structured = result
        .get("structured_output")
        .filter(|v| !v.is_null())
        .cloned();
    parsed.content = text_parsed(String::new(), response);
    Ok(parsed)
}

fn parse_pi(lines: &[String]) -> std::result::Result<Parsed, String> {
    let mut parsed = Parsed::default();
    let mut thinking = String::new();
    let mut last_text = String::new();
    let mut error: Option<String> = None;
    for event in json_lines(lines) {
        if event["type"] != "message_end" || event["message"]["role"] != "assistant" {
            continue;
        }
        let message = &event["message"];
        let mut text = String::new();
        for block in message["content"].as_array().into_iter().flatten() {
            match block["type"].as_str() {
                Some("text") => text.push_str(block["text"].as_str().unwrap_or_default()),
                Some("thinking") => {
                    thinking.push_str(block["thinking"].as_str().unwrap_or_default())
                }
                _ => {}
            }
        }
        if !text.is_empty() {
            last_text = text;
        }
        let usage = &message["usage"];
        parsed.usage += TokenUsage {
            input_tokens: u64_of(usage, "input"),
            output_tokens: u64_of(usage, "output"),
            reasoning_tokens: 0,
            cache_read_tokens: u64_of(usage, "cacheRead"),
            cache_write_tokens: u64_of(usage, "cacheWrite"),
        };
        if let Some(model) = message["model"].as_str() {
            let provider = message["provider"].as_str().unwrap_or_default();
            parsed.actual_model = Some(if provider.is_empty() {
                model.to_owned()
            } else {
                format!("{provider}/{model}")
            });
        }
        if message["stopReason"] == "error" {
            error = message["errorMessage"]
                .as_str()
                .map(str::to_owned)
                .or(Some("未知错误".into()));
        }
    }
    if last_text.is_empty() {
        return Err(match error {
            Some(error) => format!("Pi 报错：{error}"),
            None => "Pi 没有输出回答".to_owned(),
        });
    }
    parsed.content = text_parsed(thinking, last_text);
    Ok(parsed)
}

fn parse_custom(lines: &[String]) -> std::result::Result<Parsed, String> {
    let raw = lines.join("\n");
    let text = serde_json::from_str::<Value>(raw.trim())
        .ok()
        .and_then(|value| {
            ["result", "text", "response", "content", "output"]
                .iter()
                .find_map(|key| value.get(*key).and_then(Value::as_str).map(str::to_owned))
        })
        .unwrap_or_else(|| raw.trim().to_owned());
    if text.is_empty() {
        return Err("自定义命令没有输出".to_owned());
    }
    Ok(Parsed {
        content: text_parsed(String::new(), text),
        ..Parsed::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(text: &str) -> Vec<String> {
        text.lines().map(str::to_owned).collect()
    }

    #[test]
    fn claude_stream_json_result() {
        let out = lines(concat!(
            r#"{"type":"system","subtype":"init","model":"claude-opus-5-5","session_id":"s1"}"#,
            "\n",
            r#"{"type":"assistant","message":{"model":"claude-opus-5-5","content":[{"type":"thinking","thinking":"先看高光"},{"type":"text","text":"建议曝光 -0.3"}]}}"#,
            "\n",
            r#"{"type":"result","subtype":"success","is_error":false,"result":"建议曝光 -0.3","session_id":"s1","usage":{"input_tokens":12,"output_tokens":34,"cache_read_input_tokens":1000,"cache_creation_input_tokens":50},"modelUsage":{"claude-haiku-5-5":{"outputTokens":3},"claude-opus-5-5":{"outputTokens":34}},"structured_output":{"exposure":-0.3}}"#,
        ));
        let parsed = parse_claude(&out).unwrap();
        assert_eq!(parsed.actual_model.as_deref(), Some("claude-opus-5-5"));
        assert_eq!(parsed.usage.cache_read_tokens, 1000);
        assert_eq!(parsed.structured.unwrap()["exposure"], -0.3);
        assert_eq!(parsed.content.len(), 2);
        let err = parse_claude(&lines(
            r#"{"type":"result","subtype":"error_max_turns","is_error":true,"result":""}"#,
        ))
        .unwrap_err();
        assert!(err.contains("error_max_turns"));
    }

    #[test]
    fn codex_jsonl_takes_last_agent_message() {
        let out = lines(concat!(
            r#"{"type":"thread.started","thread_id":"t-9"}"#,
            "\n",
            "2026-12-16 note: not json\n",
            r#"{"type":"item.completed","item":{"id":"i0","type":"reasoning","text":"看直方图"}}"#,
            "\n",
            r#"{"type":"item.completed","item":{"id":"i1","type":"agent_message","text":"草稿"}}"#,
            "\n",
            r#"{"type":"item.completed","item":{"id":"i2","type":"agent_message","text":"{\"rating\":4}"}}"#,
            "\n",
            r#"{"type":"turn.completed","usage":{"input_tokens":1200,"cached_input_tokens":1000,"output_tokens":80}}"#,
        ));
        let parsed = parse_codex(&out).unwrap();
        assert_eq!(parsed.session_id.as_deref(), Some("t-9"));
        assert_eq!(parsed.usage.input_tokens, 200);
        assert_eq!(parsed.usage.cache_read_tokens, 1000);
        assert_eq!(crate::types::join_text(&parsed.content), "{\"rating\":4}");
        assert!(
            parse_codex(&lines(
                r#"{"type":"turn.failed","error":{"message":"quota"}}"#
            ))
            .unwrap_err()
            .contains("quota")
        );
    }

    #[test]
    fn agy_stream_json_result() {
        let out = lines(concat!(
            r#"{"event":"init","conversation_id":"c-1"}"#,
            "\n",
            r#"{"event":"step_update","step_update":{"step_type":"agent_response","text_delta":"天空"}}"#,
            "\n",
            r#"{"event":"result","result":{"status":"SUCCESS","response":"天空偏青","usage":{"input_tokens":5,"output_tokens":6}}}"#,
        ));
        let parsed = parse_agy(&out).unwrap();
        assert_eq!(parsed.session_id.as_deref(), Some("c-1"));
        assert_eq!(parsed.usage.output_tokens, 6);
        assert_eq!(crate::types::join_text(&parsed.content), "天空偏青");
    }

    #[test]
    fn pi_json_mode_message_end() {
        let out = lines(concat!(
            r#"{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"好"}}"#,
            "\n",
            r#"{"type":"message_end","message":{"role":"assistant","provider":"magpie","model":"deepseek-v4.1-flash","content":[{"type":"thinking","thinking":"嗯"},{"type":"text","text":"好的"}],"usage":{"input":10,"output":3,"cacheRead":0,"cacheWrite":0}}}"#,
        ));
        let parsed = parse_pi(&out).unwrap();
        assert_eq!(
            parsed.actual_model.as_deref(),
            Some("magpie/deepseek-v4.1-flash")
        );
        assert_eq!(parsed.usage.input_tokens, 10);
        assert_eq!(parsed.content.len(), 2);
    }

    #[test]
    fn agy_model_list_parses_tab_separated() {
        let models = parse_model_list(
            &ExecutorKind::AntigravityCli,
            "Fetching available models...\ngemini-4-neon-high\tGemini 4 Neon (High)\n",
        );
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "gemini-4-neon-high");
        assert_eq!(
            models[0].display_name.as_deref(),
            Some("Gemini 4 Neon (High)")
        );
    }

    #[test]
    fn mcp_configs_for_claude_and_codex() {
        let mcp = McpConnection::http("alba", "http://127.0.0.1:8765/mcp");
        assert_eq!(
            mcp.claude_config()["mcpServers"]["alba"]["url"],
            "http://127.0.0.1:8765/mcp"
        );
        assert_eq!(
            mcp.codex_overrides(),
            vec![r#"mcp_servers.alba.url="http://127.0.0.1:8765/mcp""#.to_owned()]
        );
        let value = serde_json::to_value(&mcp).unwrap();
        assert_eq!(value["transport"], "http");
        assert_eq!(serde_json::from_value::<McpConnection>(value).unwrap(), mcp);
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn custom_command_runs_hidden_and_reads_stdin() {
        // cmd 的 `findstr` 原样回显 stdin：验证静默拉起、stdin 交付、输出回流
        let provider = ExecutorProvider::new(
            ExecutorKind::CustomCommand("findstr".into()),
            Some(PathBuf::from("findstr")),
        )
        .unwrap()
        .with_args(vec!["^".into()]);
        let request = LlmRequest::new("", vec![crate::types::Message::user_text("给这张夜景打分")]);
        let response = provider
            .complete(&request, None, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(response.text(), "给这张夜景打分");
        assert_eq!(response.provider, "findstr");
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn timeout_kills_process_tree() {
        // `ping -n 30` 跑 30 秒；1 秒超时后必须返回 Timeout 并结束进程
        let provider = ExecutorProvider::new(
            ExecutorKind::CustomCommand("ping".into()),
            Some(PathBuf::from("ping")),
        )
        .unwrap()
        .with_args(vec!["-n".into(), "30".into(), "127.0.0.1".into()])
        .with_timeout(Duration::from_secs(1));
        let request = LlmRequest::new("", vec![crate::types::Message::user_text("x")]);
        let started = Instant::now();
        let err = provider
            .complete(&request, None, &CancellationToken::new())
            .await
            .unwrap_err();
        assert!(matches!(err, LlmError::Timeout(1)), "{err}");
        assert!(started.elapsed() < Duration::from_secs(10));
    }
}
