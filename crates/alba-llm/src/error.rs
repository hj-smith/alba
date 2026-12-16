use std::path::PathBuf;

/// 接入层的错误。报错原文（HTTP 响应体、执行器 stderr 尾部）原样带上，便于用户看懂哪里出了问题。
#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    #[error("网络请求失败：{0}")]
    Http(#[from] reqwest::Error),

    #[error("{provider} 返回 HTTP {status}：{body}")]
    Status {
        provider: String,
        status: u16,
        body: String,
    },

    #[error("{provider} 返回了无法解析的内容：{message}")]
    Decode { provider: String, message: String },

    #[error("配置不完整：{0}")]
    Config(String),

    #[error("找不到本地执行器 {0}（PATH 与常见安装目录里都没有）")]
    ExecutorNotFound(String),

    #[error("执行器 {executor} 失败（退出码 {code:?}）：{message}")]
    Executor {
        executor: String,
        code: Option<i32>,
        message: String,
    },

    #[error("读取图像 {path} 失败：{source}")]
    Image {
        path: PathBuf,
        source: std::io::Error,
    },

    #[error("超时（{0} 秒）")]
    Timeout(u64),

    #[error("已取消")]
    Cancelled,

    #[error("文件读写失败：{0}")]
    Io(#[from] std::io::Error),

    #[error("JSON 处理失败：{0}")]
    Json(#[from] serde_json::Error),

    #[cfg(feature = "sqlite")]
    #[error("SQLite 检查点读写失败：{0}")]
    Sqlite(#[from] rusqlite::Error),
}

pub type Result<T> = std::result::Result<T, LlmError>;

/// 报错正文截短到 4000 字符（按字符边界），避免把整页 HTML 塞进日志。
pub(crate) fn clip(text: &str) -> String {
    const LIMIT: usize = 4000;
    if text.chars().count() <= LIMIT {
        return text.to_owned();
    }
    let mut out: String = text.chars().take(LIMIT).collect();
    out.push_str(" …（已截短）");
    out
}
