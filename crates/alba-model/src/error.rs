use std::path::PathBuf;

/// 全工程共用的错误类型；各 crate 的 Trait 实现都返回它，方便 GUI/CLI/MCP 统一报错。
#[derive(Debug, thiserror::Error)]
pub enum AlbaError {
    #[error("读写文件失败：{path}：{source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("不支持：{0}")]
    Unsupported(String),
    #[error("解码失败：{0}")]
    Decode(String),
    #[error("渲染失败：{0}")]
    Render(String),
    #[error("{0}")]
    Invalid(String),
    #[error("存储失败：{0}")]
    Store(String),
    #[error("找不到：{0}")]
    NotFound(String),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

impl AlbaError {
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }
}

pub type Result<T, E = AlbaError> = std::result::Result<T, E>;
