//! Alba（晨曦）L3 图库账本。
//!
//! - 一个 SQLite 文件（WAL + 外键 + 事务）装下：原片、位置、配方分支树、相册、预设、灵感、A/B 偏好、Δθ 微调、后台作业；
//! - 每张有位置的原片旁写一份 `<原片名>.alba.json` 侧车（临时文件 → `sync_all` → 原子改名），原片只读；
//! - 数据库整个删掉，[`Catalog::rebuild_from_sidecars`] 也能从侧车把配方树原样重建；
//! - 所有记录都能重名新建、改名、软删除（进回收站）与找回；未知字段原样保留在 `extra`。
//!
//! 只依赖 `alba-model` 的类型，配方版本库实现 [`alba_model::RevisionStore`]。

mod assets;
mod inspirations;
mod jobs;
mod presets;
mod recipes;
mod schema;
mod sidecar;
mod taste;
mod util;

use std::path::{Path, PathBuf};

use alba_model::Result;
use rusqlite::Connection;

pub use assets::{AlbumRecord, AssetFilter, AssetRecord};
pub use inspirations::{InspirationInput, InspirationRecord};
pub use jobs::{JobRecord, job_status};
pub use presets::{PresetFilter, PresetImportReport, PresetPair, PresetRecord, preset_kind};
pub use recipes::RevisionNode;
pub use schema::SCHEMA_VERSION;
pub use sidecar::{
    SIDECAR_SUFFIX, SidecarFile, SidecarLock, SidecarRebuildReport, lock_sidecar, read_sidecar,
    sidecar_path_for,
};
pub use taste::{ComparisonRecord, DeltaThetaRecord};
pub use util::{json_merge_patch, new_id, now_ms, sha256_hex};

/// 回收站范围：只看在用的、只看回收站、或全部。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrashScope {
    #[default]
    Live,
    Trashed,
    All,
}

impl TrashScope {
    /// 拼进 SQL 的条件（`col` 为 `deleted_at_ms` 列名）。
    pub(crate) fn sql(self, col: &str) -> String {
        match self {
            Self::Live => format!("{col} IS NULL"),
            Self::Trashed => format!("{col} IS NOT NULL"),
            Self::All => "1".to_owned(),
        }
    }
}

/// 图库：一个 SQLite 连接 + 侧车开关。
pub struct Catalog {
    conn: Connection,
    path: Option<PathBuf>,
    /// 配方变动后是否同步写原片旁的 `.alba.json`（默认开）
    pub write_sidecars: bool,
}

impl Catalog {
    /// 打开（不存在就新建）图库文件，开 WAL 与外键，补齐表结构。
    pub fn open(path: &Path) -> Result<Self> {
        let conn = Connection::open(path).map_err(util::store_err)?;
        Self::init(conn, Some(path.to_path_buf()))
    }

    /// 内存图库（测试、临时会话）。
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().map_err(util::store_err)?;
        Self::init(conn, None)
    }

    fn init(conn: Connection, path: Option<PathBuf>) -> Result<Self> {
        conn.pragma_update(None, "journal_mode", "WAL")
            .map_err(util::store_err)?;
        conn.pragma_update(None, "foreign_keys", "ON")
            .map_err(util::store_err)?;
        conn.pragma_update(None, "synchronous", "NORMAL")
            .map_err(util::store_err)?;
        conn.busy_timeout(std::time::Duration::from_secs(5))
            .map_err(util::store_err)?;
        schema::migrate(&conn)?;
        let catalog = Self {
            conn,
            path,
            write_sidecars: true,
        };
        catalog.requeue_interrupted_jobs()?;
        Ok(catalog)
    }

    /// 图库文件路径（内存图库为 `None`）。
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// 当前 `journal_mode`（应为 `wal`；内存库为 `memory`）。
    pub fn journal_mode(&self) -> Result<String> {
        self.conn
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .map_err(util::store_err)
    }

    /// 直接拿底层连接（给 alba-app 做一次性统计查询用）。
    pub fn connection(&self) -> &Connection {
        &self.conn
    }
}
