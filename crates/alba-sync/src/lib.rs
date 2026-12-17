//! Alba 手机分享与桌面协同服务。
pub mod ingest;
pub mod pairing;
pub mod server;
pub mod store;
pub use server::SyncServer;
pub use store::{
    BatchSnapshot, CommandReport, CommandStatus, FileSyncStore, GalleryEntry, PendingInspiration,
    PendingReview, RuleAnalyzer, StyleAnalyzerHook, SyncStore,
};

use alba_model::{AlbaError, Result};
use serde::{Serialize, de::DeserializeOwned};
use std::{fs, io::Write, path::Path, time::SystemTime};

fn timestamp(t: SystemTime) -> String {
    chrono::DateTime::<chrono::Utc>::from(t).to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}
pub fn now() -> String {
    timestamp(SystemTime::now())
}

fn read_json<T: Default + DeserializeOwned>(path: &Path) -> Result<T> {
    match fs::read(path) {
        Ok(data) => Ok(serde_json::from_slice(&data)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(T::default()),
        Err(e) => Err(AlbaError::io(path, e)),
    }
}
fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    atomic_write(path, &serde_json::to_vec(value)?)
}
fn atomic_write(path: &Path, data: &[u8]) -> Result<()> {
    let dir = path.parent().expect("文件路径含目录");
    let io = |e| AlbaError::io(path, e);
    fs::create_dir_all(dir).map_err(io)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir).map_err(io)?;
    tmp.write_all(data).map_err(io)?;
    tmp.as_file().sync_all().map_err(io)?;
    tmp.persist(path).map_err(|err| io(err.error))?;
    Ok(())
}

async fn blocking<T: Send + 'static, E: From<AlbaError> + Send + 'static>(
    f: impl FnOnce() -> Result<T, E> + Send + 'static,
) -> Result<T, E> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| AlbaError::Store(e.to_string()))?
}
