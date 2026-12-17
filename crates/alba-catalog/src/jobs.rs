//! 后台批处理作业：提交、领取、进度与断点、完成。程序重启时把中断的作业放回队列，从断点续跑。

use alba_model::{AlbaError, Result};
use rusqlite::{OptionalExtension, Row, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::util::{new_id, now_ms, store_err};
use crate::{Catalog, TrashScope};

/// 作业状态（存文本，未来可加新状态）。
pub mod job_status {
    pub const QUEUED: &str = "queued";
    pub const RUNNING: &str = "running";
    pub const DONE: &str = "done";
    pub const FAILED: &str = "failed";
    pub const CANCELED: &str = "canceled";
}

/// 一个后台作业。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct JobRecord {
    pub job_id: String,
    /// 作业种类，例如 `export`、`auto_edit`、`cull`
    pub kind: String,
    pub status: String,
    /// 作业说明（任意 JSON：目标原片、参数……）
    pub spec: Value,
    pub progress_done: u64,
    pub progress_total: Option<u64>,
    /// 断点（任意 JSON），续跑时从这里接着做
    pub checkpoint: Value,
    pub result: Value,
    pub error: String,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub started_at_ms: Option<i64>,
    pub finished_at_ms: Option<i64>,
    pub deleted_at_ms: Option<i64>,
}

const COLS: &str = "job_id, kind, status, spec_json, progress_done, progress_total, checkpoint_json, result_json, \
    error, created_at_ms, updated_at_ms, started_at_ms, finished_at_ms, deleted_at_ms";

fn from_row(r: &Row<'_>) -> rusqlite::Result<JobRecord> {
    let json = |i: usize| -> rusqlite::Result<Value> {
        Ok(serde_json::from_str(&r.get::<_, String>(i)?).unwrap_or(Value::Null))
    };
    Ok(JobRecord {
        job_id: r.get(0)?,
        kind: r.get(1)?,
        status: r.get(2)?,
        spec: json(3)?,
        progress_done: r.get::<_, i64>(4)? as u64,
        progress_total: r.get::<_, Option<i64>>(5)?.map(|v| v as u64),
        checkpoint: json(6)?,
        result: json(7)?,
        error: r.get(8)?,
        created_at_ms: r.get(9)?,
        updated_at_ms: r.get(10)?,
        started_at_ms: r.get(11)?,
        finished_at_ms: r.get(12)?,
        deleted_at_ms: r.get(13)?,
    })
}

impl Catalog {
    /// 提交作业，排队等执行器领取。
    pub fn submit_job(
        &mut self,
        kind: &str,
        spec: &Value,
        total: Option<u64>,
    ) -> Result<JobRecord> {
        let id = new_id("job");
        let now = now_ms();
        self.conn
            .execute(
                "INSERT INTO jobs (job_id, kind, status, spec_json, progress_total, created_at_ms, updated_at_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6)",
                params![id, kind, job_status::QUEUED, spec.to_string(), total.map(|v| v as i64), now],
            )
            .map_err(store_err)?;
        self.job(&id)
    }

    pub fn job(&self, job_id: &str) -> Result<JobRecord> {
        self.conn
            .query_row(
                &format!("SELECT {COLS} FROM jobs WHERE job_id = ?1"),
                [job_id],
                from_row,
            )
            .optional()
            .map_err(store_err)?
            .ok_or_else(|| AlbaError::NotFound(format!("作业 {job_id}")))
    }

    /// 列作业（可按状态、种类），新的在前。
    pub fn jobs(
        &self,
        status: Option<&str>,
        kind: Option<&str>,
        scope: TrashScope,
        limit: Option<u32>,
    ) -> Result<Vec<JobRecord>> {
        let sql = format!(
            "SELECT {COLS} FROM jobs WHERE {} AND (?1 IS NULL OR status = ?1) AND (?2 IS NULL OR kind = ?2)
             ORDER BY created_at_ms DESC, job_id DESC LIMIT {}",
            scope.sql("deleted_at_ms"),
            limit.map(i64::from).unwrap_or(-1)
        );
        let mut stmt = self.conn.prepare(&sql).map_err(store_err)?;
        let rows = stmt
            .query_map(params![status, kind], from_row)
            .map_err(store_err)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(store_err)?;
        Ok(rows)
    }

    /// 执行器领下一个排队作业（最早提交的先做；可限定种类）。
    pub fn claim_next_job(&mut self, kind: Option<&str>) -> Result<Option<JobRecord>> {
        let now = now_ms();
        let id: Option<String> = self
            .conn
            .query_row(
                "UPDATE jobs SET status = ?1, started_at_ms = COALESCE(started_at_ms, ?2), updated_at_ms = ?2
                 WHERE job_id = (SELECT job_id FROM jobs WHERE status = ?3 AND deleted_at_ms IS NULL
                                 AND (?4 IS NULL OR kind = ?4) ORDER BY created_at_ms, job_id LIMIT 1)
                 RETURNING job_id",
                params![job_status::RUNNING, now, job_status::QUEUED, kind],
                |r| r.get(0),
            )
            .optional()
            .map_err(store_err)?;
        id.map(|id| self.job(&id)).transpose()
    }

    /// 报进度并存断点。
    pub fn update_job_progress(
        &mut self,
        job_id: &str,
        done: u64,
        total: Option<u64>,
        checkpoint: &Value,
    ) -> Result<()> {
        self.conn
            .execute(
                "UPDATE jobs SET progress_done = ?2, progress_total = COALESCE(?3, progress_total),
                 checkpoint_json = ?4, updated_at_ms = ?5 WHERE job_id = ?1",
                params![
                    job_id,
                    done as i64,
                    total.map(|v| v as i64),
                    checkpoint.to_string(),
                    now_ms()
                ],
            )
            .map_err(store_err)?;
        Ok(())
    }

    fn finish_with(
        &mut self,
        job_id: &str,
        status: &str,
        result: &Value,
        error: &str,
    ) -> Result<JobRecord> {
        let now = now_ms();
        self.conn
            .execute(
                "UPDATE jobs SET status = ?2, result_json = ?3, error = ?4, finished_at_ms = ?5, updated_at_ms = ?5
                 WHERE job_id = ?1",
                params![job_id, status, result.to_string(), error, now],
            )
            .map_err(store_err)?;
        self.job(job_id)
    }

    pub fn finish_job(&mut self, job_id: &str, result: &Value) -> Result<JobRecord> {
        self.finish_with(job_id, job_status::DONE, result, "")
    }

    pub fn fail_job(&mut self, job_id: &str, error: &str) -> Result<JobRecord> {
        self.finish_with(job_id, job_status::FAILED, &Value::Null, error)
    }

    pub fn cancel_job(&mut self, job_id: &str) -> Result<JobRecord> {
        self.finish_with(job_id, job_status::CANCELED, &Value::Null, "")
    }

    /// 失败或取消的作业重新排队（断点保留）。
    pub fn requeue_job(&mut self, job_id: &str) -> Result<JobRecord> {
        self.conn
            .execute(
                "UPDATE jobs SET status = ?2, error = '', finished_at_ms = NULL, updated_at_ms = ?3 WHERE job_id = ?1",
                params![job_id, job_status::QUEUED, now_ms()],
            )
            .map_err(store_err)?;
        self.job(job_id)
    }

    /// 打开图库时调用：上次没跑完（还是 running）的作业放回队列，断点保留。
    pub(crate) fn requeue_interrupted_jobs(&self) -> Result<usize> {
        self.conn
            .execute(
                "UPDATE jobs SET status = ?1, updated_at_ms = ?2 WHERE status = ?3",
                params![job_status::QUEUED, now_ms(), job_status::RUNNING],
            )
            .map_err(store_err)
    }

    pub fn trash_job(&mut self, job_id: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE jobs SET deleted_at_ms = ?2 WHERE job_id = ?1",
                params![job_id, now_ms()],
            )
            .map_err(store_err)?;
        Ok(())
    }

    pub fn restore_job(&mut self, job_id: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE jobs SET deleted_at_ms = NULL WHERE job_id = ?1",
                [job_id],
            )
            .map_err(store_err)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn job_lifecycle_survives_restart() {
        let dir = std::env::temp_dir().join(format!("alba_jobs_{}", new_id("t")));
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("catalog.db");
        let job_id = {
            let mut cat = Catalog::open(&db).unwrap();
            let job = cat
                .submit_job("export", &json!({"assets": ["a", "b", "c"]}), Some(3))
                .unwrap();
            let claimed = cat.claim_next_job(Some("export")).unwrap().unwrap();
            assert_eq!(claimed.status, job_status::RUNNING);
            cat.update_job_progress(&job.job_id, 1, None, &json!({"next": 1}))
                .unwrap();
            job.job_id
        }; // 进程“崩溃”：作业停在 running
        let mut cat = Catalog::open(&db).unwrap();
        let job = cat.job(&job_id).unwrap();
        assert_eq!(job.status, job_status::QUEUED, "重启后放回队列");
        assert_eq!(job.checkpoint, json!({"next": 1}), "断点还在");
        let again = cat.claim_next_job(None).unwrap().unwrap();
        assert_eq!(again.job_id, job_id);
        let done = cat.finish_job(&job_id, &json!({"exported": 3})).unwrap();
        assert_eq!(done.status, job_status::DONE);
        assert!(cat.claim_next_job(None).unwrap().is_none());
        drop(cat);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
