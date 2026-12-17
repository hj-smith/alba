//! 灵感基因库：以图像字节的 SHA-256 为主键，绑定本地缩略图、SigLIP 向量、风格卡片。

use alba_model::{AlbaError, Extra, Result};
use rusqlite::{OptionalExtension, Row, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::util::{
    extra_from_json, extra_to_json, like_terms, now_ms, store_err, strings_from_json,
};
use crate::{Catalog, TrashScope};

/// 一条灵感（不含向量正文，向量用 [`Catalog::inspiration_embedding`] 取）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InspirationRecord {
    /// 原图字节的 SHA-256
    pub sha256: String,
    pub title: String,
    /// 来源：网址、本地路径或说明
    pub source: String,
    /// 本地缩略图路径（512 px WebP）
    pub thumb_path: String,
    pub thumb_sha256: String,
    pub embedding_model: String,
    pub embedding_dim: u32,
    /// 大模型提取的风格卡片（任意 JSON）
    pub style_card: Value,
    pub tags: Vec<String>,
    pub note: String,
    /// 向量检索时的余弦相似度
    pub score: Option<f32>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub deleted_at_ms: Option<i64>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 新增或更新灵感的输入（同一张图 = 同一 sha256 = 同一条）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InspirationInput {
    pub sha256: String,
    pub title: String,
    pub source: String,
    pub thumb_path: String,
    pub thumb_sha256: String,
    pub embedding: Option<Vec<f32>>,
    pub embedding_model: String,
    pub style_card: Value,
    pub tags: Vec<String>,
    pub note: String,
    #[serde(flatten)]
    pub extra: Extra,
}

const COLS: &str = "sha256, title, source, thumb_path, thumb_sha256, embedding_model, embedding_dim, style_card_json, \
    tags_json, note, created_at_ms, updated_at_ms, deleted_at_ms, extra_json";

fn from_row(r: &Row<'_>) -> rusqlite::Result<InspirationRecord> {
    Ok(InspirationRecord {
        sha256: r.get(0)?,
        title: r.get(1)?,
        source: r.get(2)?,
        thumb_path: r.get(3)?,
        thumb_sha256: r.get(4)?,
        embedding_model: r.get(5)?,
        embedding_dim: r.get(6)?,
        style_card: serde_json::from_str(&r.get::<_, String>(7)?).unwrap_or(Value::Null),
        tags: strings_from_json(&r.get::<_, String>(8)?),
        note: r.get(9)?,
        score: None,
        created_at_ms: r.get(10)?,
        updated_at_ms: r.get(11)?,
        deleted_at_ms: r.get(12)?,
        extra: extra_from_json(&r.get::<_, String>(13)?),
    })
}

fn vec_to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn blob_to_vec(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

impl Catalog {
    /// 新增灵感；同一 sha256 已存在则更新（回收站里的也会找回）。
    pub fn upsert_inspiration(&mut self, input: &InspirationInput) -> Result<InspirationRecord> {
        if input.sha256.is_empty() {
            return Err(AlbaError::Store("灵感缺少 sha256（由原图字节算出）".into()));
        }
        let now = now_ms();
        let blob = input.embedding.as_deref().map(vec_to_blob);
        let dim = input.embedding.as_ref().map(|v| v.len() as i64);
        self.conn
            .execute(
                "INSERT INTO inspirations (sha256, title, source, thumb_path, thumb_sha256, embedding, embedding_model,
                    embedding_dim, style_card_json, tags_json, note, created_at_ms, updated_at_ms, extra_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, COALESCE(?8, 0), ?9, ?10, ?11, ?12, ?12, ?13)
                 ON CONFLICT(sha256) DO UPDATE SET title = ?2, source = ?3, thumb_path = ?4, thumb_sha256 = ?5,
                    embedding = COALESCE(?6, embedding), embedding_model = ?7, embedding_dim = COALESCE(?8, embedding_dim),
                    style_card_json = ?9, tags_json = ?10, note = ?11, updated_at_ms = ?12, extra_json = ?13,
                    deleted_at_ms = NULL",
                params![
                    input.sha256,
                    input.title,
                    input.source,
                    input.thumb_path,
                    input.thumb_sha256,
                    blob,
                    input.embedding_model,
                    dim,
                    serde_json::to_string(&input.style_card)?,
                    serde_json::to_string(&input.tags)?,
                    input.note,
                    now,
                    extra_to_json(&input.extra)
                ],
            )
            .map_err(store_err)?;
        self.inspiration(&input.sha256)
    }

    pub fn inspiration(&self, sha256: &str) -> Result<InspirationRecord> {
        self.conn
            .query_row(
                &format!("SELECT {COLS} FROM inspirations WHERE sha256 = ?1"),
                [sha256],
                from_row,
            )
            .optional()
            .map_err(store_err)?
            .ok_or_else(|| AlbaError::NotFound(format!("灵感 {sha256}")))
    }

    pub fn inspiration_embedding(&self, sha256: &str) -> Result<Option<Vec<f32>>> {
        let blob: Option<Vec<u8>> = self
            .conn
            .query_row(
                "SELECT embedding FROM inspirations WHERE sha256 = ?1",
                [sha256],
                |r| r.get(0),
            )
            .map_err(store_err)?;
        Ok(blob.as_deref().map(blob_to_vec))
    }

    /// 检索灵感：给向量就按余弦相似度排（暴力扫描），给关键词就按标题/标签/风格卡片筛，两者可同时用。
    pub fn search_inspirations(
        &self,
        query: Option<&str>,
        vector: Option<&[f32]>,
        scope: TrashScope,
        limit: usize,
    ) -> Result<Vec<InspirationRecord>> {
        let mut sql = format!(
            "SELECT {COLS}, embedding FROM inspirations WHERE {}",
            scope.sql("deleted_at_ms")
        );
        let terms = query.map(like_terms).unwrap_or_default();
        for _ in &terms {
            sql.push_str(
                " AND (title LIKE ? ESCAPE '\\' OR source LIKE ? ESCAPE '\\' OR tags_json LIKE ? ESCAPE '\\' \
                 OR style_card_json LIKE ? ESCAPE '\\' OR note LIKE ? ESCAPE '\\')",
            );
        }
        sql.push_str(" ORDER BY updated_at_ms DESC");
        let args: Vec<String> = terms
            .iter()
            .flat_map(|t| std::iter::repeat_n(t.clone(), 5))
            .collect();
        let mut stmt = self.conn.prepare(&sql).map_err(store_err)?;
        let mut rows = stmt
            .query_map(rusqlite::params_from_iter(args), |r| {
                Ok((from_row(r)?, r.get::<_, Option<Vec<u8>>>(14)?))
            })
            .map_err(store_err)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(store_err)?;
        if let Some(q) = vector {
            for (rec, blob) in &mut rows {
                rec.score = blob
                    .as_deref()
                    .map(blob_to_vec)
                    .filter(|v| v.len() == q.len())
                    .map(|v| cosine(&v, q));
            }
            rows.retain(|(rec, _)| rec.score.is_some());
            rows.sort_by(|a, b| {
                b.0.score
                    .partial_cmp(&a.0.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        Ok(rows.into_iter().take(limit).map(|(r, _)| r).collect())
    }

    /// 改标题 / 标签 / 风格卡片 / 备注（`None` 不动）。
    pub fn update_inspiration(
        &mut self,
        sha256: &str,
        title: Option<&str>,
        tags: Option<&[String]>,
        style_card: Option<&Value>,
        note: Option<&str>,
    ) -> Result<InspirationRecord> {
        let tags = tags.map(serde_json::to_string).transpose()?;
        let card = style_card.map(serde_json::to_string).transpose()?;
        self.conn
            .execute(
                "UPDATE inspirations SET title = COALESCE(?2, title), tags_json = COALESCE(?3, tags_json),
                 style_card_json = COALESCE(?4, style_card_json), note = COALESCE(?5, note), updated_at_ms = ?6
                 WHERE sha256 = ?1",
                params![sha256, title, tags, card, note, now_ms()],
            )
            .map_err(store_err)?;
        self.inspiration(sha256)
    }

    pub fn trash_inspiration(&mut self, sha256: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE inspirations SET deleted_at_ms = ?2 WHERE sha256 = ?1",
                params![sha256, now_ms()],
            )
            .map_err(store_err)?;
        Ok(())
    }

    pub fn restore_inspiration(&mut self, sha256: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE inspirations SET deleted_at_ms = NULL WHERE sha256 = ?1",
                [sha256],
            )
            .map_err(store_err)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256_hex;
    use serde_json::json;

    #[test]
    fn vector_and_text_search() {
        let mut cat = Catalog::open_in_memory().unwrap();
        for (i, (title, v)) in [
            ("雪山蓝调", [1.0, 0.0, 0.0]),
            ("落日暖橙", [0.0, 1.0, 0.0]),
            ("蓝色海岸", [0.9, 0.1, 0.0]),
        ]
        .iter()
        .enumerate()
        {
            cat.upsert_inspiration(&InspirationInput {
                sha256: sha256_hex(&[i as u8]),
                title: (*title).into(),
                embedding: Some(v.to_vec()),
                embedding_model: "siglip2-base".into(),
                style_card: json!({"mood": if i == 1 { "warm" } else { "cool" }}),
                ..Default::default()
            })
            .unwrap();
        }
        let hits = cat
            .search_inspirations(None, Some(&[1.0, 0.0, 0.0]), TrashScope::Live, 2)
            .unwrap();
        assert_eq!(hits[0].title, "雪山蓝调");
        assert_eq!(hits[1].title, "蓝色海岸");
        let warm = cat
            .search_inspirations(Some("warm"), None, TrashScope::Live, 10)
            .unwrap();
        assert_eq!(warm.len(), 1);
        let sha = sha256_hex(&[1]);
        cat.trash_inspiration(&sha).unwrap();
        assert!(
            cat.search_inspirations(Some("warm"), None, TrashScope::Live, 10)
                .unwrap()
                .is_empty()
        );
        cat.restore_inspiration(&sha).unwrap();
        assert_eq!(
            cat.inspiration_embedding(&sha).unwrap().unwrap(),
            vec![0.0, 1.0, 0.0]
        );
    }
}
