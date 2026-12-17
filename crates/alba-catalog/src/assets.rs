//! 原片、位置与相册。

use std::io::Read;
use std::path::Path;

use alba_model::{AlbaError, AssetId, Extra, RecipeId, Result};
use rusqlite::{OptionalExtension, Row, params, params_from_iter, types::Value as SqlValue};
use serde::{Deserialize, Serialize};

use crate::util::{extra_from_json, like_terms, new_id, now_ms, store_err};
use crate::{Catalog, TrashScope};

/// 一张原片在图库里的记录。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AssetRecord {
    pub asset_id: AssetId,
    pub file_name: String,
    /// 最近一次见到它的路径（可能有多处，取最新）
    pub path: Option<String>,
    pub byte_len: Option<u64>,
    pub width_px: Option<u32>,
    pub height_px: Option<u32>,
    pub captured_at_ms: Option<i64>,
    pub camera: String,
    pub lens: String,
    /// 星级 0…5
    pub rating: i32,
    /// 旗标：1 留用，0 未标，−1 排除
    pub flag: i32,
    pub color_label: String,
    pub head_recipe_id: Option<RecipeId>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub deleted_at_ms: Option<i64>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 原片筛选条件。全部可选，空条件 = 全部在用原片。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AssetFilter {
    /// 文件名 / 路径 / 相机 / 镜头关键词，空格分隔的每个词都要命中
    pub query: Option<String>,
    pub album_id: Option<String>,
    pub min_rating: Option<i32>,
    pub flag: Option<i32>,
    pub color_label: Option<String>,
    pub scope: TrashScope,
    pub limit: Option<u32>,
    pub offset: u32,
}

/// 相册。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AlbumRecord {
    pub album_id: String,
    pub name: String,
    pub description: String,
    pub sort_order: i64,
    pub item_count: u64,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub deleted_at_ms: Option<i64>,
    #[serde(flatten)]
    pub extra: Extra,
}

const ASSET_COLS: &str = "a.asset_id, a.file_name, \
    (SELECT path FROM locations l WHERE l.asset_id = a.asset_id ORDER BY seen_at_ms DESC, location_id DESC LIMIT 1), \
    a.byte_len, a.width_px, a.height_px, a.captured_at_ms, a.camera, a.lens, a.rating, a.flag, a.color_label, \
    a.head_recipe_id, a.created_at_ms, a.updated_at_ms, a.deleted_at_ms, a.extra_json";

fn asset_from_row(r: &Row<'_>) -> rusqlite::Result<AssetRecord> {
    Ok(AssetRecord {
        asset_id: AssetId::new(r.get::<_, String>(0)?),
        file_name: r.get(1)?,
        path: r.get(2)?,
        byte_len: r.get::<_, Option<i64>>(3)?.map(|v| v as u64),
        width_px: r.get(4)?,
        height_px: r.get(5)?,
        captured_at_ms: r.get(6)?,
        camera: r.get(7)?,
        lens: r.get(8)?,
        rating: r.get(9)?,
        flag: r.get(10)?,
        color_label: r.get(11)?,
        head_recipe_id: r.get::<_, Option<String>>(12)?.map(RecipeId::new),
        created_at_ms: r.get(13)?,
        updated_at_ms: r.get(14)?,
        deleted_at_ms: r.get(15)?,
        extra: extra_from_json(&r.get::<_, String>(16)?),
    })
}

/// 边读边算原片的 BLAKE3 身份（只读打开，绝不写原片）。
pub(crate) fn hash_file(path: &Path) -> Result<(AssetId, u64)> {
    let mut file = std::fs::File::open(path).map_err(|e| AlbaError::io(path, e))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf).map_err(|e| AlbaError::io(path, e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((AssetId::from_hash(hasher.finalize()), total))
}

impl Catalog {
    /// 登记一张原片（只读算哈希）；旁边有 `.alba.json` 侧车就一并读进配方树。
    pub fn import_file(&mut self, path: &Path) -> Result<AssetRecord> {
        let (asset_id, byte_len) = hash_file(path)?;
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.ensure_asset(&asset_id, &file_name, Some(byte_len))?;
        self.record_location(&asset_id, path)?;
        let sidecar = crate::sidecar_path_for(path);
        if sidecar.exists() {
            self.apply_sidecar_file_as(&sidecar, Some(&asset_id))?;
        }
        self.asset(&asset_id)
    }

    /// 登记一个文件夹里（不递归）扩展名匹配的原片；扩展名不分大小写，空列表 = 全部文件。
    pub fn import_dir(&mut self, dir: &Path, extensions: &[&str]) -> Result<Vec<AssetRecord>> {
        self.import_dir_with_info(dir, extensions, |_| None)
    }

    /// 宿主提供 RAW 元数据探针。无法识别的文件仍可登记并保留旧的拍摄信息。
    pub fn import_dir_with_info(
        &mut self,
        dir: &Path,
        extensions: &[&str],
        probe: impl Fn(&Path) -> Option<(alba_model::RawInfo, Option<i64>)>,
    ) -> Result<Vec<AssetRecord>> {
        let mut out = Vec::new();
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| AlbaError::io(dir, e))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file())
            .collect();
        entries.sort();
        for path in entries {
            let name = path.to_string_lossy().to_lowercase();
            if name.ends_with(crate::SIDECAR_SUFFIX) {
                continue;
            }
            let ext = path
                .extension()
                .map(|e| e.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if extensions.is_empty() || extensions.iter().any(|x| x.eq_ignore_ascii_case(&ext)) {
                let mut asset = self.import_file(&path)?;
                if let Some((info, time)) = probe(&path) {
                    self.set_asset_info(
                        &asset.asset_id,
                        Some(info.width),
                        Some(info.height),
                        time,
                        (!info.model.is_empty()).then_some(info.model.as_str()),
                        info.lens.as_deref(),
                    )?;
                    asset = self.asset(&asset.asset_id)?;
                }
                out.push(asset);
            }
        }
        Ok(out)
    }

    /// 没有就建一条最简原片记录；已有则补文件名与大小。
    pub(crate) fn ensure_asset(
        &self,
        asset_id: &AssetId,
        file_name: &str,
        byte_len: Option<u64>,
    ) -> Result<()> {
        let now = now_ms();
        self.conn
            .execute(
                "INSERT INTO assets (asset_id, file_name, byte_len, created_at_ms, updated_at_ms)
                 VALUES (?1, ?2, ?3, ?4, ?4)
                 ON CONFLICT(asset_id) DO UPDATE SET
                    file_name = CASE WHEN ?2 <> '' THEN ?2 ELSE file_name END,
                    byte_len = COALESCE(?3, byte_len)",
                params![
                    asset_id.as_str(),
                    file_name,
                    byte_len.map(|v| v as i64),
                    now
                ],
            )
            .map_err(store_err)?;
        Ok(())
    }

    pub(crate) fn record_location(&self, asset_id: &AssetId, path: &Path) -> Result<()> {
        let text = path.to_string_lossy();
        self.conn
            .execute(
                "INSERT INTO locations (asset_id, path, seen_at_ms) VALUES (?1, ?2, ?3)
                 ON CONFLICT(path) DO UPDATE SET asset_id = ?1, seen_at_ms = ?3, missing_since_ms = NULL",
                params![asset_id.as_str(), text.as_ref(), now_ms()],
            )
            .map_err(store_err)?;
        Ok(())
    }

    /// 读一张原片记录（回收站里的也能读）。
    pub fn asset(&self, asset_id: &AssetId) -> Result<AssetRecord> {
        self.conn
            .query_row(
                &format!("SELECT {ASSET_COLS} FROM assets a WHERE a.asset_id = ?1"),
                [asset_id.as_str()],
                asset_from_row,
            )
            .optional()
            .map_err(store_err)?
            .ok_or_else(|| AlbaError::NotFound(format!("找不到照片：{asset_id}")))
    }

    /// 按条件列原片，按拍摄时间、登记时间排序。
    pub fn assets(&self, filter: &AssetFilter) -> Result<Vec<AssetRecord>> {
        let mut sql = format!(
            "SELECT {ASSET_COLS} FROM assets a WHERE {}",
            filter.scope.sql("a.deleted_at_ms")
        );
        let mut args: Vec<SqlValue> = Vec::new();
        if let Some(query) = filter.query.as_deref() {
            for term in like_terms(query) {
                sql.push_str(
                    " AND (a.file_name LIKE ? ESCAPE '\\' OR a.camera LIKE ? ESCAPE '\\' OR a.lens LIKE ? ESCAPE '\\' \
                     OR a.color_label LIKE ? ESCAPE '\\' OR a.extra_json LIKE ? ESCAPE '\\' \
                     OR EXISTS (SELECT 1 FROM locations l WHERE l.asset_id = a.asset_id AND l.path LIKE ? ESCAPE '\\'))",
                );
                for _ in 0..6 {
                    args.push(SqlValue::Text(term.clone()));
                }
            }
        }
        if let Some(album) = filter.album_id.as_deref() {
            sql.push_str(
                " AND EXISTS (SELECT 1 FROM album_items i WHERE i.asset_id = a.asset_id AND i.album_id = ?)",
            );
            args.push(SqlValue::Text(album.to_owned()));
        }
        if let Some(min) = filter.min_rating {
            sql.push_str(" AND a.rating >= ?");
            args.push(SqlValue::Integer(min.into()));
        }
        if let Some(flag) = filter.flag {
            sql.push_str(" AND a.flag = ?");
            args.push(SqlValue::Integer(flag.into()));
        }
        if let Some(label) = filter.color_label.as_deref() {
            sql.push_str(" AND a.color_label = ?");
            args.push(SqlValue::Text(label.to_owned()));
        }
        sql.push_str(" ORDER BY COALESCE(a.captured_at_ms, a.created_at_ms), a.asset_id");
        sql.push_str(&format!(
            " LIMIT {} OFFSET {}",
            filter.limit.map(i64::from).unwrap_or(-1),
            filter.offset
        ));
        let mut stmt = self.conn.prepare(&sql).map_err(store_err)?;
        let rows = stmt
            .query_map(params_from_iter(args), asset_from_row)
            .map_err(store_err)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(store_err)?;
        Ok(rows)
    }

    /// 改星级、旗标、色标（`None` 不动）。会同步侧车。
    pub fn set_asset_marks(
        &mut self,
        asset_id: &AssetId,
        rating: Option<i32>,
        flag: Option<i32>,
        color_label: Option<&str>,
    ) -> Result<AssetRecord> {
        let n = self
            .conn
            .execute(
                "UPDATE assets SET rating = COALESCE(?2, rating), flag = COALESCE(?3, flag),
                 color_label = COALESCE(?4, color_label), updated_at_ms = ?5 WHERE asset_id = ?1",
                params![asset_id.as_str(), rating, flag, color_label, now_ms()],
            )
            .map_err(store_err)?;
        if n == 0 {
            return Err(AlbaError::NotFound(format!("找不到照片：{asset_id}")));
        }
        self.sync_change(
            asset_id,
            None,
            [rating.is_some(), flag.is_some(), color_label.is_some()],
            false,
        )?;
        self.asset(asset_id)
    }

    /// 补拍摄信息（尺寸、时间、相机、镜头），`None` 不动。
    pub fn set_asset_info(
        &mut self,
        asset_id: &AssetId,
        width_px: Option<u32>,
        height_px: Option<u32>,
        captured_at_ms: Option<i64>,
        camera: Option<&str>,
        lens: Option<&str>,
    ) -> Result<()> {
        self.conn
            .execute(
                "UPDATE assets SET width_px = COALESCE(?2, width_px), height_px = COALESCE(?3, height_px),
                 captured_at_ms = COALESCE(?4, captured_at_ms), camera = COALESCE(?5, camera),
                 lens = COALESCE(?6, lens), updated_at_ms = ?7 WHERE asset_id = ?1",
                params![asset_id.as_str(), width_px, height_px, captured_at_ms, camera, lens, now_ms()],
            )
            .map_err(store_err)?;
        Ok(())
    }

    /// 原片移进回收站（原片文件不动，只是图库里不显示）。
    pub fn trash_asset(&mut self, asset_id: &AssetId) -> Result<()> {
        self.conn
            .execute(
                "UPDATE assets SET deleted_at_ms = ?2, updated_at_ms = ?2 WHERE asset_id = ?1",
                params![asset_id.as_str(), now_ms()],
            )
            .map_err(store_err)?;
        Ok(())
    }

    pub fn restore_asset(&mut self, asset_id: &AssetId) -> Result<()> {
        self.conn
            .execute(
                "UPDATE assets SET deleted_at_ms = NULL, updated_at_ms = ?2 WHERE asset_id = ?1",
                params![asset_id.as_str(), now_ms()],
            )
            .map_err(store_err)?;
        Ok(())
    }

    /// 一张原片登记过的全部路径（新的在前）。
    pub fn asset_locations(&self, asset_id: &AssetId) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT path FROM locations WHERE asset_id = ?1 ORDER BY seen_at_ms DESC, location_id DESC")
            .map_err(store_err)?;
        let rows = stmt
            .query_map([asset_id.as_str()], |r| r.get(0))
            .map_err(store_err)?
            .collect::<rusqlite::Result<Vec<String>>>()
            .map_err(store_err)?;
        Ok(rows)
    }

    // ---------- 相册 ----------

    /// 新建相册（可重名）。
    pub fn create_album(&mut self, name: &str, description: &str) -> Result<AlbumRecord> {
        let id = new_id("alb");
        let now = now_ms();
        self.conn
            .execute(
                "INSERT INTO albums (album_id, name, description, created_at_ms, updated_at_ms) VALUES (?1, ?2, ?3, ?4, ?4)",
                params![id, name, description, now],
            )
            .map_err(store_err)?;
        self.album(&id)
    }

    pub fn album(&self, album_id: &str) -> Result<AlbumRecord> {
        self.conn
            .query_row(
                "SELECT album_id, name, description, sort_order,
                    (SELECT COUNT(*) FROM album_items i WHERE i.album_id = albums.album_id),
                    created_at_ms, updated_at_ms, deleted_at_ms, extra_json
                 FROM albums WHERE album_id = ?1",
                [album_id],
                album_from_row,
            )
            .optional()
            .map_err(store_err)?
            .ok_or_else(|| AlbaError::NotFound(format!("相册 {album_id}")))
    }

    pub fn albums(&self, scope: TrashScope) -> Result<Vec<AlbumRecord>> {
        let sql = format!(
            "SELECT album_id, name, description, sort_order,
                (SELECT COUNT(*) FROM album_items i WHERE i.album_id = albums.album_id),
                created_at_ms, updated_at_ms, deleted_at_ms, extra_json
             FROM albums WHERE {} ORDER BY sort_order, created_at_ms, album_id",
            scope.sql("deleted_at_ms")
        );
        let mut stmt = self.conn.prepare(&sql).map_err(store_err)?;
        let rows = stmt
            .query_map([], album_from_row)
            .map_err(store_err)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(store_err)?;
        Ok(rows)
    }

    /// 改名、改说明、改排序（`None` 不动）。
    pub fn update_album(
        &mut self,
        album_id: &str,
        name: Option<&str>,
        description: Option<&str>,
        sort_order: Option<i64>,
    ) -> Result<AlbumRecord> {
        self.conn
            .execute(
                "UPDATE albums SET name = COALESCE(?2, name), description = COALESCE(?3, description),
                 sort_order = COALESCE(?4, sort_order), updated_at_ms = ?5 WHERE album_id = ?1",
                params![album_id, name, description, sort_order, now_ms()],
            )
            .map_err(store_err)?;
        self.album(album_id)
    }

    pub fn trash_album(&mut self, album_id: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE albums SET deleted_at_ms = ?2, updated_at_ms = ?2 WHERE album_id = ?1",
                params![album_id, now_ms()],
            )
            .map_err(store_err)?;
        Ok(())
    }

    pub fn restore_album(&mut self, album_id: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE albums SET deleted_at_ms = NULL, updated_at_ms = ?2 WHERE album_id = ?1",
                params![album_id, now_ms()],
            )
            .map_err(store_err)?;
        Ok(())
    }

    /// 把原片放进相册（已在里面的不重复），排在末尾。
    pub fn add_to_album(&mut self, album_id: &str, asset_ids: &[AssetId]) -> Result<()> {
        let tx = self.conn.transaction().map_err(store_err)?;
        let mut pos: i64 = tx
            .query_row(
                "SELECT COALESCE(MAX(position), -1) FROM album_items WHERE album_id = ?1",
                [album_id],
                |r| r.get(0),
            )
            .map_err(store_err)?;
        let now = now_ms();
        for id in asset_ids {
            pos += 1;
            tx.execute(
                "INSERT OR IGNORE INTO album_items (album_id, asset_id, position, added_at_ms) VALUES (?1, ?2, ?3, ?4)",
                params![album_id, id.as_str(), pos, now],
            )
            .map_err(store_err)?;
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }

    /// 把原片移出相册（原片本身不动）。
    pub fn remove_from_album(&mut self, album_id: &str, asset_ids: &[AssetId]) -> Result<()> {
        for id in asset_ids {
            self.conn
                .execute(
                    "DELETE FROM album_items WHERE album_id = ?1 AND asset_id = ?2",
                    params![album_id, id.as_str()],
                )
                .map_err(store_err)?;
        }
        Ok(())
    }
}

fn album_from_row(r: &Row<'_>) -> rusqlite::Result<AlbumRecord> {
    Ok(AlbumRecord {
        album_id: r.get(0)?,
        name: r.get(1)?,
        description: r.get(2)?,
        sort_order: r.get(3)?,
        item_count: r.get::<_, i64>(4)? as u64,
        created_at_ms: r.get(5)?,
        updated_at_ms: r.get(6)?,
        deleted_at_ms: r.get(7)?,
        extra: extra_from_json(&r.get::<_, String>(8)?),
    })
}
