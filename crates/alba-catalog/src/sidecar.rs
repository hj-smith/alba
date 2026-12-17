//! `.alba.json` 侧车：每张原片旁一份，装这张照片的全部配方（含回收站）与星级旗标。
//!
//! 写法：同目录临时文件 → `sync_all` 刷盘 → 原子改名覆盖；原片本身只读，绝不打开写。
//! 数据库丢了，[`Catalog::rebuild_from_sidecars`] 从侧车把配方树原样重建。

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};

use alba_model::{AlbaEditRecipe, AlbaError, AssetId, Extra, RecipeId, Result, RevisionStore};
use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::Catalog;
use crate::util::{extra_from_json, extra_to_json, new_id, now_ms, store_err};

/// 侧车文件名后缀：`DSC_0001.NEF` → `DSC_0001.NEF.alba.json`。
pub const SIDECAR_SUFFIX: &str = ".alba.json";

/// 侧车格式版本。
pub const SIDECAR_VERSION: u32 = 1;

/// 原片路径对应的侧车路径。
pub fn sidecar_path_for(raw_path: &Path) -> PathBuf {
    let mut name = raw_path.as_os_str().to_owned();
    name.push(SIDECAR_SUFFIX);
    PathBuf::from(name)
}

/// 侧车文件内容。缺字段取默认，未知字段进 `extra` 原样写回。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SidecarFile {
    pub alba_sidecar: u32,
    pub asset_id: AssetId,
    pub file_name: String,
    pub head_recipe_id: Option<RecipeId>,
    pub rating: i32,
    pub flag: i32,
    pub color_label: String,
    /// 全部配方（在用与回收站里的都在），按创建先后
    pub recipes: Vec<AlbaEditRecipe>,
    /// 回收站：配方号 → 删除时间（Unix 毫秒）
    pub trashed: BTreeMap<String, i64>,
    /// 配方号 → 创建时间（Unix 毫秒），重建时保持原顺序
    pub created_at_ms: BTreeMap<String, i64>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for SidecarFile {
    fn default() -> Self {
        Self {
            alba_sidecar: SIDECAR_VERSION,
            asset_id: AssetId::default(),
            file_name: String::new(),
            head_recipe_id: None,
            rating: 0,
            flag: 0,
            color_label: String::new(),
            recipes: Vec::new(),
            trashed: BTreeMap::new(),
            created_at_ms: BTreeMap::new(),
            extra: Extra::new(),
        }
    }
}

/// 从侧车重建图库的结果。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SidecarRebuildReport {
    pub sidecars_found: usize,
    pub assets: usize,
    pub recipes: usize,
    pub trashed_recipes: usize,
    /// 读不了的侧车：（路径，原因）
    pub failures: Vec<(String, String)>,
    pub elapsed_ms: u128,
}

/// 原子写文件：同目录临时文件 → 刷盘 → 改名覆盖。
pub struct SidecarLock {
    path: PathBuf,
    _handle: std::fs::File,
}
impl Drop for SidecarLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// 所有读改写都持有同一目录中的锁，陈旧锁还须通过内核排他锁验证无人持有。
pub fn lock_sidecar(sidecar: &Path) -> Result<SidecarLock> {
    use std::{
        fs::OpenOptions,
        io::ErrorKind,
        time::{Duration, Instant},
    };
    let mut name = sidecar.as_os_str().to_owned();
    name.push(".lock");
    let path = PathBuf::from(name);
    let start = Instant::now();
    let mut delay = Duration::from_millis(4);
    loop {
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(f) => {
                let guard = SidecarLock { path, _handle: f };
                guard
                    ._handle
                    .lock()
                    .map_err(|e| AlbaError::io(&guard.path, e))?;
                return Ok(guard);
            }
            Err(e)
                if e.kind() == ErrorKind::AlreadyExists
                    || (cfg!(windows)
                        && e.kind() == ErrorKind::PermissionDenied
                        && path.exists()) =>
            {
                if let Ok(f) = OpenOptions::new().read(true).write(true).open(&path)
                    && f.metadata()
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| t.elapsed().ok())
                        .is_some_and(|age| age > Duration::from_secs(60))
                    && f.try_lock().is_ok()
                    && std::fs::remove_file(&path).is_ok()
                {
                    continue;
                }
                let remaining = Duration::from_secs(8).saturating_sub(start.elapsed());
                if remaining.is_zero() {
                    return Err(AlbaError::io(
                        &path,
                        std::io::Error::new(ErrorKind::TimedOut, "等待侧车锁超过 8 秒"),
                    ));
                }
                std::thread::sleep(delay.min(remaining));
                delay = (delay * 2).min(Duration::from_millis(128));
            }
            Err(e) => return Err(AlbaError::io(&path, e)),
        }
    }
}

impl SidecarFile {
    /// 早期单配方使用原始文件名占位，无内容指纹。只接受与实际文件名完全相同的占位。
    pub fn conflicting_asset(&self, raw_name: &str, expected: &AssetId) -> Option<&AssetId> {
        std::iter::once(&self.asset_id)
            .chain(self.recipes.iter().map(|r| &r.asset_id))
            .find(|id| !id.as_str().is_empty() && *id != expected && id.as_str() != raw_name)
    }
}

impl SidecarLock {
    /// 锁内读取。原片或任一分支归属冲突就整份隔离，保留原始字节及之前的备份。
    pub fn read_for_asset(&self, asset: &AssetId) -> Result<Option<SidecarFile>> {
        let file = match read_sidecar(&self.path.with_extension("")) {
            Ok(f) => f,
            Err(AlbaError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        let path = self.path.with_extension("");
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix(SIDECAR_SUFFIX))
            .unwrap_or_default();
        if let Some(id) = file.conflicting_asset(name, asset) {
            let tag: String = id
                .as_str()
                .chars()
                .filter(char::is_ascii_alphanumeric)
                .take(8)
                .collect();
            let mut seq = 0;
            loop {
                let suffix = if seq == 0 {
                    String::new()
                } else {
                    format!(".{seq}")
                };
                let mut backup = path.with_extension("").into_os_string();
                backup.push(format!(".orphaned.{tag}{suffix}.json"));
                if !Path::new(&backup)
                    .try_exists()
                    .map_err(|e| AlbaError::io(&path, e))?
                {
                    std::fs::rename(&path, backup).map_err(|e| AlbaError::io(&path, e))?;
                    break;
                }
                seq += 1;
            }
            return Ok(None);
        }
        Ok(Some(file))
    }

    pub fn replace(&self, bytes: &[u8]) -> Result<()> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = self.path.with_extension("");
        let mut name = path.as_os_str().to_owned();
        name.push(format!(
            ".tmp.{}.{:?}.{}",
            std::process::id(),
            std::thread::current().id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let tmp = PathBuf::from(name);
        let mut f = std::fs::File::create_new(&tmp).map_err(|e| AlbaError::io(&tmp, e))?;
        let write = || -> std::io::Result<()> {
            f.write_all(bytes)?;
            f.sync_all()?;
            drop(f);
            for n in 0..=7 {
                match std::fs::rename(&tmp, &path) {
                    Err(e)
                        if cfg!(windows)
                            && n < 7
                            && matches!(e.raw_os_error(), Some(5 | 32 | 33)) =>
                    {
                        std::thread::sleep(std::time::Duration::from_millis(2 << n))
                    }
                    result => return result,
                }
            }
            unreachable!()
        };
        write().map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            AlbaError::io(&path, e)
        })
    }
}

pub fn read_sidecar(sidecar: &Path) -> Result<SidecarFile> {
    let text = std::fs::read_to_string(sidecar).map_err(|e| AlbaError::io(sidecar, e))?;
    let raw_val: serde_json::Value = serde_json::from_str(&text)?;
    let file: SidecarFile =
        if raw_val.get("alba_sidecar").is_some() || raw_val.get("recipes").is_some() {
            serde_json::from_value(raw_val)?
        } else if let Ok(single) = serde_json::from_value::<AlbaEditRecipe>(raw_val.clone()) {
            let mut f = SidecarFile {
                asset_id: single.asset_id.clone(),
                file_name: sidecar
                    .file_name()
                    .map(|s| {
                        s.to_string_lossy()
                            .trim_end_matches(SIDECAR_SUFFIX)
                            .to_owned()
                    })
                    .unwrap_or_default(),
                head_recipe_id: Some(single.recipe_id.clone()),
                ..SidecarFile::default()
            };
            f.created_at_ms
                .insert(single.recipe_id.as_str().to_owned(), now_ms());
            f.recipes.push(single);
            f
        } else {
            serde_json::from_value(raw_val)?
        };

    Ok(file)
}
impl Catalog {
    /// 按数据库当前内容生成一张原片的侧车。
    pub fn sidecar_for(&self, asset_id: &AssetId) -> Result<SidecarFile> {
        let asset = self.asset(asset_id)?;
        let mut stmt = self
            .conn
            .prepare(
                "SELECT recipe_id, recipe_json, created_at_ms, deleted_at_ms FROM recipes
                 WHERE asset_id = ?1 ORDER BY created_at_ms, recipe_id",
            )
            .map_err(store_err)?;
        let rows = stmt
            .query_map([asset_id.as_str()], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, Option<i64>>(3)?,
                ))
            })
            .map_err(store_err)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(store_err)?;
        let mut file = SidecarFile {
            asset_id: asset.asset_id.clone(),
            file_name: asset.file_name.clone(),
            head_recipe_id: asset.head_recipe_id.clone(),
            rating: asset.rating,
            flag: asset.flag,
            color_label: asset.color_label.clone(),
            extra: asset.extra.clone(),
            ..SidecarFile::default()
        };
        for (id, json, created, deleted) in rows {
            file.recipes.push(AlbaEditRecipe::from_json(&json)?);
            file.created_at_ms.insert(id.clone(), created);
            if let Some(t) = deleted {
                file.trashed.insert(id, t);
            }
        }
        Ok(file)
    }

    /// 把这张原片的侧车写到它最新登记的位置旁（没登记位置或侧车开关关闭则不写）。
    pub fn sync_sidecar(&self, asset_id: &AssetId) -> Result<()> {
        self.sync_change(asset_id, None, [false; 3], true)
    }
    pub(crate) fn sync_change(
        &self,
        asset_id: &AssetId,
        changed: Option<&RecipeId>,
        marks: [bool; 3],
        head: bool,
    ) -> Result<()> {
        if !self.write_sidecars {
            return Ok(());
        }
        let Some(raw_path) = self.asset_locations(asset_id)?.into_iter().next() else {
            return Ok(());
        };
        let path = sidecar_path_for(Path::new(&raw_path));
        let lock = lock_sidecar(&path)?;
        let db = self.sidecar_for(asset_id)?;
        if crate::assets::hash_file(Path::new(&raw_path))?.0 != *asset_id {
            return Err(AlbaError::Store(format!("原片内容已经变更：{raw_path}")));
        }
        let Some(mut disk) = lock.read_for_asset(asset_id)? else {
            return lock.replace(&serde_json::to_vec_pretty(&db)?);
        };
        disk.asset_id = db.asset_id;
        disk.file_name = db.file_name;
        if marks[0] {
            disk.rating = db.rating;
        }
        if marks[1] {
            disk.flag = db.flag;
        }
        if marks[2] {
            disk.color_label = db.color_label;
        }
        if head {
            disk.head_recipe_id = db.head_recipe_id;
        }
        for (k, v) in db.extra {
            disk.extra.entry(k).or_insert(v);
        }
        for mut r in db.recipes {
            let id = r.recipe_id.to_string();
            let old = disk.recipes.iter_mut().find(|p| p.recipe_id == r.recipe_id);
            if old.is_some() && changed != Some(&r.recipe_id) {
                continue;
            }
            if let Some(old) = old {
                for (k, v) in std::mem::take(&mut old.extra) {
                    r.extra.entry(k).or_insert(v);
                }
                *old = r;
            } else {
                disk.recipes.push(r);
            }
            disk.created_at_ms
                .entry(id.clone())
                .or_insert(db.created_at_ms[&id]);
            if let Some(t) = db.trashed.get(&id) {
                disk.trashed.insert(id, *t);
            } else {
                disk.trashed.remove(&id);
            }
        }
        lock.replace(&serde_json::to_vec_pretty(&disk)?)
    }

    /// 读一份侧车进数据库（配方逐条覆盖为侧车内容，星级旗标、当前版本、未知字段一并恢复；
    /// 兼容读取旧版单条 `AlbaEditRecipe` JSON，确保零数据丢失）。
    pub fn apply_sidecar_file(&mut self, sidecar: &Path) -> Result<SidecarFile> {
        self.apply_sidecar_file_as(sidecar, None)
    }

    /// 读侧车，`canonical` 给定时把侧车里的照片身份统一成原片内容散列（一图只有一条资产）；
    /// 侧车里的配方编号若已被别的照片占用，就按（旧照片, 旧配方）重签全局唯一编号，
    /// 父子关系与当前版本一并改指，并把新编号写回侧车。
    pub(crate) fn apply_sidecar_file_as(
        &mut self,
        sidecar: &Path,
        canonical: Option<&AssetId>,
    ) -> Result<SidecarFile> {
        let lock = lock_sidecar(sidecar)?;
        let mut file = if let Some(id) = canonical {
            match lock.read_for_asset(id)? {
                Some(f) => f,
                None => {
                    let clean = match self.sidecar_for(id) {
                        Ok(f) => f,
                        Err(AlbaError::NotFound(_)) => SidecarFile {
                            asset_id: id.clone(),
                            ..Default::default()
                        },
                        Err(e) => return Err(e),
                    };
                    lock.replace(&serde_json::to_vec_pretty(&clean)?)?;
                    clean
                }
            }
        } else {
            read_sidecar(sidecar)?
        };
        let changed = self.canonicalize_sidecar(&mut file, canonical)?;
        let raw_path = sidecar
            .to_string_lossy()
            .strip_suffix(SIDECAR_SUFFIX)
            .map(PathBuf::from)
            .unwrap_or_else(|| sidecar.with_extension(""));
        self.apply_sidecar(&file, &raw_path)?;
        if changed {
            let text = serde_json::to_string_pretty(&file)?;
            lock.replace(text.as_bytes())?;
        }
        Ok(file)
    }

    /// 统一照片身份并给冲突的配方重签编号；返回是否改动过侧车内容。
    fn canonicalize_sidecar(
        &self,
        file: &mut SidecarFile,
        canonical: Option<&AssetId>,
    ) -> Result<bool> {
        let mut changed = false;
        if let Some(c) = canonical
            && *c != file.asset_id
        {
            file.asset_id = c.clone();
            changed = true;
        }
        let asset = file.asset_id.clone();
        let mut remap: HashMap<String, RecipeId> = HashMap::new();
        for r in &file.recipes {
            if let Some(owner) = self.recipe_owner(&r.recipe_id)?
                && owner != asset
            {
                let tag: String = asset
                    .as_str()
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric())
                    .take(10)
                    .collect();
                let mut id = RecipeId::new(format!("{}-{tag}", r.recipe_id));
                if self.recipe_owner(&id)?.is_some_and(|o| o != asset) {
                    id = RecipeId::new(new_id("rcp"));
                }
                remap.insert(r.recipe_id.as_str().to_owned(), id);
            }
        }
        for r in &mut file.recipes {
            if r.asset_id != asset {
                r.asset_id = asset.clone();
                changed = true;
            }
            if let Some(id) = remap.get(r.recipe_id.as_str()) {
                r.recipe_id = id.clone();
            }
            if let Some(p) = &r.parent_recipe_id
                && let Some(id) = remap.get(p.as_str())
            {
                r.parent_recipe_id = Some(id.clone());
            }
        }
        if !remap.is_empty() {
            changed = true;
            if let Some(h) = &file.head_recipe_id
                && let Some(id) = remap.get(h.as_str())
            {
                file.head_recipe_id = Some(id.clone());
            }
            for map in [&mut file.created_at_ms, &mut file.trashed] {
                let keys: Vec<String> = map.keys().cloned().collect();
                for k in keys {
                    if let Some(id) = remap.get(&k)
                        && let Some(v) = map.remove(&k)
                    {
                        map.insert(id.as_str().to_owned(), v);
                    }
                }
            }
        }
        Ok(changed)
    }

    fn apply_sidecar(&mut self, file: &SidecarFile, raw_path: &Path) -> Result<()> {
        let asset_id = &file.asset_id;
        self.ensure_asset(asset_id, &file.file_name, None)?;
        self.record_location(asset_id, raw_path)?;
        for recipe in &file.recipes {
            let id = recipe.recipe_id.as_str();
            let created = file.created_at_ms.get(id).copied();
            let deleted = file.trashed.get(id).copied();
            self.upsert_recipe(recipe, created, deleted)?;
            self.conn
                .execute(
                    "UPDATE recipes SET deleted_at_ms = ?2 WHERE recipe_id = ?1",
                    params![id, deleted],
                )
                .map_err(store_err)?;
        }
        let extra = if file.extra.is_empty() {
            None
        } else {
            Some(extra_to_json(&file.extra))
        };
        self.conn
            .execute(
                "UPDATE assets SET rating = ?2, flag = ?3, color_label = ?4, head_recipe_id = ?5,
                 extra_json = COALESCE(?6, extra_json), updated_at_ms = ?7 WHERE asset_id = ?1",
                params![
                    asset_id.as_str(),
                    file.rating,
                    file.flag,
                    file.color_label,
                    file.head_recipe_id.as_ref().map(RecipeId::as_str),
                    extra,
                    now_ms()
                ],
            )
            .map_err(store_err)?;
        Ok(())
    }

    /// 递归扫描文件夹里的全部 `.alba.json`，把配方树重建进数据库。坏掉的侧车记进报告，不中断。
    pub fn rebuild_from_sidecars(&mut self, dir: &Path) -> Result<SidecarRebuildReport> {
        let started = std::time::Instant::now();
        let mut found = Vec::new();
        collect_sidecars(dir, &mut found)?;
        found.sort();
        let mut report = SidecarRebuildReport {
            sidecars_found: found.len(),
            ..Default::default()
        };
        self.conn.execute_batch("BEGIN").map_err(store_err)?;
        for path in &found {
            // 原片还在就按内容散列认身份，侧车里写错或旧版的照片编号不会变成第二条资产
            let raw = path
                .to_string_lossy()
                .strip_suffix(SIDECAR_SUFFIX)
                .map(PathBuf::from);
            let canonical = raw
                .filter(|p| p.is_file())
                .and_then(|p| crate::assets::hash_file(&p).ok())
                .map(|(id, _)| id);
            match self.apply_sidecar_file_as(path, canonical.as_ref()) {
                Ok(file) => {
                    report.assets += 1;
                    report.recipes += file.recipes.len();
                    report.trashed_recipes += file.trashed.len();
                }
                Err(e) => report
                    .failures
                    .push((path.to_string_lossy().into_owned(), e.to_string())),
            }
        }
        self.conn.execute_batch("COMMIT").map_err(store_err)?;
        report.elapsed_ms = started.elapsed().as_millis();
        Ok(report)
    }

    /// 一张原片的全部配方（含回收站）——重建校验用。
    pub fn all_revisions_including_trash(&self, asset_id: &AssetId) -> Result<Vec<AlbaEditRecipe>> {
        let mut all = self.revisions(asset_id)?;
        all.extend(self.trashed_revisions(asset_id)?);
        all.sort_by(|a, b| a.recipe_id.cmp(&b.recipe_id));
        Ok(all)
    }

    /// 原片的扩展字段（侧车未知字段在这里原样保存）。
    pub fn asset_extra(&self, asset_id: &AssetId) -> Result<Extra> {
        let text: String = self
            .conn
            .query_row(
                "SELECT extra_json FROM assets WHERE asset_id = ?1",
                [asset_id.as_str()],
                |r| r.get(0),
            )
            .map_err(store_err)?;
        Ok(extra_from_json(&text))
    }
}

fn collect_sidecars(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir).map_err(|e| AlbaError::io(dir, e))? {
        let path = entry.map_err(|e| AlbaError::io(dir, e))?.path();
        if path.is_dir() {
            collect_sidecars(&path, out)?;
        } else if path
            .to_string_lossy()
            .to_lowercase()
            .ends_with(SIDECAR_SUFFIX)
        {
            out.push(path);
        }
    }
    Ok(())
}
