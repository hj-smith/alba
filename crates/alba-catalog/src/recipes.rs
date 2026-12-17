//! 配方版本库：分支树、当前版本、回收站。实现 [`alba_model::RevisionStore`]。

use alba_model::{AlbaEditRecipe, AlbaError, AssetId, RecipeId, Result, RevisionStore};
use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::Catalog;
use crate::util::{json_merge_patch, new_id, now_ms, store_err};

/// 分支树上的一个节点（不含配方正文，画树用）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RevisionNode {
    pub recipe_id: RecipeId,
    pub parent_recipe_id: Option<RecipeId>,
    pub label: String,
    pub author: String,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub deleted_at_ms: Option<i64>,
    pub is_head: bool,
}

impl Catalog {
    /// 写入一版配方，`created_at_ms` 给定时用它（侧车重建保持原顺序）。
    pub(crate) fn upsert_recipe(
        &self,
        recipe: &AlbaEditRecipe,
        created_at_ms: Option<i64>,
        deleted_at_ms: Option<i64>,
    ) -> Result<()> {
        let json = recipe.to_json()?;
        let now = now_ms();
        let created = created_at_ms
            .or(Some(recipe.provenance.created_at_ms).filter(|v| *v > 0))
            .unwrap_or(now);
        // 同一配方主键已属于另一张照片：拒绝改写，绝不把别人的版本挪过来（串片）
        if let Some(owner) = self.recipe_owner(&recipe.recipe_id)?
            && owner != recipe.asset_id
        {
            return Err(AlbaError::Store(format!(
                "配方 {} 已属于照片 {owner}，不能再写给照片 {}；请用新的配方编号",
                recipe.recipe_id, recipe.asset_id
            )));
        }
        self.ensure_asset(&recipe.asset_id, "", None)?;
        self.conn
            .execute(
                "INSERT INTO recipes (recipe_id, asset_id, parent_recipe_id, label, author, recipe_json,
                    created_at_ms, updated_at_ms, deleted_at_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                 ON CONFLICT(recipe_id) DO UPDATE SET parent_recipe_id = ?3, label = ?4,
                    author = ?5, recipe_json = ?6, updated_at_ms = ?8
                 WHERE recipes.asset_id = ?2",
                params![
                    recipe.recipe_id.as_str(),
                    recipe.asset_id.as_str(),
                    recipe.parent_recipe_id.as_ref().map(RecipeId::as_str),
                    recipe.label,
                    recipe.provenance.author.as_str(),
                    json,
                    created,
                    now,
                    deleted_at_ms,
                ],
            )
            .map_err(store_err)?;
        // 这张照片还没有当前版本时，第一版自动成为当前版本
        self.conn
            .execute(
                "UPDATE assets SET head_recipe_id = ?2 WHERE asset_id = ?1 AND head_recipe_id IS NULL",
                params![recipe.asset_id.as_str(), recipe.recipe_id.as_str()],
            )
            .map_err(store_err)?;
        Ok(())
    }

    /// 配方主键当前属于哪张照片（没有则 `None`）。
    pub fn recipe_owner(&self, recipe_id: &RecipeId) -> Result<Option<AssetId>> {
        self.conn
            .query_row(
                "SELECT asset_id FROM recipes WHERE recipe_id = ?1",
                [recipe_id.as_str()],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .map_err(store_err)
            .map(|v| v.map(AssetId::new))
    }

    fn recipe_asset(&self, recipe_id: &RecipeId) -> Result<AssetId> {
        self.conn
            .query_row(
                "SELECT asset_id FROM recipes WHERE recipe_id = ?1",
                [recipe_id.as_str()],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .map_err(store_err)?
            .map(AssetId::new)
            .ok_or_else(|| AlbaError::NotFound(format!("配方 {recipe_id}")))
    }

    /// 整棵分支树（含回收站里的节点，`deleted_at_ms` 标出），按创建先后排。
    pub fn revision_tree(&self, asset_id: &AssetId) -> Result<Vec<RevisionNode>> {
        let head = self.head(asset_id)?;
        let mut stmt = self
            .conn
            .prepare(
                "SELECT recipe_id, parent_recipe_id, label, author, created_at_ms, updated_at_ms, deleted_at_ms
                 FROM recipes WHERE asset_id = ?1 ORDER BY created_at_ms, recipe_id",
            )
            .map_err(store_err)?;
        let rows = stmt
            .query_map([asset_id.as_str()], |r| {
                let recipe_id = RecipeId::new(r.get::<_, String>(0)?);
                Ok(RevisionNode {
                    is_head: head.as_ref() == Some(&recipe_id),
                    recipe_id,
                    parent_recipe_id: r.get::<_, Option<String>>(1)?.map(RecipeId::new),
                    label: r.get(2)?,
                    author: r.get(3)?,
                    created_at_ms: r.get(4)?,
                    updated_at_ms: r.get(5)?,
                    deleted_at_ms: r.get(6)?,
                })
            })
            .map_err(store_err)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(store_err)?;
        Ok(rows)
    }

    /// 回收站里的配方。
    pub fn trashed_revisions(&self, asset_id: &AssetId) -> Result<Vec<AlbaEditRecipe>> {
        self.recipes_where(asset_id, "deleted_at_ms IS NOT NULL")
    }

    fn recipes_where(&self, asset_id: &AssetId, cond: &str) -> Result<Vec<AlbaEditRecipe>> {
        let mut stmt = self
            .conn
            .prepare(&format!(
                "SELECT recipe_json FROM recipes WHERE asset_id = ?1 AND {cond} ORDER BY created_at_ms, recipe_id"
            ))
            .map_err(store_err)?;
        let texts = stmt
            .query_map([asset_id.as_str()], |r| r.get::<_, String>(0))
            .map_err(store_err)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(store_err)?;
        texts
            .iter()
            .map(|t| AlbaEditRecipe::from_json(t).map_err(Into::into))
            .collect()
    }

    /// 给一张原片建根版本（中性显影），并设为当前版本。
    pub fn create_root_recipe(
        &mut self,
        asset_id: &AssetId,
        label: &str,
    ) -> Result<AlbaEditRecipe> {
        let mut recipe = AlbaEditRecipe::new(asset_id.clone(), RecipeId::new(new_id("rcp")));
        recipe.label = label.to_owned();
        recipe.provenance.created_at_ms = now_ms();
        self.save(&recipe)?;
        Ok(recipe)
    }

    /// 从任一版分出新支（内容照抄，可附带合并补丁），返回新版本。
    pub fn branch_recipe(
        &mut self,
        from: &RecipeId,
        label: Option<&str>,
        patch: Option<&Value>,
        set_head: bool,
    ) -> Result<AlbaEditRecipe> {
        let parent = self.load(from)?;
        let mut child = parent.branch(RecipeId::new(new_id("rcp")));
        if let Some(label) = label {
            child.label = label.to_owned();
        }
        child.provenance.created_at_ms = now_ms();
        if let Some(patch) = patch {
            child = apply_patch(&child, patch)?;
        }
        self.save(&child)?;
        if set_head {
            self.set_head(&child.asset_id, &child.recipe_id)?;
        }
        Ok(child)
    }

    /// 按 JSON Merge Patch 改一版配方的任意字段（白盒参数、局部滤镜、蒙版、LUT、未知扩展字段）。
    /// `recipe_id` / `asset_id` / `parent_recipe_id` 不随补丁改变。
    pub fn patch_recipe(&mut self, recipe_id: &RecipeId, patch: &Value) -> Result<AlbaEditRecipe> {
        let current = self.load(recipe_id)?;
        let next = apply_patch(&current, patch)?;
        self.save(&next)?;
        Ok(next)
    }
}

fn apply_patch(recipe: &AlbaEditRecipe, patch: &Value) -> Result<AlbaEditRecipe> {
    let mut doc = serde_json::to_value(recipe)?;
    json_merge_patch(&mut doc, patch);
    let mut next: AlbaEditRecipe = serde_json::from_value(doc)?;
    next.recipe_id = recipe.recipe_id.clone();
    next.asset_id = recipe.asset_id.clone();
    next.parent_recipe_id = recipe.parent_recipe_id.clone();
    Ok(next)
}

impl RevisionStore for Catalog {
    fn save(&mut self, recipe: &AlbaEditRecipe) -> Result<()> {
        self.upsert_recipe(recipe, None, None)?;
        self.sync_change(&recipe.asset_id, Some(&recipe.recipe_id), [false; 3], false)
    }

    fn load(&self, recipe_id: &RecipeId) -> Result<AlbaEditRecipe> {
        let text: String = self
            .conn
            .query_row(
                "SELECT recipe_json FROM recipes WHERE recipe_id = ?1",
                [recipe_id.as_str()],
                |r| r.get(0),
            )
            .optional()
            .map_err(store_err)?
            .ok_or_else(|| AlbaError::NotFound(format!("配方 {recipe_id}")))?;
        Ok(AlbaEditRecipe::from_json(&text)?)
    }

    fn revisions(&self, asset_id: &AssetId) -> Result<Vec<AlbaEditRecipe>> {
        self.recipes_where(asset_id, "deleted_at_ms IS NULL")
    }

    fn head(&self, asset_id: &AssetId) -> Result<Option<RecipeId>> {
        Ok(self
            .conn
            .query_row(
                "SELECT head_recipe_id FROM assets WHERE asset_id = ?1",
                [asset_id.as_str()],
                |r| r.get::<_, Option<String>>(0),
            )
            .optional()
            .map_err(store_err)?
            .flatten()
            .map(RecipeId::new))
    }

    fn set_head(&mut self, asset_id: &AssetId, recipe_id: &RecipeId) -> Result<()> {
        self.conn
            .execute(
                "UPDATE assets SET head_recipe_id = ?2, updated_at_ms = ?3 WHERE asset_id = ?1",
                params![asset_id.as_str(), recipe_id.as_str(), now_ms()],
            )
            .map_err(store_err)?;
        self.sync_sidecar(asset_id)
    }

    fn trash(&mut self, recipe_id: &RecipeId) -> Result<()> {
        let asset_id = self.recipe_asset(recipe_id)?;
        self.conn
            .execute(
                "UPDATE recipes SET deleted_at_ms = ?2 WHERE recipe_id = ?1",
                params![recipe_id.as_str(), now_ms()],
            )
            .map_err(store_err)?;
        // 当前版本被删：改指向它的上一版（还在用的），否则最新一版在用的
        if self.head(&asset_id)?.as_ref() == Some(recipe_id) {
            let next: Option<String> = self
                .conn
                .query_row(
                    "SELECT COALESCE(
                        (SELECT p.recipe_id FROM recipes c JOIN recipes p ON p.recipe_id = c.parent_recipe_id
                          WHERE c.recipe_id = ?2 AND p.deleted_at_ms IS NULL),
                        (SELECT recipe_id FROM recipes WHERE asset_id = ?1 AND deleted_at_ms IS NULL
                          ORDER BY created_at_ms DESC, recipe_id DESC LIMIT 1))",
                    params![asset_id.as_str(), recipe_id.as_str()],
                    |r| r.get(0),
                )
                .map_err(store_err)?;
            self.conn
                .execute(
                    "UPDATE assets SET head_recipe_id = ?2 WHERE asset_id = ?1",
                    params![asset_id.as_str(), next],
                )
                .map_err(store_err)?;
        }
        self.sync_change(&asset_id, Some(recipe_id), [false; 3], true)
    }

    fn restore(&mut self, recipe_id: &RecipeId) -> Result<()> {
        let asset_id = self.recipe_asset(recipe_id)?;
        self.conn
            .execute(
                "UPDATE recipes SET deleted_at_ms = NULL WHERE recipe_id = ?1",
                [recipe_id.as_str()],
            )
            .map_err(store_err)?;
        self.conn
            .execute(
                "UPDATE assets SET head_recipe_id = ?2 WHERE asset_id = ?1 AND head_recipe_id IS NULL",
                params![asset_id.as_str(), recipe_id.as_str()],
            )
            .map_err(store_err)?;
        self.sync_change(&asset_id, Some(recipe_id), [false; 3], true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn branch_tree_head_trash_restore() {
        let mut cat = Catalog::open_in_memory().unwrap();
        let asset = AssetId::new("a1");
        let root = cat.create_root_recipe(&asset, "原始").unwrap();
        assert_eq!(cat.head(&asset).unwrap(), Some(root.recipe_id.clone()));

        let b1 = cat
            .branch_recipe(
                &root.recipe_id,
                Some("暖调"),
                Some(&json!({"global": {"exposure_ev": 0.5}})),
                true,
            )
            .unwrap();
        let b2 = cat
            .branch_recipe(&root.recipe_id, Some("暖调"), None, false)
            .unwrap();
        let b11 = cat.branch_recipe(&b1.recipe_id, None, None, false).unwrap();
        assert_eq!(b1.global.exposure_ev, 0.5);
        assert_eq!(b11.parent_recipe_id, Some(b1.recipe_id.clone()));
        assert_eq!(b11.global.exposure_ev, 0.5);
        assert_eq!(b2.label, "暖调", "重名分支照样建");
        assert_eq!(cat.revisions(&asset).unwrap().len(), 4);

        cat.trash(&b1.recipe_id).unwrap();
        assert_eq!(
            cat.head(&asset).unwrap(),
            Some(root.recipe_id.clone()),
            "当前版本删了退回父版本"
        );
        assert_eq!(cat.revisions(&asset).unwrap().len(), 3);
        assert_eq!(cat.trashed_revisions(&asset).unwrap().len(), 1);
        cat.restore(&b1.recipe_id).unwrap();
        assert_eq!(cat.revisions(&asset).unwrap().len(), 4);

        let tree = cat.revision_tree(&asset).unwrap();
        assert_eq!(tree.len(), 4);
        assert!(tree.iter().any(|n| n.is_head));
    }

    #[test]
    fn patch_keeps_identity_and_unknown_fields() {
        let mut cat = Catalog::open_in_memory().unwrap();
        let asset = AssetId::new("a2");
        let root = cat.create_root_recipe(&asset, "").unwrap();
        let patched = cat
            .patch_recipe(
                &root.recipe_id,
                &json!({
                    "recipe_id": "改不掉",
                    "global": {"contrast": 12.0, "tone_curve": {"luma": [[0.0, 0.0], [0.5, 0.6], [1.0, 1.0]]}, "未来字段": 1},
                    "luts": [{"id": "l1", "source": "D:/a.cube", "strength": 0.4}],
                    "新键": {"x": 1}
                }),
            )
            .unwrap();
        assert_eq!(patched.recipe_id, root.recipe_id);
        assert_eq!(patched.global.contrast, 12.0);
        assert_eq!(patched.luts[0].strength, 0.4);
        assert_eq!(patched.extra["新键"], json!({"x": 1}));
        assert_eq!(patched.global.extra["未来字段"], json!(1));
        let back = cat.load(&root.recipe_id).unwrap();
        assert_eq!(back, patched);
    }
}
