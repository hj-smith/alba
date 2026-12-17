//! 品味记录：A/B（几选一）偏好对与滑块微调差值 Δθ = 用户 − AI。品味引擎从这里读样本。

use alba_model::{
    AlbaEditRecipe, AssetId, Extra, GlobalWhiteboxParams, PreferenceEvent, RecipeId, Result,
    SceneBucket,
};
use rusqlite::{Row, params};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::util::{extra_from_json, new_id, now_ms, store_err, strings_from_json};
use crate::{Catalog, TrashScope};

/// 一次几选一。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComparisonRecord {
    pub comparison_id: String,
    pub scene: SceneBucket,
    pub asset_id: Option<AssetId>,
    pub chosen_recipe_id: RecipeId,
    pub rejected_recipe_ids: Vec<RecipeId>,
    pub chosen: Option<AlbaEditRecipe>,
    pub rejected: Vec<AlbaEditRecipe>,
    pub note: String,
    pub created_at_ms: i64,
    pub deleted_at_ms: Option<i64>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl ComparisonRecord {
    /// 转成品味引擎的偏好事件（缺配方正文时用只有编号的空配方占位）。
    pub fn to_event(&self) -> PreferenceEvent {
        let stub = |id: &RecipeId| {
            AlbaEditRecipe::new(self.asset_id.clone().unwrap_or_default(), id.clone())
        };
        PreferenceEvent {
            id: self.comparison_id.clone(),
            scene: self.scene.clone(),
            chosen: self
                .chosen
                .clone()
                .unwrap_or_else(|| stub(&self.chosen_recipe_id)),
            rejected: if self.rejected.is_empty() {
                self.rejected_recipe_ids.iter().map(stub).collect()
            } else {
                self.rejected.clone()
            },
        }
    }
}

/// 一次滑块微调差值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeltaThetaRecord {
    pub delta_id: String,
    pub scene: SceneBucket,
    pub asset_id: Option<AssetId>,
    pub ai_recipe_id: RecipeId,
    pub user_recipe_id: RecipeId,
    pub ai: GlobalWhiteboxParams,
    pub user: GlobalWhiteboxParams,
    /// 数值字段逐项 用户 − AI（结构与白盒参数相同，非数值字段省略）
    pub delta: Value,
    pub created_at_ms: i64,
    pub deleted_at_ms: Option<i64>,
}

/// 两份 JSON 里同位置的数值逐项相减（b − a），数组按下标，非数值跳过，差为 0 的也保留。
pub(crate) fn numeric_delta(a: &Value, b: &Value) -> Option<Value> {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => Some(Value::from(
            y.as_f64().unwrap_or(0.0) - x.as_f64().unwrap_or(0.0),
        )),
        (Value::Object(ma), Value::Object(mb)) => {
            let out: Map<String, Value> = mb
                .iter()
                .filter_map(|(k, vb)| Some((k.clone(), numeric_delta(ma.get(k)?, vb)?)))
                .collect();
            (!out.is_empty()).then_some(Value::Object(out))
        }
        (Value::Array(xa), Value::Array(xb)) if xa.len() == xb.len() => {
            let out: Vec<Value> = xa
                .iter()
                .zip(xb)
                .map(|(x, y)| numeric_delta(x, y).unwrap_or(Value::Null))
                .collect();
            out.iter()
                .any(|v| !v.is_null())
                .then_some(Value::Array(out))
        }
        _ => None,
    }
}

fn comparison_from_row(r: &Row<'_>) -> rusqlite::Result<ComparisonRecord> {
    Ok(ComparisonRecord {
        comparison_id: r.get(0)?,
        scene: SceneBucket::from_text(&r.get::<_, String>(1)?),
        asset_id: r.get::<_, Option<String>>(2)?.map(AssetId::new),
        chosen_recipe_id: RecipeId::new(r.get::<_, String>(3)?),
        rejected_recipe_ids: strings_from_json(&r.get::<_, String>(4)?)
            .into_iter()
            .map(RecipeId::new)
            .collect(),
        chosen: serde_json::from_str(&r.get::<_, String>(5)?).unwrap_or(None),
        rejected: serde_json::from_str(&r.get::<_, String>(6)?).unwrap_or_default(),
        note: r.get(7)?,
        created_at_ms: r.get(8)?,
        deleted_at_ms: r.get(9)?,
        extra: extra_from_json(&r.get::<_, String>(10)?),
    })
}

impl Catalog {
    /// 记一次几选一（配方正文一并存档，之后配方再改也不影响这条样本）。
    pub fn record_comparison(
        &mut self,
        scene: &SceneBucket,
        asset_id: Option<&AssetId>,
        chosen: &AlbaEditRecipe,
        rejected: &[AlbaEditRecipe],
        note: &str,
    ) -> Result<ComparisonRecord> {
        let id = new_id("cmp");
        let rejected_ids: Vec<&str> = rejected.iter().map(|r| r.recipe_id.as_str()).collect();
        self.conn
            .execute(
                "INSERT INTO comparisons (comparison_id, scene, asset_id, chosen_recipe_id, rejected_recipe_ids_json,
                    chosen_recipe_json, rejected_recipes_json, note, created_at_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    id,
                    scene.as_str(),
                    asset_id.map(AssetId::as_str),
                    chosen.recipe_id.as_str(),
                    serde_json::to_string(&rejected_ids)?,
                    serde_json::to_string(chosen)?,
                    serde_json::to_string(rejected)?,
                    note,
                    now_ms()
                ],
            )
            .map_err(store_err)?;
        self.comparison(&id)
    }

    pub fn comparison(&self, comparison_id: &str) -> Result<ComparisonRecord> {
        self.conn
            .query_row(
                "SELECT comparison_id, scene, asset_id, chosen_recipe_id, rejected_recipe_ids_json, chosen_recipe_json,
                    rejected_recipes_json, note, created_at_ms, deleted_at_ms, extra_json
                 FROM comparisons WHERE comparison_id = ?1",
                [comparison_id],
                comparison_from_row,
            )
            .map_err(store_err)
    }

    /// 列偏好对（可按场景），按时间先后。
    pub fn comparisons(
        &self,
        scene: Option<&SceneBucket>,
        scope: TrashScope,
    ) -> Result<Vec<ComparisonRecord>> {
        let sql = format!(
            "SELECT comparison_id, scene, asset_id, chosen_recipe_id, rejected_recipe_ids_json, chosen_recipe_json,
                rejected_recipes_json, note, created_at_ms, deleted_at_ms, extra_json
             FROM comparisons WHERE {} AND (?1 IS NULL OR scene = ?1) ORDER BY created_at_ms, comparison_id",
            scope.sql("deleted_at_ms")
        );
        let mut stmt = self.conn.prepare(&sql).map_err(store_err)?;
        let rows = stmt
            .query_map([scene.map(SceneBucket::as_str)], comparison_from_row)
            .map_err(store_err)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(store_err)?;
        Ok(rows)
    }

    /// 撤销一条偏好（进回收站，可找回）。
    pub fn trash_comparison(&mut self, comparison_id: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE comparisons SET deleted_at_ms = ?2 WHERE comparison_id = ?1",
                params![comparison_id, now_ms()],
            )
            .map_err(store_err)?;
        Ok(())
    }

    pub fn restore_comparison(&mut self, comparison_id: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE comparisons SET deleted_at_ms = NULL WHERE comparison_id = ?1",
                [comparison_id],
            )
            .map_err(store_err)?;
        Ok(())
    }

    /// 记一次用户对 AI 初版的滑块修正。
    pub fn record_delta_theta(
        &mut self,
        scene: &SceneBucket,
        asset_id: Option<&AssetId>,
        ai_recipe_id: &RecipeId,
        user_recipe_id: &RecipeId,
        ai: &GlobalWhiteboxParams,
        user: &GlobalWhiteboxParams,
    ) -> Result<DeltaThetaRecord> {
        let id = new_id("dth");
        let a = serde_json::to_value(ai)?;
        let u = serde_json::to_value(user)?;
        let delta = numeric_delta(&a, &u).unwrap_or(Value::Null);
        self.conn
            .execute(
                "INSERT INTO delta_thetas (delta_id, scene, asset_id, ai_recipe_id, user_recipe_id, ai_params_json,
                    user_params_json, delta_json, created_at_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    id,
                    scene.as_str(),
                    asset_id.map(AssetId::as_str),
                    ai_recipe_id.as_str(),
                    user_recipe_id.as_str(),
                    a.to_string(),
                    u.to_string(),
                    delta.to_string(),
                    now_ms()
                ],
            )
            .map_err(store_err)?;
        Ok(self
            .delta_thetas(Some(scene), TrashScope::All)?
            .into_iter()
            .find(|d| d.delta_id == id)
            .expect("刚写入的记录一定能读回"))
    }

    pub fn delta_thetas(
        &self,
        scene: Option<&SceneBucket>,
        scope: TrashScope,
    ) -> Result<Vec<DeltaThetaRecord>> {
        let sql = format!(
            "SELECT delta_id, scene, asset_id, ai_recipe_id, user_recipe_id, ai_params_json, user_params_json,
                delta_json, created_at_ms, deleted_at_ms
             FROM delta_thetas WHERE {} AND (?1 IS NULL OR scene = ?1) ORDER BY created_at_ms, delta_id",
            scope.sql("deleted_at_ms")
        );
        let mut stmt = self.conn.prepare(&sql).map_err(store_err)?;
        let rows = stmt
            .query_map([scene.map(SceneBucket::as_str)], |r| {
                Ok(DeltaThetaRecord {
                    delta_id: r.get(0)?,
                    scene: SceneBucket::from_text(&r.get::<_, String>(1)?),
                    asset_id: r.get::<_, Option<String>>(2)?.map(AssetId::new),
                    ai_recipe_id: RecipeId::new(r.get::<_, String>(3)?),
                    user_recipe_id: RecipeId::new(r.get::<_, String>(4)?),
                    ai: serde_json::from_str(&r.get::<_, String>(5)?).unwrap_or_default(),
                    user: serde_json::from_str(&r.get::<_, String>(6)?).unwrap_or_default(),
                    delta: serde_json::from_str(&r.get::<_, String>(7)?).unwrap_or(Value::Null),
                    created_at_ms: r.get(8)?,
                    deleted_at_ms: r.get(9)?,
                })
            })
            .map_err(store_err)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(store_err)?;
        Ok(rows)
    }

    pub fn trash_delta_theta(&mut self, delta_id: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE delta_thetas SET deleted_at_ms = ?2 WHERE delta_id = ?1",
                params![delta_id, now_ms()],
            )
            .map_err(store_err)?;
        Ok(())
    }

    pub fn restore_delta_theta(&mut self, delta_id: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE delta_thetas SET deleted_at_ms = NULL WHERE delta_id = ?1",
                [delta_id],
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
    fn comparison_roundtrip_and_undo() {
        let mut cat = Catalog::open_in_memory().unwrap();
        let a = AlbaEditRecipe::new(AssetId::new("x"), RecipeId::new("r1"));
        let b = AlbaEditRecipe::new(AssetId::new("x"), RecipeId::new("r2"));
        let rec = cat
            .record_comparison(
                &SceneBucket::Night,
                Some(&AssetId::new("x")),
                &a,
                std::slice::from_ref(&b),
                "",
            )
            .unwrap();
        assert_eq!(rec.to_event().rejected[0], b);
        assert_eq!(
            cat.comparisons(Some(&SceneBucket::Night), TrashScope::Live)
                .unwrap()
                .len(),
            1
        );
        cat.trash_comparison(&rec.comparison_id).unwrap();
        assert!(cat.comparisons(None, TrashScope::Live).unwrap().is_empty());
        cat.restore_comparison(&rec.comparison_id).unwrap();
        assert_eq!(cat.comparisons(None, TrashScope::Live).unwrap().len(), 1);
    }

    #[test]
    fn delta_theta_is_user_minus_ai() {
        let mut cat = Catalog::open_in_memory().unwrap();
        let ai = GlobalWhiteboxParams {
            exposure_ev: 0.5,
            contrast: 10.0,
            ..Default::default()
        };
        let user = GlobalWhiteboxParams {
            exposure_ev: 0.2,
            contrast: 25.0,
            ..Default::default()
        };
        let d = cat
            .record_delta_theta(
                &SceneBucket::Custom("雪山日出".into()),
                None,
                &RecipeId::new("ai"),
                &RecipeId::new("me"),
                &ai,
                &user,
            )
            .unwrap();
        assert!((d.delta["exposure_ev"].as_f64().unwrap() + 0.3).abs() < 1e-6);
        assert_eq!(d.delta["contrast"], json!(15.0));
        assert_eq!(d.scene, SceneBucket::Custom("雪山日出".into()));
    }
}
