//! 预设库：存量 XMP / CUBE 预设、创意起点配方、XMP↔CUBE 标定对，以及用户自建预设。
//!
//! 存量预设库只读导入：只把元数据、映射后的配方模板、路径与 sha256
//! 写进 SQLite，预设原文件一个字节都不拷贝。导入宽容：缺字段取默认，单条出问题记进报告、不中断。

use std::path::Path;

use alba_model::{
    AdaptiveLutLayer, AlbaEditRecipe, AlbaError, AssetId, ColorDomain, EditAuthor, Extra,
    GlobalWhiteboxParams, GradeWheel, LutKind, RecipeId, Result,
};
use rusqlite::{OptionalExtension, Row, params, params_from_iter, types::Value as SqlValue};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::util::{
    extra_from_json, extra_to_json, like_terms, new_id, now_ms, store_err, strings_from_json,
};
use crate::{Catalog, TrashScope};

/// 预设种类（存文本，未来可加新种类）。
pub mod preset_kind {
    /// Lightroom / ACR `.xmp` 预设
    pub const XMP: &str = "xmp";
    /// `.cube` 3D LUT
    pub const CUBE: &str = "cube";
    /// 存量库里人工重组的创意起点配方
    pub const CREATIVE_RECIPE: &str = "creative_recipe";
    /// 用户在 Alba 里自建
    pub const USER: &str = "user";
}

/// 一条预设。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PresetRecord {
    pub preset_id: String,
    pub kind: String,
    /// 显示名（用户可改）
    pub name: String,
    /// 来源库里的原名
    pub source_name: String,
    pub bundle: String,
    pub format: String,
    pub path: String,
    pub file_name: String,
    pub byte_len: Option<u64>,
    pub sha256: String,
    pub semantic_sha256: String,
    pub tags: Vec<String>,
    pub scenes: Vec<String>,
    pub lut_size: Option<u32>,
    pub preview_path: String,
    /// 参数完全相同的另一条预设（来源库标定）
    pub duplicate_of: Option<String>,
    pub source_library: String,
    pub favorite: bool,
    pub note: String,
    /// 套到照片上的配方模板（只在取单条时带上）
    pub template: Option<AlbaEditRecipe>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub deleted_at_ms: Option<i64>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 预设筛选。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PresetFilter {
    /// 名称 / 系列 / 标签 / 场景 / 备注关键词，空格分隔的每个词都要命中
    pub query: Option<String>,
    pub kind: Option<String>,
    pub format: Option<String>,
    pub tag: Option<String>,
    pub scene: Option<String>,
    pub favorite_only: bool,
    /// 是否包含参数重复的预设（默认不含，只留一份代表）
    pub include_duplicates: bool,
    pub scope: TrashScope,
    pub limit: Option<u32>,
    pub offset: u32,
}

/// XMP↔CUBE 标定对。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PresetPair {
    pub pair_id: i64,
    pub name: String,
    pub preset_ids: Vec<String>,
    /// 对里的预设是否都已在库
    pub resolved: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 存量预设库导入报告。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PresetImportReport {
    pub library_dir: String,
    pub presets_total: usize,
    pub presets_ok: usize,
    pub presets_new: usize,
    pub presets_updated: usize,
    pub xmp: usize,
    pub cube: usize,
    pub other_format: usize,
    /// XMP 里映射出白盒参数的条数
    pub xmp_with_params: usize,
    /// 参数与另一条完全相同的条数（导入但标出）
    pub parameter_duplicates: usize,
    pub creative_recipes: usize,
    pub pairs: usize,
    pub pairs_resolved: usize,
    /// 单条失败：（序号或编号，原因）
    pub failures: Vec<(String, String)>,
    /// 缺失的辅助文件等提示
    pub warnings: Vec<String>,
    pub elapsed_ms: u128,
}

const PRESET_COLS: &str = "preset_id, kind, name, source_name, bundle, format, path, file_name, byte_len, sha256, \
    semantic_sha256, tags_json, scenes_json, lut_size, preview_path, duplicate_of, source_library, favorite, note, \
    created_at_ms, updated_at_ms, deleted_at_ms, extra_json";

fn preset_from_row(r: &Row<'_>) -> rusqlite::Result<PresetRecord> {
    Ok(PresetRecord {
        preset_id: r.get(0)?,
        kind: r.get(1)?,
        name: r.get(2)?,
        source_name: r.get(3)?,
        bundle: r.get(4)?,
        format: r.get(5)?,
        path: r.get(6)?,
        file_name: r.get(7)?,
        byte_len: r.get::<_, Option<i64>>(8)?.map(|v| v as u64),
        sha256: r.get(9)?,
        semantic_sha256: r.get(10)?,
        tags: strings_from_json(&r.get::<_, String>(11)?),
        scenes: strings_from_json(&r.get::<_, String>(12)?),
        lut_size: r.get(13)?,
        preview_path: r.get(14)?,
        duplicate_of: r.get(15)?,
        source_library: r.get(16)?,
        favorite: r.get::<_, i64>(17)? != 0,
        note: r.get(18)?,
        template: None,
        created_at_ms: r.get(19)?,
        updated_at_ms: r.get(20)?,
        deleted_at_ms: r.get(21)?,
        extra: extra_from_json(&r.get::<_, String>(22)?),
    })
}

/// 一条要写进库的预设（导入器内部用）。
struct PresetRow {
    preset_id: String,
    kind: &'static str,
    name: String,
    bundle: String,
    format: String,
    path: String,
    file_name: String,
    byte_len: Option<i64>,
    sha256: String,
    semantic_sha256: String,
    tags: Vec<String>,
    scenes: Vec<String>,
    template: Option<AlbaEditRecipe>,
    source: Value,
    lut_size: Option<i64>,
    preview_path: String,
    duplicate_of: Option<String>,
    note: String,
}

fn text(m: &Map<String, Value>, key: &str) -> String {
    match m.get(key) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

fn num(v: Option<&Value>) -> Option<f32> {
    match v? {
        Value::Number(n) => n.as_f64().map(|f| f as f32),
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

fn strings(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(items)) => items
            .iter()
            .map(|x| {
                x.as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| x.to_string())
            })
            .collect(),
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        _ => Vec::new(),
    }
}

/// 0…255 点曲线 → 0…1；直线（只有两端点且对角）返回空。
fn curve(v: Option<&Value>) -> Vec<[f32; 2]> {
    let Some(Value::Array(points)) = v else {
        return Vec::new();
    };
    let pts: Vec<[f32; 2]> = points
        .iter()
        .filter_map(|p| {
            let a = p.as_array()?;
            Some([num(a.first())? / 255.0, num(a.get(1))? / 255.0])
        })
        .collect();
    let identity = pts.len() == 2 && pts.iter().all(|[x, y]| (x - y).abs() < 1e-6);
    if identity { Vec::new() } else { pts }
}

fn wheel(v: Option<&Value>) -> Option<GradeWheel> {
    let m = v?.as_object()?;
    let mut w = GradeWheel {
        hue_deg: num(m.get("hue")).unwrap_or(0.0),
        chroma: num(m.get("sat").or(m.get("saturation"))).unwrap_or(0.0),
        luminance: num(m.get("lum").or(m.get("luminance"))).unwrap_or(0.0),
        ..GradeWheel::default()
    };
    for (k, val) in m {
        if !matches!(
            k.as_str(),
            "hue" | "sat" | "saturation" | "lum" | "luminance"
        ) {
            w.extra.insert(k.clone(), val.clone());
        }
    }
    Some(w)
}

/// ACR 色相滑块 ±100 → OkLCh 色相偏移度数的近似换算系数（原值另存 `acr_hue`）。
pub const ACR_HUE_TO_DEG: f32 = 0.3;

/// 把 PhotoCraft 候选参数（Camera Raw 口径）映射成白盒全局参数。
///
/// - 能直接对上的：对比、高光、阴影、白、黑、清晰度、去雾、鲜艳度、饱和度、纹理、点曲线、8 色 HSL、三向色轮；
/// - 绝对曝光 / 色温 / 色调按架构 4.2.2 冷启动“脱敏”：不直接套用，原值收进 `extra.acr_desensitized`；
/// - 其余（参数曲线、锐化、降噪、颗粒、暗角……）原样收进 `extra.acr`，一个不丢。
pub fn map_camera_raw_params(
    cand: &Map<String, Value>,
    settings: Option<&Map<String, Value>>,
) -> GlobalWhiteboxParams {
    let mut g = GlobalWhiteboxParams::default();
    let mut acr = Map::new();
    let mut desens = Map::new();
    for (key, value) in cand {
        let n = num(Some(value));
        match (key.as_str(), n) {
            ("contrast", Some(v)) => g.contrast = v,
            ("highlights", Some(v)) => g.highlights = v,
            ("shadows", Some(v)) => g.shadows = v,
            ("whites", Some(v)) => g.whites = v,
            ("blacks", Some(v)) => g.blacks = v,
            ("clarity", Some(v)) => g.clarity = v,
            ("dehaze", Some(v)) => g.dehaze = v,
            ("vibrance", Some(v)) => g.vibrance = v,
            ("saturation", Some(v)) => g.saturation = v,
            ("texture", Some(v)) => g.texture = v,
            ("exposure", _) | ("temperature", _) | ("tint", _) => {
                desens.insert(key.clone(), value.clone());
            }
            ("pointCurve", _) => g.tone_curve.luma = curve(Some(value)),
            ("pointCurveRed", _) => g.tone_curve.red = curve(Some(value)),
            ("pointCurveGreen", _) => g.tone_curve.green = curve(Some(value)),
            ("pointCurveBlue", _) => g.tone_curve.blue = curve(Some(value)),
            ("hslHue", _) | ("hslSat", _) | ("hslLum", _) => {
                let Some(arr) = value.as_array() else {
                    acr.insert(key.clone(), value.clone());
                    continue;
                };
                for (band, v) in g.hsl.iter_mut().zip(arr) {
                    let v = num(Some(v)).unwrap_or(0.0);
                    match key.as_str() {
                        "hslHue" => {
                            band.hue_shift_deg = v * ACR_HUE_TO_DEG;
                            band.extra.insert("acr_hue".into(), json!(v));
                        }
                        "hslSat" => band.chroma = v,
                        _ => band.lightness = v,
                    }
                }
            }
            ("gradeShadows", _) => match wheel(Some(value)) {
                Some(w) => g.color_grading.shadows = w,
                None => {
                    acr.insert(key.clone(), value.clone());
                }
            },
            ("gradeMidtones", _) => match wheel(Some(value)) {
                Some(w) => g.color_grading.midtones = w,
                None => {
                    acr.insert(key.clone(), value.clone());
                }
            },
            ("gradeHighlights", _) => match wheel(Some(value)) {
                Some(w) => g.color_grading.highlights = w,
                None => {
                    acr.insert(key.clone(), value.clone());
                }
            },
            ("gradeGlobal", _) => match wheel(Some(value)) {
                Some(w) => g.color_grading.global = w,
                None => {
                    acr.insert(key.clone(), value.clone());
                }
            },
            ("gradeBalance", Some(v)) => g.color_grading.balance = v,
            ("gradeBlending", Some(v)) => g.color_grading.blending = v,
            _ => {
                acr.insert(key.clone(), value.clone());
            }
        }
    }
    if let Some(s) = settings {
        if let Some(v) = num(s.get("Texture")) {
            g.texture = v;
        }
        for key in ["Exposure2012", "Temperature", "Tint", "WhiteBalance"] {
            if let Some(v) = s.get(key) {
                desens.insert(key.to_owned(), v.clone());
            }
        }
    }
    if !acr.is_empty() {
        g.extra.insert("acr".into(), Value::Object(acr));
    }
    if !desens.is_empty() {
        g.extra
            .insert("acr_desensitized".into(), Value::Object(desens));
    }
    g
}

/// `.cube` 注释里的色彩配置猜输入域。
fn lut_domain(comments: &[String]) -> ColorDomain {
    let all = comments.join(" ").to_lowercase();
    if all.contains("709") {
        ColorDomain::Rec709
    } else if all.contains("p3") {
        ColorDomain::DisplayP3
    } else if all.contains("adobe") {
        ColorDomain::AdobeRgb
    } else if all.contains("prophoto") {
        ColorDomain::ProPhotoRgb
    } else {
        ColorDomain::Srgb
    }
}

fn template_base(preset_id: &str, name: &str, author: EditAuthor) -> AlbaEditRecipe {
    let mut r = AlbaEditRecipe::new(AssetId::default(), RecipeId::default());
    r.label = name.to_owned();
    r.provenance.author = author;
    r.provenance.preset_ref = Some(format!("preset:{preset_id}"));
    r
}

fn map_library_preset(item: &Value) -> std::result::Result<PresetRow, String> {
    let m = item.as_object().ok_or("不是 JSON 对象")?;
    let preset_id = text(m, "id");
    if preset_id.is_empty() {
        return Err("缺少 id".into());
    }
    let format = text(m, "format").to_uppercase();
    let name = {
        let n = text(m, "name");
        if n.is_empty() {
            text(m, "file_name")
        } else {
            n
        }
    };
    let kind = match format.as_str() {
        "XMP" => preset_kind::XMP,
        "CUBE" => preset_kind::CUBE,
        _ => preset_kind::USER,
    };
    let path = text(m, "path");
    let template = match kind {
        preset_kind::XMP => m
            .get("candidate_photocraft_camera_raw")
            .and_then(Value::as_object)
            .map(|cand| {
                let mut t = template_base(&preset_id, &name, EditAuthor::Preset);
                t.global =
                    map_camera_raw_params(cand, m.get("settings").and_then(Value::as_object));
                t
            }),
        preset_kind::CUBE => {
            let mut t = template_base(&preset_id, &name, EditAuthor::Preset);
            let mut layer = AdaptiveLutLayer {
                id: "lut1".into(),
                kind: LutKind::CubeFile,
                source: path.clone(),
                input_domain: lut_domain(&strings(m.get("profile_comments"))),
                size: num(m.get("lut_size")).map(|v| v as u32).unwrap_or(33),
                ..AdaptiveLutLayer::default()
            };
            layer
                .extra
                .insert("sha256".into(), json!(text(m, "sha256")));
            t.luts.push(layer);
            Some(t)
        }
        _ => None,
    };
    let note = strings(m.get("conversion_notes")).join("；");
    Ok(PresetRow {
        preset_id,
        kind,
        name,
        bundle: text(m, "bundle"),
        format,
        path,
        file_name: text(m, "file_name"),
        byte_len: num(m.get("bytes")).map(|v| v as i64),
        sha256: text(m, "sha256"),
        semantic_sha256: text(m, "semantic_sha256"),
        tags: strings(m.get("tags")),
        scenes: strings(m.get("scenes")),
        template,
        source: item.clone(),
        lut_size: num(m.get("lut_size")).map(|v| v as i64),
        preview_path: text(m, "preview"),
        duplicate_of: m
            .get("parameter_duplicate_of")
            .or(m.get("byte_duplicate_of"))
            .and_then(Value::as_str)
            .map(str::to_owned),
        note,
    })
}

fn map_creative_recipe(item: &Value) -> std::result::Result<PresetRow, String> {
    let m = item.as_object().ok_or("不是 JSON 对象")?;
    let id = text(m, "id");
    if id.is_empty() {
        return Err("缺少 id".into());
    }
    let preset_id = format!("recipe:{id}");
    let name = {
        let t = text(m, "title");
        if t.is_empty() { id.clone() } else { t }
    };
    let mut t = template_base(&preset_id, &name, EditAuthor::Preset);
    if let Some(params) = m.get("params").and_then(Value::as_object) {
        t.global = map_camera_raw_params(params, None);
    }
    t.provenance.note = text(m, "idea");
    let note = [text(m, "idea"), text(m, "adapt"), text(m, "scope")]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    Ok(PresetRow {
        preset_id,
        kind: preset_kind::CREATIVE_RECIPE,
        name,
        bundle: "创意起点配方".into(),
        format: "RECIPE".into(),
        path: String::new(),
        file_name: String::new(),
        byte_len: None,
        sha256: String::new(),
        semantic_sha256: String::new(),
        tags: strings(m.get("tag")),
        scenes: Vec::new(),
        template: Some(t),
        source: item.clone(),
        lut_size: None,
        preview_path: String::new(),
        duplicate_of: None,
        note,
    })
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).map_err(|e| AlbaError::io(path, e))?;
    Ok(serde_json::from_str(&text)?)
}

/// `[...]` 或 `{"presets": [...]}` / `{"items": [...]}` 都认。
fn as_items(v: Value) -> Vec<Value> {
    match v {
        Value::Array(items) => items,
        Value::Object(mut m) => ["presets", "items", "recipes", "pairs"]
            .iter()
            .find_map(|k| m.remove(*k))
            .and_then(|v| match v {
                Value::Array(a) => Some(a),
                _ => None,
            })
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

impl Catalog {
    /// 写入（或按编号更新）一条预设；已有记录保留用户改过的名字、收藏、备注与回收站状态。
    fn upsert_preset_row(&self, row: &PresetRow, library: &str) -> Result<bool> {
        let exists: bool = self
            .conn
            .query_row(
                "SELECT 1 FROM presets WHERE preset_id = ?1",
                [&row.preset_id],
                |_| Ok(true),
            )
            .optional()
            .map_err(store_err)?
            .unwrap_or(false);
        let now = now_ms();
        let template = row
            .template
            .as_ref()
            .map(AlbaEditRecipe::to_json)
            .transpose()?;
        self.conn
            .execute(
                "INSERT INTO presets (preset_id, kind, name, source_name, bundle, format, path, file_name, byte_len,
                    sha256, semantic_sha256, tags_json, scenes_json, template_json, source_json, lut_size,
                    preview_path, duplicate_of, source_library, note, created_at_ms, updated_at_ms)
                 VALUES (?1, ?2, ?3, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?20)
                 ON CONFLICT(preset_id) DO UPDATE SET kind = ?2, source_name = ?3, bundle = ?4, format = ?5,
                    path = ?6, file_name = ?7, byte_len = ?8, sha256 = ?9, semantic_sha256 = ?10,
                    template_json = ?13, source_json = ?14, lut_size = ?15, preview_path = ?16,
                    duplicate_of = ?17, source_library = ?18, updated_at_ms = ?20",
                params![
                    row.preset_id,
                    row.kind,
                    row.name,
                    row.bundle,
                    row.format,
                    row.path,
                    row.file_name,
                    row.byte_len,
                    row.sha256,
                    row.semantic_sha256,
                    serde_json::to_string(&row.tags)?,
                    serde_json::to_string(&row.scenes)?,
                    template,
                    serde_json::to_string(&row.source)?,
                    row.lut_size,
                    row.preview_path,
                    row.duplicate_of,
                    library,
                    row.note,
                    now
                ],
            )
            .map_err(store_err)?;
        Ok(!exists)
    }

    /// 只读导入存量预设库：`presets.json`（XMP/CUBE）+ `creative-recipes.json`（起点配方）+
    /// `paired-formats.json`（标定对）。可重复执行，按编号更新。
    pub fn import_preset_library(&mut self, dir: &Path) -> Result<PresetImportReport> {
        let started = std::time::Instant::now();
        let library = dir.to_string_lossy().into_owned();
        let mut report = PresetImportReport {
            library_dir: library.clone(),
            ..Default::default()
        };
        let presets = as_items(read_json(&dir.join("presets.json"))?);
        report.presets_total = presets.len();

        self.conn.execute_batch("BEGIN").map_err(store_err)?;
        for (i, item) in presets.iter().enumerate() {
            match map_library_preset(item) {
                Ok(row) => {
                    match row.kind {
                        preset_kind::XMP => {
                            report.xmp += 1;
                            if row.template.is_some() {
                                report.xmp_with_params += 1;
                            }
                        }
                        preset_kind::CUBE => report.cube += 1,
                        _ => report.other_format += 1,
                    }
                    if row.duplicate_of.is_some() {
                        report.parameter_duplicates += 1;
                    }
                    match self.upsert_preset_row(&row, &library) {
                        Ok(true) => report.presets_new += 1,
                        Ok(false) => report.presets_updated += 1,
                        Err(e) => {
                            report.failures.push((row.preset_id.clone(), e.to_string()));
                            continue;
                        }
                    }
                    report.presets_ok += 1;
                }
                Err(reason) => report.failures.push((format!("#{i}"), reason)),
            }
        }

        match read_json(&dir.join("creative-recipes.json")) {
            Ok(v) => {
                for (i, item) in as_items(v).iter().enumerate() {
                    match map_creative_recipe(item)
                        .map_err(|r| (format!("recipe#{i}"), r))
                        .and_then(|row| {
                            self.upsert_preset_row(&row, &library)
                                .map_err(|e| (row.preset_id.clone(), e.to_string()))
                        }) {
                        Ok(_) => report.creative_recipes += 1,
                        Err(f) => report.failures.push(f),
                    }
                }
            }
            Err(e) => report.warnings.push(format!("创意配方未导入：{e}")),
        }

        match read_json(&dir.join("paired-formats.json")) {
            Ok(v) => {
                for (i, item) in as_items(v).iter().enumerate() {
                    let Some(m) = item.as_object() else {
                        report
                            .failures
                            .push((format!("pair#{i}"), "不是 JSON 对象".into()));
                        continue;
                    };
                    let ids = strings(m.get("ids"));
                    let mut extra = m.clone();
                    extra.remove("name");
                    extra.remove("ids");
                    self.conn
                        .execute(
                            "INSERT INTO preset_pairs (name, preset_ids_json, source_library, created_at_ms, extra_json)
                             VALUES (?1, ?2, ?3, ?4, ?5)
                             ON CONFLICT(source_library, name, preset_ids_json) DO UPDATE SET extra_json = ?5",
                            params![
                                text(m, "name"),
                                serde_json::to_string(&ids)?,
                                library,
                                now_ms(),
                                serde_json::to_string(&extra)?
                            ],
                        )
                        .map_err(store_err)?;
                    report.pairs += 1;
                    if ids.iter().all(|id| self.preset_exists(id)) {
                        report.pairs_resolved += 1;
                    }
                }
            }
            Err(e) => report.warnings.push(format!("标定对未导入：{e}")),
        }
        self.conn.execute_batch("COMMIT").map_err(store_err)?;
        report.elapsed_ms = started.elapsed().as_millis();
        Ok(report)
    }

    fn preset_exists(&self, preset_id: &str) -> bool {
        self.conn
            .query_row(
                "SELECT 1 FROM presets WHERE preset_id = ?1",
                [preset_id],
                |_| Ok(()),
            )
            .is_ok()
    }

    /// 读一条预设（带配方模板）。
    pub fn preset(&self, preset_id: &str) -> Result<PresetRecord> {
        let (mut rec, template) = self
            .conn
            .query_row(
                &format!("SELECT {PRESET_COLS}, template_json FROM presets WHERE preset_id = ?1"),
                [preset_id],
                |r| Ok((preset_from_row(r)?, r.get::<_, Option<String>>(23)?)),
            )
            .optional()
            .map_err(store_err)?
            .ok_or_else(|| AlbaError::NotFound(format!("预设 {preset_id}")))?;
        rec.template = template
            .as_deref()
            .map(AlbaEditRecipe::from_json)
            .transpose()?;
        Ok(rec)
    }

    /// 来源库里这条预设的原始记录（导入时原样保存）。
    pub fn preset_source(&self, preset_id: &str) -> Result<Option<Value>> {
        let text: Option<String> = self
            .conn
            .query_row(
                "SELECT source_json FROM presets WHERE preset_id = ?1",
                [preset_id],
                |r| r.get(0),
            )
            .map_err(store_err)?;
        Ok(text.as_deref().map(serde_json::from_str).transpose()?)
    }

    /// 按条件查预设（不带模板，量大时快）。
    pub fn presets(&self, filter: &PresetFilter) -> Result<Vec<PresetRecord>> {
        let mut sql = format!(
            "SELECT {PRESET_COLS} FROM presets WHERE {}",
            filter.scope.sql("deleted_at_ms")
        );
        let mut args: Vec<SqlValue> = Vec::new();
        if let Some(q) = filter.query.as_deref() {
            for term in like_terms(q) {
                sql.push_str(
                    " AND (name LIKE ? ESCAPE '\\' OR source_name LIKE ? ESCAPE '\\' OR bundle LIKE ? ESCAPE '\\' \
                     OR tags_json LIKE ? ESCAPE '\\' OR scenes_json LIKE ? ESCAPE '\\' OR note LIKE ? ESCAPE '\\' \
                     OR preset_id LIKE ? ESCAPE '\\')",
                );
                for _ in 0..7 {
                    args.push(SqlValue::Text(term.clone()));
                }
            }
        }
        if let Some(kind) = filter.kind.as_deref() {
            sql.push_str(" AND kind = ?");
            args.push(SqlValue::Text(kind.to_owned()));
        }
        if let Some(format) = filter.format.as_deref() {
            sql.push_str(" AND UPPER(format) = UPPER(?)");
            args.push(SqlValue::Text(format.to_owned()));
        }
        if let Some(tag) = filter.tag.as_deref() {
            sql.push_str(
                " AND EXISTS (SELECT 1 FROM json_each(presets.tags_json) WHERE value = ?)",
            );
            args.push(SqlValue::Text(tag.to_owned()));
        }
        if let Some(scene) = filter.scene.as_deref() {
            sql.push_str(
                " AND EXISTS (SELECT 1 FROM json_each(presets.scenes_json) WHERE value = ?)",
            );
            args.push(SqlValue::Text(scene.to_owned()));
        }
        if filter.favorite_only {
            sql.push_str(" AND favorite <> 0");
        }
        if !filter.include_duplicates {
            sql.push_str(" AND duplicate_of IS NULL");
        }
        sql.push_str(&format!(
            " ORDER BY favorite DESC, preset_id LIMIT {} OFFSET {}",
            filter.limit.map(i64::from).unwrap_or(-1),
            filter.offset
        ));
        let mut stmt = self.conn.prepare(&sql).map_err(store_err)?;
        let rows = stmt
            .query_map(params_from_iter(args), preset_from_row)
            .map_err(store_err)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(store_err)?;
        Ok(rows)
    }

    /// 各种类预设条数（含回收站，按种类）。
    pub fn preset_counts(&self) -> Result<Vec<(String, u64)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT kind, COUNT(*) FROM presets GROUP BY kind ORDER BY kind")
            .map_err(store_err)?;
        let rows = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get::<_, i64>(1)? as u64)))
            .map_err(store_err)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(store_err)?;
        Ok(rows)
    }

    /// 全部标定对。
    pub fn preset_pairs(&self) -> Result<Vec<PresetPair>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT pair_id, name, preset_ids_json, extra_json FROM preset_pairs
                 WHERE deleted_at_ms IS NULL ORDER BY pair_id",
            )
            .map_err(store_err)?;
        let rows = stmt
            .query_map([], |r| {
                Ok(PresetPair {
                    pair_id: r.get(0)?,
                    name: r.get(1)?,
                    preset_ids: strings_from_json(&r.get::<_, String>(2)?),
                    resolved: false,
                    extra: extra_from_json(&r.get::<_, String>(3)?),
                })
            })
            .map_err(store_err)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(store_err)?;
        Ok(rows
            .into_iter()
            .map(|mut p| {
                p.resolved = p.preset_ids.iter().all(|id| self.preset_exists(id));
                p
            })
            .collect())
    }

    /// 用户自建预设（可重名），模板取自一版配方。
    pub fn create_preset(
        &mut self,
        name: &str,
        template: &AlbaEditRecipe,
        tags: &[String],
    ) -> Result<PresetRecord> {
        let id = new_id("pre");
        let mut t = template.clone();
        t.recipe_id = RecipeId::default();
        t.asset_id = AssetId::default();
        t.parent_recipe_id = None;
        let row = PresetRow {
            preset_id: id.clone(),
            kind: preset_kind::USER,
            name: name.to_owned(),
            bundle: String::new(),
            format: "ALBA".into(),
            path: String::new(),
            file_name: String::new(),
            byte_len: None,
            sha256: String::new(),
            semantic_sha256: String::new(),
            tags: tags.to_vec(),
            scenes: Vec::new(),
            template: Some(t),
            source: Value::Null,
            lut_size: None,
            preview_path: String::new(),
            duplicate_of: None,
            note: String::new(),
        };
        self.upsert_preset_row(&row, "")?;
        self.preset(&id)
    }

    /// 改名 / 标签 / 场景 / 收藏 / 备注（`None` 不动）。
    #[allow(clippy::too_many_arguments)]
    pub fn update_preset(
        &mut self,
        preset_id: &str,
        name: Option<&str>,
        tags: Option<&[String]>,
        scenes: Option<&[String]>,
        favorite: Option<bool>,
        note: Option<&str>,
        extra: Option<&Extra>,
    ) -> Result<PresetRecord> {
        let tags = tags.map(serde_json::to_string).transpose()?;
        let scenes = scenes.map(serde_json::to_string).transpose()?;
        let extra = extra.map(extra_to_json);
        self.conn
            .execute(
                "UPDATE presets SET name = COALESCE(?2, name), tags_json = COALESCE(?3, tags_json),
                 scenes_json = COALESCE(?4, scenes_json), favorite = COALESCE(?5, favorite),
                 note = COALESCE(?6, note), extra_json = COALESCE(?7, extra_json), updated_at_ms = ?8
                 WHERE preset_id = ?1",
                params![preset_id, name, tags, scenes, favorite.map(i64::from), note, extra, now_ms()],
            )
            .map_err(store_err)?;
        self.preset(preset_id)
    }

    pub fn trash_preset(&mut self, preset_id: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE presets SET deleted_at_ms = ?2, updated_at_ms = ?2 WHERE preset_id = ?1",
                params![preset_id, now_ms()],
            )
            .map_err(store_err)?;
        Ok(())
    }

    pub fn restore_preset(&mut self, preset_id: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE presets SET deleted_at_ms = NULL, updated_at_ms = ?2 WHERE preset_id = ?1",
                params![preset_id, now_ms()],
            )
            .map_err(store_err)?;
        Ok(())
    }

    /// 把预设套到一张照片上：从模板生成一版新配方（父版本可选），写库并返回。
    pub fn apply_preset(
        &mut self,
        preset_id: &str,
        asset_id: &AssetId,
        parent: Option<&RecipeId>,
        set_head: bool,
    ) -> Result<AlbaEditRecipe> {
        let preset = self.preset(preset_id)?;
        let template = preset
            .template
            .ok_or_else(|| AlbaError::Unsupported(format!("预设 {preset_id} 没有可套用的参数")))?;
        let mut recipe = template;
        recipe.recipe_id = RecipeId::new(new_id("rcp"));
        recipe.asset_id = asset_id.clone();
        recipe.parent_recipe_id = parent.cloned();
        recipe.label = preset.name;
        recipe.provenance.author = EditAuthor::Preset;
        recipe.provenance.preset_ref = Some(format!("preset:{preset_id}"));
        recipe.provenance.created_at_ms = now_ms();
        alba_model::RevisionStore::save(self, &recipe)?;
        if set_head {
            alba_model::RevisionStore::set_head(self, asset_id, &recipe.recipe_id)?;
        }
        Ok(recipe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_raw_mapping_keeps_everything() {
        let cand = json!({
            "contrast": 20, "highlights": -60, "shadows": "60", "exposure": 0.35,
            "pointCurve": [[0, 0], [64, 56], [255, 255]], "pointCurveRed": [[0, 0], [255, 255]],
            "hslHue": [10, 0, 0, 0, 0, 0, 0, -20], "hslSat": [1, 2, 3, 4, 5, 6, 7, 8],
            "gradeShadows": {"hue": 220, "sat": 12}, "gradeBalance": -10,
            "sharpenAmount": 25, "未来键": [1, 2]
        });
        let g = map_camera_raw_params(cand.as_object().unwrap(), None);
        assert_eq!(g.contrast, 20.0);
        assert_eq!(g.shadows, 60.0);
        assert_eq!(g.exposure_ev, 0.0, "绝对曝光脱敏不套用");
        assert_eq!(g.extra["acr_desensitized"]["exposure"], json!(0.35));
        assert_eq!(g.tone_curve.luma.len(), 3);
        assert!(g.tone_curve.red.is_empty(), "直线曲线不存");
        assert_eq!(g.hsl[0].hue_shift_deg, 3.0);
        assert_eq!(g.hsl[7].chroma, 8.0);
        assert_eq!(g.color_grading.shadows.hue_deg, 220.0);
        assert_eq!(g.color_grading.balance, -10.0);
        assert_eq!(g.extra["acr"]["sharpenAmount"], json!(25));
        assert_eq!(g.extra["acr"]["未来键"], json!([1, 2]));
    }

    #[test]
    fn tolerant_import_of_tiny_library() {
        let dir = std::env::temp_dir().join(format!("alba_presets_{}", new_id("t")));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("presets.json"),
            json!([
                {"id": "P1", "format": "XMP", "name": "通透", "tags": ["清新"], "scenes": ["山林"],
                 "candidate_photocraft_camera_raw": {"contrast": 10}, "settings": {"Texture": 5}},
                {"id": "P2", "format": "CUBE", "file_name": "暖调", "lut_size": 32,
                 "profile_comments": ["Rec709gamma2.4.icc"], "sha256": "ab"},
                {"id": "P3"},
                {"format": "XMP"},
                "坏条目"
            ])
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.join("paired-formats.json"),
            json!([{"name": "对1", "ids": ["P1", "P2"]}, {"name": "对2", "ids": ["P1", "P9"]}])
                .to_string(),
        )
        .unwrap();
        let mut cat = Catalog::open_in_memory().unwrap();
        let r = cat.import_preset_library(&dir).unwrap();
        assert_eq!(r.presets_total, 5);
        assert_eq!(r.presets_ok, 3);
        assert_eq!(r.failures.len(), 2);
        assert_eq!(r.pairs, 2);
        assert_eq!(r.pairs_resolved, 1);
        assert_eq!(r.warnings.len(), 1, "缺 creative-recipes.json 只提示");

        let p2 = cat.preset("P2").unwrap();
        let lut = &p2.template.unwrap().luts[0];
        assert_eq!(lut.size, 32);
        assert_eq!(lut.input_domain, ColorDomain::Rec709);
        assert_eq!(
            cat.preset("P1").unwrap().template.unwrap().global.texture,
            5.0
        );

        // 用户改名后重新导入，名字保留
        cat.update_preset("P1", Some("我的通透"), None, None, Some(true), None, None)
            .unwrap();
        let r2 = cat.import_preset_library(&dir).unwrap();
        assert_eq!(r2.presets_updated, 3);
        assert_eq!(cat.preset("P1").unwrap().name, "我的通透");
        let found = cat
            .presets(&PresetFilter {
                tag: Some("清新".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(found.len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
