//! 参考实现：真实 `alba-catalog` + `alba-review` 拼成的操控面，渲染交给可替换的 [`PreviewRenderer`]。
//! `alba-app` 合入后由它的 Command Bus 实现同一 Trait；在那之前 `alba-mcp` 可执行文件直接用这一份。

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use alba_catalog::{AssetFilter, Catalog, PresetFilter};
use alba_model::{
    AlbaEditRecipe, AlbaError, AssetId, ColorDomain, ImageF32, RecipeId, Result, RevisionStore,
    SceneBucket,
};
use alba_review::{
    CropBox, Diagnostics, RgbImage, SheetSpec, SheetTile, auto_crops, contact_sheet, crop_sheet,
    decode_image, encode_webp_lossless, fit_within, linear_stats, output_stats, preview_jpeg,
    to_display_srgb8,
};
use base64::Engine as _;
use serde_json::{Value, json};

use crate::surface::*;

/// 按配方出图。`source` 是原片路径（图库里没登记位置时为 `None`）。
pub trait PreviewRenderer: Send + Sync + 'static {
    /// 显示用 sRGB 8 位图；`max_edge_px` 为 `None` 时原尺寸（裁片与诊断用）。
    fn render_display(
        &self,
        source: Option<&Path>,
        recipe: &AlbaEditRecipe,
        max_edge_px: Option<u32>,
    ) -> Result<RgbImage>;

    /// 场景线性图（给线性段诊断）；渲染器没有线性段就返回 `None`。
    fn render_linear(
        &self,
        source: Option<&Path>,
        recipe: &AlbaEditRecipe,
        max_edge_px: Option<u32>,
    ) -> Result<Option<ImageF32>>;
}

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// 过渡期渲染器：直接读 JPEG / PNG / TIFF / WebP 原图，只套 `exposure_ev`（线性光 ×2^EV）。
/// RAW 要等 `alba-raw` + `alba-pipeline` 合入后换成真管线。
#[derive(Default)]
pub struct FileImageRenderer {
    last: Mutex<Option<(PathBuf, Arc<RgbImage>)>>,
}

impl FileImageRenderer {
    fn source_image(&self, source: Option<&Path>) -> Result<Arc<RgbImage>> {
        let path = source.ok_or_else(|| AlbaError::NotFound("这张照片没有登记原片位置".into()))?;
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((p, img)) = last.as_ref()
            && p == path
        {
            return Ok(img.clone());
        }
        let bytes = std::fs::read(path).map_err(|e| AlbaError::io(path, e))?;
        let img = Arc::new(decode_image(&bytes).map_err(|e| {
            AlbaError::Unsupported(format!(
                "{}：{e}（RAW 解码待 alba-raw 合入）",
                path.display()
            ))
        })?);
        *last = Some((path.to_path_buf(), img.clone()));
        Ok(img)
    }
}

impl FileImageRenderer {
    fn linear(
        &self,
        source: Option<&Path>,
        recipe: &AlbaEditRecipe,
        max_edge_px: Option<u32>,
    ) -> Result<ImageF32> {
        let src = self.source_image(source)?;
        let img = match max_edge_px {
            Some(m) => fit_within(&src, m, m)?,
            None => (*src).clone(),
        };
        let gain = 2f32.powf(recipe.global.exposure_ev);
        let lut: Vec<f32> = (0..256)
            .map(|v| srgb_to_linear(v as f32 / 255.0) * gain)
            .collect();
        Ok(ImageF32 {
            width: img.width(),
            height: img.height(),
            domain: ColorDomain::LinearRec2020,
            data: img.as_raw().iter().map(|&v| lut[v as usize]).collect(),
        })
    }
}

impl PreviewRenderer for FileImageRenderer {
    fn render_display(
        &self,
        source: Option<&Path>,
        recipe: &AlbaEditRecipe,
        max_edge_px: Option<u32>,
    ) -> Result<RgbImage> {
        Ok(to_display_srgb8(&self.linear(
            source,
            recipe,
            max_edge_px,
        )?))
    }

    fn render_linear(
        &self,
        source: Option<&Path>,
        recipe: &AlbaEditRecipe,
        max_edge_px: Option<u32>,
    ) -> Result<Option<ImageF32>> {
        self.linear(source, recipe, max_edge_px).map(Some)
    }
}

/// 图库 + 看图 + 渲染器。
pub struct CatalogSurface<R: PreviewRenderer> {
    catalog: Mutex<Catalog>,
    renderer: R,
    thumbs_dir: PathBuf,
}

impl<R: PreviewRenderer> CatalogSurface<R> {
    /// `thumbs_dir`：灵感缩略图放哪（不存在会自动建）。
    pub fn new(catalog: Catalog, renderer: R, thumbs_dir: PathBuf) -> Self {
        Self {
            catalog: Mutex::new(catalog),
            renderer,
            thumbs_dir,
        }
    }

    /// 直接用图库（alba-app 初始化、测试准备数据用）。
    pub fn catalog(&self) -> MutexGuard<'_, Catalog> {
        self.catalog.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// 解析看图目标：配方正文、标签、原片路径。
    fn resolve(&self, t: &ReviewTarget) -> Result<(AlbaEditRecipe, String, Option<PathBuf>)> {
        let cat = self.catalog();
        let recipe = match (&t.recipe_id, &t.asset_id) {
            (Some(r), _) => cat.load(&RecipeId::new(r.as_str()))?,
            (None, Some(a)) => {
                let asset = AssetId::new(a.as_str());
                let head = cat
                    .head(&asset)?
                    .ok_or_else(|| AlbaError::NotFound(format!("照片 {a} 还没有配方")))?;
                cat.load(&head)?
            }
            (None, None) => return Err(AlbaError::NotFound("要给 recipe_id 或 asset_id".into())),
        };
        if t.asset_id
            .as_deref()
            .is_some_and(|a| a != recipe.asset_id.as_str())
        {
            return Err(AlbaError::Invalid("配方不属于指定照片".into()));
        }
        let path = cat
            .asset_locations(&recipe.asset_id)?
            .into_iter()
            .next()
            .map(PathBuf::from);
        let label = t.label.clone().unwrap_or_else(|| {
            if recipe.label.is_empty() {
                recipe.recipe_id.to_string()
            } else {
                recipe.label.clone()
            }
        });
        Ok((recipe, label, path))
    }

    fn view(&self, asset_id: &AssetId, recipe: Option<AlbaEditRecipe>) -> Result<RecipeView> {
        let cat = self.catalog();
        if recipe.as_ref().is_some_and(|r| &r.asset_id != asset_id) {
            return Err(AlbaError::Invalid("配方不属于指定照片".into()));
        }
        Ok(RecipeView {
            asset: cat.asset(asset_id)?,
            recipe,
            tree: cat.revision_tree(asset_id)?,
        })
    }

    /// 要改的那一版：给 recipe_id 用它；只给照片用当前版本，没有就先建根版本。
    fn target_recipe(&self, recipe_id: Option<&str>, asset_id: Option<&str>) -> Result<RecipeId> {
        let mut cat = self.catalog();
        if let Some(a) = asset_id {
            cat.asset(&AssetId::new(a)).map_err(|err| match err {
                AlbaError::NotFound(message) => AlbaError::Invalid(message),
                other => other,
            })?;
        }
        match (recipe_id, asset_id) {
            (Some(r), a) => {
                let id = RecipeId::new(r);
                let owner = cat.load(&id)?.asset_id;
                cat.asset(&owner)?;
                if let Some(asset) = a
                    && owner.as_str() != asset
                {
                    return Err(AlbaError::Invalid("配方不属于指定照片".into()));
                }
                Ok(id)
            }
            (None, Some(a)) => {
                let asset = AssetId::new(a);
                match cat.head(&asset)? {
                    Some(h) => Ok(h),
                    None => Ok(cat.create_root_recipe(&asset, "原始")?.recipe_id),
                }
            }
            (None, None) => Err(AlbaError::NotFound("要给 recipe_id 或 asset_id".into())),
        }
    }
}

// 仅在 MCP 输入边界拒绝拼写错误。图库与旧侧车仍保留扩展字段。
fn validate_patch(patch: &Value) -> Result<()> {
    if !patch.is_object() {
        return Err(AlbaError::Invalid("patch 应为对象".into()));
    }
    let r = AlbaEditRecipe::default();
    let mut schema = json!(r);
    schema["detail"] = json!(r.detail);
    schema["effects"] = json!(r.effects);
    schema["perspective"] = json!(r.perspective);
    schema["spots"] = json!([alba_model::SpotEdit::default()]);
    schema["filters"] = json!([alba_model::DeepLpfFilter::default()]);
    schema["regions"] = json!([alba_model::SemanticRegionEdit::default()]);
    schema["luts"] = json!([alba_model::AdaptiveLutLayer::default()]);
    fn visit(value: &Value, schema: &Value, path: &str, errors: &mut Vec<String>) {
        if let Some(items) = value.as_array()
            && let Some(template) = schema.get(0)
        {
            for (i, v) in items.iter().enumerate() {
                visit(v, template, &format!("{path}[{i}]"), errors);
            }
        }
        if let Some(obj) = value.as_object() {
            for (k, v) in obj {
                let key = format!("{path}.{k}");
                let Some(template) = schema.get(k) else {
                    errors.push(format!("未知参数键 {key}"));
                    continue;
                };
                let bounds = match k.as_str() {
                    "exposure_ev" => Some((-10., 10.)),
                    "temperature_k" => Some((1000., 50000.)),
                    "tint" => Some((-150., 150.)),
                    "sharpen_amount" => Some((0., 150.)),
                    "sharpen_radius" => Some((0.1, 10.)),
                    "contrast" | "highlights" | "shadows" | "whites" | "blacks" | "texture"
                    | "clarity" | "dehaze" | "vibrance" | "saturation" | "vignette_amount" => {
                        Some((-100., 100.))
                    }
                    "luminance_denoise" | "color_denoise" | "sharpen_detail"
                    | "sharpen_masking" | "grain_amount" => Some((0., 100.)),
                    "strength" | "opacity" => Some((0., 1.)),
                    _ => None,
                };
                if let (Some((lo, hi)), Some(x)) = (bounds, v.as_f64())
                    && !(lo..=hi).contains(&x)
                {
                    errors.push(format!("{key} 超出范围 [{lo}, {hi}]"));
                }
                if k == "shape" {
                    let shape = match v.get("kind").and_then(Value::as_str) {
                        Some("graduated") => alba_model::FilterShape::Graduated(Default::default()),
                        Some("radial") => alba_model::FilterShape::Radial(Default::default()),
                        Some("polynomial") => {
                            alba_model::FilterShape::Polynomial(Default::default())
                        }
                        _ => {
                            errors.push(format!("未知滤镜类型 {key}.kind"));
                            continue;
                        }
                    };
                    visit(v, &json!(shape), &key, errors);
                } else {
                    visit(v, template, &key, errors);
                }
            }
        }
    }
    let mut errors = Vec::new();
    visit(patch, &schema, "patch", &mut errors);
    if !errors.is_empty() {
        return Err(AlbaError::Invalid(errors.join("，")));
    }
    alba_catalog::json_merge_patch(&mut schema, patch);
    serde_json::from_value::<AlbaEditRecipe>(schema)?;
    Ok(())
}

fn ids(v: &[String]) -> Vec<AssetId> {
    v.iter().map(|s| AssetId::new(s.as_str())).collect()
}

impl<R: PreviewRenderer> AlbaControlSurface for CatalogSurface<R> {
    fn catalog_list(&self, q: &CatalogQuery) -> Result<Vec<alba_catalog::AssetRecord>> {
        self.catalog().assets(&AssetFilter {
            query: q.query.clone().filter(|s| !s.trim().is_empty()),
            album_id: q.album_id.clone(),
            min_rating: q.min_rating,
            flag: q.flag,
            color_label: q.color_label.clone(),
            scope: q.scope.into(),
            limit: Some(q.limit.unwrap_or(50)),
            offset: q.offset,
        })
    }

    fn catalog_update(&self, u: &CatalogUpdate) -> Result<Vec<alba_catalog::AssetRecord>> {
        let mut cat = self.catalog();
        let mut out = Vec::new();
        for id in ids(&u.asset_ids) {
            if u.rating.is_some() || u.flag.is_some() || u.color_label.is_some() {
                cat.set_asset_marks(&id, u.rating, u.flag, u.color_label.as_deref())?;
            }
            match u.trashed {
                Some(true) => cat.trash_asset(&id)?,
                Some(false) => cat.restore_asset(&id)?,
                None => {}
            }
            out.push(cat.asset(&id)?);
        }
        Ok(out)
    }

    fn album_manage(&self, a: &AlbumAction) -> Result<Vec<alba_catalog::AlbumRecord>> {
        let mut cat = self.catalog();
        let need_id = || {
            a.album_id
                .clone()
                .ok_or_else(|| AlbaError::NotFound("这个操作要给 album_id".into()))
        };
        match a.action.as_str() {
            "list" | "" => cat.albums(a.scope.into()),
            "create" => Ok(vec![cat.create_album(
                a.name.as_deref().unwrap_or("新相册"),
                a.description.as_deref().unwrap_or(""),
            )?]),
            "update" => Ok(vec![cat.update_album(
                &need_id()?,
                a.name.as_deref(),
                a.description.as_deref(),
                a.sort_order,
            )?]),
            "trash" => {
                let id = need_id()?;
                cat.trash_album(&id)?;
                Ok(vec![cat.album(&id)?])
            }
            "restore" => {
                let id = need_id()?;
                cat.restore_album(&id)?;
                Ok(vec![cat.album(&id)?])
            }
            "add" => {
                let id = need_id()?;
                cat.add_to_album(&id, &ids(&a.asset_ids))?;
                Ok(vec![cat.album(&id)?])
            }
            "remove" => {
                let id = need_id()?;
                cat.remove_from_album(&id, &ids(&a.asset_ids))?;
                Ok(vec![cat.album(&id)?])
            }
            other => Err(AlbaError::Unsupported(format!(
                "相册操作 {other}（可用 list/create/update/trash/restore/add/remove）"
            ))),
        }
    }

    fn recipe_get(&self, g: &RecipeGet) -> Result<RecipeView> {
        let (asset, recipe) = {
            let cat = self.catalog();
            match (&g.recipe_id, &g.asset_id) {
                (Some(r), _) => {
                    let recipe = cat.load(&RecipeId::new(r.as_str()))?;
                    (
                        g.asset_id
                            .as_deref()
                            .map(AssetId::new)
                            .unwrap_or_else(|| recipe.asset_id.clone()),
                        Some(recipe),
                    )
                }
                (None, Some(a)) => {
                    let asset = AssetId::new(a.as_str());
                    let recipe = cat.head(&asset)?.map(|h| cat.load(&h)).transpose()?;
                    (asset, recipe)
                }
                (None, None) => {
                    return Err(AlbaError::NotFound("要给 recipe_id 或 asset_id".into()));
                }
            }
        };
        self.view(&asset, recipe)
    }

    fn recipe_patch(&self, p: &RecipePatch) -> Result<AlbaEditRecipe> {
        validate_patch(&p.patch)?;
        let target = self.target_recipe(p.recipe_id.as_deref(), p.asset_id.as_deref())?;
        let mut cat = self.catalog();
        if p.as_branch {
            cat.branch_recipe(&target, p.label.as_deref(), Some(&p.patch), true)
        } else {
            let mut patch = p.patch.clone();
            if let (Some(label), Value::Object(m)) = (&p.label, &mut patch) {
                m.insert("label".into(), json!(label));
            }
            cat.patch_recipe(&target, &patch)
        }
    }

    fn recipe_branch(&self, b: &RecipeBranch) -> Result<AlbaEditRecipe> {
        if let Some(patch) = &b.patch {
            validate_patch(patch)?;
        }
        let set_head = b.set_head.unwrap_or(true);
        if let Some(preset) = &b.preset_id {
            let asset = match (&b.asset_id, &b.from_recipe_id) {
                (Some(a), _) => AssetId::new(a.as_str()),
                (None, Some(r)) => self.catalog().load(&RecipeId::new(r.as_str()))?.asset_id,
                (None, None) => return Err(AlbaError::NotFound("套预设要给 asset_id".into())),
            };
            let parent = match &b.from_recipe_id {
                Some(r) => Some(RecipeId::new(r.as_str())),
                None => self.catalog().head(&asset)?,
            };
            let mut cat = self.catalog();
            cat.asset(&asset)?;
            let mut recipe = cat.apply_preset(preset, &asset, parent.as_ref(), set_head)?;
            if b.label.is_some() || b.patch.is_some() {
                let mut patch = b.patch.clone().unwrap_or_else(|| json!({}));
                if let (Some(label), Value::Object(m)) = (&b.label, &mut patch) {
                    m.insert("label".into(), json!(label));
                }
                recipe = cat.patch_recipe(&recipe.recipe_id, &patch)?;
            }
            return Ok(recipe);
        }
        let from = self.target_recipe(b.from_recipe_id.as_deref(), b.asset_id.as_deref())?;
        self.catalog()
            .branch_recipe(&from, b.label.as_deref(), b.patch.as_ref(), set_head)
    }

    fn recipe_manage(&self, a: &RecipeAction) -> Result<RecipeView> {
        let id = RecipeId::new(a.recipe_id.as_str());
        let recipe = {
            let mut cat = self.catalog();
            let recipe = cat.load(&id)?;
            cat.asset(&recipe.asset_id)?;
            match a.action.as_str() {
                "set_head" => cat.set_head(&recipe.asset_id, &id)?,
                "trash" => cat.trash(&id)?,
                "restore" => cat.restore(&id)?,
                other => {
                    return Err(AlbaError::Unsupported(format!(
                        "配方操作 {other}（可用 set_head/trash/restore）"
                    )));
                }
            }
            cat.load(&id)?
        };
        let asset = recipe.asset_id.clone();
        self.view(&asset, Some(recipe))
    }

    fn review_sheet(&self, s: &ReviewSheet) -> Result<ReviewOutput> {
        if s.targets.is_empty() || s.targets.len() > 4 {
            return Err(AlbaError::Unsupported(format!(
                "要 1…4 个目标，收到 {}",
                s.targets.len()
            )));
        }
        let mut rendered = Vec::new();
        for t in &s.targets {
            let (recipe, label, path) = self.resolve(t)?;
            let edge = match s.tier {
                Tier::Light => 1200,
                Tier::Medium => 1600,
                Tier::High => 2560,
            };
            let img = self
                .renderer
                .render_display(path.as_deref(), &recipe, Some(edge))?;
            rendered.push((recipe.recipe_id.to_string(), label, img));
        }
        match s.tier {
            Tier::Light => {
                let tiles: Vec<SheetTile> = rendered
                    .iter()
                    .map(|(_, label, img)| SheetTile {
                        label: label.clone(),
                        image: img,
                    })
                    .collect();
                let sheet = contact_sheet(&tiles, &SheetSpec::default())?;
                let mut meta = serde_json::to_value(&sheet)?;
                meta["recipe_ids"] = json!(rendered.iter().map(|r| &r.0).collect::<Vec<_>>());
                Ok(ReviewOutput {
                    meta,
                    images: vec![EncodedImage {
                        mime: "image/jpeg".into(),
                        bytes: sheet.jpeg,
                    }],
                })
            }
            tier => {
                let (edge, q) = if tier == Tier::Medium {
                    (1600, 82)
                } else {
                    (2560, 90)
                };
                let mut images = Vec::new();
                let mut items = Vec::new();
                for (id, label, img) in &rendered {
                    let (bytes, w, h) = preview_jpeg(img, edge, q)?;
                    items.push(json!({"recipe_id": id, "label": label, "width_px": w, "height_px": h, "bytes": bytes.len(), "quality": q}));
                    images.push(EncodedImage {
                        mime: "image/jpeg".into(),
                        bytes,
                    });
                }
                Ok(ReviewOutput {
                    meta: json!({"tier": tier, "images": items}),
                    images,
                })
            }
        }
    }

    fn review_crops(&self, c: &ReviewCrops) -> Result<ReviewOutput> {
        let (recipe, label, path) = self.resolve(&c.target)?;
        let tile = c.tile_px.unwrap_or(192);
        let img = self
            .renderer
            .render_display(path.as_deref(), &recipe, None)?;
        let mut boxes: Vec<(String, CropBox)> = c
            .boxes
            .iter()
            .enumerate()
            .map(|(i, b)| {
                (
                    b.label.clone().unwrap_or_else(|| format!("#{}", i + 1)),
                    CropBox::square_at(b.x, b.y, tile, img.width(), img.height()),
                )
            })
            .collect();
        let mut auto_meta = Vec::new();
        if c.auto.unwrap_or(c.boxes.is_empty()) {
            for p in auto_crops(&img, tile) {
                boxes.push((p.label.clone(), p.crop));
                auto_meta.push(p);
            }
        }
        let sheet = crop_sheet(&img, &boxes, tile)?;
        let meta = json!({
            "recipe_id": recipe.recipe_id, "label": label,
            "source_width_px": img.width(), "source_height_px": img.height(),
            "sheet": sheet, "auto": auto_meta,
            "note": "每块都是原图 1:1 像素（无缩放、无损 WebP），box 为原图坐标"
        });
        Ok(ReviewOutput {
            meta,
            images: vec![EncodedImage {
                mime: "image/webp".into(),
                bytes: sheet.webp,
            }],
        })
    }

    fn review_diagnostics(&self, t: &ReviewTarget) -> Result<DiagnosticsView> {
        let (recipe, _, path) = self.resolve(t)?;
        let linear = self
            .renderer
            .render_linear(path.as_deref(), &recipe, None)?;
        let display = match &linear {
            Some(l) => to_display_srgb8(l),
            None => self
                .renderer
                .render_display(path.as_deref(), &recipe, None)?,
        };
        let diagnostics = Diagnostics {
            linear: linear.as_ref().map(linear_stats),
            output: Some(output_stats(&display)),
        };
        Ok(DiagnosticsView {
            recipe_id: recipe.recipe_id.to_string(),
            width_px: display.width(),
            height_px: display.height(),
            summary_zh: diagnostics.summary_zh(),
            diagnostics,
        })
    }

    fn presets_search(&self, q: &PresetQuery) -> Result<Vec<alba_catalog::PresetRecord>> {
        let cat = self.catalog();
        if let Some(id) = &q.preset_id {
            return Ok(vec![cat.preset(id)?]);
        }
        cat.presets(&PresetFilter {
            query: q.query.clone().filter(|s| !s.trim().is_empty()),
            kind: q.kind.clone(),
            format: None,
            tag: q.tag.clone(),
            scene: q.scene.clone(),
            favorite_only: q.favorite_only,
            include_duplicates: q.include_duplicates,
            scope: q.scope.into(),
            limit: Some(q.limit.unwrap_or(20)),
            offset: q.offset,
        })
    }

    fn inspirations_search(
        &self,
        q: &InspirationQuery,
    ) -> Result<Vec<alba_catalog::InspirationRecord>> {
        self.catalog().search_inspirations(
            q.query.as_deref().filter(|s| !s.trim().is_empty()),
            q.vector.as_deref(),
            q.scope.into(),
            q.limit.unwrap_or(20) as usize,
        )
    }

    fn inspirations_add(&self, a: &InspirationAdd) -> Result<alba_catalog::InspirationRecord> {
        let bytes = match (&a.image_path, &a.image_base64) {
            (Some(p), _) => std::fs::read(p).map_err(|e| AlbaError::io(p, e))?,
            (None, Some(b)) => base64::engine::general_purpose::STANDARD
                .decode(b.trim())
                .map_err(|e| AlbaError::Decode(format!("base64：{e}")))?,
            (None, None) => {
                return Err(AlbaError::NotFound(
                    "要给 image_path 或 image_base64".into(),
                ));
            }
        };
        let sha = alba_catalog::sha256_hex(&bytes);
        let thumb = fit_within(&decode_image(&bytes)?, 512, 512)?;
        let thumb_bytes = encode_webp_lossless(&thumb)?;
        std::fs::create_dir_all(&self.thumbs_dir)
            .map_err(|e| AlbaError::io(&self.thumbs_dir, e))?;
        let thumb_path = self.thumbs_dir.join(format!("{sha}.webp"));
        std::fs::write(&thumb_path, &thumb_bytes).map_err(|e| AlbaError::io(&thumb_path, e))?;
        let source = if a.source.is_empty() {
            a.image_path.clone().unwrap_or_default()
        } else {
            a.source.clone()
        };
        self.catalog()
            .upsert_inspiration(&alba_catalog::InspirationInput {
                sha256: sha,
                title: a.title.clone(),
                source,
                thumb_path: thumb_path.to_string_lossy().into_owned(),
                thumb_sha256: alba_catalog::sha256_hex(&thumb_bytes),
                embedding: a.embedding.clone(),
                embedding_model: a.embedding_model.clone(),
                style_card: a.style_card.clone(),
                tags: a.tags.clone(),
                note: a.note.clone(),
                extra: Default::default(),
            })
    }

    fn taste_record_choice(&self, c: &TasteChoice) -> Result<alba_catalog::ComparisonRecord> {
        let mut cat = self.catalog();
        let chosen = cat.load(&RecipeId::new(c.chosen_recipe_id.as_str()))?;
        let rejected = c
            .rejected_recipe_ids
            .iter()
            .map(|r| cat.load(&RecipeId::new(r.as_str())))
            .collect::<Result<Vec<_>>>()?;
        let scene = SceneBucket::from_text(if c.scene.is_empty() {
            "landscape"
        } else {
            &c.scene
        });
        let asset = chosen.asset_id.clone();
        cat.record_comparison(&scene, Some(&asset), &chosen, &rejected, &c.note)
    }

    fn jobs_submit(&self, j: &JobSubmit) -> Result<alba_catalog::JobRecord> {
        self.catalog().submit_job(&j.kind, &j.spec, j.total)
    }

    fn jobs_status(&self, q: &JobQuery) -> Result<Vec<alba_catalog::JobRecord>> {
        let cat = self.catalog();
        match &q.job_id {
            Some(id) => Ok(vec![cat.job(id)?]),
            None => cat.jobs(
                q.status.as_deref(),
                q.kind.as_deref(),
                q.scope.into(),
                Some(q.limit.unwrap_or(20)),
            ),
        }
    }

    fn asset_source_path(&self, asset_id: &str) -> Result<Option<PathBuf>> {
        let cat = self.catalog();
        Ok(cat
            .asset_locations(&AssetId::new(asset_id))?
            .into_iter()
            .next()
            .map(PathBuf::from))
    }
}

#[cfg(test)]
mod regression {
    use super::*;
    #[test]
    fn import_two_photos_and_export_real_dimensions() {
        let root = std::env::temp_dir().join(alba_catalog::new_id("mcp_regression"));
        std::fs::create_dir_all(&root).unwrap();
        let mut cat = Catalog::open_in_memory().unwrap();
        for i in 1..=2 {
            let dir = root.join(i.to_string());
            std::fs::create_dir(&dir).unwrap();
            let p = dir.join("same.png");
            image::RgbImage::from_pixel(80, 40, image::Rgb([10 * i, 20, 10]))
                .save(&p)
                .unwrap();
            let mut legacy =
                AlbaEditRecipe::new(AssetId::new("same.png"), RecipeId::new("cli_dev"));
            legacy.global.exposure_ev = i as f32;
            std::fs::write(
                alba_catalog::sidecar_path_for(&p),
                legacy.to_json().unwrap(),
            )
            .unwrap();
            let asset = cat.import_file(&p).unwrap();
            assert_eq!(asset.asset_id, alba_app::canonical_asset_id(&p).unwrap());
        }
        let surface = CatalogSurface::new(cat, FileImageRenderer::default(), root.clone());
        let assets = surface.catalog_list(&CatalogQuery::default()).unwrap();
        assert_eq!(assets.len(), 2);
        let recipes: Vec<_> = assets
            .iter()
            .map(|a| {
                let view = surface
                    .recipe_get(&RecipeGet {
                        asset_id: Some(a.asset_id.to_string()),
                        recipe_id: None,
                    })
                    .unwrap();
                let r = view.recipe.unwrap();
                assert_eq!(r.asset_id, a.asset_id);
                r
            })
            .collect();
        assert_ne!(recipes[0].recipe_id, recipes[1].recipe_id);
        assert_ne!(recipes[0].global.exposure_ev, recipes[1].global.exposure_ev);
        assert!(
            surface
                .recipe_get(&RecipeGet {
                    asset_id: Some(assets[0].asset_id.to_string()),
                    recipe_id: Some(recipes[1].recipe_id.to_string())
                })
                .is_err()
        );
        let out = root.join("export.png");
        let mut req = ProExportToolRequest {
            asset_id: Some(assets[0].asset_id.to_string()),
            format: "fake".into(),
            output_path: out.display().to_string(),
            long_edge_px: Some(32),
            ..Default::default()
        };
        assert!(surface.pro_export(&req).is_err());
        assert!(!out.exists());
        req.format = "png16".into();
        let res = surface.pro_export(&req).unwrap();
        assert_eq!(res["width"], 32);
        assert_eq!(res["height"], 16);
        assert_eq!(image::image_dimensions(&out).unwrap(), (32, 16));
        let schema = serde_json::to_value(schemars::schema_for!(ProExportToolRequest)).unwrap();
        assert!(
            schema["properties"]["format"]["enum"]
                .as_array()
                .unwrap()
                .contains(&json!("avif10-p3"))
        );
        let proof = surface
            .masterlab_run(&MasterLabToolRequest {
                action: "soft_proof".into(),
                file_paths: vec![out.display().to_string()],
                output_path: Some(root.join("proof.jpg").display().to_string()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            image::image_dimensions(proof["output_path"].as_str().unwrap()).unwrap(),
            (32, 16)
        );
        std::fs::remove_dir_all(root).unwrap();
    }
}
