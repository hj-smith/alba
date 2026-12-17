//! Alba（晨曦）L4 统一确定性工作流（`.alba-flow.json`）引擎（设计 2 + 设计 5 核心底座）。
//!
//! 同一份 `.alba-flow.json` 将常规白盒配方、全套专业后期算子、超人类 `AiProgram` 以及
//! `OpticalLabConfig`（三层银盐胶片/物理线性散景/变形炫光）打包成单一跨端契约，
//! 在**桌面端、命令行（`alba run-flow`）、联机热文件夹、外部 MCP Agent** 四端跑出 100% 确定性一致的像素！

use std::path::{Path, PathBuf};
use std::time::Instant;

use alba_ai_ops::AiProgram;
use alba_model::{AlbaEditRecipe, AlbaError, ColorDomain, Extra, Result};
use serde::{Deserialize, Serialize};

use crate::engine::{DevelopOptions, is_raw_file, write_sidecar_atomic};
use crate::masterlab_ops::OpticalLabConfig;
use crate::pro_ops::export_raw_pro;
use serde_json::{Value, json};

/// 跨四端统一可复用、可分享的 `.alba-flow.json` 工作流文件格式。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", remote = "Self")]
pub struct AlbaWorkflow {
    pub schema: String,
    pub name: String,
    pub persona: String,
    pub description: String,
    pub recipe: AlbaEditRecipe,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ai_program: Option<AiProgram>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optical_lab: Option<OpticalLabConfig>,
    /// 目标导出格式（`"jpeg"` / `"tiff16"` / `"png16"` / `"psd16"` / `"avif"` / `"avif-pq"` / `"exr"` / `"ultrahdr"`）
    #[serde(skip_serializing_if = "Option::is_none")]
    pub export_format: Option<String>,
    pub export_quality: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_space: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Serialize for AlbaWorkflow {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        AlbaWorkflow::serialize(self, serializer)
    }
}
impl<'de> Deserialize<'de> for AlbaWorkflow {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let mut v = Value::deserialize(d)?;
        // 错误类型直接交给反序列化器，避免对非对象做可变键索引。
        for key in ["global", "detail", "effects", "perspective", "geometry"] {
            if let Some(value) = v["recipe"].get(key)
                && !value.is_null()
                && !value.is_object()
            {
                return Err(serde::de::Error::custom(format!("recipe.{key} 应为对象")));
            }
        }
        migrate_workflow(&mut v);
        AlbaWorkflow::deserialize(v).map_err(serde::de::Error::custom)
    }
}

fn number(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(default)
}

fn rename(v: &mut Value, from: &str, to: &str) {
    if let Some(obj) = v.as_object_mut()
        && let Some(value) = obj.remove(from)
    {
        obj.entry(to).or_insert(value);
    }
}

fn move_to(v: &mut Value, src: &str, dst: &str, from: &str, to: &str) {
    if let Some(value) = v
        .get_mut(src)
        .and_then(Value::as_object_mut)
        .and_then(|m| m.remove(from))
    {
        v[dst][to] = value;
    }
}

fn migrate_workflow(v: &mut Value) {
    for (a, b) in [
        ("optical_lab", "opticalLab"),
        ("ai_program", "aiProgram"),
        ("export_format", "exportFormat"),
        ("color_space", "colorSpace"),
        ("export_quality", "exportQuality"),
    ] {
        rename(v, a, b);
    }
    for (key, out) in [
        ("format", "exportFormat"),
        ("quality", "exportQuality"),
        ("colorSpace", "colorSpace"),
        ("color_space", "colorSpace"),
    ] {
        if v[out].is_null() && !v["export"][key].is_null() {
            v[out] = v["export"][key].clone();
        }
    }
    if let Some(o) = v.get_mut("opticalLab").filter(|o| o.is_object()) {
        migrate_optical(o);
    }
    if let Some(recipe) = v.get_mut("recipe").filter(|v| v.is_object()) {
        migrate_recipe(recipe);
    }
}

fn migrate_optical(o: &mut Value) {
    for (from, to) in [
        ("film_enabled", "filmEnabled"),
        ("enabled", "filmEnabled"),
        ("filmStock", "filmPreset"),
        ("film_preset", "filmPreset"),
        ("hd_r", "hdR"),
        ("hd_g", "hdG"),
        ("hd_b", "hdB"),
        ("dir_inhibition", "dirInhibition"),
        ("bokeh_enabled", "bokehEnabled"),
        ("bokeh_shape", "bokehKernel"),
        ("bokehShape", "bokehKernel"),
        ("bokeh_f_stop", "bokehFStop"),
        ("bokeh_focus_x", "bokehFocusX"),
        ("bokeh_focus_y", "bokehFocusY"),
        ("bokeh_focus_depth", "focusDepth"),
        ("bokehFocusDepth", "focusDepth"),
        ("bokehFocusBand", "focusBand"),
        ("bokeh_focus_band", "focusBand"),
        ("anamorphic_enabled", "flareEnabled"),
        ("anamorphicEnabled", "flareEnabled"),
        ("anamorphic_tint", "flareTint"),
        ("anamorphicTint", "flareTint"),
        ("anamorphic_strength", "anamorphicStrength"),
        ("anamorphic_threshold", "flareThreshold"),
        ("anamorphicThreshold", "flareThreshold"),
    ] {
        rename(o, from, to);
    }
    if o["layerTone"].is_null() && o["hdR"].is_object() {
        o["layerTone"]=json!(["hdR","hdG","hdB"].map(|k|{
            let layer=&o[k];
            json!({"gamma":number(layer,"contrast",1.),"toe":number(layer,"toe",20.)/20.,"shoulder":number(layer,"shoulder",35.)/35.})
        }));
    }
    if let Some(d) = o["dirInhibition"].as_f64() {
        o["dirMatrixStrength"] = json!(d / 100.);
    }
    if let Some(s) = o["anamorphicStrength"].as_f64() {
        o["flareStrength"] = json!(s / 100.);
    }
    if let Some(f) = o["bokehFStop"].as_f64() {
        o["bokehMaxRadiusPx"] = json!((26. / f.clamp(1.2, 8.)).clamp(2.5, 24.));
    }
    if o["bokehFocusX"].is_number() || o["bokehFocusY"].is_number() {
        o["focusPointXy"] = json!([number(o, "bokehFocusX", 0.5), number(o, "bokehFocusY", 0.5)]);
    }
}

// 迁移已知键，其余仍由各层 flatten 保存。已迁移的核心配方重复读取不再换算单位。
fn migrate_recipe(r: &mut Value) {
    for (from, to) in [
        ("exposureEv", "exposure_ev"),
        ("temperatureK", "temperature_k"),
        ("tempKelvin", "temperature_k"),
        ("highlightReconstruction", "highlight_reconstruction"),
        ("lensCorrection", "lens_correction"),
        ("lut_id", "lutId"),
        ("lut_strength", "lutStrength"),
        ("toneMapper", "tone_mapper"),
        ("toneCurve", "tone_curve"),
        ("colorGrading", "color_grading"),
        ("aiProgram", "ai_program"),
        ("opticalLab", "optical_lab"),
    ] {
        rename(r, from, to);
    }
    if let Some(look) = r.get("look").filter(|v| v.is_object())
        && let Some(id) = look.get("lut_id").or_else(|| look.get("lutId"))
    {
        let strength = look
            .get("strength")
            .or_else(|| look.get("lut_strength"))
            .and_then(Value::as_f64)
            .unwrap_or(1.);
        let id = id.clone();
        r["lutId"] = id;
        r["lutStrength"] = json!(if strength <= 1. {
            strength * 100.
        } else {
            strength
        });
    }
    if let Some(opt) = r.get_mut("optical_lab").filter(|v| v.is_object()) {
        migrate_optical(opt);
    }
    for k in [
        "exposure_ev",
        "contrast",
        "highlights",
        "shadows",
        "whites",
        "blacks",
        "vibrance",
        "saturation",
        "tone_mapper",
        "tone_curve",
        "color_grading",
        "hsl",
        "temp_kelvin",
        "temperature_k",
        "tint",
        "texture",
        "dehaze",
        "clarity",
        "crop",
        "highlight_reconstruction",
        "lens_correction",
        "tempOffset",
        "tintOffset",
        "lutId",
        "lutStrength",
    ] {
        if let Some(v) = r.as_object_mut().unwrap().remove(k) {
            r["global"][k] = v;
        }
    }
    for (from, to) in [
        ("temp_kelvin", "temperature_k"),
        ("temperatureK", "temperature_k"),
        ("highlightReconstruction", "highlight_reconstruction"),
        ("lensCorrection", "lens_correction"),
        ("toneMapper", "tone_mapper"),
        ("toneCurve", "tone_curve"),
        ("colorGrading", "color_grading"),
        ("exposureEv", "exposure_ev"),
        ("lut_id", "lutId"),
        ("lut_strength", "lutStrength"),
    ] {
        if let Some(g) = r.get_mut("global") {
            rename(g, from, to);
        }
    }
    for (from, to) in [
        ("sharpening", "sharpen_amount"),
        ("sharpen_radius", "sharpen_radius"),
        ("sharpen_masking", "sharpen_masking"),
        ("denoise_luma", "luminance_denoise"),
        ("denoise_color", "color_denoise"),
    ] {
        move_to(r, "global", "detail", from, to);
    }
    for k in [
        "vignette_amount",
        "vignette_midpoint",
        "vignette_roundness",
        "vignette_feather",
        "grain_amount",
        "grain_size",
        "grain_roughness",
    ] {
        move_to(r, "global", "effects", k, k);
    }
    for k in ["clarity", "texture", "dehaze"] {
        move_to(r, "detail", "global", k, k);
    }
    if let Some(d) = r.get_mut("detail") {
        for (from, to) in [
            ("sharpening", "sharpen_amount"),
            ("sharpenRadius", "sharpen_radius"),
            ("sharpenDetail", "sharpen_detail"),
            ("sharpenMasking", "sharpen_masking"),
            ("denoiseLuma", "luminance_denoise"),
            ("denoiseColor", "color_denoise"),
        ] {
            rename(d, from, to);
        }
    }
    if let Some(e) = r.get_mut("effects") {
        for (from, to) in [
            ("vignetteAmount", "vignette_amount"),
            ("vignetteMidpoint", "vignette_midpoint"),
            ("vignetteRoundness", "vignette_roundness"),
            ("vignetteFeather", "vignette_feather"),
            ("vignetteHighlights", "vignette_highlights"),
            ("grainAmount", "grain_amount"),
            ("grainSize", "grain_size"),
            ("grainRoughness", "grain_roughness"),
        ] {
            rename(e, from, to);
        }
    }
    for (from, to) in [
        ("straighten_deg", "straightenDeg"),
        ("perspective_v", "perspectiveV"),
        ("perspective_h", "perspectiveH"),
        ("flip_h", "flipH"),
        ("flip_v", "flipV"),
    ] {
        move_to(r, "global", "geometry", from, to);
    }
    if let Some(mut geo) = r
        .as_object_mut()
        .unwrap()
        .remove("geometry")
        .filter(Value::is_object)
    {
        if let Some(mut crop) = geo
            .as_object_mut()
            .unwrap()
            .remove("crop")
            .filter(Value::is_object)
        {
            let x = number(&crop, "x", 0.);
            let y = number(&crop, "y", 0.);
            crop["right"] = json!((x + number(&crop, "w", 1.)).min(1.));
            crop["bottom"] = json!((y + number(&crop, "h", 1.)).min(1.));
            crop["left"] = json!(x);
            crop["top"] = json!(y);
            r["global"]["crop"] = crop;
        }
        let angle = number(&geo, "straightenDeg", 0.);
        r["global"]["crop"]["angle_deg"] = json!(-angle);
        if geo["autoInscribe"].is_null() {
            geo["autoInscribe"] = json!(
                angle != 0.
                    || number(&geo, "perspectiveV", 0.) != 0.
                    || number(&geo, "perspectiveH", 0.) != 0.
            );
        }
        for (from, to) in [
            ("perspectiveV", "vertical"),
            ("perspectiveH", "horizontal"),
            ("flipH", "flip_h"),
            ("flipV", "flip_v"),
            ("autoInscribe", "auto_inscribe"),
        ] {
            rename(&mut geo, from, to);
        }
        r["perspective"] = geo;
    }
    if let Some(g) = r.get_mut("global").filter(|v| v.is_object()) {
        if let Some(t) = g
            .as_object_mut()
            .unwrap()
            .remove("tempOffset")
            .and_then(|v| v.as_f64())
            .filter(|x| *x != 0.0)
        {
            g["temperature_k"] = json!((5500. + 35. * t).clamp(2000., 15000.));
        }
        if let Some(t) = g
            .as_object_mut()
            .unwrap()
            .remove("tintOffset")
            .and_then(|v| v.as_f64())
            .filter(|x| x.abs() > 0.01)
        {
            g["tint"] = json!(t);
        }
        if let Some(tc) = g.get_mut("tone_curve") {
            rename(tc, "rgb", "luma");
            for k in ["luma", "red", "green", "blue"] {
                if let Some(points) = tc.get_mut(k).and_then(Value::as_array_mut) {
                    for p in points {
                        if p.is_object() {
                            *p = json!([p["x"], p["y"]]);
                        }
                    }
                }
            }
        }
        if g["hsl"].is_object() {
            let bands = [
                "red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta",
            ]
            .map(|name| {
                let mut b = g["hsl"]
                    .as_object_mut()
                    .unwrap()
                    .remove(name)
                    .unwrap_or(json!({}));
                if let Some(v) = b.as_object_mut().and_then(|m| m.remove("hue")) {
                    b["hue_shift_deg"] = json!(v.as_f64().unwrap_or_default() * 0.3);
                }
                rename(&mut b, "sat", "chroma");
                rename(&mut b, "lum", "lightness");
                b
            });
            if g["hsl"].as_object().is_some_and(|m| !m.is_empty()) {
                g["hsl_extra"] = g["hsl"].take();
            }
            g["hsl"] = json!(bands);
        }
        for key in ["shadows", "midtones", "highlights", "global"] {
            if let Some(w) = g.get_mut("color_grading").and_then(|cg| cg.get_mut(key)) {
                rename(w, "hue", "hue_deg");
                rename(w, "sat", "chroma");
                rename(w, "lum", "luminance");
            }
        }
        let source = g.as_object_mut().unwrap().remove("lutId");
        let amount = g
            .as_object_mut()
            .unwrap()
            .remove("lutStrength")
            .and_then(|v| v.as_f64())
            .unwrap_or(100.)
            / 100.;
        if let Some(id) =
            source.filter(|id| id.as_str().is_some_and(|s| !s.is_empty() && s != "none"))
        {
            r["luts"] = json!([{"id":"ui_look_lut","source":id,"strength":amount,"enabled":true}]);
        }
    }
    if let Some(Value::Array(mut masks)) = r.as_object_mut().unwrap().remove("masks") {
        for m in &mut masks {
            migrate_mask(m);
        }
        r["filters"] = Value::Array(masks);
    }
    if let Some(spots) = r.get_mut("spots").and_then(Value::as_array_mut) {
        for spot in spots.iter_mut().filter(|s| s["x"].is_number()) {
            spot["target_xy"] = json!([spot["x"], spot["y"]]);
            if spot["srcX"].is_number() && spot["srcY"].is_number() {
                spot["source_xy"] = json!([spot["srcX"], spot["srcY"]]);
            }
            rename(spot, "radius", "radius_norm");
            spot["feather"] = json!(number(spot, "feather", 40.) / 100.);
            spot["opacity"] = json!(number(spot, "opacity", 100.) / 100.);
            spot.as_object_mut().unwrap().remove("x");
        }
    }
}

fn migrate_mask(m: &mut Value) {
    let Some(obj) = m.as_object_mut() else { return };
    let mut adj = obj.remove("adjustments").unwrap_or(json!({}));
    for (from, to) in [
        ("exposureEv", "exposure_ev"),
        ("temperatureK", "temperature_k"),
        ("tempKelvin", "temperature_k"),
        ("highlightReconstruction", "highlight_reconstruction"),
        ("lensCorrection", "lens_correction"),
        ("lut_id", "lutId"),
        ("lut_strength", "lutStrength"),
        ("tempOffset", "temperature"),
        ("tintOffset", "tint"),
    ] {
        rename(&mut adj, from, to);
    }
    let n = |k, d| number(m, k, d);
    let kind = m["kind"].as_str().unwrap_or("linear");
    let shape = match kind {
        "ai_subject" | "ai_sky" => {
            let mut shape = json!({"kind":kind,"feather":n("feather",10.)/100.});
            if m["cx"].is_number() {
                shape["center"] = json!([n("cx", 0.5), n("cy", 0.5)]);
            }
            if m["rx"].is_number() {
                shape["radius"] = json!([n("rx", 0.68 / 1.15), n("ry", 0.68 / 1.35)]);
            }
            shape
        }
        "radial" => {
            json!({"kind":"radial","center":[n("cx",0.5),n("cy",0.5)],"radius":[n("rx",0.25),n("ry",0.25)],"angle_deg":n("angleDeg",0.),"feather":n("feather",50.)/100.})
        }
        "luma_range" => {
            json!({"kind":"luminance_range","min_l":n("lumaMin",50.)/100.,"max_l":n("lumaMax",100.)/100.,"feather":n("lumaFeather",15.)/100.})
        }
        "color_range" => {
            json!({"kind":kind,"hue_deg":n("targetHue",210.),"chroma":n("minSat",25.)/300.,"tolerance":n("hueTolerance",35.)/360.,"feather":n("colorFeather",20.)/400.})
        }
        "linear" | "graduated" => {
            json!({"kind":"graduated","start":[n("x1",0.5),n("y1",0.)],"end":[n("x2",0.5),n("y2",0.5)]})
        }
        _ => m.clone(),
    };
    m["strength"] = json!(n("opacity", 100.) / 100.);
    m["shape"] = shape;
    m["adjust"] = adj;
}

impl Default for AlbaWorkflow {
    fn default() -> Self {
        Self {
            schema: "alba-flow/v1".into(),
            name: "Alba 默认工作流".into(),
            persona: "commercial".into(),
            description: String::new(),
            recipe: AlbaEditRecipe::default(),
            ai_program: None,
            optical_lab: None,
            export_format: None,
            export_quality: 94,
            color_space: Some("srgb".into()),
            extra: Extra::new(),
        }
    }
}

impl AlbaWorkflow {
    /// 从磁盘读取 `.alba-flow.json`。
    pub fn load_file(path: &Path) -> Result<Self> {
        let txt = std::fs::read_to_string(path).map_err(|e| AlbaError::io(path, e))?;
        serde_json::from_str(&txt)
            .map_err(|e| AlbaError::Decode(format!("解析工作流 {} 失败：{e}", path.display())))
    }

    /// 原子写出 `.alba-flow.json`。
    pub fn save_file(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| AlbaError::io(parent, e))?;
        }
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| AlbaError::Render(format!("序列化工作流失败：{e}")))?;
        let tmp = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
        std::fs::write(&tmp, body).map_err(|e| AlbaError::io(&tmp, e))?;
        std::fs::rename(&tmp, path).map_err(|e| AlbaError::io(path, e))?;
        Ok(())
    }

    /// 将 `ai_program` 与 `optical_lab` 合并注入到一份确定性 `AlbaEditRecipe` 中。
    pub fn effective_recipe(&self, asset_id: &str) -> AlbaEditRecipe {
        let mut r = self.recipe.clone();
        r.asset_id = alba_model::AssetId::new(asset_id);
        if r.label.is_empty() {
            r.label = self.name.clone();
        }
        if let Some(prog) = &self.ai_program
            && !prog.is_empty()
            && let Ok(val) = serde_json::to_value(prog)
        {
            r.extra.insert("ai_program".into(), val);
        }
        if let Some(opt) = &self.optical_lab
            && !opt.is_empty()
            && let Ok(val) = serde_json::to_value(opt)
        {
            r.extra.insert("optical_lab".into(), val);
        }
        r
    }
}

/// 工作流单张执行摘要。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowRunOutput {
    pub workflow_name: String,
    pub source_path: PathBuf,
    pub output_path: PathBuf,
    pub format: String,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub sidecar_saved: bool,
    #[serde(default)]
    pub diagnostics: Vec<String>,
}

/// 四端统一确定性工作流执行入口（桌面端 / CLI / 热文件夹 / MCP 共用同一条像素管线）。
pub fn run_workflow_on_file(
    workflow: &AlbaWorkflow,
    input_path: &Path,
    output_path: &Path,
    long_edge_px: Option<u32>,
    save_sidecar: bool,
) -> Result<WorkflowRunOutput> {
    let t0 = Instant::now();
    let mut recipe = workflow.effective_recipe(&input_path.to_string_lossy());
    recipe.recipe_id = crate::new_recipe_id("flow");
    recipe.parent_recipe_id = None;
    let fmt = output_format(workflow.export_format.as_deref(), output_path)?;
    let domain = match workflow
        .color_space
        .as_deref()
        .unwrap_or("srgb")
        .to_ascii_lowercase()
        .as_str()
    {
        "display-p3" | "display_p3" | "displayp3" | "p3" => ColorDomain::DisplayP3,
        "adobe-rgb" | "adobe_rgb" | "adobergb" => ColorDomain::AdobeRgb,
        "prophoto" | "prophoto_rgb" | "prophoto-rgb" | "prophotorgb" => ColorDomain::ProPhotoRgb,
        "srgb" => ColorDomain::Srgb,
        s => return Err(AlbaError::Unsupported(format!("未知目标色域 {s}"))),
    };
    let dev_opts = DevelopOptions {
        prefer_gpu: true,
        output_domain: domain,
        ..Default::default()
    };

    let (written, width, height, _) = export_raw_pro(
        input_path,
        &recipe,
        output_path,
        &dev_opts,
        &fmt,
        workflow.export_quality,
        long_edge_px,
    )?;
    let sidecar_saved = if save_sidecar && is_raw_file(input_path) {
        write_sidecar_atomic(input_path, &recipe)?;
        true
    } else {
        false
    };

    let diagnostics = workflow
        .recipe
        .extra
        .keys()
        .filter(|k| !matches!(k.as_str(), "ai_program" | "optical_lab" | "look"))
        .map(|k| format!("未知配方键：{k}"))
        .chain(
            workflow
                .recipe
                .global
                .extra
                .keys()
                .map(|k| format!("未知全局键：{k}")),
        )
        .collect();
    Ok(WorkflowRunOutput {
        diagnostics,
        workflow_name: workflow.name.clone(),
        source_path: input_path.to_path_buf(),
        output_path: written,
        format: fmt,
        width,
        height,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        sidecar_saved,
    })
}

fn output_format(explicit: Option<&str>, path: &Path) -> Result<String> {
    if let Some(format) = explicit {
        return Ok(format.to_ascii_lowercase());
    }
    let Some(ext) = path.extension() else {
        return Ok("jpeg".into());
    };
    let ext = ext.to_string_lossy();
    crate::pro_ops::normalize_format(&ext)
        .map(str::to_owned)
        .map_err(|_| AlbaError::Unsupported(format!("不支持的输出文件扩展名：.{ext}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_output_format_only_when_unspecified() {
        for (name, expected) in [
            ("out.png", "png16"),
            ("out.tif", "tiff16"),
            ("out.avif", "avif10"),
            ("out.exr", "exr16"),
            ("out", "jpeg"),
        ] {
            assert_eq!(output_format(None, Path::new(name)).unwrap(), expected);
        }
        let unknown = Path::new("out.notvalid");
        assert!(matches!(
            output_format(None, unknown),
            Err(AlbaError::Unsupported(message)) if message == "不支持的输出文件扩展名：.notvalid"
        ));
        assert_eq!(output_format(Some("PNG"), unknown).unwrap(), "png");
    }
}
