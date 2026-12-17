//! `AlbaEditRecipe`（L0 契约）→ `alba_postproc::PostProcParams`（L2 场景线性算子）无损桥接。
//!
//! 负责将持久化配方中的全局质感/去雾、降噪/遮罩锐化、局部蒙版（线性/径向/画笔/明度/色彩范围）、
//! 几何构图与透视校正、高光保护暗角、银盐颗粒、污点修复等全部参数精确换算到当前图像尺寸。

use alba_model::{AlbaEditRecipe, FilterShape, LocalAdjust};
use alba_postproc::{
    BrushStroke, FilmGrain, GeometryParams, LocalAdjustments, LocalMaskLayer, MaskOp, MaskSource,
    PostProcParams, Sharpening, Spot, SpotMode, Vignette,
};
use serde_json::Value;

fn map_local_adjust(adj: &LocalAdjust) -> LocalAdjustments {
    let extra_f32 = |key: &str| {
        adj.extra
            .get(key)
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .unwrap_or(0.0)
    };
    LocalAdjustments {
        exposure_ev: adj.exposure_ev,
        contrast: adj.contrast,
        highlights: adj.highlights,
        shadows: adj.shadows,
        whites: extra_f32("whites"),
        blacks: extra_f32("blacks"),
        temperature_shift: adj.temperature,
        tint_shift: adj.tint,
        vibrance: extra_f32("vibrance"),
        saturation: adj.saturation,
        clarity: adj.clarity,
        dehaze: adj.dehaze,
        sharpness: extra_f32("sharpness"),
        denoise: extra_f32("denoise"),
    }
}

fn parse_extra_mask_source(val: &Value, short_edge: f32) -> Option<MaskSource> {
    let kind = val.get("kind").and_then(Value::as_str)?;
    let pair = |k: &str| {
        val.get(k)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
    };
    let feather = val.get("feather").and_then(Value::as_f64).unwrap_or(0.1) as f32;
    match kind {
        "ai_sky" => Some(MaskSource::AiSky { feather }),
        "ai_subject" => Some(MaskSource::AiSubject {
            center: pair("center").unwrap_or([0.5, 0.5]),
            radius: pair("radius").unwrap_or([0.68 / 1.15, 0.68 / 1.35]),
            feather,
        }),
        "luminance_range" | "luminosity_range" => {
            let min_l = val
                .get("min_l")
                .and_then(Value::as_f64)
                .or_else(|| val.pointer("/range/0").and_then(Value::as_f64))
                .unwrap_or(0.0) as f32;
            let max_l = val
                .get("max_l")
                .and_then(Value::as_f64)
                .or_else(|| val.pointer("/range/1").and_then(Value::as_f64))
                .unwrap_or(1.0) as f32;
            let feather = val.get("feather").and_then(Value::as_f64).unwrap_or(0.1) as f32;
            Some(MaskSource::LuminanceRange {
                min_l,
                max_l,
                feather,
            })
        }
        "color_range" => Some(MaskSource::ColorRange {
            hue_deg: val.get("hue_deg").and_then(Value::as_f64).unwrap_or(0.0) as f32,
            chroma: val.get("chroma").and_then(Value::as_f64).unwrap_or(0.1) as f32,
            tolerance: val.get("tolerance").and_then(Value::as_f64).unwrap_or(0.08) as f32,
            feather: val.get("feather").and_then(Value::as_f64).unwrap_or(0.04) as f32,
        }),
        "brush" => {
            let strokes_val = val.get("strokes")?.as_array()?;
            let mut strokes = Vec::with_capacity(strokes_val.len());
            for s in strokes_val {
                let pts = s
                    .get("points")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|p| {
                                let pair = p.as_array()?;
                                if pair.len() >= 2 {
                                    Some([pair[0].as_f64()? as f32, pair[1].as_f64()? as f32])
                                } else {
                                    None
                                }
                            })
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                if pts.is_empty() {
                    continue;
                }
                let radius_px = s
                    .get("radius_norm")
                    .and_then(Value::as_f64)
                    .map(|n| (n as f32 * short_edge).max(1.0))
                    .or_else(|| s.get("radius_px").and_then(Value::as_f64).map(|r| r as f32))
                    .unwrap_or((short_edge * 0.03).max(4.0));
                strokes.push(BrushStroke {
                    points: pts,
                    radius_px,
                    hardness: s.get("hardness").and_then(Value::as_f64).unwrap_or(0.5) as f32,
                    flow: s.get("flow").and_then(Value::as_f64).unwrap_or(1.0) as f32,
                    erase: s.get("erase").and_then(Value::as_bool).unwrap_or(false),
                });
            }
            if strokes.is_empty() {
                None
            } else {
                Some(MaskSource::BrushMask { strokes })
            }
        }
        _ => None,
    }
}

/// 将持久化 `AlbaEditRecipe` 映射为给定尺寸的 `alba_postproc::PostProcParams`。
pub fn recipe_to_postproc(recipe: &AlbaEditRecipe, width: u32, height: u32) -> PostProcParams {
    let short_edge = width.min(height).max(1) as f32;

    let max_r = (short_edge * 0.4).max(0.5);
    let min_r = 2.0_f32.min(max_r);
    let spots: Vec<Spot> = recipe
        .spots
        .iter()
        .filter(|s| s.opacity > 0.0 && s.radius_norm > 0.0)
        .map(|s| Spot {
            mode: if s.mode.eq_ignore_ascii_case("clone") {
                SpotMode::Clone
            } else {
                SpotMode::Heal
            },
            target_xy: s.target_xy,
            source_xy: s.source_xy,
            radius_px: (s.radius_norm * short_edge).clamp(min_r, max_r),
            feather: s.feather.clamp(0.0, 1.0),
            opacity: s.opacity.clamp(0.0, 1.0),
        })
        .collect();

    let mut local_masks = Vec::new();
    for flt in &recipe.filters {
        if !flt.enabled || flt.strength <= 0.0 {
            continue;
        }
        let source = match &flt.shape {
            FilterShape::Graduated(g) => Some(MaskSource::LinearGradient {
                start: g.start,
                end: g.end,
            }),
            FilterShape::Radial(r) => Some(MaskSource::RadialGradient {
                center: r.center,
                rx: r.radius[0].max(1e-4),
                ry: r.radius[1].max(1e-4),
                angle_deg: r.angle_deg,
                feather: r.feather.clamp(0.0, 1.0),
                invert: r.invert,
            }),
            FilterShape::Polynomial(poly) => {
                // 用一阶项方向近似渐变，纯二阶项近似中心径向衰减。
                let x = poly.coeffs.get(1).copied().unwrap_or(0.);
                let y = poly.coeffs.get(2).copied().unwrap_or(0.);
                let norm = x.hypot(y);
                if norm > 1e-5 {
                    let (dx, dy) = (0.5 * x / norm, 0.5 * y / norm);
                    Some(MaskSource::LinearGradient {
                        start: [0.5 + dx, 0.5 + dy],
                        end: [0.5 - dx, 0.5 - dy],
                    })
                } else {
                    Some(MaskSource::RadialGradient {
                        center: [0.5; 2],
                        rx: 0.5,
                        ry: 0.5,
                        angle_deg: 0.,
                        feather: 1.,
                        invert: poly.coeffs.get(3).is_some_and(|v| *v > 0.),
                    })
                }
            }
            FilterShape::Other(val) => parse_extra_mask_source(val, short_edge),
        };
        if let Some(src) = source {
            let invert = flt
                .extra
                .get("invert")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            local_masks.push(LocalMaskLayer {
                shapes: vec![(MaskOp::Add, src)],
                invert,
                opacity: flt.strength.clamp(0.0, 1.0),
                adjust: map_local_adjust(&flt.adjust),
            });
        }
    }

    let c = &recipe.global.crop;
    let has_crop_box = (c.left.abs() > 1e-5)
        || (c.top.abs() > 1e-5)
        || ((c.right - 1.0).abs() > 1e-5)
        || ((c.bottom - 1.0).abs() > 1e-5);
    let crop_rect = if has_crop_box && c.right > c.left + 1e-4 && c.bottom > c.top + 1e-4 {
        Some([
            c.left.clamp(0.0, 0.999),
            c.top.clamp(0.0, 0.999),
            (c.right - c.left).clamp(0.001, 1.0),
            (c.bottom - c.top).clamp(0.001, 1.0),
        ])
    } else {
        None
    };

    let p = &recipe.perspective;
    let geometry = GeometryParams {
        crop_rect,
        // `Crop.angle_deg` 逆时针为正，`GeometryParams.straighten_deg` 顺时针为正
        straighten_deg: (-c.angle_deg).clamp(-45.0, 45.0),
        auto_inscribe: p.auto_inscribe,
        vertical_keystone: p.vertical.clamp(-100.0, 100.0),
        horizontal_keystone: p.horizontal.clamp(-100.0, 100.0),
        scale: if p.scale > 0.05 { p.scale } else { 1.0 },
        aspect: if p.aspect > 0.05 { p.aspect } else { 1.0 },
        flip_h: p.flip_h,
        flip_v: p.flip_v,
    };

    let d = &recipe.detail;
    let e = &recipe.effects;
    PostProcParams {
        spots,
        luminance_denoise: d.luminance_denoise.clamp(0.0, 100.0),
        color_denoise: d.color_denoise.clamp(0.0, 100.0),
        dehaze: recipe.global.dehaze.clamp(-100.0, 100.0),
        clarity: recipe.global.clarity.clamp(-100.0, 100.0),
        texture: recipe.global.texture.clamp(-100.0, 100.0),
        local_masks,
        sharpening: Sharpening {
            amount: d.sharpen_amount.clamp(0.0, 150.0),
            radius: d.sharpen_radius.clamp(0.5, 3.0),
            detail: d.sharpen_detail.clamp(0.0, 100.0),
            masking: d.sharpen_masking.clamp(0.0, 100.0),
        },
        geometry,
        vignette: Vignette {
            amount: e.vignette_amount.clamp(-100.0, 100.0),
            midpoint: e.vignette_midpoint.clamp(0.0, 100.0),
            roundness: e.vignette_roundness.clamp(-100.0, 100.0),
            feather: e.vignette_feather.clamp(0.0, 100.0),
            highlight_protection: e.vignette_highlights.clamp(0.0, 100.0),
        },
        grain: FilmGrain {
            amount: e.grain_amount.clamp(0.0, 100.0),
            size: e.grain_size.clamp(0.0, 100.0),
            roughness: e.grain_roughness.clamp(0.0, 100.0),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alba_model::{AssetId, DeepLpfFilter, GraduatedShape, RecipeId};

    #[test]
    fn tiny_spot_and_ai_shapes() {
        let mut recipe = AlbaEditRecipe::default();
        recipe.spots.push(Default::default());
        let pp = recipe_to_postproc(&recipe, 6, 4);
        assert_eq!(pp.spots[0].radius_px, 1.6);
        let image = alba_model::ImageF32 {
            width: 6,
            height: 4,
            domain: alba_model::ColorDomain::LinearRec2020,
            data: vec![0.2; 72],
        };
        assert_eq!(alba_postproc::apply_postproc(image, &pp).data.len(), 72);
        assert!(matches!(
            parse_extra_mask_source(&serde_json::json!({"kind":"ai_subject"}), 4.),
            Some(MaskSource::AiSubject { .. })
        ));
        assert!(matches!(
            parse_extra_mask_source(&serde_json::json!({"kind":"ai_sky"}), 4.),
            Some(MaskSource::AiSky { .. })
        ));
    }
    #[test]
    fn default_recipe_maps_to_identity_postproc() {
        let r = AlbaEditRecipe::new(AssetId::new("a"), RecipeId::new("r"));
        let pp = recipe_to_postproc(&r, 2048, 1365);
        assert!(pp.is_identity());
    }

    #[test]
    fn maps_detail_effects_crop_masks_and_spots() {
        let mut r = AlbaEditRecipe::new(AssetId::new("a"), RecipeId::new("r"));
        r.global.clarity = 35.0;
        r.global.dehaze = 20.0;
        r.global.crop.angle_deg = -3.5;
        r.detail.color_denoise = 45.0;
        r.detail.sharpen_amount = 60.0;
        r.effects.vignette_amount = -25.0;
        r.effects.grain_amount = 18.0;
        r.perspective.vertical = 12.0;
        r.perspective.auto_inscribe = true;
        r.filters.push(DeepLpfFilter {
            id: "sky".into(),
            enabled: true,
            shape: FilterShape::Graduated(GraduatedShape {
                start: [0.5, 0.0],
                end: [0.5, 0.45],
                ..Default::default()
            }),
            strength: 0.8,
            adjust: LocalAdjust {
                exposure_ev: -0.7,
                ..Default::default()
            },
            ..Default::default()
        });
        let pp = recipe_to_postproc(&r, 2048, 1365);
        assert!(!pp.is_identity());
        assert_eq!(pp.clarity, 35.0);
        assert_eq!(pp.dehaze, 20.0);
        assert_eq!(pp.color_denoise, 45.0);
        assert_eq!(pp.sharpening.amount, 60.0);
        assert_eq!(pp.vignette.amount, -25.0);
        assert_eq!(pp.grain.amount, 18.0);
        assert!((pp.geometry.straighten_deg - 3.5).abs() < 1e-5);
        assert_eq!(pp.geometry.vertical_keystone, 12.0);
        assert!(pp.geometry.auto_inscribe);
        assert_eq!(pp.local_masks.len(), 1);
    }
}
