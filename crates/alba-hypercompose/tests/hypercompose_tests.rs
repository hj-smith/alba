//! `alba-hypercompose` 全 4 阶能力定量数学与画质验收测试套件。

use alba_hypercompose::ops::{
    gaussian_blur_rgb, image_luma, luma_rgb, resize_bicubic_rgb, sample_bicubic_rgb,
};
use alba_hypercompose::{
    BackgroundMode, BestMomentConfig, BestMomentMerge, BlendMode, CompositeLayerInput,
    CompositeLayerParams, CrossMaterialTransfer, DepthParallaxConfig, DepthParallaxFrames,
    DoubleExposure, DoubleExposureConfig, DoubleExposureMode, FitMode, FocusStackConfig,
    FocusStacking, FreeformComposite, FreeformCompositeConfig, GenerativeSuperFusion, GrayF32,
    LayerMaskSpec, MaterialTransferConfig, MaterialTransferMode, MultiFrameSuperRes,
    MultiRefStyleConfig, MultiRefStyleFusion, OklabStats, ParallaxPath, PhotoExifMeta,
    RegionSelection, RetargetConfig, SeamCarvingRetarget, SilhouettePolarity, SimpleGridCollage,
    SimpleGridConfig, StoryCollageComposer, StoryCollageConfig, StoryCollageResult, StoryLayout,
    StoryPhotoInput, StyleRefInput, SuperFusionConfig, SuperResConfig, TemporalBlendConfig,
    TemporalLightBlend, TemporalMode, TimeSliceDirection, WatermarkConfig,
};
use alba_model::{ColorDomain, ImageF32};
use serde::Serialize;
use serde::de::DeserializeOwned;

fn solid_image(w: u32, h: u32, rgb: [f32; 3]) -> ImageF32 {
    let mut img = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    for px in img.data.as_chunks_mut::<3>().0 {
        *px = rgb;
    }
    img
}

/// 生成含非周期几何主体、径向光斑、斜边与多频光学微纹理的确定性高细节合成图像。
fn rich_pattern_image(w: u32, h: u32) -> ImageF32 {
    let mut img = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    let wf = w as f32;
    let hf = h as f32;
    for y in 0..h {
        for x in 0..w {
            let xf = x as f32;
            let yf = y as f32;
            let xn = xf / wf;
            let yn = yf / hf;
            // 非周期多尺度高斯光斑与斜向边界（消除纯周期混叠，贴近真实照片频谱）
            let b1 = (-((xn - 0.28).powi(2) + (yn - 0.34).powi(2)) / 0.018).exp() * 0.32;
            let b2 = (-((xn - 0.72).powi(2) + (yn - 0.62).powi(2)) / 0.022).exp() * 0.28;
            let b3 = (-((xn - 0.45).powi(2) + (yn - 0.78).powi(2)) / 0.012).exp() * 0.25;
            let diag_edge = ((xn * 1.1 + yn * 0.7 - 0.85) * 18.0).tanh() * 0.14;
            let ring = (((xn - 0.5).hypot(yn - 0.45) * 28.0).sin()) * 0.08;
            let fine = 0.07 * (xf * 0.85 + (yf * 0.07).sin() * 2.0).sin() * (yf * 0.92).cos();
            let base = 0.24 + 0.10 * xn + b1 + b2 - 0.5 * b3 + diag_edge + ring;
            let r = (base + fine + 0.08 * b1).clamp(0.02, 0.95);
            let g = (base + 0.85 * fine + 0.06 * b2).clamp(0.02, 0.95);
            let b = (base + 0.90 * fine + 0.12 * b3 + 0.04).clamp(0.02, 0.95);
            img.set_pixel(x, y, [r, g, b]);
        }
    }
    img
}

fn shift_image_subpixel(src: &ImageF32, dx: f32, dy: f32) -> ImageF32 {
    let mut out = ImageF32::new(src.width, src.height, src.domain.clone());
    for y in 0..src.height {
        for x in 0..src.width {
            // out(x + dx, y + dy) ≈ src(x, y) => out(x, y) = src(x - dx, y - dy)
            let rgb = sample_bicubic_rgb(src, x as f32 - dx, y as f32 - dy);
            out.set_pixel(x, y, [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)]);
        }
    }
    out
}

fn region_sharpness(img: &ImageF32, x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
    let luma = image_luma(img);
    let mut acc = 0.0f64;
    let mut n = 0usize;
    for y in (y0 + 1)..y1.saturating_sub(1) {
        for x in (x0 + 1)..x1.saturating_sub(1) {
            let gx = luma.get(x + 1, y) - luma.get(x - 1, y);
            let gy = luma.get(x, y + 1) - luma.get(x, y - 1);
            acc += (gx * gx + gy * gy).sqrt() as f64;
            n += 1;
        }
    }
    (acc / n.max(1) as f64) as f32
}

fn psnr_region(a: &ImageF32, b: &ImageF32, margin: u32) -> f32 {
    let mut mse = 0.0f64;
    let mut n = 0usize;
    for y in margin..(a.height - margin) {
        for x in margin..(a.width - margin) {
            let pa = a.pixel(x, y);
            let pb = b.pixel(x, y);
            for c in 0..3 {
                let d = (pa[c] - pb[c]) as f64;
                mse += d * d;
                n += 1;
            }
        }
    }
    mse /= n.max(1) as f64;
    if mse < 1e-12 {
        120.0
    } else {
        (10.0 * (1.0 / mse).log10()) as f32
    }
}

fn assert_serde_contract<T>()
where
    T: Default + PartialEq + std::fmt::Debug + Serialize + DeserializeOwned,
{
    let from_empty: T = serde_json::from_str("{}").expect("空 JSON 必须回退到默认值");
    assert_eq!(from_empty, T::default());

    let with_extra = r#"{"future_field_x": 123, "future_tag": "alba_v2"}"#;
    let parsed: T = serde_json::from_str(with_extra).expect("未知字段必须容错收进 extra");
    let re_json = serde_json::to_string(&parsed).expect("重序列化必须成功");
    let v: serde_json::Value = serde_json::from_str(&re_json).unwrap();
    assert_eq!(v["future_field_x"], 123);
    assert_eq!(v["future_tag"], "alba_v2");
}

#[test]
fn all_configs_serde_default_and_extra_roundtrip() {
    assert_serde_contract::<SimpleGridConfig>();
    assert_serde_contract::<PhotoExifMeta>();
    assert_serde_contract::<WatermarkConfig>();
    assert_serde_contract::<StoryCollageConfig>();
    assert_serde_contract::<DoubleExposureConfig>();
    assert_serde_contract::<CompositeLayerParams>();
    assert_serde_contract::<FreeformCompositeConfig>();
    assert_serde_contract::<FocusStackConfig>();
    assert_serde_contract::<TemporalBlendConfig>();
    assert_serde_contract::<SuperFusionConfig>();
    assert_serde_contract::<SuperResConfig>();
    assert_serde_contract::<RetargetConfig>();
    assert_serde_contract::<RegionSelection>();
    assert_serde_contract::<BestMomentConfig>();
    assert_serde_contract::<MaterialTransferConfig>();
    assert_serde_contract::<MultiRefStyleConfig>();
    assert_serde_contract::<DepthParallaxConfig>();
}

// ============================================================================
// Tier 1 验收测试
// ============================================================================

#[test]
fn tier1_simple_grid_collage_and_seamless_strip() {
    let red = solid_image(64, 48, [0.85, 0.15, 0.10]);
    let green = solid_image(64, 48, [0.12, 0.78, 0.18]);
    let blue = solid_image(64, 48, [0.10, 0.22, 0.88]);
    let gold = solid_image(64, 48, [0.85, 0.65, 0.12]);

    // 2x2 圆角网格 + 自动主色调背景
    let cfg = SimpleGridConfig {
        rows: 2,
        cols: 2,
        cell_width: 60,
        cell_height: 60,
        gap_px: 10,
        padding_px: 12,
        corner_radius_px: 14.0,
        fit_mode: FitMode::Cover,
        background: BackgroundMode::AutoDominant,
        ..SimpleGridConfig::default()
    };
    let res = SimpleGridCollage::compose(&[&red, &green, &blue, &gold], &cfg).unwrap();
    assert_eq!(res.image.width, 12 * 2 + 60 * 2 + 10);
    assert_eq!(res.image.height, 12 * 2 + 60 * 2 + 10);
    assert_eq!(res.cell_rects.len(), 4);

    // 单元格中心应严格等于对应颜色，而圆角极角像素应保持背景色
    let center_tl = res.image.pixel(12 + 30, 12 + 30);
    assert!((center_tl[0] - 0.85).abs() < 0.02);
    let corner_tl = res.image.pixel(12, 12);
    assert!((corner_tl[0] - res.resolved_background[0]).abs() < 0.02);
    assert!((corner_tl[1] - res.resolved_background[1]).abs() < 0.02);

    // 横向无缝长图：0 间距 0 留白
    let strip_cfg = SimpleGridConfig::horizontal_strip(3);
    let strip = SimpleGridCollage::compose(&[&red, &green, &blue], &strip_cfg).unwrap();
    assert_eq!(strip.image.width, 64 * 3);
    assert_eq!(strip.image.height, 48);
    assert!((strip.image.pixel(32, 24)[0] - 0.85).abs() < 1e-3);
    assert!((strip.image.pixel(64 + 32, 24)[1] - 0.78).abs() < 1e-3);
    assert!((strip.image.pixel(128 + 32, 24)[2] - 0.88).abs() < 1e-3);
}

#[test]
fn tier1_story_collage_layouts_exif_and_watermark() {
    let a = rich_pattern_image(120, 80);
    let b = solid_image(120, 80, [0.22, 0.38, 0.55]);
    let c = solid_image(120, 80, [0.55, 0.35, 0.20]);

    let exif = PhotoExifMeta {
        camera: "NIKON Z8".into(),
        lens: "50mm S".into(),
        focal_length_mm: Some(50.0),
        aperture: Some(1.4),
        shutter: Some("1/250s".into()),
        iso: Some(100),
        ..PhotoExifMeta::default()
    };
    assert_eq!(
        exif.format_bar(),
        "NIKON Z8 50mm S | 50mm f/1.4 1/250s ISO 100"
    );

    let inputs = [
        StoryPhotoInput {
            image: &a,
            exif: exif.clone(),
        },
        StoryPhotoInput {
            image: &b,
            exif: exif.clone(),
        },
        StoryPhotoInput {
            image: &c,
            exif: exif.clone(),
        },
    ];

    for layout in [
        StoryLayout::CinemaTriptych,
        StoryLayout::EditorialGrid,
        StoryLayout::HeroPlusStrip,
        StoryLayout::PolaroidGallery,
    ] {
        let cfg = StoryCollageConfig {
            layout,
            canvas_width: 640,
            title: "ALBA GALLERY".into(),
            subtitle: "REC 2020 SCENE LINEAR".into(),
            show_exif_bar: true,
            watermark: WatermarkConfig {
                enabled: true,
                text: "ALBA STUDIO".into(),
                opacity: 0.18,
                tiled: true,
                spacing_px: 120,
                scale: 1,
                ..WatermarkConfig::default()
            },
            ..StoryCollageConfig::default()
        };
        let res = StoryCollageComposer::compose(&inputs, &cfg).unwrap();
        assert_eq!(res.image.width, 640);
        assert!(res.image.height > 200);
        assert_eq!(res.photo_rects.len(), 3);
        assert!(
            res.text_pixels_drawn > 400,
            "版式 {layout:?} 必须真实印刻标题与 EXIF"
        );
        assert!(
            res.watermark_pixels_drawn > 300,
            "版式 {layout:?} 必须真实绘制斜纹水印"
        );
    }
}

#[test]
fn tier1_double_exposure_screen_and_silhouette() {
    // 1. 滤色公式定量验证
    let p = solid_image(64, 64, [0.3, 0.4, 0.5]);
    let s = solid_image(64, 64, [0.6, 0.2, 0.8]);
    let cfg_scr = DoubleExposureConfig {
        mode: DoubleExposureMode::Screen,
        secondary_weight: 0.8,
        auto_harmonize_oklab: 0.0,
        ..DoubleExposureConfig::default()
    };
    let out_scr = DoubleExposure::compose(&p, &s, None, &cfg_scr).unwrap();
    let px = out_scr.image.pixel(32, 32);
    let expected_r = 1.0 - (1.0 - 0.3) * (1.0 - 0.6 * 0.8);
    assert!((px[0] - expected_r).abs() < 1e-4);

    // 2. 暗人像剪影双重曝光：亮背景 [0.92, 0.92, 0.92] + 中央暗人像 [0.05, 0.05, 0.05]
    let mut portrait = solid_image(96, 96, [0.92, 0.92, 0.92]);
    for y in 24..72 {
        for x in 28..68 {
            portrait.set_pixel(x, y, [0.05, 0.05, 0.05]);
        }
    }
    // 风景：纯祖母绿森林 [0.08, 0.65, 0.16]
    let forest = solid_image(96, 96, [0.08, 0.65, 0.16]);
    let cfg_sil = DoubleExposureConfig {
        mode: DoubleExposureMode::SilhouetteMask,
        silhouette_polarity: SilhouettePolarity::DarkSilhouette,
        silhouette_threshold: 0.35,
        silhouette_softness: 0.10,
        silhouette_edge_blur: 1.0,
        background_leak: 0.0,
        secondary_weight: 1.0,
        auto_harmonize_oklab: 0.0,
        ..DoubleExposureConfig::default()
    };
    let out_sil = DoubleExposure::compose(&portrait, &forest, None, &cfg_sil).unwrap();
    assert!(out_sil.silhouette_coverage > 0.15 && out_sil.silhouette_coverage < 0.30);

    // 剪影内部应融进祖母绿森林，外部天空保持明亮纯净
    let inside = out_sil.image.pixel(48, 48);
    let outside = out_sil.image.pixel(8, 8);
    assert!(
        inside[1] > 0.60 && inside[0] < 0.15,
        "剪影内部应融进绿色风景，实际={inside:?}"
    );
    assert!(
        outside[0] > 0.88 && outside[1] > 0.88 && outside[2] > 0.88,
        "剪影外部天空应保持原样，实际={outside:?}"
    );
}

// ============================================================================
// Tier 2 验收测试
// ============================================================================

#[test]
fn tier2_freeform_composite_perspective_harmonize_and_pyramid() {
    // 暖色调底图
    let bg = solid_image(128, 128, [0.62, 0.42, 0.22]);
    // 冷蓝前景图
    let fg = solid_image(64, 64, [0.12, 0.30, 0.72]);

    // 启用透视四角映射 + Oklab 自动和谐 + 多频金字塔无缝融合
    let layer = CompositeLayerInput {
        image: &fg,
        params: CompositeLayerParams {
            name: "perspective_patch".into(),
            perspective_corners: Some([[0.25, 0.22], [0.78, 0.28], [0.74, 0.78], [0.22, 0.74]]),
            blend_mode: BlendMode::Normal,
            mask: LayerMaskSpec::Full,
            auto_harmonize_oklab: 0.9,
            pyramid_blend_levels: 5,
            edge_feather_px: 2.0,
            ..CompositeLayerParams::default()
        },
        external_mask: None,
    };
    let res =
        FreeformComposite::compose(&bg, &[layer], &FreeformCompositeConfig::default()).unwrap();
    assert_eq!(res.applied_layers, 1);

    // Oklab 自动和谐后，前景中心色温应大幅靠近暖底图（R > B）
    let center = res.image.pixel(64, 64);
    assert!(
        center[0] > center[2],
        "Oklab 自动和谐后冷蓝前景应融入暖底色温，实际={center:?}"
    );

    // 透视四角之外的背景角点应完全无污染
    let corner = res.image.pixel(4, 4);
    assert!((corner[0] - 0.62).abs() < 0.02);
    assert!((corner[2] - 0.22).abs() < 0.02);
}

#[test]
fn tier2_focus_stacking_aligns_and_maximizes_sharpness() {
    let gt = rich_pattern_image(160, 120);
    let blurred = gaussian_blur_rgb(&gt, 3.2);

    // 帧 0：左半清晰、右半失焦
    let mut f0 = gt.clone();
    // 帧 1：左半失焦、右半清晰，再施加手持亚像素偏移 (2.4, -1.6) px
    let mut f1_aligned = gt.clone();
    for y in 0..120 {
        for x in 0..160 {
            if x >= 80 {
                f0.set_pixel(x, y, blurred.pixel(x, y));
            } else {
                f1_aligned.set_pixel(x, y, blurred.pixel(x, y));
            }
        }
    }
    let f1 = shift_image_subpixel(&f1_aligned, 2.4, -1.6);

    let cfg = FocusStackConfig {
        align_frames: true,
        max_shift_px: 8.0,
        ..FocusStackConfig::default()
    };
    let res = FocusStacking::stack(&[&f0, &f1], &cfg).unwrap();

    // 验证对齐精度（f1(x + shift) ≈ f0(x)，由于 f1(x) = aligned(x - 2.4, y + 1.6)，期望 shift ≈ (-2.4, 1.6) 或 (+2.4, -1.6) 视符号约定）
    // 由 shift_image_subpixel: f1(x, y) = src(x - dx, y - dy) => f1(x + dx, y + dy) = src(x, y) => shift ≈ (2.4, -1.6)
    let sh = res.shifts_px[1];
    assert!(
        (sh[0] - 2.4).abs() < 0.25 && (sh[1] - (-1.6)).abs() < 0.25,
        "景深堆栈自动对齐误差过大：{sh:?}"
    );

    // 输出左右两半锐度都必须接近全清晰真值，远高于各自失焦的单帧
    let gt_left = region_sharpness(&gt, 10, 10, 70, 110);
    let gt_right = region_sharpness(&gt, 90, 10, 150, 110);
    let out_left = region_sharpness(&res.image, 10, 10, 70, 110);
    let out_right = region_sharpness(&res.image, 90, 10, 150, 110);
    let f0_right = region_sharpness(&f0, 90, 10, 150, 110);

    assert!(
        out_left > gt_left * 0.85,
        "左半锐度不足：{out_left} vs {gt_left}"
    );
    assert!(
        out_right > gt_right * 0.85 && out_right > f0_right * 2.0,
        "右半锐度不足：{out_right} vs gt={gt_right}, f0_right={f0_right}"
    );
}

#[test]
fn tier2_temporal_four_modes_quantitative() {
    // 1. StarTrailsLighten：移动星点在 5 帧留下逐级衰减尾迹
    let mut star_frames = Vec::new();
    for k in 0..5u32 {
        let mut f = solid_image(80, 40, [0.02, 0.02, 0.04]);
        f.set_pixel(10 + k * 12, 20, [1.0, 0.95, 0.85]);
        star_frames.push(f);
    }
    let refs: Vec<&ImageF32> = star_frames.iter().collect();
    let trails = TemporalLightBlend::blend(
        &refs,
        &TemporalBlendConfig {
            mode: TemporalMode::StarTrailsLighten,
            trail_decay: 0.85,
            ..TemporalBlendConfig::default()
        },
    )
    .unwrap();
    let newest = trails.image.pixel(10 + 4 * 12, 20)[0];
    let oldest = trails.image.pixel(10, 20)[0];
    assert!((newest - 1.0).abs() < 1e-4);
    assert!(
        (oldest - 0.85f32.powi(4)).abs() < 0.01,
        "星轨衰减应精确满足 decay^4，实际={oldest}"
    );

    // 2. NdLongExposure：9 帧含高频周期噪点 + 1 帧极端飞鸟闪光离群，验证降噪与鲁棒剔除
    let mut nd_frames = Vec::new();
    for k in 0..9usize {
        let mut f = solid_image(64, 64, [0.35, 0.45, 0.55]);
        for y in 0..64u32 {
            for x in 0..64u32 {
                let hash =
                    ((x as usize * 73 + y as usize * 139 + k * 997) % 101) as f32 / 100.0 - 0.5;
                let n = hash * 0.12;
                f.set_pixel(x, y, [0.35 + n, 0.45 + n, 0.55 + n]);
            }
        }
        if k == 4 {
            // 单帧极端离群亮斑
            for y in 20..32 {
                for x in 20..32 {
                    f.set_pixel(x, y, [3.0, 3.0, 3.0]);
                }
            }
        }
        nd_frames.push(f);
    }
    let nd_refs: Vec<&ImageF32> = nd_frames.iter().collect();
    let nd = TemporalLightBlend::blend(
        &nd_refs,
        &TemporalBlendConfig {
            mode: TemporalMode::NdLongExposure,
            robust_outlier_sigma: 0.15,
            ..TemporalBlendConfig::default()
        },
    )
    .unwrap();
    // 离群块位置必须保持在 ~0.35 附近而非被 3.0 拉爆
    let outlier_px = nd.image.pixel(26, 26);
    assert!(
        (outlier_px[0] - 0.35).abs() < 0.08,
        "ND1000 鲁棒均值必须抑制单帧离群斑，实际={outlier_px:?}"
    );

    // 3. TimeSlice：4 帧黄昏→夜空方向渐变
    let t0 = solid_image(100, 40, [0.90, 0.45, 0.15]);
    let t1 = solid_image(100, 40, [0.45, 0.35, 0.60]);
    let t2 = solid_image(100, 40, [0.15, 0.25, 0.55]);
    let t3 = solid_image(100, 40, [0.03, 0.05, 0.15]);
    let ts = TemporalLightBlend::blend(
        &[&t0, &t1, &t2, &t3],
        &TemporalBlendConfig {
            mode: TemporalMode::TimeSlice,
            slice_direction: TimeSliceDirection::LeftToRight,
            slice_feather: 0.6,
            ..TemporalBlendConfig::default()
        },
    )
    .unwrap();
    assert!(ts.image.pixel(2, 20)[0] > 0.85);
    assert!(ts.image.pixel(97, 20)[0] < 0.08);

    // 4. StrobeMotion：5 帧动态亮球横穿静态纹理背景
    let bg = rich_pattern_image(120, 60);
    let mut strobe_frames = Vec::new();
    let centers = [16u32, 38, 60, 82, 104];
    for &cx in &centers {
        let mut f = bg.clone();
        for y in 22..38 {
            for x in (cx - 6)..(cx + 6) {
                f.set_pixel(x, y, [0.95, 0.15, 0.10]);
            }
        }
        strobe_frames.push(f);
    }
    let st_refs: Vec<&ImageF32> = strobe_frames.iter().collect();
    let strobe = TemporalLightBlend::blend(
        &st_refs,
        &TemporalBlendConfig {
            mode: TemporalMode::StrobeMotion,
            strobe_threshold: 0.12,
            strobe_softness: 0.05,
            strobe_mask_blur: 0.8,
            strobe_min_alpha: 0.85,
            ..TemporalBlendConfig::default()
        },
    )
    .unwrap();
    assert!(strobe.motion_coverage > 0.05);
    for &cx in &centers {
        let px = strobe.image.pixel(cx, 30);
        assert!(
            px[0] > 0.78 && px[1] < 0.30,
            "频闪轨迹必须在所有 5 个瞬间清晰显现，cx={cx}, px={px:?}"
        );
    }
}

// ============================================================================
// Tier 3 验收测试
// ============================================================================

#[test]
fn tier3_generative_super_fusion_recovers_hf_and_preserves_new_content() {
    // 256x192 高清原片：左半丰富光学高频细节，右半暗夜平天空
    let mut hi_raw = rich_pattern_image(256, 192);
    for y in 0..192 {
        for x in 140..256 {
            hi_raw.set_pixel(x, y, [0.04, 0.05, 0.09]);
        }
    }

    // 模拟 4× 低清生成图（64x48）：微位移 (2.0, -1.5) px + 整体暖调 + 右半重绘绚丽绿色极光
    let mut gen_hi = shift_image_subpixel(&hi_raw, 2.0, -1.5);
    for y in 0..192 {
        for x in 0..256 {
            let mut p = gen_hi.pixel(x, y);
            p[0] *= 1.12;
            p[2] *= 0.92;
            if x >= 150 {
                // 全新生成的极光波带（原片完全不存在）
                let wave = ((x as f32 * 0.08 + y as f32 * 0.06).sin() * 0.5 + 0.5).powi(2);
                p = [0.05, 0.12 + 0.72 * wave, 0.20 + 0.35 * wave];
            }
            gen_hi.set_pixel(x, y, p);
        }
    }
    let gen_lowres = resize_bicubic_rgb(&gen_hi, 64, 48);
    let gen_naive_up = resize_bicubic_rgb(&gen_lowres, 256, 192);

    let cfg = SuperFusionConfig {
        align_max_shift_px: 6.0,
        detail_transplant_strength: 0.95,
        structure_gate: 0.45,
        color_harmony: 0.0,
        ..SuperFusionConfig::default()
    };
    let res = GenerativeSuperFusion::fuse(&hi_raw, &gen_lowres, None, &cfg).unwrap();
    assert_eq!(res.image.width, 256);
    assert_eq!(res.image.height, 192);
    assert!(!res.inputs_swapped);
    // 传反顺序：仍以高清原片为空间基准，结果一致
    let rev = GenerativeSuperFusion::fuse(&gen_lowres, &hi_raw, None, &cfg).unwrap();
    assert!(rev.inputs_swapped);
    assert_eq!((rev.image.width, rev.image.height), (256, 192));
    let max_diff = rev
        .image
        .data
        .iter()
        .zip(&res.image.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "顺序颠倒后结果不同 {max_diff}");

    // 1. 左半保留结构区必须从 4× 原片无痕恢复真实高频锐度（远高于普通双三次升采样）
    let raw_sharp = region_sharpness(&hi_raw, 16, 16, 120, 176);
    let naive_sharp = region_sharpness(&gen_naive_up, 16, 16, 120, 176);
    let fused_sharp = region_sharpness(&res.image, 16, 16, 120, 176);
    assert!(
        fused_sharp > naive_sharp * 1.45 && fused_sharp > raw_sharp * 0.75,
        "左半光学高频移植不足：fused={fused_sharp}, naive={naive_sharp}, raw={raw_sharp}"
    );

    // 2. 右半全新极光区必须完整保留生成出的高亮度绿光，不能被原片暗夜空覆盖
    let mut aurora_g_sum = 0.0f64;
    let mut n = 0usize;
    for y in 24..168 {
        for x in 170..240 {
            aurora_g_sum += res.image.pixel(x, y)[1] as f64;
            n += 1;
        }
    }
    let mean_aurora_g = (aurora_g_sum / n as f64) as f32;
    assert!(
        mean_aurora_g > 0.32,
        "右半全新生成极光必须被完整保留，实际均值 G={mean_aurora_g}"
    );
}

#[test]
fn tier3_super_res_subpixel_accuracy_and_psnr_gain() {
    let gt = rich_pattern_image(256, 256);
    // 构造 6 帧已知亚像素偏移 + 轻微传感器噪点的 128×128 手持连拍
    let true_shifts_lo: [[f32; 2]; 6] = [
        [0.0, 0.0],
        [0.45, 0.15],
        [-0.35, 0.50],
        [0.65, -0.40],
        [-0.55, -0.25],
        [0.20, 0.70],
    ];
    let mut frames = Vec::new();
    for (fi, &[dx_lo, dy_lo]) in true_shifts_lo.iter().enumerate() {
        // 先在高分真值上做精确 2*dx 偏移再 2× 区域平均模拟传感器积分采样
        let shifted_hi = shift_image_subpixel(&gt, dx_lo * 2.0, dy_lo * 2.0);
        let mut lo = ImageF32::new(128, 128, ColorDomain::LinearRec2020);
        for y in 0..128 {
            for x in 0..128 {
                let mut acc = [0.0f32; 3];
                for sy in 0..2 {
                    for sx in 0..2 {
                        let p = shifted_hi.pixel(x * 2 + sx, y * 2 + sy);
                        acc[0] += p[0] * 0.25;
                        acc[1] += p[1] * 0.25;
                        acc[2] += p[2] * 0.25;
                    }
                }
                // 确定性无相关白噪声（SplitMix32 哈希，±0.020）
                let mut h_val = x
                    .wrapping_mul(374_761_393)
                    .wrapping_add(y.wrapping_mul(668_265_263))
                    .wrapping_add((fi as u32).wrapping_mul(1_442_695_041));
                h_val = (h_val ^ (h_val >> 13)).wrapping_mul(1_274_126_177);
                h_val ^= h_val >> 16;
                let noise = ((h_val & 0xFFFF) as f32 / 65535.0 - 0.5) * 0.04;
                lo.set_pixel(
                    x,
                    y,
                    [
                        (acc[0] + noise).max(0.0),
                        (acc[1] + noise).max(0.0),
                        (acc[2] + noise).max(0.0),
                    ],
                );
            }
        }
        // 在第 5 帧放入一个运动离群方块测试防鬼影
        if fi == 5 {
            for y in 52..68 {
                for x in 52..68 {
                    lo.set_pixel(x, y, [0.98, 0.98, 0.98]);
                }
            }
        }
        frames.push(lo);
    }

    let refs: Vec<&ImageF32> = frames.iter().collect();
    let cfg = SuperResConfig {
        scale: 2,
        max_shift_px: 4.0,
        robustness_sigma: 0.07,
        kernel_bandwidth: 0.58,
        sharpen_amount: 0.15,
        ..SuperResConfig::default()
    };
    let res = MultiFrameSuperRes::reconstruct(&refs, &cfg).unwrap();
    assert_eq!(res.image.width, 256);
    assert_eq!(res.image.height, 256);

    // 1. 验证每一帧亚像素配准误差严格 < 0.10 px
    for (fi, (&est, &truth)) in res.shifts_px.iter().zip(true_shifts_lo.iter()).enumerate() {
        let err = (est[0] - truth[0]).hypot(est[1] - truth[1]);
        assert!(
            err < 0.10,
            "帧 {fi} 亚像素配准误差超标：est={est:?}, truth={truth:?}, err={err:.4} px"
        );
    }

    // 2. 验证多帧 Drizzle 超分 PSNR 显著超过单帧双三次 2× 升采样
    let bicubic_up = resize_bicubic_rgb(&frames[0], 256, 256);
    let psnr_sr = psnr_region(&gt, &res.image, 12);
    let psnr_bi = psnr_region(&gt, &bicubic_up, 12);
    assert!(
        psnr_sr > psnr_bi + 2.0,
        "多帧超分 PSNR 增益不足：SR={psnr_sr:.2} dB vs Bicubic={psnr_bi:.2} dB"
    );
    assert!(
        res.mean_ghost_ratio > 0.0,
        "防鬼影机制必须检测到第 5 帧运动离群块"
    );
}

#[test]
fn tier3_seam_carving_forward_energy_protects_subject() {
    // 180×120 (3:2) 场景：左右为柔和天空渐变，中央 [70..110, 25..95] 为高对比主体方柱
    let mut img = ImageF32::new(180, 120, ColorDomain::LinearRec2020);
    let mut mask = GrayF32::new(180, 120, 0.0);
    for y in 0..120 {
        for x in 0..180 {
            let sky = 0.25 + 0.15 * (y as f32 / 120.0);
            if (70..110).contains(&x) && (25..95).contains(&y) {
                img.set_pixel(x, y, [0.85, 0.22, 0.18]);
                mask.set(x, y, 1.0);
            } else {
                img.set_pixel(x, y, [sky * 0.6, sky * 0.8, sky + 0.15]);
            }
        }
    }

    // 1. 3:2 缩窄为 1:1 (120×120)：移除 60 条竖直接缝，主体必须毫发无损！
    let shrink = SeamCarvingRetarget::retarget(
        &img,
        Some(&mask),
        &RetargetConfig {
            target_width: 120,
            target_height: 120,
            protection_weight: 12.0,
            ..RetargetConfig::default()
        },
    )
    .unwrap();
    assert_eq!(shrink.image.width, 120);
    assert_eq!(shrink.image.height, 120);
    assert_eq!(shrink.seams_removed_x, 60);
    assert!(
        shrink.protected_preservation_ratio >= 0.99,
        "受保护主体被错误裁剪：保留率={}",
        shrink.protected_preservation_ratio
    );
    // 统计输出中红色主体像素数应与原始 40×70=2800 几乎一致
    let red_px = shrink
        .image
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|p| p[0] > 0.75 && p[2] < 0.25)
        .count();
    assert!(
        red_px >= 2750,
        "主体面积必须完整保留：期望 ~2800，实际 {red_px}"
    );

    // 2. 扩宽为 210×108（同时扩宽 + 缩高）
    let expand = SeamCarvingRetarget::retarget(
        &img,
        Some(&mask),
        &RetargetConfig {
            target_width: 210,
            target_height: 108,
            ..RetargetConfig::default()
        },
    )
    .unwrap();
    assert_eq!(expand.image.width, 210);
    assert_eq!(expand.image.height, 108);
    assert_eq!(expand.seams_inserted_x, 30);
    assert_eq!(expand.seams_removed_y, 12);
}

// ============================================================================
// Tier 4 验收测试
// ============================================================================

#[test]
fn tier4_best_moment_dp_min_cost_seam_and_auto_select() {
    let base = rich_pattern_image(160, 120);
    let mut donor = base.clone();

    // 在 donor 的右侧核心区域 [90..130, 30..90] 放入完美笑脸目标色，
    // 并在直框边界 x=90 处放一条高反差障碍线，但在接缝搜索环 x=82 处两图完全一致
    for y in 20..100 {
        for x in 86..134 {
            if (90..130).contains(&x) && (30..90).contains(&y) {
                donor.set_pixel(x, y, [0.82, 0.58, 0.44]);
            } else {
                // 紧邻直框外 4px 制造剧烈失配，迫使 DP 最小能量接缝主动绕到外侧一致区
                donor.set_pixel(x, y, [0.95, 0.05, 0.95]);
            }
        }
    }

    let cfg = BestMomentConfig {
        base_frame: 0,
        align_frames: false,
        regions: vec![RegionSelection {
            frame_index: 1,
            rect_norm: [90.0 / 160.0, 30.0 / 120.0, 40.0 / 160.0, 60.0 / 120.0],
            seam_margin_norm: 0.08,
            ..RegionSelection::default()
        }],
        pyramid_levels: 4,
        ..BestMomentConfig::default()
    };
    let res = BestMomentMerge::merge(&[&base, &donor], &cfg).unwrap();
    assert_eq!(res.merged_regions, 1);
    assert!(
        res.mean_seam_cost < res.straight_edge_cost * 0.4,
        "DP 最小能量接缝必须显著低于直框硬边代价：seam={} vs straight={}",
        res.mean_seam_cost,
        res.straight_edge_cost
    );
    let face_center = res.image.pixel(110, 60);
    assert!(
        (face_center[0] - 0.82).abs() < 0.05,
        "择优核心区必须取自 donor，实际={face_center:?}"
    );

    // 自动模式：帧 0 右半模糊、帧 1 左半模糊，自动选优拼接全清晰成片
    let blur = gaussian_blur_rgb(&base, 3.0);
    let mut a0 = base.clone();
    let mut a1 = base.clone();
    for y in 0..120 {
        for x in 0..160 {
            if x >= 80 {
                a0.set_pixel(x, y, blur.pixel(x, y));
            } else {
                a1.set_pixel(x, y, blur.pixel(x, y));
            }
        }
    }
    let auto_res = BestMomentMerge::merge(
        &[&a0, &a1],
        &BestMomentConfig {
            align_frames: false,
            regions: Vec::new(),
            auto_grid: [2, 1],
            ..BestMomentConfig::default()
        },
    )
    .unwrap();
    assert!(auto_res.merged_regions >= 1);
    assert!(
        region_sharpness(&auto_res.image, 90, 10, 150, 110)
            > region_sharpness(&a0, 90, 10, 150, 110) * 1.8
    );
}

#[test]
fn tier4_cross_material_texture_and_flare() {
    // 主图：左列纯黑（测试暗部门控保护），中段柔和灰，右列高光
    let mut target = ImageF32::new(128, 96, ColorDomain::LinearRec2020);
    for y in 0..96 {
        for x in 0..128 {
            let v = if x < 32 {
                0.005
            } else if x < 96 {
                0.42
            } else {
                0.96
            };
            target.set_pixel(x, y, [v, v, v]);
        }
    }
    // 材质图 B：高频细密纸纹 + 中心一团高亮暖色光学眩光
    let mut material = ImageF32::new(128, 96, ColorDomain::LinearRec2020);
    for y in 0..96 {
        for x in 0..128 {
            let grain = 0.08 * ((x as f32 * 1.4).sin() * (y as f32 * 1.3).cos());
            let mut rgb = [0.22 + grain, 0.22 + grain, 0.22 + grain];
            let dx = x as f32 - 64.0;
            let dy = y as f32 - 48.0;
            let r2 = dx * dx + dy * dy;
            if r2 < 144.0 {
                let spot = (-r2 / 36.0).exp() * 1.4;
                rgb[0] += spot * 1.0;
                rgb[1] += spot * 0.72;
                rgb[2] += spot * 0.25;
            }
            material.set_pixel(x, y, rgb);
        }
    }

    let cfg = MaterialTransferConfig {
        mode: MaterialTransferMode::Combined,
        texture_strength: 1.0,
        texture_scale_sigma: 2.5,
        luma_gate_low: 0.05,
        luma_gate_high: 0.90,
        luma_gate_softness: 0.03,
        flare_strength: 0.85,
        flare_threshold: 0.60,
        flare_bloom_sigma: 3.5,
        ..MaterialTransferConfig::default()
    };
    let res = CrossMaterialTransfer::transfer(&target, &material, None, &cfg).unwrap();
    assert!((0.001..0.008).contains(&res.injected_texture_rms));
    assert!(res.injected_flare_energy > 0.);

    // 暗部黑位必须受亮度门控保护（保持深黑无起灰）
    let dark_px = res.image.pixel(10, 10);
    assert!(dark_px[0] < 0.02, "暗部黑位被纹理污染：{dark_px:?}");
    // 参考图中心的光斑不能出现在主图相同坐标。
    let center = res.image.pixel(64, 48);
    assert!((center[0] - 0.42).abs() < 0.04 && (center[0] - center[2]).abs() < 0.04);
    // 把参考图上下左右翻转，统计相同，输出纹理也不允许跟着翻转。
    material.data.as_chunks_mut::<3>().0.reverse();
    let flipped = CrossMaterialTransfer::transfer(&target, &material, None, &cfg).unwrap();
    assert!(
        flipped
            .image
            .data
            .iter()
            .zip(&res.image.data)
            .all(|(a, b)| (a - b).abs() < 1e-5)
    );
}

#[test]
fn tier4_multi_ref_wasserstein_barycenter_fusion() {
    let src = rich_pattern_image(96, 96);

    // 构造 4 张具有不同色域与对比度特征的风格参考图
    let make_ref = |bias: [f32; 3], scale: [f32; 3]| -> ImageF32 {
        let mut img = rich_pattern_image(96, 96);
        for px in img.data.as_chunks_mut::<3>().0 {
            for c in 0..3 {
                px[c] = (px[c] * scale[c] + bias[c]).clamp(0.01, 1.2);
            }
        }
        img
    };
    let r1 = make_ref([0.25, 0.12, 0.02], [1.1, 0.9, 0.6]); // 暖金胶片
    let r2 = make_ref([0.02, 0.18, 0.28], [0.7, 1.0, 1.2]); // 冷青影调
    let r3 = make_ref([0.15, 0.04, 0.18], [1.0, 0.7, 1.1]); // 赛博洋红
    let r4 = make_ref([0.10, 0.22, 0.10], [0.85, 1.15, 0.8]); // 森林青绿

    let refs = [
        StyleRefInput {
            image: &r1,
            weight: 0.4,
        },
        StyleRefInput {
            image: &r2,
            weight: 0.3,
        },
        StyleRefInput {
            image: &r3,
            weight: 0.2,
        },
        StyleRefInput {
            image: &r4,
            weight: 0.1,
        },
    ];
    let cfg = MultiRefStyleConfig {
        strength: 1.0,
        luma_strength: 1.0,
        chroma_strength: 1.0,
        barycenter_max_iters: 30,
        ..MultiRefStyleConfig::default()
    };
    let res = MultiRefStyleFusion::fuse(&src, &refs, &cfg).unwrap();

    // 1. Bures–Wasserstein 质心不动点迭代必须精确收敛
    assert!(
        res.barycenter_delta < 1e-8,
        "Wasserstein 质心未收敛：delta={}",
        res.barycenter_delta
    );

    // 2. 风格混酿后的输出图像 Oklab 均值应高度逼近质心均值
    let out_stats = OklabStats::from_image(&res.image, None);
    let src_stats = OklabStats::from_image(&src, None);
    let dist_out = (0..3)
        .map(|i| (out_stats.mean[i] - res.barycenter_mean[i]).powi(2))
        .sum::<f64>()
        .sqrt();
    let dist_src = (0..3)
        .map(|i| (src_stats.mean[i] - res.barycenter_mean[i]).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(
        dist_out < 0.02 && dist_out < dist_src * 0.25,
        "OkLab 均值未向 Wasserstein 质心对齐：dist_out={dist_out:.4} vs dist_src={dist_src:.4}"
    );
}

#[test]
fn tier4_depth_parallax_zero_holes_and_disparity() {
    // 构造远景深蓝背景（depth=0.15）+ 中央近景亮橙色前景立柱（depth=0.95）
    let mut img = solid_image(128, 96, [0.10, 0.22, 0.55]);
    let mut depth = GrayF32::new(128, 96, 0.15);
    for y in 16..80 {
        for x in 52..76 {
            img.set_pixel(x, y, [0.92, 0.48, 0.12]);
            depth.set(x, y, 0.95);
        }
    }

    let cfg = DepthParallaxConfig {
        num_frames: 6,
        max_disparity_px: 10.0,
        focus_plane_depth: 0.2,
        path: ParallaxPath::HorizontalSwing,
        ..DepthParallaxConfig::default()
    };
    let res = DepthParallaxFrames::generate(&img, Some(&depth), &cfg).unwrap();
    assert_eq!(res.frames.len(), 6);
    assert!(
        res.raw_hole_ratio > 0.005,
        "前景位移理应产生去遮挡空洞，实际={}",
        res.raw_hole_ratio
    );
    assert_eq!(
        res.unfilled_hole_ratio, 0.0,
        "背景优先空洞修补后应 0 残留未填充空洞"
    );

    // 验证第 1 帧（sin(60°) > 0）与第 4 帧（sin(240°) < 0）前景橙柱质心发生明显左右视差位移
    let orange_centroid_x = |frame: &ImageF32| -> f32 {
        let mut sum_x = 0.0f64;
        let mut count = 0usize;
        for y in 16..80 {
            for x in 0..128 {
                let p = frame.pixel(x, y);
                if p[0] > 0.70 && p[2] < 0.25 {
                    sum_x += x as f64;
                    count += 1;
                }
            }
        }
        (sum_x / count.max(1) as f64) as f32
    };
    let cx_right = orange_centroid_x(&res.frames[1]);
    let cx_left = orange_centroid_x(&res.frames[4]);
    assert!(
        cx_right - cx_left > 8.0,
        "微视差前景位移不足：right={cx_right:.2}, left={cx_left:.2}"
    );
    // 确保修补后的空洞区无全黑像素（亮度应接近背景蓝而非 0）
    let min_luma = res.frames[1]
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| luma_rgb([p[0], p[1], p[2]]))
        .fold(f32::INFINITY, f32::min);
    assert!(
        min_luma > 0.12,
        "去遮挡空洞修补存在黑洞渗漏：min_luma={min_luma:.4}"
    );
}

fn story_with_title(title: &str, wm: WatermarkConfig) -> StoryCollageResult {
    let img = ImageF32::new(320, 200, ColorDomain::LinearRec2020);
    let mut img = img;
    for v in img.data.iter_mut() {
        *v = 0.3;
    }
    let photos = [StoryPhotoInput {
        image: &img,
        exif: PhotoExifMeta {
            camera: "Nikon Z 7_2".into(),
            focal_length_mm: Some(35.0),
            aperture: Some(2.8),
            iso: Some(64),
            ..Default::default()
        },
    }];
    StoryCollageComposer::compose(
        &photos,
        &StoryCollageConfig {
            layout: StoryLayout::PolaroidGallery,
            canvas_width: 900,
            title: title.into(),
            subtitle: "安集海大峡谷 · 2026".into(),
            watermark: wm,
            ..StoryCollageConfig::default()
        },
    )
    .unwrap()
}

#[test]
fn story_collage_draws_real_chinese_glyphs() {
    println!("字体：{:?}", alba_hypercompose::loaded_font_paths());
    // 不同中文字必须得到不同字形（旧点阵把它们全画成同一个问号）
    let (w1, h1, m1) = alba_hypercompose::rasterize_text("晨曦", 48.0);
    let (w2, h2, m2) = alba_hypercompose::rasterize_text("雪峰", 48.0);
    let (wq, hq, mq) = alba_hypercompose::rasterize_text("??", 48.0);
    assert!(m1.iter().filter(|c| **c > 0.5).count() > 200, "晨曦未画出");
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>();
    if (w1, h1) == (w2, h2) {
        let d = diff(&m1, &m2);
        assert!(d > 150.0, "晨曦与雪峰字形几乎相同：{d}");
    }
    if (w1, h1) == (wq, hq) {
        assert!(diff(&m1, &mq) > 150.0, "中文被画成了问号");
    }
    // 抗锯齿：存在中间覆盖率
    assert!(m1.iter().any(|c| *c > 0.2 && *c < 0.8));
    // 下划线相机型号能排出宽度
    let (wz, _) = alba_hypercompose::measure_text("Z 7_2", 20.0);
    let (wz0, _) = alba_hypercompose::measure_text("Z 72", 20.0);
    assert!(wz > wz0, "下划线没有宽度");

    let a = story_with_title("晨曦", WatermarkConfig::default());
    let b = story_with_title("雪峰", WatermarkConfig::default());
    assert_eq!(
        (a.image.width, a.image.height),
        (b.image.width, b.image.height)
    );
    let changed = a
        .image
        .data
        .chunks(3)
        .zip(b.image.data.chunks(3))
        .filter(|(p, q)| (p[0] - q[0]).abs() > 0.05)
        .count();
    assert!(changed > 300, "标题换字后像素只变了 {changed}");
    assert!(a.text_pixels_drawn > 500);
}

#[test]
fn watermark_defaults_to_corner_not_tiled() {
    let wm = WatermarkConfig {
        enabled: true,
        text: "© 晨曦摄影".into(),
        ..WatermarkConfig::default()
    };
    let plain = story_with_title("晨曦", WatermarkConfig::default());
    let marked = story_with_title("晨曦", wm.clone());
    assert!(marked.watermark_pixels_drawn > 100);
    let (w, h) = (plain.image.width as usize, plain.image.height as usize);
    let mut quad = [0usize; 4];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            if (plain.image.data[i] - marked.image.data[i]).abs() > 1e-4 {
                quad[(y * 2 / h) * 2 + x * 2 / w] += 1;
            }
        }
    }
    assert_eq!(
        quad[0] + quad[1] + quad[2],
        0,
        "角落水印不应出现在其它象限 {quad:?}"
    );
    assert!(quad[3] > 100);
    let tiled = story_with_title("晨曦", WatermarkConfig { tiled: true, ..wm });
    assert!(tiled.watermark_pixels_drawn > 4 * marked.watermark_pixels_drawn);
}

fn textured(w: u32, h: u32) -> ImageF32 {
    let mut img = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32, y as f32);
            let v = 0.25
                + 0.15 * (fx * 0.21).sin() * (fy * 0.17).cos()
                + 0.1 * (((x / 9) + (y / 7)) % 2) as f32;
            img.set_pixel(x, y, [v, v * 0.9, v * 0.8]);
        }
    }
    img
}

fn corr(a: &ImageF32, b: &ImageF32, m: usize) -> f32 {
    let (w, h) = (a.width as usize, a.height as usize);
    let (mut sa, mut sb, mut saa, mut sbb, mut sab, mut n) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    for y in m..h - m {
        for x in m..w - m {
            let i = (y * w + x) * 3 + 1;
            let (p, q) = (a.data[i] as f64, b.data[i] as f64);
            sa += p;
            sb += q;
            saa += p * p;
            sbb += q * q;
            sab += p * q;
            n += 1.0;
        }
    }
    let cov = sab / n - sa / n * sb / n;
    (cov / ((saa / n - (sa / n).powi(2)).sqrt() * (sbb / n - (sb / n).powi(2)).sqrt())) as f32
}

#[test]
fn time_slice_and_star_trails_register_handheld_frames() {
    let base = textured(200, 140);
    let shifts = [[0.0f32, 0.0], [3.4, -2.2], [-2.6, 1.8], [1.5, 3.1]];
    let frames: Vec<ImageF32> = shifts
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let _ = k;
            alba_hypercompose::ops::warp_translation_rgb(&base, *s)
        })
        .collect();
    let refs: Vec<&ImageF32> = frames.iter().collect();
    // 同样的抖动，再叠加逐帧变暗 15%（黄昏 → 夜）
    let dimmed: Vec<ImageF32> = frames
        .iter()
        .enumerate()
        .map(|(k, f)| {
            let mut f = f.clone();
            f.data.iter_mut().for_each(|v| *v *= 1.0 - 0.15 * k as f32);
            f
        })
        .collect();
    let dim_refs: Vec<&ImageF32> = dimmed.iter().collect();
    for mode in [TemporalMode::TimeSlice, TemporalMode::StarTrailsLighten] {
        let res = TemporalLightBlend::blend(
            &refs,
            &TemporalBlendConfig {
                mode,
                align_frames: false,
                ..TemporalBlendConfig::default()
            },
        )
        .unwrap();
        for (k, s) in shifts.iter().enumerate() {
            let e = res.shifts_px[k];
            let err = (e[0].abs() - s[0].abs()).abs() + (e[1].abs() - s[1].abs()).abs();
            assert!(err < 0.6, "{mode:?} 第 {k} 帧配准 {e:?} 应约为 {s:?}");
        }
        let c = corr(&res.image, &base, 8);
        assert!(c > 0.97, "{mode:?} 配准后仍有重影，相关 {c}");
        assert!(
            res.motion_coverage < 0.2,
            "{mode:?} 静物抖动不应算变化：{}",
            res.motion_coverage
        );
        let dim = TemporalLightBlend::blend(
            &dim_refs,
            &TemporalBlendConfig {
                mode,
                ..TemporalBlendConfig::default()
            },
        )
        .unwrap();
        // 亮度逐帧下降 15%：真实变化覆盖率应接近整幅
        assert!(
            dim.motion_coverage > 0.5,
            "{mode:?} 覆盖率 {}",
            dim.motion_coverage
        );
    }
    // 完全相同的帧：覆盖率为 0
    let same = [&base, &base];
    let res = TemporalLightBlend::blend(
        &same,
        &TemporalBlendConfig {
            mode: TemporalMode::TimeSlice,
            ..TemporalBlendConfig::default()
        },
    )
    .unwrap();
    assert!(res.motion_coverage < 0.01);
}

#[test]
fn material_transfer_leaves_no_white_bars_in_sky() {
    let (w, h) = (240u32, 160u32);
    // 主图：平滑渐变天空 + 下方暗地面
    let mut target = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    for y in 0..h {
        for x in 0..w {
            let v = if y < 100 {
                0.55 + 0.15 * y as f32 / 100.0
            } else {
                0.08
            };
            target.set_pixel(x, y, [v * 0.9, v, v * 1.1]);
        }
    }
    // 素材：大片明亮天空、硬地平线（第 60 行）、两条亮云带，外加三个点光源
    let mut material = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    let lights = [(40u32, 120u32), (120, 130), (200, 115)];
    for y in 0..h {
        for x in 0..w {
            let mut v = if y < 60 {
                0.85
            } else {
                0.12 + 0.03 * ((x * 7 + y * 3) % 5) as f32
            };
            if (20..24).contains(&y) || (40..43).contains(&y) {
                v = 1.6;
            }
            for (lx, ly) in lights {
                let d2 = (x as f32 - lx as f32).powi(2) + (y as f32 - ly as f32).powi(2);
                v += 3.0 * (-d2 / 4.0).exp();
            }
            material.set_pixel(x, y, [v, v, v]);
        }
    }
    let res = CrossMaterialTransfer::transfer(
        &target,
        &material,
        None,
        &MaterialTransferConfig {
            mode: MaterialTransferMode::Combined,
            texture_strength: 1.5,
            ..MaterialTransferConfig::default()
        },
    )
    .unwrap();
    // 天空区（远离点光源）逐行平均偏差：不能出现白条
    let mut worst_row = 0.0f32;
    let mut worst_px = 0.0f32;
    for y in 2..98u32 {
        let mut acc = 0.0;
        for x in 0..w {
            let d = res.image.pixel(x, y)[1] - target.pixel(x, y)[1];
            acc += d;
            worst_px = worst_px.max(d.abs());
        }
        worst_row = worst_row.max((acc / w as f32).abs());
    }
    // 平滑天空只允许约 ±2% 亮度的细纹理（旧实现整条白带偏差 0.47）
    assert!(worst_row < 0.03, "天空出现条带：行均偏差 {worst_row}");
    assert!(worst_px < 0.12, "天空单像素尖峰 {worst_px}");
    // 不能在目标图地面复制参考图的点光源
    let glow = res.image.pixel(120, 130)[1] - target.pixel(120, 130)[1];
    assert!(glow.abs() < 0.02, "点光源结构泄漏 {glow}");
    assert!(res.injected_flare_energy > 0.0);
}

#[test]
fn seam_carving_2400px_is_fast_and_protects_subject() {
    let (w, h) = (2400u32, 1600u32);
    let mut img = textured(w, h);
    let mut mask = GrayF32::new(w, h, 0.0);
    // 主体：中间偏左一块高对比方块
    for y in 600..1000 {
        for x in 700..1100 {
            let v = if ((x / 20) + (y / 20)) % 2 == 0 {
                0.9
            } else {
                0.05
            };
            img.set_pixel(x, y, [v, v * 0.6, v * 0.3]);
            mask.set(x, y, 1.0);
        }
    }
    let t = std::time::Instant::now();
    let res = SeamCarvingRetarget::retarget(
        &img,
        Some(&mask),
        &RetargetConfig {
            target_width: 1280,
            target_height: 1600,
            ..RetargetConfig::default()
        },
    )
    .unwrap();
    let secs = t.elapsed().as_secs_f32();
    println!(
        "2400×1600 → 1280×1600 用时 {secs:.2} s，主体保留 {:.3}",
        res.protected_preservation_ratio
    );
    assert_eq!((res.image.width, res.image.height), (1280, 1600));
    assert_eq!(res.seams_removed_x, 1120);
    assert!(secs < 3.0, "接缝裁剪 {secs} s 超过 3 s");
    assert!(res.protected_preservation_ratio > 0.9);
    assert!(res.image.data.iter().all(|v| v.is_finite()));
}
