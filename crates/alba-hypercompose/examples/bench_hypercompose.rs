//! Alba（晨曦）`alba-hypercompose` 全 4 阶能力 Release 真实分辨率基准测试。
//!
//! 运行：`cargo run --release --example bench_hypercompose`

use std::time::Instant;

use alba_hypercompose::ops::{gaussian_blur_rgb, resize_bicubic_rgb, sample_bicubic_rgb};
use alba_hypercompose::{
    BackgroundMode, BestMomentConfig, BestMomentMerge, BlendMode, CompositeLayerInput,
    CompositeLayerParams, CrossMaterialTransfer, DepthParallaxConfig, DepthParallaxFrames,
    DoubleExposure, DoubleExposureConfig, DoubleExposureMode, FitMode, FocusStackConfig,
    FocusStacking, FreeformComposite, FreeformCompositeConfig, GenerativeSuperFusion, GrayF32,
    LayerMaskSpec, MaterialTransferConfig, MaterialTransferMode, MultiFrameSuperRes,
    MultiRefStyleConfig, MultiRefStyleFusion, ParallaxPath, PhotoExifMeta, RegionSelection,
    RetargetConfig, SeamCarvingRetarget, SimpleGridCollage, SimpleGridConfig, StoryCollageComposer,
    StoryCollageConfig, StoryLayout, StoryPhotoInput, StyleRefInput, SuperFusionConfig,
    SuperResConfig, TemporalBlendConfig, TemporalLightBlend, TemporalMode, TimeSliceDirection,
    WatermarkConfig,
};
use alba_model::{ColorDomain, ImageF32};

fn synth_scene(w: u32, h: u32, seed: f32) -> ImageF32 {
    let mut img = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    for y in 0..h {
        let yf = y as f32;
        for x in 0..w {
            let xf = x as f32;
            let low = 0.25 + 0.18 * (xf * 0.008 + seed).sin() * (yf * 0.009).cos();
            let hi = 0.08 * (xf * 0.35 + seed).sin() * (yf * 0.31).cos();
            let r = (low + hi + 0.06 * seed.sin()).clamp(0.02, 0.95);
            let g = (low + 0.8 * hi + 0.04).clamp(0.02, 0.95);
            let b = (low - 0.6 * hi + 0.08 * seed.cos()).clamp(0.02, 0.95);
            img.set_pixel(x, y, [r, g, b]);
        }
    }
    img
}

fn shift_img(src: &ImageF32, dx: f32, dy: f32) -> ImageF32 {
    let mut out = ImageF32::new(src.width, src.height, src.domain.clone());
    for y in 0..src.height {
        for x in 0..src.width {
            let p = sample_bicubic_rgb(src, x as f32 - dx, y as f32 - dy);
            out.set_pixel(x, y, [p[0].max(0.0), p[1].max(0.0), p[2].max(0.0)]);
        }
    }
    out
}

fn print_row(tier: &str, name: &str, spec: &str, ms: f64, out_mp: f64, note: &str) {
    let mp_s = if ms > 0.0 {
        out_mp / (ms / 1000.0)
    } else {
        0.0
    };
    println!("| {tier:<6} | {name:<30} | {spec:<24} | {ms:>8.2} ms | {mp_s:>7.2} MP/s | {note} |");
}

fn main() {
    println!("=== Alba alba-hypercompose 全 4 阶能力 Release 性能基准 ===");
    println!(
        "| Tier   | 模块能力                       | 输入/输出规格            |        耗时 |       吞吐量 | 诊断指标 |"
    );
    println!(
        "|--------|--------------------------------|--------------------------|-------------|--------------|----------|"
    );

    // ------------------------------------------------------------------------
    // Tier 1
    // ------------------------------------------------------------------------
    let tile_a = synth_scene(800, 600, 0.2);
    let tile_b = synth_scene(800, 600, 1.1);
    let tile_c = synth_scene(800, 600, 2.3);
    let tiles_9 = [
        &tile_a, &tile_b, &tile_c, &tile_b, &tile_c, &tile_a, &tile_c, &tile_a, &tile_b,
    ];
    let t0 = Instant::now();
    let grid = SimpleGridCollage::compose(
        &tiles_9,
        &SimpleGridConfig {
            rows: 3,
            cols: 3,
            cell_width: 640,
            cell_height: 480,
            gap_px: 16,
            padding_px: 24,
            corner_radius_px: 18.0,
            fit_mode: FitMode::Cover,
            background: BackgroundMode::AutoDominant,
            ..SimpleGridConfig::default()
        },
    )
    .unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let out_mp = (grid.image.width as f64 * grid.image.height as f64) / 1e6;
    print_row(
        "Tier 1",
        "SimpleGridCollage (3×3圆角)",
        "9×800×600 → 2000×1520",
        ms,
        out_mp,
        &format!("cells={}", grid.cell_rects.len()),
    );

    let exif = PhotoExifMeta {
        camera: "NIKON Z8".into(),
        focal_length_mm: Some(50.0),
        aperture: Some(1.4),
        shutter: Some("1/500s".into()),
        iso: Some(64),
        ..PhotoExifMeta::default()
    };
    let story_in = [
        StoryPhotoInput {
            image: &tile_a,
            exif: exif.clone(),
        },
        StoryPhotoInput {
            image: &tile_b,
            exif: exif.clone(),
        },
        StoryPhotoInput {
            image: &tile_c,
            exif: exif.clone(),
        },
    ];
    let t0 = Instant::now();
    let story = StoryCollageComposer::compose(
        &story_in,
        &StoryCollageConfig {
            layout: StoryLayout::PolaroidGallery,
            canvas_width: 2400,
            title: "ALBA GALLERY EDITION".into(),
            subtitle: "REC 2020 SCENE LINEAR".into(),
            show_exif_bar: true,
            watermark: WatermarkConfig {
                enabled: true,
                text: "ALBA STUDIO".into(),
                opacity: 0.14,
                ..WatermarkConfig::default()
            },
            ..StoryCollageConfig::default()
        },
    )
    .unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let out_mp = (story.image.width as f64 * story.image.height as f64) / 1e6;
    print_row(
        "Tier 1",
        "StoryCollage (画廊+EXIF+水印)",
        &format!("3图 → {}×{}", story.image.width, story.image.height),
        ms,
        out_mp,
        &format!("txt_px={}", story.text_pixels_drawn),
    );

    let hd_a = synth_scene(1920, 1080, 0.4);
    let hd_b = synth_scene(1920, 1080, 1.9);
    let t0 = Instant::now();
    let de = DoubleExposure::compose(
        &hd_a,
        &hd_b,
        None,
        &DoubleExposureConfig {
            mode: DoubleExposureMode::SilhouetteMask,
            ..DoubleExposureConfig::default()
        },
    )
    .unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    print_row(
        "Tier 1",
        "DoubleExposure (剪影双曝)",
        "2×1920×1080 (2.07 MP)",
        ms,
        2.0736,
        &format!("sil_cov={:.2}", de.silhouette_coverage),
    );

    // ------------------------------------------------------------------------
    // Tier 2
    // ------------------------------------------------------------------------
    let fg_patch = synth_scene(960, 540, 2.7);
    let layer = CompositeLayerInput {
        image: &fg_patch,
        params: CompositeLayerParams {
            perspective_corners: Some([[0.22, 0.20], [0.78, 0.25], [0.75, 0.80], [0.20, 0.75]]),
            blend_mode: BlendMode::Normal,
            mask: LayerMaskSpec::Full,
            auto_harmonize_oklab: 0.85,
            pyramid_blend_levels: 5,
            ..CompositeLayerParams::default()
        },
        external_mask: None,
    };
    let t0 = Instant::now();
    let fc =
        FreeformComposite::compose(&hd_a, &[layer], &FreeformCompositeConfig::default()).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    print_row(
        "Tier 2",
        "FreeformComposite (透视+金字塔)",
        "1920×1080 + 960×540",
        ms,
        2.0736,
        &format!("layers={}", fc.applied_layers),
    );

    let fs_base = synth_scene(1280, 854, 0.7);
    let fs_blur = gaussian_blur_rgb(&fs_base, 2.5);
    let fs_f1 = shift_img(&fs_blur, 1.8, -1.2);
    let t0 = Instant::now();
    let fs =
        FocusStacking::stack(&[&fs_base, &fs_f1, &fs_base], &FocusStackConfig::default()).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let fs_mp = (fs.image.width as f64 * fs.image.height as f64) / 1e6;
    print_row(
        "Tier 2",
        "FocusStacking (3焦面堆栈)",
        "3×1280×854 (1.09 MP)",
        ms,
        fs_mp,
        &format!(
            "shift1=({:.2},{:.2})",
            fs.shifts_px[1][0], fs.shifts_px[1][1]
        ),
    );

    let hd_c = synth_scene(1920, 1080, 3.1);
    let hd_d = synth_scene(1920, 1080, 4.4);
    let hd_e = synth_scene(1920, 1080, 5.2);
    let seq5 = [&hd_a, &hd_b, &hd_c, &hd_d, &hd_e];
    for (label, mode) in [
        ("Temporal (StarTrails星轨)", TemporalMode::StarTrailsLighten),
        ("Temporal (ND1000鲁棒长曝)", TemporalMode::NdLongExposure),
        ("Temporal (TimeSlice时光切片)", TemporalMode::TimeSlice),
        ("Temporal (StrobeMotion频闪)", TemporalMode::StrobeMotion),
    ] {
        let t0 = Instant::now();
        let tr = TemporalLightBlend::blend(
            &seq5,
            &TemporalBlendConfig {
                mode,
                slice_direction: TimeSliceDirection::Diagonal,
                ..TemporalBlendConfig::default()
            },
        )
        .unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        print_row(
            "Tier 2",
            label,
            "5×1920×1080 (2.07 MP)",
            ms,
            2.0736,
            &format!("frames={}", tr.frames_used),
        );
    }

    // ------------------------------------------------------------------------
    // Tier 3
    // ------------------------------------------------------------------------
    let hi_4k = synth_scene(2560, 1440, 0.9);
    let gen_lo = resize_bicubic_rgb(&shift_img(&hi_4k, 2.5, -1.8), 640, 360);
    let t0 = Instant::now();
    let sf =
        GenerativeSuperFusion::fuse(&hi_4k, &gen_lo, None, &SuperFusionConfig::default()).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let sf_mp = (sf.image.width as f64 * sf.image.height as f64) / 1e6;
    print_row(
        "Tier 3",
        "GenerativeSuperFusion (4×超融)",
        "2560×1440 × 640×360",
        ms,
        sf_mp,
        &format!("conf={:.2}", sf.mean_structure_confidence),
    );

    let sr_base = synth_scene(960, 640, 1.3);
    let sr_f1 = shift_img(&sr_base, 0.4, 0.2);
    let sr_f2 = shift_img(&sr_base, -0.3, 0.5);
    let sr_f3 = shift_img(&sr_base, 0.5, -0.4);
    let t0 = Instant::now();
    let sr = MultiFrameSuperRes::reconstruct(
        &[&sr_base, &sr_f1, &sr_f2, &sr_f3],
        &SuperResConfig::default(),
    )
    .unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let sr_mp = (sr.image.width as f64 * sr.image.height as f64) / 1e6;
    print_row(
        "Tier 3",
        "MultiFrameSuperRes (4帧2×超分)",
        "4×960×640 → 1920×1280",
        ms,
        sr_mp,
        &format!("ghost={:.3}", sr.mean_ghost_ratio),
    );

    let rt_src = synth_scene(600, 400, 0.5);
    let rt_mask = GrayF32::new(600, 400, 0.0);
    let t0 = Instant::now();
    let rt = SeamCarvingRetarget::retarget(
        &rt_src,
        Some(&rt_mask),
        &RetargetConfig {
            target_width: 500,
            target_height: 400,
            ..RetargetConfig::default()
        },
    )
    .unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let rt_mp = (rt.image.width as f64 * rt.image.height as f64) / 1e6;
    print_row(
        "Tier 3",
        "SeamCarvingRetarget (前向能量)",
        "600×400 → 500×400 (-100)",
        ms,
        rt_mp,
        &format!("removed_x={}", rt.seams_removed_x),
    );

    // ------------------------------------------------------------------------
    // Tier 4
    // ------------------------------------------------------------------------
    let t0 = Instant::now();
    let bm = BestMomentMerge::merge(
        &[&hd_a, &hd_b, &hd_c],
        &BestMomentConfig {
            align_frames: false,
            regions: vec![
                RegionSelection {
                    frame_index: 1,
                    rect_norm: [0.15, 0.20, 0.28, 0.45],
                    seam_margin_norm: 0.05,
                    ..RegionSelection::default()
                },
                RegionSelection {
                    frame_index: 2,
                    rect_norm: [0.55, 0.22, 0.28, 0.45],
                    seam_margin_norm: 0.05,
                    ..RegionSelection::default()
                },
            ],
            ..BestMomentConfig::default()
        },
    )
    .unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    print_row(
        "Tier 4",
        "BestMomentMerge (DP接缝+金字塔)",
        "3×1920×1080 (2区)",
        ms,
        2.0736,
        &format!("seam={:.3}", bm.mean_seam_cost),
    );

    let t0 = Instant::now();
    let cm = CrossMaterialTransfer::transfer(
        &hd_a,
        &hd_b,
        None,
        &MaterialTransferConfig {
            mode: MaterialTransferMode::Combined,
            ..MaterialTransferConfig::default()
        },
    )
    .unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    print_row(
        "Tier 4",
        "CrossMaterialTransfer (材质+光斑)",
        "1920×1080 频域双迁移",
        ms,
        2.0736,
        &format!("rms={:.4}", cm.injected_texture_rms),
    );

    let refs4 = [
        StyleRefInput {
            image: &hd_b,
            weight: 0.35,
        },
        StyleRefInput {
            image: &hd_c,
            weight: 0.30,
        },
        StyleRefInput {
            image: &hd_d,
            weight: 0.20,
        },
        StyleRefInput {
            image: &hd_e,
            weight: 0.15,
        },
    ];
    let t0 = Instant::now();
    let style = MultiRefStyleFusion::fuse(&hd_a, &refs4, &MultiRefStyleConfig::default()).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    print_row(
        "Tier 4",
        "MultiRefStyleFusion (4图W2质心)",
        "1920×1080 × 4参考图",
        ms,
        2.0736,
        &format!("iters={}", style.barycenter_iters),
    );

    let dp_src = synth_scene(960, 640, 0.8);
    let t0 = Instant::now();
    let dp = DepthParallaxFrames::generate(
        &dp_src,
        None,
        &DepthParallaxConfig {
            num_frames: 8,
            max_disparity_px: 12.0,
            path: ParallaxPath::CircularOrbit,
            ..DepthParallaxConfig::default()
        },
    )
    .unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let dp_mp = (dp_src.width as f64 * dp_src.height as f64 * dp.frames.len() as f64) / 1e6;
    print_row(
        "Tier 4",
        "DepthParallaxFrames (8帧3D视差)",
        "960×640 → 8帧环轨",
        ms,
        dp_mp,
        &format!("unfilled={:.4}", dp.unfilled_hole_ratio),
    );
}
