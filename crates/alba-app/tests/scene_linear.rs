//! 对工作域、局部算子与跨分辨率坐标的公开接口做数值回归。
use alba_model::{ColorDomain, ImageF32};

fn field(w: u32, h: u32, v: f32) -> ImageF32 {
    let mut image = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    image.data.fill(v);
    image
}

#[test]
fn gradient_sky_rejects_ridge_structure() {
    let mut sky = field(96, 64, 0.);
    let mut material = sky.clone();
    for y in 0..64 {
        for x in 0..96 {
            let v = 0.45 + 0.0004 * y as f32;
            sky.set_pixel(x, y, [0.8 * v, v, 1.1 * v]);
            material.set_pixel(x, y, if y > 15 + x / 3 { [0.1; 3] } else { [1.; 3] });
        }
    }
    let result = alba_hypercompose::CrossMaterialTransfer::transfer(
        &sky,
        &material,
        None,
        &Default::default(),
    )
    .unwrap();
    assert!(
        result.injected_texture_rms < 1e-6,
        "{}",
        result.injected_texture_rms
    );
}

#[test]
fn normalized_donor_and_explicit_override() {
    use alba_postproc::{Spot, SpotMode, resolve_spot_source};
    let resolve = |size: u32, source_xy| {
        let img = field(size, size, 0.25);
        resolve_spot_source(
            &img,
            &Spot {
                mode: SpotMode::Heal,
                target_xy: [0.3, 0.4],
                source_xy,
                radius_px: 0.04 * size as f32,
                opacity: 1.,
                feather: 0.4,
            },
        )
        .unwrap()
    };
    for size in [100, 600] {
        let [x, y] = resolve(size, None);
        assert!(
            (x - 0.388).abs() < 1e-5 && (y - 0.4).abs() < 1e-5,
            "{x} {y}"
        );
        assert_eq!(resolve(size, Some([0.9, 0.5])), [0.9, 0.5]);
    }
}

#[test]
fn depth_map_and_focus_band_change_blur() {
    let mut image = field(48, 48, 0.);
    image.set_pixel(24, 24, [1.; 3]);
    let mut cfg = alba_app::OpticalLabConfig {
        bokeh_enabled: true,
        focus_depth: 0.,
        focus_band: 0.1,
        ..Default::default()
    };
    let depth = vec![0.6; 48 * 48];
    let blur = alba_app::apply_optical_lab_with_depth(&image, &cfg, Some(&depth)).unwrap();
    cfg.focus_band = 0.7;
    let sharp = alba_app::apply_optical_lab_with_depth(&image, &cfg, Some(&depth)).unwrap();
    assert!(sharp.pixel(24, 24)[0] > 0.99 && blur.pixel(24, 24)[0] < 0.1);
}

#[test]
fn linear_curve_extrapolates_and_mono_survives_wheels() {
    use alba_pipeline::finish::Finish;
    let mut g = alba_model::GlobalWhiteboxParams::default();
    g.tone_curve.luma = vec![[0., 0.], [1., 0.8]];
    g.color_grading.highlights.chroma = 40.;
    g.saturation = -100.;
    let mut rgb = [1.5, 1.5, 1.5, 3., 3., 3.];
    Finish::new(&g).apply_creative_grade_linear(&mut rgb);
    assert!(rgb[0] > 1. && rgb[3] > rgb[0] + 1.);
    for p in rgb.as_chunks::<3>().0 {
        assert!(p[0] == p[1] && p[1] == p[2]);
    }
}

#[test]
fn hdr_uses_aligned_ev_and_retains_ghost_peak() {
    use alba_merge::{ExposureHint, HdrOptions, merge_hdr};
    let a = field(400, 64, 0.2);
    let mut b = field(400, 64, 0.4);
    for y in 15..28 {
        for x in 200..225 {
            b.set_pixel(x, y, [0.05; 3]);
        }
    }
    let opts = HdrOptions {
        align: false,
        reference: Some(0),
        exposure: ExposureHint::EvOffsets(vec![0., 1.]),
        ..Default::default()
    };
    let result = merge_hdr(&[a, b], &opts).unwrap();
    assert_eq!(result.ev, [0., 1.]);
    let preview = result.ghost_preview.unwrap();
    assert_eq!((preview.width, preview.height), (200, 32));
    assert!(preview.pixels.iter().any(|&v| v > 128));
}

#[test]
fn superres_excludes_fully_occluded_frame() {
    use alba_hypercompose::{MultiFrameSuperRes, SuperResConfig};
    let a = field(64, 64, 0.18);
    let b = field(64, 64, 0.19);
    let c = field(64, 64, 0.9);
    let result = MultiFrameSuperRes::reconstruct(
        &[&a, &b, &c],
        &SuperResConfig {
            max_shift_px: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(result.contributing_frames, 2);
    assert!((result.image.pixel(40, 40)[0] - 0.185).abs() < 0.002);
}
