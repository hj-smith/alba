use MaskOp::*;
use MaskSource::*;
use alba_color::matrix;
use alba_postproc::*;
use glam::Vec3;
fn layer(shape: MaskSource) -> LocalMaskLayer {
    LocalMaskLayer {
        shapes: vec![(Add, shape)],
        ..Default::default()
    }
}
fn render(img: &ImageF32, s: MaskSource) -> Vec<f32> {
    render_mask_alpha(img.width, img.height, img, &layer(s))
}
fn close(a: f32, b: f32) {
    assert!((a - b).abs() < 2e-5, "{a} ≠ {b}");
}
fn ramp() -> MaskSource {
    LinearGradient {
        start: [0., 0.],
        end: [1., 0.],
    }
}
#[test]
fn linear_radial_and_boolean() {
    let img = ImageF32::new(9, 9, Default::default());
    let line = render(&img, ramp());
    assert_eq!([line[0], line[2], line[4], line[8]], [1., 0.84375, 0.5, 0.]);
    let ellipse = |invert| RadialGradient {
        center: [0.5; 2],
        rx: 0.5,
        ry: 0.125,
        angle_deg: 90.,
        feather: 0.5,
        invert,
    };
    let a = render(&img, ellipse(false));
    close(a[40], 1.);
    close(a[42], 0.);
    close(a[13], 0.5);
    close(render(&img, ellipse(true))[40], 0.);
    let l = LocalMaskLayer {
        shapes: vec![
            (Add, ramp()),
            (Add, ramp()),
            (Subtract, ramp()),
            (Intersect, ramp()),
        ],
        invert: true,
        opacity: 0.8,
        ..Default::default()
    };
    let b = render_mask_alpha(9, 9, &img, &l);
    close(b[40], (1. - 0.75 * 0.5 * 0.5) * 0.8);
    close(b[0], 0.8);
    close(b[8], 0.8);
}
#[test]
fn brush_segments_flow_and_eraser() {
    let img = ImageF32::new(17, 17, Default::default());
    let s = BrushStroke {
        points: vec![[0.25, 0.25], [0.75, 0.25], [0.75, 0.75]],
        radius_px: 4.,
        hardness: 0.5,
        flow: 0.6,
        erase: false,
    };
    let erase = BrushStroke {
        points: vec![[0.5, 0.25]],
        radius_px: 1.,
        hardness: 1.,
        flow: 0.5,
        erase: true,
    };
    let a = render(
        &img,
        BrushMask {
            strokes: vec![s, erase],
        },
    );
    close(a[4 * 17 + 4], 0.6);
    close(a[4 * 17 + 8], 0.3);
    close(a[4 * 17 + 12], 0.6);
    close(a[17 + 4], 0.3);
    close(a[10 * 17 + 12], 0.6);
    close(a[12 * 17 + 4], 0.);
}
#[test]
fn perceptual_ranges() {
    let mut img = ImageF32::new(4, 1, Default::default());
    for (x, (l, h)) in [(0.2, 359f32), (0.45, 1.), (0.6, 180.), (0.9, 90.)]
        .into_iter()
        .enumerate()
    {
        let v = matrix::cartesian(Vec3::new(l, 0.08, h.to_radians()));
        img.set_pixel(
            x as u32,
            0,
            (matrix::xyz().inverse() * matrix::lab_to_xyz(v)).to_array(),
        );
    }
    let a = render(
        &img,
        LuminanceRange {
            min_l: 0.5,
            max_l: 0.7,
            feather: 0.1,
        },
    );
    for (&x, y) in a.iter().zip([0., 0.5, 1., 0.]) {
        close(x, y);
    }
    assert_eq!(
        render(
            &img,
            ColorRange {
                hue_deg: 0.,
                chroma: 0.08,
                tolerance: 0.01,
                feather: 0.02
            }
        ),
        vec![1., 1., 0., 0.]
    );
}
#[test]
fn raster_refinement_recovers_step() {
    let mut img = ImageF32::new(64, 24, Default::default());
    let mut data = vec![0; 64 * 24];
    for y in 0..24 {
        for x in 0..64 {
            img.set_pixel(x, y, [if x < 32 { 0.05 } else { 0.8 }; 3]);
            data[(y * 64 + x) as usize] = match x {
                0..=29 => 0,
                30 => 51,
                31 => 102,
                32 => 153,
                33 => 204,
                _ => 255,
            };
        }
    }
    let a = render(
        &img,
        RasterMask {
            width: 64,
            height: 24,
            data,
            refine_radius_px: 6,
        },
    );
    println!("边缘细化 {:.6} {:.6}", a[31], a[32]);
    assert!(a[31] < 0.15 && a[32] > 0.85);
    let small = ImageF32::new(3, 3, Default::default());
    let b = render(
        &small,
        RasterMask {
            width: 2,
            height: 2,
            data: vec![0, 255, 255, 0],
            refine_radius_px: 0,
        },
    );
    assert_eq!(b, [0., 0.5, 1., 0.5, 0.5, 0.5, 1., 0.5, 0.]);
}
#[test]
fn exact_exposure_and_unselected_pixels() {
    let mut img = ImageF32::new(21, 21, Default::default());
    for p in img.data.as_chunks_mut::<3>().0 {
        *p = [0.17, 0.32, 0.9];
    }
    let original = img.clone();
    let mut l = layer(RadialGradient {
        center: [0.5; 2],
        rx: 0.25,
        ry: 0.25,
        angle_deg: 0.,
        feather: 0.,
        invert: false,
    });
    l.adjust.exposure_ev = 1.5;
    apply_local_masks(&mut img, &[l]);
    for y in 0u32..21 {
        for x in 0u32..21 {
            let a = original.pixel(x, y);
            let b = img.pixel(x, y);
            if x.abs_diff(10).pow(2) + y.abs_diff(10).pow(2) <= 25 {
                for (q, p) in b.into_iter().zip(a) {
                    close(q, p * 2f32.powf(1.5));
                }
            } else {
                assert_eq!(a, b);
            }
        }
    }
}
#[test]
fn every_local_control_changes_selected_pixels_only() {
    let mut src = ImageF32::new(48, 32, Default::default());
    for y in 0..32 {
        for x in 0..48 {
            let v = (0.015 + y as f32 / 34.) * (1. + 0.08 * ((x + y) as f32).sin());
            src.set_pixel(x, y, [v, v * 0.9, v * 0.82]);
        }
    }
    for i in 0..14 {
        let mut l = layer(LinearGradient {
            start: [0.25, 0.],
            end: [0.5, 0.],
        });
        let a = &mut l.adjust;
        let controls = [
            &mut a.exposure_ev,
            &mut a.contrast,
            &mut a.highlights,
            &mut a.shadows,
            &mut a.whites,
            &mut a.blacks,
            &mut a.temperature_shift,
            &mut a.tint_shift,
            &mut a.vibrance,
            &mut a.saturation,
            &mut a.clarity,
            &mut a.dehaze,
            &mut a.sharpness,
            &mut a.denoise,
        ];
        *controls[i] = if i == 0 { 1. } else { 55. };
        let mut img = src.clone();
        apply_local_masks(&mut img, &[l]);
        let mut max = 0f32;
        for y in 0..32 {
            for x in 0..48 {
                if x >= 24 {
                    assert_eq!(src.pixel(x, y), img.pixel(x, y));
                } else {
                    max = max.max((src.pixel(x, y)[0] - img.pixel(x, y)[0]).abs());
                }
            }
        }
        assert!(max > 1e-5, "滑块 {i} 没有生效");
    }
}

#[test]
fn sky_and_off_center_subject() {
    let mut img = ImageF32::new(61, 61, Default::default());
    for y in 0..61 {
        for x in 0..61 {
            img.set_pixel(
                x,
                y,
                if y < 30 {
                    [0.18, 0.38, 0.85]
                } else {
                    [0.15, 0.09, 0.04]
                },
            );
        }
    }
    let sky = render(&img, AiSky { feather: 0.6 });
    assert!(sky[0] > 0.99 && sky[60 * 61] < 0.01);
    let fg = render(
        &img,
        AiSubject {
            center: [0.25, 0.65],
            radius: [0.23, 0.4],
            feather: 0.55,
        },
    );
    assert!(fg[39 * 61 + 15] > 0.99 && fg[39 * 61 + 45] < 0.01);
}
