use alba_postproc::*;
fn image(w: u32, h: u32, f: impl Fn(u32, u32) -> [f32; 3]) -> ImageF32 {
    let mut img = ImageF32::new(w, h, Default::default());
    for y in 0..h {
        for x in 0..w {
            img.set_pixel(x, y, f(x, y));
        }
    }
    img
}
#[test]
fn auto_inscribe_no_black_pixels() {
    let mut samples = 0;
    for (w, h) in [(303, 159), (124, 203), (177, 177)] {
        let src = image(w, h, |_, _| [0.64; 3]);
        for deg in [-45., -12.5, 9., 38., 45.] {
            for (v, k) in [(0., 0.), (100., -90.), (-80., 75.)] {
                let p = GeometryParams {
                    auto_inscribe: true,
                    straighten_deg: deg,
                    vertical_keystone: v,
                    horizontal_keystone: k,
                    ..Default::default()
                };
                let out = apply_geometry(src.clone(), &p);
                assert!(out.data.iter().all(|c| (c - 0.64).abs() < 1e-5));
                assert!(out.width < w && out.height < h);
                samples += out.width * out.height;
            }
        }
    }
    println!("内接 {samples} 像素，黑边 0");
}
#[test]
fn crop_flip_and_subpixel_transform() {
    let src = image(200, 120, |x, y| [x as f32, y as f32, 1.]);
    let p = GeometryParams {
        crop_rect: Some([0.15, 0.25, 0.6, 0.5]),
        flip_h: true,
        flip_v: true,
        ..Default::default()
    };
    let out = apply_geometry(src.clone(), &p);
    assert_eq!((out.width, out.height), (120, 60));
    assert_eq!(out.pixel(0, 0), [169., 89., 1.]);
    assert_eq!(out.pixel(119, 59), [50., 30., 1.]);
    let out = apply_geometry(
        src,
        &GeometryParams {
            aspect: 1.5,
            scale: 2.,
            ..Default::default()
        },
    );
    let [x, y, _] = out.pixel(130, 70);
    assert!((x - (99.5 + 30.5 / 3.)).abs() < 2e-5 && (y - 64.75).abs() < 2e-5);
}
#[test]
fn projective_trapezoid_restores_rectangle() {
    // 原片梯形的左右边界在 y=−80 时位于 ±88，在 y=80 时位于 ±72。
    let src = image(401, 321, |x, y| {
        let limit = 80. - 0.1 * (y as f32 - 160.);
        [f32::from((x as f32 - 200.).abs() <= limit); 3]
    });
    let out = apply_geometry(
        src,
        &GeometryParams {
            vertical_keystone: 0.2 / 0.0035,
            ..Default::default()
        },
    );
    let mut max_error = 0;
    for y in 60..=260 {
        let xs: Vec<u32> = (0..401).filter(|&x| out.pixel(x, y)[0] >= 0.5).collect();
        max_error = max_error
            .max(xs[0].abs_diff(120))
            .max(xs.last().unwrap().abs_diff(280));
    }
    println!("梯形校正 201 行，两侧最大误差 {max_error} px");
    assert!(max_error <= 1);
}
fn spot() -> Spot {
    Spot {
        mode: SpotMode::Heal,
        target_xy: [0.5; 2],
        source_xy: None,
        radius_px: 13.,
        feather: 0.3,
        opacity: 1.,
    }
}
#[test]
fn automatic_dust_removal() {
    let clean = image(257, 193, |x, y| {
        [
            0.13 + x as f32 * 0.001,
            0.3 + y as f32 * 0.002,
            0.7 - (x + y) as f32 * 0.001,
        ]
    });
    let mut dirty = clean.clone();
    for y in 0u32..193 {
        for x in 0u32..257 {
            if x.abs_diff(128).pow(2) + y.abs_diff(96).pow(2) <= 8 * 8 {
                dirty.set_pixel(x, y, [0.; 3]);
            }
        }
    }
    apply_spots(&mut dirty, &[spot()]);
    let max = clean
        .data
        .iter()
        .zip(dirty.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    println!("自动修复最大通道残差 {max:.9}");
    assert!(max < 0.03);
}
#[test]
fn clone_and_heal_preserve_source_texture() {
    let src = image(129, 129, |x, y| {
        if x.abs_diff(32).pow(2) + y.abs_diff(64).pow(2) <= 5 * 5 {
            [0.6; 3]
        } else if x < 48 {
            [0.4; 3]
        } else {
            [0.18; 3]
        }
    });
    let mut s = Spot {
        source_xy: Some([0.25, 0.5]),
        radius_px: 12.,
        feather: 0.5,
        mode: SpotMode::Clone,
        ..spot()
    };
    let mut cloned = src.clone();
    apply_spots(&mut cloned, &[s]);
    assert_eq!(cloned.pixel(64, 64), [0.6; 3]);
    assert!((cloned.pixel(73, 64)[0] - 0.29).abs() < 1e-5);
    let mut healed = src;
    s.mode = SpotMode::Heal;
    apply_spots(&mut healed, &[s]);
    assert!((healed.pixel(64, 64)[0] - 0.38).abs() < 1e-5);
    assert!((healed.pixel(73, 64)[0] - 0.18).abs() < 1e-5);
}
#[test]
fn highlight_protection_grain_range_and_repeatability() {
    let mut v = image(121, 81, |x, _| if x == 0 { [1.; 3] } else { [0.3; 3] });
    vignette(
        &mut v,
        &Vignette {
            amount: -80.,
            highlight_protection: 100.,
            ..Default::default()
        },
    );
    assert_eq!(v.pixel(0, 0), [1.; 3]);
    assert_eq!(v.pixel(60, 40), [0.3; 3]);
    assert!(v.pixel(120, 80)[0] < 0.16);
    let mut img = image(121, 81, |x, _| {
        [match x {
            0 => 0.,
            120 => 1.,
            _ => 0.5,
        }; 3]
    });
    let mut copy = img.clone();
    let grain = FilmGrain {
        amount: 55.,
        size: 42.,
        roughness: 65.,
    };
    film_grain(&mut img, &grain);
    film_grain(&mut copy, &grain);
    assert_eq!(img, copy);
    assert_eq!(img.pixel(0, 0), [0.; 3]);
    assert_eq!(img.pixel(120, 0), [1.; 3]);
    assert!((img.pixel(10, 10)[0] - 0.5).abs() > 1e-5);
}
#[test]
fn pipeline_order_and_neutral_identity() {
    let img = image(81, 81, |x, y| [0.1 + ((x * 3 + y) % 17) as f32 * 0.02; 3]);
    assert_eq!(apply_postproc(img.clone(), &Default::default()), img);
    let p = PostProcParams {
        spots: vec![spot()],
        luminance_denoise: 40.,
        color_denoise: 60.,
        dehaze: 32.,
        clarity: 30.,
        texture: -20.,
        local_masks: vec![LocalMaskLayer {
            invert: true,
            adjust: LocalAdjustments {
                exposure_ev: 0.6,
                ..Default::default()
            },
            ..Default::default()
        }],
        sharpening: Sharpening {
            amount: 44.,
            ..Default::default()
        },
        geometry: GeometryParams {
            straighten_deg: 12.,
            auto_inscribe: true,
            crop_rect: Some([0.1, 0.1, 0.7, 0.8]),
            ..Default::default()
        },
        vignette: Vignette {
            amount: -50.,
            ..Default::default()
        },
        grain: FilmGrain {
            amount: 45.,
            size: 35.,
            roughness: 27.,
        },
    };
    let mut out = img.clone();
    apply_spots(&mut out, &p.spots);
    denoise(&mut out, 40., 60.);
    dehaze(&mut out, 32.);
    clarity(&mut out, 30.);
    texture(&mut out, -20.);
    apply_local_masks(&mut out, &p.local_masks);
    sharpen(&mut out, &p.sharpening);
    out = apply_geometry(out, &p.geometry);
    vignette(&mut out, &p.vignette);
    film_grain(&mut out, &p.grain);
    assert_eq!(out, apply_postproc(img, &p));
}
