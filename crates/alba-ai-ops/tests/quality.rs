use alba_ai_ops::*;
use alba_model::{ColorDomain, ImageF32};
use glam::{Vec3, vec3};
use serde_json::{Value, json};
fn image(w: u32, h: u32, f: impl Fn(u32, u32) -> Vec3) -> ImageF32 {
    let mut i = ImageF32::new(w, h, ColorDomain::WORKING);
    for y in 0..h {
        for x in 0..w {
            i.set_pixel(x, y, f(x, y).to_array())
        }
    }
    i
}
fn run(i: &ImageF32, p: AiProgram) -> ImageF32 {
    apply_ai_program(i.clone(), &p).unwrap()
}
fn lab(i: &ImageF32) -> Vec<Vec3> {
    i.data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| to_lab((*p).into()))
        .collect()
}
fn diff(a: &ImageF32, b: &ImageF32) -> f32 {
    a.data
        .iter()
        .zip(&b.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max)
}
#[test]
fn round_trip_and_zero_copy() {
    let data = json!({"future":{"rev":10,"color":[1,2,3]}});
    let p: AiProgram = serde_json::from_value(data.clone()).unwrap();
    assert_eq!(serde_json::to_value(&p).unwrap()["future"], data["future"]);
    let i = image(31, 13, |_, _| vec3(-0.1, 0.5, 2.));
    let ptr = i.data.as_ptr();
    let out = apply_ai_program(i, &p).unwrap();
    assert_eq!(ptr, out.data.as_ptr());
    assert_eq!(out.pixel(0, 0), [-0.1, 0.5, 2.]);
}
#[test]
fn rbf_off_grid_hit_and_no_folds() {
    let mut r = RbfColorWarp {
        anchors: vec![
            Anchor {
                src_lab: [0.413, -0.073, 0.011],
                dst_lab: [0.433, -0.067, 0.018],
                sigma: 0.17,
            },
            Anchor {
                src_lab: [0.762, 0.09, -0.087],
                dst_lab: [0.751, 0.071, -0.075],
                sigma: 0.21,
            },
        ],
        smoothing: 1e-7,
    };
    let lut = r.bake().unwrap();
    let worst = r
        .anchors
        .iter()
        .map(|a| lut.map(a.src_lab.into()).distance(a.dst_lab.into()))
        .fold(0., f32::max);
    assert!(worst < 1e-5);
    r.anchors[0].dst_lab[0] = 1.6;
    let extreme = r.bake().unwrap();
    assert!(extreme.scale < 1.);
    let mut prev = Vec3::ZERO;
    let mut peak = 0f32;
    for i in 0..=2000 {
        let q = extreme.map(vec3(i as f32 / 2000., -0.073, 0.011));
        if i > 0 {
            assert!(q.x > prev.x);
            peak = peak.max(q.distance(prev))
        }
        prev = q
    }
    println!(
        "rbf max_error={worst:.9} extreme_scale={} peak_step={peak:.7}",
        extreme.scale
    );
    assert!(peak < 0.001);
}
#[test]
fn spatial_joint_field() {
    let i = image(31, 31, |x, _| {
        Vec3::splat(if x == 0 { 0.01 } else { 0.125 })
    });
    let stops = [
        FieldShape::Radial {
            center: [0.5, 0.5],
            radius: 0.5,
        },
        FieldShape::Linear([1., 0., 0.]),
        FieldShape::Quadratic([0., 0., 0., 0., 0., 1.]),
        FieldShape::LumaBand {
            center: 0.5,
            width: 0.1,
        },
    ]
    .into_iter()
    .map(|shape| FieldStop {
        shape,
        temperature: 0.02,
        hue: 0.,
        saturation: 0.,
        contrast: 0.,
    })
    .collect();
    let out = run(
        &i,
        AiProgram {
            field: Some(SpatialColorField { stops }),
            ..Default::default()
        },
    );
    let l = lab(&out);
    assert!(l[0].z.abs() < 1e-5);
    assert!((l[15 * 31 + 15].z - 0.053125).abs() < 1e-5);
    assert!(l[960].z > 0.059);
}
fn color_chart() -> ImageF32 {
    image(64, 64, |x, y| {
        from_lab(vec3(
            0.2 + 0.6 * x as f32 / 63.,
            0.18 * y as f32 / 63. - 0.09,
            ((x * 13 + y * 31) % 53) as f32 / 430. - 0.06,
        ))
    })
}
#[test]
fn ot_covariance_and_quantiles() {
    let i = color_chart();
    let target = image(64, 64, |x, y| {
        let p = to_lab(i.pixel(x, y).into());
        from_lab(vec3(
            0.2 + 0.72 * p.x + 0.4 * p.y,
            0.02 + 1.25 * p.y + 0.18 * p.z,
            p.z * 0.75 + 0.3 * p.y - 0.025,
        ))
    });
    let stats = |i: &ImageF32| ColorStats::measure(&lab(i)).unwrap();
    let expected = stats(&target);
    let error = |g: ColorStats| {
        g.covariance
            .iter()
            .flatten()
            .zip(expected.covariance.iter().flatten())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let before = error(stats(&i));
    let mut op = OptimalTransportTransfer::from_reference(&target).unwrap();
    op.slices = 0;
    let transfer = |op| {
        run(
            &i,
            AiProgram {
                transfer: Some(op),
                ..Default::default()
            },
        )
    };
    let after = error(stats(&transfer(op.clone())));
    assert!(after < before * 0.001);
    op.slices = 6;
    let sliced = error(stats(&transfer(op.clone())));
    println!("OT covariance Frobenius before={before:.9} affine={after:.9} sliced={sliced:.9}");
    assert!(sliced < before * 0.01);
    op.preserve_luma = true;
    let out = transfer(op);
    assert!(
        lab(&out)
            .iter()
            .zip(lab(&i))
            .all(|(a, b)| (a.x - b.x).abs() < 1e-5)
    );
}
#[test]
fn sliced_transfer_matches_non_gaussian_projection() {
    let i = color_chart();
    let target: Vec<_> = (0..4096)
        .map(|j| [if j < 1024 { 0.2 } else { 0.8 }, 0., 0.])
        .collect();
    let mut op = OptimalTransportTransfer {
        target: ColorTarget::Palette(target),
        strength: 1.,
        preserve_luma: false,
        slices: 0,
    };
    let error = |o: OptimalTransportTransfer| {
        let mut ls = lab(&run(
            &i,
            AiProgram {
                transfer: Some(o),
                ..Default::default()
            },
        ));
        ls.sort_by(|a, b| a.x.total_cmp(&b.x));
        ls.iter()
            .enumerate()
            .map(|(j, p)| (p.x - if j < 1024 { 0.2 } else { 0.8 }).abs())
            .sum::<f32>()
            / 4096.
    };
    let old = error(op.clone());
    op.slices = 1;
    let new = error(op);
    println!("sliced W1 {old:.6} -> {new:.6}");
    assert!(new < old * 0.03)
}
#[test]
fn highlight_energy_and_protection() {
    let i = image(81, 81, |x, y| {
        Vec3::splat(if (38..43).contains(&x) && (38..43).contains(&y) {
            2.
        } else {
            0.12
        })
    });
    let energy = |out: &ImageF32| {
        out.data
            .iter()
            .zip(&i.data)
            .map(|(a, b)| a - b)
            .sum::<f32>()
    };
    let mut delta = vec![];
    for j in 0..3 {
        let mut p = AiProgram::default();
        if j < 2 {
            p.optics = Some(AtmosphereAndOptics {
                halation: (j == 0).then_some(Halation {
                    threshold: 1.,
                    radii_px: [2., 5.],
                    amount: 0.5,
                }),
                bloom: (j == 1).then_some(ProMistBloom {
                    threshold: 1.,
                    sigma_px: 3.,
                    amount: 0.4,
                }),
                fog: None,
            })
        } else {
            p.rig = Some(VirtualLightRig {
                relief: 2.,
                lights: vec![Light::VolumetricSunbeam {
                    origin: [0.5, 0.5],
                    decay: 1.,
                    steps: 16,
                    color: [0.2, 0.15, 0.05],
                }],
            })
        }
        let out = run(&i, p.clone());
        delta.push(energy(&out));
        let black = image(81, 81, |_, _| Vec3::splat(0.01));
        assert_eq!(run(&black, p), black);
        if j < 2 {
            assert_eq!(out.pixel(0, 0), i.pixel(0, 0));
            assert!(out.pixel(45, 40)[0] > 0.12)
        }
        if j == 0 {
            let [r, g, b] = out.pixel(45, 40);
            assert!(r > g && g > b)
        }
    }
    println!("halation bloom beam energy={delta:?}");
    assert!((delta[0] - 15.45).abs() < 0.02 && (delta[1] - 30.).abs() < 0.01 && delta[2] > 1.);
}

#[test]
fn directional_point_rim_fog() {
    let i = image(63, 63, |x, _| Vec3::splat(if x < 31 { 0.2 } else { 0.8 }));
    let fire = |l| {
        run(
            &i,
            AiProgram {
                rig: Some(VirtualLightRig {
                    relief: 12.,
                    lights: vec![l],
                }),
                ..Default::default()
            },
        )
    };
    let sun = fire(Light::DirectionalSun {
        direction: [0., 0., 1.],
        color: [0.5; 3],
    });
    assert!((sun.pixel(0, 0)[0] - 0.3).abs() < 1e-5);
    let spot = fire(Light::PointLight {
        position: [0.2, 0.5, 0.1],
        radius: 0.3,
        color: [1.; 3],
    });
    assert!(spot.pixel(12, 31)[0] > spot.pixel(12, 0)[0]);
    let rim = fire(Light::RimLight {
        direction: [-1., 0., 0.],
        color: [1.; 3],
    });
    assert!(rim.pixel(30, 0)[0] > 0.25);
    assert_eq!(rim.pixel(0, 0), i.pixel(0, 0));
    let fog = run(
        &i,
        AiProgram {
            optics: Some(AtmosphereAndOptics {
                fog: Some(DepthFog {
                    air: [1.; 3],
                    density: 1.,
                    vertical: 0.6,
                }),
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    assert!(fog.pixel(2, 0)[0] > fog.pixel(2, 62)[0]);
}
#[test]
fn five_band_reconstruction_and_gain() {
    let i = image(129, 73, |x, y| {
        Vec3::splat(0.35 + ((x * 31 + y * 7) % 100) as f32 * 0.001 + 0.13 * (x as f32 / 11.).sin())
    });
    let sculpt = |gains| {
        run(
            &i,
            AiProgram {
                sculpt: Some(WaveletSculpt {
                    gains,
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
    };
    let e = diff(&i, &sculpt([1.; 5]));
    assert!(e < 1e-4);
    let changes: Vec<_> = (0..5)
        .map(|j| {
            let mut g = [1.; 5];
            g[j] = 0.;
            diff(&i, &sculpt(g))
        })
        .collect();
    println!("wavelet reconstruction={e:.9} independent gains={changes:?}");
    assert!(changes.iter().all(|&v| v > 0.0001))
}
#[test]
fn patchmatch_wire_and_polygon() {
    let clean = image(128, 96, |x, y| {
        Vec3::splat(0.24 + 0.001 * x as f32 + 0.03 * (y as f32 * 0.31).sin())
    });
    let mut damaged = clean.clone();
    let mut mask = vec![0.; 128 * 96];
    for y in 0..96 {
        for x in 61..64 {
            damaged.set_pixel(x, y, [0.; 3]);
            mask[(y * 128 + x) as usize] = 1.
        }
    }
    let op = |mask| AiProgram {
        repair: Some(PatchInpaint {
            mask,
            patch_radius: 3,
            levels: 3,
            passes: 5,
            poisson_steps: 60,
        }),
        ..Default::default()
    };
    for m in [
        Mask::Soft(mask.clone()),
        Mask::Polygon(vec![[0.48, -0.1], [0.5, -0.1], [0.5, 1.1], [0.48, 1.1]]),
    ] {
        let repaired = run(&damaged, op(m));
        let mut error = 0.;
        for (k, &alpha) in mask.iter().enumerate() {
            let a = repaired.data[3 * k];
            let b = clean.data[3 * k];
            if alpha > 0. {
                error += (a - b).abs()
            } else {
                assert_eq!(a, b)
            }
        }
        let mae = error / 288.;
        println!("wire MAE={mae:.7}");
        assert!(mae < 0.008)
    }
}
#[test]
fn cyan_formula_and_safe_rejection() {
    let i = image(4, 4, |_, _| vec3(0.4, 0.6, 0.2));
    let p:AiProgram=serde_json::from_value(json!({"pixels":{"opacity":0.5,"delta":[["Mul",-0.2,"R"],["Mul",0.1,["Sub",1,"G"]],["Mix",0,0.2,"X"]]}})).unwrap();
    let out = run(&i, p);
    let color = Vec3::from(out.pixel(3, 2));
    assert!(color.distance(vec3(0.36, 0.62, 0.3)) < 1e-6);
    let compile = |v| {
        PixelProgram {
            delta: [v, 0.into(), 0.into()],
            ..Default::default()
        }
        .compile()
    };
    let mut tree = Value::from(1);
    for _ in 0..8 {
        tree = Value::Array(vec!["Add".into(), tree.clone(), tree])
    }
    assert!(compile(tree).is_err());
    let mut deep = Value::from(1);
    for _ in 0..33 {
        deep = Value::Array(vec!["Add".into(), 1.into(), deep])
    }
    assert!(compile(deep).is_err());
    assert!(compile(json!(["Select", 0, 1])).is_err());
    let invalid = PixelProgram {
        delta: [
            json!(["Div", 1, 0]),
            json!(["Log", -1]),
            json!(["Sqrt", -1]),
        ],
        ..Default::default()
    };
    assert_eq!(
        run(
            &i,
            AiProgram {
                pixels: Some(invalid),
                ..Default::default()
            }
        ),
        i
    );
}
#[test]
fn vm_lab_edge_formula() {
    let i = color_chart();
    let p:AiProgram=serde_json::from_value(json!({"pixels":{"space":"OkLab","delta":[["Mul",0.2,["Sub","L","BlurL"]],["Mul",0.02,"Edge"],["Select",["Sub","X",0.5],0.01,-0.01]]}})).unwrap();
    let out = run(&i, p);
    let a = lab(&i);
    let b = lab(&out);
    assert!((b[0].z - a[0].z + 0.01).abs() < 1e-5);
    assert!(b[35].y > a[35].y);
    assert!(b[0].x < a[0].x);
}
#[test]
fn generation_detail_and_boundary() {
    let i = image(96, 96, |x, y| {
        Vec3::splat(if (x + y) % 2 == 0 { 0.35 } else { 0.25 })
    });
    let g = image(7, 8, |_, _| vec3(0.5, 0.35, 0.21));
    let compose = |t, mask, h| {
        let mut out = i.clone();
        compose_generative_layer(
            &mut out,
            &g,
            &GenerativeLayerSpec {
                mask,
                preserve_high_freq_detail: t,
                harmonize: h,
                feather_px: 2.,
                ..Default::default()
            },
        )
        .unwrap();
        out
    };
    let amp = |z: &ImageF32| z.pixel(48, 48)[0] - z.pixel(49, 48)[0];
    let flat = compose(0., Mask::Full, 0.);
    let full = compose(1., Mask::Full, 0.);
    let ratio = amp(&full) / amp(&i);
    println!("detail retained={ratio:.6}");
    assert!((ratio - 1.).abs() < 0.001);
    assert!(amp(&flat).abs() < 1e-6);
    let mask = Mask::Polygon(vec![[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]);
    let raw = compose(1., mask.clone(), 0.);
    let fixed = compose(1., mask, 1.);
    assert_eq!(fixed.pixel(0, 0), i.pixel(0, 0));
    assert!(diff(&fixed, &i) < diff(&raw, &i) * 0.1);
}
#[test]
fn encoded_generation() {
    let mut encoded = std::io::Cursor::new(Vec::new());
    image::RgbImage::from_pixel(3, 2, image::Rgb([128, 128, 128]))
        .write_to(&mut encoded, image::ImageFormat::Png)
        .unwrap();
    let i = image(23, 17, |_, _| Vec3::ZERO);
    let out = run(
        &i,
        AiProgram {
            layer: Some(GenerativeLayerSpec {
                bytes: encoded.into_inner(),
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    assert!((out.pixel(3, 4)[0] - 0.21586).abs() < 1e-4);
}
#[test]
fn eight_distinct_programs_and_error_isolation() {
    let images: Vec<_> = (0..8)
        .map(|j| {
            image(128, 96, |x, y| match j {
                0 => Vec3::splat(if x < 120 { 0.005 } else { 1.5 }),
                1 => Vec3::splat(if x < 64 { 0.05 } else { 1. }),
                2 => Vec3::splat(0.15 + 0.14 * ((x + y) % 2) as f32),
                3 => vec3(0.18, 0.2, 0.35),
                4 => vec3(0.45, 0.23, 0.18),
                5 => Vec3::splat(x as f32 / 170.),
                6 => vec3(0.08, 0.14, 0.15),
                _ => Vec3::splat(0.9),
            })
        })
        .collect();
    let fp: Vec<_> = images
        .iter()
        .map(|i| PhotoFingerprint::extract(i).unwrap())
        .collect();
    let planner = HeterogeneousStylePlanner {
        taste: TasteBias::default(),
        diversity: 1.,
    };
    let plans = planner.plan(&fp);
    let styles = plans
        .iter()
        .map(|p| &p.intent)
        .collect::<std::collections::HashSet<_>>()
        .len();
    assert!(styles >= 6);
    assert_eq!(
        plans
            .iter()
            .map(|p| serde_json::to_string(&p.program).unwrap())
            .collect::<std::collections::HashSet<_>>()
            .len(),
        8
    );
    let jobs = images
        .into_iter()
        .zip(plans.into_iter().map(|p| p.program))
        .collect();
    let batch = run_heterogeneous_batch(jobs, 4).unwrap();
    assert!(batch.images.iter().all(Option::is_some));
    let delta: Vec<_> = batch
        .report
        .items
        .iter()
        .zip(&fp)
        .map(|(item, src)| {
            let dst = item.fingerprint.as_ref().unwrap();
            PhotoFingerprint {
                mean_lab: (Vec3::from(dst.mean_lab) - Vec3::from(src.mean_lab)).to_array(),
                ..Default::default()
            }
        })
        .collect();
    println!(
        "8 scenes families={styles} edit_spread={} output_spread={} total_ms={:.3}",
        style_spread(&delta),
        batch.report.spread,
        batch.report.total_ms
    );
    // 风格主体在全局滑块里（宿主写进配方后走显影管线）；AiProgram 只做克制的光色点缀
    let sliders = slider_spread(&planner.plan(&fp));
    println!("slider_spread={sliders:.3}");
    assert!(sliders > 0.25);
    assert!(style_spread(&delta) > 0.005 && style_spread(&delta) < 0.05);
    let bad = AiProgram {
        pixels: Some(PixelProgram {
            delta: [json!(["Foo"]), 0.into(), 0.into()],
            ..Default::default()
        }),
        ..Default::default()
    };
    let mixed = run_heterogeneous_batch(
        vec![(color_chart(), bad), (color_chart(), AiProgram::default())],
        2,
    )
    .unwrap();
    assert!(
        mixed.images[0].is_none()
            && mixed.report.items[0].error.is_some()
            && mixed.images[1].is_some()
    );
}
