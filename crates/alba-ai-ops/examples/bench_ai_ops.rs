//! 先从工作区根目录运行 prepare.ps1。读盘、复制与校验不计入单算子时间。
use alba_ai_ops::*;
use alba_model::{ColorDomain, ImageF32};
use glam::{Vec3, vec3};
use rayon::prelude::*;
use serde_json::json;
use std::time::Instant;
const W: u32 = 2048;
const H: u32 = 1365;
fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}
fn read(j: usize) -> ImageF32 {
    let bytes = std::fs::read(format!("target/photos/{j}.rgb")).unwrap();
    assert_eq!(bytes.len(), (W * H * 3) as usize);
    let mut i = ImageF32::new(W, H, ColorDomain::WORKING);
    let table: [f32; 256] = std::array::from_fn(|j| alba_color::lut::decode_srgb(j as f32 / 255.));
    let m = alba_color::matrix::srgb().inverse();
    i.data
        .par_chunks_exact_mut(3)
        .zip(bytes.par_chunks_exact(3))
        .for_each(|(p, b)| {
            p.copy_from_slice(
                &(m * vec3(
                    table[b[0] as usize],
                    table[b[1] as usize],
                    table[b[2] as usize],
                ))
                .to_array(),
            )
        });
    i
}
fn measure(name: &str, i: &ImageF32, run: impl Fn(ImageF32) -> ImageF32) {
    let mut times = [0.; 3];
    let mut checksum = 0.;
    for t in &mut times {
        let input = i.clone();
        let at = Instant::now();
        let out = run(input);
        *t = ms(at);
        checksum = out.data.iter().step_by(701).map(|&v| v as f64).sum::<f64>();
        assert!(out.data.iter().all(|v| v.is_finite()));
    }
    let mut sorted = times;
    sorted.sort_by(f64::total_cmp);
    println!(
        "{name:21} ms={times:.3?} median={:.3} sampled_sum={checksum:.4}",
        sorted[1]
    );
}
fn main() {
    let at = Instant::now();
    let inputs: Vec<_> = (0..8).map(read).collect();
    println!(
        "8x {W}x{H} read_linearize_ms={:.3} rayon={}",
        ms(at),
        rayon::current_num_threads()
    );
    let i = &inputs[0];
    let stage =
        |name: &str, p: AiProgram| measure(name, i, |img| apply_ai_program(img, &p).unwrap());
    let warp = RbfColorWarp {
        anchors: vec![
            Anchor {
                src_lab: [0.45, 0.08, 0.02],
                dst_lab: [0.47, 0.07, 0.04],
                sigma: 0.18,
            },
            Anchor {
                src_lab: [0.75, 0.01, -0.1],
                dst_lab: [0.72, 0.01, -0.12],
                sigma: 0.2,
            },
        ],
        smoothing: 1e-6,
    };
    stage(
        "RBF bake + LUT",
        AiProgram {
            warp: Some(warp),
            ..Default::default()
        },
    );
    let stops = [
        FieldShape::Linear([0., -1., 1.]),
        FieldShape::Radial {
            center: [0.6, 0.3],
            radius: 0.5,
        },
        FieldShape::Quadratic([1., 0., 0., -0.4, 0., -0.4]),
        FieldShape::LumaBand {
            center: 0.6,
            width: 0.3,
        },
    ]
    .into_iter()
    .map(|shape| FieldStop {
        shape,
        temperature: 0.008,
        hue: 0.05,
        saturation: 0.05,
        contrast: 0.03,
    })
    .collect();
    stage(
        "SpatialColorField",
        AiProgram {
            field: Some(SpatialColorField { stops }),
            ..Default::default()
        },
    );
    let mut transfer = OptimalTransportTransfer::from_reference(&inputs[1]).unwrap();
    transfer.slices = 0;
    stage(
        "Gaussian OT",
        AiProgram {
            transfer: Some(transfer.clone()),
            ..Default::default()
        },
    );
    transfer.slices = 6;
    stage(
        "OT + 6 slices",
        AiProgram {
            transfer: Some(transfer),
            ..Default::default()
        },
    );
    let lights = [
        (
            "DirectionalSun",
            Light::DirectionalSun {
                direction: [0.5, 0.3, 1.],
                color: [0.15; 3],
            },
        ),
        (
            "PointLight",
            Light::PointLight {
                position: [0.5, 0.3, 0.2],
                radius: 0.35,
                color: [0.25; 3],
            },
        ),
        (
            "Sunbeam 16 steps",
            Light::VolumetricSunbeam {
                origin: [0.6, 0.1],
                decay: 1.5,
                steps: 16,
                color: [0.2, 0.15, 0.1],
            },
        ),
        (
            "RimLight",
            Light::RimLight {
                direction: [0.5, 0.3, 0.5],
                color: [0.35; 3],
            },
        ),
    ];
    for (name, l) in lights {
        stage(
            name,
            AiProgram {
                rig: Some(VirtualLightRig {
                    relief: 10.,
                    lights: vec![l],
                }),
                ..Default::default()
            },
        );
    }
    let optics = |name: &str, o| {
        stage(
            name,
            AiProgram {
                optics: Some(o),
                ..Default::default()
            },
        )
    };
    optics(
        "DepthFog",
        AtmosphereAndOptics {
            fog: Some(DepthFog {
                air: [0.7, 0.8, 0.9],
                density: 0.25,
                vertical: 0.6,
            }),
            ..Default::default()
        },
    );
    optics(
        "Halation",
        AtmosphereAndOptics {
            halation: Some(Halation {
                threshold: 0.55,
                radii_px: [2., 7.],
                amount: 0.35,
            }),
            ..Default::default()
        },
    );
    optics(
        "ProMistBloom",
        AtmosphereAndOptics {
            bloom: Some(ProMistBloom {
                threshold: 0.52,
                sigma_px: 5.,
                amount: 0.3,
            }),
            ..Default::default()
        },
    );
    stage(
        "WaveletSculpt",
        AiProgram {
            sculpt: Some(WaveletSculpt {
                gains: [0.8, 0.75, 1.2, 1.1, 1.05],
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    stage(
        "PatchInpaint",
        AiProgram {
            repair: Some(PatchInpaint {
                mask: Mask::Polygon(vec![[0.1, 0.35], [0.9, 0.36], [0.9, 0.363], [0.1, 0.353]]),
                patch_radius: 2,
                levels: 3,
                passes: 3,
                poisson_steps: 20,
            }),
            ..Default::default()
        },
    );
    stage("VM RGB",serde_json::from_value(json!({"pixels":{"opacity":0.8,"delta":[["Mul",-0.1,"R"],["Mul",0.03,["Sub",1,"G"]],["Mix",0,0.04,"X"]]}})).unwrap());
    stage("VM OkLab edge",serde_json::from_value(json!({"pixels":{"space":"OkLab","delta":[["Mul",0.2,["Sub","L","BlurL"]],["Mul",-0.02,"Edge"],["Mul",0.02,["Sin","Hue"]]]}})).unwrap());
    let mut small = ImageF32::new(512, 341, ColorDomain::WORKING);
    for y in 0..341 {
        for x in 0..512 {
            let p = Vec3::from(i.pixel(x * 4, y * 4));
            small.set_pixel(x, y, (p * vec3(1.15, 1.01, 0.92)).to_array());
        }
    }
    let spec = GenerativeLayerSpec {
        mask: Mask::Polygon(vec![[0.15, 0.2], [0.75, 0.1], [0.8, 0.8], [0.1, 0.85]]),
        ..Default::default()
    };
    measure("Layer 512x341", i, |mut img| {
        compose_generative_layer(&mut img, &small, &spec).unwrap();
        img
    });
    let at = Instant::now();
    let fp: Vec<_> = inputs
        .iter()
        .map(|i| PhotoFingerprint::extract(i).unwrap())
        .collect();
    let elapsed = ms(at);
    println!(
        "fingerprints total_ms={elapsed:.3} mean_ms={:.3}",
        elapsed / 8.
    );
    let planner = HeterogeneousStylePlanner {
        taste: TasteBias {
            warmth: 0.18,
            contrast: 0.1,
            atmosphere: 0.3,
        },
        diversity: 1.,
    };
    let at = Instant::now();
    let plans = planner.plan(&fp);
    let elapsed = ms(at);
    let unique = plans
        .iter()
        .map(|p| serde_json::to_string(&p.program).unwrap())
        .collect::<std::collections::HashSet<_>>()
        .len();
    println!("planner_ms={elapsed:.4} unique={unique}");
    assert_eq!(unique, 8);
    let mut times = vec![];
    for workers in [
        1,
        rayon::current_num_threads(),
        rayon::current_num_threads(),
        rayon::current_num_threads(),
    ] {
        let jobs = inputs
            .iter()
            .cloned()
            .zip(plans.iter().map(|p| p.program.clone()))
            .collect();
        let batch = run_heterogeneous_batch(jobs, workers).unwrap();
        let r = batch.report;
        assert!(batch.images.iter().all(Option::is_some));
        assert!(r.items.iter().all(|x| x.error.is_none()));
        println!(
            "batch workers={} total_ms={:.3} mean_ms={:.3} photos_s={:.3} spread={:.6}",
            r.workers,
            r.total_ms,
            r.mean_ms,
            8000. / r.total_ms,
            r.spread
        );
        times.push(r.total_ms);
        if times.len() == 4 {
            let mut shifts = vec![];
            for (j, item) in r.items.iter().enumerate() {
                let out = item.fingerprint.as_ref().unwrap();
                let delta = Vec3::from(out.mean_lab) - Vec3::from(fp[j].mean_lab);
                shifts.push(PhotoFingerprint {
                    mean_lab: delta.to_array(),
                    ..Default::default()
                });
                println!(
                    "#{j} {} ms={:.3} L={:.3?} edge={:.3} delta_lab={:.5?}",
                    plans[j].intent,
                    item.elapsed_ms,
                    fp[j].quantiles,
                    fp[j].edge_density,
                    delta.to_array()
                );
            }
            println!(
                "input_spread={:.6} edit_mean_lab_spread={:.6}",
                style_spread(&fp),
                style_spread(&shifts)
            );
        }
    }
    times[1..].sort_by(f64::total_cmp);
    println!(
        "parallel median_ms={:.3} mean_ms={:.3} speedup_vs_one={:.2}x",
        times[2],
        times[2] / 8.,
        times[0] / times[2]
    );
    // 在 45 MP 全分辨率下测原片奈奎斯特纹理的幅度，独立于实拍代理基准。
    let mut original = ImageF32::new(8256, 5504, ColorDomain::WORKING);
    original
        .data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(k, p)| {
            p.fill(if (k + k / 8256) % 2 == 0 { 0.35 } else { 0.25 });
        });
    let mut flat = ImageF32::new(512, 341, ColorDomain::WORKING);
    flat.data.fill(0.45);
    let at = Instant::now();
    compose_generative_layer(
        &mut original,
        &flat,
        &GenerativeLayerSpec {
            preserve_high_freq_detail: 1.,
            ..Default::default()
        },
    )
    .unwrap();
    let elapsed = ms(at);
    let gain = (original.pixel(4000, 2500)[0] - original.pixel(4001, 2500)[0]) / 0.1;
    assert!((gain - 1.).abs() < 0.001);
    println!("synthetic 8256x5504 compose_ms={elapsed:.3} detail_gain={gain:.6}");
}
