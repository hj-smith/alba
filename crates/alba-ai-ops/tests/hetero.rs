//! 千图千面：原型明亮、真不同、AiProgram 克制；流式接口按序交付且内存有界；RBF 表缓存；VM 异常计数。
use alba_ai_ops::*;
use alba_model::{ColorDomain, ImageF32};
use glam::{Vec3, vec3};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};

fn image(w: u32, h: u32, f: impl Fn(f32, f32) -> Vec3) -> ImageF32 {
    let mut i = ImageF32::new(w, h, ColorDomain::WORKING);
    for y in 0..h {
        for x in 0..w {
            i.set_pixel(x, y, f(x as f32 / w as f32, y as f32 / h as f32).to_array())
        }
    }
    i
}
fn tex(u: f32, v: f32) -> f32 {
    0.5 + 0.5 * ((u * 61.).sin() * (v * 47.).cos())
}
/// 8 类常见题材：雪景、暖色人像、森林纹理、海边蓝天、夕阳逆光、城市夜景、灰天平光、室内暖光。
fn scenes() -> Vec<ImageF32> {
    vec![
        image(96, 64, |u, v| {
            Vec3::splat(0.45 + 0.25 * v) * vec3(0.95, 1.0, 1.08) + Vec3::splat(0.02 * tex(u, v))
        }),
        image(96, 64, |u, v| {
            let face = ((u - 0.5).powi(2) + (v - 0.45).powi(2)).sqrt() < 0.25;
            if face {
                vec3(0.42, 0.26, 0.17)
            } else {
                vec3(0.2, 0.18, 0.16) + Vec3::splat(0.03 * v)
            }
        }),
        image(96, 64, |u, v| {
            vec3(0.05, 0.09, 0.03) * (0.5 + 1.5 * tex(u * 3., v * 3.))
        }),
        image(96, 64, |u, v| {
            if v < 0.5 {
                vec3(0.18, 0.32, 0.62)
            } else {
                vec3(0.3, 0.27, 0.2) + Vec3::splat(0.05 * tex(u, v))
            }
        }),
        image(96, 64, |u, v| {
            let sun = ((u - 0.7).powi(2) + (v - 0.3).powi(2)).sqrt() < 0.08;
            if sun {
                vec3(3.0, 2.2, 1.2)
            } else {
                vec3(0.35, 0.2, 0.08) * (1.2 - v)
            }
        }),
        image(96, 64, |u, v| {
            let lamp = (u * 10.).fract() < 0.08 && v < 0.5;
            if lamp {
                vec3(1.6, 1.1, 0.6)
            } else {
                vec3(0.012, 0.012, 0.02) * (0.5 + tex(u, v))
            }
        }),
        image(96, 64, |u, v| {
            Vec3::splat(0.22 + 0.04 * v + 0.01 * tex(u, v))
        }),
        image(96, 64, |u, v| {
            vec3(0.24, 0.15, 0.08) * (0.7 + 0.6 * tex(u * 0.5, v * 0.5))
        }),
    ]
}

fn mean_l(i: &ImageF32) -> f32 {
    let n = (i.width * i.height) as f32;
    i.data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| to_lab(Vec3::from_slice(p)).x)
        .sum::<f32>()
        / n
}
fn region_luma(i: &ImageF32, x0: u32, x1: u32, y0: u32, y1: u32) -> f32 {
    let mut s = 0.;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = i.pixel(x, y);
            s += 0.2627 * p[0] + 0.678 * p[1] + 0.0593 * p[2];
        }
    }
    s / ((x1 - x0) * (y1 - y0)) as f32
}

#[test]
fn archetypes_are_bright_diverse_and_restrained() {
    let imgs = scenes();
    let fps: Vec<_> = imgs
        .iter()
        .map(|i| PhotoFingerprint::extract(i).unwrap())
        .collect();
    let plans = HeterogeneousStylePlanner {
        taste: TasteBias::default(),
        diversity: 1.,
    }
    .plan(&fps);
    let kinds: std::collections::HashSet<_> = plans.iter().map(|p| p.archetype).collect();
    for p in &plans {
        let g = &p.global;
        println!(
            "{:<6} EV {:+.2} 对比 {:+.0} 高光 {:+.0} 阴影 {:+.0} 白 {:+.0} 黑 {:+.0} 自然饱和 {:+.0} 饱和 {:+.0}",
            p.intent,
            g.exposure_ev,
            g.contrast,
            g.highlights,
            g.shadows,
            g.whites,
            g.blacks,
            g.vibrance,
            g.saturation
        );
    }
    let spread = slider_spread(&plans);
    println!("原型 {} 种，滑块差异 RMS {spread:.3}", kinds.len());
    assert!(kinds.len() >= 6);
    assert!(spread > 0.25);
    // 夜景拿到夜色通透并明显提亮
    assert_eq!(plans[5].archetype, StyleArchetype::NightClarity);
    assert!(plans[5].global.exposure_ev > 0.8 && plans[5].global.exposure_ev < 1.5);
    for (p, (img, f)) in plans.iter().zip(imgs.iter().zip(&fps)) {
        let g = &p.global;
        // 明亮：不往暗里调；阴影提、高光压；黑场只小幅动
        // 本来就亮的画面不被压暗（≥ −0.1 EV）；偏暗的一定提亮
        let raw = 3. * (0.56 / f.quantiles[1].max(0.05)).log2();
        assert!(g.exposure_ev > -0.1, "{} 曝光 {}", p.intent, g.exposure_ev);
        if raw > 0.5 {
            assert!(
                g.exposure_ev > 0.3,
                "{} 偏暗却没提亮 {}",
                p.intent,
                g.exposure_ev
            );
        }
        assert!(g.shadows > 0. && g.highlights < 0.);
        assert!((-10.0..=14.0).contains(&g.blacks));
        assert!(g.saturation >= -30. && g.saturation <= 15.);
        // 不偏紫：有彩度的色轮都不落在紫 / 品红区
        let cg = &g.color_grading;
        for w in [&cg.shadows, &cg.midtones, &cg.highlights, &cg.global] {
            assert!(
                w.chroma < 1. || !(250.0..340.0).contains(&w.hue_deg),
                "{} 色轮 {:?}",
                p.intent,
                w.hue_deg
            );
            assert!(w.chroma <= 20.);
        }
        // AiProgram 克制：不压暗、不加暗角、不偏紫
        let out = apply_ai_program(img.clone(), &p.program).unwrap();
        let (dl, before, after) = (
            mean_l(&out) - mean_l(img),
            region_luma(img, 0, 12, 0, 8),
            region_luma(&out, 0, 12, 0, 8),
        );
        let (cb, ca) = (
            region_luma(img, 42, 54, 28, 36),
            region_luma(&out, 42, 54, 28, 36),
        );
        let vignette = (after / before) / (ca / cb);
        assert!(dl > -0.01, "{} 整体变暗 {dl}", p.intent);
        assert!(
            (vignette - 1.).abs() < 0.03,
            "{} 角落/中心比变化 {vignette}",
            p.intent
        );
        let field = p.program.field.as_ref().unwrap();
        assert!(
            field
                .stops
                .iter()
                .all(|s| s.hue == 0. && s.contrast == 0. && s.temperature.abs() < 0.02)
        );
        assert!(p.program.rig.is_none());
        assert!(
            p.program
                .optics
                .as_ref()
                .is_none_or(|o| o.fog.is_none() && o.halation.is_none())
        );
    }
    // 多样性为零：整批统一基调，配方完全相同
    let same = HeterogeneousStylePlanner {
        taste: TasteBias::default(),
        diversity: 0.,
    }
    .plan(&fps);
    assert!(
        same.iter()
            .all(|p| p.archetype == StyleArchetype::UnifiedBase)
    );
    // 用户偏暖：全局色轮推向暖橙
    let warm = HeterogeneousStylePlanner {
        taste: TasteBias {
            warmth: 0.8,
            ..Default::default()
        },
        diversity: 1.,
    }
    .plan(&fps);
    assert!(
        warm.iter()
            .all(|p| p.global.color_grading.global.chroma >= 8.)
    );
}

#[test]
fn streaming_is_in_order_bounded_and_matches_batch() {
    let imgs = scenes();
    let programs: Vec<_> = HeterogeneousStylePlanner {
        taste: TasteBias::default(),
        diversity: 1.,
    }
    .plan(
        &imgs
            .iter()
            .map(|i| PhotoFingerprint::extract(i).unwrap())
            .collect::<Vec<_>>(),
    )
    .into_iter()
    .map(|p| p.program)
    .collect();
    let live = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0);
    let mut order = vec![];
    let mut streamed = vec![];
    let workers = 3;
    let report = run_heterogeneous_stream(
        0..imgs.len(),
        workers,
        |i, k| {
            // "解码"：此刻一张大图进入内存
            let n = live.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(n, Ordering::SeqCst);
            Ok((imgs[k].clone(), programs[i].clone()))
        },
        |i, img, rep| {
            assert_eq!(rep.index, i);
            order.push(i);
            streamed.push(img.unwrap().data);
            live.fetch_sub(1, Ordering::SeqCst);
        },
    )
    .unwrap();
    assert_eq!(order, (0..8).collect::<Vec<_>>());
    assert!(
        peak.load(Ordering::SeqCst)
            <= workers.min(std::thread::available_parallelism().map_or(1, usize::from))
    );
    assert_eq!(report.items.len(), 8);
    let batch = run_heterogeneous_batch(imgs.into_iter().zip(programs).collect(), workers).unwrap();
    for (a, b) in streamed.iter().zip(&batch.images) {
        assert_eq!(a, &b.as_ref().unwrap().data);
    }
    // 解码失败只影响那一张
    let r = run_heterogeneous_stream(
        0..3,
        2,
        |_, k| {
            if k == 1 {
                Err(alba_model::AlbaError::Decode("坏文件".into()))
            } else {
                Ok((image(8, 8, |_, _| Vec3::splat(0.2)), AiProgram::default()))
            }
        },
        |_, _, _| {},
    )
    .unwrap();
    assert!(r.items[1].error.as_deref().unwrap().contains("坏文件"));
    assert!(r.items[0].error.is_none() && r.items[2].error.is_none());
}

#[test]
fn rbf_bake_is_cached_and_vm_counts_non_finite() {
    let warp = RbfColorWarp {
        anchors: vec![Anchor {
            src_lab: [0.5, 0.01, 0.02],
            dst_lab: [0.52, 0.0, 0.03],
            sigma: 0.123_457,
        }],
        smoothing: 1e-4,
    };
    let a = warp.bake_cached().unwrap();
    let t = std::time::Instant::now();
    let b = warp.bake_cached().unwrap();
    assert!(std::sync::Arc::ptr_eq(&a, &b));
    assert!(t.elapsed().as_millis() < 5);

    let mut img = image(10, 10, |u, _| vec3(u, 0.2, 0.3));
    let stats = PixelProgram {
        delta: [
            json!(["Div", "G", ["Sub", "R", "R"]]),
            0.into(),
            json!(["Sqrt", -1]),
        ],
        ..Default::default()
    }
    .run(&mut img)
    .unwrap();
    println!("{stats:?}");
    // R：G/0 每像素一次；B：sqrt(−1) 每像素一次
    assert_eq!(stats.non_finite_replaced, 200);
    assert_eq!(stats.first_bad_node_pixels, 100);
    assert_eq!(stats.non_finite_pixels, 100);
    assert!(
        stats
            .first_bad_node
            .as_deref()
            .unwrap()
            .starts_with("R 通道")
    );
    assert!(stats.first_bad_node.as_deref().unwrap().contains("Div"));
    assert!(img.data.iter().all(|v| v.is_finite()));
}
