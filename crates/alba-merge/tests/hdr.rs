//! HDR 合成验收：3 张 ±2 EV、相互平移 7 px、带读出 + 散粒噪声与传感器饱和截断，
//! 其中 +2 EV 那张多了一个走动的人（运动鬼影）。真值是连续场景函数，可逐像素对照。
mod common;
use alba_merge::{ExposureHint, HdrOptions, merge_hdr};
use alba_model::ImageF32;
use common::*;

const W: u32 = 256;
const H: u32 = 192;

/// 场景辐亮度（以参考曝光为单位，1.0 = 参考帧饱和白）：左侧深阴影、右上亮天空、太阳 3.2。
fn scene(x: f32, y: f32) -> [f32; 3] {
    let t = fbm(x, y, 7);
    let mut base = 0.05 + 0.30 * t;
    if x < 0.35 * W as f32 {
        base *= 0.03; // 深阴影：0.0015–0.011
    }
    if x > 0.62 * W as f32 && y < 0.42 * H as f32 {
        base *= 7.0; // 亮天空：0.35–2.5（参考帧过曝）
    }
    let (sx, sy) = (0.82 * W as f32, 0.2 * H as f32);
    let r = ((x - sx).powi(2) + (y - sy).powi(2)).sqrt();
    if r < 9.0 {
        base = 3.2; // 太阳：参考帧 3.2 倍过曝，−2 EV 帧里 0.8
    }
    [base * 1.05, base, base * 0.9]
}

/// 走动的人（只出现在 +2 EV 那一帧，场景坐标）。
fn walker(x: f32, y: f32) -> bool {
    (120.0..140.0).contains(&x) && (100.0..150.0).contains(&y)
}

fn frame(ev: f32, d: (f32, f32), with_walker: bool, seed: u64) -> ImageF32 {
    let g = 2f32.powf(ev);
    let mut img = render(W, H, |x, y| {
        let (sx, sy) = (x + d.0, y + d.1);
        if with_walker && walker(sx, sy) {
            [0.02, 0.018, 0.016]
        } else {
            scene(sx, sy)
        }
    });
    let mut rng = Rng::new(seed);
    for v in img.data.iter_mut() {
        let s = *v * g;
        let noise = (0.0008f32.powi(2) + 0.00002 * s.max(0.0)).sqrt();
        *v = (s + noise * rng.gauss()).min(1.0);
    }
    img
}

struct Case {
    frames: Vec<ImageF32>,
    truth: ImageF32,
}

fn case() -> Case {
    Case {
        // 帧 0（−2 EV）相对参考偏 (7, −3)，帧 2（+2 EV）偏 (−4, 7) 并多一个走动的人
        frames: vec![
            frame(-2.0, (7.0, -3.0), false, 1),
            frame(0.0, (0.0, 0.0), false, 2),
            frame(2.0, (-4.0, 7.0), true, 3),
        ],
        truth: render(W, H, scene),
    }
}

fn region_rel_err(
    out: &ImageF32,
    truth: &ImageF32,
    keep: impl Fn(u32, u32, f32) -> bool,
) -> (f32, usize) {
    let mut e = Vec::new();
    for y in 12..H - 12 {
        for x in 12..W - 12 {
            let t = luma(truth.pixel(x, y));
            if keep(x, y, t) {
                e.push((luma(out.pixel(x, y)) - t).abs() / t);
            }
        }
    }
    let n = e.len();
    (median(e), n)
}

#[test]
fn hdr_bracket_aligns_fuses_and_deghosts() {
    let c = case();
    let t0 = std::time::Instant::now();
    let r = merge_hdr(&c.frames, &HdrOptions::default()).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "EV={:?} shifts={:?} ghost={:.4} DR={:.2} stops，{ms:.1} ms",
        r.ev, r.shifts, r.ghost_fraction, r.dynamic_range_stops
    );
    assert_eq!(r.reference, 1);
    // 自动 EV：真值 −2 / 0 / +2
    for (got, want) in r.ev.iter().zip([-2.0f32, 0.0, 2.0]) {
        assert!((got - want).abs() < 0.03, "EV {got} vs {want}");
    }
    // 对齐：moving(x+dx) ≈ ref(x) ⇒ 期望位移 = −偏移
    for (s, want) in r
        .shifts
        .iter()
        .zip([(-7.0f32, 3.0f32), (0.0, 0.0), (4.0, -7.0)])
    {
        assert!(
            (s.dx - want.0).abs() < 0.1 && (s.dy - want.1).abs() < 0.1,
            "shift {s:?} vs {want:?}"
        );
    }
    // 中间调
    let (mid, n) = region_rel_err(&r.image, &c.truth, |x, y, t| {
        t > 0.02 && t < 0.8 && !walker(x as f32, y as f32)
    });
    println!("中间调相对误差中位数 {mid:.4}（{n} px）");
    assert!(mid < 0.02);
    // 高光：参考帧已过曝（=1.0），合成后应恢复到真值
    let (hi, n) = region_rel_err(&r.image, &c.truth, |_, _, t| t > 1.2);
    let peak = r.image.data.iter().copied().fold(0.0f32, f32::max);
    println!("高光相对误差中位数 {hi:.4}（{n} px），峰值 {peak:.3}");
    assert!(n > 500 && hi < 0.02 && peak > 3.0);
    // 深阴影：参考帧只有底噪，合成后应来自 +2 EV 帧
    let (lo, n) = region_rel_err(&r.image, &c.truth, |_, _, t| t < 0.012);
    let (lo_ref, _) = region_rel_err(&c.frames[1], &c.truth, |_, _, t| t < 0.012);
    println!("阴影相对误差中位数 {lo:.4}（{n} px）；单张参考帧 {lo_ref:.4}");
    assert!(n > 5000 && lo < 0.06 && lo < lo_ref / 2.0);
    assert!(r.dynamic_range_stops > 9.0);

    // 去鬼影：走动的人所在区域应该还原为背景
    let walker_err = |img: &ImageF32| {
        let (mut s, mut t) = (0.0, 0.0);
        for y in 100..150 {
            for x in 120..140 {
                s += luma(img.pixel(x, y));
                t += luma(c.truth.pixel(x, y));
            }
        }
        (s - t) / t
    };
    let with = walker_err(&r.image);
    let without = walker_err(
        &merge_hdr(
            &c.frames,
            &HdrOptions {
                deghost: false,
                ..Default::default()
            },
        )
        .unwrap()
        .image,
    );
    println!("人物区域平均亮度偏差：去鬼影 {with:.4}，不去鬼影 {without:.4}");
    assert!(with.abs() < 0.03, "去鬼影后残留 {with}");
    assert!(without < -0.3, "不去鬼影时应能看到人影（{without}）");
    assert!(r.ghost_fraction > 0.01 && r.ghost_fraction < 0.1);
}

#[test]
fn explicit_exposure_times_and_two_frames() {
    let c = case();
    // 只给两帧（−2 EV 与 0 EV），用曝光时间告知
    let frames = vec![c.frames[0].clone(), c.frames[1].clone()];
    let r = merge_hdr(
        &frames,
        &HdrOptions {
            exposure: ExposureHint::ExposureTimes(vec![1.0 / 400.0, 1.0 / 100.0]),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r.reference, 1);
    assert!((r.ev[0] + 2.0).abs() < 1e-5);
    let (hi, _) = region_rel_err(&r.image, &c.truth, |_, _, t| t > 1.2);
    assert!(hi < 0.02);
    assert!(merge_hdr(&frames[..1], &HdrOptions::default()).is_err());
}

/// 同曝光手持连拍（不是包围曝光）：真实相机读出噪声更大。静止场景不该被当成"鬼影"修掉一大片。
fn noisy_same_exposure(d: (f32, f32), seed: u64) -> ImageF32 {
    let mut img = render(W, H, |x, y| {
        let v = scene(x + d.0, y + d.1);
        [v[0] * 0.5, v[1] * 0.5, v[2] * 0.5]
    });
    let mut rng = Rng::new(seed);
    for v in img.data.iter_mut() {
        let s = *v;
        let noise = (0.004f32.powi(2) + 0.0006 * s.max(0.0)).sqrt();
        *v = (s + noise * rng.gauss()).clamp(0.0, 1.0);
    }
    img
}

#[test]
fn same_exposure_burst_is_not_mistaken_for_ghosts() {
    let frames = vec![
        noisy_same_exposure((2.0, -1.0), 11),
        noisy_same_exposure((0.0, 0.0), 12),
        noisy_same_exposure((-3.0, 2.0), 13),
    ];
    let r = merge_hdr(&frames, &HdrOptions::default()).unwrap();
    println!(
        "同曝光连拍：EV={:?} 鬼影修复区 {:.2}% 包围跨度 {:.2} EV 是否包围 {}",
        r.ev,
        r.ghost_fraction * 100.0,
        r.bracket_span_ev,
        r.bracketed
    );
    assert!(r.ev.iter().all(|e| e.abs() < 0.05));
    assert!(!r.bracketed);
    assert!(
        r.ghost_fraction < 0.02,
        "静止场景被判鬼影 {:.1}%",
        r.ghost_fraction * 100.0
    );
    assert_eq!(r.ghost_map.len(), (W * H) as usize);
}

#[test]
fn exif_prior_is_refined_by_pixels_and_reported() {
    let c = case();
    // EXIF 记录的是取整后的档位：−1.7 / 0 / +2.3（真实 −2 / 0 / +2）
    let r = merge_hdr(
        &c.frames,
        &HdrOptions {
            exposure: ExposureHint::ExifPrior(vec![-1.7, 0.0, 2.3]),
            ..Default::default()
        },
    )
    .unwrap();
    println!(
        "EXIF 先验 {:?} → 采用 {:?}，像素自估 {:?}，鬼影 {:.2}%",
        r.ev_prior,
        r.ev,
        r.ev_auto,
        r.ghost_fraction * 100.0
    );
    assert_eq!(r.ev_prior.as_deref(), Some(&[-1.7f32, 0.0, 2.3][..]));
    for (got, want) in r.ev.iter().zip([-2.0f32, 0.0, 2.0]) {
        assert!((got - want).abs() < 0.03, "EV {got} vs {want}");
    }
    for (got, want) in r.ev_auto.iter().zip([-2.0f32, 0.0, 2.0]) {
        assert!((got - want).abs() < 0.03, "自估 EV {got} vs {want}");
    }
    assert!(r.bracketed && (r.bracket_span_ev - 4.0).abs() < 0.1);
    // 鬼影图：走动的人那块（场景坐标，参考帧坐标即场景坐标）应被标出，静止天空不应
    let at = |x: u32, y: u32| r.ghost_map[(y * W + x) as usize];
    let walker_mean = (105..145)
        .map(|y| (122..138).map(|x| at(x, y)).sum::<f32>())
        .sum::<f32>()
        / (40.0 * 16.0);
    let sky_mean = (10..60)
        .map(|y| (180..240).map(|x| at(x, y)).sum::<f32>())
        .sum::<f32>()
        / (50.0 * 60.0);
    println!("鬼影图：人物区 {walker_mean:.2}，天空 {sky_mean:.3}");
    assert!(walker_mean > 0.6 && sky_mean < 0.05);
    // 输出亮度以中间帧为准（0 EV 锚点）：中间调与参考帧一致
    let (mid, _) = region_rel_err(&r.image, &c.truth, |x, y, t| {
        t > 0.02 && t < 0.8 && !walker(x as f32, y as f32)
    });
    assert!(mid < 0.02);
}
