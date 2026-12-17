//! 堆栈验收：5 张夜景，各自平移最多 4 px，叠加 σ = 0.03 的高斯噪声；
//! 另在第 2 帧加飞机航迹、第 4 帧加热噪点，检验 Sigma 剔除。
mod common;
use alba_merge::{StackMode, StackOptions, stack};
use alba_model::ImageF32;
use common::*;

const W: u32 = 240;
const H: u32 = 180;
const SIGMA: f32 = 0.03;
/// 各帧相对参考帧（第 3 张）的场景偏移
const OFFS: [(f32, f32); 5] = [
    (4.0, 0.0),
    (-4.0, 2.0),
    (0.0, 0.0),
    (2.0, -4.0),
    (-3.0, -3.0),
];

fn night(blocks: &Blocks) -> impl Fn(f32, f32) -> [f32; 3] + Sync + '_ {
    move |x, y| {
        // 天空渐变 + 云层纹理
        let sky = 0.03 + 0.05 * (1.0 - y / H as f32) + 0.04 * fbm(x, y, 11);
        let mut v = [sky * 0.8, sky * 0.9, sky * 1.2];
        // 星点
        let mut r = Rng::new(5);
        for _ in 0..60 {
            let (sx, sy, a) = (
                r.range(0.0, W as f32),
                r.range(0.0, 0.55 * H as f32),
                r.range(0.2, 0.9),
            );
            let d2 = (x - sx).powi(2) + (y - sy).powi(2);
            let s = a * (-d2 / 1.5).exp();
            v.iter_mut().for_each(|c| *c += s);
        }
        // 建筑剪影 + 窗灯
        if y > 0.55 * H as f32 + 20.0 * fbm(x * 0.3, 0.0, 3) {
            let t = blocks.tint(x, y);
            let lit = t[0] > 1.5;
            v = if lit {
                [0.55, 0.42, 0.20]
            } else {
                [0.02 * t[0], 0.02 * t[1], 0.025 * t[2]]
            };
        }
        v
    }
}

fn frames(extra: bool) -> (Vec<ImageF32>, ImageF32) {
    let blocks = Blocks::random(160, W as f32 + 20.0, H as f32 + 20.0, 21);
    let scene = night(&blocks);
    let truth = render(W, H, &scene);
    let fs = OFFS
        .iter()
        .enumerate()
        .map(|(i, &(dx, dy))| {
            let mut img = render(W, H, |x, y| scene(x + dx, y + dy));
            let mut rng = Rng::new(100 + i as u64);
            for v in img.data.iter_mut() {
                *v += SIGMA * rng.gauss();
            }
            if extra && i == 1 {
                // 飞机航迹：一条 2 px 宽的亮线
                for x in 0..W {
                    let yy = 20.0 + 0.4 * x as f32;
                    for y in yy as u32..(yy as u32 + 2).min(H) {
                        let p = img.pixel(x, y);
                        img.set_pixel(x, y, [p[0] + 0.6, p[1] + 0.6, p[2] + 0.5]);
                    }
                }
            }
            if extra && i == 3 {
                let mut r = Rng::new(77);
                for _ in 0..80 {
                    let (x, y) = (
                        (r.uniform() * W as f32) as u32,
                        (r.uniform() * H as f32) as u32,
                    );
                    img.set_pixel(x, y, [1.0, 1.0, 1.0]);
                }
            }
            img
        })
        .collect();
    (fs, truth)
}

fn opts(mode: StackMode) -> StackOptions {
    StackOptions {
        mode,
        crop_to_common: false, // PSNR 需在参考图原始坐标下比较
        ..Default::default()
    }
}

#[test]
fn stacking_improves_psnr_by_more_than_5_5_db() {
    let (fs, truth) = frames(false);
    let (x0, y0, x1, y1) = (6, 6, W - 6, H - 6);
    let single = psnr(&fs[2], &truth, x0, y0, x1, y1);
    for (name, mode, need) in [
        ("均值", StackMode::Mean, 5.5),
        ("Sigma 剔除均值", StackMode::SIGMA_CLIPPED, 5.5),
        // 5 帧中值的理论效率 ≈ 1/1.44，增益上限约 5.4 dB
        ("中值", StackMode::Median, 4.5),
    ] {
        let t0 = std::time::Instant::now();
        let r = stack(&fs, &opts(mode)).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        for (s, &(dx, dy)) in r.shifts.iter().zip(&OFFS) {
            assert!(
                (s.dx + dx).abs() < 0.08 && (s.dy + dy).abs() < 0.08,
                "{name} {s:?} vs {dx},{dy}"
            );
        }
        let p = psnr(&r.image, &truth, x0, y0, x1, y1);
        println!(
            "{name}: 单帧 {single:.2} dB → {p:.2} dB（+{:.2} dB），剔除 {:.3}%，噪声估计 {:?}，{ms:.1} ms",
            p - single,
            r.rejected_fraction * 100.0,
            r.frame_noise
        );
        assert!(p - single >= need, "{name} 只提升 {:.2} dB", p - single);
        // 亚像素估计可能让共同区再少 1 px
        assert!(
            (W - 9..=W - 8).contains(&r.common.width) && (H - 7..=H - 6).contains(&r.common.height)
        );
    }
}

#[test]
fn sigma_clipping_removes_plane_trail_and_hot_pixels() {
    let (fs, truth) = frames(true);
    let trail_err = |img: &ImageF32| {
        let (mut s, mut n) = (0.0f32, 0);
        // 航迹在第 2 帧（偏移 −4, 2）；换到参考坐标后检查同一条线附近
        for x in 10..W - 10 {
            let yy = 20.0 + 0.4 * (x as f32 + 4.0) + 2.0;
            for y in yy as u32..yy as u32 + 2 {
                if y > 6 && y < H - 6 {
                    s += luma(img.pixel(x, y)) - luma(truth.pixel(x, y));
                    n += 1;
                }
            }
        }
        s / n as f32
    };
    let clip = stack(&fs, &opts(StackMode::SIGMA_CLIPPED)).unwrap();
    let mean = stack(&fs, &opts(StackMode::Mean)).unwrap();
    let med = stack(&fs, &opts(StackMode::Median)).unwrap();
    let (ec, em, ed) = (
        trail_err(&clip.image),
        trail_err(&mean.image),
        trail_err(&med.image),
    );
    println!(
        "航迹处平均偏差：Sigma {ec:.4}，均值 {em:.4}，中值 {ed:.4}；剔除 {:.3}%",
        clip.rejected_fraction * 100.0
    );
    assert!(em > 0.08, "均值应残留航迹");
    assert!(ec.abs() < 0.015 && ed.abs() < 0.03);
    let max_hot = |img: &ImageF32| {
        let mut m = 0.0f32;
        for y in 6..H - 6 {
            for x in 6..W - 6 {
                m = m.max((luma(img.pixel(x, y)) - luma(truth.pixel(x, y))).abs());
            }
        }
        m
    };
    let (hc, hm) = (max_hot(&clip.image), max_hot(&mean.image));
    println!("最大单像素偏差：Sigma {hc:.3}，均值 {hm:.3}");
    assert!(hm > 0.15 && hc < 0.12);
    let psnr_gain =
        psnr(&clip.image, &truth, 6, 6, W - 6, H - 6) - psnr(&fs[2], &truth, 6, 6, W - 6, H - 6);
    assert!(
        psnr_gain > 5.5,
        "有离群值时 Sigma 剔除仍应 +5.5 dB，实际 {psnr_gain:.2}"
    );
}

#[test]
fn crop_to_common_area() {
    let (fs, _) = frames(false);
    let r = stack(&fs, &StackOptions::default()).unwrap();
    assert_eq!(
        (r.image.width, r.image.height),
        (r.common.width, r.common.height)
    );
    assert!((4..=5).contains(&r.common.x) && (2..=3).contains(&r.common.y));
}
