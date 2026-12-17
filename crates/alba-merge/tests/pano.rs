//! 全景验收：从一张已知的宽幅风景（真值）裁出 3 张 35% 重叠、相邻差 0.4 EV、上下错位的子图，
//! 自动匹配 + 增益拉齐 + 多频段融合后逐像素对照真值；另测 2° 手持旋转与真实圆柱投影。
mod common;
use alba_merge::pano::focal_px_from_35mm;
use alba_merge::{BlendMode, MotionModel, PanoOptions, Projection, stitch};
use alba_model::ImageF32;
use common::*;

const SW: f32 = 760.0;
const SH: f32 = 280.0;

fn landscape(blocks: &Blocks) -> impl Fn(f32, f32) -> [f32; 3] + Sync + '_ {
    move |x, y| {
        let ridge = 0.45 * SH
            + 40.0 * (vnoise(x, 0.0, 90.0, 3) - 0.5)
            + 14.0 * (vnoise(x, 0.0, 23.0, 4) - 0.5);
        let t = fbm(x, y, 9);
        let base = if y < ridge {
            // 天空：上暗下亮 + 云
            let g = 0.25 + 0.35 * (y / ridge);
            [
                g * 0.7 * (0.8 + 0.4 * t),
                g * 0.85 * (0.8 + 0.4 * t),
                g * (0.8 + 0.4 * t),
            ]
        } else {
            let g = 0.06 + 0.22 * t;
            [g * 0.9, g * 1.1, g * 0.6]
        };
        let k = blocks.tint(x, y);
        [base[0] * k[0], base[1] * k[1], base[2] * k[2]]
    }
}

fn blocks() -> Blocks {
    Blocks::random(420, SW, SH, 42)
}

fn rel_err_vs_truth(
    img: &ImageF32,
    to_scene: impl Fn(f64, f64) -> (f64, f64),
    truth: &dyn Fn(f32, f32) -> [f32; 3],
) -> (f32, Vec<f32>) {
    let (w, h) = (img.width, img.height);
    let mut errs = Vec::new();
    let mut col_ratio = vec![0.0f32; w as usize];
    for x in 2..w - 2 {
        let (mut so, mut st) = (0.0f32, 0.0f32);
        for y in 2..h - 2 {
            let (sx, sy) = to_scene(x as f64, y as f64);
            // 真值用同样的 2×2 超采样
            let mut t = [0.0f32; 3];
            for (ox, oy) in [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)] {
                let v = truth(sx as f32 + ox, sy as f32 + oy);
                for c in 0..3 {
                    t[c] += 0.25 * v[c];
                }
            }
            let (o, tl) = (luma(img.pixel(x, y)), luma(t));
            errs.push((o - tl).abs() / tl);
            so += o;
            st += tl;
        }
        col_ratio[x as usize] = so / st;
    }
    (median(errs), col_ratio[2..w as usize - 2].to_vec())
}

fn max_step(r: &[f32]) -> f32 {
    r.windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0, f32::max)
}

/// 裁片：子图像素 (u, v) ← 场景 (x0 + u, y0 + v)，曝光 × gain。
fn crop_scene(
    scene: &(impl Fn(f32, f32) -> [f32; 3] + Sync),
    x0: f32,
    y0: f32,
    w: u32,
    h: u32,
    ev: f32,
) -> ImageF32 {
    let g = 2f32.powf(ev);
    let mut img = render(w, h, |u, v| scene(x0 + u, y0 + v));
    img.data.iter_mut().for_each(|v| *v *= g);
    img
}

#[test]
fn planar_three_way_with_exposure_steps() {
    let b = blocks();
    let scene = landscape(&b);
    // 子图宽 313，起点 0 / 204 / 407 → 相邻重叠 109 px（34.8%）；上下错位 +6 / 0 / −5；曝光 −0.4 / 0 / +0.4 EV
    let (w, h) = (313u32, 240u32);
    let xs = [20.0f32, 224.0, 427.0];
    let ys = [26.0f32, 20.0, 15.0];
    let evs = [-0.4f32, 0.0, 0.4];
    let frames: Vec<ImageF32> = (0..3)
        .map(|i| crop_scene(&scene, xs[i], ys[i], w, h, evs[i]))
        .collect();
    let t0 = std::time::Instant::now();
    let r = stitch(&frames, &PanoOptions::default()).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "输出 {}×{}（画布 {:?}，裁切 {:?}），{ms:.1} ms",
        r.image.width, r.image.height, r.canvas, r.crop
    );
    for (i, p) in r.placements.iter().enumerate() {
        println!(
            "  第 {} 张：增益 {:?}，匹配 {} / 内点 {}，旋转 {:.4}°",
            i + 1,
            p.gain,
            p.matches,
            p.inliers,
            p.rotation_deg()
        );
    }
    // 宽幅：x 覆盖 20..740 → 720 宽；上下黑边裁掉后高度 = 240 − 6 − 5 = 229
    assert!((718..=721).contains(&r.image.width), "宽 {}", r.image.width);
    assert!(
        (227..=230).contains(&r.image.height),
        "高 {}",
        r.image.height
    );
    // 增益：第 1 张暗 0.4 EV 应 ×1.3195，第 3 张 ×0.7579
    for c in 0..3 {
        assert!((r.placements[0].gain[c] / 2f32.powf(0.4) - 1.0).abs() < 0.01);
        assert!((r.placements[2].gain[c] / 2f32.powf(-0.4) - 1.0).abs() < 0.01);
    }
    assert!(r.placements[1].inliers >= 30 && r.placements[2].inliers >= 30);
    // 对照真值：输出像素经中间张的逆变换回到中间子图，再加中间子图在场景里的起点
    let m = r.placements[1].matrix;
    let to_scene = |x: f64, y: f64| {
        // 相似变换（此处近乎纯平移）求逆
        let (a, b, tx, c, d, ty) = (m[0], m[1], m[2], m[3], m[4], m[5]);
        let det = a * d - b * c;
        let (px, py) = (x - tx, y - ty);
        (
            (d * px - b * py) / det + xs[1] as f64,
            (-c * px + a * py) / det + ys[1] as f64,
        )
    };
    let (err, ratio) = rel_err_vs_truth(&r.image, to_scene, &scene);
    let step = max_step(&ratio);
    let dev = ratio.iter().map(|v| (v - 1.0).abs()).fold(0.0, f32::max);
    println!("相对误差中位数 {err:.4}；逐列亮度比最大跳变 {step:.5}，最大偏离 {dev:.4}");
    assert!(err < 0.01 && step < 0.004 && dev < 0.01);

    // 对照：不做增益补偿 + 硬接缝 → 接缝处出现 0.4 EV 断层
    let raw = stitch(
        &frames,
        &PanoOptions {
            gain_compensation: false,
            blend: BlendMode::Hard,
            ..Default::default()
        },
    )
    .unwrap();
    let m = raw.placements[1].matrix;
    let to_scene_raw = |x: f64, y: f64| (x - m[2] + xs[1] as f64, y - m[5] + ys[1] as f64);
    let (_, ratio_raw) = rel_err_vs_truth(&raw.image, to_scene_raw, &scene);
    let step_raw = max_step(&ratio_raw);
    println!("不补偿 + 硬接缝：逐列亮度比最大跳变 {step_raw:.4}");
    assert!(step_raw > 0.15);
}

#[test]
fn handheld_rotation_with_similarity_model() {
    let b = blocks();
    let scene = landscape(&b);
    let (w, h) = (313u32, 240u32);
    let xs = [20.0f32, 224.0, 427.0];
    let y0 = 20.0f32;
    let mut frames: Vec<ImageF32> = (0..2)
        .map(|i| crop_scene(&scene, xs[i], y0, w, h, 0.0))
        .collect();
    // 第 3 张绕自身中心转 2°
    let th = 2f32.to_radians();
    let (cx, cy) = ((w - 1) as f32 / 2.0, (h - 1) as f32 / 2.0);
    frames.push(render(w, h, |u, v| {
        let (du, dv) = (u - cx, v - cy);
        scene(
            xs[2] + cx + th.cos() * du - th.sin() * dv,
            y0 + cy + th.sin() * du + th.cos() * dv,
        )
    }));
    let r = stitch(&frames, &PanoOptions::default()).unwrap();
    let rot = r.placements[2].rotation_deg();
    println!(
        "估计旋转 {rot:.4}°，输出 {}×{}",
        r.image.width, r.image.height
    );
    assert!((rot - 2.0).abs() < 0.05);
    let m = r.placements[1].matrix;
    let (err, _) = rel_err_vs_truth(
        &r.image,
        |x, y| (x - m[2] + xs[1] as f64, y - m[5] + y0 as f64),
        &scene,
    );
    println!("相对误差中位数 {err:.4}");
    assert!(err < 0.015);
}

#[test]
fn cylindrical_projection_from_rotating_camera() {
    let b = blocks();
    let scene = landscape(&b);
    // 相机原地转动拍 3 张：像素焦距 300（约 28 mm 等效于 320×240），水平视角 56°
    let (w, h, f) = (320u32, 240u32, 300.0f32);
    let (cx, cy) = ((w - 1) as f32 / 2.0, (h - 1) as f32 / 2.0);
    let fov_px = 2.0 * f * (cx / f).atan();
    let yaw_step = 0.65 * fov_px / f;
    let yaw0 = (fov_px / 2.0 + 30.0) / f;
    let view = |yaw: f32| {
        render(w, h, |u, v| {
            let du = u - cx;
            let theta = yaw + (du / f).atan();
            let yc = f * (v - cy) / (du * du + f * f).sqrt();
            scene(f * theta, SH / 2.0 + yc)
        })
    };
    let frames: Vec<ImageF32> = (0..3).map(|i| view(yaw0 + i as f32 * yaw_step)).collect();
    let r = stitch(
        &frames,
        &PanoOptions {
            projection: Projection::Cylindrical { focal_px: Some(f) },
            model: MotionModel::Translation,
            ..Default::default()
        },
    )
    .unwrap();
    println!(
        "圆柱：输出 {}×{}，焦距 {:?}，内点 {} / {}",
        r.image.width, r.image.height, r.focal_px, r.placements[1].inliers, r.placements[2].inliers
    );
    // 投影坐标 X = f·atan(du/f) + ox，ox = f·atan(cx/f)；场景横坐标 = f·yaw + X − ox
    let ox = (f * (cx / f).atan()) as f64;
    // 圆柱坐标下相邻两张只差水平平移 f·Δyaw
    for i in 1..3 {
        let (a, b) = (r.placements[i - 1].matrix, r.placements[i].matrix);
        let (ddx, ddy) = (b[2] - a[2], b[5] - a[5]);
        println!(
            "第 {i}→{} 张平移 ({ddx:.3}, {ddy:.3})，真值 ({:.3}, 0)",
            i + 1,
            f * yaw_step
        );
        assert!((ddx - (f * yaw_step) as f64).abs() < 0.05 && ddy.abs() < 0.1);
    }
    let m = r.placements[1].matrix;
    let yaw1 = (yaw0 + yaw_step) as f64;
    let to_scene = |x: f64, y: f64| {
        let (px, py) = (x - m[2], y - m[5]);
        (f as f64 * yaw1 + px - ox, SH as f64 / 2.0 + py - cy as f64)
    };
    let (err, _) = rel_err_vs_truth(&r.image, to_scene, &scene);
    println!("相对误差中位数 {err:.4}（只剩双线性重采样与盒式超采样真值在锐边上的差异）");
    assert!(err < 0.015);
    assert!(r.image.width as f32 > 2.0 * fov_px);
    assert!((focal_px_from_35mm(28.0, 6000, 4000) - 4669.0).abs() < 5.0);
}

#[test]
fn not_enough_overlap_is_reported() {
    let b = blocks();
    let scene = landscape(&b);
    let a = crop_scene(&scene, 0.0, 20.0, 200, 200, 0.0);
    let c = crop_scene(&scene, 500.0, 20.0, 200, 200, 0.0);
    let e = stitch(&[a, c], &PanoOptions::default()).unwrap_err();
    println!("{e}");
}

/// 裁切后的四条边（含最外一圈像素）也必须是有效画面：没有黑边、没有被画布外零值拖暗的拖影。
#[test]
fn cropped_edges_are_fully_valid_without_smear() {
    let b = blocks();
    let scene = landscape(&b);
    let (w, h) = (313u32, 240u32);
    let xs = [20.0f32, 224.0, 427.0];
    // 上下错位更大：画布外缺口大，最容易在多频段融合里拖出暗边
    let ys = [34.0f32, 20.0, 6.0];
    let frames: Vec<ImageF32> = (0..3)
        .map(|i| crop_scene(&scene, xs[i], ys[i], w, h, 0.0))
        .collect();
    let r = stitch(&frames, &PanoOptions::default()).unwrap();
    let m = r.placements[1].matrix;
    let to_scene = |x: f64, y: f64| {
        let (a, b, tx, c, d, ty) = (m[0], m[1], m[2], m[3], m[4], m[5]);
        let det = a * d - b * c;
        let (px, py) = (x - tx, y - ty);
        (
            (d * px - b * py) / det + xs[1] as f64,
            (-c * px + a * py) / det + ys[1] as f64,
        )
    };
    let (iw, ih) = (r.image.width, r.image.height);
    println!("输出 {iw}×{ih}，裁切 {:?}", r.crop);
    // 上下最多只剩 240 − 14 − 14 = 212 行有效
    assert!((208..=213).contains(&ih), "高 {ih}");
    let mut errs = Vec::new();
    for y in 0..ih {
        for x in 0..iw {
            let edge = x < 3 || y < 3 || x + 3 >= iw || y + 3 >= ih;
            if !edge {
                continue;
            }
            let (sx, sy) = to_scene(x as f64, y as f64);
            let mut t = [0.0f32; 3];
            for (ox, oy) in [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)] {
                let v = scene(sx as f32 + ox, sy as f32 + oy);
                for c in 0..3 {
                    t[c] += 0.25 * v[c];
                }
            }
            let (o, tl) = (luma(r.image.pixel(x, y)), luma(t));
            errs.push((o - tl) / tl);
        }
    }
    let mean = errs.iter().sum::<f32>() / errs.len() as f32;
    let mut abs: Vec<f32> = errs.iter().map(|e| e.abs()).collect();
    abs.sort_by(f32::total_cmp);
    let p95 = abs[abs.len() * 95 / 100];
    println!(
        "边缘 3 px 带：平均偏差 {mean:+.4}，95% 分位 {p95:.4}，最差 {:.4}",
        abs[abs.len() - 1]
    );
    assert!(mean.abs() < 0.01, "边缘整体偏暗 / 偏亮 {mean}");
    assert!(p95 < 0.05);

    // 不裁切：有效区紧贴画布空白的那一圈也不能被空白（0）拖暗
    let full = stitch(
        &frames,
        &PanoOptions {
            crop: false,
            ..Default::default()
        },
    )
    .unwrap();
    let m = full.placements[1].matrix;
    let to_scene = |x: f64, y: f64| (x - m[2] + xs[1] as f64, y - m[5] + ys[1] as f64);
    let inside = |sx: f64, sy: f64, pad: f64| {
        (0..3).any(|i| {
            sx >= xs[i] as f64 + pad
                && sx <= (xs[i] + w as f32) as f64 - 1.0 - pad
                && sy >= ys[i] as f64 + pad
                && sy <= (ys[i] + h as f32) as f64 - 1.0 - pad
        })
    };
    let mut rim = Vec::new();
    for y in 0..full.image.height {
        for x in 0..full.image.width {
            let (sx, sy) = to_scene(x as f64, y as f64);
            // 有效区内 1 px 以上、但离空白不到 6 px 的一圈
            if inside(sx, sy, 1.0) && !inside(sx, sy, 6.0) {
                let tl = luma(scene(sx as f32, sy as f32));
                rim.push((luma(full.image.pixel(x, y)) - tl) / tl);
            }
        }
    }
    let rim_mean = rim.iter().sum::<f32>() / rim.len() as f32;
    let mut rim_abs: Vec<f32> = rim.iter().map(|e| e.abs()).collect();
    rim_abs.sort_by(f32::total_cmp);
    let rim_p95 = rim_abs[rim_abs.len() * 95 / 100];
    println!(
        "不裁切：有效区边缘一圈 {} px，平均偏差 {rim_mean:+.4}，95% 分位 {rim_p95:.4}",
        rim.len()
    );
    assert!(rim_mean.abs() < 0.01 && rim_p95 < 0.06);
}
