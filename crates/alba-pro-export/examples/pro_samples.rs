//! 真实尺寸计时 + 输出交叉验证样张。
//!
//! `cargo run --release -p alba-pro-export --example pro_samples -- <输出目录> [bench]`
//!
//! - 样张（1500×1000）：HDR 合成结果 → EXR 32F / 16F、PSD16（sRGB / Display P3）、AVIF（sRGB 8 / P3 10 / PQ / HLG），
//!   另存 `*.u16le` / `*.f32le` 原始数组，供 Python + 第三方解码器逐像素比对；
//! - `bench`：1200 万像素 HDR 三张、5 帧堆栈、600 万像素三拼全景与各编码器计时。
use alba_merge::*;
use alba_model::{ColorDomain, ImageF32};
use alba_pro_export::*;
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;

fn hash(ix: i64, iy: i64, seed: u64) -> f32 {
    let mut z =
        (ix as u64).wrapping_mul(0x8DA6_B343) ^ (iy as u64).wrapping_mul(0xD816_3841) ^ seed;
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

fn vnoise(x: f32, y: f32, s: f32, seed: u64) -> f32 {
    let (fx, fy) = (x / s, y / s);
    let (ix, iy) = (fx.floor() as i64, fy.floor() as i64);
    let sm = |t: f32| t * t * (3.0 - 2.0 * t);
    let (tx, ty) = (sm(fx - fx.floor()), sm(fy - fy.floor()));
    let l = |a, b, t: f32| a * (1.0 - t) + b * t;
    l(
        l(hash(ix, iy, seed), hash(ix + 1, iy, seed), tx),
        l(hash(ix, iy + 1, seed), hash(ix + 1, iy + 1, seed), tx),
        ty,
    )
}

/// 场景辐亮度：左侧阴影、右上亮天空、太阳，纹理按图宽等比缩放。
fn scene(x: f32, y: f32, w: f32, h: f32) -> [f32; 3] {
    let k = w / 256.0;
    let t = 0.4 * vnoise(x, y, 40.0 * k, 7)
        + 0.3 * vnoise(x, y, 16.0 * k, 8)
        + 0.2 * vnoise(x, y, 7.0 * k, 9)
        + 0.1 * vnoise(x, y, 3.0 * k.max(1.0), 10);
    let mut v = 0.05 + 0.30 * t;
    if x < 0.35 * w {
        v *= 0.03;
    }
    if x > 0.62 * w && y < 0.42 * h {
        v *= 7.0;
    }
    if ((x - 0.82 * w).powi(2) + (y - 0.2 * h).powi(2)).sqrt() < 9.0 * k {
        v = 3.2;
    }
    [v * 1.05, v, v * 0.9]
}

fn render(w: u32, h: u32, f: impl Fn(f32, f32) -> [f32; 3] + Sync) -> ImageF32 {
    let mut img = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    img.data
        .par_chunks_mut(w as usize * 3)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..w as usize {
                row[x * 3..x * 3 + 3].copy_from_slice(&f(x as f32, y as f32));
            }
        });
    img
}

fn bracket(w: u32, h: u32) -> Vec<ImageF32> {
    let (fw, fh) = (w as f32, h as f32);
    [
        (-2.0f32, (7.0f32, -3.0f32)),
        (0.0, (0.0, 0.0)),
        (2.0, (-4.0, 7.0)),
    ]
    .iter()
    .enumerate()
    .map(|(i, &(ev, d))| {
        let g = 2f32.powf(ev);
        let mut f = render(w, h, |x, y| scene(x + d.0, y + d.1, fw, fh));
        f.data.par_iter_mut().enumerate().for_each(|(k, v)| {
            let n = hash(k as i64, i as i64, 99) - 0.5;
            *v = (*v * g + 0.002 * n).min(1.0);
        });
        f
    })
    .collect()
}

fn dump_f32(path: &Path, d: &[f32]) {
    std::fs::write(
        path,
        d.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
}
fn dump_u16(path: &Path, d: &[u16]) {
    std::fs::write(
        path,
        d.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
}

fn timed<T>(name: &str, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let r = f();
    println!("{name}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    r
}

fn main() {
    let out = std::path::PathBuf::from(
        std::env::args()
            .nth(1)
            .expect("用法：pro_samples <输出目录> [bench]"),
    );
    std::fs::create_dir_all(&out).unwrap();
    let bench = std::env::args().nth(2).as_deref() == Some("bench");

    // ---------------- 样张
    let (w, h) = (1500, 1000);
    let frames = bracket(w, h);
    let r = merge_hdr(&frames, &HdrOptions::default()).unwrap();
    println!(
        "样张 HDR：EV {:?}，平移 {:?}，动态范围 {:.2} 档",
        r.ev, r.shifts, r.dynamic_range_stops
    );
    let hdr = r.image;
    dump_f32(&out.join("hdr_1500x1000.f32le"), &hdr.data);
    write_exr(
        out.join("hdr_32f_zip.exr"),
        &hdr,
        &ExrOptions {
            precision: ExrPrecision::Float,
            ..Default::default()
        },
    )
    .unwrap();
    write_exr(
        out.join("hdr_16f_piz.exr"),
        &hdr,
        &ExrOptions {
            compression: ExrCompression::Piz,
            ..Default::default()
        },
    )
    .unwrap();
    write_exr(
        out.join("hdr_acescg_16f.exr"),
        &hdr,
        &ExrOptions {
            primaries: ExrPrimaries::AcesCg,
            ..Default::default()
        },
    )
    .unwrap();
    for (name, domain) in [("srgb", ColorDomain::Srgb), ("p3", ColorDomain::DisplayP3)] {
        let (q, _) = alba_color::icc::encode16(&hdr.data, domain.clone()).unwrap();
        dump_u16(&out.join(format!("expect_{name}_u16.u16le")), &q);
        write_psd(
            out.join(format!("hdr_{name}_16.psd")),
            &hdr,
            &PsdOptions {
                domain: domain.clone(),
                ..Default::default()
            },
        )
        .unwrap();
    }
    for (name, color, depth) in [
        ("srgb8", AvifColor::Srgb, AvifBitDepth::Eight),
        ("p3_10", AvifColor::DisplayP3, AvifBitDepth::Ten),
        (
            "pq10",
            AvifColor::Rec2020Pq { white_nits: 203.0 },
            AvifBitDepth::Ten,
        ),
        ("hlg10", AvifColor::Rec2020Hlg, AvifBitDepth::Ten),
    ] {
        let n = write_avif(
            out.join(format!("hdr_{name}.avif")),
            &hdr,
            &AvifOptions {
                color,
                depth,
                quality: 90.0,
                speed: 6,
                threads: None,
            },
        )
        .unwrap();
        println!("AVIF {name}: {n} 字节");
    }
    println!("样张已写到 {}", out.display());

    if !bench {
        return;
    }
    // ---------------- 计时（1200 万像素）
    let (w, h) = (4000, 3000);
    let frames = timed("生成 3 张 12 MP 包围", || bracket(w, h));
    let r = timed(
        "HDR 合成 3×12 MP（对齐+EV+去鬼影+融合）",
        || merge_hdr(&frames, &HdrOptions::default()).unwrap(),
    );
    println!("  EV {:?}，平移 {:?}", r.ev, r.shifts);
    let hdr = r.image;
    drop(frames);
    timed("EXR 16F ZIP 编码 12 MP", || {
        encode_exr(&hdr, &ExrOptions::default()).unwrap().len()
    });
    timed("EXR 32F PIZ 编码 12 MP", || {
        encode_exr(
            &hdr,
            &ExrOptions {
                precision: ExrPrecision::Float,
                compression: ExrCompression::Piz,
                ..Default::default()
            },
        )
        .unwrap()
        .len()
    });
    timed("PSD16 Display P3 编码 12 MP（Auto）", || {
        encode_psd(
            &hdr,
            &PsdOptions {
                domain: ColorDomain::DisplayP3,
                ..Default::default()
            },
        )
        .unwrap()
        .len()
    });
    let n = timed(
        "AVIF 10 位 PQ 编码 12 MP（质量 82，速度 6）",
        || {
            encode_avif(
                &hdr,
                &AvifOptions {
                    color: AvifColor::Rec2020Pq { white_nits: 203.0 },
                    ..Default::default()
                },
            )
            .unwrap()
            .len()
        },
    );
    println!("  {n} 字节");

    let base = hdr;
    let stack_frames: Vec<ImageF32> = [
        (4.0f32, 0.0f32),
        (-4.0, 2.0),
        (0.0, 0.0),
        (2.0, -4.0),
        (-3.0, -3.0),
    ]
    .iter()
    .enumerate()
    .map(|(i, &(dx, dy))| {
        let mut f = ImageF32::new(w, h, ColorDomain::LinearRec2020);
        f.data
            .par_chunks_mut(w as usize * 3)
            .enumerate()
            .for_each(|(y, row)| {
                for x in 0..w as usize {
                    let sx = (x as f32 + dx).clamp(0.0, (w - 1) as f32) as u32;
                    let sy = (y as f32 + dy).clamp(0.0, (h - 1) as f32) as u32;
                    let p = base.pixel(sx, sy);
                    for c in 0..3 {
                        row[x * 3 + c] = p[c].min(1.0)
                            + 0.03
                                * (hash((y * w as usize + x) as i64, (i * 3 + c) as i64, 5) - 0.5);
                    }
                }
            });
        f
    })
    .collect();
    let s = timed("堆栈 5×12 MP Sigma 剔除", || {
        stack(&stack_frames, &StackOptions::default()).unwrap()
    });
    println!("  平移 {:?}", s.shifts);
    timed("堆栈 5×12 MP 中值", || {
        stack(
            &stack_frames,
            &StackOptions {
                mode: StackMode::Median,
                ..Default::default()
            },
        )
        .unwrap()
    });
    drop(stack_frames);

    let (pw, ph) = (3000u32, 2000u32);
    let wide = render(7200, 2000, |x, y| {
        let t = 0.4 * vnoise(x, y, 120.0, 1)
            + 0.3 * vnoise(x, y, 40.0, 2)
            + 0.2 * vnoise(x, y, 12.0, 3)
            + 0.1 * vnoise(x, y, 4.0, 4);
        let v = 0.05 + 0.5 * t;
        [v * 0.9, v, v * 1.1]
    });
    let crops: Vec<ImageF32> = [0u32, 2100, 4200]
        .iter()
        .enumerate()
        .map(|(i, &x0)| {
            let g = 2f32.powf(0.4 * (i as f32 - 1.0));
            let mut c = crop(
                &wide,
                Rect {
                    x: x0,
                    y: 0,
                    width: pw,
                    height: ph,
                },
            );
            c.data.iter_mut().for_each(|v| *v *= g);
            c
        })
        .collect();
    let p = timed(
        "全景 3×6 MP 平面接片（特征+RANSAC+增益+多频段）",
        || stitch(&crops, &PanoOptions::default()).unwrap(),
    );
    println!(
        "  输出 {}×{}，内点 {:?}",
        p.image.width,
        p.image.height,
        p.placements.iter().map(|q| q.inliers).collect::<Vec<_>>()
    );
}
