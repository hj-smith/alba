//! 用法：cargo run --release --example bench -- <2048×1365 的 RGB8 sRGB 裸数据>。
//! 无参数时使用内生纹理。每轮按正式顺序分段计时，再独立运行统一入口并逐位核对。
use alba_color::matrix;
use alba_postproc::*;
use glam::Vec3;
use std::{hint::black_box, time::Instant};
const W: u32 = 2048;
const H: u32 = 1365;

fn proxy() -> ImageF32 {
    let mut img = ImageF32::new(W, H, Default::default());
    if let Some(path) = std::env::args_os().nth(1) {
        let input = std::fs::read(path).expect("读取 RGB8 代理图");
        assert_eq!(input.len(), img.data.len());
        let to_working = matrix::srgb().inverse();
        let decode = |c: u8| {
            let x = c as f32 / 255.;
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        };
        for (dest, src) in img
            .data
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(input.as_chunks::<3>().0)
        {
            *dest = (to_working * Vec3::from(src.map(decode))).to_array();
        }
        println!("实拍 RGB8 sRGB → 线性 Rec.2020");
    } else {
        for y in 0..H {
            for x in 0..W {
                let v = x as f32 / W as f32;
                let t = y as f32 / H as f32;
                let n = 0.02 * ((x * 41 + y * 11) as f32).cos();
                img.set_pixel(
                    x,
                    y,
                    [0.1 + 0.5 * v + n, 0.12 + 0.6 * t + n, 0.8 - 0.6 * v * t + n],
                );
            }
        }
        println!("合成代理图");
    }
    img
}
fn params() -> PostProcParams {
    use MaskOp::*;
    use MaskSource::*;
    let shape = vec![
        (
            Add,
            LinearGradient {
                start: [0., 0.],
                end: [0., 0.75],
            },
        ),
        (
            Add,
            RadialGradient {
                center: [0.43, 0.54],
                rx: 0.3,
                ry: 0.2,
                angle_deg: 27.,
                feather: 0.6,
                invert: false,
            },
        ),
        (
            Subtract,
            BrushMask {
                strokes: vec![BrushStroke {
                    points: vec![[0.12, 0.33], [0.5, 0.1], [0.7, 0.42]],
                    radius_px: 67.,
                    hardness: 0.54,
                    flow: 0.7,
                    erase: false,
                }],
            },
        ),
        (
            Intersect,
            LuminanceRange {
                min_l: 0.1,
                max_l: 0.78,
                feather: 0.15,
            },
        ),
        (
            Subtract,
            ColorRange {
                hue_deg: 18.,
                chroma: 0.09,
                tolerance: 0.04,
                feather: 0.07,
            },
        ),
        (
            Add,
            RasterMask {
                width: 512,
                height: 342,
                data: (0..342 * 512)
                    .map(|i| if i / 512 < 146 { 220 } else { 0 })
                    .collect(),
                refine_radius_px: 8,
            },
        ),
    ];
    let spot = Spot {
        mode: SpotMode::Heal,
        target_xy: [0.33, 0.41],
        source_xy: None,
        radius_px: 24.,
        feather: 0.23,
        opacity: 1.,
    };
    PostProcParams {
        spots: vec![
            spot,
            Spot {
                mode: SpotMode::Clone,
                target_xy: [0.5, 0.63],
                source_xy: Some([0.52, 0.63]),
                ..spot
            },
        ],
        luminance_denoise: 32.,
        color_denoise: 63.,
        dehaze: 18.,
        clarity: 25.,
        texture: 17.,
        local_masks: vec![LocalMaskLayer {
            shapes: shape,
            invert: false,
            opacity: 0.68,
            adjust: LocalAdjustments {
                exposure_ev: 0.3,
                contrast: 10.,
                highlights: -17.,
                shadows: 14.,
                whites: 7.,
                blacks: -8.,
                temperature_shift: 5.,
                tint_shift: 2.,
                vibrance: 9.,
                saturation: 7.,
                clarity: 12.,
                dehaze: 7.,
                sharpness: 20.,
                denoise: 15.,
            },
        }],
        sharpening: Sharpening {
            amount: 55.,
            radius: 1.2,
            detail: 40.,
            masking: 65.,
        },
        geometry: GeometryParams {
            crop_rect: Some([0.05, 0.05, 0.9, 0.9]),
            straighten_deg: 7.,
            vertical_keystone: 12.,
            horizontal_keystone: -8.,
            auto_inscribe: true,
            ..Default::default()
        },
        vignette: Vignette {
            amount: -22.,
            midpoint: 57.,
            roundness: 23.,
            feather: 70.,
            highlight_protection: 60.,
        },
        grain: FilmGrain {
            amount: 16.,
            size: 41.,
            roughness: 55.,
        },
    }
}
// 可选第二参数保存快速目检用的 RGB8 sRGB，不计入计时。
fn preview(img: &ImageF32, path: std::ffi::OsString) {
    let mut bytes = Vec::with_capacity(img.data.len());
    let to_srgb = matrix::srgb();
    for &v in img.data.as_chunks::<3>().0 {
        for x in (to_srgb * Vec3::from(v)).to_array() {
            let encoded = if x <= 0.0031308 {
                12.92 * x
            } else {
                1.055 * x.powf(1. / 2.4) - 0.055
            };
            bytes.push((encoded * 255.).round() as u8);
        }
    }
    std::fs::write(path, bytes).expect("写出验收预览");
}

fn main() {
    let input = proxy();
    let p = params();
    let names = [
        "自动修复",
        "仿制",
        "明度和色度降噪",
        "去雾",
        "清晰度",
        "纹理",
        "六源蒙版及全部局部调整",
        "锐化",
        "几何",
        "暗角",
        "颗粒",
        "统一入口",
    ];
    println!("{}×{}，Rayon {} 线程", W, H, rayon::current_num_threads());
    let mut results = vec![Vec::new(); names.len()];
    for round in 0..6 {
        let mut img = input.clone();
        let mut times = Vec::new();
        let mut last = Instant::now();
        let mut split = || {
            let now = Instant::now();
            times.push(now.duration_since(last).as_secs_f64() * 1000.);
            last = now;
        };
        apply_spots(&mut img, &p.spots[..1]);
        split();
        apply_spots(&mut img, &p.spots[1..]);
        split();
        denoise(&mut img, p.luminance_denoise, p.color_denoise);
        split();
        dehaze(&mut img, p.dehaze);
        split();
        clarity(&mut img, p.clarity);
        split();
        texture(&mut img, p.texture);
        split();
        apply_local_masks(&mut img, &p.local_masks);
        split();
        sharpen(&mut img, &p.sharpening);
        split();
        img = apply_geometry(img, &p.geometry);
        split();
        vignette(&mut img, &p.vignette);
        split();
        film_grain(&mut img, &p.grain);
        split();
        let src = input.clone();
        let start = Instant::now();
        let out = black_box(apply_postproc(src, &p));
        times.push(start.elapsed().as_secs_f64() * 1000.);
        assert!(out == img && img.data.iter().all(|v| v.is_finite()));
        if round > 0 {
            for (samples, t) in results.iter_mut().zip(times) {
                samples.push(t);
            }
        } else {
            let (lo, hi) = out
                .data
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| {
                    (a.min(v), b.max(v))
                });
            println!("输出 {}×{}，值域 {lo:.6}…{hi:.6}", out.width, out.height);
            if let Some(path) = std::env::args_os().nth(2) {
                preview(&out, path);
            }
        }
    }
    for (name, samples) in names.iter().zip(&mut results) {
        print!("| {name} |");
        for s in samples.iter() {
            print!(" {s:.3} |");
        }
        samples.sort_by(f64::total_cmp);
        println!(" {:.3} |", samples[2]);
    }
}
