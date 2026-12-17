use alba_color::matrix;
use alba_postproc::*;
use glam::Vec3;
fn gaussian(seed: &mut u32) -> f32 {
    let mut uniform = || {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed as f32 + 1.) / 4294967296.
    };
    (-2. * uniform().ln()).sqrt() * (uniform() * std::f32::consts::TAU).cos()
}
fn lab(img: &ImageF32, x: u32, y: u32) -> Vec3 {
    matrix::xyz_to_lab(matrix::xyz() * Vec3::from(img.pixel(x, y)))
}
fn image(mut f: impl FnMut(u32, u32) -> [f32; 3]) -> ImageF32 {
    let mut img = ImageF32::new(256, 128, Default::default());
    for y in 0..128 {
        for x in 0..256 {
            img.set_pixel(x, y, f(x, y));
        }
    }
    img
}
fn stats(img: &ImageF32) -> Vec3 {
    let mut sum = [0f64; 3];
    let mut square = [0f64; 3];
    let mut n = 0.;
    for y in 8..120 {
        for x in 145..240 {
            let v = lab(img, x, y);
            n += 1.;
            for i in 0..3 {
                sum[i] += v[i] as f64;
                square[i] += (v[i] as f64).powi(2);
            }
        }
    }
    Vec3::from_array(std::array::from_fn(|i| {
        (square[i] / n - (sum[i] / n).powi(2)) as f32
    }))
}
fn edge(img: &ImageF32) -> f32 {
    (0..128)
        .map(|y| lab(img, 128, y).x - lab(img, 127, y).x)
        .sum::<f32>()
        / 128.
}
#[test]
fn gaussian_chroma_and_luma() {
    let mut seed = 0x793174;
    let mut img = image(|x, _| {
        let k = if x < 128 { 0.03 } else { 0.78 };
        std::array::from_fn(|_| k + 0.062 * gaussian(&mut seed))
    });
    let before = stats(&img);
    let g = edge(&img);
    denoise(&mut img, 0., 100.);
    let after = stats(&img);
    let drop = 1. - (after.y + after.z) / (before.y + before.z);
    println!(
        "色度方差 {:.8} → {:.8} 降幅 {:.4}% 边缘比 {:.6}",
        before.y + before.z,
        after.y + after.z,
        100. * drop,
        edge(&img) / g
    );
    assert!(drop >= 0.7 && edge(&img) / g > 0.98);
    assert!((after.x / before.x - 1.).abs() < 0.001);
    denoise(&mut img, 100., 0.);
    let ratio = stats(&img).x / before.x;
    println!("L 方差比 {ratio:.6} 边缘比 {:.6}", edge(&img) / g);
    assert!(ratio < 0.4 && edge(&img) / g > 0.97);
}
#[test]
fn high_masking_protects_sky() {
    let mut seed = 707;
    let mut img =
        image(|x, _| [if x < 128 { 0.12 } else { 0.52 } + 0.007 * gaussian(&mut seed); 3]);
    let before = stats(&img).x.sqrt();
    let g = edge(&img);
    sharpen(
        &mut img,
        &Sharpening {
            amount: 85.,
            radius: 1.25,
            detail: 60.,
            masking: 90.,
        },
    );
    let sky = stats(&img).x.sqrt() / before;
    println!(
        "锐化 L 梯度 {g:.6} → {:.6} 增幅 {:.3}% 天空标准差比 {sky:.7}",
        edge(&img),
        100. * (edge(&img) / g - 1.)
    );
    assert!(edge(&img) / g >= 1.15 && sky < 1.02);
}
#[test]
fn haze_step_and_midtones() {
    let src = image(|x, _| [if x < 128 { 0.47 } else { 0.62 }; 3]);
    let mut out = src.clone();
    dehaze(&mut out, 60.);
    let low = out.pixel(0, 64)[0];
    let high = out.pixel(255, 64)[0];
    let gain = (high - low) / 0.15;
    let halo = (0..256)
        .map(|x| (out.pixel(x, 64)[0] - if x < 128 { low } else { high }).abs())
        .fold(0f32, f32::max);
    println!("去雾阶跃反差倍率 {gain:.5} 平台最大偏差 {halo:.6}");
    assert!(gain > 1.25 && halo < 0.01);
    let mut fog = src.clone();
    dehaze(&mut fog, -65.);
    assert!(edge(&fog) < edge(&src));
    let mut ridge = image(|x, _| [if x < 128 { 0.03 } else { 0.8 }; 3]);
    let old = ridge.clone();
    clarity(&mut ridge, 100.);
    let peak = ridge
        .data
        .iter()
        .zip(old.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    println!("清晰度山脊最大偏差 {peak:.6}");
    assert!(peak < 0.005);
    let mut mid = image(|x, _| [0.24 + 0.017 * (x as f32 * 0.6).sin(); 3]);
    let baseline = stats(&mid).x.sqrt();
    clarity(&mut mid, 70.);
    println!("中间调标准差倍率 {:.5}", stats(&mid).x.sqrt() / baseline);
    assert!(stats(&mid).x.sqrt() > baseline * 1.25);
}
#[test]
fn texture_respects_strong_edges() {
    let src = image(|x, y| {
        [if x < 128 { 0.06 } else { 0.55 } + if (x + y) % 2 == 0 { 0.012 } else { -0.012 }; 3]
    });
    let mut soft = src.clone();
    let mut crisp = src.clone();
    texture(&mut soft, -95.);
    texture(&mut crisp, 95.);
    assert!(stats(&soft).x < stats(&src).x * 0.4);
    assert!(stats(&crisp).x > stats(&src).x * 1.5);
    assert!((edge(&soft) / edge(&src) - 1.).abs() < 0.01);
}

#[test]
fn haze_multidepth() {
    let mut img = image(|x, _| {
        [if x < 96 {
            0.4
        } else if x < 192 {
            0.6
        } else {
            0.82
        }; 3]
    });
    dehaze(&mut img, 60.);
    let line = |x| img.pixel(x, 60)[0];
    let a = line(32);
    let b = line(144);
    let c = line(240);
    let halo = (0..256)
        .map(|x| {
            (line(x)
                - if x < 96 {
                    a
                } else if x < 192 {
                    b
                } else {
                    c
                })
            .abs()
        })
        .fold(0f32, f32::max);
    println!("三平台 {a:.5} {b:.5} {c:.5} 最大边缘偏差 {halo:.5}");
    assert!(b - a > 0.2 * 1.15 && c - b > 0.22 * 1.15 && halo < 0.01);
}

#[test]
fn low_denoise_preserves_fine_structure() {
    let mut img = image(|x, y| {
        let v = if (x / 2 + y / 2) % 2 == 0 { 0.20 } else { 0.23 };
        [v; 3]
    });
    let before = stats(&img).x.sqrt();
    denoise(&mut img, 20., 0.);
    assert!(stats(&img).x.sqrt() > before * 0.95);
}
