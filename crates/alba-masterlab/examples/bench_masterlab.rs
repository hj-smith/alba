//! 2048×1365 全流程实测：`cargo run --release --example bench_masterlab`

use std::time::Instant;

use alba_masterlab::{
    AnamorphicFlare, BokehKernel, CrossbreedWeights, DeepReverseGrade, DepthSource, FilmPreset,
    FrameStats, LookCrossbreeder, PhotoMeta, PrintCondition, ProofTarget, SeriesColorContinuity,
    SoftProofEngine, SpectralFilmLab, StoryAutoCurator, SyntheticApertureBokeh, UltraHdrConfig,
    decode_and_reconstruct_hdr, encode_ultra_hdr_jpeg, generate_six_look_variants, render_look,
    render_sdr_base,
};
use alba_model::{AlbaEditRecipe, ColorDomain, ImageF32};

const W: u32 = 2048;
const H: u32 = 1365;

fn scene(w: u32, h: u32) -> ImageF32 {
    let mut img = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    for y in 0..h {
        let fy = y as f32 / h as f32;
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let hue = (fx * 6.0 + fy * 2.0).rem_euclid(6.0);
            let base = 0.02 + 0.6 * fy * fy;
            let c = [
                (hue - 1.0).abs().min(1.0),
                (2.0 - (hue - 2.0).abs()).clamp(0.0, 1.0),
                (2.0 - (hue - 4.0).abs()).clamp(0.0, 1.0),
            ];
            let tex = 1.0 + 0.08 * ((x as f32 * 0.37).sin() * (y as f32 * 0.23).cos());
            let mut p = c.map(|v| base * (0.35 + 0.65 * v) * tex);
            let (dx, dy) = (fx - 0.72, fy - 0.25);
            if dx * dx + dy * dy < 0.004 {
                p = [12.0, 11.0, 9.5];
            }
            img.set_pixel(x, y, p);
        }
    }
    img
}

fn time<T>(label: &str, runs: usize, mut f: impl FnMut() -> T) -> T {
    let mut ms = Vec::new();
    let mut out = None;
    for _ in 0..runs {
        let t = Instant::now();
        out = Some(f());
        ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    ms.sort_by(f64::total_cmp);
    println!(
        "| {label} | {:.1} | {:.1} | {runs} |",
        ms[ms.len() / 2],
        ms[0]
    );
    out.expect("至少跑一次")
}

fn main() {
    println!(
        "Alba MasterLab 基准：{W}×{H}，Rayon 线程 {}",
        rayon::current_num_threads()
    );
    println!("| 项目 | 中位 ms | 最快 ms | 次数 |\n|---|---:|---:|---:|");
    let img = scene(W, H);
    let n = (W * H) as usize;
    let depth: Vec<f32> = (0..n)
        .map(|i| {
            let (x, y) = (
                (i as u32 % W) as f32 / W as f32,
                (i as u32 / W) as f32 / H as f32,
            );
            if (x - 0.4).abs() < 0.12 && (y - 0.6).abs() < 0.2 {
                0.0
            } else {
                0.3 + 0.7 * (1.0 - y)
            }
        })
        .collect();

    let mut portra = SpectralFilmLab::from_preset(FilmPreset::KodakPortra400Chem);
    let film = time("胶片显影 Portra 400（DIR+三层颗粒）", 3, || {
        portra.develop(&img).unwrap()
    });
    let cine = SpectralFilmLab::from_preset(FilmPreset::CineStill800TChem);
    time("胶片显影 CineStill 800T（含红晕）", 3, || {
        cine.develop(&img).unwrap()
    });
    portra.grain_enabled = false;

    for (name, kernel) in [
        ("焦外 圆形 r≤12", BokehKernel::Circular),
        ("焦外 7 叶片 r≤12", BokehKernel::Polygon { blades: 7 }),
        (
            "焦外 Petzval 旋焦 r≤12",
            BokehKernel::SwirlPetzval { swirl: 0.6 },
        ),
    ] {
        let b = SyntheticApertureBokeh {
            kernel,
            focus_depth: 0.0,
            focus_band: 0.02,
            blur_px_per_depth: 14.0,
            max_radius_px: 12.0,
            ..Default::default()
        };
        time(name, 3, || {
            b.render(&img, DepthSource::DepthMap(&depth)).unwrap()
        });
    }
    let flare = AnamorphicFlare::default();
    let flared = time("变形宽银幕拉丝炫光", 3, || {
        flare.apply(&img).unwrap()
    });
    assert!(flared.data.iter().all(|v| v.is_finite()));

    let rep = time(
        "逆向调色 成对反演（参考=Portra 成片）",
        3,
        || DeepReverseGrade::analyze(&film, Some(&img)).unwrap(),
    );
    println!("  ↳ {}", rep.summary);
    let solo = time("逆向调色 单图估计", 3, || {
        DeepReverseGrade::analyze(&film, None).unwrap()
    });
    println!("  ↳ {}", solo.summary);
    let vars = time("六流派变体派生", 5, || {
        generate_six_look_variants(&rep.recipe)
    });
    let parents: Vec<AlbaEditRecipe> = vars.iter().take(3).map(|v| v.recipe.clone()).collect();
    time("三亲本配方杂交", 5, || {
        LookCrossbreeder::default()
            .crossbreed(&parents, &CrossbreedWeights::default())
            .unwrap()
    });
    time("白盒外观全分辨率渲染", 3, || {
        render_look(&img, &rep.recipe).unwrap()
    });

    let thumbs: Vec<ImageF32> = (0..12)
        .map(|k| {
            let mut t = scene(256, 171);
            let g = 2f32.powf((k as f32 - 6.0) * 0.25);
            for p in t.data.chunks_mut(3) {
                p[0] *= g * (1.0 + 0.02 * k as f32);
                p[1] *= g;
                p[2] *= g * (1.0 - 0.015 * k as f32);
            }
            t
        })
        .collect();
    time("组图一致性 12 帧统计+修正+回写", 3, || {
        let stats: Vec<FrameStats> = thumbs
            .iter()
            .enumerate()
            .map(|(i, t)| FrameStats::from_image(format!("f{i}"), t).unwrap())
            .collect();
        let cor = SeriesColorContinuity::default().compute(&stats).unwrap();
        cor.iter()
            .zip(&thumbs)
            .map(|(c, t)| c.apply_linear(t).unwrap())
            .collect::<Vec<_>>()
    });
    let metas: Vec<PhotoMeta> = (0..2000)
        .map(|i| PhotoMeta {
            id: format!("p{i}"),
            timestamp_ms: i as i64 * 1500,
            sharpness: ((i * 37) % 100) as f32 / 100.0,
            burst_group: (i % 5 == 0).then(|| format!("g{}", i / 10)),
            oklab_hist: (0..9).map(|b| ((i * 7 + b * 13) % 17) as f32).collect(),
            edge_density: ((i * 53) % 100) as f32 / 100.0,
            ..Default::default()
        })
        .collect();
    time("叙事策展 2000 张选 12", 3, || {
        StoryAutoCurator::default().curate(&metas, 12).unwrap()
    });

    let sdr = render_sdr_base(&img).unwrap();
    let uhdr = time("Ultra HDR 编码（全分辨率增益图）", 3, || {
        encode_ultra_hdr_jpeg(&img, &sdr, &UltraHdrConfig::default()).unwrap()
    });
    let uhdr4 = time("Ultra HDR 编码（1/4 增益图）", 3, || {
        encode_ultra_hdr_jpeg(
            &img,
            &sdr,
            &UltraHdrConfig {
                gainmap_scale: 4,
                ..Default::default()
            },
        )
        .unwrap()
    });
    let rec = time("Ultra HDR 解码+重建（16× 余量）", 3, || {
        decode_and_reconstruct_hdr(&uhdr.jpeg, 16.0).unwrap()
    });
    println!(
        "  ↳ 文件 {:.2} MB（1/4 增益图 {:.2} MB），输入峰值 {:.2}，重建峰值 {:.2}",
        uhdr.jpeg.len() as f64 / 1e6,
        uhdr4.jpeg.len() as f64 / 1e6,
        uhdr.peak_hdr_luminance,
        rec.peak_hdr_luminance
    );
    let display = film.clone();
    for (name, t) in [
        ("软打样 sRGB", ProofTarget::Srgb),
        ("软打样 Display P3", ProofTarget::DisplayP3),
        (
            "软打样 印刷（纸白+黑点补偿）",
            ProofTarget::Print(PrintCondition::default()),
        ),
    ] {
        let r = time(name, 3, || {
            SoftProofEngine::new(t.clone()).proof(&display).unwrap()
        });
        println!("  ↳ 超色域 {:.2}%", r.out_of_gamut_ratio * 100.0);
    }
}
