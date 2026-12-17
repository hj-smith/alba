mod common;

use alba_masterlab::{
    AnamorphicFlare, BokehKernel, DepthSource, FilmPreset, LayerTone, SpectralFilmLab,
    SyntheticApertureBokeh,
};
use alba_model::{ColorDomain, ImageF32};
use common::lum;

#[test]
fn hd_curves_are_strictly_monotone_with_soft_toe_and_shoulder() {
    for preset in FilmPreset::ALL {
        let chem = preset.chemistry();
        for (li, c) in chem.layers.iter().enumerate() {
            let mut last = f32::NEG_INFINITY;
            for i in 0..=800 {
                let lh = -4.0 + i as f32 * 0.01;
                let d = c.density(lh);
                // 全程不降；斜率可被 f32 分辨处严格上升
                assert!(
                    d >= last,
                    "{preset:?} 层{li} 在 logH={lh} 下降：{d} < {last}"
                );
                if c.slope(lh) > 0.01 {
                    assert!(d > last, "{preset:?} 层{li} 在 logH={lh} 不严格单调");
                }
                last = d;
            }
            let toe = c.slope(-3.5);
            let mid = c.slope(-c.speed_log_h);
            let shoulder = c.slope(3.8);
            assert!(
                (mid - c.gamma).abs() / c.gamma < 0.12,
                "{preset:?} 中段斜率 {mid} vs γ {}",
                c.gamma
            );
            assert!(toe < 0.35 * c.gamma, "{preset:?} 趾部斜率 {toe} 未滚降");
            assert!(
                shoulder < 0.35 * c.gamma,
                "{preset:?} 肩部斜率 {shoulder} 未滚降"
            );
            assert!(c.density(-6.0) >= c.d_min - 0.02 && c.density(6.0) <= c.d_max + 1e-4);
        }
    }
}

#[test]
fn dir_inhibition_keeps_neutral_and_amplifies_color_separation() {
    let mut gains = Vec::new();
    for preset in [FilmPreset::KodakPortra400Chem, FilmPreset::FujiVelvia50Chem] {
        let mut on = SpectralFilmLab::from_preset(preset);
        let mut off = on.clone();
        off.dir_enabled = false;
        on.grain_enabled = false;
        let gray = [0.18; 3];
        let (a, b) = (on.layer_densities(gray), off.layer_densities(gray));
        for i in 0..3 {
            assert!(
                (a[i] - b[i]).abs() < 1e-5,
                "{preset:?} 中性灰被 DIR 改变：{a:?} vs {b:?}"
            );
        }
        let red = [0.5, 0.05, 0.02];
        let spread = |d: [f32; 3]| {
            d.iter().copied().fold(f32::MIN, f32::max) - d.iter().copied().fold(f32::MAX, f32::min)
        };
        let (s_on, s_off) = (
            spread(on.layer_densities(red)),
            spread(off.layer_densities(red)),
        );
        assert!(
            s_on > s_off * 1.03,
            "{preset:?} DIR 未放大层间密度差：开 {s_on:.4} / 关 {s_off:.4}"
        );
        gains.push(s_on / s_off);
    }
    // 抑制系数更大的 Velvia（0.18）放大得比 Portra（0.06）多
    assert!(
        gains[1] > gains[0] + 0.05,
        "层间放大 Portra {:.3} / Velvia {:.3}",
        gains[0],
        gains[1]
    );
}

#[test]
fn develop_maps_mid_gray_to_018_and_keeps_scene_linear_highlights() {
    let mut img = ImageF32::new(4, 2, ColorDomain::LinearRec2020);
    for x in 0..4 {
        img.set_pixel(x, 0, [0.18; 3]);
        img.set_pixel(x, 1, [8.0; 3]);
    }
    for preset in FilmPreset::ALL {
        let mut lab = SpectralFilmLab::from_preset(preset);
        lab.grain_enabled = false;
        lab.chemistry.halation.enabled = false;
        let out = lab.develop(&img).unwrap();
        let g = out.pixel(0, 0);
        for c in g {
            assert!((c - 0.18).abs() < 0.18 * 0.02, "{preset:?} 中灰 → {g:?}");
        }
        let hi = lum(out.pixel(0, 1));
        assert!(hi > 1.0, "{preset:?} 3 档高光被截断成 {hi}");
        assert!(hi < 8.0 * 4.0, "{preset:?} 肩部失控 {hi}");
    }
    // 黑白片输出严格中性
    let mut hp5 = SpectralFilmLab::from_preset(FilmPreset::IlfordHp5Chem);
    hp5.grain_enabled = true;
    let mut c = ImageF32::new(8, 8, ColorDomain::LinearRec2020);
    for y in 0..8 {
        for x in 0..8 {
            c.set_pixel(x, y, [0.6, 0.1 + x as f32 * 0.05, 0.05 * y as f32]);
        }
    }
    let o = hp5.develop(&c).unwrap();
    for p in o.data.chunks(3) {
        assert!((p[0] - p[1]).abs() < 1e-6 && (p[1] - p[2]).abs() < 1e-6);
    }
}

#[test]
fn grain_is_coarser_in_blue_layer_and_halation_is_red_orange() {
    // 颗粒：中灰平场上蓝层空间相关长度大于红层
    let n = 96u32;
    let mut flat = ImageF32::new(n, n, ColorDomain::LinearRec2020);
    flat.data.iter_mut().for_each(|v| *v = 0.18);
    let mut lab = SpectralFilmLab::from_preset(FilmPreset::CineStill800TChem);
    lab.chemistry.halation.enabled = false;
    let out = lab.develop(&flat).unwrap();
    let corr = |ch: usize| {
        let v: Vec<f32> = out.data.chunks(3).map(|p| p[ch].ln()).collect();
        let m = v.iter().sum::<f32>() / v.len() as f32;
        let (mut c0, mut c1) = (0.0f64, 0.0f64);
        for y in 0..n as usize {
            for x in 0..n as usize - 2 {
                let a = (v[y * n as usize + x] - m) as f64;
                c0 += a * a;
                c1 += a * (v[y * n as usize + x + 2] - m) as f64;
            }
        }
        c1 / c0
    };
    let (r, b) = (corr(0), corr(2));
    assert!(
        b > r + 0.05,
        "蓝层颗粒应更粗：2px 自相关 红 {r:.3} 蓝 {b:.3}"
    );
    // 光晕：亮点周围红通道增量远大于蓝通道
    let mut spot = ImageF32::new(61, 61, ColorDomain::LinearRec2020);
    spot.data.iter_mut().for_each(|v| *v = 0.01);
    spot.set_pixel(30, 30, [400.0; 3]);
    let mut with = SpectralFilmLab::from_preset(FilmPreset::CineStill800TChem);
    with.grain_enabled = false;
    let mut without = with.clone();
    without.chemistry.halation.enabled = false;
    let (a, b2) = (
        with.develop(&spot).unwrap(),
        without.develop(&spot).unwrap(),
    );
    let (pa, pb) = (a.pixel(30, 33), b2.pixel(30, 33));
    let (dr, db) = (pa[0] - pb[0], pa[2] - pb[2]);
    assert!(
        dr > 0.0 && dr > 3.0 * db.max(0.0),
        "光晕不是红橙：ΔR {dr} ΔB {db}"
    );
}

fn point_scene(n: u32, value: f32) -> ImageF32 {
    let mut img = ImageF32::new(n, n, ColorDomain::LinearRec2020);
    img.set_pixel(n / 2, n / 2, [value; 3]);
    img
}

#[test]
fn linear_bokeh_turns_point_into_energy_conserving_bright_disc() {
    let n = 41u32;
    let img = point_scene(n, 400.0);
    let depth = vec![1.0f32; (n * n) as usize];
    let mk = |kernel| SyntheticApertureBokeh {
        kernel,
        focus_depth: 0.0,
        focus_band: 0.0,
        blur_px_per_depth: 6.0,
        max_radius_px: 6.0,
        ..Default::default()
    };
    let circ = mk(BokehKernel::Circular)
        .render(&img, DepthSource::DepthMap(&depth))
        .unwrap();
    let total: f32 = circ.data.chunks(3).map(|p| p[0]).sum();
    assert!((total - 400.0).abs() / 400.0 < 0.01, "能量不守恒：{total}");
    // 抗锯齿圆盘覆盖面积 ≈ π r²
    let expect = 400.0 / (std::f32::consts::PI * 6.0 * 6.0);
    let c = n / 2;
    for (dx, dy) in [(0, 0), (3, 0), (0, -4), (3, 3)] {
        let v = circ.pixel((c as i32 + dx) as u32, (c as i32 + dy) as u32)[0];
        assert!(
            (v - expect).abs() / expect < 0.12,
            "盘内 ({dx},{dy}) = {v}, 期望 {expect}"
        );
        assert!(v > 1.0, "线性高光光斑应保持 >1.0，得 {v}");
    }
    assert_eq!(circ.pixel(c + 8, c)[0], 0.0);
    // 六叶片：顶点方向有光，边中点方向 5.8 px 处无光（圆形处有光）
    let hex = mk(BokehKernel::Polygon { blades: 6 })
        .render(&img, DepthSource::DepthMap(&depth))
        .unwrap();
    let hex_total: f32 = hex.data.chunks(3).map(|p| p[0]).sum();
    assert!((hex_total - 400.0).abs() / 400.0 < 0.01);
    assert!(hex.pixel(c + 6, c)[0] > 0.0);
    assert_eq!(hex.pixel(c + 5, c + 3)[0], 0.0);
    assert!(circ.pixel(c + 5, c + 3)[0] > 0.0);
    // 肥皂泡：边缘亮环
    let soap = mk(BokehKernel::SoapBubbleRing { rim: 0.7 })
        .render(&img, DepthSource::DepthMap(&depth))
        .unwrap();
    let (center, rim) = (soap.pixel(c, c)[0], soap.pixel(c + 5, c)[0]);
    assert!(rim > 2.0 * center, "肥皂泡边缘 {rim} 不比中心 {center} 亮");
    // 旋焦：远离中心的光斑沿切向拉长
    let big = 81u32;
    let mut off = ImageF32::new(big, big, ColorDomain::LinearRec2020);
    off.set_pixel(70, 40, [400.0; 3]);
    let d2 = vec![1.0f32; (big * big) as usize];
    let sw = SyntheticApertureBokeh {
        kernel: BokehKernel::SwirlPetzval { swirl: 1.5 },
        focus_band: 0.0,
        blur_px_per_depth: 6.0,
        max_radius_px: 6.0,
        ..Default::default()
    }
    .render(&off, DepthSource::DepthMap(&d2))
    .unwrap();
    let extent = |dx: i32, dy: i32| {
        (1..20)
            .take_while(|&k| sw.pixel((70 + dx * k) as u32, (40 + dy * k) as u32)[0] > 0.0)
            .count()
    };
    let (radial, tangential) = (extent(1, 0), extent(0, 1));
    assert!(
        tangential > radial + 2,
        "旋焦切向 {tangential} 应长于径向 {radial}"
    );
}

#[test]
fn subject_mask_keeps_subject_sharp_without_background_bleed() {
    let n = 48u32;
    let mut img = ImageF32::new(n, n, ColorDomain::LinearRec2020);
    let mut mask = vec![0.0f32; (n * n) as usize];
    for y in 0..n {
        for x in 0..n {
            let inside = (16..32).contains(&x) && (16..32).contains(&y);
            img.set_pixel(
                x,
                y,
                if inside {
                    [0.2, 0.3, 0.4]
                } else if (x / 4 + y / 4) % 2 == 0 {
                    [5.0; 3]
                } else {
                    [0.01; 3]
                },
            );
            if inside {
                mask[(y * n + x) as usize] = 1.0;
            }
        }
    }
    let out = SyntheticApertureBokeh {
        max_radius_px: 5.0,
        ..Default::default()
    }
    .render(&img, DepthSource::SubjectMask(&mask))
    .unwrap();
    for y in 16..32 {
        for x in 16..32 {
            assert_eq!(
                out.pixel(x, y),
                img.pixel(x, y),
                "主体 ({x},{y}) 被背景光污染"
            );
        }
    }
    // 背景被虚化：棋盘格方差显著下降
    let var = |im: &ImageF32| {
        let v: Vec<f32> = (0..n)
            .flat_map(|y| (0..8).map(move |x| (x, y)))
            .map(|(x, y)| im.pixel(x, y)[0])
            .collect();
        let m = v.iter().sum::<f32>() / v.len() as f32;
        v.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / v.len() as f32
    };
    assert!(var(&out) < 0.2 * var(&img));
}

#[test]
fn anamorphic_streak_conserves_energy_and_is_horizontal() {
    let (w, h) = (2001u32, 301u32);
    let mut img = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    img.set_pixel(1000, 150, [100.0; 3]);
    let flare = AnamorphicFlare {
        threshold: 1.0,
        streak_strength: 0.3,
        streak_length_rel: 0.05,
        glow_strength: 0.12,
        ..Default::default()
    };
    let out = flare.apply(&img).unwrap();
    let added: f64 = out
        .data
        .chunks(3)
        .zip(img.data.chunks(3))
        .map(|(o, i)| (lum([o[0], o[1], o[2]]) - lum([i[0], i[1], i[2]])) as f64)
        .sum();
    let expect = (0.3 + 0.12) * 99.0;
    assert!(
        (added as f32 - expect).abs() / expect < 0.02,
        "炫光能量 {added} vs {expect}"
    );
    // 只看拉丝：水平半高全宽 ≈ 2·L·ln2，垂直不超过 ±1 行
    let streak_only = AnamorphicFlare {
        glow_strength: 0.0,
        ..flare.clone()
    }
    .apply(&img)
    .unwrap();
    let d = |x: u32, y: u32| lum(streak_only.pixel(x, y)) - lum(img.pixel(x, y));
    let peak = d(1001, 150);
    let half = (1001..w).take_while(|&x| d(x, 150) >= peak / 2.0).count() as f32;
    let fwhm = 2.0 * half;
    let l = 0.05 * w as f32;
    let theory = 2.0 * l * std::f32::consts::LN_2;
    assert!(
        (fwhm - theory).abs() / theory < 0.08,
        "FWHM {fwhm} vs {theory}"
    );
    assert!(
        d(1000, 147).abs() < 1e-9 && d(1000, 153).abs() < 1e-9,
        "拉丝竖向外溢"
    );
    assert!(fwhm > 20.0 * 3.0);
    // 蓝青色温：增量 B > R
    let p = streak_only.pixel(1100, 150);
    assert!(p[2] > p[0] * 2.0);
    // 阈值以下逐位不变
    let mut dim = ImageF32::new(64, 8, ColorDomain::LinearRec2020);
    dim.data
        .iter_mut()
        .enumerate()
        .for_each(|(i, v)| *v = (i % 17) as f32 / 20.0);
    assert_eq!(flare.apply(&dim).unwrap(), dim);
}

#[test]
fn film_chemistry_serde_roundtrip_keeps_unknown_fields_and_blends() {
    let mut chem = FilmPreset::FujiVelvia50Chem.chemistry();
    chem.extra
        .insert("ai_note".into(), serde_json::json!("更冷的阴影"));
    let text = serde_json::to_string(&chem).unwrap();
    let back: alba_masterlab::FilmChemistry = serde_json::from_str(&text).unwrap();
    assert_eq!(back, chem);
    let partial: alba_masterlab::FilmChemistry =
        serde_json::from_str(r#"{"name":"新片","print_contrast":1.2}"#).unwrap();
    assert_eq!(partial.print_contrast, 1.2);
    let mid = FilmPreset::KodakPortra400Chem.chemistry().blend(&chem, 0.5);
    assert!((mid.print_contrast - (0.95 + 1.3) / 2.0).abs() < 1e-6);
}

fn develop_px(lab: &SpectralFilmLab, rgb: [f32; 3]) -> [f32; 3] {
    let mut img = ImageF32::new(1, 1, ColorDomain::LinearRec2020);
    img.set_pixel(0, 0, rgb);
    let mut l = lab.clone();
    l.grain_enabled = false;
    l.chemistry.halation.enabled = false;
    l.develop(&img).unwrap().pixel(0, 0)
}

fn chroma(p: [f32; 3]) -> f32 {
    let y = lum(p).max(1e-6);
    (p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2])) / y
}

#[test]
fn dir_strength_is_continuous_and_layer_tone_moves_only_its_channel() {
    let red = [0.30, 0.12, 0.08];
    let sep = |s: f32| {
        let mut lab = SpectralFilmLab::from_preset(FilmPreset::KodakPortra400Chem);
        lab.dir_matrix_strength = s;
        let p = develop_px(&lab, red);
        let g = develop_px(&lab, [0.18; 3]);
        assert!(
            (g[0] - 0.18).abs() < 0.004 && (g[2] - 0.18).abs() < 0.004,
            "中灰被 DIR 改了 {g:?}"
        );
        chroma(p)
    };
    let v: Vec<f32> = [0.0, 0.2, 0.5, 0.8, 1.0].iter().map(|&s| sep(s)).collect();
    println!("DIR 0/0.2/0.5/0.8/1.0 → 色度 {v:?}");
    assert!(
        v.windows(2).all(|w| w[1] > w[0]),
        "DIR 强度不连续单调：{v:?}"
    );
    assert!(v[3] - v[1] > 0.02);

    // 只把红层肩部放宽 2 倍：+3 EV 白的红通道变暗，绿蓝不动，中灰不动
    let base = SpectralFilmLab::from_preset(FilmPreset::KodakPortra400Chem);
    let mut soft = base.clone();
    soft.layer_tone[0] = LayerTone {
        shoulder: 2.0,
        ..LayerTone::default()
    };
    let hi = [0.18 * 8.0; 3];
    let (a, b) = (develop_px(&base, hi), develop_px(&soft, hi));
    println!("+3EV 白：原 {a:?} 红肩×2 {b:?}");
    assert!(b[0] < a[0] * 0.97, "红层肩部没起作用");
    assert!((b[1] - a[1]).abs() < 1e-4 && (b[2] - a[2]).abs() < 1e-4);
    let g = develop_px(&soft, [0.18; 3]);
    assert!((g[0] - 0.18).abs() < 0.004);
    // 蓝层趾部放长：−3 EV 暗部蓝通道抬起
    let mut toe = base.clone();
    toe.layer_tone[2].toe = 2.5;
    let lo = [0.18 / 8.0; 3];
    assert!(develop_px(&toe, lo)[2] > develop_px(&base, lo)[2] * 1.02);
}

#[test]
fn film_presets_have_their_own_character() {
    let patches = [
        [0.30, 0.10, 0.06],
        [0.08, 0.22, 0.07],
        [0.06, 0.10, 0.32],
        [0.28, 0.22, 0.05],
    ];
    let sat = |p: FilmPreset| {
        let lab = SpectralFilmLab::from_preset(p);
        patches
            .iter()
            .map(|&c| chroma(develop_px(&lab, c)))
            .sum::<f32>()
            / patches.len() as f32
    };
    let (portra, gold, velvia) = (
        sat(FilmPreset::KodakPortra400Chem),
        sat(FilmPreset::KodakGold200Chem),
        sat(FilmPreset::FujiVelvia50Chem),
    );
    println!("饱和度 Portra {portra:.3} Gold {gold:.3} Velvia {velvia:.3}");
    assert!(velvia > gold && gold > portra);
    // 高光色偏：Gold 暖、CineStill 暖琥珀放印
    let hi = [0.18 * 5.0; 3];
    let g = develop_px(
        &SpectralFilmLab::from_preset(FilmPreset::KodakGold200Chem),
        hi,
    );
    let c = develop_px(
        &SpectralFilmLab::from_preset(FilmPreset::CineStill800TChem),
        hi,
    );
    println!("+2.3EV 白：Gold {g:?} CineStill {c:?}");
    assert!(g[0] > g[2] * 1.05, "Gold 高光不暖 {g:?}");
    assert!(c[0] > c[2] * 1.05, "CineStill 高光不偏暖 {c:?}");
    // HP5 黑白
    let m = develop_px(
        &SpectralFilmLab::from_preset(FilmPreset::IlfordHp5Chem),
        [0.3, 0.1, 0.05],
    );
    assert!((m[0] - m[2]).abs() < 1e-6);
    assert_eq!(
        FilmPreset::from_name("Gold 200"),
        Some(FilmPreset::KodakGold200Chem)
    );
    assert_eq!(
        FilmPreset::from_name("cinestill-800t"),
        Some(FilmPreset::CineStill800TChem)
    );
}

/// 夜景 JPEG 解出的样子：暗背景 + 一盏削平到 1.0 的灯。
fn night_lamp(w: u32, h: u32, cx: u32, cy: u32, r: i32, bg: f32) -> ImageF32 {
    let mut img = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    img.data.iter_mut().for_each(|v| *v = bg);
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r * r {
                img.set_pixel((cx as i32 + dx) as u32, (cy as i32 + dy) as u32, [1.0; 3]);
            }
        }
    }
    img
}

#[test]
fn cinestill_halation_is_visible_red_orange_on_a_jpeg_night_scene() {
    let bg = 0.03;
    let img = night_lamp(800, 600, 400, 300, 6, bg);
    let mut with = SpectralFilmLab::from_preset(FilmPreset::CineStill800TChem);
    with.grain_enabled = false;
    let mut without = with.clone();
    without.chemistry.halation.enabled = false;
    let (a, b) = (with.develop(&img).unwrap(), without.develop(&img).unwrap());
    // 灯边外 10 px：红晕清楚可见，红橙色
    let (pa, pb) = (a.pixel(416, 300), b.pixel(416, 300));
    let (dr, dg, db) = (pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
    println!("灯外 10px：有晕 {pa:?} 无晕 {pb:?}");
    assert!(dr > pb[0] * 0.5, "红晕不明显：ΔR {dr} 背景 R {}", pb[0]);
    assert!(
        dr > 2.5 * dg.max(1e-6) && dr > 4.0 * db.max(1e-6),
        "不是红橙：{dr} {dg} {db}"
    );
    // 远处（灯外 80 px）基本不受影响
    let (fa, fb) = (a.pixel(486, 300), b.pixel(486, 300));
    assert!((fa[0] - fb[0]) < fb[0] * 0.15);
}

#[test]
fn anamorphic_streak_is_visible_from_a_clipped_jpeg_lamp() {
    let bg = 0.03;
    let (w, h) = (1200u32, 400u32);
    let img = night_lamp(w, h, 600, 200, 5, bg);
    let flare = AnamorphicFlare {
        threshold: 0.85,
        streak_strength: 0.35,
        streak_length_rel: 0.24,
        ..Default::default()
    };
    let out = flare.apply(&img).unwrap();
    let d = |x: u32, y: u32| lum(out.pixel(x, y)) - lum(img.pixel(x, y));
    let far = d(600 + w / 10, 200);
    println!(
        "灯右侧 10% 宽处拉丝增量 {far:.4}（背景 {bg}）; 上方 30px {:.5}",
        d(600, 170)
    );
    assert!(far > bg, "拉丝看不见：{far}");
    assert!(d(600 + w / 4, 200) > 0.3 * bg);
    assert!(d(600, 170) < 0.1 * far, "拉丝不是水平的");
    let p = out.pixel(600 + w / 10, 200);
    assert!(p[2] > p[0] * 1.5, "蓝青色温不对 {p:?}");
    // 不做削平还原时同一盏灯只有很淡的拉丝
    let raw = AnamorphicFlare {
        clip_recover: 1.0,
        ..flare.clone()
    }
    .apply(&img)
    .unwrap();
    let weak = lum(raw.pixel(600 + w / 10, 200)) - lum(img.pixel(600 + w / 10, 200));
    assert!(far > 10.0 * weak);
}

#[test]
fn focus_point_depth_and_dof_are_separate_controls() {
    // 深度从左 0 到右 1 线性递增，纹理是细竖条纹
    let (w, h) = (240u32, 40u32);
    let mut img = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    for y in 0..h {
        for x in 0..w {
            let v = if x % 2 == 0 { 0.4 } else { 0.05 };
            img.set_pixel(x, y, [v; 3]);
        }
    }
    let depth: Vec<f32> = (0..w * h)
        .map(|i| (i % w) as f32 / (w - 1) as f32)
        .collect();
    let contrast = |o: &ImageF32, x: u32| (o.pixel(x, 20)[0] - o.pixel(x + 1, 20)[0]).abs();
    let base = SyntheticApertureBokeh {
        focus_band: 0.04,
        blur_px_per_depth: 30.0,
        max_radius_px: 6.0,
        ..Default::default()
    };
    let at = |fx: f32, band: f32| {
        SyntheticApertureBokeh {
            focus_point_xy: Some([fx, 0.5]),
            focus_band: band,
            ..base.clone()
        }
        .render(&img, DepthSource::DepthMap(&depth))
        .unwrap()
    };
    let left = at(0.25, 0.04);
    let right = at(0.75, 0.04);
    println!(
        "对焦 25%：25% 处反差 {:.3} 75% 处 {:.3}；对焦 75%：{:.3} {:.3}",
        contrast(&left, 60),
        contrast(&left, 180),
        contrast(&right, 60),
        contrast(&right, 180)
    );
    assert!(contrast(&left, 60) > 0.3 && contrast(&left, 180) < 0.05);
    assert!(contrast(&right, 180) > 0.3 && contrast(&right, 60) < 0.05);
    assert!((base.resolved_focus_depth(&depth, w as usize, h as usize) - 0.0).abs() < 1e-6);
    // 景深加厚：对焦点外 0.15 深度处从虚变实
    let thick = at(0.25, 0.2);
    assert!(contrast(&left, 96) < 0.1 && contrast(&thick, 96) > 0.3);
    // 不给对焦点时 focus_depth 照旧生效
    let manual = SyntheticApertureBokeh {
        focus_depth: 0.75,
        ..base.clone()
    }
    .render(&img, DepthSource::DepthMap(&depth))
    .unwrap();
    assert!(contrast(&manual, 180) > 0.3);
}
