mod common;

use alba_masterlab::{
    CrossbreedWeights, DeepReverseGrade, FilmPreset, LookCrossbreeder, SpectralFilmLab,
    generate_six_look_variants, render_look,
};
use alba_model::{AlbaEditRecipe, AssetId, GradeWheel, RecipeId};
use common::{chart, lum, mean_delta_e};

fn wheel(h: f32, c: f32) -> GradeWheel {
    GradeWheel {
        hue_deg: h,
        chroma: c,
        ..Default::default()
    }
}

fn styled_recipe() -> AlbaEditRecipe {
    let mut r = AlbaEditRecipe::new(AssetId::new("a"), RecipeId::new("truth"));
    let g = &mut r.global;
    g.exposure_ev = 0.4;
    g.contrast = 20.0;
    g.saturation = -20.0;
    g.hsl[1].hue_shift_deg = 8.0; // 橙
    g.hsl[3].chroma = -40.0; // 绿
    g.color_grading.shadows = wheel(200.0, 25.0);
    g.color_grading.highlights = wheel(60.0, 20.0);
    r
}

fn l_percentile(img: &alba_model::ImageF32, q: f32) -> f32 {
    let mut l: Vec<f32> = img
        .data
        .chunks(3)
        .map(|c| lum([c[0], c[1], c[2]]).max(0.0).cbrt())
        .collect();
    l.sort_by(f32::total_cmp);
    l[((l.len() - 1) as f32 * q) as usize]
}

#[test]
fn paired_reverse_reports_real_finish_residual() {
    let src = chart(360, 240);
    let truth = styled_recipe();
    let styled = render_look(&src, &truth).unwrap();
    let rep = DeepReverseGrade::analyze(&styled, Some(&src)).unwrap();
    println!("{}（渲染 {} 次）", rep.summary, rep.render_evals);
    assert!(rep.paired);
    let res = rep.residual_delta_e.unwrap();
    let ident = rep.identity_delta_e.unwrap();
    assert_eq!(rep.fit_delta_e, Some(res));
    assert!(res < 1.5, "回套误差 {res}（未调色 {ident}）");
    assert!(res < 0.25 * ident, "回套误差 {res} 未显著低于 {ident}");
    assert!(rep.residual_ciede2000.unwrap() < 2.5);
    // 独立复核：全分辨率用真实末段回套，误差与自报一致
    let again = render_look(&src, &rep.recipe).unwrap();
    let full = mean_delta_e(&again, &styled);
    assert!(full < res + 1.0, "全图回套 {full} 与自报 {res} 不符");
    let g = &rep.recipe.global;
    assert!((g.exposure_ev - 0.4).abs() < 0.35, "曝光 {}", g.exposure_ev);
    assert!(g.blacks <= 25.0 && g.blacks >= -60.0);
    assert!(g.tone_curve.luma.is_empty(), "不应再叠加线性域曲线");
    assert!(
        rep.tone.black_lift_pct < 3.0,
        "黑场 {}",
        rep.tone.black_lift_pct
    );
    let back = AlbaEditRecipe::from_json(&rep.recipe.to_json().unwrap()).unwrap();
    assert_eq!(back, rep.recipe);
}

#[test]
fn pure_exposure_is_recovered_as_ev() {
    let src = chart(240, 160);
    let mut truth = AlbaEditRecipe::default();
    truth.global.exposure_ev = 1.0;
    let styled = render_look(&src, &truth).unwrap();
    let rep = DeepReverseGrade::analyze(&styled, Some(&src)).unwrap();
    let g = &rep.recipe.global;
    assert!((g.exposure_ev - 1.0).abs() < 0.2, "EV {}", g.exposure_ev);
    assert!(rep.residual_delta_e.unwrap() < 0.8);
    assert!(g.blacks.abs() < 8.0 && g.saturation.abs() < 12.0, "{g:?}");
}

#[test]
fn reverse_grade_of_film_lab_image_reduces_error_substantially() {
    let src = chart(320, 200);
    for preset in [
        FilmPreset::KodakPortra400Chem,
        FilmPreset::FujiVelvia50Chem,
        FilmPreset::AlbaDawn200Chem,
    ] {
        let mut lab = SpectralFilmLab::from_preset(preset);
        lab.grain_enabled = false;
        let film = render_look(&lab.develop(&src).unwrap(), &AlbaEditRecipe::default()).unwrap();
        let rep = DeepReverseGrade::analyze(&film, Some(&src)).unwrap();
        let (fit, ident) = (rep.residual_delta_e.unwrap(), rep.identity_delta_e.unwrap());
        println!(
            "{preset:?}: 回套 ΔE {fit:.2}，未调色 {ident:.2}；{}",
            rep.summary
        );
        assert!(
            fit < 0.5 * ident,
            "{preset:?} 回套误差 {fit} 未显著低于 {ident}"
        );
        assert!(fit < 4.0, "{preset:?} 回套误差 {fit}");
    }
}

#[test]
fn unpaired_deep_black_reference_keeps_blacks_down() {
    let src = chart(300, 200);
    let mut truth = AlbaEditRecipe::default();
    truth.global.saturation = 15.0;
    truth.global.color_grading.shadows = wheel(200.0, 30.0);
    truth.global.color_grading.highlights = wheel(60.0, 25.0);
    let styled = render_look(&src, &truth).unwrap();
    let rep = DeepReverseGrade::analyze(&styled, None).unwrap();
    println!("{}", rep.summary);
    assert!(!rep.paired);
    assert!(rep.residual_delta_e.is_none() && rep.fit_delta_e.is_none());
    let g = &rep.recipe.global;
    assert!(g.blacks <= 3.0, "深黑场参考却抬黑 {}", g.blacks);
    // OkLab L 10% ≈ sRGB 码值 1%，肉眼仍是纯黑
    assert!(
        rep.tone.black_lift_pct < 10.0,
        "黑场 {}",
        rep.tone.black_lift_pct
    );
    let sh = &rep.color_grading.shadows;
    let d = ((sh.hue_deg - 200.0 + 180.0).rem_euclid(360.0) - 180.0).abs();
    assert!(d < 45.0 && sh.chroma > 5.0, "阴影色偏 {sh:?}");
    // 回套普通原片：不乳白、不暗沉
    let base = render_look(&src, &AlbaEditRecipe::default()).unwrap();
    let out = render_look(&src, &rep.recipe).unwrap();
    assert!(l_percentile(&out, 0.01) < l_percentile(&base, 0.01) + 0.05);
    assert!((l_percentile(&out, 0.5) - l_percentile(&base, 0.5)).abs() < 0.12);
}

#[test]
fn unpaired_matte_reference_reads_lifted_blacks_moderately() {
    let src = chart(300, 200);
    let mut truth = AlbaEditRecipe::default();
    truth.global.blacks = 25.0;
    truth.global.contrast = -15.0;
    let styled = render_look(&src, &truth).unwrap();
    let rep = DeepReverseGrade::analyze(&styled, None).unwrap();
    println!("{}", rep.summary);
    let base = render_look(&src, &AlbaEditRecipe::default()).unwrap();
    let out = render_look(&src, &rep.recipe).unwrap();
    let (b0, b1) = (l_percentile(&base, 0.01), l_percentile(&out, 0.01));
    assert!(b1 > b0 + 0.02, "哑光黑场未读出：{b0} → {b1}");
    assert!(b1 < 0.35, "黑场抬成乳白 {b1}");
}

#[test]
fn palette_follows_reference_colors() {
    let mut img = alba_model::ImageF32::new(200, 100, alba_model::ColorDomain::Srgb);
    for y in 0..100 {
        for x in 0..200 {
            let c = if x < 120 {
                [0.85, 0.2, 0.15]
            } else {
                [0.1, 0.3, 0.8]
            };
            img.set_pixel(x, y, c);
        }
    }
    let rep = DeepReverseGrade::analyze(&img, None).unwrap();
    println!("{:?} {:?}", rep.palette_hex, rep.palette_share);
    assert!(!rep.palette_hex.is_empty() && rep.palette_hex.len() <= 5);
    let rgb = |h: &str| {
        let v = u32::from_str_radix(&h[1..], 16).unwrap();
        [(v >> 16) & 255, (v >> 8) & 255, v & 255]
    };
    let first = rgb(&rep.palette_hex[0]);
    assert!(
        first[0] > 180 && first[2] < 80,
        "主色应为红 {:?}",
        rep.palette_hex
    );
    assert!(rep.palette_hex.iter().any(|h| {
        let c = rgb(h);
        c[2] > 150 && c[0] < 80
    }));
}

#[test]
fn crossbreed_weights_each_channel_independently() {
    let mut a = AlbaEditRecipe::new(AssetId::new("x"), RecipeId::new("A"));
    let mut b = AlbaEditRecipe::new(AssetId::new("x"), RecipeId::new("B"));
    a.global.exposure_ev = 1.0;
    b.global.exposure_ev = -1.0;
    a.global.hsl[2].hue_shift_deg = 12.0;
    b.global.hsl[2].hue_shift_deg = -20.0;
    a.global.color_grading.shadows = wheel(350.0, 40.0);
    b.global.color_grading.shadows = wheel(10.0, 40.0);
    a.global.clarity = 50.0;
    b.global.clarity = 0.0;
    a.global.temperature_k = Some(4000.0);
    b.global.temperature_k = Some(8000.0);
    a.global.tone_curve.luma = vec![[0.0, 0.1], [1.0, 1.0]];
    let w = CrossbreedWeights {
        tone_weights: vec![0.25, 0.75],
        color_weights: vec![0.5, 0.5],
        detail_weights: vec![1.0, 0.0],
        ..Default::default()
    };
    let c = LookCrossbreeder::default()
        .crossbreed(&[a.clone(), b.clone()], &w)
        .unwrap();
    assert!((c.global.exposure_ev + 0.5).abs() < 1e-6);
    assert!((c.global.hsl[2].hue_shift_deg + 4.0).abs() < 1e-5);
    let sh = &c.global.color_grading.shadows;
    assert!(
        sh.hue_deg.min(360.0 - sh.hue_deg) < 1e-3,
        "色轮色相应环形平均到 0°，得 {}",
        sh.hue_deg
    );
    assert!((sh.chroma - 40.0 * 10f32.to_radians().cos()).abs() < 0.01);
    assert!((c.global.clarity - 50.0).abs() < 1e-6);
    // 色温按 mired 平均：1e6/((250+125)/2) = 5333 K
    assert!((c.global.temperature_k.unwrap() - 5333.33).abs() < 1.0);
    // 曲线：A 的 0 点抬到 0.1，B 恒等，影调权重 0.25 → 0.025
    assert!((c.global.tone_curve.luma[0][1] - 0.025).abs() < 1e-4);
    assert_eq!(c.parent_recipe_id, Some(RecipeId::new("A")));
    assert!(
        LookCrossbreeder::default()
            .crossbreed(&[a.clone()], &w)
            .is_err()
    );
    assert!(
        LookCrossbreeder::default()
            .crossbreed(
                &[a.clone(), b.clone(), a.clone(), b.clone(), a],
                &CrossbreedWeights::default()
            )
            .is_err()
    );
}

#[test]
fn six_look_variants_are_distinct_branches() {
    let base = AlbaEditRecipe::new(AssetId::new("x"), RecipeId::new("base"));
    let vs = generate_six_look_variants(&base);
    assert_eq!(vs.len(), 6);
    let src = chart(160, 100);
    let renders: Vec<_> = vs
        .iter()
        .map(|v| render_look(&src, &v.recipe).unwrap())
        .collect();
    let mut min = f32::MAX;
    for i in 0..6 {
        assert_eq!(vs[i].recipe.parent_recipe_id, Some(RecipeId::new("base")));
        for j in i + 1..6 {
            let d = mean_delta_e(&renders[i], &renders[j]);
            min = min.min(d);
            assert!(d > 2.0, "{} 与 {} 过于相似：ΔE {d}", vs[i].name, vs[j].name);
        }
    }
    println!("六流派两两最小 ΔE_ok = {min:.2}");
    // 黑白变体真的去色
    let bw = &renders[5];
    for p in bw.data.chunks(3).step_by(37) {
        assert!((p[0] - p[1]).abs() < 2e-3 && (p[1] - p[2]).abs() < 2e-3);
    }
}
