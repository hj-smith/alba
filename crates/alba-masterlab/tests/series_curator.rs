mod common;

use alba_masterlab::{
    FrameStats, PhotoMeta, SeriesColorContinuity, StoryAutoCurator, StoryRole,
    series_curator::huber_location,
};
use alba_model::{AlbaEditRecipe, ImageF32};
use common::{chart, lum};

/// 同一场景换机身/阴晴：曝光、白平衡、杂光底、反差各不相同。
fn shoot(base: &ImageF32, ev: f32, wb: [f32; 3], flare: f32, contrast: f32) -> ImageF32 {
    let mut out = base.clone();
    for p in out.data.chunks_mut(3) {
        let mut v = [p[0] * wb[0], p[1] * wb[1], p[2] * wb[2]].map(|c| c * 2f32.powf(ev));
        let y = lum(v);
        if y > 0.0 {
            let k = 0.18 * (y / 0.18).powf(contrast) / y;
            v = v.map(|c| c * k);
        }
        p.copy_from_slice(&v.map(|c| c + flare));
    }
    out
}

fn var(xs: &[f32]) -> f32 {
    let m = xs.iter().sum::<f32>() / xs.len() as f32;
    xs.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / xs.len() as f32
}

#[test]
fn continuity_alignment_cuts_cross_frame_variance() {
    let base = chart(192, 128);
    let setups = [
        (0.0, [1.0, 1.0, 1.0], 0.002, 1.0),
        (-1.3, [1.25, 1.0, 0.78], 0.010, 0.85),
        (0.9, [0.82, 1.0, 1.22], 0.001, 1.15),
        (-0.4, [1.10, 1.0, 0.90], 0.020, 0.92),
        (1.5, [0.95, 1.0, 1.08], 0.004, 1.10),
        (0.3, [1.18, 1.0, 0.85], 0.006, 0.95),
    ];
    let frames: Vec<ImageF32> = setups
        .iter()
        .map(|&(ev, wb, fl, c)| shoot(&base, ev, wb, fl, c))
        .collect();
    let stats: Vec<FrameStats> = frames
        .iter()
        .enumerate()
        .map(|(i, f)| FrameStats::from_image(format!("f{i}"), f).unwrap())
        .collect();
    let cor = SeriesColorContinuity::default().compute(&stats).unwrap();
    let fixed: Vec<FrameStats> = frames
        .iter()
        .zip(&cor)
        .map(|(f, c)| FrameStats::from_image(c.id.clone(), &c.apply_linear(f).unwrap()).unwrap())
        .collect();
    type Get = fn(&FrameStats) -> f32;
    let fields: [(&str, Get); 5] = [
        ("曝光", |s| s.log2_median),
        ("反差", |s| s.log2_iqr),
        ("R/G", |s| s.log_rg),
        ("B/G", |s| s.log_bg),
        ("黑位比", |s| s.flare_floor / 2f32.powf(s.log2_median)),
    ];
    for (name, f) in fields {
        let before = var(&stats.iter().map(f).collect::<Vec<_>>());
        let after = var(&fixed.iter().map(f).collect::<Vec<_>>());
        println!("{name}: 方差 {before:.6} → {after:.6}");
        assert!(
            after < 0.1 * before,
            "{name} 方差只从 {before} 降到 {after}"
        );
    }
    // 修正量与拍摄差异对得上：两帧的相对 EV
    let rel = cor[1].exposure_ev - cor[2].exposure_ev;
    assert!((rel - (0.9 + 1.3)).abs() < 0.35, "相对 EV {rel}");
    // 偏蓝那帧（f2）修正应调暖
    assert!(cor[2].temperature_shift_mired < 0.0 && cor[1].temperature_shift_mired > 0.0);
    let mut r = AlbaEditRecipe::default();
    cor[2].apply_to_recipe(&mut r, 5500.0);
    assert!(r.global.temperature_k.unwrap() > 5500.0);
    assert!((r.global.exposure_ev - cor[2].exposure_ev).abs() < 1e-6);
}

#[test]
fn huber_reference_ignores_outlier_frame() {
    let xs = [0.02, -0.05, 0.01, 0.04, -0.03, 3.0];
    let loc = huber_location(&xs, 1.345);
    assert!(loc.abs() < 0.06, "Huber 中心被离群帧拉偏：{loc}");
    let mean = xs.iter().sum::<f32>() / xs.len() as f32;
    assert!(mean > 0.45);
}

fn meta(
    id: &str,
    t_s: i64,
    sharp: f32,
    burst: Option<&str>,
    hist: [f32; 9],
    edge: f32,
) -> PhotoMeta {
    PhotoMeta {
        id: id.into(),
        timestamp_ms: t_s * 1000,
        sharpness: sharp,
        burst_group: burst.map(Into::into),
        oklab_hist: hist.to_vec(),
        edge_density: edge,
        ..Default::default()
    }
}

#[test]
fn story_curator_dedupes_bursts_and_orders_narrative() {
    let wide = [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
    let mut photos = vec![
        meta("vista", 10, 0.8, None, wide, 0.3),
        meta(
            "calm",
            900,
            0.7,
            None,
            [0.9, 0.0, 0.0, 0.0, 0.05, 0.05, 0.0, 0.0, 0.0],
            0.05,
        ),
        meta(
            "vivid",
            500,
            0.75,
            None,
            [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.45],
            0.35,
        ),
    ];
    // 三组连拍，每组 3 张，清晰度不同
    for (g, t0, hue) in [("b1", 100, 1usize), ("b2", 300, 3), ("b3", 700, 6)] {
        for k in 0..3 {
            let mut h = [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            h[hue] = 0.7;
            photos.push(meta(
                &format!("{g}-{k}"),
                t0 + k as i64,
                0.5 + 0.1 * k as f32,
                Some(g),
                h,
                0.7,
            ));
        }
    }
    // 无组标记但时间紧邻、颜色几乎相同的近重复
    photos.push(meta(
        "dupA",
        400,
        0.6,
        None,
        [0.4, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        0.6,
    ));
    photos.push(meta(
        "dupB",
        401,
        0.9,
        None,
        [0.41, 0.3, 0.29, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        0.6,
    ));
    // 一张糊片
    photos.push(meta(
        "blurry",
        600,
        0.05,
        None,
        [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        0.9,
    ));
    let story = StoryAutoCurator::default().curate(&photos, 6).unwrap();
    for p in &story.picks {
        println!("{} {:?} {} — {}", p.position, p.role, p.id, p.reason);
    }
    let ids: Vec<&str> = story.picks.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(ids.len(), 6);
    assert_eq!(story.picks[0].role, StoryRole::OpeningVista);
    assert_eq!(ids[0], "vista");
    assert_eq!(story.picks[5].role, StoryRole::QuietClosing);
    assert_eq!(ids[5], "calm");
    let climax: Vec<_> = story
        .picks
        .iter()
        .filter(|p| p.role == StoryRole::ColorClimax)
        .collect();
    assert_eq!(climax.len(), 1);
    assert_eq!(climax[0].id, "vivid");
    assert_eq!(climax[0].position, 4); // round(0.7 × 5)
    // 每组连拍最多一张，且留下的是最清晰的那张
    for g in ["b1", "b2", "b3"] {
        let n = ids.iter().filter(|id| id.starts_with(g)).count();
        assert!(n <= 1);
        if n == 1 {
            assert!(ids.contains(&format!("{g}-2").as_str()));
        }
    }
    assert!(!(ids.contains(&"dupA") && ids.contains(&"dupB")));
    assert!(!ids.contains(&"dupA"), "近重复应保留更清晰的 dupB");
    assert!(!ids.contains(&"blurry"));
    // 细节过渡按时间顺序
    let det: Vec<i64> = story
        .picks
        .iter()
        .filter(|p| p.role == StoryRole::DetailTransition)
        .map(|p| photos.iter().find(|m| m.id == p.id).unwrap().timestamp_ms)
        .collect();
    assert!(det.windows(2).all(|w| w[0] <= w[1]));
    assert_eq!(story.removed_duplicates.len(), 7);
}

/// 一组 40 张的旅行片：大景、细节、浓色、安静画面交错，带两组连拍。
fn trip(n: usize) -> Vec<PhotoMeta> {
    (0..n)
        .map(|i| {
            let mut h = [0.0f32; 9];
            let kind = i % 4;
            match kind {
                0 => h = [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                1 => {
                    h[0] = 0.5;
                    h[1 + i % 8] = 0.5;
                }
                2 => {
                    h[0] = 0.1;
                    h[1 + (i * 3) % 8] = 0.9;
                }
                _ => {
                    h[0] = 0.85;
                    h[1 + (i * 5) % 8] = 0.15;
                }
            }
            let edge = [0.3, 0.75, 0.4, 0.08][kind] + 0.01 * (i % 5) as f32;
            let burst = match i {
                5..=7 => Some("g1"),
                20..=22 => Some("g2"),
                _ => None,
            };
            PhotoMeta {
                id: format!("IMG_{i:04}"),
                // EXIF 时间：每张隔 37 s，带亚秒
                timestamp_ms: 1_700_000_000_000 + i as i64 * 37_000 + (i as i64 * 13) % 1000,
                sharpness: 0.4 + 0.5 * ((i * 7) % 10) as f32 / 10.0,
                burst_group: burst.map(Into::into),
                oklab_hist: h.to_vec(),
                edge_density: edge,
                ..Default::default()
            }
        })
        .collect()
}

#[test]
fn shuffled_copy_order_gives_same_story_and_roles_breathe() {
    let photos = trip(40);
    let cur = StoryAutoCurator::default();
    let a = cur.curate(&photos, 9).unwrap();
    // 打乱输入次序（模拟复制后修改时间/读取次序全乱）
    let mut shuffled = photos.clone();
    let mut state = 12345u64;
    for i in (1..shuffled.len()).rev() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        shuffled.swap(i, (state >> 33) as usize % (i + 1));
    }
    let b = cur.curate(&shuffled, 9).unwrap();
    let ids = |s: &alba_masterlab::CuratedStory| -> Vec<(String, StoryRole)> {
        s.picks.iter().map(|p| (p.id.clone(), p.role)).collect()
    };
    for p in &a.picks {
        println!("{} {:?} {} — {}", p.position, p.role, p.id, p.reason);
    }
    assert_eq!(ids(&a), ids(&b), "打乱输入次序后入选与顺序变了");
    assert_eq!(a.picks.len(), 9);
    // 不会连续 4 张以上都是细节过渡
    let roles: Vec<StoryRole> = a.picks.iter().map(|p| p.role).collect();
    let longest = roles
        .split(|r| *r != StoryRole::DetailTransition)
        .map(<[_]>::len)
        .max()
        .unwrap();
    assert!(longest <= 3, "连续细节 {longest} 张：{roles:?}");
    let kinds: std::collections::BTreeSet<_> = roles.iter().map(|r| format!("{r:?}")).collect();
    assert_eq!(kinds.len(), 4);
    // 每个连拍组最多一张
    for g in [5..=7, 20..=22] {
        let n = a
            .picks
            .iter()
            .filter(|p| g.clone().any(|i| p.id == format!("IMG_{i:04}")))
            .count();
        assert!(n <= 1);
    }
}

#[test]
fn missing_capture_time_falls_back_to_source_order() {
    // 没有 EXIF 时间（填 0）：按来源次序讲故事，开篇取前段、收尾取后段
    let mut photos = trip(12);
    for p in &mut photos {
        p.timestamp_ms = 0;
        p.burst_group = None;
    }
    let s = StoryAutoCurator::default().curate(&photos, 5).unwrap();
    let pos = |id: &str| photos.iter().position(|p| p.id == id).unwrap();
    let det: Vec<usize> = s
        .picks
        .iter()
        .filter(|p| p.role == StoryRole::DetailTransition)
        .map(|p| pos(&p.id))
        .collect();
    assert!(
        det.windows(2).all(|w| w[0] < w[1]),
        "细节没按来源次序：{det:?}"
    );
    // 时间未知时不按时间间隔合并连拍
    assert!(s.removed_duplicates.is_empty());
    // 把列表倒过来，收尾就从另一端选
    photos.reverse();
    let r = StoryAutoCurator::default().curate(&photos, 5).unwrap();
    assert_ne!(
        s.picks.iter().map(|p| &p.id).collect::<Vec<_>>(),
        r.picks.iter().map(|p| &p.id).collect::<Vec<_>>()
    );
}

#[test]
fn exif_capture_time_parses_subsec_and_offset() {
    use alba_masterlab::{parse_exif_capture_ms, read_capture_time_ms};
    let a = parse_exif_capture_ms("2024:05:01 12:00:00", Some("25"), None).unwrap();
    let b = parse_exif_capture_ms("2024:05:01 12:00:00", Some("7"), None).unwrap();
    assert_eq!(a % 1000, 250);
    assert_eq!(b % 1000, 700);
    assert_eq!(a, 1_714_564_800_250);
    let bj = parse_exif_capture_ms("2024:05:01 20:00:00", None, Some("+08:00")).unwrap();
    assert_eq!(bj, 1_714_564_800_000);
    assert!(parse_exif_capture_ms("0000:00:00 00:00:00", None, None).is_none());
    // 真文件：写入 EXIF 再只读头
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.jpg");
    let img = image::RgbImage::from_pixel(16, 16, image::Rgb([120, 130, 140]));
    img.save(&path).unwrap();
    let mut m = little_exif::metadata::Metadata::new();
    m.set_tag(little_exif::exif_tag::ExifTag::DateTimeOriginal(
        "2024:05:01 20:00:00".into(),
    ));
    m.set_tag(little_exif::exif_tag::ExifTag::SubSecTimeOriginal(
        "5".into(),
    ));
    m.set_tag(little_exif::exif_tag::ExifTag::OffsetTimeOriginal(
        "+08:00".into(),
    ));
    m.write_to_file(&path).unwrap();
    assert_eq!(read_capture_time_ms(&path), Some(1_714_564_800_500));
    assert_eq!(read_capture_time_ms(&dir.path().join("none.jpg")), None);
}
