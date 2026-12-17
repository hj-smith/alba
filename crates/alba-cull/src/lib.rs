//! Alba（晨曦）L3 纯 Rust 极速离线选片、连拍聚类与同场景组内一致性校准模块（0 显存）。
//!
//! 核心能力：
//! 1. 纯 Rust TIFF/IFD 范围读取抽取 Nikon NEF / DJI DNG 内嵌 JPEG 预览 + `zune-jpeg` 解码 + `kamadak-exif` 读元数据；
//! 2. 防大光圈虚化误判的焦点锐度评估（Top-3 显著网格或对焦点 25% 区域：修正拉普拉斯方差 + Tenengrad 梯度能量）与 R/G/B 分通道溢出/死黑诊断；
//! 3. 时间间隔 + 焦段 + 64-bit dHash 汉明距离连拍聚类与最佳锐度推荐帧；
//! 4. Evoto 式同场景组内一致性校准（中间调主体区对数亮度中位数 + 灰平衡质心，输出钳位 ±1.5 EV 的 `delta_ev` 与相对色温/色调微调）。

pub mod burst;
pub mod consistency;
pub mod metrics;
pub mod preview;

use std::path::{Path, PathBuf};

use alba_model::Result;
use rayon::prelude::*;

pub use burst::{
    BurstCluster, BurstClusterConfig, CullItem, cluster_bursts, compute_dhash_64, hamming_distance,
};
pub use consistency::{
    ConsistencyAdjustment, MidtoneSceneStats, SceneConsistencyConfig, apply_consistency_to_params,
    calibrate_scene_group, extract_midtone_stats,
};
pub use metrics::{
    FocusPoint, FrameQualityMetrics, build_cull_report, compute_channel_clipping,
    evaluate_frame_quality, evaluate_frame_quality_with_exif,
};
pub use preview::{
    ExifSummary, PreviewPreference, RgbFrame, decode_jpeg_to_rgb, extract_embedded_preview,
    parse_exif_datetime_s, read_exif_summary, resize_rgb,
};

/// 整批选片管线参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CullPipelineConfig {
    /// 内嵌预览挑选策略
    pub preview_preference: PreviewPreference,
    /// 锐度与直方图分析时的长边缩放上限（像素，默认 1024）
    pub analysis_max_long_edge: u32,
    /// 连拍分组参数
    pub burst: BurstClusterConfig,
}

impl Default for CullPipelineConfig {
    fn default() -> Self {
        Self {
            preview_preference: PreviewPreference::default(),
            analysis_max_long_edge: 1024,
            burst: BurstClusterConfig::default(),
        }
    }
}

/// 批量选片输出汇总。
#[derive(Debug, Clone)]
pub struct CullBatchResult {
    pub items: Vec<CullItem>,
    pub bursts: Vec<BurstCluster>,
}

/// 对单个 RAW 文件执行零 RAW 解码选片分析（原片严格只读）。
pub fn analyze_raw_file(path: &Path, config: &CullPipelineConfig) -> Result<CullItem> {
    let (embedded, exif, asset_id) = preview::analysis_input(path, config.preview_preference)?;
    let rgb = decode_jpeg_to_rgb(&embedded.jpeg, config.analysis_max_long_edge)?;
    let metrics = evaluate_frame_quality_with_exif(&rgb, None, &exif);
    let dhash = compute_dhash_64(&rgb);
    let mut report = build_cull_report(asset_id, &metrics);
    report.extra.insert(
        "luma_histogram".into(),
        serde_json::json!(burst::histogram(&rgb)),
    );
    let label = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().into_owned());

    Ok(CullItem {
        label,
        exif,
        dhash,
        report,
    })
}

/// 使用 `rayon` 多核并行对一批 RAW 文件完成极速离线选片与连拍分组。
pub fn cull_raw_batch(paths: &[PathBuf], config: &CullPipelineConfig) -> Result<CullBatchResult> {
    let mut items: Vec<CullItem> = paths
        .par_iter()
        .map(|p| analyze_raw_file(p, config))
        .collect::<Result<Vec<_>>>()?;

    let bursts = cluster_bursts(&mut items, &config.burst);
    Ok(CullBatchResult { items, bursts })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alba_model::{AssetId, CullPick, GlobalWhiteboxParams};

    /// 生成合成测试图：支持局部锐利棋盘纹理（模拟浅景深清晰主体）与平滑背景（模拟大光圈虚化）。
    fn make_synthetic_frame(
        w: u32,
        h: u32,
        sharp_center: bool,
        luma_scale: f32,
        rgb_gain: [f32; 3],
    ) -> RgbFrame {
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let in_subject = x >= w * 3 / 8 && x < w * 5 / 8 && y >= h * 3 / 8 && y < h * 5 / 8;
                let base = if in_subject && sharp_center {
                    if ((x / 2) + (y / 2)) % 2 == 0 {
                        200.0
                    } else {
                        50.0
                    }
                } else {
                    // 平滑低频梯度，模拟虚化背景或失焦画面
                    let gx = x as f32 / w as f32;
                    let gy = y as f32 / h as f32;
                    95.0 + 30.0 * (gx * std::f32::consts::PI).sin()
                        + 15.0 * (gy * std::f32::consts::PI).cos()
                };
                let i = ((y * w + x) * 3) as usize;
                for c in 0..3 {
                    let v = (base * luma_scale * rgb_gain[c]).clamp(0.0, 255.0) as u8;
                    rgb[i + c] = v;
                }
            }
        }
        RgbFrame {
            width: w,
            height: h,
            rgb,
        }
    }

    #[test]
    fn bokeh_subject_is_not_false_rejected_as_blurry() {
        let sharp_bokeh = make_synthetic_frame(320, 240, true, 1.0, [1.0, 1.0, 1.0]);
        let all_blurry = make_synthetic_frame(320, 240, false, 1.0, [1.0, 1.0, 1.0]);

        let m_bokeh = evaluate_frame_quality(&sharp_bokeh, None);
        let m_blur = evaluate_frame_quality(&all_blurry, None);

        assert!(
            m_bokeh.sharpness_focus > m_blur.sharpness_focus * 10.0,
            "浅景深清晰主体锐度 ({}) 应远高于全图虚焦 ({})",
            m_bokeh.sharpness_focus,
            m_blur.sharpness_focus
        );
        assert!(
            m_bokeh.sharpness_focus > m_bokeh.sharpness_global * 2.5,
            "焦点区锐度 ({}) 应显著高于全图平均 ({})",
            m_bokeh.sharpness_focus,
            m_bokeh.sharpness_global
        );

        let m_fp = evaluate_frame_quality(&sharp_bokeh, Some(FocusPoint { x: 0.5, y: 0.5 }));
        assert!(m_fp.sharpness_focus > m_blur.sharpness_focus * 10.0);
    }

    #[test]
    fn burst_clustering_groups_similar_frames_and_picks_sharpest() {
        let f_soft = make_synthetic_frame(160, 120, false, 1.0, [1.0, 1.0, 1.0]);
        let f_sharp = make_synthetic_frame(160, 120, true, 1.0, [1.0, 1.0, 1.0]);
        let mut f_diff = make_synthetic_frame(160, 120, true, 1.0, [1.0, 1.0, 1.0]);
        // 翻转亮度梯度构造不同构图
        for px in &mut f_diff.rgb {
            *px = 255 - *px;
        }

        let mk_item = |name: &str, t: f64, focal: f32, frame: &RgbFrame| {
            let m = evaluate_frame_quality(frame, None);
            CullItem {
                label: name.into(),
                exif: ExifSummary {
                    capture_time_s: Some(t),
                    focal_length_mm: Some(focal),
                    orientation: 1,
                    ..ExifSummary::default()
                },
                dhash: compute_dhash_64(frame),
                report: build_cull_report(AssetId::new(name), &m),
            }
        };

        let mut items = vec![
            mk_item("A1", 100.0, 50.0, &f_soft),
            mk_item("A2", 100.5, 50.0, &f_sharp),
            mk_item("A3", 101.2, 50.0, &f_soft),
            mk_item("B1", 120.0, 85.0, &f_diff),
            mk_item("late", 7300., 50., &f_soft),
        ];

        let bursts = cluster_bursts(&mut items, &BurstClusterConfig::default());
        assert_eq!(bursts.len(), 1);
        assert_eq!(bursts[0].member_indices, vec![0, 1, 2]);
        assert_eq!(bursts[0].best_index, 1);
        assert_eq!(items[1].report.pick, CullPick::Pick);
        assert_eq!(items[0].report.burst_group.as_deref(), Some("burst_001"));
        assert_eq!(items[3].report.burst_group, None);
    }

    #[test]
    fn scene_consistency_recovers_relative_ev_and_clamps_to_1_5() {
        // 锚点：中性灰；第 1 张暗 0.8 EV；第 2 张暗 3.0 EV（应被钳位至 +1.5 EV）；第 3 张偏冷
        let anchor = make_synthetic_frame(160, 120, false, 1.0, [1.0, 1.0, 1.0]);
        let dark_08 = make_synthetic_frame(160, 120, false, 0.72, [1.0, 1.0, 1.0]);
        let dark_extreme = make_synthetic_frame(160, 120, false, 0.25, [1.0, 1.0, 1.0]);
        let cool = make_synthetic_frame(160, 120, false, 1.0, [0.85, 1.0, 1.15]);

        let frames = [&anchor, &dark_08, &dark_extreme, &cool];
        let adjs = calibrate_scene_group(&frames, 0, &SceneConsistencyConfig::default()).unwrap();
        assert_eq!(adjs.len(), 4);
        assert!(adjs[0].is_anchor);
        assert_eq!(adjs[0].delta_ev, 0.0);
        // sRGB 0.72^2.4 ≈ 0.455 -> log2 ≈ -1.13 EV -> 补偿约 +1.0..+1.3 EV
        assert!(
            adjs[1].delta_ev > 0.7 && adjs[1].delta_ev <= 1.5,
            "期望正向曝光补偿，实际 {}",
            adjs[1].delta_ev
        );
        assert!(
            (adjs[2].delta_ev - 1.5).abs() < 1e-5,
            "极端暗帧应钳位至 +1.5 EV，实际 {}",
            adjs[2].delta_ev
        );
        assert!(
            adjs[3].delta_temperature_k > 100.0,
            "偏冷图应给出正向暖色温补偿，实际 {}",
            adjs[3].delta_temperature_k
        );

        let mut params = GlobalWhiteboxParams::default();
        apply_consistency_to_params(&mut params, &adjs[1]);
        assert!((params.exposure_ev - adjs[1].delta_ev).abs() < 1e-6);
    }

    #[test]
    fn benchmark_real_26_raws_readonly() {
        let Ok(raw_dir) = std::env::var("ALBA_BENCH_RAW_DIR") else {
            return;
        };
        let dir = PathBuf::from(raw_dir);
        if !dir.exists() {
            return;
        }
        let mut raws: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "nef" | "dng"))
            })
            .collect();
        raws.sort();
        raws.truncate(26);
        assert_eq!(raws.len(), 26, "应找到至少 26 张真实 NEF/DNG 原片");

        let cfg = CullPipelineConfig::default();
        let t0 = std::time::Instant::now();
        let batch = cull_raw_batch(&raws, &cfg).expect("26 张真实 RAW 选片应全部成功");
        let elapsed = t0.elapsed();

        assert_eq!(batch.items.len(), 26);
        let avg_ms = elapsed.as_secs_f64() * 1000.0 / 26.0;
        let exif_with_time = batch
            .items
            .iter()
            .filter(|i| i.exif.capture_time_s.is_some())
            .count();
        let exif_with_focal = batch
            .items
            .iter()
            .filter(|i| i.exif.focal_length_mm.is_some())
            .count();

        // 抽检内嵌预览实际尺寸分布，并实测前 6 张真 RAW 同场景组内一致性校准耗时
        let mut min_long = u32::MAX;
        let mut max_long = 0u32;
        let mut sample_frames = Vec::new();
        for (idx, p) in raws.iter().enumerate() {
            let emb = extract_embedded_preview(p, cfg.preview_preference).unwrap();
            let long_edge = emb.width.max(emb.height);
            min_long = min_long.min(long_edge);
            max_long = max_long.max(long_edge);
            if idx < 6 {
                sample_frames.push(decode_jpeg_to_rgb(&emb.jpeg, 1024).unwrap());
            }
        }
        let frame_refs: Vec<&RgbFrame> = sample_frames.iter().collect();
        let t_cons = std::time::Instant::now();
        let adjs =
            calibrate_scene_group(&frame_refs, 0, &SceneConsistencyConfig::default()).unwrap();
        let cons_ms = t_cons.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(adjs.len(), 6);
        assert!(adjs.iter().all(|a| a.delta_ev.abs() <= 1.5 + 1e-5));

        eprintln!(
            "[BENCH alba-cull] 26 张真 RAW（NEF/DNG 只读）：总耗时 {:.1} ms，均张 {:.2} ms，预览长边范围 {}..{} px，EXIF 时间 {}/26、焦段 {}/26，连拍簇 {} 个；6 张真图组内一致性校准 {:.2} ms",
            elapsed.as_secs_f64() * 1000.0,
            avg_ms,
            min_long,
            max_long,
            exif_with_time,
            exif_with_focal,
            batch.bursts.len(),
            cons_ms,
        );
        assert!(
            min_long >= 640,
            "所有 26 张真实 RAW 都应抽到长边 ≥ 640 px 的有效内嵌预览，实际最小 {min_long} px"
        );
        for item in &batch.items {
            assert!(item.report.sharpness_focus.is_finite() && item.report.sharpness_focus >= 0.0);
            assert!(item.report.score >= 0.0 && item.report.score <= 1.0);
        }
    }

    #[test]
    fn aperture_and_obstruction() {
        let mut image = make_synthetic_frame(320, 240, true, 1., [1.; 3]);
        let check = |im: &RgbFrame, f| {
            evaluate_frame_quality_with_exif(
                im,
                None,
                &ExifSummary {
                    f_number: f,
                    ..Default::default()
                },
            )
        };
        for f in [None, Some(4.), Some(2.2)] {
            let m = check(&image, f);
            assert_eq!(m.notes.iter().any(|s| s.contains("大光圈")), f == Some(2.2));
        }
        for row in image.rgb.as_chunks_mut::<960>().0 {
            row[..48 * 3].fill(0);
        }
        let r = build_cull_report(AssetId::new("x"), &check(&image, Some(4.)));
        assert_eq!(r.pick, CullPick::Reject);
        assert!(r.notes.iter().any(|n| n.contains("遮挡")));
    }

    #[test]
    fn non_adjacent_duplicate_picks_score_over_sharpness() {
        let frame = make_synthetic_frame(160, 120, true, 1., [1.; 3]);
        let mut items: Vec<_> = [(0, 0.90, 800.), (u64::MAX, 0.99, 900.), (1023, 0.93, 600.)]
            .into_iter()
            .map(|(dhash, score, sharpness)| {
                let mut report =
                    build_cull_report(AssetId::new("test"), &evaluate_frame_quality(&frame, None));
                report.score = score;
                report.sharpness_focus = sharpness;
                CullItem {
                    label: String::new(),
                    exif: Default::default(),
                    dhash,
                    report,
                }
            })
            .collect();
        let clusters = cluster_bursts(&mut items, &Default::default());
        assert_eq!(clusters[0].member_indices, [0, 2]);
        assert_eq!(clusters[0].best_index, 2);
        assert_eq!(items[2].report.pick, CullPick::Pick);
    }
    #[test]
    fn audit_batch() {
        let Ok(path) = std::env::var("ALBA_CULL_AUDIT") else {
            return;
        };
        let mut files: Vec<_> = std::fs::read_dir(path)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| {
                p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("nef") || e.eq_ignore_ascii_case("dng"))
            })
            .collect();
        files.sort();
        let now = std::time::Instant::now();
        let batch = cull_raw_batch(&files, &Default::default()).unwrap();
        println!(
            "batch={} groups={} time={:?}",
            files.len(),
            batch.bursts.len(),
            now.elapsed()
        );
        for item in &batch.items {
            println!(
                "{} {:?} {:?} {:.3} {:?} {:?}",
                item.label,
                item.exif.f_number,
                item.report.burst_group,
                item.report.score,
                item.report.pick,
                item.report.notes
            );
        }
        for group in &batch.bursts {
            assert!(group.member_indices.iter().all(
                |&i| batch.items[i].report.score <= batch.items[group.best_index].report.score
            ));
        }
    }
}
