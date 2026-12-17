//! 真实 45.6 MP 照片只读验收（通过环境变量 `ALBA_REVIEW_PHOTO_DIR` 指定）：2×2 轻拼图 ≤ 145 KB、192/256 px 无损裁片逐像素校验、分通道诊断。
//! 未设置环境变量或样张不存在时跳过。产物写进系统临时目录，测完删除。

use std::path::PathBuf;
use std::time::Instant;

use alba_review::*;

const FILES: [(&str, &str); 4] = [
    ("DSC_0101_baseline.jpg", "BASELINE 基线"),
    ("DSC_0101_01_通透自然.jpg", "01 CLEAR 通透自然"),
    ("DSC_0101_02_暗调氛围.jpg", "02 MOODY 暗调氛围"),
    ("DSC_0101_03_清新明亮.jpg", "03 BRIGHT 清新明亮"),
];

#[test]
fn real_photos_sheet_crops_diagnostics() {
    let Ok(dir_str) = std::env::var("ALBA_REVIEW_PHOTO_DIR") else {
        eprintln!("未设置 ALBA_REVIEW_PHOTO_DIR，跳过真实样张测试");
        return;
    };
    let dir = PathBuf::from(&dir_str);
    if !dir.join(FILES[0].0).exists() {
        eprintln!("目录 {} 缺少样张，跳过真实样张测试", dir.display());
        return;
    }
    let t = Instant::now();
    let images: Vec<RgbImage> = FILES
        .iter()
        .map(|(f, _)| load_image(&dir.join(f)).unwrap())
        .collect();
    println!(
        "解码 4 张 {}×{}：{} ms",
        images[0].width(),
        images[0].height(),
        t.elapsed().as_millis()
    );

    let tiles: Vec<SheetTile> = images
        .iter()
        .zip(FILES)
        .map(|(img, (_, label))| SheetTile {
            label: label.into(),
            image: img,
        })
        .collect();
    let t = Instant::now();
    let sheet = contact_sheet(&tiles, &SheetSpec::default()).unwrap();
    println!(
        "2×2 轻拼图：{}×{}，{} 字节，质量 {}，尝试 {:?}，拼图耗时 {} ms（含 4 张 45.6 MP 缩放）",
        sheet.width_px,
        sheet.height_px,
        sheet.bytes,
        sheet.quality,
        sheet.attempts,
        t.elapsed().as_millis()
    );
    for c in &sheet.cells {
        println!(
            "  格 {} 「{}」 {}×{} @ ({}, {})",
            c.badge, c.label, c.width_px, c.height_px, c.x, c.y
        );
        assert!(c.width_px <= 552 && c.height_px <= 376);
    }
    assert!(sheet.bytes <= 145_000 && sheet.fits_budget);

    let tmp = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("alba_review_real_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(tmp.join("sheet.jpg"), &sheet.jpeg).unwrap();

    for tile in [192u32, 256] {
        let t = Instant::now();
        let picks = auto_crops(&images[0], tile);
        let pick_ms = t.elapsed().as_millis();
        let boxes: Vec<(String, CropBox)> =
            picks.iter().map(|p| (p.label.clone(), p.crop)).collect();
        let t = Instant::now();
        let cs = crop_sheet(&images[0], &boxes, tile).unwrap();
        let sheet_ms = t.elapsed().as_millis();
        let mismatched = verify_crop_sheet(&cs.webp, &images[0], &cs.tiles).unwrap();
        println!(
            "{tile} px 无损 WebP 裁片：{}×{}，{} 字节；自动选点 {} ms，拼片+编码 {} ms；逐像素不一致 {} 个",
            cs.width_px, cs.height_px, cs.bytes, pick_ms, sheet_ms, mismatched
        );
        for p in &picks {
            println!(
                "  {:9} box=({}, {}, {}×{}) 平均亮度 {:.1} 溢出 {:.2}% 梯度 {:.1}",
                p.kind,
                p.crop.x,
                p.crop.y,
                p.crop.w,
                p.crop.h,
                p.mean_luma,
                p.clipped_frac * 100.0,
                p.mean_gradient
            );
        }
        assert_eq!(mismatched, 0);
        std::fs::write(tmp.join(format!("crops_{tile}.webp")), &cs.webp).unwrap();
    }

    let mut panels = Vec::new();
    for (img, (_, label)) in images.iter().zip(FILES) {
        let t = Instant::now();
        let d = Diagnostics {
            linear: None,
            output: Some(output_stats(img)),
        };
        println!(
            "诊断「{label}」{} ms：{}",
            t.elapsed().as_millis(),
            d.summary_zh()
        );
        let (jpeg, _, _) = preview_jpeg(img, 1200, 82).unwrap();
        panels.push(ReportPanel {
            label: label.into(),
            image: jpeg,
            mime: "image/jpeg".into(),
            diagnostics: d,
            notes: String::new(),
        });
    }
    let picks = auto_crops(&images[0], 256);
    let boxes: Vec<(String, CropBox)> = picks.iter().map(|p| (p.label.clone(), p.crop)).collect();
    let cs = crop_sheet(&images[0], &boxes, 256).unwrap();
    let html = four_way_report(
        "DSC_0101 四版对照",
        "基线 / 通透自然 / 暗调氛围 / 清新明亮",
        &panels,
        Some(&ReportCrops {
            title: "基线 256 px 100% 裁片（自动选点）".into(),
            webp: cs.webp,
            tiles: cs.tiles,
        }),
    );
    write_report(&tmp.join("report.html"), &html).unwrap();
    let external = html.matches("http://").count()
        + html.matches("https://").count()
        + html.matches("<script").count();
    println!(
        "离线四方对照网页：{} 字节，外链/脚本 {} 处",
        html.len(),
        external
    );
    assert_eq!(external, 0);

    if std::env::var_os("ALBA_KEEP_REVIEW_OUTPUT").is_some() {
        println!("产物保留在 {}", tmp.display());
    } else {
        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
