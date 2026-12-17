//! 合成图：自动选点找得准、裁片逐像素无损、拼图压进字节上限、离线网页无外链。

use alba_review::*;
use image::Rgb;

/// 600×400：左上 120×120 纯白溢出块，右下 120×120 纯黑块，正中 120×120 棋盘纹理，其余平滑渐变 + 轻噪声。
fn scene() -> RgbImage {
    let mut seed = 12345u32;
    let mut noise = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 9) as i32 - 4
    };
    RgbImage::from_fn(600, 400, |x, y| {
        if x < 120 && y < 120 {
            Rgb([255, 255, 255])
        } else if x >= 480 && y >= 280 {
            Rgb([0, 0, 0])
        } else if (240..360).contains(&x) && (140..260).contains(&y) {
            if ((x / 4) + (y / 4)) % 2 == 0 {
                Rgb([230, 60, 40])
            } else {
                Rgb([20, 40, 200])
            }
        } else {
            let v = (60 + (x + y) * 100 / 1000) as i32 + noise();
            let v = v.clamp(0, 255) as u8;
            Rgb([v, v.saturating_add(10), v.saturating_add(20)])
        }
    })
}

#[test]
fn auto_crops_find_highlight_shadow_and_detail() {
    let img = scene();
    let picks = auto_crops(&img, 96);
    assert_eq!(picks.len(), 3);
    let hi = &picks[0];
    assert_eq!(hi.kind, "highlight");
    assert!(hi.crop.x < 120 && hi.crop.y < 120, "{hi:?}");
    assert!(hi.clipped_frac > 0.5);
    let sh = &picks[1];
    assert_eq!(sh.kind, "shadow");
    assert!(sh.crop.x >= 400 && sh.crop.y >= 200, "{sh:?}");
    let sub = &picks[2];
    assert_eq!(sub.kind, "subject");
    assert!(
        (200..360).contains(&sub.crop.x) && (100..260).contains(&sub.crop.y),
        "{sub:?}"
    );
}

#[test]
fn crop_sheet_is_pixel_exact() {
    let img = scene();
    for tile in [192u32, 256] {
        let picks = auto_crops(&img, tile);
        let mut boxes: Vec<(String, CropBox)> =
            picks.iter().map(|p| (p.label.clone(), p.crop)).collect();
        boxes.push((
            "MANUAL".into(),
            CropBox::square_at(590, 395, tile, 600, 400),
        ));
        let sheet = crop_sheet(&img, &boxes, tile).unwrap();
        assert_eq!(sheet.tiles.len(), 4);
        assert!(
            sheet
                .tiles
                .iter()
                .all(|t| t.crop.w == tile && t.crop.h == tile)
        );
        assert_eq!(
            verify_crop_sheet(&sheet.webp, &img, &sheet.tiles).unwrap(),
            0
        );
    }
}

#[test]
fn out_of_bounds_box_reports_reason() {
    let img = scene();
    let err = crop_sheet(
        &img,
        &[(
            "X".into(),
            CropBox {
                x: 550,
                y: 0,
                w: 192,
                h: 192,
            },
        )],
        192,
    )
    .unwrap_err();
    assert!(err.to_string().contains("超出原图"));
}

#[test]
fn sheet_layout_and_budget() {
    // 高噪声大图，逼质量下探
    let mut seed = 7u32;
    let noisy = RgbImage::from_fn(2400, 1600, |_, _| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        Rgb([(seed >> 24) as u8, (seed >> 16) as u8, (seed >> 8) as u8])
    });
    let img = scene();
    let tiles = [
        SheetTile {
            label: "A original".into(),
            image: &img,
        },
        SheetTile {
            label: "B noise".into(),
            image: &noisy,
        },
        SheetTile {
            label: "C 原图".into(),
            image: &img,
        },
        SheetTile {
            label: "D +0.5EV".into(),
            image: &noisy,
        },
    ];
    let spec = SheetSpec::default();
    let r = contact_sheet(&tiles, &spec).unwrap();
    assert_eq!((r.width_px, r.height_px), (1120, 810));
    assert!(
        r.cells
            .iter()
            .all(|c| c.width_px <= 552 && c.height_px <= 376)
    );
    assert!(
        r.bytes <= 145_000 && r.fits_budget,
        "{} 字节 @ q{} 尝试 {:?}",
        r.bytes,
        r.quality,
        r.attempts
    );
    assert_eq!(r.cells[2].label, "C 原图", "完整标签随元数据返回");
    let decoded = decode_image(&r.jpeg).unwrap();
    assert_eq!(decoded.dimensions(), (1120, 810));
    assert!(
        contact_sheet(
            &[
                tiles[0].clone_ref(),
                tiles[0].clone_ref(),
                tiles[0].clone_ref(),
                tiles[0].clone_ref(),
                tiles[0].clone_ref()
            ],
            &spec
        )
        .is_err()
    );
}

trait CloneRef<'a> {
    fn clone_ref(&self) -> SheetTile<'a>;
}
impl<'a> CloneRef<'a> for SheetTile<'a> {
    fn clone_ref(&self) -> SheetTile<'a> {
        SheetTile {
            label: self.label.clone(),
            image: self.image,
        }
    }
}

#[test]
fn offline_report_has_no_external_links() {
    let img = scene();
    let jpeg = encode_jpeg(&img, 80).unwrap();
    let panel = |l: &str| ReportPanel {
        label: l.into(),
        image: jpeg.clone(),
        mime: "image/jpeg".into(),
        diagnostics: Diagnostics {
            linear: None,
            output: Some(output_stats(&img)),
        },
        notes: "说明 <b>不应被当成标签</b>".into(),
    };
    let picks = auto_crops(&img, 96);
    let boxes: Vec<(String, CropBox)> = picks.iter().map(|p| (p.label.clone(), p.crop)).collect();
    let cs = crop_sheet(&img, &boxes, 96).unwrap();
    let html = four_way_report(
        "四方对照",
        "合成图",
        &[panel("A"), panel("B"), panel("C"), panel("D")],
        Some(&ReportCrops {
            title: "100% 裁片".into(),
            webp: cs.webp.clone(),
            tiles: cs.tiles.clone(),
        }),
    );
    assert!(!html.contains("http://") && !html.contains("https://") && !html.contains("<script"));
    assert_eq!(html.matches("data:image/jpeg;base64,").count(), 4);
    assert!(html.contains("data:image/webp;base64,"));
    assert!(html.contains("&lt;b&gt;"));
}
