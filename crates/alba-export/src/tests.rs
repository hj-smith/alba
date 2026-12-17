use super::*;
use image::ImageDecoder;
use little_exif::exif_tag::ExifTag;
use serde_json::json;

fn view(p: &[u16]) -> RgbInput<'_> {
    RgbInput {
        width: 32,
        height: 16,
        encoding: Encoding::Display,
        samples: Samples::U16(p),
    }
}
fn pattern() -> Vec<u16> {
    (0..32 * 16 * 3).map(|i| (i * 43) as u16).collect()
}

#[test]
fn png_tiff_preserve_all_sixteen_bits() {
    let pixels = pattern();
    for format in [ExportFormat::Png, ExportFormat::Tiff16] {
        let opt = ExportOptions {
            format,
            ..Default::default()
        };
        let buf = encode(view(&pixels), &opt, &BuiltinEncoder).unwrap();
        let img = image::load_from_memory(&buf).unwrap();
        assert_eq!(img.color(), image::ColorType::Rgb16);
        assert_eq!(img.into_rgb16().into_raw(), pixels);
    }
}
#[test]
fn jpeg_quality_icc_and_exif_round_trip() {
    let mut meta = Metadata::new();
    meta.set_tag(ExifTag::Artist("Alba".into()));
    let icc = vec![42u8; 70000];
    let mut opts = ExportOptions {
        icc: Some(icc.clone()),
        exif_metadata: Some(meta),
        ..Default::default()
    };
    let pixels = pattern();
    let jpeg = encode(view(&pixels), &opts, &BuiltinEncoder).unwrap();
    let mut dec = image::codecs::jpeg::JpegDecoder::new(Cursor::new(&jpeg)).unwrap();
    assert_eq!(dec.icc_profile().unwrap().unwrap(), icc);
    let exif = exif::Reader::new()
        .read_from_container(&mut Cursor::new(&jpeg))
        .unwrap();
    let tag = exif
        .get_field(exif::Tag::Artist, exif::In::PRIMARY)
        .unwrap();
    assert_eq!(tag.display_value().to_string(), "\"Alba\"");
    opts.quality = 30;
    assert_ne!(jpeg, encode(view(&pixels), &opts, &BuiltinEncoder).unwrap());
}
#[test]
fn webp_is_vp8_or_vp8l_and_decodes() {
    let pixels = pattern();
    for format in [ExportFormat::WebpLossless, ExportFormat::WebpLossy] {
        let opt = ExportOptions {
            format,
            ..Default::default()
        };
        let buf = encode(view(&pixels), &opt, &BuiltinEncoder).unwrap();
        let img = image::load_from_memory(&buf).unwrap().into_rgb8();
        assert_eq!(img.dimensions(), (32, 16));
        if format == ExportFormat::WebpLossless {
            assert_eq!(&buf[12..16], b"VP8L");
            assert!(
                img.iter()
                    .zip(&pixels)
                    .all(|(&a, &b)| a as u32 == (b as u32 + 128) / 257)
            );
        } else {
            assert_eq!(&buf[12..16], b"VP8 ")
        }
    }
}
#[test]
fn linear_transfer_resize_and_sharpen() {
    let mut img = ImageF32::new(32, 16, ColorDomain::LinearRec2020);
    img.data.fill(0.18);
    let input = RgbInput::try_from(&img).unwrap();
    let mut opt = ExportOptions {
        long_edge_px: Some(16),
        ..Default::default()
    };
    let out = prepare(input, &opt).unwrap();
    assert_eq!((out.width, out.height), (16, 8));
    assert!(out.pixels.iter().all(|&x| x.abs_diff(30235) < 5));
    let pixels = pattern();
    let a = prepare(view(&pixels), &opt).unwrap();
    opt.sharpen = 0.5;
    assert_ne!(a.pixels, prepare(view(&pixels), &opt).unwrap().pixels);
}
#[test]
fn concurrent_numbering_never_clobbers() {
    let root = tempfile::tempdir().unwrap();
    let path = destination(
        root.path(),
        "{stem}-{seq}.{ext}",
        "照片",
        2,
        ExportFormat::Jpeg,
    );
    fs::write(&path, b"original").unwrap();
    let pixels = pattern();
    let publish = |policy| {
        export(
            &path,
            view(&pixels),
            &ExportOptions::default(),
            &BuiltinEncoder,
            policy,
        )
    };
    assert!(publish(Collision::Fail).is_err());
    let (a, b) = rayon::join(|| publish(Collision::Number), || publish(Collision::Number));
    assert_ne!(a.unwrap(), b.unwrap());
    assert_eq!(fs::read(&path).unwrap(), b"original");
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 3);
}
#[test]
fn resume_retries_failures_and_missing_outputs() {
    let root = tempfile::tempdir().unwrap();
    let q = BoundedExportQueue::new(4, 3, 2, Priority::Normal).unwrap();
    assert_eq!(q.slots(), 1);
    let path = root.path().join("batch.json");
    let execute = |i: usize, _: &serde_json::Value| {
        let p = root.path().join(i.to_string());
        fs::write(&p, b"ok").unwrap();
        Ok(p)
    };
    let first = q
        .run(
            &path,
            vec![json!("a"), json!("b"), json!("c")],
            |i, s| {
                if i == 1 {
                    Err(render("source missing"))
                } else {
                    execute(i, s)
                }
            },
            |_| {},
        )
        .unwrap();
    assert_eq!(first.completed(), 2);
    fs::remove_file(root.path().join("0")).unwrap();
    let second = q
        .run(
            &path,
            vec![],
            |i, s| {
                assert_ne!(i, 2);
                execute(i, s)
            },
            |_| {},
        )
        .unwrap();
    assert_eq!(second.completed(), 3);
    assert!(second.jobs.iter().all(|j| j.error.is_none()));
}

#[test]
fn paused_queue_cancels_without_starting_pending_jobs() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cancel.json");
    let q = BoundedExportQueue::new(1, 1, 1, Priority::Idle).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let execute = |i: usize, _: &serde_json::Value| {
        let p = dir.path().join(i.to_string());
        fs::write(&p, b"job").unwrap();
        Ok(p)
    };
    let snapshot = std::thread::scope(|scope| {
        let run = scope.spawn(|| {
            q.run(&path, vec![json!(1), json!(2)], execute, |e| {
                if let ExportProgress::Finished { completed: 1, .. } = e {
                    q.pause();
                    tx.send(()).unwrap();
                }
            })
        });
        rx.recv().unwrap();
        q.cancel();
        run.join().unwrap().unwrap()
    });
    assert_eq!(snapshot.completed(), 1);
    assert_eq!(
        q.run(&path, vec![], execute, |_| {}).unwrap().completed(),
        2
    );
}

fn camera() -> ExportExif {
    ExportExif {
        make: Some("NIKON CORPORATION".into()),
        model: Some("NIKON Z 7_2".into()),
        lens: Some("NIKKOR Z 24-70mm f/4 S".into()),
        iso: Some(400),
        exposure_time_s: Some(1.0 / 250.0),
        f_number: Some(5.6),
        focal_length_mm: Some(35.0),
        captured_at: Some("2026-12-16T08:30:05".into()),
        software: Some("Alba 晨曦".into()),
    }
}

fn read_back(bytes: &[u8]) -> exif::Exif {
    exif::Reader::new()
        .read_from_container(&mut Cursor::new(bytes))
        .unwrap()
}

fn field(e: &exif::Exif, tag: exif::Tag) -> String {
    e.get_field(tag, exif::In::PRIMARY)
        .unwrap_or_else(|| panic!("缺少 {tag}"))
        .display_value()
        .to_string()
}

#[test]
fn jpeg_and_tiff_carry_camera_exif() {
    let pixels = pattern();
    for format in [ExportFormat::Jpeg, ExportFormat::Tiff16] {
        let mut extra = Metadata::new();
        extra.set_tag(ExifTag::Artist("Alba".into()));
        let opt = ExportOptions {
            format,
            exif: Some(camera()),
            exif_metadata: Some(extra),
            ..Default::default()
        };
        let buf = encode(view(&pixels), &opt, &BuiltinEncoder).unwrap();
        // 图像本身完好
        let img = image::load_from_memory(&buf).unwrap();
        assert_eq!((img.width(), img.height()), (32, 16));
        if format == ExportFormat::Tiff16 {
            assert_eq!(img.into_rgb16().into_raw(), pixels);
        }
        let e = read_back(&buf);
        assert_eq!(field(&e, exif::Tag::Make), "\"NIKON CORPORATION\"");
        assert_eq!(field(&e, exif::Tag::Model), "\"NIKON Z 7_2\"");
        assert_eq!(
            field(&e, exif::Tag::LensModel),
            "\"NIKKOR Z 24-70mm f/4 S\""
        );
        assert_eq!(field(&e, exif::Tag::PhotographicSensitivity), "400");
        assert_eq!(field(&e, exif::Tag::ExposureTime), "1/250");
        assert_eq!(field(&e, exif::Tag::FNumber), "5.6");
        assert_eq!(field(&e, exif::Tag::FocalLength), "35");
        assert_eq!(
            field(&e, exif::Tag::DateTimeOriginal),
            "2026-12-16 08:30:05"
        );
        assert_eq!(field(&e, exif::Tag::Artist), "\"Alba\"");
        assert!(field(&e, exif::Tag::Software).contains("Alba"));
    }
}

#[test]
fn write_bytes_noclobber_never_overwrites_even_concurrently() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("成片.jpg");
    std::fs::write(&target, b"original").unwrap();
    let paths: Vec<PathBuf> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..8u8)
            .map(|i| {
                let t = target.clone();
                s.spawn(move || write_bytes_noclobber(&t, &[i; 1000]).unwrap())
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(std::fs::read(&target).unwrap(), b"original");
    let mut unique = paths.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), 8);
    for (i, p) in paths.iter().enumerate() {
        assert_ne!(p, &target);
        assert_eq!(std::fs::read(p).unwrap(), vec![i as u8; 1000]);
    }
    // 目录里只剩 9 个正式文件，没有遗留的临时文件
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 9);
}

#[test]
fn jpeg_restart_bands_match_single_stream_pixels() {
    let (w, h) = (113u32, 255u32);
    let data: Vec<u8> = (0..w * h * 3)
        .map(|i| ((i * 83 + i / 11) % 256) as u8)
        .collect();
    let opts = ExportOptions {
        quality: 91,
        ..Default::default()
    };
    let mut serial = Vec::new();
    JpegEncoder::new_with_quality(&mut serial, 91)
        .write_image(&data, w, h, ExtendedColorType::Rgb8)
        .unwrap();
    let parallel = encode_jpeg_rgb8(&data, w, h, &opts).unwrap();
    let decode = |bytes: &[u8]| image::load_from_memory(bytes).unwrap().into_rgb8();
    assert_eq!(decode(&serial).as_raw(), decode(&parallel).as_raw());
}
