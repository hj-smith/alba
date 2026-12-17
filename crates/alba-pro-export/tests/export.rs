//! 专业导出验收：PSD16 逐字节 / 逐像素回读、AVIF 容器与 AV1 码流结构、OpenEXR 高光零截断。
use alba_model::{ColorDomain, ImageF32};
use alba_pro_export::exr_export::{ACES_AP1, REC709, REC2020, rgb_to_rgb};
use alba_pro_export::psd::{PSD_MAX_DIM, build_psd, packbits_decode, packbits_encode};
use alba_pro_export::*;

/// 场景线性测试图：平滑渐变 + 纯色块（给 PackBits 压）+ 超白高光（3.5）+ 少量负值。
fn test_image(w: u32, h: u32) -> ImageF32 {
    let mut img = ImageF32::new(w, h, ColorDomain::LinearRec2020);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
            let mut p = [
                u * 0.9,
                v * 0.7,
                (1.0 - u) * 0.5 + 0.05 * ((x * 7 + y * 13) % 11) as f32 / 11.0,
            ];
            if x < w / 4 && y < h / 3 {
                p = [0.18, 0.18, 0.18];
            }
            if (x as i32 - (w as i32 * 3 / 4)).pow(2) + (y as i32 - h as i32 / 4).pow(2) < 64 {
                p = [3.5, 3.2, 2.9];
            }
            if x == w - 1 && y == h - 1 {
                p = [-0.02, 0.5, 1.75];
            }
            img.set_pixel(x, y, p);
        }
    }
    img
}

fn be16(b: &[u8], o: usize) -> u16 {
    u16::from_be_bytes([b[o], b[o + 1]])
}
fn be32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(b[o..o + 4].try_into().unwrap())
}

// ------------------------------------------------------------------ PSD

#[test]
fn packbits_roundtrip_and_edges() {
    let mut seed = 12345u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
        (seed >> 16) as u8
    };
    let mut cases: Vec<Vec<u8>> = vec![
        vec![],
        vec![7],
        vec![1, 1],
        vec![1, 2],
        vec![9; 128],
        vec![9; 129],
        vec![9; 300],
    ];
    cases.push((0..1000).map(|_| rnd()).collect());
    cases.push(
        (0..1000)
            .map(|i| if i % 50 < 30 { 5 } else { rnd() })
            .collect(),
    );
    cases.push((0..257).map(|i| (i % 2) as u8).collect());
    for c in &cases {
        let mut enc = Vec::new();
        packbits_encode(c, &mut enc);
        assert_eq!(
            &packbits_decode(&enc, c.len()).unwrap(),
            c,
            "len {}",
            c.len()
        );
    }
    // 规范示例（Apple TN1023）
    let src = [
        0xAA, 0xAA, 0xAA, 0x80, 0x00, 0x2A, 0xAA, 0xAA, 0xAA, 0xAA, 0x80, 0x00, 0x2A, 0x22, 0xAA,
        0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA,
    ];
    let packed = [
        0xFE, 0xAA, 0x02, 0x80, 0x00, 0x2A, 0xFD, 0xAA, 0x03, 0x80, 0x00, 0x2A, 0x22, 0xF7, 0xAA,
    ];
    assert_eq!(packbits_decode(&packed, src.len()).unwrap(), src);
    let mut enc = Vec::new();
    packbits_encode(&src, &mut enc);
    assert_eq!(enc, packed);
}

#[test]
fn psd16_header_icc_and_pixels_roundtrip_exactly() {
    let img = test_image(301, 199);
    for domain in [
        ColorDomain::Srgb,
        ColorDomain::DisplayP3,
        ColorDomain::AdobeRgb,
        ColorDomain::ProPhotoRgb,
    ] {
        let (expect, icc) = alba_color::icc::encode16(&img.data, domain.clone()).unwrap();
        for compression in [PsdCompression::Raw, PsdCompression::PackBits] {
            let opts = PsdOptions {
                domain: domain.clone(),
                depth: PsdDepth::Sixteen,
                compression,
                dpi: 300.0,
            };
            let b = encode_psd(&img, &opts).unwrap();
            // File Header 逐字节
            assert_eq!(&b[0..4], b"8BPS");
            assert_eq!(be16(&b, 4), 1);
            assert_eq!(&b[6..12], &[0; 6]);
            assert_eq!(be16(&b, 12), 3);
            assert_eq!(be32(&b, 14), 199);
            assert_eq!(be32(&b, 18), 301);
            assert_eq!(be16(&b, 22), 16);
            assert_eq!(be16(&b, 24), 3);
            assert_eq!(be32(&b, 26), 0, "Color Mode Data 长度");
            // 第一个资源块：8BIM 0x03ED，16 字节，300 DPI
            assert_eq!(&b[34..38], b"8BIM");
            assert_eq!(be16(&b, 38), 0x03ED);
            assert_eq!(be32(&b, 42), 16);
            assert_eq!(be32(&b, 46), 300 << 16);
            assert_eq!(be16(&b, 50), 1);
            // 第二个资源块：8BIM 0x040F = ICC，内容与 moxcms 生成的特性文件逐字节一致
            assert_eq!(&b[62..66], b"8BIM");
            assert_eq!(be16(&b, 66), 0x040F);
            let icc_len = be32(&b, 70) as usize;
            // ICC 头第 24–35 字节是生成时间（moxcms 写当前时间），其余逐字节一致
            let same_icc =
                |a: &[u8], b: &[u8]| a.len() == b.len() && a[..24] == b[..24] && a[36..] == b[36..];
            assert!(same_icc(&b[74..74 + icc_len], &icc));
            assert_eq!(&b[74 + 36..74 + 40], b"acsp", "ICC 头签名");
            assert_eq!(&b[74 + 16..74 + 20], b"RGB ", "ICC 数据色彩空间");

            let f = read_psd(&b).unwrap();
            assert_eq!(
                (
                    f.version,
                    f.channels,
                    f.width,
                    f.height,
                    f.depth,
                    f.color_mode
                ),
                (1, 3, 301, 199, 16, 3)
            );
            assert_eq!(f.icc.as_deref(), Some(&b[74..74 + icc_len]));
            assert_eq!(f.resolution, Some((300.0, 300.0)));
            assert_eq!(f.layer_mask_len, 0);
            assert_eq!(f.compression, compression as u16);
            assert_eq!(
                f.pixels, expect,
                "{domain:?} {compression:?} 像素必须逐个相等"
            );
            println!("{domain:?} {compression:?}：{} 字节", b.len());
        }
        // Auto 取两者中小的
        let raw = encode_psd(
            &img,
            &PsdOptions {
                domain: domain.clone(),
                compression: PsdCompression::Raw,
                ..Default::default()
            },
        )
        .unwrap();
        let rle = encode_psd(
            &img,
            &PsdOptions {
                domain: domain.clone(),
                compression: PsdCompression::PackBits,
                ..Default::default()
            },
        )
        .unwrap();
        let auto = encode_psd(
            &img,
            &PsdOptions {
                domain: domain.clone(),
                compression: PsdCompression::Auto,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(auto.len(), raw.len().min(rle.len()));
        assert_eq!(read_psd(&auto).unwrap().pixels, expect);
    }
    // 高光在 16 位 sRGB 里截到 65535，负值截到 0（显示编码的正常行为；需要保留请导出 EXR）
    let (q, _) = alba_color::icc::encode16(&img.data, ColorDomain::Srgb).unwrap();
    assert!(q.contains(&65535) && q.contains(&0));
}

#[test]
fn psd8_and_display_encoded_input_and_limits() {
    let img = test_image(64, 48);
    let b = encode_psd(
        &img,
        &PsdOptions {
            depth: PsdDepth::Eight,
            ..Default::default()
        },
    )
    .unwrap();
    let f = read_psd(&b).unwrap();
    assert_eq!(f.depth, 8);
    let (q16, _) = alba_color::icc::encode16(&img.data, ColorDomain::AdobeRgb).unwrap();
    for (a, b) in f.pixels.iter().zip(&q16) {
        assert_eq!(*a as u32, (*b as u32 * 255 + 32767) / 65535);
    }
    // 已经是 sRGB 编码的图直接量化
    let mut enc = ImageF32::new(2, 1, ColorDomain::Srgb);
    enc.data = vec![0.0, 0.5, 1.0, 0.25, 0.75, 1.0];
    let f = read_psd(
        &encode_psd(
            &enc,
            &PsdOptions {
                domain: ColorDomain::Srgb,
                ..Default::default()
            },
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(f.pixels, vec![0, 32768, 65535, 16384, 49151, 65535]);
    // 尺寸上限
    let too_wide = build_psd(
        PSD_MAX_DIM + 1,
        1,
        PsdDepth::Eight,
        &vec![0; (PSD_MAX_DIM as usize + 1) * 3],
        None,
        72.0,
        PsdCompression::Raw,
    );
    assert!(too_wide.is_err());
}

// ------------------------------------------------------------------ AVIF

#[test]
fn avif_container_and_av1_sequence_header() {
    let img = test_image(160, 120);
    // (方案, 位深, 期望 nclx, 期望 clli)
    let cases = [
        (AvifColor::Srgb, AvifBitDepth::Eight, (1, 13, 1), false),
        (AvifColor::Srgb, AvifBitDepth::Ten, (1, 13, 1), false),
        (AvifColor::DisplayP3, AvifBitDepth::Ten, (12, 13, 1), false),
        (
            AvifColor::Rec2020Pq { white_nits: 203.0 },
            AvifBitDepth::Ten,
            (9, 16, 9),
            true,
        ),
        (AvifColor::Rec2020Hlg, AvifBitDepth::Ten, (9, 18, 9), false),
    ];
    for (color, depth, nclx, clli) in cases {
        let t0 = std::time::Instant::now();
        let b = encode_avif(
            &img,
            &AvifOptions {
                color,
                depth,
                quality: 80.0,
                speed: 8,
                threads: None,
            },
        )
        .unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(&b[4..12], b"ftypavif", "文件以 ftyp/avif 开头");
        let s = inspect_avif(&b).unwrap();
        let bits = if depth == AvifBitDepth::Ten { 10 } else { 8 };
        println!("{color:?} {bits} 位：{} 字节，{ms:.0} ms，{s:?}", b.len());
        assert_eq!(s.major_brand, "avif");
        assert!(s.compatible_brands.iter().any(|c| c == "mif1"));
        assert_eq!(s.handler, "pict");
        assert_eq!((s.width, s.height), (160, 120));
        assert_eq!(s.pixi_depths, vec![bits; 3]);
        assert_eq!(s.nclx, Some((nclx.0, nclx.1, nclx.2, true)));
        assert_eq!(s.clli.is_some(), clli);
        // av1C 与序列头一致：4:4:4 → profile 1、不抽样
        assert_eq!(s.av1c, (1, bits == 10, false, false, false, false));
        let q = &s.seq;
        assert_eq!(q.profile, 1);
        assert!(q.still_picture);
        assert_eq!((q.max_width, q.max_height), (160, 120));
        assert_eq!(q.bit_depth, bits);
        assert!(!q.monochrome);
        assert_eq!(
            (q.color_primaries as u16, q.transfer as u16, q.matrix as u16),
            nclx
        );
        assert!(q.full_range);
        assert_eq!(q.subsampling, (false, false));
        assert!(s.obu_types.contains(&1) && s.obu_types.iter().any(|&t| t == 6 || t == 3));
        assert!(s.payload_len > 200);
    }
    // PQ 的 MaxCLL：3.5 × 203 尼特
    let b = encode_avif(
        &img,
        &AvifOptions {
            color: AvifColor::Rec2020Pq { white_nits: 203.0 },
            speed: 10,
            ..Default::default()
        },
    )
    .unwrap();
    let (cll, fall) = inspect_avif(&b).unwrap().clli.unwrap();
    assert_eq!(cll, (3.5f32 * 203.0).round() as u16);
    assert!(fall > 10 && fall < 203);
    assert!(
        encode_avif(
            &img,
            &AvifOptions {
                color: AvifColor::Rec2020Hlg,
                depth: AvifBitDepth::Eight,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn avif_quality_and_speed_change_the_stream() {
    let img = test_image(128, 96);
    let size = |q: f32, s: u8| {
        encode_avif(
            &img,
            &AvifOptions {
                quality: q,
                speed: s,
                ..Default::default()
            },
        )
        .unwrap()
        .len()
    };
    let (lo, hi) = (size(40.0, 8), size(95.0, 8));
    println!("质量 40：{lo} 字节，质量 95：{hi} 字节");
    assert!(hi > lo);
}

// ------------------------------------------------------------------ EXR

#[test]
fn exr_32f_and_16f_keep_highlights() {
    let img = test_image(203, 151);
    let peak = img.data.iter().copied().fold(f32::MIN, f32::max);
    assert_eq!(peak, 3.5);
    for precision in [ExrPrecision::Float, ExrPrecision::Half] {
        for compression in [
            ExrCompression::None,
            ExrCompression::Rle,
            ExrCompression::Zip,
            ExrCompression::ZipScanline,
            ExrCompression::Piz,
        ] {
            let opts = ExrOptions {
                precision,
                compression,
                primaries: ExrPrimaries::Rec2020,
            };
            let b = encode_exr(&img, &opts).unwrap();
            assert_eq!(&b[0..4], &[0x76, 0x2f, 0x31, 0x01], "OpenEXR 魔数");
            let meta = exr::prelude::MetaData::read_from_buffered(std::io::Cursor::new(&b), false)
                .unwrap();
            for c in &meta.headers[0].channels.list {
                assert_eq!(
                    c.sample_type,
                    match precision {
                        ExrPrecision::Float => exr::prelude::SampleType::F32,
                        ExrPrecision::Half => exr::prelude::SampleType::F16,
                    }
                );
            }
            let (back, chroma) = read_exr(&b, false).unwrap();
            assert_eq!((back.width, back.height), (203, 151));
            assert_eq!(chroma, REC2020);
            let max_abs = img
                .data
                .iter()
                .zip(&back.data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            let max_rel = img
                .data
                .iter()
                .zip(&back.data)
                .filter(|(a, _)| a.abs() > 1e-3)
                .map(|(a, b)| ((a - b) / a).abs())
                .fold(0.0, f32::max);
            let back_peak = back.data.iter().copied().fold(f32::MIN, f32::max);
            println!(
                "{precision:?} {compression:?}：{} 字节，最大绝对误差 {max_abs:.2e}，最大相对误差 {max_rel:.2e}，峰值 {back_peak}",
                b.len()
            );
            assert_eq!(back_peak, 3.5, "超白高光零截断");
            assert!(back.data.iter().any(|&v| v < 0.0), "负值保留");
            match precision {
                ExrPrecision::Float => assert_eq!(max_abs, 0.0),
                ExrPrecision::Half => assert!(max_abs < 1e-3 && max_rel <= 2f32.powi(-11)),
            }
        }
    }
}

#[test]
fn exr_primaries_conversion_matches_published_matrices() {
    // BT.2087 / ITU 公开的 Rec.2020 → Rec.709 线性矩阵
    let m = rgb_to_rgb(&REC2020, &REC709);
    let want = [
        [1.6605, -0.5876, -0.0728],
        [-0.1246, 1.1329, -0.0083],
        [-0.0182, -0.1006, 1.1187],
    ];
    for i in 0..3 {
        for j in 0..3 {
            assert!((m[i][j] - want[i][j]).abs() < 2e-4, "{m:?}");
        }
    }
    // ACES 官方 Rec.709 → ACEScg（Bradford）
    let m = rgb_to_rgb(&REC709, &ACES_AP1);
    let want = [
        [0.613_097, 0.339_523, 0.047_379],
        [0.070_194, 0.916_354, 0.013_452],
        [0.020_616, 0.109_570, 0.869_815],
    ];
    for i in 0..3 {
        for j in 0..3 {
            assert!((m[i][j] - want[i][j]).abs() < 2e-4, "{m:?}");
        }
    }
    // 写 ACEScg，读回换算到工作域应还原
    let img = test_image(64, 48);
    let b = encode_exr(
        &img,
        &ExrOptions {
            precision: ExrPrecision::Float,
            compression: ExrCompression::Piz,
            primaries: ExrPrimaries::AcesCg,
        },
    )
    .unwrap();
    let (raw, chroma) = read_exr(&b, false).unwrap();
    assert_eq!(chroma, ACES_AP1);
    assert_ne!(raw.data, img.data);
    let (work, _) = read_exr(&b, true).unwrap();
    let err = img
        .data
        .iter()
        .zip(&work.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(err < 2e-6, "{err}");
    assert_eq!(work.domain, ColorDomain::LinearRec2020);
}

// ------------------------------------------------------------------ 端到端

#[test]
fn hdr_merge_to_pro_formats_end_to_end() {
    // 场景 0.002–4.0，−2 / 0 / +2 EV 三张（不平移，合成部分在 alba-merge 里单独验收）
    let (w, h) = (96u32, 64u32);
    let scene = |x: u32, y: u32| {
        let v =
            0.002 * (2000f32).powf(x as f32 / (w - 1) as f32) * (0.8 + 0.4 * y as f32 / h as f32);
        [v, v * 0.95, v * 0.9]
    };
    let frames: Vec<ImageF32> = [-2.0f32, 0.0, 2.0]
        .iter()
        .map(|ev| {
            let mut f = ImageF32::new(w, h, ColorDomain::LinearRec2020);
            for y in 0..h {
                for x in 0..w {
                    f.set_pixel(x, y, scene(x, y).map(|v| (v * 2f32.powf(*ev)).min(1.0)));
                }
            }
            f
        })
        .collect();
    let merged = alba_merge::merge_hdr(
        &frames,
        &alba_merge::HdrOptions {
            align: false,
            exposure: alba_merge::ExposureHint::EvOffsets(vec![-2.0, 0.0, 2.0]),
            ..Default::default()
        },
    )
    .unwrap()
    .image;
    let peak = merged.data.iter().copied().fold(0.0f32, f32::max);
    assert!(peak > 3.5, "合成后高光 {peak}");
    let dir = tempfile::tempdir().unwrap();
    let exr = dir.path().join("hdr.exr");
    write_exr(
        &exr,
        &merged,
        &ExrOptions {
            precision: ExrPrecision::Float,
            ..Default::default()
        },
    )
    .unwrap();
    let (back, _) = read_exr(&std::fs::read(&exr).unwrap(), true).unwrap();
    assert_eq!(back.data, merged.data);
    let psd = dir.path().join("hdr.psd");
    write_psd(&psd, &merged, &PsdOptions::default()).unwrap();
    assert_eq!(read_psd(&std::fs::read(&psd).unwrap()).unwrap().width, w);
    let avif = dir.path().join("hdr.avif");
    write_avif(
        &avif,
        &merged,
        &AvifOptions {
            color: AvifColor::Rec2020Pq { white_nits: 203.0 },
            ..Default::default()
        },
    )
    .unwrap();
    let s = inspect_avif(&std::fs::read(&avif).unwrap()).unwrap();
    assert_eq!(s.nclx, Some((9, 16, 9, true)));
    assert!(s.clli.unwrap().0 > 700);
}

// ------------------------------------------------------------------ 原子写与 AVIF 速度

/// 类照片的显示编码图：平滑渐变 + 中等纹理 + 边缘。
fn photo_like(w: u32, h: u32) -> ImageF32 {
    let mut img = ImageF32::new(w, h, ColorDomain::Srgb);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
            let tex = 0.04 * ((x as f32 * 0.21).sin() * (y as f32 * 0.17).cos());
            let edge = if (u - 0.6).abs() < 0.15 && (v - 0.5).abs() < 0.2 {
                0.25
            } else {
                0.0
            };
            img.set_pixel(
                x,
                y,
                [
                    (0.25 + 0.5 * u + tex + edge).clamp(0.0, 1.0),
                    (0.35 + 0.3 * v + tex).clamp(0.0, 1.0),
                    (0.6 - 0.3 * u * v + tex - edge * 0.5).clamp(0.0, 1.0),
                ],
            );
        }
    }
    img
}

#[test]
fn avif_default_is_fast_multi_tile_and_high_fidelity() {
    let img = photo_like(3000, 2000);
    let opts = AvifOptions::default();
    assert_eq!(opts.speed, 8);
    let t0 = std::time::Instant::now();
    let (bytes, st) = encode_avif_with_stats(&img, &opts).unwrap();
    let secs = t0.elapsed().as_secs_f64();
    println!(
        "6 MP AVIF：{} KB，{secs:.2} s，tiles {}，threads {}，PSNR {:.2} dB（Y {:.2}）",
        bytes.len() / 1024,
        st.tiles,
        st.threads,
        st.psnr_db,
        st.psnr_y_db
    );
    assert_eq!(st.speed, 8);
    assert!(st.tiles > 1 && st.tiles <= 8, "tiles = {}", st.tiles);
    assert!(st.psnr_db > 44.0, "PSNR {:.2} dB", st.psnr_db);
    assert!(secs < 20.0, "6 MP 用了 {secs:.1} s");
    assert_eq!(inspect_avif(&bytes).unwrap().width, 3000);
}

#[test]
fn atomic_writers_never_clobber_and_leave_no_temp_files() {
    let dir = tempfile::tempdir().unwrap();
    let img = test_image(48, 32);
    let psd = dir.path().join("成片.psd");
    std::fs::write(&psd, b"user file").unwrap();
    // 8 个任务同时写同一个名字：各得一个独立文件，用户原文件不动
    let paths: Vec<_> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..8)
            .map(|_| s.spawn(|| write_psd_atomic(&psd, &img, &PsdOptions::default()).unwrap()))
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(std::fs::read(&psd).unwrap(), b"user file");
    let mut uniq = paths.clone();
    uniq.sort();
    uniq.dedup();
    assert_eq!(uniq.len(), 8);
    for p in &paths {
        assert_eq!(read_psd(&std::fs::read(p).unwrap()).unwrap().width, 48);
    }
    let exr = dir.path().join("线性.exr");
    let e1 = write_exr_atomic(&exr, &img, &ExrOptions::default()).unwrap();
    let e2 = write_exr_atomic(&exr, &img, &ExrOptions::default()).unwrap();
    assert_eq!(e1, exr);
    assert_eq!(e2.file_name().unwrap(), "线性-1.exr");
    let avif = dir.path().join("网页.avif");
    let a = write_avif_atomic(&avif, &photo_like(64, 48), &AvifOptions::default()).unwrap();
    assert_eq!(a, avif);
    // 旧接口：原子替换，结果是完整新文件
    let n = write_psd(&psd, &img, &PsdOptions::default()).unwrap();
    assert_eq!(std::fs::metadata(&psd).unwrap().len(), n);
    let leftovers = std::fs::read_dir(dir.path())
        .unwrap()
        .filter(|e| {
            e.as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .ends_with(".part")
        })
        .count();
    assert_eq!(leftovers, 0);
}
