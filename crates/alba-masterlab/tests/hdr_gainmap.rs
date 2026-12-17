mod common;

use alba_masterlab::{
    PrintCondition, ProofTarget, SoftProofEngine, UltraHdrConfig, decode_and_reconstruct_hdr,
    encode_ultra_hdr_jpeg, render_sdr_base,
};
use alba_model::{ColorDomain, ImageF32};
use common::{chart, lum};

/// 中性渐变 + 彩色卡 + 一块 3 EV 与一块 2.5 EV 的高光窗。
fn hdr_scene() -> ImageF32 {
    let mut img = chart(256, 160);
    for y in 20..50 {
        for x in 30..80 {
            img.set_pixel(x, y, [8.0, 8.0, 8.0]);
        }
        for x in 150..200 {
            img.set_pixel(x, y, [6.4, 5.6, 4.6]);
        }
    }
    img
}

#[test]
fn ultra_hdr_jpeg_is_standard_compatible_and_reconstructs_highlights() {
    let hdr = hdr_scene();
    let sdr = render_sdr_base(&hdr).unwrap();
    // 这里检验编解码保真：原样使用输入的场景线性值
    let cfg = UltraHdrConfig {
        hdr_headroom: None,
        ..Default::default()
    };
    let out = encode_ultra_hdr_jpeg(&hdr, &sdr, &cfg).unwrap();
    let bytes = &out.jpeg;
    assert_eq!(&bytes[..2], &[0xFF, 0xD8]);
    assert_eq!(out.primary_len + out.gainmap_len, bytes.len());
    assert_eq!(
        &bytes[out.primary_len..out.primary_len + 2],
        &[0xFF, 0xD8],
        "MPF 指向的增益图不是 JPEG 起点"
    );
    let text = String::from_utf8_lossy(bytes);
    assert!(text.contains(&format!("Item:Length=\"{}\"", out.gainmap_len)));
    assert!(text.contains("hdrgm:GainMapMax="));
    // 标准解码器 1：jpeg-decoder 直接读整个文件，只得到 SDR 主图
    let mut dec = jpeg_decoder::Decoder::new(std::io::Cursor::new(bytes.as_slice()));
    let px = dec.decode().unwrap();
    let info = dec.info().unwrap();
    assert_eq!(
        (info.width as u32, info.height as u32),
        (hdr.width, hdr.height)
    );
    assert_eq!(px.len(), sdr.len());
    let mae = px
        .iter()
        .zip(&sdr)
        .map(|(a, b)| (*a as f32 - *b as f32).abs())
        .sum::<f32>()
        / sdr.len() as f32;
    assert!(mae < 2.0, "SDR 主图与原 SDR 平均误差 {mae} 级");
    // 标准解码器 2：zune-jpeg 也读整个文件
    let mut z = zune_jpeg::JpegDecoder::new(bytes);
    let zpx = z.decode().unwrap();
    assert_eq!(zpx.len(), sdr.len());
    // 重建：显示余量 16×（4 档）足够满额
    let rec = decode_and_reconstruct_hdr(bytes, 16.0).unwrap();
    assert_eq!(rec.weight, 1.0);
    let iso = rec.iso_metadata.clone().expect("ISO 21496-1 元数据");
    assert!((iso.gain_map_max_log2 - rec.metadata.gain_map_max_log2).abs() < 1e-5);
    assert!((iso.gain_map_min_log2 - rec.metadata.gain_map_min_log2).abs() < 1e-5);
    assert!((iso.offset_sdr - rec.metadata.offset_sdr).abs() < 1e-5);
    let peak = rec.peak_hdr_luminance;
    println!(
        "峰值 HDR {peak:.3}（原 8.0），增益 log2 范围 [{:.3}, {:.3}]",
        rec.metadata.gain_map_min_log2, rec.metadata.gain_map_max_log2
    );
    assert!(peak > 4.0, "重建峰值 {peak} 未超过 2 EV");
    let mut errs = Vec::new();
    for (x, y) in [(55, 35), (40, 25), (175, 35), (160, 45)] {
        let a = lum(hdr.pixel(x, y));
        let b = lum(rec.hdr.pixel(x, y));
        errs.push((b - a).abs() / a);
        assert!(b > 4.0, "({x},{y}) 重建 {b}");
    }
    let worst = errs.iter().copied().fold(0.0, f32::max);
    assert!(worst < 0.05, "高光重建相对误差 {worst}");
    // 中间调亮度也对（逐像素平均相对误差）
    let mut rel = 0.0;
    let mut n = 0;
    for y in (60..110).step_by(3) {
        for x in (0..256).step_by(5) {
            let a = lum(hdr.pixel(x, y));
            if a > 0.05 {
                rel += (lum(rec.hdr.pixel(x, y)) - a).abs() / a;
                n += 1;
            }
        }
    }
    assert!(
        rel / (n as f32) < 0.04,
        "中间调平均相对误差 {}",
        rel / n as f32
    );
    // SDR 显示（余量 1×）：重建即主图
    let flat = decode_and_reconstruct_hdr(bytes, 1.0).unwrap();
    assert_eq!(flat.weight, 0.0);
    assert!(flat.peak_hdr_luminance <= 1.01);
}

#[test]
fn downscaled_gainmap_still_recovers_over_2ev() {
    let hdr = hdr_scene();
    let sdr = render_sdr_base(&hdr).unwrap();
    let cfg = UltraHdrConfig {
        gainmap_scale: 4,
        gamma: 1.0,
        hdr_headroom: None,
        ..Default::default()
    };
    let out = encode_ultra_hdr_jpeg(&hdr, &sdr, &cfg).unwrap();
    assert_eq!((out.gainmap_width, out.gainmap_height), (64, 40));
    let rec = decode_and_reconstruct_hdr(&out.jpeg, 8.0).unwrap();
    // 高光窗中心（远离边缘的块）
    let b = lum(rec.hdr.pixel(55, 35));
    assert!(
        (b - 8.0).abs() / 8.0 < 0.06 && b > 4.0,
        "1/4 增益图重建 {b}"
    );
    // 半余量：增益按权重减半（log 域），8.0 → 约 sqrt(8)
    let half = decode_and_reconstruct_hdr(
        &out.jpeg,
        2f32.powf(rec.metadata.hdr_capacity_max_log2 / 2.0),
    )
    .unwrap();
    assert!((half.weight - 0.5).abs() < 1e-3);
    let h = lum(half.hdr.pixel(55, 35));
    assert!((h / 8f32.sqrt() - 1.0).abs() < 0.08, "半余量重建 {h}");
}

#[test]
fn soft_proof_flags_wide_gamut_colors_per_target() {
    // 列 0：Rec.2020 纯绿；列 1：P3 内但 sRGB 外的红；列 2：中灰；列 3：纯黑
    let p3_red_in_2020 = {
        let to2020 = {
            // P3 → XYZ → Rec.2020（与引擎同一套矩阵来源）
            let xyz2020 = alba_color::matrix::xyz();
            let npm = |prim: [[f32; 2]; 3]| {
                let col = |[x, y]: [f32; 2]| glam::Vec3::new(x / y, 1.0, (1.0 - x - y) / y);
                let p = glam::Mat3::from_cols(col(prim[0]), col(prim[1]), col(prim[2]));
                let s = p.inverse() * col([0.3127, 0.3290]);
                p * glam::Mat3::from_diagonal(s)
            };
            xyz2020.inverse() * npm([[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]])
        };
        to2020 * glam::Vec3::new(0.85, 0.08, 0.06)
    };
    let mut img = ImageF32::new(4, 4, ColorDomain::LinearRec2020);
    for y in 0..4 {
        img.set_pixel(0, y, [0.0, 0.5, 0.0]);
        img.set_pixel(1, y, p3_red_in_2020.to_array());
        img.set_pixel(2, y, [0.18; 3]);
        img.set_pixel(3, y, [0.0; 3]);
    }
    let run = |t| SoftProofEngine::new(t).proof(&img).unwrap();
    let srgb = run(ProofTarget::Srgb);
    let p3 = run(ProofTarget::DisplayP3);
    let adobe = run(ProofTarget::AdobeRgb);
    assert!(
        (srgb.out_of_gamut_ratio - 0.5).abs() < 1e-6,
        "sRGB 超限 {}",
        srgb.out_of_gamut_ratio
    );
    assert!(
        (p3.out_of_gamut_ratio - 0.25).abs() < 1e-6,
        "P3 超限 {}",
        p3.out_of_gamut_ratio
    );
    assert_eq!(srgb.gamut_mask[0], 255);
    assert_eq!(srgb.gamut_mask[1], 255);
    assert_eq!(p3.gamut_mask[1], 0);
    assert_eq!(srgb.gamut_mask[2], 0);
    assert!(adobe.gamut_mask[0] == 255, "Rec.2020 纯绿超出 Adobe RGB");
    assert!(srgb.max_delta_e > 5.0);
    // 映射结果回到目标色域内、中灰不动
    let check = SoftProofEngine::new(ProofTarget::Srgb)
        .proof(&srgb.proof)
        .unwrap();
    assert_eq!(check.out_of_gamut_pixels, 0);
    for c in srgb.proof.pixel(2, 0) {
        assert!((c - 0.18).abs() < 1e-4);
    }
    // 印刷：可印色域更窄，黑点补偿把纯黑抬到纸黑
    let print = run(ProofTarget::Print(PrintCondition::default()));
    assert!(print.out_of_gamut_ratio >= srgb.out_of_gamut_ratio);
    let black = lum(print.proof.pixel(3, 0));
    assert!((black - 0.0126).abs() < 1e-3, "纸黑 {black}");
    let no_bpc = run(ProofTarget::Print(PrintCondition {
        black_point_compensation: false,
        ..Default::default()
    }));
    assert!((no_bpc.black_clipped_ratio - 0.25).abs() < 1e-6);
}

#[test]
fn default_ultra_hdr_has_2_to_4x_headroom_and_carries_icc_exif() {
    // JPEG 解出的显示参考图：最亮处顶在 1.0（窗口高光被削平）
    let mut sdr_like = chart(256, 160);
    for v in sdr_like.data.iter_mut() {
        *v = v.min(1.0);
    }
    for y in 20..50 {
        for x in 30..80 {
            sdr_like.set_pixel(x, y, [1.0; 3]);
        }
    }
    let sdr = render_sdr_base(&sdr_like).unwrap();
    let mut meta = little_exif::metadata::Metadata::new();
    meta.set_tag(little_exif::exif_tag::ExifTag::DateTimeOriginal(
        "2024:05:01 20:00:00".into(),
    ));
    let cfg = UltraHdrConfig {
        exif_tiff: Some(meta.encode().unwrap()),
        ..Default::default()
    };
    let out = encode_ultra_hdr_jpeg(&sdr_like, &sdr, &cfg).unwrap();
    let rec = decode_and_reconstruct_hdr(&out.jpeg, 16.0).unwrap();
    let peak = lum(rec.hdr.pixel(55, 35));
    println!(
        "默认头部空间：窗口重建 {peak:.2}×，文件峰值 {:.2}",
        out.peak_hdr_luminance
    );
    assert!((2.6..=3.4).contains(&peak), "窗口 {peak} 不在 3× 附近");
    assert!(rec.peak_hdr_luminance <= 4.05);
    // 中间调不被抬
    let (x, y) = (128, 120);
    let a = lum(sdr_like.pixel(x, y));
    if a < 0.45 {
        assert!((lum(rec.hdr.pixel(x, y)) - a).abs() / a < 0.06);
    }
    // 2× / 4× 设置都兑现
    for hr in [2.0f32, 4.0] {
        let o = encode_ultra_hdr_jpeg(
            &sdr_like,
            &sdr,
            &UltraHdrConfig {
                hdr_headroom: Some(hr),
                ..Default::default()
            },
        )
        .unwrap();
        let r = decode_and_reconstruct_hdr(&o.jpeg, 16.0).unwrap();
        let p = lum(r.hdr.pixel(55, 35));
        assert!((p / hr - 1.0).abs() < 0.12, "头部空间 {hr} → {p}");
    }
    // 场景线性 8× 高光也收到 4× 以内
    let hdr = hdr_scene();
    let o = encode_ultra_hdr_jpeg(
        &hdr,
        &render_sdr_base(&hdr).unwrap(),
        &UltraHdrConfig::default(),
    )
    .unwrap();
    let r = decode_and_reconstruct_hdr(&o.jpeg, 16.0).unwrap();
    assert!((2.6..=3.4).contains(&lum(r.hdr.pixel(55, 35))));
    // 主图带 ICC 与 EXIF，且都在 MPF 之前、增益图之前
    let primary = &out.jpeg[..out.primary_len];
    let find = |pat: &[u8]| primary.windows(pat.len()).position(|w| w == pat);
    let icc = find(b"ICC_PROFILE\0").expect("主图没有 ICC");
    let exif = find(b"Exif\0\0").expect("主图没有 EXIF");
    let mpf = find(b"MPF\0").expect("缺 MPF");
    assert!(icc < mpf && exif < mpf);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("u.jpg");
    std::fs::write(&path, &out.jpeg).unwrap();
    assert_eq!(
        alba_masterlab::read_capture_time_ms(&path),
        Some(1_714_593_600_000)
    );
    // 标准解码器仍读得出主图
    let mut dec = jpeg_decoder::Decoder::new(std::io::Cursor::new(out.jpeg.as_slice()));
    assert_eq!(dec.decode().unwrap().len(), sdr.len());
    // 不要 ICC 时主图就没有
    let bare = encode_ultra_hdr_jpeg(
        &sdr_like,
        &sdr,
        &UltraHdrConfig {
            embed_srgb_icc: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !bare.jpeg[..bare.primary_len]
            .windows(12)
            .any(|w| w == b"ICC_PROFILE\0")
    );
}
