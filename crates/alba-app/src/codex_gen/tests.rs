use super::*;
use image::{
    GrayImage, Rgb, RgbImage,
    imageops::{FilterType, resize},
};
use std::fs;

// 同尺寸下的水平二阶差分，避免单纯扩大图片被计作新增细节。
fn detail(img: &GrayImage) -> f64 {
    let sum: f64 = img
        .as_raw()
        .chunks_exact(img.width() as usize)
        .flat_map(|row| row.windows(3))
        .map(|pixels| (pixels[0] as f64 + pixels[2] as f64 - 2. * pixels[1] as f64).abs())
        .sum();
    sum / ((img.width() - 2) * img.height()) as f64
}

#[tokio::test]
async fn offline_codex_reference_and_full_frame_fusion() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let source = root.join("source.png");
    // 本机全幅验收可选 45/100 MP，日常回归保持相同的频率结构与缩放比例。
    let (width, height, factor) = match std::env::var("ALBA_CODEX_TEST_MP").as_deref() {
        Ok("45") => (8256, 5504, 8),
        Ok("100") => (11648, 8736, 8),
        _ => (640, 384, 4),
    };
    let original = RgbImage::from_fn(width, height, |x, y| {
        let base = 125. + 46. * (x as f32 * 0.074).sin() + 38. * (y as f32 * 0.092).cos();
        let fine = if (x / 2 + y / 2) % 2 == 0 { 14. } else { -14. };
        Rgb([(base + fine) as u8; 3])
    });
    original.save(&source).unwrap();
    let mut generated = resize(
        &original,
        width / factor,
        height / factor,
        FilterType::Lanczos3,
    );
    for pixel in generated.pixels_mut() {
        pixel[0] = pixel[0].saturating_add(8);
    }
    generated.save(root.join("generated.png")).unwrap();
    let script = root.join(if cfg!(windows) { "mock.cmd" } else { "mock" });
    #[cfg(windows)]
    fs::write(&script,"@echo off\r\nfindstr pin-note >nul || exit /b 2\r\necho %* > \"%~dp0args\"\r\ncopy /b \"%~dp0generated.png\" alba_codex_output.png >nul\r\necho {\"type\":\"item.completed\",\"item\":{\"type\":\"agent_message\",\"text\":\"ok\"}}\r\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::write(&script,"#!/bin/sh\nbase=$(dirname \"$0\")\ngrep pin-note >/dev/null || exit 2\necho \"$@\" > \"$base/args\"\ncp \"$base/generated.png\" alba_codex_output.png\necho '{\"type\":\"item.completed\",\"item\":{\"type\":\"agent_message\",\"text\":\"ok\"}}'\n").unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let provider = ExecutorProvider::new(ExecutorKind::CodexCli, Some(script))
        .unwrap()
        .with_workdir_root(root.join("work"));
    let mut req = CodexPhotoGenRequest {
        source_path: Some(source),
        recipe: Some(AlbaEditRecipe::default()),
        prompt: "暖色".into(),
        pin_notes: vec!["pin-note (0.3,0.6)".into()],
        model: Some("codex/gpt-6.3-astra".into()),
        output_dir: Some(root.join("out")),
        ..Default::default()
    };
    let cancel = CancellationToken::new();
    let report = generate_codex_photo_with_provider(&provider, &req, None, &cancel)
        .await
        .unwrap();
    assert!(
        fs::read_to_string(root.join("args"))
            .unwrap()
            .contains("reference.jpg")
    );
    assert_eq!(report.model_used, "gpt-6.3-astra");
    assert!(report.fused_with_original);
    assert_eq!(
        (report.generated_width, report.generated_height),
        generated.dimensions()
    );
    assert_eq!(
        (report.final_width, report.final_height),
        original.dimensions()
    );
    let fused = image::open(&report.final_path).unwrap().into_luma8();
    assert_eq!(fused.dimensions(), original.dimensions());
    let low = image::open(&report.generated_path).unwrap();
    assert_eq!(low.to_rgb8(), generated);
    let baseline = detail(
        &low.resize_exact(width, height, FilterType::CatmullRom)
            .into_luma8(),
    );
    let high = detail(&fused);
    println!(
        "{width}x{height} mean |d2x|: resized {baseline:.3} fused {high:.3}, {:.2}x, {} ms",
        high / baseline,
        report.elapsed_ms
    );
    assert!(high > 2. * baseline);
    req.super_fuse_with_original = false;
    let plain = generate_codex_photo_with_provider(&provider, &req, None, &cancel)
        .await
        .unwrap();
    assert!(!plain.fused_with_original);
    assert_eq!(plain.final_path, plain.generated_path);
    req.source_path = None;
    req.super_fuse_with_original = true;
    let text = generate_codex_photo_with_provider(&provider, &req, None, &cancel)
        .await
        .unwrap();
    assert!(!text.fused_with_original);
    assert_eq!(text.final_path, text.generated_path);
    assert!(
        !fs::read_to_string(root.join("args"))
            .unwrap()
            .contains("--image")
    );
}

fn mock_image_provider(root: &Path) -> ExecutorProvider {
    let script = root.join(if cfg!(windows) { "mock.cmd" } else { "mock" });
    #[cfg(windows)]
    fs::write(&script, "@echo off\r\necho %* >> \"%~dp0calls\"\r\nmore >nul\r\nset /p name=<\"%~dp0name\"\r\ncopy /b \"%~dp0image.png\" %name% >nul\r\ntype \"%~dp0events\"\r\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::write(&script, "#!/bin/sh\nbase=$(dirname \"$0\")\necho \"$@\" >> \"$base/calls\"\ncat >/dev/null\ncp \"$base/image.png\" \"$(cat \"$base/name\")\"\ncat \"$base/events\"\n").unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
    }
    ExecutorProvider::new(ExecutorKind::CodexCli, Some(script))
        .unwrap()
        .with_workdir_root(root.join("work"))
}

#[tokio::test]
async fn r9_unconfirmed_images_never_reach_fusion_then_final_succeeds() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let source = root.join("source.png");
    RgbImage::from_pixel(320, 480, Rgb([100, 120, 140]))
        .save(&source)
        .unwrap();
    let req = CodexPhotoGenRequest {
        source_path: Some(source),
        prompt: "晚霞".into(),
        model: Some("codex/gpt-6.3-astra".into()),
        output_dir: Some(root.join("out")),
        ..Default::default()
    };
    let provider = mock_image_provider(root);
    let cancel = CancellationToken::new();
    let failed = r#"{"type":"item.completed","item":{"type":"image_generation_call","status":"failed","error":"No image generated."}}"#;
    let refusal = r#"{"type":"item.completed","item":{"type":"agent_message","text":"Unable to generate the final image."}}"#;
    let done = r#"{"type":"turn.completed","usage":{}}"#;
    for (name, width, height, events, error) in [
        (
            "intermediate.png",
            192,
            288,
            format!("{failed}\n{refusal}\n{done}"),
            "Codex 生图失败：No image generated.",
        ),
        (
            "intermediate.png",
            19,
            13,
            format!("{refusal}\n{done}"),
            "未返回有效的最终生成图像",
        ),
        (
            "preview.png",
            23,
            25,
            done.to_owned(),
            "未返回有效的最终生成图像",
        ),
        ("alba_codex_output.png", 192, 288, done.to_owned(), ""),
    ] {
        RgbImage::from_pixel(width, height, Rgb([255, 0, 0]))
            .save(root.join("image.png"))
            .unwrap();
        fs::write(root.join("name"), name).unwrap();
        fs::write(root.join("events"), format!("{events}\n")).unwrap();
        let result = generate_codex_photo_with_provider(&provider, &req, None, &cancel).await;
        if !error.is_empty() {
            let reason = result.unwrap_err().to_string();
            assert!(reason.contains(error), "{reason}");
            assert!(!root.join("out").exists());
        } else {
            let report = result.unwrap();
            assert!(report.fused_with_original);
            assert_eq!(
                image::image_dimensions(report.generated_path).unwrap(),
                (192, 288)
            );
            assert_eq!(
                image::image_dimensions(report.final_path).unwrap(),
                (320, 480)
            );
        }
    }
    assert_eq!(
        fs::read_to_string(root.join("calls"))
            .unwrap()
            .lines()
            .count(),
        4
    );
}

#[tokio::test]
async fn r9_speech_model_rejected_before_reference_and_executor() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let provider = mock_image_provider(root);
    let mut source = std::env::var_os("ALBA_TEST_NEF")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../../scratch/alba_acceptance_run/raw_local/DSC_1583.NEF")
        });
    if !source.is_file() {
        source = root.join("source.png");
        RgbImage::new(64, 48).save(&source).unwrap();
    }
    for path in [source, root.join("must-not-read.NEF")] {
        let req = CodexPhotoGenRequest {
            source_path: Some(path),
            prompt: "晚霞".into(),
            model: Some("local-speech/local-stt".into()),
            output_dir: Some(root.join("out")),
            ..Default::default()
        };
        let err =
            generate_codex_photo_with_provider(&provider, &req, None, &CancellationToken::new())
                .await
                .unwrap_err();
        assert!(err.to_string().contains("不支持原生生图"), "{err}");
    }
    assert!(!root.join("reference.jpg").exists());
    assert!(!root.join("work").exists());
    assert!(!root.join("calls").exists());
}
