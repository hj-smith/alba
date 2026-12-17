use super::*;

const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAcAAAAECAIAAADNpLIqAAAAE0lEQVR4nGNkaGDABExYxEgTBQAsuACIGI5UNAAAAABJRU5ErkJggg==";
fn png() -> Vec<u8> {
    base64::engine::general_purpose::STANDARD
        .decode(PNG)
        .unwrap()
}

fn scratch() -> DirCleanupGuard {
    let dir = std::env::temp_dir().join(format!(
        "alba-codex-test-{}-{}",
        std::process::id(),
        TASK_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    DirCleanupGuard { dir, armed: true }
}

#[test]
fn image_headers_and_failed_turn() {
    for (mime, encoded) in [
        ("image/png", PNG),
        (
            "image/webp",
            "UklGRjoAAABXRUJQVlA4IC4AAADQAQCdASoHAAQAAUAmJaACdLoB+AADsAD+82mX/mwIGaH0wf+mkeNI8aR8poAA",
        ),
        (
            "image/webp",
            "UklGRhwAAABXRUJQVlA4TA8AAAAvBsAAAAdQwIj+ByKi/wEA",
        ),
        (
            "image/jpeg",
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAAEAAcDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAb/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFAEBAAAAAAAAAAAAAAAAAAAABv/EABQRAQAAAAAAAAAAAAAAAAAAAAD/2gAMAwEAAhEDEQA/AIoAaD3/2Q==",
        ),
    ] {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .unwrap();
        assert_eq!(image::header(&bytes), Some((mime, 7, 4)));
        assert_eq!(image::header(&bytes[..bytes.len() - 1]), None);
    }
    let failed = [
        json!({"type":"item.completed","item":{"type":"agent_message","text":"draft"}}).to_string(),
        json!({"type":"turn.failed","error":{"message":"quota"}}).to_string(),
    ];
    assert!(
        parse_codex_events(&failed, None)
            .unwrap_err()
            .contains("quota")
    );
}

#[test]
fn catalog_default_display_name_aliases_and_fallback() {
    let root = scratch();
    let home = Some(root.dir.as_path());
    assert_eq!(
        models(home)
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>(),
        ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-5.4"]
    );
    fs::write(root.dir.join("config.toml"),"model = \"codex/gpt-b\" # default\nmodel_catalog_json='local.json'\n[profiles.other]\nmodel='ignore'").unwrap();
    let rows = json!([{"slug":"other"},{"slug":"gpt-a"},{"id":"gpt-b","display_name":"B"},{"slug":"codex/gpt-a"}]);
    for catalog in [json!({"models":rows}), rows] {
        fs::write(root.dir.join("local.json"), catalog.to_string()).unwrap();
        let list = models(home);
        assert_eq!(
            list.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["gpt-b", "gpt-a", "other"]
        );
        assert_eq!(list[0].display_name.as_deref(), Some("B"));
        assert_eq!(list[0].extra["supports_image_generation"], false);
        assert_eq!(list[2].extra["supports_image_generation"], false);
    }
}

#[tokio::test]
async fn installed_codex_and_local_catalog() {
    // 无 Codex 的 CI 仍跑独立的目录和假执行器测试。
    if find_executor_binary(&ExecutorKind::CodexCli).is_none() {
        return;
    }
    let probes = detect_executors(true).await;
    let probe = probes
        .iter()
        .find(|p| p.kind == ExecutorKind::CodexCli)
        .unwrap();
    assert!(
        probe.available()
            && probe
                .version
                .as_deref()
                .is_some_and(|v| v.contains("codex"))
    );
    let list = ExecutorProvider::new(ExecutorKind::CodexCli, None)
        .unwrap()
        .list_models()
        .await
        .unwrap();
    let gpt: Vec<_> = list
        .iter()
        .take_while(|m| m.id.starts_with("gpt-"))
        .collect();
    println!(
        "{:?}, {} models, GPT: {:?}",
        probe.version,
        list.len(),
        gpt.iter().map(|m| &m.id).collect::<Vec<_>>()
    );
    if let Some(default) = setting(&config(home().as_deref()), "model") {
        assert!(list.iter().any(|m| m.id == normalize(&default)));
    }
    assert!(
        !gpt.is_empty()
            && gpt
                .iter()
                .all(|m| m.extra["supports_image_generation"]
                    == model_supports_image_generation(&m.id))
    );
}

#[tokio::test]
async fn rejects_other_executors_and_normalizes_chat() {
    let exe = std::env::current_exe().unwrap();
    let other = ExecutorProvider::new(ExecutorKind::PiCli, Some(exe.clone())).unwrap();
    let err = other
        .generate_image(&Default::default(), None, &CancellationToken::new())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("切换到 Codex"));
    let root = scratch();
    let provider = ExecutorProvider::new(ExecutorKind::CodexCli, Some(exe))
        .unwrap()
        .with_workdir_root(&root.dir);
    let req = LlmRequest::new("codex/gpt-6.3-astra", vec![]);
    let task = provider.prepare(&req).await.unwrap();
    let args = provider.build_args(&req, &task, false).unwrap();
    assert!(args.contains(&"--ephemeral".into()));
    assert!(args.windows(2).any(|a| a == ["-m", "gpt-6.3-astra"]));
}

#[tokio::test]
async fn image_jsonl_and_workspace_via_fake_cli() {
    let root = scratch();
    let png_path = root.dir.join("input.png");
    fs::write(&png_path, png()).unwrap();
    let script = root
        .dir
        .join(if cfg!(windows) { "fake.cmd" } else { "fake" });
    let provider = ExecutorProvider::new(ExecutorKind::CodexCli, Some(script.clone()))
        .unwrap()
        .with_workdir_root(root.dir.join("work"));
    let req = CodexImageGenRequest {
        prompt: "日落".into(),
        reference_images: vec![png_path],
        model: Some("codex/gpt-6.3-astra".into()),
        aspect_ratio: Some("7:4".into()),
        quality: Some("high".into()),
        output_dir: Some(root.dir.join("out")),
        ..Default::default()
    };
    let args = |s: &str| {
        assert!(
            s.contains("--ephemeral --enable image_generation --sandbox workspace-write --json")
                && s.contains("-m gpt-6.3-astra")
                && s.contains("--image="),
            "{s}"
        )
    };
    for file in [false, true] {
        let event = json!({"type":"item.completed","item":{"type":"image_generation_call","result":if file {""} else {PNG}}});
        let note = json!({"type":"item.completed","model":"gpt-actual","item":{"type":"agent_message","text":"ok"}});
        #[cfg(windows)]
        {
            let copy = if file {
                "copy /b \"%~dp0input.png\" alba_codex_output.png >nul"
            } else {
                ""
            };
            fs::write(&script,format!("@echo off\r\necho %* > \"%~dp0args\"\r\nfindstr image_generation >nul || exit /b 2\r\n{copy}\r\necho {event}\r\necho {note}\r\n")).unwrap();
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let copy = if file {
                "cp \"$base/input.png\" alba_codex_output.png"
            } else {
                ""
            };
            fs::write(&script,format!("#!/bin/sh\nbase=$(dirname \"$0\")\necho \"$@\" > \"$base/args\"\ngrep image_generation >/dev/null || exit 2\n{copy}\necho '{event}'\necho '{note}'\n")).unwrap();
            fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
        }
        let seen = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let captured = seen.clone();
        let sink: EventSink = std::sync::Arc::new(move |e| {
            if let LlmEvent::Status { message } = e
                && message.contains("Codex GPT")
            {
                captured.store(true, Ordering::Relaxed)
            }
        });
        let result = provider
            .generate_image(&req, Some(sink), &CancellationToken::new())
            .await
            .unwrap();
        assert!(seen.load(Ordering::Relaxed));
        args(
            &fs::read_to_string(root.dir.join("args"))
                .unwrap()
                .replace('"', ""),
        );
        assert_eq!((result.width, result.height), (7, 4));
        assert_eq!(result.mime_type, "image/png");
        assert_eq!(result.assistant_note, "ok");
        assert_eq!(result.model_used, "gpt-actual");
        assert_eq!(result.bytes, png());
        assert_eq!(fs::read(result.output_path.unwrap()).unwrap(), png());
        assert_eq!(fs::read_dir(root.dir.join("work")).unwrap().count(), 0);
    }
    assert_eq!(fs::read_dir(root.dir.join("out")).unwrap().count(), 2);
}

#[tokio::test]
async fn recover_scoped_paths_and_nested_results() {
    let root = scratch();
    let provider = ExecutorProvider::new(
        ExecutorKind::CodexCli,
        Some(std::env::current_exe().unwrap()),
    )
    .unwrap()
    .with_workdir_root(&root.dir);
    let mut task = provider
        .prepare(&LlmRequest::new("", vec![]))
        .await
        .unwrap();
    let outside = root.dir.join("outside.png");
    fs::write(&outside, png()).unwrap();
    let reference = task.dir.join("reference.png");
    fs::write(&reference, png()).unwrap();
    task.images.push(reference);
    let recover = |events: &[Value], note: &str| {
        image::recover(Some((&task, SystemTime::now())), events, note).unwrap()
    };
    assert!(recover(&[], outside.to_str().unwrap()).is_none());
    let nested = task.dir.join("1/2/3");
    fs::create_dir_all(&nested).unwrap();
    fs::write(nested.join("my file.png"), png()).unwrap();
    assert!(recover(&[], "").is_none());
    assert!(recover(&[], "[成图](1/2/3/my file.png)").is_some());
    assert!(recover(&[], "无法生成，只有 [预览](1/2/3/my file.png)").is_none());
    let failed_note = json!({"type":"item.completed","item":{"type":"agent_message","status":"failed","text":"[output](1/2/3/my file.png)"}});
    assert!(
        parse_codex_events(&[failed_note.to_string()], Some((&task, SystemTime::now())))
            .unwrap()
            .1
            .is_none()
    );
    let unrelated = json!({"type":"tool_call", "result":{"path":"1/2/3/my file.png"}});
    assert!(recover(&[unrelated], "").is_none());
    for key in ["saved_path", "path", "file_path", "output_path"] {
        let event = json!({"type":"image_generation_call","status":"completed","result":{(key):"1/2/3/my file.png"}});
        assert!(recover(&[event], "").is_some());
    }
    for key in ["image_base64", "b64_json", "result"] {
        let lines = [json!({"type":"image_generation",(key):PNG}).to_string()];
        assert!(parse_codex(&lines).is_ok());
        assert!(parse_codex_events(&lines, None).unwrap().1.is_some());
    }
    fs::write(task.dir.join("wrong.png"), b"not png").unwrap();
    assert!(recover(&[], "").is_none());
    fs::write(task.dir.join("alba_codex_output.png"), png()).unwrap();
    let failure = json!({"type":"image_generation_call","status":"failed"});
    let no_result = json!({"type":"image_generation_call","status":"completed"});
    let workspace = Some((&task, SystemTime::now()));
    assert!(image::recover(workspace, &[failure.clone(), no_result], "").is_err());
    let retry =
        json!({"type":"image_generation_call","status":"completed","result":"1/2/3/my file.png"});
    assert!(
        image::recover(workspace, &[failure, retry], "")
            .unwrap()
            .is_some()
    );
}

#[test]
fn r9_only_a_valid_later_result_recovers_an_image_failure() {
    for kind in ["image_generation_call", "image_generation"] {
        let completed = |status, error: Value, result| {
            json!({"type":"item.completed","item":{
                "type": kind, "status":status, "error":error, "result":result
            }})
            .to_string()
        };
        let valid = completed("completed", Value::Null, PNG);
        for failure in [
            completed("failed", Value::Null, PNG),
            completed("error", Value::Null, PNG),
            completed("cancelled", Value::Null, PNG),
            completed("completed", json!({"message":"quota"}), PNG),
        ] {
            let invalid = completed("completed", Value::Null, "invalid");
            let pending = completed("in_progress", Value::Null, PNG);
            let err = parse_codex(&[valid.clone(), failure.clone(), invalid, pending]).unwrap_err();
            assert!(err.starts_with("Codex 生图失败："), "{err}");
            assert!(parse_codex(&[failure, valid.clone()]).is_ok());
        }
    }
}

#[tokio::test]
async fn r9_catalog_and_generation_share_model_capabilities() {
    let root = scratch();
    let provider = ExecutorProvider::new(
        ExecutorKind::CodexCli,
        Some(std::env::current_exe().unwrap()),
    )
    .unwrap()
    .with_workdir_root(root.dir.join("work"));
    let isolated_home = Some(root.dir.as_path());
    for id in ["codex/gpt-6.3-astra", " gpt-5.4 ", "gpt-4o", "gpt-image-1"] {
        assert!(model_supports_image_generation(id));
        assert_eq!(
            resolve_codex_image_model_in_home(Some(id), isolated_home).unwrap(),
            normalize(id)
        );
    }
    for id in [None, Some(" ")] {
        assert!(model_supports_image_generation(
            &resolve_codex_image_model_in_home(id, isolated_home).unwrap()
        ));
    }
    let blocked = [
        "local-speech/local-stt",
        "opencode-go/gpt-6",
        "auto/gpt-5",
        "group/gpt-4o",
        "codex/codex/gpt-6",
        "gpt-test",
        "gpt-4o-audio",
        "gpt-4o-realtime-preview",
        "gpt-4o-transcribe",
        "gpt-5-embed",
        "gpt-5-rerank",
        "gpt-6-stt",
        "gpt-6-speech",
        "gpt-6-tts",
        "gpt-6-whisper",
    ];
    for id in blocked {
        assert!(!model_supports_image_generation(id), "{id}");
        let req = CodexImageGenRequest {
            model: Some(id.into()),
            reference_images: vec![root.dir.join("absent.jpg")],
            ..Default::default()
        };
        let err = provider
            .generate_image(&req, None, &CancellationToken::new())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("不支持原生生图"), "{err}");
    }
    assert!(!root.dir.join("work").exists());
}

#[test]
fn r10_explicit_empty_and_speech_only_catalogs_reject_image_gen() {
    // 1. 显式空目录 + 语音默认值 → 返回空列表，生图均报错
    let empty_root = scratch();
    let empty_home = Some(empty_root.dir.as_path());
    fs::write(
        empty_root.dir.join("config.toml"),
        "model = \"local-speech/local-stt\"\nmodel_catalog_json = \"models.json\"\n",
    )
    .unwrap();
    fs::write(empty_root.dir.join("models.json"), r#"{"models":[]}"#).unwrap();
    assert!(models(empty_home).is_empty());
    assert!(resolve_codex_image_model_in_home(Some("gpt-6.3-astra"), empty_home).is_err());
    assert!(resolve_codex_image_model_in_home(None, empty_home).is_err());

    // 2. 显式空目录 + 遗留 GPT 默认值 → 绝不注入遗留 GPT，生图均报错
    let legacy_gpt_empty = scratch();
    let legacy_gpt_empty_home = Some(legacy_gpt_empty.dir.as_path());
    fs::write(
        legacy_gpt_empty.dir.join("config.toml"),
        "model = \"gpt-6.3-astra\"\nmodel_catalog_json = \"models.json\"\n",
    )
    .unwrap();
    fs::write(legacy_gpt_empty.dir.join("models.json"), r#"{"models":[]}"#).unwrap();
    assert!(models(legacy_gpt_empty_home).is_empty());
    assert!(
        resolve_codex_image_model_in_home(Some("gpt-6.3-astra"), legacy_gpt_empty_home).is_err()
    );
    assert!(resolve_codex_image_model_in_home(None, legacy_gpt_empty_home).is_err());

    // 3. 遗留 GPT 默认值 + 仅语音目录 → 只含语音模型，不注入 GPT，生图均报错
    let legacy_gpt_speech = scratch();
    let legacy_gpt_speech_home = Some(legacy_gpt_speech.dir.as_path());
    fs::write(
        legacy_gpt_speech.dir.join("config.toml"),
        "model = \"gpt-6.3-astra\"\nmodel_catalog_json = \"models.json\"\n",
    )
    .unwrap();
    fs::write(
        legacy_gpt_speech.dir.join("models.json"),
        r#"{"models":[{"slug":"local-speech/local-stt"}]}"#,
    )
    .unwrap();
    let list = models(legacy_gpt_speech_home);
    assert_eq!(
        list.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
        ["local-speech/local-stt"]
    );
    assert_eq!(list[0].extra["supports_image_generation"], false);
    assert!(
        resolve_codex_image_model_in_home(Some("gpt-6.3-astra"), legacy_gpt_speech_home).is_err()
    );
    assert!(resolve_codex_image_model_in_home(None, legacy_gpt_speech_home).is_err());

    // 4. 大写默认 GPT-6.3-ASTRA + 目录明确禁用小写 gpt-6.3-astra (false) → 大小写去重且 false 绝对优先
    let case_root = scratch();
    let case_home = Some(case_root.dir.as_path());
    fs::write(
        case_root.dir.join("config.toml"),
        "model = \"GPT-6.3-ASTRA\"\nmodel_catalog_json = \"models.json\"\n",
    )
    .unwrap();
    fs::write(
        case_root.dir.join("models.json"),
        r#"{"models":[{"slug":"gpt-6.3-astra","supports_image_generation":false},{"slug":"GPT-6.3-ASTRA","supports_image_generation":true}]}"#,
    )
    .unwrap();
    let case_list = models(case_home);
    assert_eq!(case_list.len(), 1);
    assert_eq!(case_list[0].extra["supports_image_generation"], false);
    assert!(resolve_codex_image_model_in_home(Some("gpt-6.3-astra"), case_home).is_err());
    assert!(resolve_codex_image_model_in_home(Some("GPT-6.3-ASTRA"), case_home).is_err());
    assert!(resolve_codex_image_model_in_home(None, case_home).is_err());

    // 5. 显式指定的目录文件损坏（仅含 `{`）或文件不存在 → 不回退内置三项，说明原因并禁用生图
    for broken_json in [Some("{"), None] {
        let broken_root = scratch();
        let broken_home = Some(broken_root.dir.as_path());
        fs::write(
            broken_root.dir.join("config.toml"),
            "model = \"local-speech/local-stt\"\nmodel_catalog_json = \"broken.json\"\n",
        )
        .unwrap();
        if let Some(content) = broken_json {
            fs::write(broken_root.dir.join("broken.json"), content).unwrap();
        }
        assert!(models(broken_home).is_empty());
        assert!(resolve_codex_image_model_in_home(Some("gpt-6.3-astra"), broken_home).is_err());
        assert!(resolve_codex_image_model_in_home(None, broken_home).is_err());
    }
}

#[test]
fn r12_toml_quoted_multiline_and_corrupt_config_enforced() {
    // 1. 双引号键名 + 空目录 + 遗留 GPT 默认值
    let q_empty = scratch();
    let q_empty_home = Some(q_empty.dir.as_path());
    fs::write(
        q_empty.dir.join("config.toml"),
        "model = \"gpt-6.3-astra\"\n\"model_catalog_json\" = \"models.json\"\n",
    )
    .unwrap();
    fs::write(q_empty.dir.join("models.json"), r#"{"models":[]}"#).unwrap();
    assert!(models(q_empty_home).is_empty());
    assert!(resolve_codex_image_model_in_home(Some("gpt-6.3-astra"), q_empty_home).is_err());
    assert!(resolve_codex_image_model_in_home(None, q_empty_home).is_err());

    // 2. 单引号键名 + 多行字面字符串 + 绝对路径 + 显式 supports_image_generation = false
    let q_abs = scratch();
    let q_abs_home = Some(q_abs.dir.as_path());
    let abs_catalog = q_abs.dir.join("disabled.json");
    fs::write(
        &abs_catalog,
        r#"{"models":[{"slug":"gpt-6.3-astra","supports_image_generation":false}]}"#,
    )
    .unwrap();
    fs::write(
        q_abs.dir.join("config.toml"),
        format!(
            "\"model\" = \"gpt-6.3-astra\"\n'model_catalog_json' = '''{}'''\n",
            abs_catalog.display()
        ),
    )
    .unwrap();
    let list = models(q_abs_home);
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].extra["supports_image_generation"], false);
    assert!(resolve_codex_image_model_in_home(Some("gpt-6.3-astra"), q_abs_home).is_err());
    assert!(resolve_codex_image_model_in_home(None, q_abs_home).is_err());

    // 3. 损坏的 config.toml 或无效的 model_catalog_json 值均禁用生图、绝不回退默认三项
    for bad_cfg in [
        "model_catalog_json = [\n",
        "model = \"gpt-6.3-astra\"\n\"model_catalog_json\" = \"\"\n",
        "model = \"gpt-6.3-astra\"\n\"model_catalog_json\" = false\n",
    ] {
        let bad = scratch();
        let bad_home = Some(bad.dir.as_path());
        fs::write(bad.dir.join("config.toml"), bad_cfg).unwrap();
        assert!(models(bad_home).is_empty(), "{bad_cfg}");
        assert!(resolve_codex_image_model_in_home(Some("gpt-6.3-astra"), bad_home).is_err());
        assert!(resolve_codex_image_model_in_home(None, bad_home).is_err());
    }

    // 4. 带前导空格的合法 TOML 路径保留原始空格，绝不误读同目录无空格的 models.json
    let lead_space = scratch();
    let lead_home = Some(lead_space.dir.as_path());
    fs::write(
        lead_space.dir.join(" models.json"),
        r#"{"models":[{"slug":"gpt-6.3-astra","supports_image_generation":false}]}"#,
    )
    .unwrap();
    fs::write(
        lead_space.dir.join("models.json"),
        r#"{"models":[{"slug":"gpt-6.3-astra","supports_image_generation":true}]}"#,
    )
    .unwrap();
    for cfg in [
        "model = \"gpt-6.3-astra\"\nmodel_catalog_json = \" models.json\"\n",
        "model = \"gpt-6.3-astra\"\n\"model_catalog_json\" = \" models.json\"\n",
        "model = \"gpt-6.3-astra\"\n'model_catalog_json' = ' models.json'\n",
    ] {
        fs::write(lead_space.dir.join("config.toml"), cfg).unwrap();
        let list = models(lead_home);
        assert_eq!(list.len(), 1, "{cfg}");
        assert_eq!(list[0].extra["supports_image_generation"], false, "{cfg}");
        assert!(resolve_codex_image_model_in_home(Some("gpt-6.3-astra"), lead_home).is_err());
        assert!(resolve_codex_image_model_in_home(None, lead_home).is_err());
    }
}
