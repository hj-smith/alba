//! 真机只读连通验证（默认不跑；`cargo test --test live_probe -- --ignored --nocapture`）。
//! 只调 `GET /v1/models` 与各 CLI 的 `--version` / `agy models`，不发任何推理请求，不花额度。

use alba_llm::{
    ExecutorKind, ExecutorProvider, LlmProvider, LlmSettings, ModelSlotRole, build_provider,
    detect_executors,
};

#[tokio::test]
#[ignore = "需要本机 Magpie 网关在线"]
async fn magpie_models_and_default_slots_resolve() {
    let settings = LlmSettings::default();
    let slot = settings.slot(&ModelSlotRole::DarkroomMaster).unwrap();
    let provider = build_provider(&slot).unwrap();
    let models = provider.list_models().await.unwrap();
    println!(
        "Magpie {} 可用模型 {} 个",
        slot.source.base_url().unwrap(),
        models.len()
    );
    assert!(!models.is_empty());
    for role in [
        ModelSlotRole::DarkroomMaster,
        ModelSlotRole::FastCopilot,
        ModelSlotRole::BatchCullTagger,
        ModelSlotRole::AestheticReviewer,
    ] {
        let slot = settings.slot(&role).unwrap();
        let info = models.iter().find(|m| m.id == slot.model_id);
        let caps = slot.capabilities_with(info);
        let template = slot.request_template_with(info);
        println!(
            "  {:<20} {:<34} 在列={} 看图={} 工具={} 思考档={:?} → 实发 {} / 输出上限 {}",
            role.as_str(),
            slot.model_id,
            info.is_some(),
            caps.vision,
            caps.tools,
            caps.thinking.iter().map(|l| l.as_str()).collect::<Vec<_>>(),
            template.thinking,
            template.max_output_tokens
        );
        assert!(
            info.is_some(),
            "默认插槽模型 {} 不在 Magpie 列表里",
            slot.model_id
        );
    }
}

#[tokio::test]
#[ignore = "探测本机 CLI"]
async fn local_executors_are_detected() {
    for probe in detect_executors(true).await {
        println!(
            "  {:<16} {:<60} {}",
            probe.kind.as_str(),
            probe
                .binary
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "（未安装）".into()),
            probe.version.unwrap_or_default()
        );
    }
    let agy = ExecutorProvider::new(ExecutorKind::AntigravityCli, None).unwrap();
    let models = agy.list_models().await.unwrap();
    println!(
        "  agy models：{} 个，例如 {:?}",
        models.len(),
        models.iter().take(3).map(|m| &m.id).collect::<Vec<_>>()
    );
}

/// `.cmd` 壳（npm 装的 codex / pi）经 CREATE_NO_WINDOW 拉起时，带 `=`、空格、引号的参数要原样到达 CLI。只跑 `--help`。
#[cfg(windows)]
#[tokio::test]
#[ignore = "探测本机 CLI"]
async fn cmd_shim_passes_tricky_args_intact() {
    use alba_llm::{CancellationToken, LlmRequest, Message};
    let codex = alba_llm::find_executor_binary(&ExecutorKind::CodexCli).unwrap();
    let provider = ExecutorProvider::new(ExecutorKind::CustomCommand("codex".into()), Some(codex))
        .unwrap()
        .with_args(vec![
            "exec".into(),
            "-c".into(),
            "model_reasoning_effort=high".into(),
            "-c".into(),
            r#"mcp_servers.alba.url="http://127.0.0.1:8765/mcp""#.into(),
            r"--image=C:\Alba Photos\夜景 01.webp".into(),
            "--help".into(),
        ]);
    let response = provider
        .complete(
            &LlmRequest::new("", vec![Message::user_text("x")]),
            None,
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    let text = response.text();
    println!(
        "  codex.cmd 带复杂参数 --help 首行：{}",
        text.lines().next().unwrap_or_default()
    );
    assert!(text.contains("Run Codex non-interactively"), "{text}");
}
