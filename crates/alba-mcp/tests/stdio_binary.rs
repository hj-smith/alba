//! 真实可执行文件走 stdio：外部客户端拉起 `alba-mcp`，`tools/list` + 调工具，关掉后进程退出、不留后台。

use rmcp::ServiceExt;
use rmcp::model::CallToolRequestParams;
use rmcp::transport::TokioChildProcess;
use serde_json::{Value, json};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stdio_server_lists_tools_and_answers() {
    let root = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("alba_mcp_stdio_{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_alba-mcp"));
    cmd.arg("--catalog").arg(root.join("catalog.db"));
    let lib = std::env::var("ALBA_PRESET_LIBRARY_DIR")
        .ok()
        .map(std::path::PathBuf::from);
    let with_presets = lib
        .as_ref()
        .is_some_and(|p| p.join("presets.json").exists());
    if let (true, Some(dir)) = (with_presets, &lib) {
        cmd.arg("--import-presets").arg(dir);
    }
    let transport = TokioChildProcess::new(cmd).unwrap();
    let pid = transport.id();
    let client = ().serve(transport).await.unwrap();

    let tools = client.list_all_tools().await.unwrap();
    println!(
        "tools/list → {} 个：{}",
        tools.len(),
        tools
            .iter()
            .map(|t| t.name.as_ref())
            .collect::<Vec<_>>()
            .join(", ")
    );
    assert_eq!(tools.len(), alba_mcp::TOOL_NAMES.len());

    let r = client
        .call_tool(
            CallToolRequestParams::new("alba_presets_search").with_arguments(
                json!({"query": "HDR", "kind": "xmp", "limit": 3})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
        )
        .await
        .unwrap();
    let v = serde_json::to_value(&r).unwrap();
    let hits: Value = serde_json::from_str(v["content"][0]["text"].as_str().unwrap()).unwrap();
    println!(
        "alba_presets_search(HDR) → {} 条",
        hits.as_array().unwrap().len()
    );
    if with_presets {
        assert_eq!(hits.as_array().unwrap().len(), 3);
        assert!(hits[0]["name"].as_str().unwrap().contains("HDR"));
    }

    client.cancel().await.unwrap();
    // 子进程应随连接关闭退出
    if let Some(pid) = pid {
        let mut gone = false;
        for _ in 0..50 {
            let out = std::process::Command::new("tasklist")
                .args(["/FI", &format!("PID eq {pid}"), "/NH"])
                .output()
                .unwrap();
            if !String::from_utf8_lossy(&out.stdout).contains(&pid.to_string()) {
                gone = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        println!("子进程 {pid} 已退出：{gone}");
        assert!(gone, "alba-mcp 子进程没退出");
    }
    std::fs::remove_dir_all(&root).unwrap();
}
