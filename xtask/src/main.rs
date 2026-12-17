//! Alba 工程检验工具。
//!
//! - `cargo xtask layers`     ：分层依赖门禁（每个 crate 在 Cargo.toml 写 `[package.metadata.alba] layer = N`）
//! - `cargo xtask shaders`    ：用 naga 解析并校验工作区内全部 `.wgsl`（含 DX12 HLSL SM5.1 翻译）
//! - `cargo xtask parity`     ：以 Release 精度运行 CPU f32 与 DX12/Vulkan GPU 数值对拍
//! - `cargo xtask ci --quick` ：fmt + clippy + layers + shaders + test，每项一行；失败只贴最后 40 行
//! - `cargo xtask ci`         ：在 quick 之上再跑 `cargo deny check licenses`

mod layers;
mod shaders;

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use anyhow::Result;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = workspace_root();
    let outcome = match args.first().map(String::as_str) {
        Some("layers") => layers::run(&root).map(|summary| println!("layers：通过（{summary}）")),
        Some("shaders") => {
            shaders::run(&root).map(|summary| println!("shaders：通过（{summary}）"))
        }
        Some("parity") => parity(&root),
        Some("ci") => ci(&root, args.iter().any(|a| a == "--quick")),
        _ => {
            eprintln!("用法：cargo xtask <layers | shaders | parity | ci [--quick]>");
            return ExitCode::from(2);
        }
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err:#}");
            ExitCode::FAILURE
        }
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask 位于工作区根目录下")
        .to_path_buf()
}

fn cargo() -> Command {
    Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()))
}

fn parity(root: &Path) -> Result<()> {
    let started = Instant::now();
    let status = cargo()
        .args([
            "test",
            "-p",
            "alba-pipeline",
            "--release",
            "--test",
            "parity",
        ])
        .current_dir(root)
        .status()?;
    if status.success() {
        println!(
            "parity：通过（CPU f32 vs GPU 全链路对拍，耗时 {:.1}s）",
            started.elapsed().as_secs_f32()
        );
        Ok(())
    } else {
        anyhow::bail!("parity 对拍失败（exit={status}）")
    }
}

enum Step {
    Cargo(&'static [&'static str]),
    Layers,
    Shaders,
}

fn ci(root: &Path, quick: bool) -> Result<()> {
    let mut steps: Vec<(&str, Step)> = vec![
        ("fmt", Step::Cargo(&["fmt", "--all", "--", "--check"])),
        (
            "clippy",
            Step::Cargo(&[
                "clippy",
                "--workspace",
                "--all-targets",
                "--quiet",
                "--",
                "-D",
                "warnings",
            ]),
        ),
        ("layers", Step::Layers),
        ("shaders", Step::Shaders),
        ("test", Step::Cargo(&["test", "--workspace", "--quiet"])),
    ];
    if !quick {
        steps.push(("deny", Step::Cargo(&["deny", "check", "licenses"])));
    }

    let mut failed = Vec::new();
    for (name, step) in steps {
        let started = Instant::now();
        let result: Result<String, String> = match step {
            Step::Cargo(args) => {
                let output = cargo().args(args).current_dir(root).output();
                match output {
                    Ok(out) if out.status.success() => Ok(String::new()),
                    Ok(out) => Err(format!(
                        "{}{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    )),
                    Err(err) => Err(format!("无法启动 cargo {}：{err}", args.join(" "))),
                }
            }
            Step::Layers => layers::run(root).map_err(|e| format!("{e:#}")),
            Step::Shaders => shaders::run(root).map_err(|e| format!("{e:#}")),
        };
        let secs = started.elapsed().as_secs_f32();
        match result {
            Ok(summary) if summary.is_empty() => println!("ok   {name:<8}{secs:>6.1}s"),
            Ok(summary) => println!("ok   {name:<8}{secs:>6.1}s  {summary}"),
            Err(log) => {
                println!("失败 {name:<8}{secs:>6.1}s");
                let lines: Vec<&str> = log.lines().collect();
                for line in &lines[lines.len().saturating_sub(40)..] {
                    println!("    {line}");
                }
                failed.push(name);
            }
        }
    }
    if failed.is_empty() {
        Ok(())
    } else {
        anyhow::bail!("ci 未通过：{}", failed.join("、"))
    }
}
