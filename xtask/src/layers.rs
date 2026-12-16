//! 分层依赖门禁：依赖只能指向同层或更低层（L0 ← L1 ← … ← L5，apps 为 L6）。
//!
//! 层号写在各 crate 的 `[package.metadata.alba] layer = N`；xtask 本身是工具，不分层。
//! 另外 L0–L4 的核心 crate 不许直接依赖界面框架（无头核心是一等公民）。

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};
use serde_json::Value;

/// 核心层不许直接依赖的界面框架。
const GUI_CRATES: &[&str] = &["tauri", "wry", "tao", "egui", "eframe", "winit"];
/// 允许依赖界面框架的最低层（apps）。
const GUI_LAYER: u64 = 6;

#[derive(Debug)]
pub struct Package {
    pub name: String,
    pub layer: Option<u64>,
    /// （依赖包名, 是否是工作区内的路径依赖）
    pub deps: Vec<(String, bool)>,
}

pub fn run(root: &Path) -> Result<String> {
    let packages = read_packages(root)?;
    let problems = check(&packages);
    if !problems.is_empty() {
        bail!(
            "分层依赖违规 {} 处：\n  {}",
            problems.len(),
            problems.join("\n  ")
        );
    }
    let mut by_layer: BTreeMap<u64, Vec<&str>> = BTreeMap::new();
    for p in &packages {
        if let Some(layer) = p.layer {
            by_layer.entry(layer).or_default().push(&p.name);
        }
    }
    let parts: Vec<String> = by_layer
        .iter()
        .map(|(layer, names)| format!("L{layer} {}", names.join(" ")))
        .collect();
    Ok(format!(
        "{} 个 crate：{}",
        by_layer.values().map(Vec::len).sum::<usize>(),
        parts.join("；")
    ))
}

fn read_packages(root: &Path) -> Result<Vec<Package>> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let out = Command::new(cargo)
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(root)
        .output()
        .context("运行 cargo metadata")?;
    if !out.status.success() {
        bail!(
            "cargo metadata 失败：{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let meta: Value = serde_json::from_slice(&out.stdout).context("解析 cargo metadata")?;
    let packages = meta["packages"]
        .as_array()
        .context("cargo metadata 缺 packages")?;
    Ok(packages
        .iter()
        .map(|p| Package {
            name: p["name"].as_str().unwrap_or_default().to_owned(),
            layer: p["metadata"]["alba"]["layer"].as_u64(),
            deps: p["dependencies"]
                .as_array()
                .map(|deps| {
                    deps.iter()
                        .map(|d| {
                            (
                                d["name"].as_str().unwrap_or_default().to_owned(),
                                d.get("path").is_some(),
                            )
                        })
                        .collect()
                })
                .unwrap_or_default(),
        })
        .collect())
}

/// 返回全部违规（空 = 通过）。
pub fn check(packages: &[Package]) -> Vec<String> {
    let layers: BTreeMap<&str, Option<u64>> = packages
        .iter()
        .map(|p| (p.name.as_str(), p.layer))
        .collect();
    let mut problems = Vec::new();
    for p in packages {
        if p.name == "xtask" {
            continue;
        }
        let Some(own) = p.layer else {
            problems.push(format!(
                "{} 没写层号：在它的 Cargo.toml 加 [package.metadata.alba] layer = N",
                p.name
            ));
            continue;
        };
        for (dep, is_path) in &p.deps {
            if *is_path {
                match layers.get(dep.as_str()) {
                    Some(Some(dep_layer)) if *dep_layer > own => problems.push(format!(
                        "{} (L{own}) 依赖了更高层的 {dep} (L{dep_layer})",
                        p.name
                    )),
                    Some(None) if dep == "xtask" => {
                        problems.push(format!("{} 依赖了工具 crate xtask", p.name))
                    }
                    _ => {}
                }
            }
            if own < GUI_LAYER && GUI_CRATES.contains(&dep.as_str()) {
                problems.push(format!(
                    "{} (L{own}) 直接依赖界面框架 {dep}：界面只放在 apps（L{GUI_LAYER}）",
                    p.name
                ));
            }
        }
    }
    problems
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pkg(name: &str, layer: Option<u64>, deps: &[(&str, bool)]) -> Package {
        Package {
            name: name.into(),
            layer,
            deps: deps.iter().map(|(d, p)| (d.to_string(), *p)).collect(),
        }
    }

    #[test]
    fn downward_and_same_layer_deps_pass() {
        let packages = [
            pkg("alba-model", Some(0), &[("serde", false)]),
            pkg("alba-raw", Some(1), &[("alba-model", true)]),
            pkg("alba-gpu", Some(3), &[("alba-raw", true)]),
            pkg("alba-export", Some(3), &[("alba-gpu", true)]),
            pkg("xtask", None, &[("naga", false)]),
        ];
        assert!(check(&packages).is_empty());
    }

    #[test]
    fn upward_dep_missing_layer_and_gui_in_core_fail() {
        let packages = [
            pkg("alba-model", Some(0), &[("alba-pipeline", true)]),
            pkg("alba-pipeline", Some(2), &[("tauri", false)]),
            pkg("alba-new", None, &[]),
        ];
        let problems = check(&packages);
        assert_eq!(problems.len(), 3, "{problems:#?}");
        assert!(problems[0].contains("alba-model (L0) 依赖了更高层的 alba-pipeline (L2)"));
        assert!(problems[1].contains("tauri"));
        assert!(problems[2].contains("alba-new 没写层号"));
    }
}
