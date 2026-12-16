//! WGSL 静态校验：naga 解析 + 全量验证。DX12（HLSL/DXC）编译验证在 alba-gpu 落地后接入。

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use naga::valid::{Capabilities, ValidationFlags, Validator};

const SKIP_DIRS: &[&str] = &["target", ".git", "node_modules", ".venv", "dist"];

pub fn run(root: &Path) -> Result<String> {
    let mut files = Vec::new();
    collect_wgsl(root, &mut files)?;
    files.sort();
    if files.is_empty() {
        return Ok("0 个 .wgsl，工作区暂无着色器".into());
    }

    let mut errors = Vec::new();
    for path in &files {
        let source = std::fs::read_to_string(path)?;
        let shown = path
            .strip_prefix(root)
            .unwrap_or(path)
            .display()
            .to_string();
        let module = match naga::front::wgsl::parse_str(&source) {
            Ok(module) => module,
            Err(err) => {
                errors.push(err.emit_to_string_with_path(&source, &shown));
                continue;
            }
        };
        if let Err(err) =
            Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module)
        {
            errors.push(err.emit_to_string_with_path(&source, &shown));
        }
    }
    if !errors.is_empty() {
        bail!(
            "{} / {} 个 .wgsl 未通过：\n{}",
            errors.len(),
            files.len(),
            errors.join("\n")
        );
    }
    Ok(format!("{} 个 .wgsl 全部通过 naga 解析与验证", files.len()))
}

fn collect_wgsl(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            let name = entry.file_name();
            if !SKIP_DIRS.iter().any(|skip| name == *skip) {
                collect_wgsl(&path, out)?;
            }
        } else if path.extension().is_some_and(|ext| ext == "wgsl") {
            out.push(path);
        }
    }
    Ok(())
}
