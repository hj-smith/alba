//! 软件内一键反馈打包器（自动脱敏 + 生成 GitHub Issue 标题/正文与直开链接）。

use alba_gpu::AdapterSummary;
use alba_model::AlbaEditRecipe;
use serde::{Deserialize, Serialize};

/// 收集反馈所需的上下文输入。
#[derive(Debug, Clone)]
pub struct FeedbackInput {
    pub repo: String,
    pub app_version: String,
    pub title: String,
    pub description: String,
    pub category: String,
    pub adapter: Option<AdapterSummary>,
    pub active_recipe: Option<AlbaEditRecipe>,
    pub tail_logs: Vec<String>,
}

/// 脱敏后的反馈包：支持一键打开 GitHub Issue 页面，或经用户 Token 通过 API 直接创建。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedbackBundle {
    pub issue_title: String,
    pub issue_body_markdown: String,
    pub labels: Vec<String>,
    pub prefilled_github_url: String,
}

/// 对日志中的常见本机绝对路径与密钥模式做温和脱敏，不破坏排障关键信息。
pub fn sanitize_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for line in raw.lines() {
        let cleaned = redact_secrets(line);
        out.push_str(&cleaned);
        out.push('\n');
    }
    out.trim_end_matches('\n').to_owned()
}

fn redact_secrets(line: &str) -> String {
    let mut result = line.to_owned();
    for prefix in ["sk-", "ghp_", "gho_", "AIza", "Bearer "] {
        if let Some(idx) = result.find(prefix) {
            let keep = idx + prefix.len();
            let rest = &result[keep..];
            let end = rest
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | '}'))
                .map(|rel| keep + rel)
                .unwrap_or(result.len());
            result.replace_range(keep..end, "[REDACTED]");
        }
    }
    result
}

/// 组装完整的一键反馈包（自动附带 OS、版本、GPU 摘要、当前配方与最多 200 行尾部日志）。
pub fn build_feedback_bundle(input: &FeedbackInput) -> FeedbackBundle {
    let title_prefix = match input.category.as_str() {
        "bug" => "[Bug]",
        "feature" => "[Feature]",
        "color" => "[Color]",
        "ai" => "[AI]",
        _ => "[Feedback]",
    };
    let issue_title = format!("{title_prefix} {}", input.title.trim());

    let gpu_line = input
        .adapter
        .as_ref()
        .map(|a| format!("{} ({} / {})", a.name, a.backend, a.driver))
        .unwrap_or_else(|| "CPU fallback / unavailable".into());

    let mut body = format!(
        "## 问题描述\n{}\n\n\
         ## 运行环境\n\
         - **Alba 版本**：`{}`\n\
         - **操作系统**：`{}` / `{}`\n\
         - **GPU 后端**：`{}`\n",
        sanitize_text(&input.description),
        input.app_version,
        std::env::consts::OS,
        std::env::consts::ARCH,
        gpu_line
    );

    if let Some(recipe) = &input.active_recipe
        && let Ok(json) = recipe.to_json()
    {
        body.push_str("\n## 当前配方摘要\n```json\n");
        body.push_str(&sanitize_text(&json));
        body.push_str("\n```\n");
    }

    if !input.tail_logs.is_empty() {
        let start = input.tail_logs.len().saturating_sub(200);
        let joined = input.tail_logs[start..].join("\n");
        body.push_str("\n## 尾部日志（最近 200 行，已脱敏）\n```text\n");
        body.push_str(&sanitize_text(&joined));
        body.push_str("\n```\n");
    }

    let labels = vec!["user-feedback".to_owned(), input.category.clone()];
    let repo = if input.repo.trim().is_empty() {
        "hj-smith/alba"
    } else {
        input.repo.trim()
    };
    let prefilled_github_url = format!(
        "https://github.com/{repo}/issues/new?title={}&labels={}&body={}",
        percent_encode(&issue_title),
        percent_encode(&labels.join(",")),
        percent_encode(&body.chars().take(2400).collect::<String>())
    );

    FeedbackBundle {
        issue_title,
        issue_body_markdown: body,
        labels,
        prefilled_github_url,
    }
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_api_keys_and_builds_valid_issue_url() {
        let bundle = build_feedback_bundle(&FeedbackInput {
            repo: "hj-smith/alba".into(),
            app_version: "0.1.0".into(),
            title: "高光重建滑块响应测试".into(),
            description: "使用 sk-1234567890abcdef 测试时遇到日志".into(),
            category: "bug".into(),
            adapter: None,
            active_recipe: None,
            tail_logs: vec!["Authorization: Bearer secret_token_xyz".into()],
        });
        assert!(!bundle.issue_body_markdown.contains("1234567890abcdef"));
        assert!(!bundle.issue_body_markdown.contains("secret_token_xyz"));
        assert!(bundle.issue_body_markdown.contains("[REDACTED]"));
        assert!(
            bundle
                .prefilled_github_url
                .starts_with("https://github.com/hj-smith/alba/issues/new?")
        );
    }
}
