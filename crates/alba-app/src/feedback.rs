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
    let mut result = String::new();
    let mut rest = line;
    while !rest.is_empty() {
        if let Some(prefix) = ["sk-", "ghp_", "gho_", "github_pat_", "AIza", "Bearer "]
            .into_iter()
            .find(|p| rest.starts_with(p))
        {
            result.push_str(prefix);
            rest = rest[prefix.len()..].trim_start();
            let end = rest
                .find(|c: char| {
                    c.is_whitespace() || matches!(c, '"' | '\'' | ',' | '}' | ';' | '&' | '，')
                })
                .unwrap_or(rest.len());
            result.push_str("[REDACTED]");
            rest = &rest[end..];
            continue;
        }
        let bytes = rest.as_bytes();
        let drive = bytes[0].is_ascii_alphabetic()
            && bytes.get(1) == Some(&b':')
            && matches!(bytes.get(2), Some(b'/' | b'\\'));
        let unix = rest.starts_with('/')
            && !rest.starts_with("//")
            && result.chars().last().is_none_or(|c| {
                c.is_whitespace() || matches!(c, '=' | '(' | ':' | '"' | '\'' | '：')
            });
        if drive || unix || rest.starts_with("\\\\") {
            let end = rest
                .find(['"', '\'', ',', '}', ';', ')', '，', '；', '\t'])
                .unwrap_or(rest.len());
            // 空格可以属于目录或文件名；已读到文件扩展名时保留后续诊断。
            let token = &rest[..end];
            let last_separator = token.rfind(['/', '\\']).unwrap_or(0);
            let end = token[last_separator..]
                .rfind('.')
                .and_then(|dot| {
                    let ext_start = last_separator + dot + 1;
                    let count = token[ext_start..]
                        .bytes()
                        .take_while(u8::is_ascii_alphanumeric)
                        .count();
                    let after = ext_start + count;
                    (count > 0 && token[after..].starts_with(char::is_whitespace)).then_some(after)
                })
                .unwrap_or(end);
            rest = &rest[end..];
            result.push_str("[REDACTED_PATH]");
            continue;
        }
        let c = rest.chars().next().unwrap();
        result.push(c);
        rest = &rest[c.len_utf8()..];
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
    let issue_title = format!(
        "{title_prefix} {}",
        sanitize_text(input.title.trim()).replace(['\r', '\n'], " ")
    );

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
        sanitize_text(&input.app_version),
        std::env::consts::OS,
        std::env::consts::ARCH,
        sanitize_text(&gpu_line)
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
    fn redacts_complete_paths_with_spaces() {
        assert_eq!(
            sanitize_text(
                r"C:\Users\Some Name\private.nef failed; /home/Some Name/private.nef failed"
            ),
            "[REDACTED_PATH] failed; [REDACTED_PATH] failed"
        );
    }
    #[test]
    fn redacts_api_keys_and_builds_valid_issue_url() {
        let bundle = build_feedback_bundle(&FeedbackInput {
            repo: "hj-smith/alba".into(),
            app_version: "0.1.0".into(),
            title: r"高光 sk-private sk-second, C:\Users\some name\a.jpg, /home/secret/a".into(),
            description: "使用 sk-1234567890abcdef 测试时遇到日志".into(),
            category: "bug".into(),
            adapter: None,
            active_recipe: None,
            tail_logs: vec!["Authorization: Bearer secret_token_xyz".into()],
        });
        assert_eq!(bundle.issue_title.matches("[REDACTED]").count(), 2);
        assert_eq!(bundle.issue_title.matches("[REDACTED_PATH]").count(), 2);
        for secret in ["private", "second", "some name", "secret"] {
            assert!(!bundle.prefilled_github_url.contains(secret));
        }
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
