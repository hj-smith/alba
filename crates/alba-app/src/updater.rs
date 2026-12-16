//! GitHub Releases 自动更新清单解析与语义化版本比较（配套 `tauri-plugin-updater`）。

use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// 兼容 Tauri v2 `tauri-plugin-updater` 的 `latest.json` 清单。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseManifest {
    pub version: String,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub pub_date: String,
    #[serde(default)]
    pub platforms: BTreeMap<String, PlatformArtifact>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformArtifact {
    pub signature: String,
    pub url: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateCheckResult {
    pub current_version: String,
    pub latest_version: String,
    pub update_available: bool,
    pub notes: String,
    pub download_url: Option<String>,
}

/// 比较 `major.minor.patch` 语义化版本号（允许带 `v` 前缀）。
pub fn compare_semver(a: &str, b: &str) -> Ordering {
    let parse = |s: &str| -> (u64, u64, u64) {
        let core = s
            .trim()
            .trim_start_matches(['v', 'V'])
            .split('-')
            .next()
            .unwrap_or("");
        let mut parts = core.split('.').map(|p| p.parse::<u64>().unwrap_or(0));
        (
            parts.next().unwrap_or(0),
            parts.next().unwrap_or(0),
            parts.next().unwrap_or(0),
        )
    };
    parse(a).cmp(&parse(b))
}

impl ReleaseManifest {
    pub fn check_against(&self, current_version: &str, platform_key: &str) -> UpdateCheckResult {
        let update_available = compare_semver(&self.version, current_version) == Ordering::Greater;
        let download_url = self.platforms.get(platform_key).map(|p| p.url.clone());
        UpdateCheckResult {
            current_version: current_version.to_owned(),
            latest_version: self.version.clone(),
            update_available,
            notes: self.notes.clone(),
            download_url,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_comparison_and_manifest_check() {
        assert_eq!(compare_semver("v0.2.0", "0.1.9"), Ordering::Greater);
        assert_eq!(compare_semver("0.1.0", "v0.1.0"), Ordering::Equal);
        let manifest: ReleaseManifest = serde_json::from_str(
            r#"{
                "version": "0.2.0",
                "notes": "新增双系统蒸馏",
                "platforms": {
                    "windows-x86_64": { "signature": "sig", "url": "https://example.com/alba.msi.zip" }
                }
            }"#,
        )
        .unwrap();
        let res = manifest.check_against("0.1.0", "windows-x86_64");
        assert!(res.update_available);
        assert_eq!(
            res.download_url.as_deref(),
            Some("https://example.com/alba.msi.zip")
        );
    }
}
