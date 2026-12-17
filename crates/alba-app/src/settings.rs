//! 用户设置持久化（向前/向后兼容 + 临时文件原子落盘，零防御锁死）。

use std::path::{Path, PathBuf};

use alba_model::{AlbaError, Extra, Result, ToneMapper};
use serde::{Deserialize, Serialize};

/// ISO 3664 昼夜中性灰画布背景主题（快捷键 `B` 瞬切）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackdropTheme {
    /// 静室暗房灰 `#1C1C1E`
    #[default]
    Darkroom,
    /// 日间 50% 中性灯箱灰 `#C8C8CC`
    DaylightNeutral,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiDensity {
    #[default]
    Comfortable,
    Compact,
}

/// Alba 全局用户配置。未知字段透传进 `extra`，绝不覆盖丢失。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AlbaSettings {
    pub schema_version: u32,
    pub backdrop: BackdropTheme,
    pub ui_density: UiDensity,
    pub default_tone_mapper: ToneMapper,
    pub vram_budget_mib: u64,
    /// 允许自动搜索本机已安装的通用 `.dcp` 相机配置文件
    pub enable_local_dcp: bool,
    pub extra_dcp_dirs: Vec<PathBuf>,
    /// 允许向用户显式配置的云端大模型发送压缩预览与局部裁片
    pub allow_cloud_vlm_vision: bool,
    /// 可选外部精修软件路径（如 Photoshop / PhotoCraft / RawTherapee）
    pub external_editor_path: Option<PathBuf>,
    /// 自动更新检查开关（GitHub Releases）
    pub auto_check_updates: bool,
    pub update_channel: String,
    pub github_repo: String,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for AlbaSettings {
    fn default() -> Self {
        Self {
            schema_version: 1,
            backdrop: BackdropTheme::Darkroom,
            ui_density: UiDensity::Comfortable,
            default_tone_mapper: ToneMapper::Agx,
            vram_budget_mib: 2048,
            enable_local_dcp: true,
            extra_dcp_dirs: Vec::new(),
            allow_cloud_vlm_vision: true,
            external_editor_path: None,
            auto_check_updates: true,
            update_channel: "stable".into(),
            github_repo: "hj-smith/alba".into(),
            extra: Extra::new(),
        }
    }
}

impl AlbaSettings {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(path).map_err(|e| AlbaError::io(path, e))?;
        Ok(serde_json::from_str(&text)?)
    }

    /// 原子落盘：写同目录 `.tmp` → `sync_all` → 重命名替换，绝不写坏配置。
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| AlbaError::io(parent, e))?;
        }
        let json = serde_json::to_string_pretty(self)?;
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "settings.json".into());
        let tmp = dir.join(format!(".{name}.{}.tmp", alba_catalog::new_id("cfg")));
        let res = (|| -> std::io::Result<()> {
            use std::io::Write as _;
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(json.as_bytes())?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&tmp, path)
        })();
        if let Err(e) = res {
            let _ = std::fs::remove_file(&tmp);
            return Err(AlbaError::io(path, e));
        }
        Ok(())
    }
}
