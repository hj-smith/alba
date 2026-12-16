//! Alba（晨曦）L4 统一应用协调中枢。
//!
//! UI（`alba-desktop`）、无头命令行（`alba-cli`）、外部工具服务（`alba-mcp`）以及
//! 云端大模型编排（`alba-llm`）全部通过这里的统一命令注册表与事件总线驱动底层引擎。

pub mod calibrate;
pub mod commands;
pub mod dcp;
pub mod feedback;
pub mod settings;
pub mod updater;

pub use calibrate::{CalibrationSample, SliderCalibrationTable};
pub use commands::{AppCommand, AppEvent, CommandResponse, LogRingBuffer};
pub use dcp::{DcpProfile, discover_dcp_for_camera, parse_dcp_bytes, parse_dcp_file};
pub use feedback::{FeedbackBundle, FeedbackInput, build_feedback_bundle};
pub use settings::{AlbaSettings, BackdropTheme, UiDensity};
pub use updater::{ReleaseManifest, UpdateCheckResult, compare_semver};
