//! Alba（晨曦）P0-03 Tauri v2 零拷贝画布 Spike 后端
//! 许可证：MIT OR Apache-2.0

use serde::{Deserialize, Serialize};
use std::time::Instant;

/// 前后端唯一共享显影着色器源码（与前端 WebGPU 加载同一份文件）
pub const SHARED_DEVELOP_WGSL: &str = include_str!("../../ui/shaders/alba_develop.wgsl");

/// 与 `shaders/alba_develop.wgsl` 完全对齐的 112 字节 Uniform 布局。
/// 滑块拖动只更新本结构体，严禁跨 IPC 传输像素。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DevelopUniforms {
    pub tone_a: [f32; 4],
    pub tone_b: [f32; 4],
    pub color_a: [f32; 4],
    pub view_a: [f32; 4],
    pub view_b: [f32; 4],
    pub loupe_a: [f32; 4],
    pub loupe_b: [f32; 4],
}

impl Default for DevelopUniforms {
    fn default() -> Self {
        Self {
            tone_a: [0.0, 0.0, 0.0, 0.0],
            tone_b: [0.0, 0.0, 0.0, 0.0],
            color_a: [0.0, 0.0, 0.0, 0.0],
            view_a: [1.0, 0.0, 0.0, 1.5],
            view_b: [1.6, 0.0, 0.0, -1.0],
            loupe_a: [0.0, 0.5, 0.5, 110.0],
            loupe_b: [1280.0, 800.0, 2048.0, 1365.0],
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ShaderValidationReport {
    pub valid: bool,
    pub uniform_bytes: usize,
    pub entry_points: Vec<String>,
    pub hlsl_sm51_ok: bool,
    pub hlsl_bytes: usize,
    pub elapsed_ms: f64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SystemProbe {
    pub app_name: &'static str,
    pub version: &'static str,
    pub license: &'static str,
    pub rust_edition: &'static str,
    pub target_os: &'static str,
    pub updater_configured: bool,
    pub updater_endpoint: &'static str,
    pub uniform_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedbackDraft {
    pub title: String,
    pub summary: String,
    pub include_recipe: bool,
    pub recipe_json: Option<String>,
    pub gpu_backend: String,
    pub fps_p95_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FeedbackBundleResult {
    pub issue_url_preview: String,
    pub payload_bytes: usize,
    pub sanitized_markdown: String,
}

/// 用 `naga 31` 验证共享 WGSL 的语法、类型安全与 Windows DX12 HLSL（SM 5.1）交叉翻译兼容性。
pub fn validate_wgsl_and_dx12(source: &str) -> ShaderValidationReport {
    let t0 = Instant::now();
    let module = match naga::front::wgsl::parse_str(source) {
        Ok(m) => m,
        Err(err) => {
            return ShaderValidationReport {
                valid: false,
                uniform_bytes: std::mem::size_of::<DevelopUniforms>(),
                entry_points: vec![],
                hlsl_sm51_ok: false,
                hlsl_bytes: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                error: Some(err.emit_to_string(source)),
            };
        }
    };

    let entry_points: Vec<String> = module
        .entry_points
        .iter()
        .map(|ep| format!("{:?}:{}", ep.stage, ep.name))
        .collect();

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = match validator.validate(&module) {
        Ok(i) => i,
        Err(err) => {
            return ShaderValidationReport {
                valid: false,
                uniform_bytes: std::mem::size_of::<DevelopUniforms>(),
                entry_points,
                hlsl_sm51_ok: false,
                hlsl_bytes: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                error: Some(err.emit_to_string(source)),
            };
        }
    };

    let mut hlsl_buf = String::new();
    let hlsl_options = naga::back::hlsl::Options {
        shader_model: naga::back::hlsl::ShaderModel::V5_1,
        ..Default::default()
    };
    let pipeline_options = naga::back::hlsl::PipelineOptions::default();
    let mut writer = naga::back::hlsl::Writer::new(&mut hlsl_buf, &hlsl_options, &pipeline_options);
    let (hlsl_ok, hlsl_err) = match writer.write(&module, &info, None) {
        Ok(_) => (true, None),
        Err(err) => (false, Some(err.to_string())),
    };

    ShaderValidationReport {
        valid: hlsl_ok,
        uniform_bytes: std::mem::size_of::<DevelopUniforms>(),
        entry_points,
        hlsl_sm51_ok: hlsl_ok,
        hlsl_bytes: hlsl_buf.len(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        error: hlsl_err,
    }
}

/// CPU f32 数学参考实现（与 `alba_develop.wgsl` 同步），用于回归测试对拍
#[allow(clippy::excessive_precision)]
pub mod cpu_oracle {
    pub fn signed_cbrt(x: f32) -> f32 {
        x.signum() * x.abs().cbrt()
    }

    pub fn linear_srgb_to_oklab(c: [f32; 3]) -> [f32; 3] {
        let l = 0.4122214708 * c[0] + 0.5363325363 * c[1] + 0.0514459929 * c[2];
        let m = 0.2119034982 * c[0] + 0.6806995451 * c[1] + 0.1073969566 * c[2];
        let s = 0.0883024619 * c[0] + 0.2817188376 * c[1] + 0.6299787005 * c[2];
        let l_ = signed_cbrt(l);
        let m_ = signed_cbrt(m);
        let s_ = signed_cbrt(s);
        [
            0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        ]
    }

    pub fn oklab_to_linear_srgb(lab: [f32; 3]) -> [f32; 3] {
        let l_ = lab[0] + 0.3963377774 * lab[1] + 0.2158037573 * lab[2];
        let m_ = lab[0] - 0.1055613458 * lab[1] - 0.0638541728 * lab[2];
        let s_ = lab[0] - 0.0894841775 * lab[1] - 1.2914855480 * lab[2];
        let l = l_ * l_ * l_;
        let m = m_ * m_ * m_;
        let s = s_ * s_ * s_;
        [
            4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
        ]
    }

    pub fn agx_tonemap(val_in: [f32; 3]) -> [f32; 3] {
        let v0 = [val_in[0].max(0.0), val_in[1].max(0.0), val_in[2].max(0.0)];
        let inset = [
            0.842479062253094 * v0[0] + 0.0784335999999992 * v0[1] + 0.0792237451477643 * v0[2],
            0.0423282422610123 * v0[0] + 0.878468636469772 * v0[1] + 0.0791661274605434 * v0[2],
            0.0423756549057051 * v0[0] + 0.0784336 * v0[1] + 0.879142973793104 * v0[2],
        ];
        let min_ev = -12.47393_f32;
        let max_ev = 4.026069_f32;
        let mut t = [0.0_f32; 3];
        for i in 0..3 {
            let x =
                ((inset[i].max(1e-6).log2().clamp(min_ev, max_ev)) - min_ev) / (max_ev - min_ev);
            let x2 = x * x;
            let x4 = x2 * x2;
            t[i] = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x
                + 0.4298 * x2
                + 0.1191 * x
                - 0.00232;
        }
        let out = [
            1.19687900512017 * t[0] - 0.0980208811401368 * t[1] - 0.0990297440797205 * t[2],
            -0.0528968517574562 * t[0] + 1.15190312990417 * t[1] - 0.0989611768448433 * t[2],
            -0.0529716355144438 * t[0] - 0.0980434501171241 * t[1] + 1.15107367264116 * t[2],
        ];
        [
            out[0].clamp(0.0, 1.0).powf(2.2),
            out[1].clamp(0.0, 1.0).powf(2.2),
            out[2].clamp(0.0, 1.0).powf(2.2),
        ]
    }
}

#[tauri::command]
fn validate_shared_wgsl() -> ShaderValidationReport {
    validate_wgsl_and_dx12(SHARED_DEVELOP_WGSL)
}

#[tauri::command]
fn get_system_probe() -> SystemProbe {
    SystemProbe {
        app_name: "Alba（晨曦）",
        version: env!("CARGO_PKG_VERSION"),
        license: "MIT OR Apache-2.0",
        rust_edition: "2024",
        target_os: std::env::consts::OS,
        updater_configured: true,
        updater_endpoint: "https://github.com/hj-smith/alba/releases/latest/download/latest.json",
        uniform_bytes: std::mem::size_of::<DevelopUniforms>(),
    }
}

#[tauri::command]
fn prepare_feedback_bundle(draft: FeedbackDraft) -> FeedbackBundleResult {
    let active_recipe = if draft.include_recipe {
        draft
            .recipe_json
            .as_deref()
            .and_then(|s| alba_model::AlbaEditRecipe::from_json(s).ok())
    } else {
        None
    };
    let bundle = alba_app::build_feedback_bundle(&alba_app::FeedbackInput {
        repo: "hj-smith/alba".into(),
        app_version: env!("CARGO_PKG_VERSION").into(),
        title: draft.title,
        description: format!(
            "{}\n\n- 渲染后端：{}\n- 交互帧时 p95：{:.2} ms",
            draft.summary.trim(),
            draft.gpu_backend,
            draft.fps_p95_ms
        ),
        category: "feedback".into(),
        adapter: None,
        active_recipe,
        tail_logs: Vec::new(),
    });
    FeedbackBundleResult {
        issue_url_preview: bundle.prefilled_github_url,
        payload_bytes: bundle.issue_body_markdown.len(),
        sanitized_markdown: bundle.issue_body_markdown,
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_updater::Builder::new().build())
        .invoke_handler(tauri::generate_handler![
            validate_shared_wgsl,
            get_system_probe,
            prepare_feedback_bundle
        ])
        .run(tauri::generate_context!())
        .expect("启动 Alba Tauri v2 壳失败");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_layout_is_112_bytes_and_16_aligned() {
        assert_eq!(std::mem::size_of::<DevelopUniforms>(), 112);
        assert_eq!(std::mem::size_of::<DevelopUniforms>() % 16, 0);
    }

    #[test]
    fn shared_wgsl_validates_and_translates_to_dx12_hlsl() {
        let report = validate_wgsl_and_dx12(SHARED_DEVELOP_WGSL);
        assert!(
            report.valid,
            "共享 WGSL 校验或 DX12 HLSL 翻译失败: {:?}",
            report.error
        );
        assert!(report.hlsl_sm51_ok);
        assert!(report.hlsl_bytes > 1000);
        assert!(report.entry_points.iter().any(|e| e.contains("vs_main")));
        assert!(report.entry_points.iter().any(|e| e.contains("fs_main")));
    }

    #[test]
    fn cpu_oracle_oklab_roundtrip_and_agx_monotonic() {
        let sample = [0.42_f32, 0.25, 0.14];
        let lab = cpu_oracle::linear_srgb_to_oklab(sample);
        let back = cpu_oracle::oklab_to_linear_srgb(lab);
        for i in 0..3 {
            assert!(
                (sample[i] - back[i]).abs() < 1e-5,
                "OkLab 往返误差超标: {} vs {}",
                sample[i],
                back[i]
            );
        }

        let low = cpu_oracle::agx_tonemap([0.18, 0.18, 0.18]);
        let high = cpu_oracle::agx_tonemap([2.0, 2.0, 2.0]);
        assert!(low[0] > 0.05 && low[0] < 0.5);
        assert!(high[0] > low[0] && high[0] <= 1.0);
    }
}
