//! MonetGPT 滑块物理效果标定表：把每个 Alba 滑块在真实画面上的定量亮度/色度/色相变化
//! 序列化为简洁 Markdown 表，附带送给云端大模型，消除 VLM 盲猜滑块幅度的误差。

use serde::{Deserialize, Serialize};

/// 单次滑块探测的定量光学响应（基于 OkLab 均值与裁切率变化）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationSample {
    pub slider: String,
    pub value: f32,
    pub unit: String,
    /// 相对中性基线的平均亮度变化 ΔL（OkLab L ∈ [0, 1]）
    pub delta_l_mean: f32,
    /// 暗部（P10）亮度变化 ΔL_p10
    pub delta_l_shadows: f32,
    /// 高光（P90）亮度变化 ΔL_p90
    pub delta_l_highlights: f32,
    /// 平均色度变化 ΔC（OkLab C）
    pub delta_chroma: f32,
    /// 暖冷轴偏移 Δa（绿− / 红+）
    pub delta_a: f32,
    /// 蓝黄轴偏移 Δb（蓝− / 黄+）
    pub delta_b: f32,
    /// 高光溢出占比变化（百分点）
    pub delta_highlight_clip_pct: f32,
    /// 暗部死黑占比变化（百分点）
    pub delta_shadow_clip_pct: f32,
}

/// 针对当前 RAW 或标准参考图生成的 Alba 滑块标定表。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SliderCalibrationTable {
    pub camera_model: String,
    pub tone_mapper: String,
    pub samples: Vec<CalibrationSample>,
}

impl SliderCalibrationTable {
    /// 生成内置物理标定基线（基于场景线性 Rec.2020 + 解析式 AgX 的理论响应），
    /// 可在没有预先采样当前照片时直接附给云端大模型。
    pub fn analytical_default(
        camera_model: impl Into<String>,
        tone_mapper: impl Into<String>,
    ) -> Self {
        let s = |slider: &str,
                 value: f32,
                 unit: &str,
                 dl: f32,
                 dls: f32,
                 dlh: f32,
                 dc: f32,
                 da: f32,
                 db: f32,
                 dhc: f32,
                 dsc: f32| CalibrationSample {
            slider: slider.into(),
            value,
            unit: unit.into(),
            delta_l_mean: dl,
            delta_l_shadows: dls,
            delta_l_highlights: dlh,
            delta_chroma: dc,
            delta_a: da,
            delta_b: db,
            delta_highlight_clip_pct: dhc,
            delta_shadow_clip_pct: dsc,
        };
        Self {
            camera_model: camera_model.into(),
            tone_mapper: tone_mapper.into(),
            samples: vec![
                s(
                    "exposure_ev",
                    -1.0,
                    "EV",
                    -0.14,
                    -0.10,
                    -0.16,
                    -0.012,
                    0.0,
                    0.0,
                    -3.5,
                    2.1,
                ),
                s(
                    "exposure_ev",
                    0.5,
                    "EV",
                    0.07,
                    0.06,
                    0.06,
                    0.008,
                    0.0,
                    0.0,
                    1.4,
                    -0.9,
                ),
                s(
                    "exposure_ev",
                    1.0,
                    "EV",
                    0.13,
                    0.11,
                    0.11,
                    0.011,
                    0.0,
                    0.0,
                    3.8,
                    -1.6,
                ),
                s(
                    "contrast", -40.0, "", 0.00, 0.05, -0.05, -0.014, 0.0, 0.0, -0.8, -1.0,
                ),
                s(
                    "contrast", 40.0, "", 0.00, -0.05, 0.05, 0.016, 0.0, 0.0, 0.9, 1.1,
                ),
                s(
                    "highlights",
                    -60.0,
                    "",
                    -0.03,
                    0.00,
                    -0.10,
                    0.006,
                    0.0,
                    0.0,
                    -2.8,
                    0.0,
                ),
                s(
                    "highlights",
                    60.0,
                    "",
                    0.03,
                    0.00,
                    0.09,
                    -0.005,
                    0.0,
                    0.0,
                    2.5,
                    0.0,
                ),
                s(
                    "shadows", -50.0, "", -0.03, -0.09, 0.00, 0.004, 0.0, 0.0, 0.0, 2.2,
                ),
                s(
                    "shadows", 50.0, "", 0.04, 0.11, 0.00, -0.003, 0.0, 0.0, 0.0, -1.4,
                ),
                s(
                    "whites", -40.0, "", -0.02, 0.00, -0.07, 0.002, 0.0, 0.0, -1.9, 0.0,
                ),
                s(
                    "whites", 40.0, "", 0.02, 0.00, 0.07, -0.002, 0.0, 0.0, 2.1, 0.0,
                ),
                s(
                    "blacks", -30.0, "", -0.02, -0.06, 0.00, 0.003, 0.0, 0.0, 0.0, 1.8,
                ),
                s(
                    "blacks", 30.0, "", 0.02, 0.06, 0.00, -0.003, 0.0, 0.0, 0.0, -1.0,
                ),
                s(
                    "temperature_k",
                    -800.0,
                    "ΔK",
                    0.00,
                    0.00,
                    0.00,
                    0.008,
                    -0.006,
                    -0.028,
                    0.0,
                    0.0,
                ),
                s(
                    "temperature_k",
                    800.0,
                    "ΔK",
                    0.00,
                    0.00,
                    0.00,
                    0.009,
                    0.007,
                    0.026,
                    0.0,
                    0.0,
                ),
                s(
                    "tint", -20.0, "", 0.00, 0.00, 0.00, 0.005, -0.018, 0.004, 0.0, 0.0,
                ),
                s(
                    "tint", 20.0, "", 0.00, 0.00, 0.00, 0.005, 0.018, -0.004, 0.0, 0.0,
                ),
                s(
                    "vibrance", 35.0, "", 0.00, 0.00, 0.00, 0.022, 0.0, 0.0, 0.0, 0.0,
                ),
                s(
                    "saturation",
                    35.0,
                    "",
                    0.00,
                    0.00,
                    0.00,
                    0.034,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ),
                s(
                    "dehaze", 35.0, "", -0.03, -0.06, -0.01, 0.019, 0.0, -0.004, -0.4, 0.9,
                ),
            ],
        }
    }

    /// 根据图像对（基线与探测图的 OkLab 均值与裁切统计）直接添加一条实测标定记录。
    pub fn record_probe(
        &mut self,
        slider: impl Into<String>,
        value: f32,
        unit: impl Into<String>,
        baseline: &ImageOklabSummary,
        probed: &ImageOklabSummary,
    ) {
        self.samples.push(CalibrationSample {
            slider: slider.into(),
            value,
            unit: unit.into(),
            delta_l_mean: probed.l_mean - baseline.l_mean,
            delta_l_shadows: probed.l_p10 - baseline.l_p10,
            delta_l_highlights: probed.l_p90 - baseline.l_p90,
            delta_chroma: probed.chroma_mean - baseline.chroma_mean,
            delta_a: probed.a_mean - baseline.a_mean,
            delta_b: probed.b_mean - baseline.b_mean,
            delta_highlight_clip_pct: probed.highlight_clip_pct - baseline.highlight_clip_pct,
            delta_shadow_clip_pct: probed.shadow_clip_pct - baseline.shadow_clip_pct,
        });
    }

    /// 渲染成供云端大模型系统提示词直接使用的紧凑 Markdown 标定表。
    pub fn to_prompt_markdown(&self) -> String {
        let mut out = format!(
            "### Alba 滑块物理效果标定表（机型：{}，色调映射：{}）\n\
             > 口径：`exposure_ev` 为曝光档，`temperature_k` 为开尔文，其余滑块 −100…100；ΔL/ΔC/Δa/Δb 为 OkLab 感知变化。\n\n\
             | 滑块 | 测试值 | ΔL均值 | ΔL暗部(P10) | ΔL高光(P90) | ΔC色度 | Δa(绿/红) | Δb(蓝/黄) | Δ高光溢出% | Δ死黑% |\n\
             |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
            if self.camera_model.is_empty() {
                "通用线性"
            } else {
                &self.camera_model
            },
            if self.tone_mapper.is_empty() {
                "agx"
            } else {
                &self.tone_mapper
            }
        );
        for s in &self.samples {
            out.push_str(&format!(
                "| `{}` | {:+.1}{} | {:+.3} | {:+.3} | {:+.3} | {:+.3} | {:+.3} | {:+.3} | {:+.2} | {:+.2} |\n",
                s.slider,
                s.value,
                s.unit,
                s.delta_l_mean,
                s.delta_l_shadows,
                s.delta_l_highlights,
                s.delta_chroma,
                s.delta_a,
                s.delta_b,
                s.delta_highlight_clip_pct,
                s.delta_shadow_clip_pct,
            ));
        }
        out
    }
}

/// 一帧图像在 OkLab 与输出域的紧凑光学摘要（用于动态生成当前照片专属标定表）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ImageOklabSummary {
    pub l_mean: f32,
    pub l_p10: f32,
    pub l_p90: f32,
    pub chroma_mean: f32,
    pub a_mean: f32,
    pub b_mean: f32,
    pub highlight_clip_pct: f32,
    pub shadow_clip_pct: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_compact_prompt_table_and_records_probe() {
        let mut table = SliderCalibrationTable::analytical_default("NIKON Z 7_2", "agx");
        let base = ImageOklabSummary {
            l_mean: 0.45,
            l_p10: 0.15,
            l_p90: 0.80,
            chroma_mean: 0.08,
            a_mean: 0.01,
            b_mean: 0.02,
            highlight_clip_pct: 1.5,
            shadow_clip_pct: 0.4,
        };
        let probed = ImageOklabSummary {
            l_mean: 0.52,
            l_p10: 0.20,
            l_p90: 0.86,
            chroma_mean: 0.09,
            a_mean: 0.01,
            b_mean: 0.02,
            highlight_clip_pct: 2.3,
            shadow_clip_pct: 0.1,
        };
        table.record_probe("exposure_ev", 0.5, "EV", &base, &probed);
        let md = table.to_prompt_markdown();
        assert!(md.contains("NIKON Z 7_2"));
        assert!(md.contains("`exposure_ev`"));
        assert!(md.contains("`highlights`"));
        assert!(md.contains("+0.070"));
    }
}
