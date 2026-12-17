//! Alba 线性工作底图与可反复执行的末段。
mod calibration;
pub use calibration::nikon_zoom_warp;
mod capture;
pub mod demosaic;
pub mod finish;
pub mod gpu_exec;
pub mod raw_gpu;

use alba_color::{
    geometry::{self, Opcode},
    matrix, sensor,
};
use alba_model::{AlbaError, GlobalWhiteboxParams, RawInfo, Result, SensorFrame};
use glam::Vec3;
use rayon::prelude::*;

/// 传感器到工作域。t 为标定色温（K），neutral 为所选相机域中性点。
/// 改曝光、曲线、色轮和 LUT 不需要重建此底图。
pub fn develop(
    frame: &SensorFrame,
    params: &GlobalWhiteboxParams,
    t: f32,
    neutral: Vec3,
    ops: &[Opcode],
    half: bool,
) -> Result<Vec<Vec3>> {
    develop_with_capture(frame, params, t, neutral, ops, half, true)
}
/// 显式细节锐化或极小缩略图可跳过捕获锐化，色彩标定不变。
#[allow(clippy::too_many_arguments)]
pub fn develop_with_capture(
    frame: &SensorFrame,
    params: &GlobalWhiteboxParams,
    t: f32,
    neutral: Vec3,
    ops: &[Opcode],
    half: bool,
    sharpen: bool,
) -> Result<Vec<Vec3>> {
    let profile = Profile::read(&frame.info)?;
    let (wb, mat) = matrix::camera(
        &frame.info,
        params.temperature_k.unwrap_or(t),
        matrix::selected_neutral(&frame.info, params.temperature_k, params.tint, neutral),
    )?;
    let mut rgb = if half && !params.highlight_reconstruction {
        demosaic::direct_preview(frame, wb)?
    } else {
        let mut m = sensor::normalize(frame, None)?;
        let phase = m.phase;
        let width = m.width;
        m.samples
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, s)| *s *= wb[phase.at(i % width, i / width)]);
        if params.highlight_reconstruction {
            demosaic::reconstruct_with_wb(&mut m, wb, 1.)
        }
        if half {
            demosaic::preview(&m)
        } else {
            demosaic::rcd(&m)
        }
    };
    let d = if half { 2 } else { 1 };
    if params.lens_correction && !ops.is_empty() {
        rgb = geometry::resample(
            &rgb,
            frame.info.width as usize / d,
            frame.info.height as usize / d,
            ops,
        )
    }
    let calibration = calibration::Calibration::read(
        &frame.info,
        params.temperature_k.unwrap_or(t),
        params.lens_correction && !ops.iter().any(|o| matches!(o, Opcode::Gain(_))),
    )?;
    let w = frame.info.width as usize / d;
    let h = frame.info.height as usize / d;
    rgb.par_iter_mut().for_each(|v| *v = mat * *v);
    if profile.detail {
        rgb = capture::filter(&rgb, w, frame.info.iso.unwrap_or(250.), half, sharpen);
    }
    rgb.par_iter_mut().enumerate().for_each(|(i, v)| {
        *v = calibration.apply(*v * profile.gain, i, w, h, &profile);
    });
    Ok(rgb)
}

/// 相机基线与 DCP 补偿相加，曲线在工作域执行，不改写原码值和用户曝光。
struct Profile {
    gain: f32,
    detail: bool,
    camera_render: bool,
    curve: Vec<[f32; 2]>,
}

impl Profile {
    fn read(info: &RawInfo) -> Result<Self> {
        let ev = |key: &str| {
            info.extra
                .get(key)
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
        };
        let baseline = ev("baseline_exposure_ev").unwrap_or_else(|| {
            // Z 7II 的 NEF 缺少 DNG BaselineExposure，采用该机型直出对照的曝光差。
            if info.model == "NIKON Z 7_2" && info.extra.contains_key("dcp_camera_render") {
                0.20
            } else if info.model == "NIKON Z 7_2"
                && !info.extra.contains_key("dcp_baseline_exposure_ev")
            {
                0.6
            } else {
                0.
            }
        });
        let gain = (baseline
            + ev("dcp_baseline_exposure_ev").unwrap_or(0.)
            + ev("capture_compensation_ev").unwrap_or(0.))
        .exp2();
        let mut curve = Vec::new();
        if let Some(value) = info.extra.get("dcp_tone_curve") {
            let invalid =
                || AlbaError::Decode("dcp_tone_curve 需要按输入递增的 [x,y] 控制点".into());
            for point in value.as_array().ok_or_else(invalid)? {
                let pair = point
                    .as_array()
                    .filter(|p| p.len() == 2)
                    .ok_or_else(invalid)?;
                let x = pair[0].as_f64().ok_or_else(invalid)? as f32;
                let y = pair[1].as_f64().ok_or_else(invalid)? as f32;
                if curve.last().is_some_and(|p: &[f32; 2]| p[0] >= x) {
                    return Err(invalid());
                }
                curve.push([x, y]);
            }
        }
        Ok(Self {
            gain,
            curve,
            detail: info.extra.contains_key("capture_detail")
                || info.extra.contains_key("capture_compensation_ev"),
            camera_render: info.extra.contains_key("dcp_camera_render"),
        })
    }
}
