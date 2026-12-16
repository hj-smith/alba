//! Alba 线性工作底图与可反复执行的末段。
pub mod demosaic;
pub mod finish;
pub mod gpu_exec;
pub mod raw_gpu;

use alba_color::{
    geometry::{self, Opcode},
    matrix, sensor,
};
use alba_model::{GlobalWhiteboxParams, Result, SensorFrame};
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
    let mut m = sensor::normalize(frame, None)?;
    let (wb, mat) = matrix::camera(
        &frame.info,
        params.temperature_k.unwrap_or(t),
        matrix::selected_neutral(&frame.info, params.temperature_k, params.tint, neutral),
    )?;
    let phase = m.phase;
    let width = m.width;
    m.samples
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, s)| *s *= wb[phase.at(i % width, i / width)]);
    if params.highlight_reconstruction {
        demosaic::reconstruct(&mut m, 1.)
    }
    let mut rgb = if half {
        demosaic::preview(&m)
    } else {
        demosaic::rcd(&m)
    };
    let d = if half { 2 } else { 1 };
    if params.lens_correction && !ops.is_empty() {
        rgb = geometry::resample(&rgb, m.width / d, m.height / d, ops)
    }
    rgb.par_iter_mut().for_each(|v| *v = mat * *v);
    Ok(rgb)
}
