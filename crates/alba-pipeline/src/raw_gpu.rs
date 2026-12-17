//! 从打包 u16 到 GPU 工作底图。阶段之间只交换显存缓冲。
use crate::gpu_exec::Gpu;
use alba_color::{geometry::Opcode, matrix, sensor, tonemap};
use alba_model::{AlbaError, GlobalWhiteboxParams, Result, SensorFrame};
use glam::Vec3;
use rayon::prelude::*;
use wgpu::{self as w, BufferUsages as Usage, util::DeviceExt};

/// 按平面展开操作表。反向遍历回溯坐标，到源图后保留源端增益。
fn geometry(ops: &[Opcode]) -> Vec<f32> {
    let mut result = vec![0.; 4];
    let first = ops
        .iter()
        .position(|o| matches!(o, Opcode::Warp(_)))
        .unwrap_or(ops.len());
    for c in 0..3 {
        result[c] = result.len() as f32;
        for (i, op) in ops.iter().enumerate().rev() {
            match op {
                Opcode::Warp(w) => {
                    result.extend([10., 1., w.center.x, w.center.y]);
                    result.extend(w.coefficients[c.min(w.coefficients.len() - 1)])
                }
                Opcode::Gain(g) => {
                    if c < g.plane as usize || c - g.plane as usize >= g.planes as usize {
                        continue;
                    }
                    let channel = (c - g.plane as usize).min(g.channels - 1);
                    let [top, left, bottom, right] = g.area;
                    result.extend([
                        (14 + g.width * g.height) as f32,
                        if i < first { 0. } else { 2. },
                        left as f32,
                        top as f32,
                        right as f32,
                        bottom as f32,
                        g.pitch[1] as f32,
                        g.pitch[0] as f32,
                        g.width as f32,
                        g.height as f32,
                        g.origin.x,
                        g.origin.y,
                        g.spacing.x,
                        g.spacing.y,
                    ]);
                    result.extend(g.gains.chunks_exact(g.channels).map(|v| v[channel]));
                }
            }
        }
    }
    result[3] = result.len() as f32;
    result
}
/// 一次编译，可跨照片复用的传感器管线。
pub struct RawGpu<'a> {
    gpu: &'a Gpu,
    pipes: Vec<w::ComputePipeline>,
    pub highlight_strength: f32,
}
impl<'a> RawGpu<'a> {
    pub fn new(gpu: &'a Gpu) -> Result<Self> {
        let scope = gpu.device.push_error_scope(w::ErrorFilter::Validation);
        let module = gpu.device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Alba Sensor"),
            source: w::ShaderSource::Wgsl(include_str!("wgsl/raw.wgsl").into()),
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(AlbaError::Render(e.to_string()));
        }
        // 各入口独立编译，按原次序收集，避免首次代理串行等待八次 DX12 编译。
        let pipes = [
            "seeds",
            "propagate",
            "recover",
            "lowpass",
            "green",
            "demosaic",
            "preview",
            "working",
            "capture",
            "chroma_grid",
        ]
        .into_par_iter()
        .map(|name| {
            let scope = gpu.device.push_error_scope(w::ErrorFilter::Validation);
            let pipeline = gpu
                .device
                .create_compute_pipeline(&w::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: None,
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                });
            if let Some(e) = pollster::block_on(scope.pop()) {
                return Err(AlbaError::Render(e.to_string()));
            }
            Ok(pipeline)
        })
        .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            gpu,
            pipes,
            highlight_strength: 1.,
        })
    }
    /// 显影一帧或已切好的带邻域 CFA 块，返回工作域 RGBA32F。
    pub fn develop(
        &self,
        frame: &SensorFrame,
        params: &GlobalWhiteboxParams,
        t: f32,
        neutral: Vec3,
        ops: &[Opcode],
        half: bool,
    ) -> Result<w::Buffer> {
        self.develop_with_capture(frame, params, t, neutral, ops, half, true)
    }
    /// 显式细节锐化或极小缩略图可跳过捕获锐化，色彩标定不变。
    #[allow(clippy::too_many_arguments)]
    pub fn develop_with_capture(
        &self,
        frame: &SensorFrame,
        params: &GlobalWhiteboxParams,
        t: f32,
        neutral: Vec3,
        ops: &[Opcode],
        half: bool,
        sharpen: bool,
    ) -> Result<w::Buffer> {
        let (phase, white) = sensor::calibration(frame)?;
        let clip = sensor::clip_ratio(frame, white);
        let info = &frame.info;
        let (wb, m) = matrix::camera(
            info,
            params.temperature_k.unwrap_or(t),
            matrix::selected_neutral(info, params.temperature_k, params.tint, neutral),
        )?;
        let profile = crate::Profile::read(info)?;

        let (w, h) = (info.width, info.height);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let (ow, oh) = if half { (w / 2, h / 2) } else { (w, h) };
        let dev = &self.gpu.device;
        let bytes = if half {
            cw as u64 * ch as u64 * 16
        } else {
            w as u64 * h as u64 * 16
        };
        if bytes > dev.limits().max_storage_buffer_binding_size {
            return Err(AlbaError::Render(format!(
                "单张 CFA 中间层需要 {bytes} 字节，请分块"
            )));
        }
        let alloc = |size| {
            dev.create_buffer(&w::BufferDescriptor {
                label: None,
                size,
                usage: Usage::STORAGE | Usage::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let init = |contents: &[u8], usage| {
            dev.create_buffer_init(&w::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let data = init(bytemuck::cast_slice(&frame.data), Usage::STORAGE);
        let mut geo = geometry(if params.lens_correction { ops } else { &[] });
        geo.extend(profile.curve.iter().flatten());
        let calibration = crate::calibration::Calibration::read(
            info,
            params.temperature_k.unwrap_or(t),
            params.lens_correction && !ops.iter().any(|o| matches!(o, Opcode::Gain(_))),
        )?;
        let tables = calibration.append(&mut geo);
        let maps = init(bytemuck::cast_slice(&geo), Usage::STORAGE);
        let mut enc = dev.create_command_encoder(&Default::default());
        let mut run = |pipe: usize, x: u32, y: u32, radius: u32, bindings: &[(u32, &w::Buffer)]| {
            let p = [
                [
                    w as f32,
                    h as f32,
                    radius as f32,
                    params.highlight_reconstruction as u8 as f32
                        * self.highlight_strength.clamp(0., 1.),
                ],
                phase.0.map(|v| v as f32),
                info.black_level,
                white,
                wb.extend(sharpen as u8 as f32 * if half { 0.24 } else { 1.35 })
                    .to_array(),
                m.x_axis.extend(profile.gain).to_array(),
                m.y_axis.extend(profile.detail as u8 as f32).to_array(),
                m.z_axis
                    .extend(profile.camera_render as u8 as f32)
                    .to_array(),
                [ow as f32, oh as f32, clip, profile.curve.len() as f32],
                tables[0],
                tables[1],
                [
                    calibration.lens[0],
                    calibration.lens[1],
                    crate::capture::chroma_step(half) as f32,
                    crate::capture::variance_scale(info.iso.unwrap_or(250.), half),
                ],
            ];
            let mut uniforms = [[0.; 4]; 22];
            uniforms[..12].copy_from_slice(&p);
            uniforms[12] = tonemap::AGX;
            for (cols, mat) in uniforms[13..].as_chunks_mut::<3>().0.iter_mut().zip([
                tonemap::outset().inverse(),
                tonemap::inset().inverse(),
                matrix::srgb(),
            ]) {
                for (i, col) in cols.iter_mut().enumerate() {
                    *col = mat.col(i).extend(0.).to_array();
                }
            }
            let uniform = init(bytemuck::cast_slice(&uniforms), Usage::UNIFORM);
            let mut entries = vec![w::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }];
            entries.extend(bindings.iter().map(|&(binding, b)| w::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            }));
            let pipeline = &self.pipes[pipe];
            let group = dev.create_bind_group(&w::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(x.div_ceil(16), y.div_ceil(16), 1);
        };
        let mut a = alloc(bytes);
        let mut b = alloc(bytes);
        if params.highlight_reconstruction {
            run(0, cw, ch, 0, &[(1, &data), (3, &a)]);
            let mut r = 1;
            while r <= cw.max(ch) {
                run(1, cw, ch, r, &[(2, &a), (3, &b)]);
                std::mem::swap(&mut a, &mut b);
                r *= 2;
            }
        }
        if half {
            run(6, ow, oh, 0, &[(1, &data), (2, &a), (3, &b)]);
            std::mem::swap(&mut a, &mut b);
        } else {
            run(2, w, h, 0, &[(1, &data), (2, &a), (3, &b)]);
            run(3, w, h, 0, &[(2, &b), (3, &a)]);
            run(4, w, h, 0, &[(2, &a), (3, &b)]);
            run(5, w, h, 0, &[(2, &b), (3, &a)]);
        }
        if half && (cw != ow || ch != oh) {
            b = alloc(ow as u64 * oh as u64 * 16)
        }
        run(7, ow, oh, 0, &[(2, &a), (3, &b), (4, &maps)]);
        if profile.detail {
            if a.size() != b.size() {
                a = alloc(b.size());
            }
            let step = crate::capture::chroma_step(half) as u32;
            let (gw, gh) = (ow.div_ceil(step), oh.div_ceil(step));
            let grid = alloc(gw as u64 * gh as u64 * 16);
            run(9, gw, gh, 0, &[(2, &b), (3, &grid)]);
            run(8, ow, oh, 0, &[(2, &b), (3, &a), (4, &maps), (5, &grid)]);
            std::mem::swap(&mut a, &mut b);
        }
        self.gpu.queue.submit([enc.finish()]);
        Ok(b)
    }
}
