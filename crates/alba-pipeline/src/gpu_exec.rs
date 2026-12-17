//! 无窗口执行器，Windows 使用 DX12，其他平台使用 Vulkan。
use crate::finish::Finish;
use alba_color::lut::Cube;
use alba_model::{AlbaError, GlobalWhiteboxParams, Result};
use glam::Vec3;
use rayon::prelude::*;
use wgpu::{self as w, BufferUsages as Usage, util::DeviceExt};

pub const WGSL: &str = include_str!("wgsl/finish.wgsl");
fn error(e: impl std::fmt::Display) -> AlbaError {
    AlbaError::Render(e.to_string())
}
/// 可跨照片复用的设备与编译管线。
pub struct Gpu {
    pub info: w::AdapterInfo,
    pub device: w::Device,
    pub queue: w::Queue,
    pipeline: w::ComputePipeline,
}
impl Gpu {
    /// 严格模式，设备或管线创建失败返回原因，对拍禁止回退。
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::open())
    }
    async fn open() -> Result<Self> {
        let mut desc = w::InstanceDescriptor::new_without_display_handle();
        desc.backends = if cfg!(windows) {
            w::Backends::DX12
        } else {
            w::Backends::VULKAN
        };
        let instance = w::Instance::new(desc);
        let adapter = instance
            .request_adapter(&w::RequestAdapterOptions {
                power_preference: w::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(error)?;
        let info = adapter.get_info();
        let mut request = w::DeviceDescriptor::default();
        let caps = adapter.limits();
        request.required_limits.max_storage_buffer_binding_size =
            caps.max_storage_buffer_binding_size;
        request.required_limits.max_buffer_size = caps.max_buffer_size;
        let (device, queue) = adapter.request_device(&request).await.map_err(error)?;
        let errors = device.push_error_scope(w::ErrorFilter::Validation);
        let shader = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Alba finish"),
            source: w::ShaderSource::Wgsl(WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: Some("Alba finish"),
            layout: None,
            module: &shader,
            entry_point: Some("finish"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) = errors.pop().await {
            return Err(error(e));
        }
        Ok(Self {
            info,
            device,
            queue,
            pipeline,
        })
    }
    /// 单次上传底图、外观表与显示表，后续只写 uniform 和改变的控制点。
    pub fn cache<'a>(
        &'a self,
        input: &[[f32; 4]],
        look: Option<&'a Cube>,
        display: Option<&'a Cube>,
    ) -> Result<StageCache<'a>> {
        if input.is_empty()
            || std::mem::size_of_val(input) as u64
                > self.device.limits().max_storage_buffer_binding_size
        {
            return Err(error("工作底图为空或超过设备单块上限"));
        }
        let source = self
            .device
            .create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some("Linear Rec.2020"),
                contents: bytemuck::cast_slice(input),
                usage: Usage::STORAGE,
            });
        self.cache_buffer(&source, look, display)
    }
    /// 直接绑定 GPU 生成的 RGBA32F 工作底图。
    pub fn cache_buffer<'a>(
        &'a self,
        source: &w::Buffer,
        look: Option<&'a Cube>,
        display: Option<&'a Cube>,
    ) -> Result<StageCache<'a>> {
        self.output_stage(source, look, display, false)
    }

    /// JPEG 导出只回读每像素四字节，避免全幅 RGBA32F 的 PCIe 传输和 CPU 量化。
    pub fn render_rgba8<T>(
        &self,
        source: &w::Buffer,
        look: Option<&Cube>,
        global: &GlobalWhiteboxParams,
        strength: f32,
        convert: impl FnOnce(&[[u8; 4]]) -> T,
    ) -> Result<T> {
        let mut stage = self.output_stage(source, look, None, true)?;
        stage.dispatch(global, Vec3::ONE, strength)?;
        stage.read_bytes(|bytes| convert(bytemuck::cast_slice(bytes)))
    }

    fn output_stage<'a>(
        &'a self,
        source: &w::Buffer,
        look: Option<&'a Cube>,
        display: Option<&'a Cube>,
        packed: bool,
    ) -> Result<StageCache<'a>> {
        let bytes = source.size();
        let limit = self.device.limits().max_storage_buffer_binding_size;
        if bytes == 0
            || bytes > limit
            || [look, display]
                .into_iter()
                .flatten()
                .any(|c| c.values.len() as u64 * 16 > limit)
        {
            return Err(error(format!(
                "单块需要 {bytes} 字节，设备上限 {limit}，请分块"
            )));
        }
        let init = |contents: &[u8]| {
            self.device
                .create_buffer_init(&w::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: Usage::STORAGE,
                })
        };
        let table = |c: Option<&Cube>| {
            let values: Vec<_> = c
                .map(|c| c.values.iter().map(|v| v.extend(1.).to_array()).collect())
                .unwrap_or_else(|| vec![[0.; 4]]);
            init(bytemuck::cast_slice(&values))
        };
        let alloc = |size, usage| {
            self.device.create_buffer(&w::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };

        let output_size = if packed { bytes / 4 } else { bytes };
        let output = alloc(output_size, Usage::STORAGE | Usage::COPY_SRC);
        let readback = alloc(output_size, Usage::MAP_READ | Usage::COPY_DST);
        let params = alloc(42 * 16, Usage::UNIFORM | Usage::COPY_DST);
        let curves = alloc(65536, Usage::STORAGE | Usage::COPY_DST);
        let a = table(look);
        let b = table(display);
        let entries: Vec<_> = [source, &output, &params, &curves, &a, &b]
            .iter()
            .enumerate()
            .map(|(i, b)| w::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = self.device.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(StageCache {
            gpu: self,
            look,
            display,
            group,
            params,
            curves,
            output,
            readback,
            last: vec![],
            count: (bytes / 16) as u32,
        })
    }
    /// 等待已提交批次全部完成。
    pub fn wait(&self) -> Result<()> {
        self.device
            .poll(w::PollType::wait_indefinitely())
            .map_err(error)?;
        Ok(())
    }

    /// 同步读回任意 RGBA32F 显存缓冲（供缓存场景线性底图或串联局部后期算子使用）。
    pub fn read_buffer(&self, buffer: &w::Buffer) -> Result<Vec<[f32; 4]>> {
        let bytes = buffer.size();
        if bytes == 0 || !bytes.is_multiple_of(16) {
            return Err(error(format!("无效 RGBA32F 缓冲大小：{bytes}")));
        }
        let readback = self.device.create_buffer(&w::BufferDescriptor {
            label: Some("Alba Buffer Readback"),
            size: bytes,
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buffer, 0, &readback, 0, bytes);
        self.queue.submit([enc.finish()]);
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(w::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv().map_err(error)?.map_err(error)?;
        let v = {
            let range = slice.get_mapped_range().map_err(error)?;
            bytemuck::cast_slice::<u8, [f32; 4]>(&range)
                .par_iter()
                .with_min_len(65536)
                .copied()
                .collect()
        };
        readback.unmap();
        Ok(v)
    }
}
/// 绑定一张工作底图和两张表。可重复执行 finish。
pub struct StageCache<'a> {
    gpu: &'a Gpu,
    look: Option<&'a Cube>,
    display: Option<&'a Cube>,
    group: w::BindGroup,
    params: w::Buffer,
    curves: w::Buffer,
    pub output: w::Buffer,
    readback: w::Buffer,
    last: Vec<[f32; 2]>,
    count: u32,
}
impl StageCache<'_> {
    /// 只更新末段，结果保留在 output，可直接交给后续 GPU 绘制。
    pub fn dispatch(
        &mut self,
        global: &GlobalWhiteboxParams,
        balance: Vec3,
        strength: f32,
    ) -> Result<()> {
        let p = Finish {
            global,
            balance,
            look: self.look,
            strength,
            display: self.display,
        }
        .pack();
        if p.points.len() > 8192 {
            return Err(error("曲线控制点超过 8192"));
        }
        let gpu = self.gpu;
        gpu.queue
            .write_buffer(&self.params, 0, bytemuck::cast_slice(&p.u));
        if p.points != self.last {
            if !p.points.is_empty() {
                gpu.queue
                    .write_buffer(&self.curves, 0, bytemuck::cast_slice(&p.points))
            }
            self.last = p.points;
        }
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&gpu.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            let n = self.count.div_ceil(256);
            pass.dispatch_workgroups(n.min(65535), n.div_ceil(65535), 1);
        }
        gpu.queue.submit([enc.finish()]);
        Ok(())
    }
    /// 同步读回最近一帧，用于导出或数值对拍。
    pub fn read(&self) -> Result<Vec<[f32; 4]>> {
        self.read_with(|pixels| pixels.par_iter().with_min_len(65536).copied().collect())
    }
    /// 在映射有效期间转换，省去整帧 RGBA32F 主存副本。
    pub fn read_with<T>(&self, convert: impl FnOnce(&[[f32; 4]]) -> T) -> Result<T> {
        self.read_bytes(|bytes| convert(bytemuck::cast_slice(bytes)))
    }
    fn read_bytes<T>(&self, convert: impl FnOnce(&[u8]) -> T) -> Result<T> {
        let gpu = self.gpu;
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.output, 0, &self.readback, 0, self.output.size());
        gpu.queue.submit([enc.finish()]);
        let slice = self.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(w::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.wait()?;
        rx.recv().map_err(error)?.map_err(error)?;
        let v = {
            let range = slice.get_mapped_range().map_err(error)?;
            convert(&range)
        };
        self.readback.unmap();
        Ok(v)
    }
}
/// 自动后端，回退时可读取原因。
pub struct Engine {
    pub gpu: Option<Gpu>,
    pub fallback: Option<String>,
}
impl Engine {
    pub fn auto() -> Self {
        match Gpu::new() {
            Ok(gpu) => Self {
                gpu: Some(gpu),
                fallback: None,
            },
            Err(e) => Self {
                gpu: None,
                fallback: Some(e.to_string()),
            },
        }
    }
    /// 单帧从 CFA 到显示输出。连续拖动时应持有 RawGpu 和 StageCache。
    pub fn from_sensor(
        &mut self,
        frame: &alba_model::SensorFrame,
        f: &Finish<'_>,
        t: f32,
        neutral: Vec3,
        ops: &[alba_color::geometry::Opcode],
        half: bool,
    ) -> Result<Vec<[f32; 4]>> {
        if let Some(gpu) = &self.gpu {
            let run = || -> Result<_> {
                let raw = crate::raw_gpu::RawGpu::new(gpu)?;
                let buf = raw.develop(frame, f.global, t, neutral, ops, half)?;
                let mut stage = gpu.cache_buffer(&buf, f.look, f.display)?;
                stage.dispatch(f.global, f.balance, f.strength)?;
                stage.read()
            };
            match run() {
                Ok(out) => return Ok(out),
                Err(e) => self.fallback = Some(e.to_string()),
            }
        }
        let rgb = crate::develop(frame, f.global, t, neutral, ops, half)?;
        let tile: Vec<_> = rgb.into_iter().map(|v| v.extend(1.).to_array()).collect();
        Ok(f.cpu(&tile))
    }
    /// 大图逐块执行，GPU 不可用时用相同参数执行 CPU 路径。
    pub fn render(&mut self, f: &Finish<'_>, input: &[[f32; 4]]) -> Vec<[f32; 4]> {
        let Some(gpu) = &self.gpu else {
            return f.cpu(input);
        };
        let mut out = Vec::with_capacity(input.len());
        for tile in input.chunks(4096 * 1024) {
            let result = gpu.cache(tile, f.look, f.display).and_then(|mut c| {
                c.dispatch(f.global, f.balance, f.strength)?;
                c.read()
            });
            match result {
                Ok(rgb) => out.extend(rgb),
                Err(e) => {
                    self.fallback = Some(e.to_string());
                    return f.cpu(input);
                }
            }
        }
        out
    }
}
