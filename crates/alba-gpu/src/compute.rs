//! WGSL 计算管线封装、行距对齐与二维安全分派辅助。

use alba_model::{AlbaError, Result};
use wgpu::util::DeviceExt;

use crate::GpuContext;

/// WebGPU / DX12 纹理拷贝强制行对齐字节数（256 B）。
pub const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;

/// 计算满足 `wgpu` 纹理拷贝 256 字节对齐的行跨度。
pub const fn aligned_bytes_per_row(unpadded_bytes_per_row: u32) -> u32 {
    let align = COPY_BYTES_PER_ROW_ALIGNMENT;
    unpadded_bytes_per_row.div_ceil(align) * align
}

/// 将 1D 工作项总数折叠进不超过 `65535 × 65535` 的安全 compute dispatch 网格。
pub const fn dispatch_grid_1d(element_count: u32, workgroup_size: u32) -> (u32, u32, u32) {
    if element_count == 0 || workgroup_size == 0 {
        return (0, 0, 0);
    }
    let groups = element_count.div_ceil(workgroup_size);
    const MAX_DIM: u32 = 65_535;
    if groups <= MAX_DIM {
        (groups, 1, 1)
    } else {
        (MAX_DIM, groups.div_ceil(MAX_DIM), 1)
    }
}

/// 带验证错误捕获的 WGSL 计算管线句柄。
pub struct ComputeKernel {
    pipeline: wgpu::ComputePipeline,
}

impl ComputeKernel {
    /// 编译 WGSL 并同步捕获所有校验错误，避免静默黑屏。
    pub fn compile(ctx: &GpuContext, label: &str, wgsl: &str, entry_point: &str) -> Result<Self> {
        pollster::block_on(Self::compile_async(ctx, label, wgsl, entry_point))
    }

    pub async fn compile_async(
        ctx: &GpuContext,
        label: &str,
        wgsl: &str,
        entry_point: &str,
    ) -> Result<Self> {
        let device = ctx.device();
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &module,
            entry_point: Some(entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        if let Some(err) = scope.pop().await {
            return Err(AlbaError::Render(format!(
                "编译计算着色器 {label} 失败：{err}"
            )));
        }
        Ok(Self { pipeline })
    }

    pub fn pipeline(&self) -> &wgpu::ComputePipeline {
        &self.pipeline
    }

    pub fn bind_group_layout(&self, index: u32) -> wgpu::BindGroupLayout {
        self.pipeline.get_bind_group_layout(index)
    }

    /// 执行一次简单的 storage-in -> storage-out 计算并同步读回结果（供测试与轻量算子使用）。
    pub fn run_storage_f32(&self, ctx: &GpuContext, input: &[f32]) -> Result<Vec<f32>> {
        if input.is_empty() {
            return Ok(Vec::new());
        }
        let device = ctx.device();
        let byte_len = std::mem::size_of_val(input) as u64;
        let src = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("alba-gpu-src"),
            contents: bytemuck::cast_slice(input),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dst = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("alba-gpu-dst"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("alba-gpu-readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("alba-gpu-bg"),
            layout: &self.bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dst.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("alba-gpu-enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let (x, y, z) = dispatch_grid_1d(input.len() as u32, 64);
            pass.dispatch_workgroups(x, y, z);
        }
        encoder.copy_buffer_to_buffer(&dst, 0, &readback, 0, byte_len);
        ctx.queue().submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        ctx.wait_idle()?;
        rx.recv()
            .map_err(|e| AlbaError::Render(format!("等待 GPU 读回通道失败：{e}")))?
            .map_err(|e| AlbaError::Render(format!("映射 GPU 读回缓冲失败：{e}")))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| AlbaError::Render(format!("读取 GPU 映射区失败：{e}")))?;
        let out: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        readback.unmap();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuConfig;

    #[test]
    fn alignment_and_grid_helpers_are_exact() {
        assert_eq!(aligned_bytes_per_row(1), 256);
        assert_eq!(aligned_bytes_per_row(256), 256);
        assert_eq!(aligned_bytes_per_row(257), 512);
        assert_eq!(dispatch_grid_1d(0, 64), (0, 0, 0));
        assert_eq!(dispatch_grid_1d(65, 64), (2, 1, 1));
        assert_eq!(dispatch_grid_1d(65_536 * 64, 64), (65_535, 2, 1));
    }

    #[test]
    fn real_gpu_exposure_gain_roundtrip() {
        let ctx = match GpuContext::new(GpuConfig::default()) {
            Ok(c) => c,
            Err(err) => panic!("本机 GPU 上下文初始化失败：{err}"),
        };
        assert!(!ctx.summary().name.is_empty());
        assert!(!ctx.health().is_lost());

        const WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(64)
fn exposure_plus_one_ev(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < arrayLength(&src)) {
        dst[idx] = src[idx] * 2.0;
    }
}
"#;
        let kernel = ComputeKernel::compile(&ctx, "exposure_test", WGSL, "exposure_plus_one_ev")
            .expect("WGSL 编译应成功");
        let input = vec![0.125_f32, 0.25, 0.5, 1.0, 2.5];
        let output = kernel
            .run_storage_f32(&ctx, &input)
            .expect("GPU 计算与读回应成功");
        assert_eq!(output, vec![0.25_f32, 0.5, 1.0, 2.0, 5.0]);
    }
}
