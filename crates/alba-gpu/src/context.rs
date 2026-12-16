//! GPU 设备初始化、适配器择优与掉卡健康监测。

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use alba_model::{AlbaError, Result};
use serde::{Deserialize, Serialize};

/// 后端选择偏好。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuBackendPreference {
    /// Windows 默认 DX12（失败再试 Vulkan），其余平台优先 Vulkan/Metal。
    #[default]
    Auto,
    Dx12,
    Vulkan,
}

/// GPU 上下文初始化配置。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuConfig {
    pub backend: GpuBackendPreference,
    /// 允许回退到软件适配器（如 WARP），无独立显卡测试环境可用。
    pub allow_software_fallback: bool,
    /// 为本机其他 AI 任务保留显存礼让：Alba 自身显存预算上限（字节）。
    pub vram_budget_bytes: u64,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            backend: GpuBackendPreference::Auto,
            allow_software_fallback: true,
            // 默认 2 GiB 硬预算：足够 45–100 MP 代理与画布 60fps，且对 24 GB 显卡上的本地推理完全友好。
            vram_budget_bytes: 2 * 1024 * 1024 * 1024,
        }
    }
}

/// 显卡摘要信息（可序列化给 UI / CLI / MCP 诊断）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterSummary {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub device_type: String,
    pub backend: String,
    pub driver: String,
    pub driver_info: String,
    pub max_texture_dimension_2d: u32,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
}

/// 设备实时健康态：供上层轮询或掉卡触发无感重建。
#[derive(Debug, Default)]
pub struct DeviceHealth {
    lost: AtomicBool,
    error_count: AtomicU64,
    last_error: Mutex<Option<String>>,
}

impl DeviceHealth {
    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    pub fn error_count(&self) -> u64 {
        self.error_count.load(Ordering::Relaxed)
    }

    pub fn last_error(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|g| g.clone())
    }

    pub fn mark_lost(&self, reason: impl Into<String>) {
        self.lost.store(true, Ordering::Release);
        self.record_error(reason);
    }

    pub fn record_error(&self, reason: impl Into<String>) {
        self.error_count.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = Some(reason.into());
        }
    }

    pub fn reset(&self) {
        self.lost.store(false, Ordering::Release);
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = None;
        }
    }
}

/// 统一的 `wgpu` 上下文，可在显影管线、直方图计算与预览导出之间复用。
pub struct GpuContext {
    config: GpuConfig,
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    summary: AdapterSummary,
    health: Arc<DeviceHealth>,
    generation: u64,
}

impl GpuContext {
    /// 同步初始化 GPU 上下文。
    pub fn new(config: GpuConfig) -> Result<Self> {
        pollster::block_on(Self::new_async(config))
    }

    /// 异步初始化 GPU 上下文，按独显优先、安全回退原则选择适配器。
    pub async fn new_async(config: GpuConfig) -> Result<Self> {
        let backends = match config.backend {
            GpuBackendPreference::Auto => {
                if cfg!(windows) {
                    wgpu::Backends::DX12 | wgpu::Backends::VULKAN
                } else {
                    wgpu::Backends::PRIMARY
                }
            }
            GpuBackendPreference::Dx12 => wgpu::Backends::DX12,
            GpuBackendPreference::Vulkan => wgpu::Backends::VULKAN,
        };

        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = backends;
        let instance = wgpu::Instance::new(instance_desc);

        let adapter = select_best_adapter(&instance, config.allow_software_fallback).await?;
        let (device, queue, summary, health) = create_device(&adapter).await?;

        Ok(Self {
            config,
            instance,
            adapter,
            device,
            queue,
            summary,
            health,
            generation: 1,
        })
    }

    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }

    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn summary(&self) -> &AdapterSummary {
        &self.summary
    }

    pub fn health(&self) -> &Arc<DeviceHealth> {
        &self.health
    }

    pub fn config(&self) -> &GpuConfig {
        &self.config
    }

    /// 设备代数（每次掉卡恢复递增，上层据此失效旧句柄并重传纹理）。
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// 若设备掉卡则立即自动重建；健康时为空操作并返回 `false`。
    pub fn recover_if_lost(&mut self) -> Result<bool> {
        if !self.health.is_lost() {
            return Ok(false);
        }
        pollster::block_on(self.recover_async())?;
        Ok(true)
    }

    /// 强制重建设备与队列（如驱动 TDR 恢复后）。
    pub async fn recover_async(&mut self) -> Result<()> {
        let adapter =
            select_best_adapter(&self.instance, self.config.allow_software_fallback).await?;
        let (device, queue, summary, health) = create_device(&adapter).await?;
        self.adapter = adapter;
        self.device = device;
        self.queue = queue;
        self.summary = summary;
        self.health = health;
        self.generation += 1;
        Ok(())
    }

    /// 等待已提交命令完成。
    pub fn wait_idle(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| AlbaError::Render(format!("GPU 同步等待失败：{e}")))?;
        Ok(())
    }
}

async fn select_best_adapter(
    instance: &wgpu::Instance,
    allow_software_fallback: bool,
) -> Result<wgpu::Adapter> {
    let preferred = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        })
        .await;

    if let Ok(adapter) = preferred {
        return Ok(adapter);
    }

    if allow_software_fallback {
        return instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                ..Default::default()
            })
            .await
            .map_err(|e| AlbaError::Render(format!("无可用硬件或软件 GPU 适配器：{e}")));
    }

    Err(AlbaError::Render("未找到符合条件的硬件 GPU 适配器".into()))
}

async fn create_device(
    adapter: &wgpu::Adapter,
) -> Result<(wgpu::Device, wgpu::Queue, AdapterSummary, Arc<DeviceHealth>)> {
    let info = adapter.get_info();
    let adapter_limits = adapter.limits();
    let desc = wgpu::DeviceDescriptor {
        label: Some("Alba GPU Device"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter_limits.clone(),
        ..Default::default()
    };
    let (device, queue) = adapter
        .request_device(&desc)
        .await
        .map_err(|e| AlbaError::Render(format!("创建 GPU 设备失败：{e}")))?;

    let health = Arc::new(DeviceHealth::default());
    let err_health = Arc::clone(&health);
    device.on_uncaptured_error(Arc::new(move |err| {
        let msg = format!("{err}");
        if matches!(err, wgpu::Error::OutOfMemory { .. }) {
            err_health.mark_lost(msg);
        } else {
            err_health.record_error(msg);
        }
    }));

    let lost_health = Arc::clone(&health);
    device.set_device_lost_callback(move |reason, message| {
        lost_health.mark_lost(format!("device_lost({reason:?}): {message}"));
    });

    let limits = device.limits();
    let summary = AdapterSummary {
        name: info.name,
        vendor: info.vendor,
        device: info.device,
        device_type: format!("{:?}", info.device_type),
        backend: format!("{:?}", info.backend),
        driver: info.driver,
        driver_info: info.driver_info,
        max_texture_dimension_2d: limits.max_texture_dimension_2d,
        max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
        max_buffer_size: limits.max_buffer_size,
    };

    Ok((device, queue, summary, health))
}
