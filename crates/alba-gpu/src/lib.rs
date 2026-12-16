//! Alba（晨曦）L3 GPU 运行时底座。
//!
//! 负责硬件适配器优选（优先独显 DX12 / Vulkan，支持安全回退）、掉卡与校验错误自恢复、
//! 三级有界显存池（防止 100 MP 巨图或长会话耗尽显存）以及 WGSL 计算管线安全调度。

mod compute;
mod context;
mod vram_pool;

pub use compute::{
    COPY_BYTES_PER_ROW_ALIGNMENT, ComputeKernel, aligned_bytes_per_row, dispatch_grid_1d,
};
pub use context::{AdapterSummary, DeviceHealth, GpuBackendPreference, GpuConfig, GpuContext};
pub use vram_pool::{VramBudget, VramPool, VramStats, VramTier};
