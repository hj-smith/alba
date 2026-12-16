//! PrefLUT 260 字节紧凑偏好画像的无损排布转换辅助。
//!
//! 说明：
//! - PrefLUT 论文原文（arXiv:2609.34133）的 260 字节排布为 `[i8; 256]`（256 维 int8 量化隐向量）+ `f32 scale`（4 字节小端），总计 `256 + 4 = 260` 字节；
//! - `alba-model` 当前的 [`PrefLutCompactProfile`] 为 `latent: [f32; 64]` + `strength: f32`（65 × 4 = 260 字节）；
//! - 本模块同时提供**字节级 100% 无损互转**（保持 260 字节原样透传，供持久化/协议兼容）与**语义级量化/反量化辅助**，并在验收报告中标注待掌门同步升级 `alba-model`。

use alba_model::{PREF_LUT_LATENT_DIM, PREF_LUT_PROFILE_BYTES, PrefLutCompactProfile};

/// 论文原文 260 字节排布的 PrefLUT 画像：`[i8; 256] + f32 scale`。
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct PaperPrefLutProfile {
    /// 256 维对称 int8 量化隐向量（-127…127）
    pub quantized_latent: [i8; 256],
    /// 量化缩放因子（反量化：`val_f32 = quantized_latent[i] as f32 * scale`）
    pub scale: f32,
}

const _: () = assert!(std::mem::size_of::<PaperPrefLutProfile>() == PREF_LUT_PROFILE_BYTES);

impl Default for PaperPrefLutProfile {
    fn default() -> Self {
        Self {
            quantized_latent: [0; 256],
            scale: 1.0,
        }
    }
}

impl PaperPrefLutProfile {
    /// 将 256 维浮点隐向量对称量化为 `[i8; 256] + f32 scale`。
    pub fn from_f32_256(latent: &[f32; 256]) -> Self {
        let max_abs = latent.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        if max_abs <= 1e-12 {
            return Self {
                quantized_latent: [0; 256],
                scale: 0.0,
            };
        }
        let scale = max_abs / 127.0;
        let inv = 1.0 / scale;
        let mut q = [0i8; 256];
        for (dst, &src) in q.iter_mut().zip(latent.iter()) {
            *dst = (src * inv).round().clamp(-127.0, 127.0) as i8;
        }
        Self {
            quantized_latent: q,
            scale,
        }
    }

    /// 反量化还原 256 维浮点隐向量。
    pub fn to_f32_256(&self) -> [f32; 256] {
        let mut out = [0.0f32; 256];
        for (dst, &src) in out.iter_mut().zip(self.quantized_latent.iter()) {
            *dst = f32::from(src) * self.scale;
        }
        out
    }

    /// 序列化为论文标准的 260 字节小端排布（前 256 字节为 `i8`，末 4 字节为 `scale` 小端）。
    pub fn to_bytes(&self) -> [u8; PREF_LUT_PROFILE_BYTES] {
        let mut out = [0u8; PREF_LUT_PROFILE_BYTES];
        for (dst, &src) in out[..256].iter_mut().zip(self.quantized_latent.iter()) {
            *dst = src as u8;
        }
        out[256..260].copy_from_slice(&self.scale.to_le_bytes());
        out
    }

    /// 从 260 字节小端排布无损还原论文结构体。
    pub fn from_bytes(bytes: &[u8; PREF_LUT_PROFILE_BYTES]) -> Self {
        let mut q = [0i8; 256];
        for (dst, &src) in q.iter_mut().zip(bytes[..256].iter()) {
            *dst = src as i8;
        }
        let scale = f32::from_le_bytes([bytes[256], bytes[257], bytes[258], bytes[259]]);
        Self {
            quantized_latent: q,
            scale,
        }
    }

    /// **字节级无损封箱**进 `alba-model` 当前的 260 字节 [`PrefLutCompactProfile`]（保留全部 260 字节原样比特）。
    ///
    /// 注意：封箱后的 `PrefLutCompactProfile` 仅用于 260 字节二进制/十六进制无损透传，
    /// 不可直接将其 `latent` 槽当作 64 个浮点特征做算术运算；还原时调用 [`Self::unpack_from_model_bytes_lossless`]。
    pub fn pack_into_model_bytes_lossless(&self) -> PrefLutCompactProfile {
        PrefLutCompactProfile::from_bytes(&self.to_bytes())
    }

    /// 从 [`PrefLutCompactProfile`] 的 260 字节中**字节级无损解箱**还原论文排布。
    pub fn unpack_from_model_bytes_lossless(profile: &PrefLutCompactProfile) -> Self {
        Self::from_bytes(&profile.to_bytes())
    }

    /// 语义桥接：将 `alba-model` 的 64 维浮点隐向量（乘以 `strength`）扩展并量化为 256 维论文排布。
    pub fn from_model_semantic_64(profile: &PrefLutCompactProfile) -> Self {
        let mut expanded = [0.0f32; 256];
        for i in 0..PREF_LUT_LATENT_DIM {
            let v = profile.latent[i] * profile.strength;
            // 每 1 维平滑铺入 4 个子槽，保持 L2 能量比例一致
            expanded[i * 4] = v;
            expanded[i * 4 + 1] = v;
            expanded[i * 4 + 2] = v;
            expanded[i * 4 + 3] = v;
        }
        Self::from_f32_256(&expanded)
    }

    /// 语义桥接：将 256 维论文排布按每 4 维均值池化回 `alba-model` 当前 64×f32 布局。
    pub fn to_model_semantic_64(&self) -> PrefLutCompactProfile {
        let full = self.to_f32_256();
        let mut latent = [0.0f32; PREF_LUT_LATENT_DIM];
        for (i, slot) in latent.iter_mut().enumerate() {
            *slot = 0.25 * (full[i * 4] + full[i * 4 + 1] + full[i * 4 + 2] + full[i * 4 + 3]);
        }
        PrefLutCompactProfile {
            latent,
            strength: 1.0,
        }
    }
}

/// 从任意维度品味权重向量编码出 `alba-model` 当前的 [`PrefLutCompactProfile`]。
pub fn encode_weights_to_model_profile(weights: &[f64], strength: f32) -> PrefLutCompactProfile {
    let mut latent = [0.0f32; PREF_LUT_LATENT_DIM];
    if !weights.is_empty() {
        let norm = weights.iter().map(|w| w * w).sum::<f64>().sqrt().max(1e-9);
        for (i, &w) in weights.iter().enumerate() {
            latent[i % PREF_LUT_LATENT_DIM] += (w / norm) as f32;
        }
    }
    PrefLutCompactProfile {
        latent,
        strength: strength.clamp(0.0, 1.0),
    }
}
