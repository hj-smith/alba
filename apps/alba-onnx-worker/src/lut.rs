//! 3D LUT 四面体插值升采样（17³→33³）、FedPAIE 20-基 CLUT 组合与 PrefLUT 260 字节画像编解码。

use std::fmt::Write as _;
use std::fs;
use std::io::Write;
use std::path::Path;

use crate::error::{WorkerError, WorkerResult};

/// PrefLUT 紧凑用户画像的精确字节长度：`256 × i8 + 1 × f32 = 260 bytes`。
pub const PREFLUT_PROFILE_BYTES: usize = 260;

/// PrefLUT 画像嵌入维度。
pub const PREFLUT_PROFILE_DIM: usize = 256;

/// FedPAIE 紧凑 CLUT 增强器的基 LUT 数量。
pub const FEDPAIE_NUM_BASIS: usize = 20;

/// 标准 Adobe `.cube` 3D LUT（索引布局：R 变化最快、G 次之、B 最慢）。
#[derive(Debug, Clone, PartialEq)]
pub struct Lut3D {
    /// 单边网格尺寸（通常为 17 或 33）。
    pub size: usize,
    /// 按 `[b * size^2 + g * size + r]` 排列的 RGB 输出节点。
    pub table: Vec<[f32; 3]>,
}

impl Lut3D {
    /// 生成恒等 3D LUT。
    pub fn identity(size: usize) -> WorkerResult<Self> {
        if size < 2 {
            return Err(WorkerError::InvalidLut(format!(
                "LUT 网格尺寸至少为 2，收到 {size}"
            )));
        }
        let denom = (size - 1) as f32;
        let mut table = Vec::with_capacity(size * size * size);
        for b in 0..size {
            let bf = b as f32 / denom;
            for g in 0..size {
                let gf = g as f32 / denom;
                for r in 0..size {
                    let rf = r as f32 / denom;
                    table.push([rf, gf, bf]);
                }
            }
        }
        Ok(Self { size, table })
    }

    /// 从扁平节点表构造 3D LUT 并校验长度。
    pub fn from_table(size: usize, table: Vec<[f32; 3]>) -> WorkerResult<Self> {
        if size < 2 {
            return Err(WorkerError::InvalidLut(format!(
                "LUT 网格尺寸至少为 2，收到 {size}"
            )));
        }
        let expected = size * size * size;
        if table.len() != expected {
            return Err(WorkerError::InvalidLut(format!(
                "LUT 节点数量不匹配：尺寸 {size} 期望 {expected}，实际 {}",
                table.len()
            )));
        }
        Ok(Self { size, table })
    }

    #[inline]
    fn idx(&self, r: usize, g: usize, b: usize) -> usize {
        (b * self.size + g) * self.size + r
    }

    /// 读取指定网格坐标节点值。
    #[inline]
    pub fn get(&self, r: usize, g: usize, b: usize) -> [f32; 3] {
        self.table[self.idx(r, g, b)]
    }

    /// 标准 6-四面体插值采样（精确保持仿射映射与边界单调性）。
    pub fn sample_tetrahedral(&self, rgb: [f32; 3]) -> [f32; 3] {
        let max_idx = self.size - 1;
        let scale = max_idx as f32;

        let rx = rgb[0].clamp(0.0, 1.0) * scale;
        let gy = rgb[1].clamp(0.0, 1.0) * scale;
        let bz = rgb[2].clamp(0.0, 1.0) * scale;

        let r0 = (rx.floor() as usize).min(max_idx - 1);
        let g0 = (gy.floor() as usize).min(max_idx - 1);
        let b0 = (bz.floor() as usize).min(max_idx - 1);
        let r1 = r0 + 1;
        let g1 = g0 + 1;
        let b1 = b0 + 1;

        let fx = rx - r0 as f32;
        let fy = gy - g0 as f32;
        let fz = bz - b0 as f32;

        let c000 = self.get(r0, g0, b0);
        let c100 = self.get(r1, g0, b0);
        let c010 = self.get(r0, g1, b0);
        let c110 = self.get(r1, g1, b0);
        let c001 = self.get(r0, g0, b1);
        let c101 = self.get(r1, g0, b1);
        let c011 = self.get(r0, g1, b1);
        let c111 = self.get(r1, g1, b1);

        let mut out = [0.0_f32; 3];
        for ch in 0..3 {
            let v = if fx >= fy {
                if fy >= fz {
                    // fx >= fy >= fz
                    c000[ch]
                        + fx * (c100[ch] - c000[ch])
                        + fy * (c110[ch] - c100[ch])
                        + fz * (c111[ch] - c110[ch])
                } else if fx >= fz {
                    // fx >= fz > fy
                    c000[ch]
                        + fx * (c100[ch] - c000[ch])
                        + fz * (c101[ch] - c100[ch])
                        + fy * (c111[ch] - c101[ch])
                } else {
                    // fz > fx >= fy
                    c000[ch]
                        + fz * (c001[ch] - c000[ch])
                        + fx * (c101[ch] - c001[ch])
                        + fy * (c111[ch] - c101[ch])
                }
            } else if fz > fy {
                // fz > fy > fx
                c000[ch]
                    + fz * (c001[ch] - c000[ch])
                    + fy * (c011[ch] - c001[ch])
                    + fx * (c111[ch] - c011[ch])
            } else if fz > fx {
                // fy >= fz > fx
                c000[ch]
                    + fy * (c010[ch] - c000[ch])
                    + fz * (c011[ch] - c010[ch])
                    + fx * (c111[ch] - c011[ch])
            } else {
                // fy > fx >= fz
                c000[ch]
                    + fy * (c010[ch] - c000[ch])
                    + fx * (c110[ch] - c010[ch])
                    + fz * (c111[ch] - c110[ch])
            };
            out[ch] = v.clamp(0.0, 1.0);
        }
        out
    }

    /// 通过四面体插值将当前 LUT（如 17³）无损升采样至目标尺寸（如 33³）。
    pub fn upsample_tetrahedral(&self, target_size: usize) -> WorkerResult<Self> {
        if target_size < 2 {
            return Err(WorkerError::InvalidLut(format!(
                "目标 LUT 尺寸至少为 2，收到 {target_size}"
            )));
        }
        if target_size == self.size {
            return Ok(self.clone());
        }
        let denom = (target_size - 1) as f32;
        let mut table = Vec::with_capacity(target_size * target_size * target_size);
        for b in 0..target_size {
            let bf = b as f32 / denom;
            for g in 0..target_size {
                let gf = g as f32 / denom;
                for r in 0..target_size {
                    let rf = r as f32 / denom;
                    table.push(self.sample_tetrahedral([rf, gf, bf]));
                }
            }
        }
        Ok(Self {
            size: target_size,
            table,
        })
    }

    /// Identity-Residual 混合：`L_final(c) = c + s * (L(c) - c)`，`s ∈ [0, 1]`。
    pub fn apply_identity_residual(&self, strength: f32) -> WorkerResult<Self> {
        let s = strength.clamp(0.0, 1.0);
        let id = Self::identity(self.size)?;
        let table = self
            .table
            .iter()
            .zip(id.table.iter())
            .map(|(pred, base)| {
                [
                    (base[0] + s * (pred[0] - base[0])).clamp(0.0, 1.0),
                    (base[1] + s * (pred[1] - base[1])).clamp(0.0, 1.0),
                    (base[2] + s * (pred[2] - base[2])).clamp(0.0, 1.0),
                ]
            })
            .collect();
        Ok(Self {
            size: self.size,
            table,
        })
    }

    /// 原子写入标准 Adobe `.cube` 文件（临时文件 → 刷盘 → 原子改名）。
    pub fn write_cube_atomic(&self, path: &Path, title: &str) -> WorkerResult<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let mut content = String::with_capacity(self.table.len() * 28 + 160);
        let _ = writeln!(content, "TITLE \"{title}\"");
        content.push_str("DOMAIN_MIN 0.0 0.0 0.0\n");
        content.push_str("DOMAIN_MAX 1.0 1.0 1.0\n");
        let _ = writeln!(content, "LUT_3D_SIZE {}", self.size);
        for &[r, g, b] in &self.table {
            let _ = writeln!(
                content,
                "{:.6} {:.6} {:.6}",
                r.clamp(0.0, 1.0),
                g.clamp(0.0, 1.0),
                b.clamp(0.0, 1.0)
            );
        }

        let tmp_name = format!(
            ".alba_lut_tmp_{}_{}.cube",
            std::process::id(),
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("output")
        );
        let tmp_path = path.with_file_name(tmp_name);
        {
            let mut file = fs::File::create(&tmp_path)?;
            file.write_all(content.as_bytes())?;
            file.sync_all()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// 解析标准 Adobe `.cube` 文件。
    pub fn read_cube(path: &Path) -> WorkerResult<Self> {
        let raw = fs::read_to_string(path)?;
        let mut size: Option<usize> = None;
        let mut table = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let upper = trimmed.to_ascii_uppercase();
            if upper.starts_with("TITLE") || upper.starts_with("DOMAIN_") {
                continue;
            }
            if upper.starts_with("LUT_3D_SIZE") {
                let mut parts = trimmed.split_whitespace();
                let _ = parts.next();
                let val = parts
                    .next()
                    .ok_or_else(|| WorkerError::InvalidLut("缺少 LUT_3D_SIZE 数值".to_string()))?
                    .parse::<usize>()
                    .map_err(|e| WorkerError::InvalidLut(format!("LUT_3D_SIZE 解析失败: {e}")))?;
                size = Some(val);
                table.reserve(val * val * val);
                continue;
            }
            let mut nums = trimmed.split_whitespace();
            if let (Some(rs), Some(gs), Some(bs), None) =
                (nums.next(), nums.next(), nums.next(), nums.next())
            {
                let r = rs
                    .parse::<f32>()
                    .map_err(|e| WorkerError::InvalidLut(format!("R 通道解析失败: {e}")))?;
                let g = gs
                    .parse::<f32>()
                    .map_err(|e| WorkerError::InvalidLut(format!("G 通道解析失败: {e}")))?;
                let b = bs
                    .parse::<f32>()
                    .map_err(|e| WorkerError::InvalidLut(format!("B 通道解析失败: {e}")))?;
                table.push([r, g, b]);
            }
        }
        let size =
            size.ok_or_else(|| WorkerError::InvalidLut("缺少 LUT_3D_SIZE 头".to_string()))?;
        Self::from_table(size, table)
    }
}

/// PrefLUT 精确 260 字节紧凑用户品味画像（`[i8; 256] + f32 scale`）。
#[derive(Debug, Clone, PartialEq)]
pub struct PrefLutCompactProfile {
    /// 256 维对称量化向量（有符号 8-bit 整数，范围 `[-127, 127]`）。
    pub quantized: [i8; PREFLUT_PROFILE_DIM],
    /// 单精度反量化缩放因子（4 字节 IEEE-754 little-endian）。
    pub scale: f32,
}

impl PrefLutCompactProfile {
    /// 将 256 维浮点画像精确量化为 260 字节紧凑表示。
    pub fn quantize(values: &[f32; PREFLUT_PROFILE_DIM]) -> Self {
        let mut max_abs = 0.0_f32;
        for &v in values {
            if v.is_finite() {
                max_abs = max_abs.max(v.abs());
            }
        }
        if max_abs < 1e-12 {
            return Self {
                quantized: [0_i8; PREFLUT_PROFILE_DIM],
                scale: 0.0,
            };
        }
        let scale = max_abs / 127.0;
        let mut quantized = [0_i8; PREFLUT_PROFILE_DIM];
        for (dst, &v) in quantized.iter_mut().zip(values.iter()) {
            let finite = if v.is_finite() { v } else { 0.0 };
            let q = (finite / scale).round().clamp(-127.0, 127.0) as i8;
            *dst = q;
        }
        Self { quantized, scale }
    }

    /// 反量化为 256 维 `f32` 画像向量（供 `preflut_query_decoder.onnx` 输入）。
    pub fn dequantize(&self) -> [f32; PREFLUT_PROFILE_DIM] {
        let mut out = [0.0_f32; PREFLUT_PROFILE_DIM];
        for (dst, &q) in out.iter_mut().zip(self.quantized.iter()) {
            *dst = f32::from(q) * self.scale;
        }
        out
    }

    /// 序列化为精确 260 字节二进制布局（前 256 字节为 `i8` 补码，后 4 字节为 LE `f32`）。
    pub fn to_bytes(&self) -> [u8; PREFLUT_PROFILE_BYTES] {
        let mut buf = [0u8; PREFLUT_PROFILE_BYTES];
        for (dst, &q) in buf[..PREFLUT_PROFILE_DIM]
            .iter_mut()
            .zip(self.quantized.iter())
        {
            *dst = q as u8;
        }
        buf[PREFLUT_PROFILE_DIM..].copy_from_slice(&self.scale.to_le_bytes());
        buf
    }

    /// 从精确 260 字节二进制载荷反序列化。
    pub fn from_bytes(bytes: &[u8]) -> WorkerResult<Self> {
        if bytes.len() != PREFLUT_PROFILE_BYTES {
            return Err(WorkerError::InvalidProfile(format!(
                "画像字节长度必须精确等于 {PREFLUT_PROFILE_BYTES} 字节，实际 {} 字节",
                bytes.len()
            )));
        }
        let mut quantized = [0_i8; PREFLUT_PROFILE_DIM];
        for (dst, &b) in quantized
            .iter_mut()
            .zip(bytes[..PREFLUT_PROFILE_DIM].iter())
        {
            *dst = b as i8;
        }
        let scale_bytes: [u8; 4] = bytes[PREFLUT_PROFILE_DIM..]
            .try_into()
            .expect("260 - 256 == 4");
        let scale = f32::from_le_bytes(scale_bytes);
        if !scale.is_finite() || scale < 0.0 {
            return Err(WorkerError::InvalidProfile(format!(
                "画像缩放因子非法（需有限非负数）：{scale}"
            )));
        }
        Ok(Self { quantized, scale })
    }

    /// 编码为 520 字符小写十六进制文本（便于 JSON 协议透传）。
    pub fn to_hex(&self) -> String {
        let bytes = self.to_bytes();
        let mut out = String::with_capacity(PREFLUT_PROFILE_BYTES * 2);
        for b in bytes {
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    /// 从 520 字符十六进制文本解码。
    pub fn from_hex(hex: &str) -> WorkerResult<Self> {
        let clean = hex.trim();
        if clean.len() != PREFLUT_PROFILE_BYTES * 2 {
            return Err(WorkerError::InvalidProfile(format!(
                "十六进制画像长度需为 {} 字符，实际 {} 字符",
                PREFLUT_PROFILE_BYTES * 2,
                clean.len()
            )));
        }
        let mut bytes = [0u8; PREFLUT_PROFILE_BYTES];
        for i in 0..PREFLUT_PROFILE_BYTES {
            let slice = &clean[i * 2..i * 2 + 2];
            bytes[i] = u8::from_str_radix(slice, 16)
                .map_err(|e| WorkerError::InvalidProfile(format!("第 {i} 字节 hex 非法: {e}")))?;
        }
        Self::from_bytes(&bytes)
    }
}

/// 生成与 Python `alba-trainer/fedpaie.py` 严格一致的 20 组摄影残差基 LUT，并按权重线性组合。
///
/// 组合公式：`L(c) = clamp(c + sum_{k=0..19} w_k * B_k(c), 0, 1)`。
pub fn compose_fedpaie_basis_lut(weights: &[f32], size: usize) -> WorkerResult<Lut3D> {
    if weights.len() != FEDPAIE_NUM_BASIS {
        return Err(WorkerError::InvalidLut(format!(
            "FedPAIE 基 LUT 权重长度需为 {FEDPAIE_NUM_BASIS}，实际 {}",
            weights.len()
        )));
    }
    let id = Lut3D::identity(size)?;
    let mut table = Vec::with_capacity(id.table.len());

    for &[r, g, b] in &id.table {
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let sh = (1.0 - luma).powi(2);
        let mid = 4.0 * luma * (1.0 - luma);
        let hi = luma.powi(2);
        let s_curve = luma * (1.0 - luma) * (2.0 * luma - 1.0);
        let sat_r = r - luma;
        let sat_g = g - luma;
        let sat_b = b - luma;

        // 20 个正交摄影调色残差基（与 alba_trainer.fedpaie.build_basis_luts 逐项一致）
        let basis: [[f32; 3]; FEDPAIE_NUM_BASIS] = [
            // 0: 全局曝光提升
            [0.18 * mid, 0.18 * mid, 0.18 * mid],
            // 1: S 曲线反差增强
            [0.45 * s_curve, 0.45 * s_curve, 0.45 * s_curve],
            // 2: 暗部提亮
            [0.16 * sh, 0.16 * sh, 0.16 * sh],
            // 3: 高光柔压
            [-0.16 * hi, -0.16 * hi, -0.16 * hi],
            // 4: 色温偏暖（红升蓝降）
            [0.12 * mid, 0.03 * mid, -0.12 * mid],
            // 5: 色调偏品红/绿
            [0.06 * mid, -0.10 * mid, 0.06 * mid],
            // 6: 高光暖金
            [0.12 * hi, 0.05 * hi, -0.10 * hi],
            // 7: 暗部青冷
            [-0.10 * sh, 0.03 * sh, 0.11 * sh],
            // 8: 全局鲜艳度
            [0.25 * sat_r, 0.25 * sat_g, 0.25 * sat_b],
            // 9: 暗部鲜艳度
            [0.25 * sat_r * sh, 0.25 * sat_g * sh, 0.25 * sat_b * sh],
            // 10: 高光鲜艳度
            [0.25 * sat_r * hi, 0.25 * sat_g * hi, 0.25 * sat_b * hi],
            // 11: 胶片抬黑（Matte Lift）
            [0.08 * sh * sh, 0.08 * sh * sh, 0.08 * sh * sh],
            // 12: 红通道定向塑形
            [0.14 * r * (1.0 - r), 0.0, 0.0],
            // 13: 绿通道定向塑形
            [0.0, 0.14 * g * (1.0 - g), 0.0],
            // 14: 蓝通道定向塑形
            [0.0, 0.0, 0.14 * b * (1.0 - b)],
            // 15: 暖色（红橙）压绿提红
            [
                0.10 * (r - g).max(0.0),
                -0.04 * (r - g).max(0.0),
                -0.06 * (r - g).max(0.0),
            ],
            // 16: 植被绿偏青深沉
            [
                -0.06 * (g - r).max(0.0),
                -0.02 * (g - r).max(0.0),
                0.08 * (g - r).max(0.0),
            ],
            // 17: 天空蓝深邃微青
            [
                -0.05 * (b - r).max(0.0),
                0.04 * (b - r).max(0.0),
                -0.08 * (b - r).max(0.0),
            ],
            // 18: 暗部暖棕复古
            [0.09 * sh, 0.04 * sh, -0.07 * sh],
            // 19: 高光冷青清透
            [-0.08 * hi, 0.02 * hi, 0.09 * hi],
        ];

        let mut out = [r, g, b];
        for (w, b_rgb) in weights.iter().zip(basis.iter()) {
            out[0] += w * b_rgb[0];
            out[1] += w * b_rgb[1];
            out[2] += w * b_rgb[2];
        }
        table.push([
            out[0].clamp(0.0, 1.0),
            out[1].clamp(0.0, 1.0),
            out[2].clamp(0.0, 1.0),
        ]);
    }

    Ok(Lut3D { size, table })
}
