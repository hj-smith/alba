//! 纯 Rust FP16 / F32 768-D 暴力余弦检索与 OOD 距离计算（零外部向量库、零显存）。
//!
//! 预归一化向量存储于连续内存，余弦相似度退化为展开点积；结合 `rayon` 多核并行扫描，
//! 50,000 条 768-D 向量检索耗时 `< 25 ms`。

use half::f16;
use rayon::prelude::*;

/// 默认视觉嵌入维度（SigLIP-2 Base 768-D）。
pub const DEFAULT_EMBEDDING_DIM: usize = 768;

/// 向量存储精度模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoragePrecision {
    /// IEEE 754 binary16（每条 768-D 仅 1.5 KiB，5 万条仅占 75 MiB）
    F16,
    /// 标准 32 位浮点（每条 768-D 占 3 KiB，5 万条占 150 MiB）
    F32,
}

/// 单条检索命中结果。
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub id: String,
    pub index: usize,
    /// 余弦相似度（-1…1，越大越相似）
    pub similarity: f32,
}

#[derive(Debug, Clone)]
enum VectorStorage {
    F16(Vec<f16>),
    F32(Vec<f32>),
}

/// 连续内存暴力余弦向量索引（支持 FP16 与 F32）。
#[derive(Debug, Clone)]
pub struct VectorIndex {
    dim: usize,
    ids: Vec<String>,
    storage: VectorStorage,
}

fn normalize_f32(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm <= 1e-12 {
        vec![0.0; v.len()]
    } else {
        let inv = 1.0 / norm;
        v.iter().map(|&x| x * inv).collect()
    }
}

/// 8 路展开的标量 F32 点积回退实现。
#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let chunks = n / 8;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;

    for c in 0..chunks {
        let i = c * 8;
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
    }
    let mut sum = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    for i in (chunks * 8)..n {
        sum += a[i] * b[i];
    }
    sum
}

/// 8 路展开的标量 FP16×F32 点积回退实现。
#[inline]
fn dot_f16_f32_scalar(a: &[f16], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let chunks = n / 8;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;

    for c in 0..chunks {
        let i = c * 8;
        s0 += a[i].to_f32() * b[i];
        s1 += a[i + 1].to_f32() * b[i + 1];
        s2 += a[i + 2].to_f32() * b[i + 2];
        s3 += a[i + 3].to_f32() * b[i + 3];
        s4 += a[i + 4].to_f32() * b[i + 4];
        s5 += a[i + 5].to_f32() * b[i + 5];
        s6 += a[i + 6].to_f32() * b[i + 6];
        s7 += a[i + 7].to_f32() * b[i + 7];
    }
    let mut sum = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    for i in (chunks * 8)..n {
        sum += a[i].to_f32() * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    let n = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    while i + 16 <= n {
        // SAFETY: 循环条件保证 i + 16 <= n <= a.len().min(b.len())，且调用方已检测 AVX2+FMA。
        unsafe {
            let va0 = _mm256_loadu_ps(a_ptr.add(i));
            let vb0 = _mm256_loadu_ps(b_ptr.add(i));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
            let va1 = _mm256_loadu_ps(a_ptr.add(i + 8));
            let vb1 = _mm256_loadu_ps(b_ptr.add(i + 8));
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: 循环条件保证 i + 8 <= n <= a.len().min(b.len())。
        unsafe {
            let va = _mm256_loadu_ps(a_ptr.add(i));
            let vb = _mm256_loadu_ps(b_ptr.add(i));
            acc0 = _mm256_fmadd_ps(va, vb, acc0);
        }
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let mut lanes = [0.0f32; 8];
    // SAFETY: lanes 长度为 8 个 f32，满足 256-bit 非对齐存储要求。
    unsafe {
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    }
    let mut sum = lanes.iter().sum::<f32>();
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_f32_f16c(a: &[f16], b: &[f32]) -> f32 {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_add_ps, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps, _mm256_storeu_ps,
    };
    let n = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    while i + 16 <= n {
        // SAFETY: f16 内部布局等价 u16（2 字节），循环条件保证 i + 16 <= n，且调用方已检测 AVX2+FMA+F16C。
        unsafe {
            let h0 = _mm_loadu_si128(a_ptr.add(i) as *const __m128i);
            let va0 = _mm256_cvtph_ps(h0);
            let vb0 = _mm256_loadu_ps(b_ptr.add(i));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

            let h1 = _mm_loadu_si128(a_ptr.add(i + 8) as *const __m128i);
            let va1 = _mm256_cvtph_ps(h1);
            let vb1 = _mm256_loadu_ps(b_ptr.add(i + 8));
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: 循环条件保证 i + 8 <= n。
        unsafe {
            let h = _mm_loadu_si128(a_ptr.add(i) as *const __m128i);
            let va = _mm256_cvtph_ps(h);
            let vb = _mm256_loadu_ps(b_ptr.add(i));
            acc0 = _mm256_fmadd_ps(va, vb, acc0);
        }
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let mut lanes = [0.0f32; 8];
    // SAFETY: lanes 长度为 8 个 f32，满足 256-bit 非对齐存储要求。
    unsafe {
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    }
    let mut sum = lanes.iter().sum::<f32>();
    while i < n {
        sum += a[i].to_f32() * b[i];
        i += 1;
    }
    sum
}

/// 运行期 SIMD 分发的 F32 点积（x86_64 自动启用 AVX2+FMA）。
#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: 已在运行期确认当前 CPU 支持 AVX2 与 FMA 指令集。
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

/// 运行期 SIMD 分发的 FP16×F32 点积（x86_64 自动启用 AVX2+FMA+F16C 硬件半精度转换）。
#[inline]
fn dot_f16_f32(a: &[f16], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: 已在运行期确认当前 CPU 支持 AVX2、FMA 与 F16C 指令集。
            return unsafe { dot_f16_f32_f16c(a, b) };
        }
    }
    dot_f16_f32_scalar(a, b)
}

impl VectorIndex {
    /// 创建指定维度与存储精度的空向量索引。
    pub fn with_capacity(dim: usize, precision: StoragePrecision, capacity: usize) -> Self {
        let storage = match precision {
            StoragePrecision::F16 => VectorStorage::F16(Vec::with_capacity(capacity * dim)),
            StoragePrecision::F32 => VectorStorage::F32(Vec::with_capacity(capacity * dim)),
        };
        Self {
            dim,
            ids: Vec::with_capacity(capacity),
            storage,
        }
    }

    /// 向量维度。
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// 已索引条目数。
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// 索引是否为空。
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// 追加一条向量（自动 L2 归一化）。
    pub fn push(&mut self, id: impl Into<String>, vector: &[f32]) {
        debug_assert_eq!(vector.len(), self.dim);
        let unit = normalize_f32(&vector[..self.dim.min(vector.len())]);
        self.ids.push(id.into());
        match &mut self.storage {
            VectorStorage::F16(buf) => {
                buf.extend(unit.iter().map(|&v| f16::from_f32(v)));
                if unit.len() < self.dim {
                    buf.resize(buf.len() + (self.dim - unit.len()), f16::ZERO);
                }
            }
            VectorStorage::F32(buf) => {
                buf.extend_from_slice(&unit);
                if unit.len() < self.dim {
                    buf.resize(buf.len() + (self.dim - unit.len()), 0.0);
                }
            }
        }
    }

    /// 批量从已归一化原始 FP16 切片构建索引（适用于数据库 BLOB 直接加载）。
    pub fn from_raw_f16(dim: usize, ids: Vec<String>, flat_f16: Vec<f16>) -> Self {
        debug_assert_eq!(ids.len() * dim, flat_f16.len());
        Self {
            dim,
            ids,
            storage: VectorStorage::F16(flat_f16),
        }
    }

    /// 批量从已归一化原始 F32 切片构建索引。
    pub fn from_raw_f32(dim: usize, ids: Vec<String>, flat_f32: Vec<f32>) -> Self {
        debug_assert_eq!(ids.len() * dim, flat_f32.len());
        Self {
            dim,
            ids,
            storage: VectorStorage::F32(flat_f32),
        }
    }

    /// 多核并行暴力余弦检索 Top-K 最相似向量。
    pub fn search_top_k(&self, query: &[f32], top_k: usize) -> Vec<SearchHit> {
        if self.ids.is_empty() || top_k == 0 || query.len() < self.dim {
            return Vec::new();
        }
        let q = normalize_f32(&query[..self.dim]);
        let d = self.dim;
        let k = top_k.min(self.ids.len());

        // 并行计算每条余弦相似度，再按局部 Top-K 归并避免全量排序
        let merged_top: Vec<(usize, f32)> = match &self.storage {
            VectorStorage::F16(buf) => buf
                .par_chunks_exact(d)
                .enumerate()
                .fold(
                    || Vec::<(usize, f32)>::with_capacity(k + 1),
                    |mut acc, (idx, vec)| {
                        let sim = dot_f16_f32(vec, &q);
                        insert_top_k(&mut acc, (idx, sim), k);
                        acc
                    },
                )
                .reduce(
                    || Vec::<(usize, f32)>::with_capacity(k + 1),
                    |mut a, b| {
                        for item in b {
                            insert_top_k(&mut a, item, k);
                        }
                        a
                    },
                ),
            VectorStorage::F32(buf) => buf
                .par_chunks_exact(d)
                .enumerate()
                .fold(
                    || Vec::<(usize, f32)>::with_capacity(k + 1),
                    |mut acc, (idx, vec)| {
                        let sim = dot_f32(vec, &q);
                        insert_top_k(&mut acc, (idx, sim), k);
                        acc
                    },
                )
                .reduce(
                    || Vec::<(usize, f32)>::with_capacity(k + 1),
                    |mut a, b| {
                        for item in b {
                            insert_top_k(&mut a, item, k);
                        }
                        a
                    },
                ),
        };

        merged_top
            .into_iter()
            .map(|(index, similarity)| SearchHit {
                id: self.ids[index].clone(),
                index,
                similarity,
            })
            .collect()
    }

    /// 基于 Top-K 近邻平均余弦相似度估算样本的分布外距离 `d_ood ∈ [0, 1]`（越大越陌生）。
    pub fn ood_distance(&self, query: &[f32], top_k: usize) -> f32 {
        let hits = self.search_top_k(query, top_k.max(1));
        if hits.is_empty() {
            return 1.0;
        }
        let mean_sim = hits.iter().map(|h| h.similarity).sum::<f32>() / hits.len() as f32;
        (1.0 - mean_sim).clamp(0.0, 1.0)
    }
}

#[inline]
fn insert_top_k(top: &mut Vec<(usize, f32)>, cand: (usize, f32), k: usize) {
    if top.len() == k && cand.1 <= top[k - 1].1 {
        return;
    }
    let pos = top
        .binary_search_by(|probe| cand.1.total_cmp(&probe.1))
        .unwrap_or_else(|e| e);
    top.insert(pos, cand);
    if top.len() > k {
        top.pop();
    }
}
