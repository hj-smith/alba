//! 场景分桶层次化 Bradley-Terry 排序器（L-BFGS 纯 Rust 毫秒级重训）。
//!
//! 模型结构：
//! - 全局先验权重 $w_{\text{global}} \in \mathbb{R}^d$（L2 正则 $\lambda_g$）
//! - 各 [`SceneBucket`] 的残差权重 $\delta_k \in \mathbb{R}^d$（L2 收缩正则 $\lambda_b$）
//! - 场景 $k$ 的有效排序权重 $w_k = w_{\text{global}} + \delta_k$
//! - 样本稀缺的新场景自动收缩至全局品味先验，样本充足的场景自动学出独立审美分化。

use std::collections::BTreeMap;

use alba_model::{AlbaEditRecipe, Result, SceneBucket};

/// 层次化 Bradley-Terry 训练超参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HierarchicalBtConfig {
    /// 全局先验权重 L2 正则系数 $\lambda_g$
    pub lambda_global: f64,
    /// 场景残差 $\delta_k$ 的 L2 收缩系数 $\lambda_b$（越大越向全局先验收缩）
    pub lambda_bucket: f64,
    /// L-BFGS 最大迭代轮数
    pub max_iters: usize,
    /// 梯度无穷范数收敛阈值
    pub grad_tol: f64,
    /// L-BFGS 历史窗口深度
    pub lbfgs_history: usize,
}

impl Default for HierarchicalBtConfig {
    fn default() -> Self {
        Self {
            lambda_global: 1.0,
            lambda_bucket: 4.0,
            max_iters: 40,
            grad_tol: 1e-4,
            lbfgs_history: 8,
        }
    }
}

/// 单条成对偏好样本（特征差 $\Delta x = x^+ - x^-$）。
#[derive(Debug, Clone)]
pub struct FeaturePreferencePair {
    pub event_id: String,
    pub scene: SceneBucket,
    /// 胜出项减去落选项的特征差向量
    pub delta_x: Vec<f32>,
    /// 样本权重（默认 1.0）
    pub weight: f32,
}

/// 场景分桶层次化 Bradley-Terry 模型。
#[derive(Debug, Clone)]
pub struct HierarchicalBtModel {
    dim: usize,
    config: HierarchicalBtConfig,
    w_global: Vec<f64>,
    /// 各场景残差 $\delta_k$，键为规范化场景桶名称
    bucket_deltas: BTreeMap<String, Vec<f64>>,
    /// 各场景对角 Hessian 近似（用于计算后验不确定度 $u_{\text{bt}}$）
    bucket_hessian_diag: BTreeMap<String, Vec<f64>>,
    global_hessian_diag: Vec<f64>,
    pair_count: usize,
}

/// 将 [`SceneBucket`] 规范化为稳定的字符串键（兼容全部内置桶与用户自定义桶）。
pub fn bucket_key(scene: &SceneBucket) -> String {
    serde_json::to_string(scene)
        .unwrap_or_else(|_| format!("{scene:?}"))
        .trim_matches('"')
        .to_string()
}

/// 将 [`AlbaEditRecipe`] 提取为固定 32 维归一化白盒特征向量（范围大致落于 `[-1, 1]`）。
pub const RECIPE_FEATURE_DIM: usize = 32;

pub fn extract_recipe_features(recipe: &AlbaEditRecipe) -> Vec<f32> {
    let g = &recipe.global;
    let mut f = vec![0.0f32; RECIPE_FEATURE_DIM];
    // 0..12：核心影调与色彩滑块
    f[0] = (g.exposure_ev / 3.0).clamp(-2.0, 2.0);
    f[1] = g.contrast / 100.0;
    f[2] = g.highlights / 100.0;
    f[3] = g.shadows / 100.0;
    f[4] = g.whites / 100.0;
    f[5] = g.blacks / 100.0;
    f[6] = g.texture / 100.0;
    f[7] = g.clarity / 100.0;
    f[8] = g.dehaze / 100.0;
    f[9] = g.vibrance / 100.0;
    f[10] = g.saturation / 100.0;
    f[11] = g
        .temperature_k
        .map(|k| ((k - 5500.0) / 2500.0).clamp(-2.0, 2.0))
        .unwrap_or(0.0);
    f[12] = g.tint.map(|t| (t / 100.0).clamp(-1.5, 1.5)).unwrap_or(0.0);

    // 13..21：三向色彩分级（投影到直角坐标 cos/sin 避免 0°/360° 跳变）
    let wheels = [
        &g.color_grading.shadows,
        &g.color_grading.midtones,
        &g.color_grading.highlights,
    ];
    for (idx, w) in wheels.iter().enumerate() {
        let rad = w.hue_deg.to_radians();
        let c = w.chroma / 100.0;
        f[13 + idx * 3] = c * rad.cos();
        f[14 + idx * 3] = c * rad.sin();
        f[15 + idx * 3] = w.luminance / 100.0;
    }

    // 22..29：OkLCh 8 色相扇区综合彩度与明度摘要（暖色/冷色/绿植/肤色等）
    for (i, band) in g.hsl.iter().enumerate() {
        f[22 + i] = (0.6 * band.chroma + 0.4 * band.lightness) / 100.0;
    }

    // 30..31：外观 LUT 强度总和与局部调整活跃度
    let lut_strength: f32 = recipe
        .luts
        .iter()
        .filter(|l| l.enabled)
        .map(|l| l.strength)
        .sum();
    f[30] = lut_strength.clamp(0.0, 2.0);
    let local_count = recipe.filters.iter().filter(|x| x.enabled).count()
        + recipe.regions.iter().filter(|x| x.enabled).count();
    f[31] = (local_count as f32 / 5.0).clamp(0.0, 2.0);

    f
}

impl HierarchicalBtModel {
    /// 创建指定特征维度的空层次化 BT 模型。
    pub fn new(dim: usize, config: HierarchicalBtConfig) -> Self {
        Self {
            dim,
            config,
            w_global: vec![0.0; dim],
            bucket_deltas: BTreeMap::new(),
            bucket_hessian_diag: BTreeMap::new(),
            global_hessian_diag: vec![config.lambda_global; dim],
            pair_count: 0,
        }
    }

    /// 模型特征维度。
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// 全局先验权重 $w_{\text{global}}$。
    pub fn global_weights(&self) -> &[f64] {
        &self.w_global
    }

    /// 某场景桶的有效权重 $w_k = w_{\text{global}} + \delta_k$。
    pub fn effective_weights(&self, scene: &SceneBucket) -> Vec<f64> {
        let key = bucket_key(scene);
        let mut w = self.w_global.clone();
        if let Some(delta) = self.bucket_deltas.get(&key) {
            for (wi, &di) in w.iter_mut().zip(delta.iter()) {
                *wi += di;
            }
        }
        w
    }

    /// 对单个特征向量在指定场景下打分（$w_k^\top x$）。
    pub fn score_features(&self, scene: &SceneBucket, features: &[f32]) -> f32 {
        let key = bucket_key(scene);
        let n = self.dim.min(features.len());
        let mut dot = 0.0f64;
        if let Some(delta) = self.bucket_deltas.get(&key) {
            for i in 0..n {
                dot += (self.w_global[i] + delta[i]) * f64::from(features[i]);
            }
        } else {
            for (&wg, &feat) in self.w_global.iter().zip(features.iter()).take(n) {
                dot += wg * f64::from(feat);
            }
        }
        dot as f32
    }

    /// 计算样本在指定场景下的 Bradley-Terry 后验预测不确定度 $u_{\text{bt}}$（供双系统 OOD 路由器使用）。
    pub fn predictive_uncertainty(&self, scene: &SceneBucket, features: &[f32]) -> f32 {
        let key = bucket_key(scene);
        let h_diag = self
            .bucket_hessian_diag
            .get(&key)
            .unwrap_or(&self.global_hessian_diag);
        let n = self.dim.min(features.len());
        let mut var = 0.0f64;
        for i in 0..n {
            let x = f64::from(features[i]);
            var += (x * x) / h_diag[i].max(1e-6);
        }
        var.sqrt() as f32
    }

    /// 已训练的偏好对数量。
    pub fn pair_count(&self) -> usize {
        self.pair_count
    }

    /// 使用纯 Rust L-BFGS 对全部偏好对做全量层次化重训（目标 1,000 对 `< 5 ms`）。
    pub fn fit(&mut self, pairs: &[FeaturePreferencePair]) -> Result<()> {
        self.pair_count = pairs.len();
        self.bucket_deltas.clear();
        self.bucket_hessian_diag.clear();

        if pairs.is_empty() || self.dim == 0 {
            self.w_global.fill(0.0);
            self.global_hessian_diag.fill(self.config.lambda_global);
            return Ok(());
        }

        // 将所有出现过的场景桶映射到连续整数 ID 0..num_buckets
        let mut bucket_to_idx: BTreeMap<String, usize> = BTreeMap::new();
        let mut bucket_names: Vec<String> = Vec::new();
        let mut pair_buckets: Vec<usize> = Vec::with_capacity(pairs.len());

        for p in pairs {
            let key = bucket_key(&p.scene);
            let idx = if let Some(&id) = bucket_to_idx.get(&key) {
                id
            } else {
                let id = bucket_names.len();
                bucket_to_idx.insert(key.clone(), id);
                bucket_names.push(key);
                id
            };
            pair_buckets.push(idx);
        }

        let num_buckets = bucket_names.len();
        let d = self.dim;
        // 扁平化样本矩阵，提高缓存局部性与自动向量化效率
        let mut flat_dx = vec![0.0f64; pairs.len() * d];
        let mut weights = vec![1.0f64; pairs.len()];
        for (i, p) in pairs.iter().enumerate() {
            let dst = &mut flat_dx[i * d..(i + 1) * d];
            let copy_len = d.min(p.delta_x.len());
            for (dst_slot, &src_val) in dst.iter_mut().zip(p.delta_x.iter()).take(copy_len) {
                *dst_slot = f64::from(src_val);
            }
            weights[i] = f64::from(p.weight.max(0.0));
        }

        // 参数布局：[w_global (0..d), delta_0 (d..2d), ..., delta_{K-1}]
        let total_vars = (1 + num_buckets) * d;
        let mut x = vec![0.0f64; total_vars];
        let mut g = vec![0.0f64; total_vars];

        let lambda_g = self.config.lambda_global;
        let lambda_b = self.config.lambda_bucket;

        let eval = |params: &[f64], grad: &mut [f64]| -> f64 {
            grad.fill(0.0);
            let mut loss = 0.0f64;

            // L2 正则项：w_global 用 lambda_g，各 delta_k 用 lambda_b
            for j in 0..d {
                let w = params[j];
                loss += 0.5 * lambda_g * w * w;
                grad[j] = lambda_g * w;
            }
            for b in 0..num_buckets {
                let base = (1 + b) * d;
                for j in 0..d {
                    let dj = params[base + j];
                    loss += 0.5 * lambda_b * dj * dj;
                    grad[base + j] = lambda_b * dj;
                }
            }

            // 成对 logistic loss
            for (i, &b_idx) in pair_buckets.iter().enumerate() {
                let w_i = weights[i];
                let dx = &flat_dx[i * d..(i + 1) * d];
                let b_base = (1 + b_idx) * d;
                let mut z = 0.0f64;
                for j in 0..d {
                    z += (params[j] + params[b_base + j]) * dx[j];
                }
                // softplus(-z) = log(1 + exp(-z))，数值稳定
                let sp = if z > 0.0 {
                    (-z).exp().ln_1p()
                } else {
                    -z + z.exp().ln_1p()
                };
                loss += w_i * sp;

                // coeff = -w_i * sigmoid(-z) = -w_i / (1 + exp(z))
                let neg_prob = if z >= 0.0 {
                    let e = (-z).exp();
                    e / (1.0 + e)
                } else {
                    1.0 / (1.0 + z.exp())
                };
                let coeff = -w_i * neg_prob;
                for j in 0..d {
                    let g_val = coeff * dx[j];
                    grad[j] += g_val;
                    grad[b_base + j] += g_val;
                }
            }
            loss
        };

        let mut f_val = eval(&x, &mut g);

        // L-BFGS 双循环优化
        let m = self.config.lbfgs_history.max(1);
        let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut rho_hist: Vec<f64> = Vec::with_capacity(m);
        let mut q = vec![0.0f64; total_vars];
        let mut dir = vec![0.0f64; total_vars];
        let mut x_next = vec![0.0f64; total_vars];
        let mut g_next = vec![0.0f64; total_vars];
        let mut alphas = vec![0.0f64; m];

        for _iter in 0..self.config.max_iters {
            let g_inf = g.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            if g_inf < self.config.grad_tol {
                break;
            }

            q.copy_from_slice(&g);
            let k = s_hist.len();
            for i in (0..k).rev() {
                let dot_sq: f64 = s_hist[i].iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                let a = rho_hist[i] * dot_sq;
                alphas[i] = a;
                for (qj, &yj) in q.iter_mut().zip(y_hist[i].iter()) {
                    *qj -= a * yj;
                }
            }

            let gamma = if k > 0 {
                let sy: f64 = s_hist[k - 1]
                    .iter()
                    .zip(y_hist[k - 1].iter())
                    .map(|(a, b)| a * b)
                    .sum();
                let yy: f64 = y_hist[k - 1].iter().map(|a| a * a).sum();
                if yy > 1e-18 { sy / yy } else { 1.0 }
            } else {
                1.0 / (g_inf.max(1.0))
            };

            for (dj, &qj) in dir.iter_mut().zip(q.iter()) {
                *dj = gamma * qj;
            }

            for i in 0..k {
                let dot_yr: f64 = y_hist[i].iter().zip(dir.iter()).map(|(a, b)| a * b).sum();
                let beta = rho_hist[i] * dot_yr;
                let diff = alphas[i] - beta;
                for (dj, &sj) in dir.iter_mut().zip(s_hist[i].iter()) {
                    *dj += sj * diff;
                }
            }
            for dj in &mut dir {
                *dj = -*dj;
            }

            let mut dg: f64 = dir.iter().zip(g.iter()).map(|(a, b)| a * b).sum();
            if dg >= 0.0 {
                // 非下降方向时重置为最速下降
                for (dj, &gj) in dir.iter_mut().zip(g.iter()) {
                    *dj = -gj;
                }
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
                dg = -g.iter().map(|v| v * v).sum::<f64>();
            }

            // Armijo 回溯线搜索
            let mut step = 1.0f64;
            let mut accepted = false;
            for _ in 0..16 {
                for j in 0..total_vars {
                    x_next[j] = x[j] + step * dir[j];
                }
                let f_try = eval(&x_next, &mut g_next);
                if f_try <= f_val + 1e-4 * step * dg {
                    f_val = f_try;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                break;
            }

            let mut s_vec = vec![0.0f64; total_vars];
            let mut y_vec = vec![0.0f64; total_vars];
            let mut sy = 0.0f64;
            for j in 0..total_vars {
                let sj = x_next[j] - x[j];
                let yj = g_next[j] - g[j];
                s_vec[j] = sj;
                y_vec[j] = yj;
                sy += sj * yj;
            }
            if sy > 1e-14 {
                if s_hist.len() == m {
                    s_hist.remove(0);
                    y_hist.remove(0);
                    rho_hist.remove(0);
                }
                s_hist.push(s_vec);
                y_hist.push(y_vec);
                rho_hist.push(1.0 / sy);
            }

            std::mem::swap(&mut x, &mut x_next);
            std::mem::swap(&mut g, &mut g_next);
        }

        // 回写参数并计算对角 Hessian 近似
        self.w_global.copy_from_slice(&x[..d]);
        self.global_hessian_diag.fill(lambda_g);
        let mut bucket_h = vec![vec![lambda_b; d]; num_buckets];

        for (i, &b_idx) in pair_buckets.iter().enumerate() {
            let w_i = weights[i];
            let dx = &flat_dx[i * d..(i + 1) * d];
            let b_base = (1 + b_idx) * d;
            let mut z = 0.0f64;
            for j in 0..d {
                z += (x[j] + x[b_base + j]) * dx[j];
            }
            let p = 1.0 / (1.0 + (-z).exp());
            let cur = w_i * p * (1.0 - p);
            for j in 0..d {
                let add = cur * dx[j] * dx[j];
                self.global_hessian_diag[j] += add;
                bucket_h[b_idx][j] += add;
            }
        }

        for (b_idx, name) in bucket_names.into_iter().enumerate() {
            let base = (1 + b_idx) * d;
            self.bucket_deltas
                .insert(name.clone(), x[base..base + d].to_vec());
            // 有效精度取全局精度与桶局部精度的和谐组合（下界保护）
            let eff_h: Vec<f64> = (0..d)
                .map(|j| {
                    let inv = 1.0 / self.global_hessian_diag[j].max(1e-6)
                        + 1.0 / bucket_h[b_idx][j].max(1e-6);
                    1.0 / inv.max(1e-6)
                })
                .collect();
            self.bucket_hessian_diag.insert(name, eff_h);
        }

        Ok(())
    }
}
