//! 场景条件化 $\Delta\theta$ 隐式微调差值修正器。
//!
//! 捕获用户在暗房对 AI 初版所作的真实滑块差值 $\Delta\theta = \theta_{\text{user}} - \theta_{\text{AI}}$，
//! 采用核加权 Nadaraya-Watson + 经验贝叶斯收缩（默认 $\tau = 5.0$）：
//! $$\widehat{\Delta\theta}(z) = \frac{N_{\text{eff}}}{N_{\text{eff}} + \tau} \cdot \frac{\sum_i w_i(z)\,\Delta\theta_i}{\sum_i w_i(z)}$$
//! 既防止 1–2 次偶然噪声微调带偏品味，又在累计 8 次一致偏移后显著消除系统性偏差（误差下降 ≥ 50%）。

use std::collections::BTreeMap;

use alba_model::{GlobalWhiteboxParams, SceneBucket};

use crate::bt::bucket_key;

/// 隐式差值修正覆盖的核心白盒参数维度（11 维）。
pub const DELTA_DIM: usize = 11;

/// $\Delta\theta$ 修正器配置参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeltaCorrectorConfig {
    /// 经验贝叶斯收缩超参数 $\tau$（默认 `5.0`）
    pub shrinkage_tau: f32,
    /// Nadaraya-Watson 高斯核带宽 $h$（用于场景特征向量的局部加权）
    pub kernel_bandwidth: f32,
    /// 单条样本的 Huber 软截断阈值（单位：各滑块标准尺度），抑制极端单次误拖
    pub outlier_clip_scale: f32,
}

impl Default for DeltaCorrectorConfig {
    fn default() -> Self {
        Self {
            shrinkage_tau: 5.0,
            kernel_bandwidth: 1.0,
            outlier_clip_scale: 3.0,
        }
    }
}

/// 单条记录的隐式微调样本。
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaRecord {
    pub scene: SceneBucket,
    /// 可选的场景特征向量（如降维 SigLIP-2 + OkLab 特征）；为空时按桶内等权处理
    pub scene_feature: Option<Vec<f32>>,
    /// 11 维核心白盒滑块差值（用户 − AI）
    pub delta: [f32; DELTA_DIM],
}

/// 场景条件化 $\Delta\theta$ 预测结果。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeltaPrediction {
    /// 经经验贝叶斯收缩后的 11 维滑块修正量
    pub delta: [f32; DELTA_DIM],
    /// 有效核权重样本数 $N_{\text{eff}}$
    pub effective_samples: f32,
    /// 经验贝叶斯收缩系数 $N_{\text{eff}} / (N_{\text{eff}} + \tau)$
    pub shrinkage_factor: f32,
}

const PARAM_SCALES: [f32; DELTA_DIM] = [
    1.0,  // exposure_ev
    35.0, // contrast
    50.0, // highlights
    50.0, // shadows
    40.0, // whites
    40.0, // blacks
    35.0, // texture
    35.0, // clarity
    30.0, // dehaze
    40.0, // vibrance
    35.0, // saturation
];

/// 计算用户滑块与 AI 初版滑块的 11 维差值向量（$\theta_{\text{user}} - \theta_{\text{AI}}$）。
pub fn compute_param_delta(
    ai: &GlobalWhiteboxParams,
    user: &GlobalWhiteboxParams,
) -> [f32; DELTA_DIM] {
    [
        user.exposure_ev - ai.exposure_ev,
        user.contrast - ai.contrast,
        user.highlights - ai.highlights,
        user.shadows - ai.shadows,
        user.whites - ai.whites,
        user.blacks - ai.blacks,
        user.texture - ai.texture,
        user.clarity - ai.clarity,
        user.dehaze - ai.dehaze,
        user.vibrance - ai.vibrance,
        user.saturation - ai.saturation,
    ]
}

/// 将预测的 11 维 $\widehat{\Delta\theta}$ 平滑叠加到 [`GlobalWhiteboxParams`] 上。
pub fn apply_delta_to_params(params: &mut GlobalWhiteboxParams, delta: &[f32; DELTA_DIM]) {
    params.exposure_ev = (params.exposure_ev + delta[0]).clamp(-5.0, 5.0);
    params.contrast = (params.contrast + delta[1]).clamp(-100.0, 100.0);
    params.highlights = (params.highlights + delta[2]).clamp(-100.0, 100.0);
    params.shadows = (params.shadows + delta[3]).clamp(-100.0, 100.0);
    params.whites = (params.whites + delta[4]).clamp(-100.0, 100.0);
    params.blacks = (params.blacks + delta[5]).clamp(-100.0, 100.0);
    params.texture = (params.texture + delta[6]).clamp(-100.0, 100.0);
    params.clarity = (params.clarity + delta[7]).clamp(-100.0, 100.0);
    params.dehaze = (params.dehaze + delta[8]).clamp(-100.0, 100.0);
    params.vibrance = (params.vibrance + delta[9]).clamp(-100.0, 100.0);
    params.saturation = (params.saturation + delta[10]).clamp(-100.0, 100.0);
}

/// 场景条件化 $\Delta\theta$ 隐式微调修正器。
#[derive(Debug, Clone)]
pub struct DeltaCorrector {
    config: DeltaCorrectorConfig,
    records_by_bucket: BTreeMap<String, Vec<DeltaRecord>>,
}

impl Default for DeltaCorrector {
    fn default() -> Self {
        Self::new(DeltaCorrectorConfig::default())
    }
}

impl DeltaCorrector {
    /// 创建修正器实例。
    pub fn new(config: DeltaCorrectorConfig) -> Self {
        Self {
            config,
            records_by_bucket: BTreeMap::new(),
        }
    }

    /// 记录一次暗房隐式滑块微调（可附带场景特征向量）。
    pub fn record(
        &mut self,
        scene: &SceneBucket,
        ai: &GlobalWhiteboxParams,
        user: &GlobalWhiteboxParams,
        scene_feature: Option<Vec<f32>>,
    ) {
        let mut delta = compute_param_delta(ai, user);
        // 按标准尺度温和钳位极端离群误拖，不拒绝记录
        let clip_mult = self.config.outlier_clip_scale.max(0.5);
        for (d, &scale) in delta.iter_mut().zip(PARAM_SCALES.iter()) {
            let cap = scale * clip_mult;
            *d = d.clamp(-cap, cap);
        }
        let key = bucket_key(scene);
        self.records_by_bucket
            .entry(key)
            .or_default()
            .push(DeltaRecord {
                scene: scene.clone(),
                scene_feature,
                delta,
            });
    }

    /// 某场景桶已累计的微调记录数。
    pub fn bucket_count(&self, scene: &SceneBucket) -> usize {
        self.records_by_bucket
            .get(&bucket_key(scene))
            .map_or(0, Vec::len)
    }

    /// 按 Nadaraya-Watson 核加权 + 经验贝叶斯收缩（$\tau$）预测当前场景的 $\widehat{\Delta\theta}$。
    pub fn predict(&self, scene: &SceneBucket, query_feature: Option<&[f32]>) -> DeltaPrediction {
        let key = bucket_key(scene);
        let Some(records) = self.records_by_bucket.get(&key) else {
            return DeltaPrediction {
                delta: [0.0; DELTA_DIM],
                effective_samples: 0.0,
                shrinkage_factor: 0.0,
            };
        };
        if records.is_empty() {
            return DeltaPrediction {
                delta: [0.0; DELTA_DIM],
                effective_samples: 0.0,
                shrinkage_factor: 0.0,
            };
        }

        let inv_2h2 = 1.0 / (2.0 * self.config.kernel_bandwidth.max(1e-4).powi(2));
        let mut sum_w = 0.0f64;
        let mut weighted = [0.0f64; DELTA_DIM];

        for rec in records {
            let w = match (query_feature, rec.scene_feature.as_deref()) {
                (Some(qf), Some(rf)) if !qf.is_empty() && qf.len() == rf.len() => {
                    let sq: f32 = qf
                        .iter()
                        .zip(rf.iter())
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum();
                    f64::from((-sq * inv_2h2).exp())
                }
                _ => 1.0,
            };
            sum_w += w;
            for (slot, &d) in weighted.iter_mut().zip(rec.delta.iter()) {
                *slot += w * f64::from(d);
            }
        }

        if sum_w <= 1e-9 {
            return DeltaPrediction {
                delta: [0.0; DELTA_DIM],
                effective_samples: 0.0,
                shrinkage_factor: 0.0,
            };
        }

        let n_eff = sum_w as f32;
        let tau = self.config.shrinkage_tau.max(0.0);
        let shrink = n_eff / (n_eff + tau);
        let mut out = [0.0f32; DELTA_DIM];
        for j in 0..DELTA_DIM {
            out[j] = ((weighted[j] / sum_w) as f32) * shrink;
        }

        DeltaPrediction {
            delta: out,
            effective_samples: n_eff,
            shrinkage_factor: shrink,
        }
    }

    /// 预测并直接将 $\widehat{\Delta\theta}$ 应用到 AI 初版参数上，返回修正后的参数与收缩摘要。
    pub fn correct_params(
        &self,
        scene: &SceneBucket,
        ai_params: &GlobalWhiteboxParams,
        query_feature: Option<&[f32]>,
    ) -> (GlobalWhiteboxParams, DeltaPrediction) {
        let pred = self.predict(scene, query_feature);
        let mut corrected = ai_params.clone();
        apply_delta_to_params(&mut corrected, &pred.delta);
        (corrected, pred)
    }
}
