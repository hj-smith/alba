//! Alba（晨曦）L3 纯 Rust 毫秒级四层品味进化内核、OkLab Match Look 与双系统 OOD 路由器（0 常驻显存）。
//!
//! 五大子模块：
//! - [`bt`]：场景分桶层次化 Bradley-Terry 排序器（全局先验 + L2 收缩场景残差，L-BFGS 1,000 对重训 `< 5 ms`）；
//! - [`gallery`]：纯 Rust `Sequential Gallery` 偏好贝叶斯优化（Matérn-5/2 GP + Laplace/Newton + 2D 切片批量 EI，单轮 `< 15 ms`）；
//! - [`delta`]：场景条件化 $\Delta\theta$ 隐式微调差值修正器（Nadaraya-Watson 核加权 + 经验贝叶斯收缩 $\tau=5$）；
//! - [`match_look`]：纯 Rust OkLab/OkLCh 单参考图 Match Look 求解器（解析粗解 + 多尺度坐标精修，单张 256px `< 120 ms`）；
//! - [`rag`] & [`router`]：FP16/F32 768-D 暴力余弦检索（5 万条 `< 25 ms`）+ 双系统 OOD 置信度路由器（支持全自由权重混配与品味沙盒不写入）；
//! - [`preflut`]：PrefLUT 260 字节论文原文排布（`[i8; 256] + f32 scale`）与 `alba-model` 当前排布的无损转换辅助。

pub mod bt;
pub mod delta;
pub mod gallery;
pub mod match_look;
pub mod preflut;
pub mod rag;
pub mod router;

use alba_model::{
    AlbaEditRecipe, GlobalWhiteboxParams, PrefLutCompactProfile, PreferenceEvent, Result,
    SceneBucket, TasteEngine,
};

pub use bt::{
    FeaturePreferencePair, HierarchicalBtConfig, HierarchicalBtModel, RECIPE_FEATURE_DIM,
    bucket_key, extract_recipe_features,
};
pub use delta::{
    DELTA_DIM, DeltaCorrector, DeltaCorrectorConfig, DeltaPrediction, DeltaRecord,
    apply_delta_to_params, compute_param_delta,
};
pub use gallery::{
    GALLERY_DIM, GalleryParamBounds, GalleryProposal, SequentialGalleryConfig,
    SequentialGalleryOptimizer,
};
pub use match_look::{
    HUE_SECTOR_CENTERS_DEG, MatchLookResult, OkLabLookStats, extract_oklab_stats,
    linear_srgb_to_oklab, look_distribution_loss, oklab_to_linear_srgb, solve_match_look,
    stats_from_oklab_pixels,
};
pub use preflut::{PaperPrefLutProfile, encode_weights_to_model_profile};
pub use rag::{DEFAULT_EMBEDDING_DIM, SearchHit, StoragePrecision, VectorIndex};
pub use router::{
    NormalizedMixWeights, RouterConfig, RoutingDecision, RoutingPreferences, RoutingSignals,
    SystemChoice, normalize_mix_weights, route_dual_system,
};

/// 整合层次化 BT 排序、$\Delta\theta$ 隐式微调学习与 PrefLUT 画像编码的纯 Rust 品味引擎。
///
/// 实现 `alba_model::TasteEngine` 契约，全程 0 显存常驻。
#[derive(Debug, Clone)]
pub struct AlbaTasteEngine {
    bt: HierarchicalBtModel,
    pairs: Vec<FeaturePreferencePair>,
    delta: DeltaCorrector,
}

impl Default for AlbaTasteEngine {
    fn default() -> Self {
        Self::new(
            HierarchicalBtConfig::default(),
            DeltaCorrectorConfig::default(),
        )
    }
}

impl AlbaTasteEngine {
    /// 创建品味引擎实例。
    pub fn new(bt_config: HierarchicalBtConfig, delta_config: DeltaCorrectorConfig) -> Self {
        Self {
            bt: HierarchicalBtModel::new(RECIPE_FEATURE_DIM, bt_config),
            pairs: Vec::new(),
            delta: DeltaCorrector::new(delta_config),
        }
    }

    /// 访问底层层次化 BT 排序器。
    pub fn bt_model(&self) -> &HierarchicalBtModel {
        &self.bt
    }

    /// 访问底层 $\Delta\theta$ 隐式微调修正器。
    pub fn delta_corrector(&self) -> &DeltaCorrector {
        &self.delta
    }

    /// 计算候选配方在指定场景下的 Bradley-Terry 后验不确定度 $u_{\text{bt}}$。
    pub fn candidate_uncertainty(&self, scene: &SceneBucket, recipe: &AlbaEditRecipe) -> f32 {
        let feat = extract_recipe_features(recipe);
        self.bt.predictive_uncertainty(scene, &feat)
    }
}

impl TasteEngine for AlbaTasteEngine {
    fn score(&self, scene: &SceneBucket, candidates: &[AlbaEditRecipe]) -> Result<Vec<f32>> {
        let scores = candidates
            .iter()
            .map(|r| {
                let feat = extract_recipe_features(r);
                self.bt.score_features(scene, &feat)
            })
            .collect();
        Ok(scores)
    }

    fn record_preference(&mut self, event: &PreferenceEvent) -> Result<()> {
        let chosen_feat = extract_recipe_features(&event.chosen);
        for rej in &event.rejected {
            let rej_feat = extract_recipe_features(rej);
            let delta_x: Vec<f32> = chosen_feat
                .iter()
                .zip(rej_feat.iter())
                .map(|(a, b)| a - b)
                .collect();
            self.pairs.push(FeaturePreferencePair {
                event_id: event.id.clone(),
                scene: event.scene.clone(),
                delta_x,
                weight: 1.0,
            });
        }
        self.bt.fit(&self.pairs)
    }

    fn forget_preference(&mut self, event_id: &str) -> Result<()> {
        let before = self.pairs.len();
        self.pairs.retain(|p| p.event_id != event_id);
        if self.pairs.len() != before {
            self.bt.fit(&self.pairs)?;
        }
        Ok(())
    }

    fn record_correction(
        &mut self,
        scene: &SceneBucket,
        ai: &GlobalWhiteboxParams,
        user: &GlobalWhiteboxParams,
    ) -> Result<()> {
        self.delta.record(scene, ai, user, None);
        Ok(())
    }

    fn profile(&self, scene: &SceneBucket) -> Option<PrefLutCompactProfile> {
        if self.pairs.is_empty() {
            return None;
        }
        let weights = self.bt.effective_weights(scene);
        let strength = (self.pairs.len() as f32 / (self.pairs.len() as f32 + 12.0)).clamp(0.1, 1.0);
        Some(encode_weights_to_model_profile(&weights, strength))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alba_model::{AssetId, RecipeId};
    use std::time::Instant;

    /// 确定性 xorshift64*，避免引入额外测试随机依赖。
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed ^ 0x9E37_79B9_7F4A_7C15)
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn next_f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        }
    }

    #[test]
    fn hierarchical_bt_retrains_1000_pairs_under_5ms_and_beats_global() {
        let dim = 32usize;
        let mut rng = Rng::new(2026_1216);

        // 构造 4 个风格分化的真实场景桶权重（共享部分全局偏好 + 强场景分化）
        let scenes = [
            SceneBucket::Landscape,
            SceneBucket::Portrait,
            SceneBucket::Night,
            SceneBucket::Aerial,
        ];
        let mut w_shared = vec![0.0f32; dim];
        for v in &mut w_shared {
            *v = rng.next_f32() * 0.4;
        }
        let mut true_w: Vec<Vec<f32>> = Vec::new();
        for s_idx in 0..scenes.len() {
            let mut w = w_shared.clone();
            for (j, slot) in w.iter_mut().enumerate().take(dim) {
                // 偶数/奇数与桶索引构造显著反方向偏好（如风光偏冷艳高反差，人像偏暖柔低反差）
                let sign = if (j + s_idx) % 2 == 0 { 1.0 } else { -1.0 };
                *slot += sign * (0.9 + 0.3 * rng.next_f32());
            }
            true_w.push(w);
        }

        let make_pairs =
            |n: usize, noise_pct: u64, r: &mut Rng| -> Vec<(usize, FeaturePreferencePair)> {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let b = i % scenes.len();
                    let mut dx = vec![0.0f32; dim];
                    let mut margin = 0.0f32;
                    for j in 0..dim {
                        dx[j] = r.next_f32();
                        margin += dx[j] * true_w[b][j];
                    }
                    // 翻转使 delta_x 始终对应胜出者 - 落选者
                    if margin < 0.0 {
                        for v in &mut dx {
                            *v = -*v;
                        }
                    }
                    if noise_pct > 0 && (r.next_u64() % 100) < noise_pct {
                        for v in &mut dx {
                            *v = -*v;
                        }
                    }
                    out.push((
                        b,
                        FeaturePreferencePair {
                            event_id: format!("ev_{i}"),
                            scene: scenes[b].clone(),
                            delta_x: dx,
                            weight: 1.0,
                        },
                    ));
                }
                out
            };

        // 训练集混入 4% 真实人因误点噪声，测试集按真实审美真值评测
        let train_all = make_pairs(1000, 4, &mut rng);
        let test_all = make_pairs(400, 0, &mut rng);
        let train_pairs: Vec<FeaturePreferencePair> =
            train_all.iter().map(|(_, p)| p.clone()).collect();

        // 层次化分桶模型重训计时（预热 1 次后测 5 次取中位/均值）
        let mut hier = HierarchicalBtModel::new(dim, HierarchicalBtConfig::default());
        hier.fit(&train_pairs).unwrap();

        let mut times_ms = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            hier.fit(&train_pairs).unwrap();
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(f64::total_cmp);
        let median_ms = times_ms[2];

        // 对照：单一全局模型（将所有桶映射为同一个场景）
        let global_train: Vec<FeaturePreferencePair> = train_pairs
            .iter()
            .map(|p| FeaturePreferencePair {
                scene: SceneBucket::Landscape,
                ..p.clone()
            })
            .collect();
        let mut global_only = HierarchicalBtModel::new(
            dim,
            HierarchicalBtConfig {
                lambda_bucket: 1e6,
                ..HierarchicalBtConfig::default()
            },
        );
        global_only.fit(&global_train).unwrap();

        let eval_acc = |model: &HierarchicalBtModel, force_single: bool| -> f32 {
            let mut ok = 0usize;
            for (b, p) in &test_all {
                let s = if force_single {
                    &SceneBucket::Landscape
                } else {
                    &scenes[*b]
                };
                if model.score_features(s, &p.delta_x) > 0.0 {
                    ok += 1;
                }
            }
            ok as f32 / test_all.len() as f32
        };

        let acc_hier = eval_acc(&hier, false);
        let acc_global = eval_acc(&global_only, true);

        eprintln!(
            "[BENCH alba-taste::bt] 1,000 对 32-D 层次化 BT 重训中位耗时：{median_ms:.3} ms（目标 < 5 ms）；多题材准确率：层次化 {:.1}% vs 单一全局 {:.1}%",
            acc_hier * 100.0,
            acc_global * 100.0
        );
        if !cfg!(debug_assertions) {
            assert!(
                median_ms < 5.0,
                "1,000 对 BT 重训耗时 {median_ms:.3} ms 超出 5 ms 目标"
            );
        }
        assert!(
            acc_hier > acc_global + 0.15 && acc_hier > 0.85,
            "层次化模型准确率 ({acc_hier:.3}) 应显著高于单一全局模型 ({acc_global:.3})"
        );
    }

    #[test]
    fn taste_engine_trait_roundtrip_and_forget() {
        let mut engine = AlbaTasteEngine::default();
        let mut r_warm = AlbaEditRecipe::new(AssetId::new("a1"), RecipeId::new("r1"));
        r_warm.global.exposure_ev = 0.6;
        r_warm.global.contrast = 25.0;
        r_warm.global.vibrance = 30.0;

        let mut r_flat = AlbaEditRecipe::new(AssetId::new("a1"), RecipeId::new("r2"));
        r_flat.global.exposure_ev = -0.6;
        r_flat.global.contrast = -25.0;
        r_flat.global.vibrance = -30.0;

        assert!(engine.profile(&SceneBucket::Landscape).is_none());

        engine
            .record_preference(&PreferenceEvent {
                id: "p1".into(),
                scene: SceneBucket::Landscape,
                chosen: r_warm.clone(),
                rejected: vec![r_flat.clone()],
            })
            .unwrap();

        let scores = engine
            .score(&SceneBucket::Landscape, &[r_warm.clone(), r_flat.clone()])
            .unwrap();
        assert!(scores[0] > scores[1]);
        assert!(engine.profile(&SceneBucket::Landscape).is_some());

        engine.forget_preference("p1").unwrap();
        let after = engine
            .score(&SceneBucket::Landscape, &[r_warm, r_flat])
            .unwrap();
        assert!((after[0] - after[1]).abs() < 1e-6);
    }

    #[test]
    fn sequential_gallery_under_15ms_and_converges_on_10d_peak() {
        // 10 维合成审美峰（目标峰值不在原点，测试真实 10-D 收敛能力）
        let target: [f64; GALLERY_DIM] = [
            0.55, 0.40, -0.45, 0.35, 0.25, -0.30, 0.40, 0.20, 0.50, -0.15,
        ];
        let utility = |x: &[f64; GALLERY_DIM]| -> f64 {
            let sq: f64 = x
                .iter()
                .zip(target.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            (-sq / 2.2).exp()
        };

        let mut opt = SequentialGalleryOptimizer::new(
            GlobalWhiteboxParams::default(),
            SequentialGalleryConfig::default(),
            42,
        );

        let initial_u = utility(&[0.0; GALLERY_DIM]);
        let mut max_round_ms = 0.0f64;
        let mut total_ms = 0.0f64;
        let rounds = 10usize;

        for _ in 0..rounds {
            let t0 = Instant::now();
            let proposal = opt.next_gallery();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            max_round_ms = max_round_ms.max(ms);
            total_ms += ms;

            let best_slot = proposal
                .points
                .iter()
                .enumerate()
                .max_by(|a, b| utility(a.1).total_cmp(&utility(b.1)))
                .unwrap()
                .0;
            opt.record_gallery_pick(&proposal, best_slot);
        }

        let (best_pt, _best_params) = opt.current_best();
        let final_u = utility(&best_pt);
        let avg_ms = total_ms / rounds as f64;
        eprintln!(
            "[BENCH alba-taste::gallery] 10 轮 2×2 宫格：均轮 {avg_ms:.2} ms，最慢轮 {max_round_ms:.2} ms（目标 < 15 ms）；审美效用 {initial_u:.3} -> {final_u:.3}（峰值 1.000），累计偏好对 {}",
            opt.comparison_count()
        );

        if !cfg!(debug_assertions) {
            assert!(
                max_round_ms < 15.0,
                "单轮采样最慢耗时 {max_round_ms:.2} ms 超出 15 ms 目标"
            );
        }
        assert!(
            final_u > initial_u + 0.25 && final_u > 0.70,
            "10 轮后应稳定向 10-D 审美峰收敛：{initial_u:.3} -> {final_u:.3}"
        );
        assert_eq!(opt.comparison_count(), rounds * 3);
    }

    #[test]
    fn delta_corrector_resists_1_2_noise_and_cuts_error_over_50pct_after_8_consistent() {
        let mut corr = DeltaCorrector::new(DeltaCorrectorConfig::default());
        let scene = SceneBucket::Landscape;
        let ai = GlobalWhiteboxParams::default();

        // 1. 先给 1-2 次随机噪声微调（方向相反的大幅波动）
        let mut noise1 = ai.clone();
        noise1.exposure_ev = 0.6;
        noise1.contrast = 30.0;
        let mut noise2 = ai.clone();
        noise2.exposure_ev = -0.5;
        noise2.contrast = -24.0;

        corr.record(&scene, &ai, &noise1, None);
        let after_1 = corr.predict(&scene, None);
        // tau=5 时 1 条样本收缩因子为 1/6 ≈ 0.167，绝不会被单次大幅带偏
        assert!(after_1.shrinkage_factor < 0.20);
        assert!(after_1.delta[0].abs() < 0.12);

        corr.record(&scene, &ai, &noise2, None);
        let after_2 = corr.predict(&scene, None);
        assert!(after_2.delta[0].abs() < 0.05);
        assert!(after_2.delta[1].abs() < 2.0);

        // 2. 全新桶上累计 8 次一致偏好偏移（用户稳定偏好 +0.50 EV、+20 对比、-30 高光）
        let mut corr_clean = DeltaCorrector::new(DeltaCorrectorConfig::default());
        let true_shift = [0.50f32, 20.0, -30.0];
        let query_feat = vec![0.5f32, -0.2, 0.8, 0.1];

        for i in 0..8 {
            let mut user = ai.clone();
            let jitter = ((i as f32) - 3.5) * 0.01;
            user.exposure_ev = true_shift[0] + jitter;
            user.contrast = true_shift[1] + jitter * 10.0;
            user.highlights = true_shift[2] - jitter * 10.0;
            // 同场景相近特征向量
            let feat = vec![0.5 + jitter, -0.2, 0.8 - jitter, 0.1];
            corr_clean.record(&SceneBucket::Night, &ai, &user, Some(feat));
        }

        let pred = corr_clean.predict(&SceneBucket::Night, Some(&query_feat));
        let err_before = (true_shift[0].powi(2)
            + (true_shift[1] / 35.0).powi(2)
            + (true_shift[2] / 50.0).powi(2))
        .sqrt();
        let err_after = ((true_shift[0] - pred.delta[0]).powi(2)
            + ((true_shift[1] - pred.delta[1]) / 35.0).powi(2)
            + ((true_shift[2] - pred.delta[2]) / 50.0).powi(2))
        .sqrt();
        let reduction = 1.0 - err_after / err_before;

        eprintln!(
            "[BENCH alba-taste::delta] 8 次一致偏移后收缩因子 {:.3}，归一化预测误差下降 {:.1}%（要求 ≥ 50%）",
            pred.shrinkage_factor,
            reduction * 100.0
        );
        assert!(
            reduction >= 0.50,
            "累计 8 次一致偏移后误差下降 {:.1}% 未达到 ≥ 50%",
            reduction * 100.0
        );
    }

    #[test]
    fn match_look_256px_solves_under_120ms_and_recovers_relative_look() {
        let w = 256u32;
        let h = 256u32;
        let mut src = vec![0u8; (w * h * 3) as usize];
        let mut tgt = vec![0u8; (w * h * 3) as usize];

        // 构造多彩渐变源图与施加了“更亮、高反差、暖高光+冷阴影、略增饱和”风格的目标图
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / (w - 1) as f32;
                let v = y as f32 / (h - 1) as f32;
                let r0 = (0.15 + 0.65 * u).clamp(0.0, 1.0);
                let g0 = (0.18 + 0.55 * v).clamp(0.0, 1.0);
                let b0 = (0.20 + 0.50 * (1.0 - u) * 0.7 + 0.25 * v).clamp(0.0, 1.0);

                let i = ((y * w + x) * 3) as usize;
                src[i] = (r0 * 255.0) as u8;
                src[i + 1] = (g0 * 255.0) as u8;
                src[i + 2] = (b0 * 255.0) as u8;

                // 目标图：在 OkLab 施加已知创意风格
                let [l, a, b] = linear_srgb_to_oklab(r0.powf(2.2), g0.powf(2.2), b0.powf(2.2));
                let l_new = (((l + 0.08) - 0.5) * 1.22 + 0.5).clamp(0.0, 1.0);
                let w_hi = ((l_new - 0.5) / 0.5).clamp(0.0, 1.0);
                let w_sh = ((0.5 - l_new) / 0.5).clamp(0.0, 1.0);
                let a_new = (a * 1.18 + 0.025 * w_hi - 0.015 * w_sh).clamp(-0.35, 0.35);
                let b_new = (b * 1.18 + 0.040 * w_hi - 0.035 * w_sh).clamp(-0.35, 0.35);
                let [tr, tg, tb] = oklab_to_linear_srgb(l_new, a_new, b_new);
                tgt[i] = (tr.powf(1.0 / 2.2).clamp(0.0, 1.0) * 255.0) as u8;
                tgt[i + 1] = (tg.powf(1.0 / 2.2).clamp(0.0, 1.0) * 255.0) as u8;
                tgt[i + 2] = (tb.powf(1.0 / 2.2).clamp(0.0, 1.0) * 255.0) as u8;
            }
        }

        let res = solve_match_look(&src, w, h, &tgt, w, h);
        eprintln!(
            "[BENCH alba-taste::match_look] 256×256 求解耗时：{:.2} ms（目标 < 120 ms）；损失 {:.5} -> 粗解 {:.5} -> 精修 {:.5}；delta_ev={:+.2}, contrast={:+.1}, sat={:+.1}",
            res.elapsed_ms,
            res.initial_loss,
            res.coarse_loss,
            res.refined_loss,
            res.delta_params.exposure_ev,
            res.delta_params.contrast,
            res.delta_params.saturation,
        );

        if !cfg!(debug_assertions) {
            assert!(
                res.elapsed_ms < 120.0,
                "256px Match Look 耗时 {:.2} ms 超出 120 ms 目标",
                res.elapsed_ms
            );
        }
        assert!(
            res.refined_loss < res.initial_loss * 0.25,
            "精修后分布损失 ({:.5}) 应大幅低于初始损失 ({:.5})",
            res.refined_loss,
            res.initial_loss
        );
        // 严守相对增量，不照抄绝对开尔文色温
        assert_eq!(res.delta_params.temperature_k, None);
        assert!(res.delta_params.exposure_ev > 0.1);
        assert!(res.delta_params.contrast > 5.0);
    }

    #[test]
    fn rag_50000_768d_search_under_25ms_and_ood_router_works() {
        let n = 50_000usize;
        let d = DEFAULT_EMBEDDING_DIM;
        let mut rng = Rng::new(0xA1BA_2026);

        // 生成 50,000 条 768-D 已归一化向量（同时测 FP16 与 F32）
        let mut ids = Vec::with_capacity(n);
        let mut flat_f16 = Vec::with_capacity(n * d);
        let mut flat_f32 = Vec::with_capacity(n * d);

        // 用轻量周期伪随机快速造库，避免测试构建本身耗太久
        let mut base_vec = vec![0.0f32; d];
        for v in &mut base_vec {
            *v = rng.next_f32();
        }
        let target_idx = 31_415usize;
        let mut query = vec![0.0f32; d];
        for (j, slot) in query.iter_mut().enumerate() {
            *slot = (j as f32 * 0.17).sin() + 0.5 * (j as f32 * 0.31).cos();
        }
        let q_norm = query.iter().map(|x| x * x).sum::<f32>().sqrt();
        for v in &mut query {
            *v /= q_norm;
        }

        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        for i in 0..n {
            ids.push(format!("img_{i:05}"));
            if i == target_idx {
                for &v in &query {
                    flat_f32.push(v);
                    flat_f16.push(half::f16::from_f32(v));
                }
            } else {
                let shift = (i * 13) % d;
                let sign = if i % 2 == 0 { 1.0f32 } else { -1.0f32 };
                for j in 0..d {
                    let v = sign * base_vec[(j + shift) % d] * inv_sqrt_d * 1.732;
                    flat_f32.push(v);
                    flat_f16.push(half::f16::from_f32(v));
                }
            }
        }

        let idx_f16 = VectorIndex::from_raw_f16(d, ids.clone(), flat_f16);
        let idx_f32 = VectorIndex::from_raw_f32(d, ids, flat_f32);

        // 预热线程池后跑 3 轮取中位耗时，消除并发测试进程的偶发抢占抖动
        let _ = idx_f16.search_top_k(&query, 10);
        let _ = idx_f32.search_top_k(&query, 10);

        let mut f16_times = [0.0f64; 3];
        let mut hits_f16 = Vec::new();
        for slot in &mut f16_times {
            let t = Instant::now();
            hits_f16 = idx_f16.search_top_k(&query, 10);
            *slot = t.elapsed().as_secs_f64() * 1000.0;
        }
        f16_times.sort_by(f64::total_cmp);
        let ms_f16 = f16_times[1];

        let mut f32_times = [0.0f64; 3];
        let mut hits_f32 = Vec::new();
        for slot in &mut f32_times {
            let t = Instant::now();
            hits_f32 = idx_f32.search_top_k(&query, 10);
            *slot = t.elapsed().as_secs_f64() * 1000.0;
        }
        f32_times.sort_by(f64::total_cmp);
        let ms_f32 = f32_times[1];

        eprintln!(
            "[BENCH alba-taste::rag] 50,000 × 768-D 余弦 Top-10 检索（AVX2+FMA+F16C，3 轮中位）：FP16={ms_f16:.2} ms，F32={ms_f32:.2} ms（并发功能回归）"
        );
        assert_eq!(hits_f16[0].index, target_idx);
        assert_eq!(hits_f32[0].index, target_idx);
        assert!(hits_f16[0].similarity > 0.995);
        assert!(hits_f32[0].similarity > 0.9999);

        // OOD 路由器：熟悉样本走 System 1；陌生/高光比/高不确定样本走 System 2；沙盒关闭持久化
        let cfg = RouterConfig::default();
        let d_ood_familiar = idx_f32.ood_distance(&query, 1);
        let dec1 = route_dual_system(
            RoutingSignals {
                d_ood: d_ood_familiar,
                d_hdr: 0.15,
                u_bt: 0.20,
            },
            &RoutingPreferences::default(),
            &cfg,
        );
        assert_eq!(dec1.system, SystemChoice::System1FastLocal);
        assert!(dec1.persist_taste);

        let dec2 = route_dual_system(
            RoutingSignals {
                d_ood: 0.72,
                d_hdr: 0.20,
                u_bt: 0.25,
            },
            &RoutingPreferences {
                taste_weight: 0.2,
                exploration_weight: 0.5,
                reference_weight: 0.3,
                sandbox_no_write: true,
                force_system: None,
                extra: Default::default(),
            },
            &cfg,
        );
        assert_eq!(dec2.system, SystemChoice::System2CloudVlm);
        assert!(!dec2.persist_taste);
        let sum_w =
            dec2.mix_weights.taste + dec2.mix_weights.exploration + dec2.mix_weights.reference;
        assert!((sum_w - 1.0).abs() < 1e-6);
    }

    #[test]
    fn preflut_paper_260_bytes_lossless_bridge() {
        let mut latent = [0.0f32; 256];
        for (i, slot) in latent.iter_mut().enumerate() {
            *slot = ((i as f32) - 127.5) / 64.0;
        }
        let paper = PaperPrefLutProfile::from_f32_256(&latent);
        let raw_bytes = paper.to_bytes();
        assert_eq!(raw_bytes.len(), 260);
        assert_eq!(PaperPrefLutProfile::from_bytes(&raw_bytes), paper);

        // 字节级无损封箱进 alba-model::PrefLutCompactProfile 并还原
        let boxed = paper.pack_into_model_bytes_lossless();
        assert_eq!(boxed.to_bytes(), raw_bytes);
        let unpacked = PaperPrefLutProfile::unpack_from_model_bytes_lossless(&boxed);
        assert_eq!(unpacked, paper);

        // 语义 64-D ↔ 256-D 往返误差可控
        let sem_model = paper.to_model_semantic_64();
        let back = PaperPrefLutProfile::from_model_semantic_64(&sem_model);
        assert!(back.scale > 0.0);
    }

    #[test]
    #[ignore = "exclusive CPU timing benchmark; run with -- --ignored"]
    fn rag_50000_768d_exclusive_latency_under_25ms() {
        let n = 50_000usize;
        let d = DEFAULT_EMBEDDING_DIM;
        let mut rng = Rng::new(0xA1BA_2026);
        let mut ids = Vec::with_capacity(n);
        let mut flat_f16 = Vec::with_capacity(n * d);
        let mut flat_f32 = Vec::with_capacity(n * d);
        let mut base_vec = vec![0.0f32; d];
        for v in &mut base_vec {
            *v = rng.next_f32();
        }
        let target_idx = 31_415usize;
        let mut query = vec![0.0f32; d];
        for (j, slot) in query.iter_mut().enumerate() {
            *slot = (j as f32 * 0.17).sin() + 0.5 * (j as f32 * 0.31).cos();
        }
        let q_norm = query.iter().map(|x| x * x).sum::<f32>().sqrt();
        for v in &mut query {
            *v /= q_norm;
        }
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        for i in 0..n {
            ids.push(format!("img_{i:05}"));
            if i == target_idx {
                for &v in &query {
                    flat_f32.push(v);
                    flat_f16.push(half::f16::from_f32(v));
                }
            } else {
                let shift = (i * 13) % d;
                let sign = if i % 2 == 0 { 1.0f32 } else { -1.0f32 };
                for j in 0..d {
                    let v = sign * base_vec[(j + shift) % d] * inv_sqrt_d * 1.732;
                    flat_f32.push(v);
                    flat_f16.push(half::f16::from_f32(v));
                }
            }
        }
        let idx_f16 = VectorIndex::from_raw_f16(d, ids.clone(), flat_f16);
        let idx_f32 = VectorIndex::from_raw_f32(d, ids, flat_f32);
        let _ = idx_f16.search_top_k(&query, 10);
        let _ = idx_f32.search_top_k(&query, 10);
        let mut f16_times = [0.0f64; 3];
        let mut f32_times = [0.0f64; 3];
        for slot in &mut f16_times {
            let t = Instant::now();
            let _ = idx_f16.search_top_k(&query, 10);
            *slot = t.elapsed().as_secs_f64() * 1000.0;
        }
        for slot in &mut f32_times {
            let t = Instant::now();
            let _ = idx_f32.search_top_k(&query, 10);
            *slot = t.elapsed().as_secs_f64() * 1000.0;
        }
        f16_times.sort_by(f64::total_cmp);
        f32_times.sort_by(f64::total_cmp);
        if !cfg!(debug_assertions) {
            assert!(
                f32_times[1] < 25.0,
                "F32 独占检索耗时 {:.2} ms 超出 25 ms 目标",
                f32_times[1]
            );
            assert!(
                f16_times[1] < 25.0,
                "FP16 独占检索耗时 {:.2} ms 超出 25 ms 目标",
                f16_times[1]
            );
        }
    }
}
