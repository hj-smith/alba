//! 双系统 OOD 置信度路由器（System 1 本地毫秒肌肉记忆 ⇄ System 2 云端/深度大模型大脑）。
//!
//! 综合三项信号做出透明、可解释的路由决策：
//! - `d_ood`：当前画面相对个人灵感/品味库的向量分布外距离（0…1）；
//! - `d_hdr`：高光溢出/大光比极端动态范围指标（0…1）；
//! - `u_bt`：层次化 Bradley-Terry 排序器的后验预测不确定度；
//!
//! 同时完全支持用户自由混配三路创作权重（个人品味 / 隔离探索 / 参考图）与“品味沙盒不写入”标志。

use alba_model::Extra;
use serde::{Deserialize, Serialize};

/// 路由选择的执行系统。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemChoice {
    /// 快系统：本地纯 Rust + 轻量模型毫秒级直接出图
    System1FastLocal,
    /// 慢系统：交由云端旗舰多模态大模型 / Agent 深度推理与精修
    System2CloudVlm,
}

/// 路由输入信号（来自 `alba-cull`、`alba-taste::rag` 与 `alba-taste::bt`）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutingSignals {
    /// 视觉嵌入 OOD 距离（0 = 极熟悉，1 = 完全陌生）
    pub d_ood: f32,
    /// 极端大光比/高光暗部压力指标（0 = 常规光比，1 = 极端高动态范围）
    pub d_hdr: f32,
    /// Bradley-Terry 后验预测不确定度（>= 0，越大越没把握）
    pub u_bt: f32,
}

/// 路由器阈值配置。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterConfig {
    /// 触发 System 2 的单指标 `d_ood` 上限
    pub max_d_ood: f32,
    /// 触发 System 2 的单指标 `d_hdr` 上限
    pub max_d_hdr: f32,
    /// 触发 System 2 的单指标 `u_bt` 上限
    pub max_u_bt: f32,
    /// 综合风险分阈值（0…1，超过即转交 System 2）
    pub combined_risk_threshold: f32,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            max_d_ood: 0.42,
            max_d_hdr: 0.55,
            max_u_bt: 0.65,
            combined_risk_threshold: 0.58,
        }
    }
}

/// 用户的自由创作控制项（全自由权重混配 + 品味沙盒不写入开关 + 手动强制系统）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RoutingPreferences {
    /// 个人品味先验权重（>= 0）
    pub taste_weight: f32,
    /// 脱离个人历史、独立新鲜探索的权重（>= 0）
    pub exploration_weight: f32,
    /// 指定参考图 / 预设目标的权重（>= 0）
    pub reference_weight: f32,
    /// “品味沙盒不写入”标志：为 `true` 时，本次全部交互与微调绝不写入长期品味库
    pub sandbox_no_write: bool,
    /// 用户显式指定执行系统（`None` = 自动按置信度路由）
    pub force_system: Option<SystemChoice>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for RoutingPreferences {
    fn default() -> Self {
        Self {
            taste_weight: 0.7,
            exploration_weight: 0.15,
            reference_weight: 0.15,
            sandbox_no_write: false,
            force_system: None,
            extra: Extra::new(),
        }
    }
}

/// 归一化后的三路创作混配权重（总和为 1.0）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedMixWeights {
    pub taste: f32,
    pub exploration: f32,
    pub reference: f32,
}

/// 双系统路由器输出的完整决策。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutingDecision {
    pub system: SystemChoice,
    /// 对 System 1 直接出图的把握度（0…1，越高越稳）
    pub confidence: f32,
    /// 综合风险分（0…1）
    pub risk_score: f32,
    /// 归一化三路创作混配权重
    pub mix_weights: NormalizedMixWeights,
    /// 本次结果是否允许沉淀写入长期品味记忆（`!sandbox_no_write`）
    pub persist_taste: bool,
    /// 面向用户与日志的中文路由依据
    pub reasons: Vec<String>,
}

/// 归一化自由创作权重（若用户全填 0，则退回等权探索，不报错不拒收）。
pub fn normalize_mix_weights(prefs: &RoutingPreferences) -> NormalizedMixWeights {
    let t = prefs.taste_weight.max(0.0);
    let e = prefs.exploration_weight.max(0.0);
    let r = prefs.reference_weight.max(0.0);
    let sum = t + e + r;
    if sum <= 1e-6 {
        NormalizedMixWeights {
            taste: 0.0,
            exploration: 1.0,
            reference: 0.0,
        }
    } else {
        NormalizedMixWeights {
            taste: t / sum,
            exploration: e / sum,
            reference: r / sum,
        }
    }
}

/// 执行双系统 OOD 置信度路由决策。
pub fn route_dual_system(
    signals: RoutingSignals,
    prefs: &RoutingPreferences,
    config: &RouterConfig,
) -> RoutingDecision {
    let d_ood = signals.d_ood.clamp(0.0, 1.0);
    let d_hdr = signals.d_hdr.clamp(0.0, 1.0);
    let u_bt = signals.u_bt.max(0.0);

    let ood_ratio = (d_ood / config.max_d_ood.max(1e-4)).clamp(0.0, 1.5);
    let hdr_ratio = (d_hdr / config.max_d_hdr.max(1e-4)).clamp(0.0, 1.5);
    let bt_ratio = (u_bt / config.max_u_bt.max(1e-4)).clamp(0.0, 1.5);

    let risk_score = (0.45 * ood_ratio + 0.30 * hdr_ratio + 0.25 * bt_ratio).clamp(0.0, 1.0);
    let confidence = (1.0 - risk_score).clamp(0.0, 1.0);
    let mix_weights = normalize_mix_weights(prefs);
    let persist_taste = !prefs.sandbox_no_write;

    let mut reasons = Vec::new();
    if prefs.sandbox_no_write {
        reasons.push("已开启品味沙盒模式（不写入长期品味记忆）".into());
    }

    if let Some(forced) = prefs.force_system {
        reasons.push(match forced {
            SystemChoice::System1FastLocal => "用户指定走 System 1 本地快修".into(),
            SystemChoice::System2CloudVlm => "用户指定交由 System 2 大模型精修".into(),
        });
        return RoutingDecision {
            system: forced,
            confidence,
            risk_score,
            mix_weights,
            persist_taste,
            reasons,
        };
    }

    let mut need_system2 = false;
    if d_ood > config.max_d_ood {
        need_system2 = true;
        reasons.push(format!(
            "场景分布外距离 d_ood={d_ood:.2} 超阈值 {:.2}",
            config.max_d_ood
        ));
    }
    if d_hdr > config.max_d_hdr {
        need_system2 = true;
        reasons.push(format!(
            "极端光比/高光压力 d_hdr={d_hdr:.2} 超阈值 {:.2}",
            config.max_d_hdr
        ));
    }
    if u_bt > config.max_u_bt {
        need_system2 = true;
        reasons.push(format!(
            "品味排序不确定度 u_bt={u_bt:.2} 超阈值 {:.2}",
            config.max_u_bt
        ));
    }
    if risk_score >= config.combined_risk_threshold {
        need_system2 = true;
        reasons.push(format!(
            "综合风险分 {risk_score:.2} 达阈值 {:.2}",
            config.combined_risk_threshold
        ));
    }
    // 高探索权重下优先交由 System 2 跳出历史习惯发散创意
    if mix_weights.exploration >= 0.70 {
        need_system2 = true;
        reasons.push(format!(
            "独立探索权重 {:.0}% 较高，交由 System 2 创意发散",
            mix_weights.exploration * 100.0
        ));
    }

    let system = if need_system2 {
        SystemChoice::System2CloudVlm
    } else {
        reasons.push(format!(
            "三项指标均在把握区间内（置信度 {:.0}%），走 System 1 毫秒快修",
            confidence * 100.0
        ));
        SystemChoice::System1FastLocal
    };

    RoutingDecision {
        system,
        confidence,
        risk_score,
        mix_weights,
        persist_taste,
        reasons,
    }
}
