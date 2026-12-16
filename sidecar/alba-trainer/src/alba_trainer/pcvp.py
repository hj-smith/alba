"""PCVP（Preference Collapse Verification Protocol）四项防塌缩消融验证协议。

四项强制对照条件：
1. `correct_profile`：使用目标用户自己的真实偏好对生成画像；
2. `swapped_profile`：替换为另一位审美迥异用户的偏好画像；
3. `flipped_preference`：将目标用户所有偏好对 `(pos, neg)` 翻转为 `(neg, pos)`；
4. `shuffled_pairs`：随机打乱跨对配对并随机反转正负关系，破坏偏好一致性。

判定防塌缩通过标准：
- `correct_profile` 相对 `swapped_profile` 与 `flipped_preference` 必须取得显著更低 OkLab ΔE 与更高 PSNR；
- `correct_profile` 预测色偏方向与真实目标方向呈正相关（`direction_cosine > 0`），且显著高于 `flipped_preference` 与 `shuffled_pairs`。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from .color_math import compute_oklab_delta_e, compute_psnr
from .preflut import PrefLutEngine


@dataclass(slots=True)
class PcvpConditionMetrics:
    """单一消融条件在评测集上的汇总指标。"""

    condition: str
    mean_delta_e: float
    mean_psnr_db: float
    mean_mae: float
    mean_direction_cosine: float
    mean_strength: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class PcvpReport:
    """PCVP 四项防塌缩消融完整报告（写入 `metrics.json`）。"""

    test_count: int
    correct_profile: PcvpConditionMetrics
    swapped_profile: PcvpConditionMetrics
    flipped_preference: PcvpConditionMetrics
    shuffled_pairs: PcvpConditionMetrics
    psnr_gain_vs_swapped_db: float
    delta_e_reduction_vs_swapped_pct: float
    psnr_gain_vs_flipped_db: float
    delta_e_reduction_vs_flipped_pct: float
    psnr_gain_vs_shuffled_db: float
    cqs_score: float
    anti_collapse_passed: bool
    verdict: str

    def to_dict(self) -> dict[str, object]:
        return {
            "test_count": self.test_count,
            "conditions": {
                "correct_profile": self.correct_profile.to_dict(),
                "swapped_profile": self.swapped_profile.to_dict(),
                "flipped_preference": self.flipped_preference.to_dict(),
                "shuffled_pairs": self.shuffled_pairs.to_dict(),
            },
            "summary": {
                "psnr_gain_vs_swapped_db": round(self.psnr_gain_vs_swapped_db, 4),
                "delta_e_reduction_vs_swapped_pct": round(self.delta_e_reduction_vs_swapped_pct, 2),
                "psnr_gain_vs_flipped_db": round(self.psnr_gain_vs_flipped_db, 4),
                "delta_e_reduction_vs_flipped_pct": round(self.delta_e_reduction_vs_flipped_pct, 2),
                "psnr_gain_vs_shuffled_db": round(self.psnr_gain_vs_shuffled_db, 4),
                "cqs_score": round(self.cqs_score, 4),
                "anti_collapse_passed": self.anti_collapse_passed,
                "verdict": self.verdict,
            },
        }


def _direction_cosine(neutral: np.ndarray, pred: np.ndarray, target: np.ndarray) -> float:
    """计算预测色彩位移与真实目标色彩位移的余弦相似度。"""
    dp = (pred - neutral).reshape(-1).astype(np.float64)
    dt = (target - neutral).reshape(-1).astype(np.float64)
    np_norm = float(np.linalg.norm(dp))
    nt_norm = float(np.linalg.norm(dt))
    if np_norm < 1e-8 or nt_norm < 1e-8:
        return 0.0
    return float(np.dot(dp, dt) / (np_norm * nt_norm))


def _evaluate_condition(
    engine: PrefLutEngine,
    name: str,
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    test_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    lut_size: int = 33,
) -> PcvpConditionMetrics:
    profile = engine.encode_profile(pairs)
    des: list[float] = []
    psnrs: list[float] = []
    maes: list[float] = []
    cosines: list[float] = []
    strengths: list[float] = []

    for neutral, target in test_pairs:
        pred, _lut, strength = engine.enhance_image(neutral, profile, target_size=lut_size)
        des.append(compute_oklab_delta_e(pred, target))
        psnrs.append(compute_psnr(pred, target))
        maes.append(float(np.mean(np.abs(pred - target))))
        cosines.append(_direction_cosine(neutral, pred, target))
        strengths.append(strength)

    return PcvpConditionMetrics(
        condition=name,
        mean_delta_e=float(np.mean(des)),
        mean_psnr_db=float(np.mean(psnrs)),
        mean_mae=float(np.mean(maes)),
        mean_direction_cosine=float(np.mean(cosines)),
        mean_strength=float(np.mean(strengths)),
    )


def run_pcvp_ablation(
    user_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    other_user_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    test_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    engine: PrefLutEngine | None = None,
    seed: int = 42,
    lut_size: int = 33,
) -> PcvpReport:
    """运行完整的 PCVP 四项防塌缩消融验证协议。

    参数：
        user_pairs:       目标用户的成对偏好 `[(img_pos, img_neg), ...]`
        other_user_pairs: 对照用户的成对偏好（用于 `swapped_profile` 互换画像检验）
        test_pairs:       留出评测集 `[(neutral_img, target_user_edited_img), ...]`
    """
    if not user_pairs or not other_user_pairs or not test_pairs:
        raise ValueError("PCVP 验证要求 user_pairs、other_user_pairs 与 test_pairs 均非空")

    eng = engine or PrefLutEngine(lut_size=17)

    # 1. 正确画像
    m_correct = _evaluate_condition(eng, "correct_profile", user_pairs, test_pairs, lut_size=lut_size)

    # 2. 互换画像（另一位审美不同用户）
    m_swapped = _evaluate_condition(
        eng, "swapped_profile", other_user_pairs, test_pairs, lut_size=lut_size
    )

    # 3. 翻转偏好：(pos, neg) -> (neg, pos)
    flipped_pairs = [(neg, pos) for pos, neg in user_pairs]
    m_flipped = _evaluate_condition(
        eng, "flipped_preference", flipped_pairs, test_pairs, lut_size=lut_size
    )

    # 4. 随机打乱配对与半数符号翻转（破坏信号一致性）
    rng = np.random.default_rng(seed)
    n = len(user_pairs)
    perm = rng.permutation(n)
    shuffled_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for idx, p_idx in enumerate(perm):
        a, b = user_pairs[idx][0], user_pairs[int(p_idx)][1]
        if idx % 2 == 0:
            shuffled_pairs.append((a, b))
        else:
            shuffled_pairs.append((b, a))
    m_shuffled = _evaluate_condition(
        eng, "shuffled_pairs", shuffled_pairs, test_pairs, lut_size=lut_size
    )

    psnr_vs_swap = m_correct.mean_psnr_db - m_swapped.mean_psnr_db
    de_red_swap = (
        (m_swapped.mean_delta_e - m_correct.mean_delta_e)
        / max(m_swapped.mean_delta_e, 1e-6)
        * 100.0
    )
    psnr_vs_flip = m_correct.mean_psnr_db - m_flipped.mean_psnr_db
    de_red_flip = (
        (m_flipped.mean_delta_e - m_correct.mean_delta_e)
        / max(m_flipped.mean_delta_e, 1e-6)
        * 100.0
    )
    psnr_vs_shuf = m_correct.mean_psnr_db - m_shuffled.mean_psnr_db

    # CQS：综合抗塌缩得分（结合相对互换/翻转/打乱的 ΔE 下降比例与方向对齐度）
    cqs = float(
        0.4 * max(de_red_swap / 100.0, -1.0)
        + 0.4 * max(de_red_flip / 100.0, -1.0)
        + 0.2 * (m_correct.mean_direction_cosine - m_flipped.mean_direction_cosine) * 0.5
    )

    passed = bool(
        psnr_vs_swap > 1.0
        and de_red_swap > 10.0
        and psnr_vs_flip > 1.0
        and de_red_flip > 10.0
        and psnr_vs_shuf > 0.5
        and m_correct.mean_direction_cosine > 0.25
        and m_correct.mean_direction_cosine > m_flipped.mean_direction_cosine + 0.3
    )

    verdict = (
        "PASS: 画像条件化强有效，无大众均值塌缩风险"
        if passed
        else "WARN: 个性化区分度不足，疑似发生均值塌缩或偏好噪声过大"
    )

    return PcvpReport(
        test_count=len(test_pairs),
        correct_profile=m_correct,
        swapped_profile=m_swapped,
        flipped_preference=m_flipped,
        shuffled_pairs=m_shuffled,
        psnr_gain_vs_swapped_db=psnr_vs_swap,
        delta_e_reduction_vs_swapped_pct=de_red_swap,
        psnr_gain_vs_flipped_db=psnr_vs_flip,
        delta_e_reduction_vs_flipped_pct=de_red_flip,
        psnr_gain_vs_shuffled_db=psnr_vs_shuf,
        cqs_score=cqs,
        anti_collapse_passed=passed,
        verdict=verdict,
    )
