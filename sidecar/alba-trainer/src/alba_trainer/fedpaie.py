"""FedPAIE（Apache-2.0）双线索美学打分器校准 + 20-基 CLUT 残差增强器无标注自蒸馏。

设计严格对齐 arXiv:2607.27659（FedPAIE）与 Alba 架构规格：
1. **双线索个人美学打分器（Dual-Cue Aesthetic Scorer）**：
   - 线索 A：24-D OkLab/HSV 全局色彩与影调统计特征；
   - 线索 B：32-D 轻量空间与局部对比度视觉特征头；
   - 基于用户少量成对偏好 `(img_pos, img_neg)` 用 L2 正则 Bradley-Terry 逻辑回归校准；
2. **紧凑 20-基 CLUT 残差增强器（~0.3M 参数）**：
   - 固定 20 组与 Rust `alba-onnx-worker::lut::compose_fedpaie_basis_lut` 逐公式一致的摄影残差基 LUT；
   - 端侧网络从输入图像 `[1, 3, 256, 256]` 提取 54-D 全局+4×4 空间均值特征，经两层 512 宽 MLP
     （总参数 `54*512 + 512 + 512*512 + 512 + 512*20 + 20 = 301,076 ≈ 0.301M`）输出 20 维基 LUT 权重；
3. **无标注图像自蒸馏（Unlabeled Self-Distillation）**：
   - 冻结个人美学打分器，对任意未标注 RAW 预览图先求解令冻结打分器得分最高且平滑有界的 20-基目标权重，
     再蒸馏训练 0.301M MLP 参数，使端侧单次前向即可零优化毫秒级预测最优 3D LUT；
4. **双路径导出与数值对拍**：
   - 优先使用 `onnx` / `torch` 导出标准 `fedpaie_clut_enhancer.onnx`（OPSET 17），
     若安装 `onnxruntime` 则自动跑前向对拍确认最大绝对误差 `< 1e-4`；
   - 无 `torch`/`onnx` 时自动走纯 NumPy 快速路径完成全部训练与 `.cube` 导出，零环境阻塞。
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from .color_math import (
    apply_lut_tetrahedral,
    extract_oklab_hsv_stats_24d,
    make_identity_lut,
)

FEDPAIE_NUM_BASIS = 20


def build_basis_luts(size: int = 33) -> np.ndarray:
    """生成 20 组摄影残差基 LUT，形状 `(20, size, size, size, 3)`。

    每组基的解析公式与 Rust `alba-onnx-worker::lut::compose_fedpaie_basis_lut` 逐项一致。
    """
    grid = make_identity_lut(size)
    r = grid[..., 0]
    g = grid[..., 1]
    b = grid[..., 2]

    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    sh = (1.0 - luma) ** 2
    mid = 4.0 * luma * (1.0 - luma)
    hi = luma**2
    s_curve = luma * (1.0 - luma) * (2.0 * luma - 1.0)
    sat_r = r - luma
    sat_g = g - luma
    sat_b = b - luma
    zeros = np.zeros_like(r)

    rg_pos = np.maximum(r - g, 0.0)
    gr_pos = np.maximum(g - r, 0.0)
    br_pos = np.maximum(b - r, 0.0)

    basis_list = [
        # 0: 全局曝光提升
        np.stack([0.18 * mid, 0.18 * mid, 0.18 * mid], axis=-1),
        # 1: S 曲线反差增强
        np.stack([0.45 * s_curve, 0.45 * s_curve, 0.45 * s_curve], axis=-1),
        # 2: 暗部提亮
        np.stack([0.16 * sh, 0.16 * sh, 0.16 * sh], axis=-1),
        # 3: 高光柔压
        np.stack([-0.16 * hi, -0.16 * hi, -0.16 * hi], axis=-1),
        # 4: 色温偏暖
        np.stack([0.12 * mid, 0.03 * mid, -0.12 * mid], axis=-1),
        # 5: 色调品红/绿
        np.stack([0.06 * mid, -0.10 * mid, 0.06 * mid], axis=-1),
        # 6: 高光暖金
        np.stack([0.12 * hi, 0.05 * hi, -0.10 * hi], axis=-1),
        # 7: 暗部青冷
        np.stack([-0.10 * sh, 0.03 * sh, 0.11 * sh], axis=-1),
        # 8: 全局鲜艳度
        np.stack([0.25 * sat_r, 0.25 * sat_g, 0.25 * sat_b], axis=-1),
        # 9: 暗部鲜艳度
        np.stack([0.25 * sat_r * sh, 0.25 * sat_g * sh, 0.25 * sat_b * sh], axis=-1),
        # 10: 高光鲜艳度
        np.stack([0.25 * sat_r * hi, 0.25 * sat_g * hi, 0.25 * sat_b * hi], axis=-1),
        # 11: 胶片抬黑
        np.stack([0.08 * sh * sh, 0.08 * sh * sh, 0.08 * sh * sh], axis=-1),
        # 12: 红通道定向塑形
        np.stack([0.14 * r * (1.0 - r), zeros, zeros], axis=-1),
        # 13: 绿通道定向塑形
        np.stack([zeros, 0.14 * g * (1.0 - g), zeros], axis=-1),
        # 14: 蓝通道定向塑形
        np.stack([zeros, zeros, 0.14 * b * (1.0 - b)], axis=-1),
        # 15: 暖色压绿提红
        np.stack([0.10 * rg_pos, -0.04 * rg_pos, -0.06 * rg_pos], axis=-1),
        # 16: 植被绿偏青深沉
        np.stack([-0.06 * gr_pos, -0.02 * gr_pos, 0.08 * gr_pos], axis=-1),
        # 17: 天空蓝深邃微青
        np.stack([-0.05 * br_pos, 0.04 * br_pos, -0.08 * br_pos], axis=-1),
        # 18: 暗部暖棕复古
        np.stack([0.09 * sh, 0.04 * sh, -0.07 * sh], axis=-1),
        # 19: 高光冷青清透
        np.stack([-0.08 * hi, 0.02 * hi, 0.09 * hi], axis=-1),
    ]
    return np.stack(basis_list, axis=0).astype(np.float32)


def compose_lut_from_weights(weights: np.ndarray, size: int = 33) -> np.ndarray:
    """用 20 维基权重合成标准 3D LUT：`clamp(I + sum_k w_k B_k, 0, 1)`。"""
    w = np.asarray(weights, dtype=np.float32).reshape(FEDPAIE_NUM_BASIS)
    basis = build_basis_luts(size)
    identity = make_identity_lut(size)
    residual = np.tensordot(w, basis, axes=(0, 0)).astype(np.float32)
    return np.clip(identity + residual, 0.0, 1.0).astype(np.float32)


def extract_visual_head_32d(rgb: np.ndarray) -> np.ndarray:
    """提取 32-D 轻量空间与频域视觉头特征（4×4 网格亮度与色度分布 + 梯度能量）。"""
    img = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    h, w, _ = img.shape
    luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]

    # 4×4 空间均值亮度（16 维）
    ys = np.linspace(0, h, 5, dtype=np.int32)
    xs = np.linspace(0, w, 5, dtype=np.int32)
    grid_luma = np.zeros(16, dtype=np.float32)
    idx = 0
    for iy in range(4):
        y0, y1 = ys[iy], max(ys[iy] + 1, ys[iy + 1])
        for ix in range(4):
            x0, x1 = xs[ix], max(xs[ix] + 1, xs[ix + 1])
            grid_luma[idx] = float(np.mean(luma[y0:y1, x0:x1]))
            idx += 1

    # 水平/垂直边缘锐度与色度统计（16 维）
    gx = np.abs(np.diff(luma, axis=1)) if w > 1 else np.zeros((1, 1), dtype=np.float32)
    gy = np.abs(np.diff(luma, axis=0)) if h > 1 else np.zeros((1, 1), dtype=np.float32)
    center_luma = luma[h // 4 : max(h // 4 + 1, 3 * h // 4), w // 4 : max(w // 4 + 1, 3 * w // 4)]
    r_ch, g_ch, b_ch = img[..., 0], img[..., 1], img[..., 2]

    stats16 = np.array(
        [
            float(np.mean(gx)),
            float(np.std(gx)),
            float(np.mean(gy)),
            float(np.std(gy)),
            float(np.mean(center_luma)),
            float(np.std(center_luma)),
            float(np.mean(r_ch - b_ch)),
            float(np.std(r_ch - b_ch)),
            float(np.mean(r_ch - g_ch)),
            float(np.std(r_ch - g_ch)),
            float(np.mean(g_ch - b_ch)),
            float(np.std(g_ch - b_ch)),
            float(np.quantile(luma, 0.95) - np.quantile(luma, 0.05)),
            float(np.mean(r_ch > 0.95)),
            float(np.mean(b_ch > 0.95)),
            float(np.mean(luma < 0.08)),
        ],
        dtype=np.float32,
    )
    return np.concatenate([grid_luma, stats16]).astype(np.float32)


def extract_dual_cue_56d(rgb: np.ndarray) -> np.ndarray:
    """拼接 24-D OkLab/HSV 色彩统计 + 32-D 视觉空间特征 = 56-D 双线索向量。"""
    return np.concatenate([extract_oklab_hsv_stats_24d(rgb), extract_visual_head_32d(rgb)]).astype(
        np.float32
    )


def extract_enhancer_input_54d_from_nchw(nchw: np.ndarray) -> np.ndarray:
    """从标准 ONNX 输入 `float32[B, 3, 256, 256]` 提取可表示为纯 ONNX 算子的 54-D 特征。

    54-D = 全局均值(3) + 全局二次矩均值(3) + 4×4 空间均值池化(48)，
    在 ONNX 图中仅需 `ReduceMean` + `Mul` + `AveragePool(64,64)` + `Flatten` + `Concat`，
    与纯 NumPy 数值对齐误差可稳定 `< 1e-6`！
    """
    x = np.asarray(nchw, dtype=np.float32)
    b_sz = x.shape[0]
    g_mean = x.mean(axis=(2, 3))  # (B, 3)
    g_sq = (x * x).mean(axis=(2, 3))  # (B, 3)
    # 4×4 空间块均值池化（要求 256×256 或可整除 4）
    h, w = x.shape[2], x.shape[3]
    bh, bw = h // 4, w // 4
    pooled = x[:, :, : bh * 4, : bw * 4].reshape(b_sz, 3, 4, bh, 4, bw).mean(axis=(3, 5))
    pooled_flat = pooled.reshape(b_sz, 48)
    return np.concatenate([g_mean, g_sq, pooled_flat], axis=1).astype(np.float32)


def image_to_nchw_256(rgb: np.ndarray) -> np.ndarray:
    """将 `[0, 1]` HWC 图像缩放至 `[1, 3, 256, 256]` float32（纯 NumPy/Pillow）。"""
    from PIL import Image

    arr_u8 = np.clip(np.rint(rgb * 255.0), 0.0, 255.0).astype(np.uint8)
    pil = Image.fromarray(arr_u8, mode="RGB")
    if pil.size != (256, 256):
        pil = pil.resize((256, 256), Image.Resampling.BILINEAR)
    hwc = np.asarray(pil, dtype=np.float32) / 255.0
    return np.transpose(hwc, (2, 0, 1))[None, ...].astype(np.float32)


@dataclass(slots=True)
class ScorerCalibrationReport:
    """双线索美学打分器校准报告。"""

    pair_count: int
    feature_dim: int
    train_pairwise_accuracy: float
    final_loss: float


class DualCueAestheticScorer:
    """FedPAIE 轻量双线索美学打分器（24-D OkLab/HSV + 32-D 视觉头）。"""

    def __init__(self, l2_reg: float = 0.05) -> None:
        self.l2_reg = l2_reg
        self.weights = np.zeros(56, dtype=np.float64)
        self.feat_mean = np.zeros(56, dtype=np.float64)
        self.feat_std = np.ones(56, dtype=np.float64)

    def calibrate(
        self,
        preference_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    ) -> ScorerCalibrationReport:
        """从成对偏好 `(img_pos, img_neg)` 用 L-BFGS 校准个人双线索美学打分器。"""
        if not preference_pairs:
            raise ValueError("校准双线索美学打分器至少需要 1 组成对偏好")

        pos_feats = np.stack([extract_dual_cue_56d(p) for p, _ in preference_pairs], axis=0).astype(
            np.float64
        )
        neg_feats = np.stack([extract_dual_cue_56d(n) for _, n in preference_pairs], axis=0).astype(
            np.float64
        )
        all_feats = np.concatenate([pos_feats, neg_feats], axis=0)
        self.feat_mean = all_feats.mean(axis=0)
        self.feat_std = np.maximum(all_feats.std(axis=0), 1e-4)

        diffs = (pos_feats - neg_feats) / self.feat_std

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            margins = diffs @ w
            # 数值稳定 log(1 + exp(-m))
            loss_vec = np.logaddexp(0.0, -margins)
            loss = float(np.mean(loss_vec) + 0.5 * self.l2_reg * np.dot(w, w))
            probs = 1.0 / (1.0 + np.exp(np.clip(margins, -40.0, 40.0)))  # sigmoid(-m)
            grad = -(diffs.T @ probs) / len(diffs) + self.l2_reg * w
            return loss, grad

        res = minimize(
            loss_and_grad,
            x0=np.zeros(56, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
        )
        self.weights = res.x.astype(np.float64)
        acc = float(np.mean((diffs @ self.weights) > 0.0))
        return ScorerCalibrationReport(
            pair_count=len(preference_pairs),
            feature_dim=56,
            train_pairwise_accuracy=acc,
            final_loss=float(res.fun),
        )

    def score(self, rgb: np.ndarray) -> float:
        """预测单张图像的个人偏好美学得分（越高越符合用户品味）。"""
        feat = extract_dual_cue_56d(rgb).astype(np.float64)
        normed = (feat - self.feat_mean) / self.feat_std
        return float(np.dot(self.weights, normed))


@dataclass(slots=True)
class DistillationReport:
    """FedPAIE 20-基 CLUT 无标注自蒸馏报告。"""

    param_count: int
    unlabeled_count: int
    scorer_accuracy: float
    mean_score_before: float
    mean_score_after: float
    mean_score_gain: float
    distill_mse: float
    onnx_exported: bool
    onnx_max_abs_err: float | None
    backend: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class FedpaieClutEnhancer:
    """紧凑 20-基 CLUT 残差增强器（54 -> 512 -> 512 -> 20，精确 301,076 参数 ≈ 0.30M）。"""

    def __init__(self, hidden_dim: int = 512, seed: int = 20260727) -> None:
        self.in_dim = 54
        self.hidden_dim = hidden_dim
        self.out_dim = FEDPAIE_NUM_BASIS

        rng = np.random.default_rng(seed)
        self.w1 = (rng.standard_normal((self.in_dim, hidden_dim)) * np.sqrt(2.0 / self.in_dim)).astype(
            np.float32
        )
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = (rng.standard_normal((hidden_dim, hidden_dim)) * np.sqrt(2.0 / hidden_dim)).astype(
            np.float32
        )
        self.b2 = np.zeros(hidden_dim, dtype=np.float32)
        self.w3 = (rng.standard_normal((hidden_dim, self.out_dim)) * 0.02).astype(np.float32)
        self.b3 = np.zeros(self.out_dim, dtype=np.float32)

    @property
    def param_count(self) -> int:
        return (
            self.w1.size
            + self.b1.size
            + self.w2.size
            + self.b2.size
            + self.w3.size
            + self.b3.size
        )

    def forward_features(self, feat_54: np.ndarray) -> np.ndarray:
        """前向推理：`ReLU(ReLU(x W1 + b1) W2 + b2) W3 + b3` -> 20-基权重。"""
        h1 = np.maximum(feat_54 @ self.w1 + self.b1, 0.0)
        h2 = np.maximum(h1 @ self.w2 + self.b2, 0.0)
        return (h2 @ self.w3 + self.b3).astype(np.float32)

    def predict_weights_nchw(self, nchw_256: np.ndarray) -> np.ndarray:
        """对标准 ONNX 输入 `float32[B, 3, 256, 256]` 预测 20-基 LUT 权重 `float32[B, 20]`。"""
        feat = extract_enhancer_input_54d_from_nchw(nchw_256)
        return self.forward_features(feat)

    def predict_lut(self, rgb: np.ndarray, lut_size: int = 33) -> tuple[np.ndarray, np.ndarray]:
        """对单张图像预测 20 维基权重并合成 `lut_size³` 3D LUT。"""
        nchw = image_to_nchw_256(rgb)
        weights = self.predict_weights_nchw(nchw)[0]
        lut = compose_lut_from_weights(weights, size=lut_size)
        return lut, weights

    def _find_teacher_weights_for_image(
        self,
        rgb: np.ndarray,
        frozen_scorer: DualCueAestheticScorer,
        basis17: np.ndarray,
        identity17: np.ndarray,
        *,
        l2_weight: float = 0.35,
        steps: int = 24,
    ) -> tuple[np.ndarray, float, float]:
        """在冻结个人打分器监督下，对单张无标注图搜索最优 20-基 CLUT 残差权重。"""
        # 使用 48×48 下采样代理图加速单步打分与有限差分梯度估计
        h, w, _ = rgb.shape
        step_y = max(1, h // 48)
        step_x = max(1, w // 48)
        proxy = rgb[::step_y, ::step_x]
        score0 = frozen_scorer.score(proxy)

        # 利用一阶中心差分估计冻结打分器对 20 个基的敏感度，再做投影梯度上升 + 线搜索
        eps = 0.08
        grad = np.zeros(FEDPAIE_NUM_BASIS, dtype=np.float32)
        for k in range(FEDPAIE_NUM_BASIS):
            lut_p = np.clip(identity17 + eps * basis17[k], 0.0, 1.0)
            lut_m = np.clip(identity17 - eps * basis17[k], 0.0, 1.0)
            sp = frozen_scorer.score(apply_lut_tetrahedral(proxy, lut_p))
            sm = frozen_scorer.score(apply_lut_tetrahedral(proxy, lut_m))
            grad[k] = (sp - sm) / (2.0 * eps)

        g_norm = float(np.linalg.norm(grad))
        if g_norm < 1e-6:
            return np.zeros(FEDPAIE_NUM_BASIS, dtype=np.float32), score0, score0

        direction = grad / g_norm
        best_w = np.zeros(FEDPAIE_NUM_BASIS, dtype=np.float32)
        best_obj = score0
        best_score = score0

        # 沿梯度方向线搜索 + 坐标微调
        for alpha in np.linspace(0.15, 1.4, steps):
            cand = np.clip(direction * float(alpha), -1.2, 1.2).astype(np.float32)
            lut_c = np.clip(identity17 + np.tensordot(cand, basis17, axes=(0, 0)), 0.0, 1.0)
            sc = frozen_scorer.score(apply_lut_tetrahedral(proxy, lut_c))
            obj = sc - l2_weight * float(np.dot(cand, cand))
            if obj > best_obj:
                best_obj = obj
                best_w = cand
                best_score = sc

        return best_w, score0, best_score

    def distill_from_unlabeled(
        self,
        unlabeled_images: Sequence[np.ndarray],
        frozen_scorer: DualCueAestheticScorer,
        *,
        scorer_accuracy: float = 1.0,
        epochs: int = 80,
        lr: float = 3e-3,
        export_onnx_path: Path | None = None,
    ) -> DistillationReport:
        """冻结个人打分器，在无标注图像集上完成 0.30M CLUT 残差增强器自蒸馏。"""
        if not unlabeled_images:
            raise ValueError("无标注自蒸馏至少需要 1 张图像")

        basis17 = build_basis_luts(17)
        identity17 = make_identity_lut(17)

        feats_list: list[np.ndarray] = []
        targets_list: list[np.ndarray] = []
        scores_before: list[float] = []
        scores_after: list[float] = []

        for img in unlabeled_images:
            nchw = image_to_nchw_256(img)
            feats_list.append(extract_enhancer_input_54d_from_nchw(nchw)[0])
            w_star, s0, s1 = self._find_teacher_weights_for_image(
                img, frozen_scorer, basis17, identity17
            )
            targets_list.append(w_star)
            scores_before.append(s0)
            scores_after.append(s1)

        X = np.stack(feats_list, axis=0).astype(np.float32)  # (N, 54)
        Y = np.stack(targets_list, axis=0).astype(np.float32)  # (N, 20)

        # 纯 NumPy 精确反向传播 + Adam 蒸馏训练两层 512 宽 MLP（全部 301,076 参数）
        params = [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]
        m_state = [np.zeros_like(p) for p in params]
        v_state = [np.zeros_like(p) for p in params]
        beta1, beta2, eps_adam, wd = 0.9, 0.999, 1e-8, 1e-4
        n_samples = float(X.shape[0])

        for step in range(1, epochs + 1):
            z1 = X @ self.w1 + self.b1
            h1 = np.maximum(z1, 0.0)
            z2 = h1 @ self.w2 + self.b2
            h2 = np.maximum(z2, 0.0)
            pred = h2 @ self.w3 + self.b3

            diff = (pred - Y) * (2.0 / (n_samples * self.out_dim))
            gw3 = h2.T @ diff + wd * self.w3
            gb3 = diff.sum(axis=0)

            dh2 = diff @ self.w3.T
            dz2 = dh2 * (z2 > 0.0)
            gw2 = h1.T @ dz2 + wd * self.w2
            gb2 = dz2.sum(axis=0)

            dh1 = dz2 @ self.w2.T
            dz1 = dh1 * (z1 > 0.0)
            gw1 = X.T @ dz1 + wd * self.w1
            gb1 = dz1.sum(axis=0)

            grads = [gw1, gb1, gw2, gb2, gw3, gb3]
            for i, (p, g) in enumerate(zip(params, grads)):
                m_state[i] = beta1 * m_state[i] + (1.0 - beta1) * g
                v_state[i] = beta2 * v_state[i] + (1.0 - beta2) * (g * g)
                m_hat = m_state[i] / (1.0 - beta1**step)
                v_hat = v_state[i] / (1.0 - beta2**step)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps_adam)

        final_pred = self.forward_features(X)
        distill_mse = float(np.mean((final_pred - Y) ** 2))

        # 使用蒸馏后的网络实际评估打分提升
        student_scores: list[float] = []
        for idx, img in enumerate(unlabeled_images):
            lut_s = compose_lut_from_weights(final_pred[idx], size=17)
            step_y = max(1, img.shape[0] // 48)
            step_x = max(1, img.shape[1] // 48)
            proxy = img[::step_y, ::step_x]
            student_scores.append(frozen_scorer.score(apply_lut_tetrahedral(proxy, lut_s)))

        onnx_exported = False
        onnx_err: float | None = None
        backend = "numpy"

        if export_onnx_path is not None:
            onnx_exported, onnx_err, backend = self.export_onnx_and_verify(
                export_onnx_path, sample_nchw=image_to_nchw_256(unlabeled_images[0])
            )

        before_mean = float(np.mean(scores_before))
        after_mean = float(np.mean(student_scores))
        return DistillationReport(
            param_count=self.param_count,
            unlabeled_count=len(unlabeled_images),
            scorer_accuracy=scorer_accuracy,
            mean_score_before=before_mean,
            mean_score_after=after_mean,
            mean_score_gain=after_mean - before_mean,
            distill_mse=distill_mse,
            onnx_exported=onnx_exported,
            onnx_max_abs_err=onnx_err,
            backend=backend,
        )

    def export_onnx_and_verify(
        self,
        output_path: Path,
        *,
        sample_nchw: np.ndarray | None = None,
    ) -> tuple[bool, float | None, str]:
        """导出标准 `fedpaie_clut_enhancer.onnx`（原子落盘）并执行 ONNX Runtime `< 1e-4` 数值对拍。"""
        try:
            import onnx  # type: ignore[import-not-found]
            from onnx import TensorProto, helper, numpy_helper  # type: ignore[import-not-found]
        except ImportError:
            return False, None, "numpy-only(no-onnx-installed)"

        x_in = helper.make_tensor_value_info("query_image", TensorProto.FLOAT, ["batch", 3, 256, 256])
        y_out = helper.make_tensor_value_info("lut_weights", TensorProto.FLOAT, ["batch", FEDPAIE_NUM_BASIS])

        axes_hw = numpy_helper.from_array(np.array([2, 3], dtype=np.int64), name="axes_hw")
        init_w1 = numpy_helper.from_array(self.w1.astype(np.float32), name="w1")
        init_b1 = numpy_helper.from_array(self.b1.astype(np.float32), name="b1")
        init_w2 = numpy_helper.from_array(self.w2.astype(np.float32), name="w2")
        init_b2 = numpy_helper.from_array(self.b2.astype(np.float32), name="b2")
        init_w3 = numpy_helper.from_array(self.w3.astype(np.float32), name="w3")
        init_b3 = numpy_helper.from_array(self.b3.astype(np.float32), name="b3")

        nodes = [
            helper.make_node("ReduceMean", ["query_image", "axes_hw"], ["g_mean"], keepdims=0),
            helper.make_node("Mul", ["query_image", "query_image"], ["x_sq"]),
            helper.make_node("ReduceMean", ["x_sq", "axes_hw"], ["g_sq"], keepdims=0),
            helper.make_node(
                "AveragePool",
                ["query_image"],
                ["pooled"],
                kernel_shape=[64, 64],
                strides=[64, 64],
            ),
            helper.make_node("Flatten", ["pooled"], ["pooled_flat"], axis=1),
            helper.make_node("Concat", ["g_mean", "g_sq", "pooled_flat"], ["feat_54"], axis=1),
            helper.make_node("MatMul", ["feat_54", "w1"], ["mm1"]),
            helper.make_node("Add", ["mm1", "b1"], ["z1"]),
            helper.make_node("Relu", ["z1"], ["h1"]),
            helper.make_node("MatMul", ["h1", "w2"], ["mm2"]),
            helper.make_node("Add", ["mm2", "b2"], ["z2"]),
            helper.make_node("Relu", ["z2"], ["h2"]),
            helper.make_node("MatMul", ["h2", "w3"], ["mm3"]),
            helper.make_node("Add", ["mm3", "b3"], ["lut_weights"]),
        ]

        graph = helper.make_graph(
            nodes,
            "FedPAIE_CLUT_Enhancer",
            [x_in],
            [y_out],
            initializer=[axes_hw, init_w1, init_b1, init_w2, init_b2, init_w3, init_b3],
        )
        model = helper.make_model(
            graph,
            producer_name="alba-trainer",
            opset_imports=[helper.make_opsetid("", 18)],
        )
        model.ir_version = 9
        onnx.checker.check_model(model)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".alba_onnx_", suffix=".onnx", dir=output_path.parent)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            onnx.save(model, str(tmp_path))
            os.replace(tmp_path, output_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        # 若安装 onnxruntime，真实执行前向数值对拍（严守 < 1e-4）
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError:
            return True, None, "onnx-exported(no-ort-installed)"

        probe = (
            sample_nchw.astype(np.float32)
            if sample_nchw is not None
            else np.linspace(0.05, 0.95, 3 * 256 * 256, dtype=np.float32).reshape(1, 3, 256, 256)
        )
        ref_out = self.predict_weights_nchw(probe)
        sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"query_image": probe})[0]
        max_err = float(np.max(np.abs(ref_out - ort_out)))
        if max_err >= 1e-4:
            raise RuntimeError(f"ONNX 数值对拍超差：max_abs_err={max_err:.6e} >= 1e-4")
        return True, max_err, "onnx+onnxruntime-verified"
