"""PrefLUT 260 字节紧凑画像编解码与无梯度查询条件化 17³→33³ 3D LUT 预测器（Apache-2.0）。

二进制布局严格对齐 Rust `alba-onnx-worker::lut::PrefLutCompactProfile`：
- 前 256 字节：256 个有符号 int8 量化分量（补码表示，范围 [-127, 127]）；
- 后 4 字节：IEEE-754 小端 float32 缩放因子 `scale`；
- 总长度严格等于 260 字节（`struct.pack("<256bf", ...)`）。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .color_math import (
    apply_lut_tetrahedral,
    extract_oklab_hsv_stats_24d,
    make_identity_lut,
    upsample_lut_tetrahedral,
)

PREFLUT_PROFILE_DIM = 256
PREFLUT_PROFILE_BYTES = 260
_PROFILE_STRUCT = struct.Struct("<256bf")


@dataclass(slots=True)
class PrefLutCompactProfile:
    """精确 260 字节可复用用户品味画像（`[i8; 256] + f32 scale`）。"""

    quantized: np.ndarray  # shape (256,), dtype=int8
    scale: float

    @classmethod
    def quantize(cls, values: np.ndarray) -> "PrefLutCompactProfile":
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        if arr.shape[0] != PREFLUT_PROFILE_DIM:
            raise ValueError(
                f"PrefLUT 画像维度必须为 {PREFLUT_PROFILE_DIM}，收到 {arr.shape[0]}"
            )
        clean = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)
        max_abs = float(np.max(np.abs(clean)))
        if max_abs < 1e-12:
            return cls(quantized=np.zeros(PREFLUT_PROFILE_DIM, dtype=np.int8), scale=0.0)
        scale = max_abs / 127.0
        q = np.clip(np.rint(clean / scale), -127, 127).astype(np.int8)
        return cls(quantized=q, scale=float(np.float32(scale)))

    def dequantize(self) -> np.ndarray:
        """反量化为 256 维 float32 向量。"""
        return (self.quantized.astype(np.float32) * np.float32(self.scale)).astype(np.float32)

    def to_bytes(self) -> bytes:
        """序列化为精确 260 字节小端二进制载荷（与 Rust 逐字节互操作）。"""
        if self.quantized.shape != (PREFLUT_PROFILE_DIM,) or self.quantized.dtype != np.int8:
            raise ValueError("quantized 必须为 int8[256]")
        packed = _PROFILE_STRUCT.pack(*self.quantized.tolist(), float(self.scale))
        assert len(packed) == PREFLUT_PROFILE_BYTES
        return packed

    @classmethod
    def from_bytes(cls, data: bytes) -> "PrefLutCompactProfile":
        """从精确 260 字节小端二进制载荷反序列化。"""
        if len(data) != PREFLUT_PROFILE_BYTES:
            raise ValueError(
                f"PrefLUT 画像长度必须精确为 {PREFLUT_PROFILE_BYTES} 字节，实际 {len(data)} 字节"
            )
        unpacked = _PROFILE_STRUCT.unpack(data)
        q = np.asarray(unpacked[:PREFLUT_PROFILE_DIM], dtype=np.int8)
        scale = float(unpacked[PREFLUT_PROFILE_DIM])
        if not np.isfinite(scale) or scale < 0.0:
            raise ValueError(f"非法缩放因子 scale={scale}")
        return cls(quantized=q, scale=scale)

    def to_hex(self) -> str:
        """编码为 520 字符小写十六进制文本。"""
        return self.to_bytes().hex()

    @classmethod
    def from_hex(cls, text: str) -> "PrefLutCompactProfile":
        """从 520 字符十六进制文本解码。"""
        raw = bytes.fromhex(text.strip())
        return cls.from_bytes(raw)


def _extract_preflut_cue_32d(rgb: np.ndarray) -> np.ndarray:
    """提取 32 维图像全局与分区色彩/影调线索（24-D OkLab/HSV + 8-D RGB 分区均值）。"""
    stats24 = extract_oklab_hsv_stats_24d(rgb)
    flat = np.clip(rgb.reshape(-1, 3), 0.0, 1.0).astype(np.float32)
    luma = 0.2126 * flat[:, 0] + 0.7152 * flat[:, 1] + 0.0722 * flat[:, 2]
    sh = luma < 0.35
    hi = luma > 0.65
    mean_rgb = flat.mean(axis=0)
    sh_rb = float(np.mean(flat[sh, 0] - flat[sh, 2])) if np.any(sh) else 0.0
    hi_rb = float(np.mean(flat[hi, 0] - flat[hi, 2])) if np.any(hi) else 0.0
    rg_diff = float(np.mean(flat[:, 0] - flat[:, 1]))
    gb_diff = float(np.mean(flat[:, 1] - flat[:, 2]))
    luma_std = float(np.std(luma))
    extra8 = np.array(
        [mean_rgb[0], mean_rgb[1], mean_rgb[2], sh_rb, hi_rb, rg_diff, gb_diff, luma_std],
        dtype=np.float32,
    )
    return np.concatenate([stats24, extra8]).astype(np.float32)


def _deterministic_projection(in_dim: int, out_dim: int, seed: int) -> np.ndarray:
    """确定性列归一化投影矩阵（跨运行完全可复现）。"""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((in_dim, out_dim)).astype(np.float32)
    norms = np.linalg.norm(mat, axis=0, keepdims=True) + 1e-8
    return (mat / norms).astype(np.float32)


def _preflut_delta_to_basis_weights(delta_32d: np.ndarray) -> np.ndarray:
    """将有序偏好差值 `f+ - f-` 精确映射为校准尺度的 20-基 CLUT 残差系数。

    从第一性原理按各基 LUT 的物理敏感度（半步长 `0.5*(f+ - f-)`）分配正交主基增益，
    避免多个共线色温/通道基重复叠加导致过冲：
    - 影调主基（曝光/反差/暗部/高光/抬黑）<- OkLab L 均值、标准差与分位数差；
    - 色彩主基（色温/色调/高光暖金/暗部青冷/鲜艳度）<- OkLab a/b、暗高光质心与色度差；
    - 通道微调基 <- 温和低增益补足残余通道分离。
    """
    d = delta_32d.astype(np.float32)
    w = np.zeros(20, dtype=np.float32)
    # 0: 全局曝光提升 (ΔL_mean, 半步长标定)
    w[0] = 1.6 * d[0]
    # 1: S 曲线反差增强 (ΔL_std + Δ(L90 - L10))
    w[1] = 2.2 * d[3] + 0.9 * (d[10] - d[6])
    # 2: 暗部提亮 (ΔL10)
    w[2] = 0.8 * d[6]
    # 3: 高光柔压 (-ΔL90)
    w[3] = -0.8 * d[10]
    # 4: 色温偏暖 (Δb_mean，主色温基，不与多通道基重复叠加)
    w[4] = 3.2 * d[2] + 0.9 * (d[24] - d[26])
    # 5: 色调品红/绿 (Δa_mean)
    w[5] = 2.6 * d[1]
    # 6: 高光暖金 (Δhi_b 相对均值偏移)
    w[6] = 2.4 * d[14] + 0.8 * d[28]
    # 7: 暗部青冷 (-Δsh_b)
    w[7] = -2.4 * d[12] - 0.8 * d[27]
    # 8: 全局鲜艳度 (ΔS_mean + Δchroma)
    w[8] = 1.1 * d[17] + 2.2 * d[21]
    # 9..10: 暗部/高光微幅鲜艳度
    w[9] = 0.35 * d[17]
    w[10] = 0.35 * d[17]
    # 11: 胶片抬黑 (暗部 L10 抬升且反差收敛)
    w[11] = 1.4 * max(float(d[6]), 0.0) - 0.4 * d[3]
    # 12..14: 温和通道精细补差
    w[12] = 0.45 * d[24]
    w[13] = 0.45 * d[25]
    w[14] = 0.45 * d[26]
    # 15..17: 温和色相分离
    w[15] = 0.45 * d[29]
    w[16] = -0.35 * d[29] + 0.35 * d[30]
    w[17] = -0.35 * d[30]
    # 18..19: 温和复古/冷青高光分离
    w[18] = 0.7 * d[12]
    w[19] = -0.7 * d[14]
    return np.clip(w, -1.2, 1.2).astype(np.float32)


class PrefLutEngine:
    """PrefLUT 无梯度偏好编码与查询条件化 17³→33³ 3D LUT 解码引擎。

    无需任何反向传播即可将 N 组成对偏好 `(img_pos, img_neg)` 编码为精确 260 字节画像，
    并针对任意查询图预测个性化 17³ 残差 LUT + 推荐强度 `s`，再经四面体插值无损升采样至 33³。
    """

    def __init__(self, lut_size: int = 17) -> None:
        self.lut_size = lut_size
        self._proj_ordered = _deterministic_projection(96, 192, seed=20260928)

    def encode_profile(
        self,
        preference_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    ) -> PrefLutCompactProfile:
        """将成对偏好列表 `[(img_pos, img_neg), ...]` 编码为精确 260 字节画像。

        256 维布局：
        - `[0..32)`:   注意力加权聚合的有序偏好差值 `f+ - f-`（显式方向锚点，翻转偏好严格取反）；
        - `[32..64)`:  目标正样本统计质心偏移（相对全局中心）；
        - `[64..256)`: 有序三元组 `[f+, f-, f+ - f-]` 经确定性投影后的 192-D 高阶品味特征。
        """
        if not preference_pairs:
            return PrefLutCompactProfile.quantize(np.zeros(PREFLUT_PROFILE_DIM, dtype=np.float32))

        deltas: list[np.ndarray] = []
        pos_list: list[np.ndarray] = []
        ordered_list: list[np.ndarray] = []
        magnitudes: list[float] = []

        for img_pos, img_neg in preference_pairs:
            f_pos = _extract_preflut_cue_32d(img_pos)
            f_neg = _extract_preflut_cue_32d(img_neg)
            delta = f_pos - f_neg
            ordered = np.concatenate([f_pos, f_neg, delta])
            deltas.append(delta)
            pos_list.append(f_pos - 0.5 * (f_pos + f_neg))
            ordered_list.append(ordered)
            magnitudes.append(float(np.linalg.norm(delta)))

        # 温和的置信度注意力汇聚：信息量（差异幅度）更清晰的对获得更高权重
        mags = np.asarray(magnitudes, dtype=np.float32)
        logits = mags / (float(np.mean(mags)) + 1e-6)
        logits = logits - float(np.max(logits))
        attn = np.exp(logits)
        attn = attn / (float(np.sum(attn)) + 1e-8)

        agg_delta = np.sum(np.stack(deltas, axis=0) * attn[:, None], axis=0)
        agg_pos_shift = np.sum(np.stack(pos_list, axis=0) * attn[:, None], axis=0)
        agg_ordered = np.sum(np.stack(ordered_list, axis=0) * attn[:, None], axis=0)
        high_dim = (agg_ordered @ self._proj_ordered).astype(np.float32)

        vec256 = np.concatenate([agg_delta, agg_pos_shift, high_dim]).astype(np.float32)
        return PrefLutCompactProfile.quantize(vec256)

    def predict_lut(
        self,
        query_rgb: np.ndarray,
        profile: PrefLutCompactProfile,
        *,
        target_size: int = 33,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """根据查询图与 260 字节画像预测 17³→target_size 3D LUT 与推荐强度 `s`。"""
        from .fedpaie import build_basis_luts

        p_vec = profile.dequantize()
        agg_delta = p_vec[:32]
        query_cue = _extract_preflut_cue_32d(query_rgb)

        # 结合画像方向与查询图当前曝光/色度状态做自适应调制，避免过曝或过饱和
        base_weights = _preflut_delta_to_basis_weights(agg_delta)
        query_luma = float(query_cue[0])
        query_sat = float(query_cue[17])

        # 查询图已很亮时温和收敛正曝光增量，已高饱和时收敛正鲜艳度增量
        if base_weights[0] > 0.0 and query_luma > 0.65:
            base_weights[0] *= max(0.35, 1.0 - (query_luma - 0.65))
        if base_weights[8] > 0.0 and query_sat > 0.55:
            base_weights[8] *= max(0.40, 1.0 - (query_sat - 0.55))

        signal_norm = float(np.linalg.norm(agg_delta))
        recommended_strength = float(np.clip(signal_norm * 2.2, 0.15, 1.0)) if signal_norm > 1e-6 else 0.0

        basis17 = build_basis_luts(self.lut_size)
        identity17 = make_identity_lut(self.lut_size)
        residual17 = np.tensordot(base_weights, basis17, axes=(0, 0)).astype(np.float32)
        lut17 = np.clip(identity17 + recommended_strength * residual17, 0.0, 1.0).astype(np.float32)

        if target_size == self.lut_size:
            return lut17, recommended_strength, base_weights
        lut_out = upsample_lut_tetrahedral(lut17, target_size=target_size)
        return lut_out, recommended_strength, base_weights

    def enhance_image(
        self,
        query_rgb: np.ndarray,
        profile: PrefLutCompactProfile,
        *,
        target_size: int = 33,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """预测个性化 LUT 并直接渲染增强后图像。"""
        lut, strength, _ = self.predict_lut(query_rgb, profile, target_size=target_size)
        enhanced = apply_lut_tetrahedral(query_rgb, lut)
        return enhanced, lut, strength
