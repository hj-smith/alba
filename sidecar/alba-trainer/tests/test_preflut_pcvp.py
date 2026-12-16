"""PrefLUT 260 字节画像编解码与 PCVP 四项防塌缩消融量化证明测试。"""

from __future__ import annotations

import struct

import numpy as np

from alba_trainer.color_math import apply_lut_tetrahedral
from alba_trainer.fedpaie import compose_lut_from_weights
from alba_trainer.pcvp import run_pcvp_ablation
from alba_trainer.preflut import (
    PREFLUT_PROFILE_BYTES,
    PREFLUT_PROFILE_DIM,
    PrefLutCompactProfile,
    PrefLutEngine,
)


def _make_scene(seed: int, h: int = 64, w: int = 64) -> np.ndarray:
    """生成带天空、山脉与林带色彩分布的多样化合成风景图。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    bias = rng.uniform(-0.08, 0.08, size=3).astype(np.float32)
    sky = np.stack(
        [
            0.35 + 0.25 * (1.0 - yy) + 0.10 * xx + bias[0],
            0.46 + 0.20 * (1.0 - yy) + 0.06 * np.sin(xx * np.pi) + bias[1],
            0.62 + 0.18 * (1.0 - yy) - 0.05 * xx + bias[2],
        ],
        axis=-1,
    )
    forest = np.stack(
        [
            0.22 + 0.18 * xx + 0.08 * np.sin(yy * 6.0) + bias[0],
            0.36 + 0.22 * yy + 0.05 * np.cos(xx * 5.0) + bias[1],
            0.20 + 0.12 * (1.0 - xx) + bias[2],
        ],
        axis=-1,
    )
    blend = np.clip((yy - 0.35) * 3.0, 0.0, 1.0)[..., None]
    img = (1.0 - blend) * sky + blend * forest
    img += rng.uniform(-0.04, 0.04, size=img.shape).astype(np.float32)
    return np.clip(img, 0.02, 0.96).astype(np.float32)


def _user_a_warm_golden_lut() -> np.ndarray:
    """用户 A 品味：暖金通透高反差风光风。"""
    w = np.zeros(20, dtype=np.float32)
    w[0] = 0.25   # 略提曝光
    w[1] = 0.55   # S 曲线反差
    w[4] = 0.75   # 明显暖色温
    w[6] = 0.65   # 高光暖金
    w[8] = 0.40   # 鲜艳度提升
    return compose_lut_from_weights(w, size=33)


def _user_b_cool_teal_matte_lut() -> np.ndarray:
    """用户 B 品味：冷青胶片抬黑低反差风。"""
    w = np.zeros(20, dtype=np.float32)
    w[0] = -0.20  # 略压曝光
    w[1] = -0.35  # 柔和低反差
    w[4] = -0.75  # 明显冷色温
    w[7] = 0.70   # 暗部青冷
    w[11] = 0.65  # 胶片抬黑
    w[19] = 0.55  # 高光冷青
    return compose_lut_from_weights(w, size=33)


def test_preflut_260_byte_binary_codec_matches_rust_layout() -> None:
    rng = np.random.default_rng(1234)
    vec = rng.uniform(-3.2, 3.2, size=PREFLUT_PROFILE_DIM).astype(np.float32)
    profile = PrefLutCompactProfile.quantize(vec)
    raw = profile.to_bytes()

    assert len(raw) == PREFLUT_PROFILE_BYTES == 260
    # 验证与 Rust [i8; 256] + f32_le 逐字节一致
    scale_le = struct.unpack("<f", raw[256:260])[0]
    assert abs(scale_le - profile.scale) < 1e-12
    q_unpacked = np.frombuffer(raw[:256], dtype=np.int8)
    assert np.array_equal(q_unpacked, profile.quantized)

    restored = PrefLutCompactProfile.from_hex(profile.to_hex())
    assert np.array_equal(restored.quantized, profile.quantized)
    assert abs(restored.scale - profile.scale) < 1e-12

    recon = restored.dequantize()
    max_abs = float(np.max(np.abs(vec)))
    assert float(np.max(np.abs(recon - vec))) <= max_abs / 254.0 + 1e-5


def test_pcvp_four_way_ablation_proves_anti_collapse_quantitatively() -> None:
    lut_a = _user_a_warm_golden_lut()
    lut_b = _user_b_cool_teal_matte_lut()

    train_scenes = [_make_scene(seed) for seed in range(10, 18)]
    test_scenes = [_make_scene(seed) for seed in range(100, 105)]

    # 用户 A 偏好对：(A 风格成片, B 风格成片)；用户 B 偏好对：(B 风格成片, A 风格成片)
    pairs_a = [(apply_lut_tetrahedral(img, lut_a), apply_lut_tetrahedral(img, lut_b)) for img in train_scenes]
    pairs_b = [(apply_lut_tetrahedral(img, lut_b), apply_lut_tetrahedral(img, lut_a)) for img in train_scenes]
    test_pairs_a = [(img, apply_lut_tetrahedral(img, lut_a)) for img in test_scenes]

    report = run_pcvp_ablation(pairs_a, pairs_b, test_pairs_a, engine=PrefLutEngine(lut_size=17))

    assert report.anti_collapse_passed is True, f"PCVP 未通过: {report.to_dict()}"
    assert report.psnr_gain_vs_swapped_db > 2.0
    assert report.psnr_gain_vs_flipped_db > 2.0
    assert report.psnr_gain_vs_shuffled_db > 1.0
    assert report.delta_e_reduction_vs_swapped_pct > 25.0
    assert report.delta_e_reduction_vs_flipped_pct > 25.0
    assert report.correct_profile.mean_direction_cosine > 0.5
    assert report.flipped_preference.mean_direction_cosine < 0.0
    assert report.correct_profile.mean_delta_e < report.swapped_profile.mean_delta_e
    assert report.correct_profile.mean_delta_e < report.flipped_preference.mean_delta_e
