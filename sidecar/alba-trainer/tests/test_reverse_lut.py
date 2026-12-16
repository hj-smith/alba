"""反推 33³ .cube 3D LUT 精度与平滑性测试（误差严守 < 1/255）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from alba_trainer.color_math import apply_lut_tetrahedral, read_cube
from alba_trainer.reverse_lut import ReverseLutConfig, fit_and_export_reverse_lut


def _synthetic_film_transform(rgb: np.ndarray) -> np.ndarray:
    """平滑非线性摄影调色变换（S 曲线反差 + 高光微暖 + 暗部微青 + 通道交互）。"""
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    s_curve = luma * (1.0 - luma) * (2.0 * luma - 1.0)
    hi = luma * luma
    sh = (1.0 - luma) * (1.0 - luma)

    out_r = r + 0.22 * s_curve + 0.06 * hi - 0.02 * sh + 0.03 * (r - b) * (1.0 - luma)
    out_g = g + 0.19 * s_curve + 0.02 * hi + 0.01 * sh
    out_b = b + 0.16 * s_curve - 0.05 * hi + 0.04 * sh + 0.02 * (b - r) * luma
    return np.clip(np.stack([out_r, out_g, out_b], axis=-1), 0.0, 1.0).astype(np.float32)


def _generate_gamut_rich_image(h: int = 128, w: int = 128, seed: int = 7) -> np.ndarray:
    """构造覆盖全色域、灰阶渐变与平滑摄影过渡的合成图像。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    r = np.clip(0.5 * xx + 0.5 * np.sin(yy * np.pi) * 0.7 + rng.uniform(-0.18, 0.18, (h, w)), 0.0, 1.0)
    g = np.clip(0.5 * yy + 0.5 * np.cos(xx * np.pi * 0.8) * 0.6 + rng.uniform(-0.18, 0.18, (h, w)), 0.0, 1.0)
    b = np.clip(0.6 * (1.0 - xx) + 0.4 * yy + rng.uniform(-0.18, 0.18, (h, w)), 0.0, 1.0)
    img = np.stack([r, g, b], axis=-1).astype(np.float32)
    # 嵌入一条精确灰阶斜坡确保灰轴信息充分
    ramp = np.linspace(0.0, 1.0, w, dtype=np.float32)[:, None]
    img[0:4, :, :] = np.repeat(ramp[None, :, :], 4, axis=0)
    return img


def test_reverse_lut_33_achieves_sub_1_over_255_error_and_smoothness(tmp_path: Path) -> None:
    neutral = _generate_gamut_rich_image(128, 128, seed=101)
    edited = _synthetic_film_transform(neutral)

    out_cube = tmp_path / "reverse_film_33.cube"
    lut, report = fit_and_export_reverse_lut(
        neutral,
        edited,
        out_cube,
        config=ReverseLutConfig(lut_size=33),
    )

    assert lut.shape == (33, 33, 33, 3)
    assert out_cube.exists()
    assert report.cg_converged is True

    # 硬指标：拟合重建误差严格低于 1/255 (~0.00392)
    threshold = 1.0 / 255.0
    assert report.mae < threshold, f"MAE 超限: {report.mae:.6f} >= {threshold:.6f}"
    assert report.rmse < threshold, f"RMSE 超限: {report.rmse:.6f} >= {threshold:.6f}"
    assert report.psnr_db > 48.0, f"PSNR 偏低: {report.psnr_db:.2f} dB"

    # 独立未见测试图泛化验证（同样 < 1/255）
    unseen_neutral = _generate_gamut_rich_image(64, 64, seed=2026)
    unseen_target = _synthetic_film_transform(unseen_neutral)
    unseen_pred = apply_lut_tetrahedral(unseen_neutral, lut)
    unseen_mae = float(np.mean(np.abs(unseen_pred - unseen_target)))
    assert unseen_mae < threshold, f"独立测试图 MAE 超限: {unseen_mae:.6f}"

    # 三阶差分无尖峰，验证无色带断层
    assert report.max_third_diff < 0.05, f"三阶差分过大（疑有色带）: {report.max_third_diff:.5f}"

    # .cube 回读完全一致
    reloaded = read_cube(out_cube)
    assert reloaded.shape == (33, 33, 33, 3)
    assert float(np.max(np.abs(reloaded - lut))) < 2e-6
