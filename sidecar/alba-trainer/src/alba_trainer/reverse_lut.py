"""成对图像无色带 33³ .cube 3D LUT 反推拟合器（纯 NumPy / SciPy，零 GPL 依赖）。

数学原理（Identity-Residual 最小二乘 + 三阶平滑正则 + 灰轴锚定）：
设 3D LUT 为 L = I + R，其中 I 为精确恒等网格，R ∈ R^{(N³)×3} 为残差表。
对给定配对样本 (x_i, y_i) ∈ [0,1]³ × [0,1]³，目标残差 d_i = y_i - x_i，
以三线性/四面体插值稀疏矩阵 A 满足 A R ≈ d，联合求解正则化二次泛函：

    min_R  (1/M)||A R - d||²
         + λ₃ (||D₃,r R||² + ||D₃,g R||² + ||D₃,b R||²)   # 三阶有限差分：消除高阶振荡与色带断层
         + λ₂ (||D₂,r R||² + ||D₂,g R||² + ||D₂,b R||²)   # 二阶平滑：稳定外推至未观测色域
         + λ_gray ||W_gray R||²                           # 灰轴恒等软锚定（当未观测中性灰时抑制偏色）
         + λ₀ ||R||²                                      # 极微弱 Tychonov 阻尼确保满秩正定

正规方程 H R_c = Aᵀ d_c 严格对称正定（SPD），三个输出通道共享同一稀疏矩阵 H，
利用对角预条件共轭梯度法（PCG）即可在数百毫秒内完成 33³（35,937 节点）高精度求解。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg

from .color_math import (
    apply_lut_tetrahedral,
    compute_oklab_delta_e,
    compute_psnr,
    make_identity_lut,
    write_cube_atomic,
)


@dataclass(slots=True)
class ReverseLutConfig:
    """反推 3D LUT 拟合超参数。"""

    lut_size: int = 33
    lambda_order3: float = 0.08
    lambda_order2: float = 0.02
    lambda_gray_anchor: float = 0.002
    lambda_identity: float = 1e-5
    max_samples: int = 120_000
    cg_rtol: float = 1e-5
    cg_maxiter: int = 2000


@dataclass(slots=True)
class ReverseLutReport:
    """反推拟合结果精度与平滑度报告。"""

    lut_size: int
    sample_count: int
    mae: float
    rmse: float
    max_abs_err: float
    psnr_db: float
    oklab_delta_e: float
    gray_axis_drift: float
    max_third_diff: float
    cg_converged: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _axis_diff_matrix(size: int, order: int) -> sparse.csr_matrix:
    """沿单轴构造 1D 有限差分矩阵（2 阶或 3 阶）。"""
    if order == 2:
        coeffs = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    elif order == 3:
        coeffs = np.array([-1.0, 3.0, -3.0, 1.0], dtype=np.float64)
    else:
        raise ValueError(f"不支持的差分阶数: {order}")
    rows = size - order
    if rows <= 0:
        return sparse.csr_matrix((0, size), dtype=np.float64)
    diags = [np.full(rows, c, dtype=np.float64) for c in coeffs]
    offsets = list(range(order + 1))
    return sparse.diags(diags, offsets=offsets, shape=(rows, size), format="csr")


def _build_3d_diff_gram(size: int, order: int) -> sparse.csr_matrix:
    """构造三轴分离有限差分的 Gram 矩阵 D_rᵀD_r + D_gᵀD_g + D_bᵀD_b。"""
    d1 = _axis_diff_matrix(size, order)
    gram1 = (d1.T @ d1).tocsr()
    eye = sparse.eye(size, format="csr", dtype=np.float64)
    # 展平顺序为 [b, g, r]（R 轴变化最快），对应 Kronecker 积顺序 (B ⊗ G ⊗ R)
    g_r = sparse.kron(sparse.kron(eye, eye, format="csr"), gram1, format="csr")
    g_g = sparse.kron(sparse.kron(eye, gram1, format="csr"), eye, format="csr")
    g_b = sparse.kron(sparse.kron(gram1, eye, format="csr"), eye, format="csr")
    return (g_r + g_g + g_b).tocsr()


def _build_tetrahedral_design_matrix(pts: np.ndarray, size: int) -> sparse.csr_matrix:
    """为样本点 pts (M, 3) 构造精确的四面体插值稀疏矩阵 A (M, N³)。"""
    m = pts.shape[0]
    scale = float(size - 1)
    x = np.clip(pts[:, 0], 0.0, 1.0) * scale
    y = np.clip(pts[:, 1], 0.0, 1.0) * scale
    z = np.clip(pts[:, 2], 0.0, 1.0) * scale

    r0 = np.minimum(np.floor(x).astype(np.int32), size - 2)
    g0 = np.minimum(np.floor(y).astype(np.int32), size - 2)
    b0 = np.minimum(np.floor(z).astype(np.int32), size - 2)

    fx = (x - r0).astype(np.float64)
    fy = (y - g0).astype(np.float64)
    fz = (z - b0).astype(np.float64)

    n2 = size * size
    base = b0 * n2 + g0 * size + r0
    c000 = base
    c100 = base + 1
    c010 = base + size
    c110 = base + size + 1
    c001 = base + n2
    c101 = base + n2 + 1
    c011 = base + n2 + size
    c111 = base + n2 + size + 1

    # 6 种四面体各由 4 个顶点构成，按条件向量化填入 (M, 4) 索引与权重
    v0 = c000
    v1 = np.empty(m, dtype=np.int32)
    v2 = np.empty(m, dtype=np.int32)
    v3 = c111

    w0 = np.empty(m, dtype=np.float64)
    w1 = np.empty(m, dtype=np.float64)
    w2 = np.empty(m, dtype=np.float64)
    w3 = np.empty(m, dtype=np.float64)

    m1 = (fx >= fy) & (fy >= fz)
    m2 = (fx >= fz) & (fz > fy)
    m3 = (fz > fx) & (fx >= fy)
    m4 = (fy > fx) & (fx >= fz)
    m5 = (fy >= fz) & (fz > fx)
    m6 = ~(m1 | m2 | m3 | m4 | m5)

    # Case 1: c000*(1-fx) + c100*(fx-fy) + c110*(fy-fz) + c111*fz
    v1[m1], v2[m1] = c100[m1], c110[m1]
    w0[m1], w1[m1], w2[m1], w3[m1] = 1.0 - fx[m1], fx[m1] - fy[m1], fy[m1] - fz[m1], fz[m1]

    # Case 2: c000*(1-fx) + c100*(fx-fz) + c101*(fz-fy) + c111*fy
    v1[m2], v2[m2] = c100[m2], c101[m2]
    w0[m2], w1[m2], w2[m2], w3[m2] = 1.0 - fx[m2], fx[m2] - fz[m2], fz[m2] - fy[m2], fy[m2]

    # Case 3: c000*(1-fz) + c001*(fz-fx) + c101*(fx-fy) + c111*fy
    v1[m3], v2[m3] = c001[m3], c101[m3]
    w0[m3], w1[m3], w2[m3], w3[m3] = 1.0 - fz[m3], fz[m3] - fx[m3], fx[m3] - fy[m3], fy[m3]

    # Case 4: c000*(1-fy) + c010*(fy-fx) + c110*(fx-fz) + c111*fz
    v1[m4], v2[m4] = c010[m4], c110[m4]
    w0[m4], w1[m4], w2[m4], w3[m4] = 1.0 - fy[m4], fy[m4] - fx[m4], fx[m4] - fz[m4], fz[m4]

    # Case 5: c000*(1-fy) + c010*(fy-fz) + c011*(fz-fx) + c111*fx
    v1[m5], v2[m5] = c010[m5], c011[m5]
    w0[m5], w1[m5], w2[m5], w3[m5] = 1.0 - fy[m5], fy[m5] - fz[m5], fz[m5] - fx[m5], fx[m5]

    # Case 6: c000*(1-fz) + c001*(fz-fy) + c011*(fy-fx) + c111*fx
    v1[m6], v2[m6] = c001[m6], c011[m6]
    w0[m6], w1[m6], w2[m6], w3[m6] = 1.0 - fz[m6], fz[m6] - fy[m6], fy[m6] - fx[m6], fx[m6]

    rows = np.repeat(np.arange(m, dtype=np.int32), 4)
    cols = np.column_stack([v0, v1, v2, v3]).ravel()
    vals = np.column_stack([w0, w1, w2, w3]).ravel()

    return sparse.csr_matrix((vals, (rows, cols)), shape=(m, size**3), dtype=np.float64)


def _gray_axis_anchor_matrix(size: int) -> sparse.csr_matrix:
    """灰轴节点 (k, k, k) 对角指示矩阵（用于软锚定灰轴平滑与中性）。"""
    idx = np.arange(size, dtype=np.int32)
    gray_nodes = idx * (size * size + size + 1)
    diag = np.zeros(size**3, dtype=np.float64)
    diag[gray_nodes] = 1.0
    return sparse.diags(diag, format="csr")


def estimate_reverse_lut(
    neutral_rgb: np.ndarray,
    edited_rgb: np.ndarray,
    config: ReverseLutConfig | None = None,
) -> tuple[np.ndarray, ReverseLutReport]:
    """从一对（未修中性图，已修成片）反推无色带断层的 33³ 3D LUT。

    参数：
        neutral_rgb: 未修中性 RGB，值域 [0, 1]，形状 (..., 3)
        edited_rgb:  已修成片 RGB，值域 [0, 1]，形状与 neutral_rgb 相同
    返回：
        (lut, report): 形状 (N, N, N, 3) 的 float32 3D LUT 与精度报告
    """
    cfg = config or ReverseLutConfig()
    src = np.clip(neutral_rgb.reshape(-1, 3), 0.0, 1.0).astype(np.float64)
    dst = np.clip(edited_rgb.reshape(-1, 3), 0.0, 1.0).astype(np.float64)
    if src.shape != dst.shape or src.shape[0] == 0:
        raise ValueError(f"输入配对图形状不一致或为空: {src.shape} vs {dst.shape}")

    if src.shape[0] > cfg.max_samples:
        step = max(1, src.shape[0] // cfg.max_samples)
        src_fit = src[::step][: cfg.max_samples]
        dst_fit = dst[::step][: cfg.max_samples]
    else:
        src_fit = src
        dst_fit = dst

    size = cfg.lut_size
    n_nodes = size**3
    m = src_fit.shape[0]

    A = _build_tetrahedral_design_matrix(src_fit, size)
    # 按样本数归一化数据项尺度，确保正则系数与分辨率无关
    data_scale = float(n_nodes) / float(m)
    H_data = (A.T @ A) * data_scale
    H_d3 = _build_3d_diff_gram(size, order=3)
    H_d2 = _build_3d_diff_gram(size, order=2)
    H_gray = _gray_axis_anchor_matrix(size)
    H_id = sparse.eye(n_nodes, format="csr", dtype=np.float64)

    H = (
        H_data
        + cfg.lambda_order3 * H_d3
        + cfg.lambda_order2 * H_d2
        + cfg.lambda_gray_anchor * H_gray
        + cfg.lambda_identity * H_id
    ).tocsr()

    # Jacobi 对角预条件器加速 PCG 收敛
    diag = np.maximum(H.diagonal(), 1e-12)
    M_inv = sparse.diags(1.0 / diag, format="csr")

    target_residual = dst_fit - src_fit
    residual_nodes = np.zeros((n_nodes, 3), dtype=np.float64)
    all_converged = True

    for ch in range(3):
        rhs = (A.T @ target_residual[:, ch]) * data_scale
        sol, info = cg(H, rhs, M=M_inv, rtol=cfg.cg_rtol, maxiter=cfg.cg_maxiter)
        if info != 0:
            all_converged = False
        residual_nodes[:, ch] = sol

    identity = make_identity_lut(size).astype(np.float64)
    lut = np.clip(identity + residual_nodes.reshape(size, size, size, 3), 0.0, 1.0).astype(
        np.float32
    )

    # 在拟合采样集上计算精确重建指标与三阶平滑度
    pred = apply_lut_tetrahedral(src_fit.astype(np.float32), lut)
    err = np.abs(pred - dst_fit.astype(np.float32))
    mae = float(np.mean(err))
    rmse = float(np.sqrt(np.mean(err * err)))
    max_err = float(np.max(err))
    psnr = compute_psnr(pred, dst_fit.astype(np.float32))
    delta_e = compute_oklab_delta_e(pred, dst_fit.astype(np.float32))

    # 灰轴色偏衡量：对角节点输出 RGB 的通道间最大差均值
    idx = np.arange(size)
    gray_out = lut[idx, idx, idx]
    gray_drift = float(np.mean(np.max(gray_out, axis=-1) - np.min(gray_out, axis=-1)))

    # 三阶差分最大值，验证无色带尖峰
    d3_r = np.abs(np.diff(lut, n=3, axis=2))
    d3_g = np.abs(np.diff(lut, n=3, axis=1))
    d3_b = np.abs(np.diff(lut, n=3, axis=0))
    max_d3 = float(max(np.max(d3_r), np.max(d3_g), np.max(d3_b)))

    report = ReverseLutReport(
        lut_size=size,
        sample_count=int(m),
        mae=mae,
        rmse=rmse,
        max_abs_err=max_err,
        psnr_db=psnr,
        oklab_delta_e=delta_e,
        gray_axis_drift=gray_drift,
        max_third_diff=max_d3,
        cg_converged=all_converged,
    )
    return lut, report


def fit_and_export_reverse_lut(
    neutral_rgb: np.ndarray,
    edited_rgb: np.ndarray,
    output_cube: Path,
    *,
    config: ReverseLutConfig | None = None,
    title: str = "Alba Reverse-Fitted 33x33x33 LUT",
) -> tuple[np.ndarray, ReverseLutReport]:
    """反推 33³ LUT 并原子写入 .cube 文件。"""
    lut, report = estimate_reverse_lut(neutral_rgb, edited_rgb, config=config)
    write_cube_atomic(
        output_cube,
        lut,
        title=title,
        comments=[
            f"Generated by alba-trainer reverse_lut (RMSE={report.rmse:.6f}, MAE={report.mae:.6f})",
            f"PSNR={report.psnr_db:.2f} dB, OkLab_dE={report.oklab_delta_e:.3f}",
        ],
    )
    return lut, report
