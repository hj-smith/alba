"""色彩空间转换、24-D OkLab/HSV 统计特征、四面体 3D LUT 插值与 .cube 读写。"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb_float(path: Path, max_edge: int | None = None) -> np.ndarray:
    """读取图像为连续 float32 RGB 数组，值域 [0, 1]，形状 (H, W, 3)。"""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if max_edge is not None and max(rgb.size) > max_edge:
            rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr)


def save_rgb_float(path: Path, rgb: np.ndarray) -> None:
    """将 [0, 1] float32 RGB 图像原子保存为 PNG/JPEG。"""
    arr = np.clip(np.rint(rgb * 255.0), 0.0, 255.0).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".alba_img_", suffix=path.suffix or ".png", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        Image.fromarray(arr, mode="RGB").save(tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 sRGB -> 线性 RGB。"""
    x = np.clip(srgb, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """线性 RGB -> IEC 61966-2-1 sRGB。"""
    x = np.clip(lin, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def srgb_to_oklab(srgb: np.ndarray) -> np.ndarray:
    """Bjorn Ottosson 标准 OkLab 转换，输入/输出末维为 3。"""
    lin = srgb_to_linear(srgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_cone = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_cone = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_cone = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_c = np.cbrt(np.maximum(l_cone, 0.0))
    m_c = np.cbrt(np.maximum(m_cone, 0.0))
    s_c = np.cbrt(np.maximum(s_cone, 0.0))

    L = 0.2104542553 * l_c + 0.7936177850 * m_c - 0.0040720468 * s_c
    a = 1.9779984951 * l_c - 2.4285922050 * m_c + 0.4505937099 * s_c
    b_ch = 0.0259040371 * l_c + 0.7827717662 * m_c - 0.8086757660 * s_c
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def srgb_to_hsv(srgb: np.ndarray) -> np.ndarray:
    """向量化 sRGB [0,1] -> HSV [0,1]，末维为 (H, S, V)。"""
    x = np.clip(srgb, 0.0, 1.0).astype(np.float32, copy=False)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 1e-7
    rm = mask & (cmax == r)
    gm = mask & (cmax == g) & (~rm)
    bm = mask & (~rm) & (~gm)

    h[rm] = (((g[rm] - b[rm]) / delta[rm]) % 6.0) / 6.0
    h[gm] = (((b[gm] - r[gm]) / delta[gm]) + 2.0) / 6.0
    h[bm] = (((r[bm] - g[bm]) / delta[bm]) + 4.0) / 6.0

    s = np.where(cmax > 1e-7, delta / np.maximum(cmax, 1e-7), 0.0)
    v = cmax
    return np.stack([h, s, v], axis=-1).astype(np.float32)


def extract_oklab_hsv_stats_24d(srgb: np.ndarray) -> np.ndarray:
    """提取 FedPAIE 风格的 24 维 OkLab + HSV 全局色彩与影调统计特征。

    24 维布局：
    - [0..6):   OkLab L/a/b 均值与标准差（6 维）
    - [6..11):  OkLab L 的 10/25/50/75/90 分位数（5 维）
    - [11..15): 暗部/高光区 a/b 质心（4 维）
    - [15..21): HSV H(sin,cos)/S/V 均值与 S/V 标准差（6 维）
    - [21..24): OkLCh 色度均值、高光占比(L>0.85)、暗部占比(L<0.15)（3 维）
    """
    oklab = srgb_to_oklab(srgb).reshape(-1, 3)
    hsv = srgb_to_hsv(srgb).reshape(-1, 3)

    L, a, b = oklab[:, 0], oklab[:, 1], oklab[:, 2]
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    q_l = np.quantile(L, [0.10, 0.25, 0.50, 0.75, 0.90])
    shadow_mask = L <= q_l[1]
    high_mask = L >= q_l[3]
    sh_a = float(np.mean(a[shadow_mask])) if np.any(shadow_mask) else float(np.mean(a))
    sh_b = float(np.mean(b[shadow_mask])) if np.any(shadow_mask) else float(np.mean(b))
    hi_a = float(np.mean(a[high_mask])) if np.any(high_mask) else float(np.mean(a))
    hi_b = float(np.mean(b[high_mask])) if np.any(high_mask) else float(np.mean(b))

    angle = H * (2.0 * math.pi)
    chroma = np.sqrt(a * a + b * b)

    feats = np.array(
        [
            float(np.mean(L)),
            float(np.mean(a)),
            float(np.mean(b)),
            float(np.std(L)),
            float(np.std(a)),
            float(np.std(b)),
            float(q_l[0]),
            float(q_l[1]),
            float(q_l[2]),
            float(q_l[3]),
            float(q_l[4]),
            sh_a,
            sh_b,
            hi_a,
            hi_b,
            float(np.mean(np.sin(angle))),
            float(np.mean(np.cos(angle))),
            float(np.mean(S)),
            float(np.mean(V)),
            float(np.std(S)),
            float(np.std(V)),
            float(np.mean(chroma)),
            float(np.mean(L > 0.85)),
            float(np.mean(L < 0.15)),
        ],
        dtype=np.float32,
    )
    return feats


def make_identity_lut(size: int) -> np.ndarray:
    """生成恒等 3D LUT，形状 (size, size, size, 3)，索引顺序 [b, g, r, c]。"""
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([rr, gg, bb], axis=-1).astype(np.float32)


def apply_lut_tetrahedral(rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """使用标准 6-四面体插值应用 3D LUT（形状 (N, N, N, 3)，轴顺序 [b, g, r]）。"""
    orig_shape = rgb.shape
    pts = np.clip(rgb.reshape(-1, 3), 0.0, 1.0).astype(np.float32, copy=False)
    size = lut.shape[0]
    scale = float(size - 1)

    rx = pts[:, 0] * scale
    gy = pts[:, 1] * scale
    bz = pts[:, 2] * scale

    r0 = np.minimum(np.floor(rx).astype(np.int32), size - 2)
    g0 = np.minimum(np.floor(gy).astype(np.int32), size - 2)
    b0 = np.minimum(np.floor(bz).astype(np.int32), size - 2)
    r1 = r0 + 1
    g1 = g0 + 1
    b1 = b0 + 1

    fx = (rx - r0)[:, None]
    fy = (gy - g0)[:, None]
    fz = (bz - b0)[:, None]

    c000 = lut[b0, g0, r0]
    c100 = lut[b0, g0, r1]
    c010 = lut[b0, g1, r0]
    c110 = lut[b0, g1, r1]
    c001 = lut[b1, g0, r0]
    c101 = lut[b1, g0, r1]
    c011 = lut[b1, g1, r0]
    c111 = lut[b1, g1, r1]

    fxs = fx[:, 0]
    fys = fy[:, 0]
    fzs = fz[:, 0]

    out = np.empty_like(c000)

    m1 = (fxs >= fys) & (fys >= fzs)
    m2 = (fxs >= fzs) & (fzs > fys)
    m3 = (fzs > fxs) & (fxs >= fys)
    m4 = (fys > fxs) & (fxs >= fzs)
    m5 = (fys >= fzs) & (fzs > fxs)
    m6 = ~(m1 | m2 | m3 | m4 | m5)

    out[m1] = c000[m1] + fx[m1] * (c100[m1] - c000[m1]) + fy[m1] * (c110[m1] - c100[m1]) + fz[m1] * (c111[m1] - c110[m1])
    out[m2] = c000[m2] + fx[m2] * (c100[m2] - c000[m2]) + fz[m2] * (c101[m2] - c100[m2]) + fy[m2] * (c111[m2] - c101[m2])
    out[m3] = c000[m3] + fz[m3] * (c001[m3] - c000[m3]) + fx[m3] * (c101[m3] - c001[m3]) + fy[m3] * (c111[m3] - c101[m3])
    out[m4] = c000[m4] + fy[m4] * (c010[m4] - c000[m4]) + fx[m4] * (c110[m4] - c010[m4]) + fz[m4] * (c111[m4] - c110[m4])
    out[m5] = c000[m5] + fy[m5] * (c010[m5] - c000[m5]) + fz[m5] * (c011[m5] - c010[m5]) + fx[m5] * (c111[m5] - c011[m5])
    out[m6] = c000[m6] + fz[m6] * (c001[m6] - c000[m6]) + fy[m6] * (c011[m6] - c001[m6]) + fx[m6] * (c111[m6] - c011[m6])

    return np.clip(out, 0.0, 1.0).reshape(orig_shape).astype(np.float32)


def upsample_lut_tetrahedral(lut: np.ndarray, target_size: int = 33) -> np.ndarray:
    """将 3D LUT（例如 17³）用四面体插值升采样至目标尺寸（例如 33³）。"""
    grid = make_identity_lut(target_size)
    return apply_lut_tetrahedral(grid, lut)


def write_cube_atomic(
    path: Path,
    lut: np.ndarray,
    *,
    title: str = "Alba Personalized 3D LUT",
    comments: list[str] | None = None,
) -> None:
    """原子写入标准 Adobe .cube 3D LUT（R 最快、G 次之、B 最慢）。"""
    if lut.ndim != 4 or lut.shape[0] != lut.shape[1] or lut.shape[1] != lut.shape[2] or lut.shape[3] != 3:
        raise ValueError(f"非法 3D LUT 形状: {lut.shape}")
    size = lut.shape[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f'TITLE "{title}"']
    for note in comments or []:
        lines.append(f"# {note}")
    lines.append("DOMAIN_MIN 0.0 0.0 0.0")
    lines.append("DOMAIN_MAX 1.0 1.0 1.0")
    lines.append(f"LUT_3D_SIZE {size}")

    flat = np.clip(lut, 0.0, 1.0).reshape(-1, 3)
    body = "\n".join(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in flat)
    payload = "\n".join(lines) + "\n" + body + "\n"

    fd, tmp_name = tempfile.mkstemp(prefix=".alba_lut_", suffix=".cube", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def read_cube(path: Path) -> np.ndarray:
    """读取标准 .cube 3D LUT 文件，返回形状 (N, N, N, 3) 的 float32 数组。"""
    size: int | None = None
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            upper = line.upper()
            if upper.startswith("TITLE") or upper.startswith("DOMAIN_"):
                continue
            if upper.startswith("LUT_3D_SIZE"):
                size = int(line.split()[1])
                continue
            parts = line.split()
            if len(parts) == 3:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
    if size is None:
        raise ValueError(f".cube 文件缺少 LUT_3D_SIZE: {path}")
    arr = np.asarray(rows, dtype=np.float32)
    expected = size * size * size
    if arr.shape != (expected, 3):
        raise ValueError(f".cube 行数不匹配: 期望 {expected}, 实际 {arr.shape[0]}")
    return arr.reshape(size, size, size, 3)


def compute_psnr(pred: np.ndarray, target: np.ndarray) -> float:
    """计算 [0, 1] RGB 图像的峰值信噪比 PSNR（dB）。"""
    mse = float(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def compute_oklab_delta_e(pred: np.ndarray, target: np.ndarray) -> float:
    """计算感知均匀 OkLab 空间平均色差 ΔE（按 100 标度对齐传统 Lab 直观量级）。"""
    p_lab = srgb_to_oklab(pred)
    t_lab = srgb_to_oklab(target)
    diff = p_lab - t_lab
    de = np.sqrt(np.sum(diff * diff, axis=-1)) * 100.0
    return float(np.mean(de))
