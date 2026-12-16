"""`alba-trainer` 端到端文件契约 CLI。

文件契约流程：
1. 读取只读 `train_manifest.json`（含 `mode`、偏好对路径、未标注图路径、评测集路径、输出路径与可选租约配置）；
2. 调用 `lease.py` 只读核查主机 GPU 租约与算力份额（默认不硬编码本机路径），忙时优雅排队或切 CPU；
3. 按模式运行 FedPAIE 自蒸馏 / PrefLUT 260B 画像与 PCVP 四项消融 / Reverse-LUT 33³ 拟合；
4. 导出标准 `.cube` 与 `.onnx`（带 `onnxruntime` `< 1e-4` 数值对拍，未装 torch/ort 时自动走纯 NumPy 路径）；
5. 所有输出文件均经临时文件刷盘后原子 `os.replace` 落盘，并写出完整 `metrics.json`！
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .color_math import load_rgb_float, write_cube_atomic
from .fedpaie import DualCueAestheticScorer, FedpaieClutEnhancer
from .lease import LeaseConfig, negotiate_execution_device
from .pcvp import run_pcvp_ablation
from .preflut import PrefLutEngine
from .reverse_lut import ReverseLutConfig, fit_and_export_reverse_lut

BEIJING_TZ = timezone(timedelta(hours=8))


def _now_beijing_iso() -> str:
    return datetime.now(BEIJING_TZ).isoformat(timespec="seconds")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".alba_json_", suffix=".json", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _resolve_path(base_dir: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def _load_image_pairs(
    base_dir: Path,
    items: list[dict[str, str]],
    max_edge: int = 256,
) -> list[tuple[np.ndarray, np.ndarray]]:
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for entry in items:
        p1 = _resolve_path(base_dir, entry.get("positive") or entry["neutral"])
        p2 = _resolve_path(base_dir, entry.get("negative") or entry["edited"])
        pairs.append((load_rgb_float(p1, max_edge=max_edge), load_rgb_float(p2, max_edge=max_edge)))
    return pairs


def run_manifest_pipeline(manifest_path: Path) -> dict[str, Any]:
    """执行完整 `train_manifest.json` 端到端离线训练/拟合/PCVP/导出流水线。"""
    t0 = time.perf_counter()
    manifest_abs = manifest_path.resolve()
    base_dir = manifest_abs.parent

    with manifest_abs.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    mode = str(manifest.get("mode", "fedpaie")).lower()
    profile_id = str(manifest.get("profile_id", "default_profile"))
    output_dir = _resolve_path(base_dir, str(manifest.get("output_dir", "output")))
    output_dir.mkdir(parents=True, exist_ok=True)
    max_edge = int(manifest.get("max_edge_px", 256))

    lease_cfg = LeaseConfig.from_mapping(manifest.get("lease"))
    decision = negotiate_execution_device(lease_cfg)

    metrics: dict[str, Any] = {
        "schema_version": 1,
        "profile_id": profile_id,
        "mode": mode,
        "started_at_beijing": _now_beijing_iso(),
        "execution_decision": decision.to_dict(),
        "artifacts": {},
    }

    if decision.device == "queued":
        metrics["status"] = "queued"
        metrics["elapsed_s"] = round(time.perf_counter() - t0, 4)
        _write_json_atomic(output_dir / "metrics.json", metrics)
        return metrics

    artifacts: dict[str, Any] = {}

    if mode == "reverse_lut":
        pair_cfg = manifest["reverse_lut_pair"]
        neutral_img = load_rgb_float(_resolve_path(base_dir, pair_cfg["neutral"]), max_edge=max_edge)
        edited_img = load_rgb_float(_resolve_path(base_dir, pair_cfg["edited"]), max_edge=max_edge)
        cube_path = output_dir / f"{profile_id}_reverse33.cube"
        lut_cfg = ReverseLutConfig(lut_size=int(manifest.get("lut_size", 33)))
        _lut, rep = fit_and_export_reverse_lut(
            neutral_img, edited_img, cube_path, config=lut_cfg, title=f"Alba Reverse LUT ({profile_id})"
        )
        metrics["reverse_lut"] = rep.to_dict()
        artifacts["cube_path"] = str(cube_path)
        artifacts["cube_sha256"] = _file_sha256(cube_path)

    elif mode in ("fedpaie", "preflut_ft", "full"):
        pref_entries = manifest.get("preference_pairs", [])
        pref_pairs = _load_image_pairs(base_dir, pref_entries, max_edge=max_edge)

        # 1. PrefLUT 260 字节画像 + 代表性 33³ .cube 导出
        preflut_engine = PrefLutEngine(lut_size=17)
        profile_260b = preflut_engine.encode_profile(pref_pairs)
        profile_bin_path = output_dir / f"{profile_id}_profile_260b.bin"
        fd, tmp_p = tempfile.mkstemp(prefix=".alba_prof_", suffix=".bin", dir=output_dir)
        tmp_path = Path(tmp_p)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(profile_260b.to_bytes())
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, profile_bin_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        artifacts["profile_260b_path"] = str(profile_bin_path)
        artifacts["profile_260b_hex"] = profile_260b.to_hex()
        artifacts["profile_260b_bytes"] = len(profile_260b.to_bytes())

        # 2. PCVP 四项防塌缩消融验证（当清单提供对比用户对与测试集时自动执行）
        other_entries = manifest.get("other_user_pairs", [])
        test_entries = manifest.get("pcvp_test_pairs", [])
        if pref_pairs and other_entries and test_entries:
            other_pairs = _load_image_pairs(base_dir, other_entries, max_edge=max_edge)
            test_pairs = _load_image_pairs(base_dir, test_entries, max_edge=max_edge)
            pcvp_rep = run_pcvp_ablation(pref_pairs, other_pairs, test_pairs, engine=preflut_engine)
            metrics["pcvp"] = pcvp_rep.to_dict()

        # 3. FedPAIE 双线索校准 + 20-基 CLUT 无标注自蒸馏 + ONNX/.cube 导出
        unlabeled_paths = [
            _resolve_path(base_dir, p) for p in manifest.get("unlabeled_images", [])
        ]
        if unlabeled_paths and pref_pairs:
            unlabeled_imgs = [load_rgb_float(p, max_edge=max_edge) for p in unlabeled_paths]
            scorer = DualCueAestheticScorer()
            cal_rep = scorer.calibrate(pref_pairs)
            enhancer = FedpaieClutEnhancer(hidden_dim=int(manifest.get("hidden_dim", 512)))
            onnx_path = output_dir / f"{profile_id}_fedpaie_clut_enhancer.onnx"
            distill_rep = enhancer.distill_from_unlabeled(
                unlabeled_imgs,
                scorer,
                scorer_accuracy=cal_rep.train_pairwise_accuracy,
                epochs=int(manifest.get("epochs", 80)),
                export_onnx_path=onnx_path,
            )
            metrics["fedpaie"] = distill_rep.to_dict()

            rep_lut, rep_weights = enhancer.predict_lut(unlabeled_imgs[0], lut_size=33)
            cube_path = output_dir / f"{profile_id}_fedpaie33.cube"
            write_cube_atomic(
                cube_path,
                rep_lut,
                title=f"Alba FedPAIE 33x33x33 LUT ({profile_id})",
                comments=[f"profile_id={profile_id}", f"param_count={enhancer.param_count}"],
            )
            artifacts["cube_path"] = str(cube_path)
            artifacts["cube_sha256"] = _file_sha256(cube_path)
            artifacts["sample_basis_weights"] = [round(float(v), 5) for v in rep_weights]
            if distill_rep.onnx_exported and onnx_path.exists():
                artifacts["onnx_path"] = str(onnx_path)
                artifacts["onnx_sha256"] = _file_sha256(onnx_path)
        elif pref_pairs:
            # 仅 PrefLUT 路径：用首张图导出代表性 33³ .cube
            lut33, strength, _ = preflut_engine.predict_lut(pref_pairs[0][0], profile_260b, target_size=33)
            cube_path = output_dir / f"{profile_id}_preflut33.cube"
            write_cube_atomic(
                cube_path,
                lut33,
                title=f"Alba PrefLUT 33x33x33 LUT ({profile_id})",
                comments=[f"recommended_strength={strength:.4f}"],
            )
            artifacts["cube_path"] = str(cube_path)
            artifacts["cube_sha256"] = _file_sha256(cube_path)
    else:
        raise ValueError(f"不支持的 manifest mode: `{mode}`")

    metrics["status"] = "completed"
    metrics["finished_at_beijing"] = _now_beijing_iso()
    metrics["elapsed_s"] = round(time.perf_counter() - t0, 4)
    metrics["artifacts"] = artifacts

    metrics_path = output_dir / "metrics.json"
    _write_json_atomic(metrics_path, metrics)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alba-trainer",
        description="Alba（晨曦）离线错峰自蒸馏与 PCVP 防塌缩验证侧车",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="按 train_manifest.json 执行完整离线蒸馏/拟合/PCVP/导出流水线")
    p_run.add_argument("--manifest", type=Path, required=True, help="train_manifest.json 路径")

    p_rev = sub.add_parser("reverse-lut", help="从一对（未修中性图，已修成片）反推 33³ .cube 3D LUT")
    p_rev.add_argument("--neutral", type=Path, required=True, help="未修中性图路径")
    p_rev.add_argument("--edited", type=Path, required=True, help="已修成片路径")
    p_rev.add_argument("--output", type=Path, required=True, help="输出 .cube 路径")
    p_rev.add_argument("--lut-size", type=int, default=33, help="LUT 网格尺寸（默认 33）")

    p_lease = sub.add_parser("check-lease", help="只读检查主机 GPU 租约与算力份额状态")
    p_lease.add_argument("--gpu-lease-path", type=Path, default=None, help="可选 GPU 租约 JSON 路径")
    p_lease.add_argument("--host-quota-path", type=Path, default=None, help="可选主机份额 JSON 路径")
    p_lease.add_argument(
        "--prefer-device", choices=["auto", "cuda", "cpu"], default="auto", help="期望执行设备"
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        result = run_manifest_pipeline(args.manifest)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "reverse-lut":
        neutral = load_rgb_float(args.neutral)
        edited = load_rgb_float(args.edited)
        _, rep = fit_and_export_reverse_lut(
            neutral, edited, args.output, config=ReverseLutConfig(lut_size=args.lut_size)
        )
        print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "check-lease":
        cfg = LeaseConfig(
            gpu_lease_path=args.gpu_lease_path,
            host_quota_path=args.host_quota_path,
            prefer_device=args.prefer_device,
        )
        decision = negotiate_execution_device(cfg)
        print(json.dumps(decision.to_dict(), ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
