"""FedPAIE 双线索校准、20-基 CLUT 无标注自蒸馏与 train_manifest.json 端到端流水线测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from alba_trainer.cli import main as cli_main
from alba_trainer.color_math import apply_lut_tetrahedral, read_cube, save_rgb_float
from alba_trainer.fedpaie import DualCueAestheticScorer, FedpaieClutEnhancer, compose_lut_from_weights
from alba_trainer.preflut import PREFLUT_PROFILE_BYTES


def _synth_photo(seed: int, h: int = 64, w: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    shift = rng.uniform(-0.07, 0.07, size=3).astype(np.float32)
    r = 0.25 + 0.45 * xx + 0.15 * (1.0 - yy) + shift[0]
    g = 0.30 + 0.35 * yy + 0.12 * np.sin(xx * np.pi) + shift[1]
    b = 0.38 + 0.35 * (1.0 - yy) - 0.10 * xx + shift[2]
    img = np.stack([r, g, b], axis=-1) + rng.uniform(-0.03, 0.03, (h, w, 3))
    return np.clip(img, 0.03, 0.95).astype(np.float32)


def _warm_lut() -> np.ndarray:
    w = np.zeros(20, dtype=np.float32)
    w[0] = 0.20
    w[1] = 0.50
    w[4] = 0.80
    w[6] = 0.60
    w[8] = 0.35
    return compose_lut_from_weights(w, size=33)


def _cool_lut() -> np.ndarray:
    w = np.zeros(20, dtype=np.float32)
    w[0] = -0.15
    w[1] = -0.30
    w[4] = -0.80
    w[7] = 0.65
    w[11] = 0.50
    return compose_lut_from_weights(w, size=33)


def test_fedpaie_dual_cue_calibration_and_unlabeled_self_distillation(tmp_path: Path) -> None:
    lut_warm = _warm_lut()
    lut_cool = _cool_lut()

    train_base = [_synth_photo(s) for s in range(1, 9)]
    pairs = [(apply_lut_tetrahedral(im, lut_warm), apply_lut_tetrahedral(im, lut_cool)) for im in train_base]

    scorer = DualCueAestheticScorer()
    cal_rep = scorer.calibrate(pairs)
    assert cal_rep.train_pairwise_accuracy >= 0.95

    unlabeled = [_synth_photo(s) for s in range(30, 36)]
    enhancer = FedpaieClutEnhancer(hidden_dim=512)
    # 确认参数量位于 ~0.3M 紧凑档（54->512->512->20 = 301,076）
    assert 250_000 <= enhancer.param_count <= 350_000

    onnx_out = tmp_path / "fedpaie_clut_enhancer.onnx"
    distill_rep = enhancer.distill_from_unlabeled(
        unlabeled,
        scorer,
        scorer_accuracy=cal_rep.train_pairwise_accuracy,
        epochs=60,
        export_onnx_path=onnx_out,
    )
    assert distill_rep.mean_score_gain > 0.0, f"自蒸馏未提升个人美学打分: {distill_rep}"
    assert distill_rep.distill_mse < 0.05
    if distill_rep.onnx_exported:
        assert onnx_out.exists()
        if distill_rep.onnx_max_abs_err is not None:
            assert distill_rep.onnx_max_abs_err < 1e-4


def test_cli_manifest_end_to_end_pipeline_and_atomic_outputs(tmp_path: Path) -> None:
    lut_warm = _warm_lut()
    lut_cool = _cool_lut()

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    data_dir.mkdir(parents=True)

    # 写入只读租约文件（模拟空闲态）
    lease_path = tmp_path / "gpu_lease_status.json"
    lease_path.write_text(json.dumps({"phase": "released", "gpu": "RTX 3090"}), encoding="utf-8")

    pref_entries = []
    other_entries = []
    for idx in range(6):
        base = _synth_photo(50 + idx)
        warm = apply_lut_tetrahedral(base, lut_warm)
        cool = apply_lut_tetrahedral(base, lut_cool)
        p_warm = data_dir / f"pair_{idx}_warm.png"
        p_cool = data_dir / f"pair_{idx}_cool.png"
        save_rgb_float(p_warm, warm)
        save_rgb_float(p_cool, cool)
        pref_entries.append({"positive": str(p_warm), "negative": str(p_cool)})
        other_entries.append({"positive": str(p_cool), "negative": str(p_warm)})

    test_entries = []
    for idx in range(4):
        base = _synth_photo(80 + idx)
        target = apply_lut_tetrahedral(base, lut_warm)
        p_base = data_dir / f"test_{idx}_neutral.png"
        p_tgt = data_dir / f"test_{idx}_target.png"
        save_rgb_float(p_base, base)
        save_rgb_float(p_tgt, target)
        test_entries.append({"neutral": str(p_base), "edited": str(p_tgt)})

    unlabeled_paths = []
    for idx in range(4):
        p_un = data_dir / f"unlabeled_{idx}.png"
        save_rgb_float(p_un, _synth_photo(120 + idx))
        unlabeled_paths.append(str(p_un))

    manifest_path = tmp_path / "train_manifest.json"
    manifest_payload = {
        "mode": "fedpaie",
        "profile_id": "alpine_gold_v1",
        "output_dir": str(out_dir),
        "max_edge_px": 128,
        "epochs": 50,
        "lease": {
            "gpu_lease_path": str(lease_path),
            "prefer_device": "auto",
            "fallback_to_cpu": True,
        },
        "preference_pairs": pref_entries,
        "other_user_pairs": other_entries,
        "pcvp_test_pairs": test_entries,
        "unlabeled_images": unlabeled_paths,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    rc = cli_main(["run", "--manifest", str(manifest_path)])
    assert rc == 0

    metrics_path = out_dir / "metrics.json"
    assert metrics_path.exists()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["status"] == "completed"
    assert metrics["pcvp"]["summary"]["anti_collapse_passed"] is True
    assert metrics["fedpaie"]["mean_score_gain"] > 0.0

    # 验证 260 字节画像、33³ .cube 及无残留临时文件
    prof_path = Path(metrics["artifacts"]["profile_260b_path"])
    assert prof_path.exists() and len(prof_path.read_bytes()) == PREFLUT_PROFILE_BYTES

    cube_path = Path(metrics["artifacts"]["cube_path"])
    assert cube_path.exists()
    lut33 = read_cube(cube_path)
    assert lut33.shape == (33, 33, 33, 3)

    if "onnx_path" in metrics["artifacts"]:
        assert Path(metrics["artifacts"]["onnx_path"]).exists()
        if metrics["fedpaie"]["onnx_max_abs_err"] is not None:
            assert metrics["fedpaie"]["onnx_max_abs_err"] < 1e-4

    # 原子落盘验证：输出目录不得残留临时文件
    leftovers = [p.name for p in out_dir.iterdir() if p.name.startswith(".alba_")]
    assert leftovers == []
