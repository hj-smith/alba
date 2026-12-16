"""主机 GPU 租约与算力份额只读检查模块单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

from alba_trainer.lease import LeaseConfig, inspect_host_lease, negotiate_execution_device


def test_default_lease_config_has_no_hardcoded_paths() -> None:
    cfg = LeaseConfig()
    assert cfg.gpu_lease_path is None
    assert cfg.host_quota_path is None
    snap = inspect_host_lease(cfg)
    assert snap.gpu_available is True


def test_busy_lease_falls_back_to_cpu_and_expired_lease_is_free(tmp_path: Path) -> None:
    lease_file = tmp_path / "gpu_lease.json"
    lease_file.write_text(
        json.dumps(
            {
                "id": "dft-job-01",
                "phase": "active",
                "gpu": "RTX 3090",
                "expires_unix": 2_000_000_000.0,
            }
        ),
        encoding="utf-8",
    )

    cfg = LeaseConfig(gpu_lease_path=lease_file, prefer_device="auto", fallback_to_cpu=True)
    decision_busy = negotiate_execution_device(
        cfg, cuda_runtime_available=True, now_fn=lambda: 1_900_000_000.0
    )
    assert decision_busy.device == "cpu"
    assert decision_busy.snapshot.gpu_available is False
    assert "dft-job-01" in decision_busy.reason

    # 租约过期后应自动判定为空闲，允许使用 CUDA
    decision_expired = negotiate_execution_device(
        cfg, cuda_runtime_available=True, now_fn=lambda: 2_100_000_000.0
    )
    assert decision_expired.device == "cuda"
    assert decision_expired.snapshot.gpu_available is True


def test_quota_busy_and_wait_until_released(tmp_path: Path) -> None:
    lease_file = tmp_path / "gpu_lease.json"
    quota_file = tmp_path / "quota.json"

    lease_file.write_text(
        json.dumps({"id": "vlm-bench", "phase": "hold", "expires_unix": 2_000_000_000.0}),
        encoding="utf-8",
    )
    quota_file.write_text(
        json.dumps(
            {
                "可新起大作业": True,
                "内存紧张": False,
                "GPU租约": None,
                "WSL": {"GPU非主线准入": True},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    clock = [0.0]
    polls = [0]

    def fake_sleep(dt: float) -> None:
        clock[0] += dt
        polls[0] += 1
        if polls[0] >= 2:
            # 模拟第 2 次轮询后 GPU 租约释放
            lease_file.write_text(
                json.dumps({"id": "vlm-bench", "phase": "released"}),
                encoding="utf-8",
            )

    cfg = LeaseConfig(
        gpu_lease_path=lease_file,
        host_quota_path=quota_file,
        prefer_device="auto",
        wait_if_busy=True,
        max_wait_s=5.0,
        poll_interval_s=0.5,
        fallback_to_cpu=False,
    )
    decision = negotiate_execution_device(
        cfg,
        cuda_runtime_available=True,
        sleep_fn=fake_sleep,
        clock_fn=lambda: clock[0],
        now_fn=lambda: 1_900_000_000.0,
    )
    assert decision.device == "cuda"
    assert decision.waited_s >= 1.0

    # 主机份额禁止新起大作业时必须退让
    quota_file.write_text(
        json.dumps({"可新起大作业": False, "内存紧张": True}, ensure_ascii=False),
        encoding="utf-8",
    )
    cfg_no_wait = LeaseConfig(
        gpu_lease_path=lease_file,
        host_quota_path=quota_file,
        prefer_device="auto",
        fallback_to_cpu=False,
    )
    decision_queued = negotiate_execution_device(
        cfg_no_wait, cuda_runtime_available=True, now_fn=lambda: 1_900_000_000.0
    )
    assert decision_queued.device == "queued"
    assert decision_queued.snapshot.quota_can_start_heavy is False
    assert decision_queued.snapshot.quota_memory_tight is True
