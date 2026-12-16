"""主机 GPU 租约与算力份额只读检查模块。

严格遵守以下原则：
1. 绝对只读：绝不修改或删除主机租约/队列状态文件；
2. 路径由配置、CLI 参数或环境变量传入，默认不硬编码任何本机绝对路径；
3. GPU 忙时支持优雅等待排队（可配置超时）或平滑切换至 CPU 模式。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal

BUSY_LEASE_PHASES = frozenset({"hold", "active", "draining", "acquiring", "reserved"})
FREE_LEASE_PHASES = frozenset({"released", "idle", "expired", "none", ""})


@dataclass(slots=True)
class LeaseConfig:
    """GPU 租约与主机份额只读检查配置（默认不硬编码本机路径）。"""

    gpu_lease_path: Path | None = None
    host_quota_path: Path | None = None
    prefer_device: Literal["auto", "cuda", "cpu"] = "auto"
    wait_if_busy: bool = False
    max_wait_s: float = 0.0
    poll_interval_s: float = 2.0
    fallback_to_cpu: bool = True

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None) -> "LeaseConfig":
        """从配置字典或环境变量构造配置，缺省字段取安全默认值。"""
        cfg = data or {}
        raw_lease = cfg.get("gpu_lease_path") or os.environ.get("ALBA_GPU_LEASE_PATH")
        raw_quota = cfg.get("host_quota_path") or os.environ.get("ALBA_HOST_QUOTA_PATH")
        prefer = str(cfg.get("prefer_device", "auto")).lower()
        if prefer not in ("auto", "cuda", "cpu"):
            prefer = "auto"
        return cls(
            gpu_lease_path=Path(raw_lease) if raw_lease else None,
            host_quota_path=Path(raw_quota) if raw_quota else None,
            prefer_device=prefer,  # type: ignore[arg-type]
            wait_if_busy=bool(cfg.get("wait_if_busy", False)),
            max_wait_s=float(cfg.get("max_wait_s", 0.0)),
            poll_interval_s=max(0.05, float(cfg.get("poll_interval_s", 2.0))),
            fallback_to_cpu=bool(cfg.get("fallback_to_cpu", True)),
        )


@dataclass(slots=True)
class LeaseSnapshot:
    """一次只读检查得到的主机 GPU/队列状态快照。"""

    gpu_available: bool
    reason: str
    lease_phase: str | None = None
    lease_holder: str | None = None
    lease_gpu: str | None = None
    lease_expires_unix: float | None = None
    quota_can_start_heavy: bool | None = None
    quota_memory_tight: bool | None = None
    quota_non_mainline_gpu: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ExecutionDecision:
    """最终执行设备决策结果。"""

    device: Literal["cuda", "cpu", "queued"]
    reason: str
    waited_s: float
    snapshot: LeaseSnapshot

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "reason": self.reason,
            "waited_s": round(self.waited_s, 4),
            "snapshot": self.snapshot.to_dict(),
        }


def _read_json_readonly(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """只读读取 JSON 文件；失败返回明确原因，不抛未捕获异常。"""
    if not path.exists():
        return None, f"文件不存在: {path}"
    try:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if not isinstance(payload, dict):
            return None, f"JSON 根节点非对象: {path}"
        return payload, None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"读取失败 ({path}): {exc}"


def inspect_host_lease(
    config: LeaseConfig,
    *,
    now_unix: float | None = None,
) -> LeaseSnapshot:
    """只读检查主机 GPU 租约与算力份额状态。"""
    now = time.time() if now_unix is None else now_unix
    reasons: list[str] = []
    gpu_ok = True

    lease_phase: str | None = None
    lease_holder: str | None = None
    lease_gpu: str | None = None
    lease_expires: float | None = None

    if config.gpu_lease_path is not None:
        data, err = _read_json_readonly(config.gpu_lease_path)
        if err is not None:
            reasons.append(f"租约文件不可读({err})")
        elif data is not None:
            lease_phase = str(data.get("phase", "")).strip().lower()
            lease_holder = data.get("id") or data.get("purpose") or data.get("model")
            lease_gpu = data.get("gpu")
            raw_exp = data.get("expires_unix")
            lease_expires = float(raw_exp) if raw_exp is not None else None
            expired = lease_expires is not None and now > lease_expires
            if lease_phase in BUSY_LEASE_PHASES and not expired:
                gpu_ok = False
                reasons.append(
                    f"GPU 租约占用中(phase={lease_phase}, holder={lease_holder})"
                )
            elif lease_phase and lease_phase not in FREE_LEASE_PHASES and not expired:
                gpu_ok = False
                reasons.append(f"GPU 租约处于未知占用态(phase={lease_phase})")

    quota_can_start: bool | None = None
    quota_mem_tight: bool | None = None
    quota_non_mainline_gpu: bool | None = None

    if config.host_quota_path is not None:
        qdata, qerr = _read_json_readonly(config.host_quota_path)
        if qerr is not None:
            reasons.append(f"份额文件不可读({qerr})")
        elif qdata is not None:
            if "可新起大作业" in qdata:
                quota_can_start = bool(qdata["可新起大作业"])
                if not quota_can_start:
                    gpu_ok = False
                    reasons.append("主机份额标记禁止新起大作业(可新起大作业=false)")
            if "内存紧张" in qdata:
                quota_mem_tight = bool(qdata["内存紧张"])
                if quota_mem_tight:
                    gpu_ok = False
                    reasons.append("主机物理内存紧张(内存紧张=true)")
            if qdata.get("GPU租约") not in (None, "", False):
                gpu_ok = False
                reasons.append(f"主机份额报告存在活动 GPU 租约({qdata.get('GPU租约')})")
            wsl_cfg = qdata.get("WSL")
            if isinstance(wsl_cfg, dict) and "GPU非主线准入" in wsl_cfg:
                quota_non_mainline_gpu = bool(wsl_cfg["GPU非主线准入"])
                # 若明确禁用非主线 GPU 准入且处于非主线错峰侧车，标记 GPU 暂不可抢占
                if not quota_non_mainline_gpu and config.prefer_device == "auto":
                    gpu_ok = False
                    reasons.append("主机份额关闭非主线 GPU 准入(GPU非主线准入=false)")

    if gpu_ok:
        reason = "GPU 租约与主机份额均空闲，允许使用 GPU 加速"
    else:
        reason = "；".join(reasons)

    return LeaseSnapshot(
        gpu_available=gpu_ok,
        reason=reason,
        lease_phase=lease_phase,
        lease_holder=str(lease_holder) if lease_holder is not None else None,
        lease_gpu=str(lease_gpu) if lease_gpu is not None else None,
        lease_expires_unix=lease_expires,
        quota_can_start_heavy=quota_can_start,
        quota_memory_tight=quota_mem_tight,
        quota_non_mainline_gpu=quota_non_mainline_gpu,
    )


def has_torch_cuda() -> bool:
    """无副作用探测本机当前虚拟环境是否具备可用的 PyTorch CUDA。"""
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def negotiate_execution_device(
    config: LeaseConfig,
    *,
    cuda_runtime_available: bool | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    now_fn: Callable[[], float] = time.time,
) -> ExecutionDecision:
    """结合租约状态、等待预算与 CUDA 可用性，返回最终执行设备决策。"""
    if config.prefer_device == "cpu":
        snap = inspect_host_lease(config, now_unix=now_fn())
        return ExecutionDecision(
            device="cpu",
            reason="配置显式指定 CPU 模式",
            waited_s=0.0,
            snapshot=snap,
        )

    cuda_ready = has_torch_cuda() if cuda_runtime_available is None else cuda_runtime_available
    start = clock_fn()

    while True:
        snap = inspect_host_lease(config, now_unix=now_fn())
        elapsed = clock_fn() - start

        if snap.gpu_available:
            if cuda_ready:
                return ExecutionDecision(
                    device="cuda",
                    reason=snap.reason,
                    waited_s=elapsed,
                    snapshot=snap,
                )
            if config.fallback_to_cpu:
                return ExecutionDecision(
                    device="cpu",
                    reason=f"租约空闲，但当前环境未检测到可用 CUDA 运行时，自动切换 CPU 模式（{snap.reason}）",
                    waited_s=elapsed,
                    snapshot=snap,
                )
            return ExecutionDecision(
                device="queued",
                reason="租约空闲但 CUDA 不可用且禁止回退 CPU",
                waited_s=elapsed,
                snapshot=snap,
            )

        if config.wait_if_busy and elapsed < config.max_wait_s:
            remaining = config.max_wait_s - elapsed
            sleep_fn(min(config.poll_interval_s, remaining))
            continue

        if config.fallback_to_cpu:
            return ExecutionDecision(
                device="cpu",
                reason=f"GPU 暂忙（{snap.reason}），优雅切换 CPU 模式运行",
                waited_s=elapsed,
                snapshot=snap,
            )

        return ExecutionDecision(
            device="queued",
            reason=f"GPU 暂忙且等待超时（{snap.reason}），保持排队待命",
            waited_s=elapsed,
            snapshot=snap,
        )
