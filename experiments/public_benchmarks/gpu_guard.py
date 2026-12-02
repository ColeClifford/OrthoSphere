"""Strict GPU safety guard for shared compute hosts.

Must be imported and called BEFORE importing torch or jax.
Enforces:
- Never allocate GPU memory or launch GPU kernels if `nvidia-smi` reports any
  existing GPU memory usage > max_used_mib (default 500 MiB) or utilization > max_util_pct (default 5%).
- Defaults to CPU-only execution (`CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS=cpu`)
  unless `allow_gpu=True` AND the GPU is verified idle.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class GPUStatus:
    available: bool
    name: str
    memory_used_mib: float
    memory_total_mib: float
    utilization_pct: float
    idle: bool
    reason: str


def query_gpu_status(
    max_used_mib: float = 500.0,
    max_util_pct: float = 5.0,
) -> GPUStatus:
    """Inspect GPU state cleanly via nvidia-smi without disturbing running jobs."""
    if shutil.which("nvidia-smi") is None:
        return GPUStatus(
            available=False,
            name="none",
            memory_used_mib=0.0,
            memory_total_mib=0.0,
            utilization_pct=0.0,
            idle=False,
            reason="nvidia-smi not found",
        )
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
    except Exception as exc:
        return GPUStatus(
            available=False,
            name="unknown",
            memory_used_mib=0.0,
            memory_total_mib=0.0,
            utilization_pct=0.0,
            idle=False,
            reason=f"nvidia-smi failed: {exc}",
        )

    if not out:
        return GPUStatus(
            available=False,
            name="none",
            memory_used_mib=0.0,
            memory_total_mib=0.0,
            utilization_pct=0.0,
            idle=False,
            reason="empty nvidia-smi output",
        )

    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    parts = [p.strip() for p in lines[0].split(",")]
    name = parts[0]
    mem_used = float(parts[1])
    mem_total = float(parts[2])
    util = float(parts[3])
    idle = (mem_used <= max_used_mib) and (util <= max_util_pct)
    reason = (
        "GPU idle and safe"
        if idle
        else f"GPU busy ({mem_used:.0f}/{mem_total:.0f} MiB, {util:.0f}% util)"
    )
    return GPUStatus(
        available=True,
        name=name,
        memory_used_mib=mem_used,
        memory_total_mib=mem_total,
        utilization_pct=util,
        idle=idle,
        reason=reason,
    )


def configure_device(
    allow_gpu: bool = False,
    max_used_mib: float = 500.0,
    max_util_pct: float = 5.0,
    cpu_threads: Optional[int] = None,
) -> tuple[str, GPUStatus]:
    """Configure environment variables safely BEFORE importing torch or jax.

    Returns ("cuda" or "cpu", GPUStatus).
    """
    status = query_gpu_status(max_used_mib=max_used_mib, max_util_pct=max_util_pct)
    if allow_gpu and status.available and status.idle:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        return "cuda", status

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    if cpu_threads is not None:
        os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
        os.environ["MKL_NUM_THREADS"] = str(cpu_threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_threads)
    return "cpu", status


if __name__ == "__main__":
    print(query_gpu_status())
