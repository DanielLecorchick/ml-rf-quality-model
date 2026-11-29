"""Shared reporting for local performance measurements."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def machine() -> dict:
    affinity = getattr(os, "sched_getaffinity", None)
    cpuinfo = Path("/proc/cpuinfo")
    cpu_model = platform.processor()
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            field, _, value = line.partition(":")
            if field.strip() == "model name":
                cpu_model = value.strip()
                break
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "available_cpus": len(affinity(0)) if affinity else os.cpu_count(),
        "python": platform.python_version(),
        "thread_environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "CUDA_VISIBLE_DEVICES",
            )
        },
    }


def peak_rss_bytes() -> int | None:
    # Linux reports KiB, macOS reports bytes. Leave unsupported platforms null.
    if not (sys.platform.startswith("linux") or sys.platform == "darwin"):
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * 1024 if sys.platform.startswith("linux") else peak


def statistics(seconds: list[float], items_per_call: int) -> dict:
    return {
        "calls": len(seconds),
        "items_per_call": items_per_call,
        "elapsed_seconds": sum(seconds),
        "latency_ms_p50": float(np.percentile(seconds, 50) * 1000),
        "latency_ms_p95": float(np.percentile(seconds, 95) * 1000),
        "items_per_second": len(seconds) * items_per_call / sum(seconds),
    }


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)
