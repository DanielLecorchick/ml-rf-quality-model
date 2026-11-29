#!/usr/bin/env python3
"""Benchmark serial and threaded feature preprocessing on an existing window NPZ."""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

from _benchmark_utils import machine, peak_rss_bytes, positive, statistics, write_report

from rf_quality.dataset import WindowDataset, assemble_windows
from rf_quality.provenance import sha256_file


def benchmark(data: Path, windows: int | None, workers: int, repeats: int) -> dict:
    dataset = WindowDataset.load(data)
    if windows is not None and windows > len(dataset.signals):
        raise ValueError("--windows exceeds dataset size")
    selection = slice(windows)
    signals = list(dataset.signals[selection])
    stations = dataset.station_ids[selection].tolist()
    observations = dataset.observation_ids[selection].tolist()
    ids = dataset.window_ids[selection].tolist()

    def extract():
        return assemble_windows(signals, stations, observations, ids, feature_workers=workers)

    extract()  # Warm imports and feature extraction before collecting timings.
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = extract()
        timings.append(time.perf_counter() - start)
    return {
        "workers": workers,
        "scheduler": "serial" if workers == 1 else "dask-threads",
        "dask_version": version("dask") if workers > 1 else None,
        "dataset_origin": dataset.origin,
        "signal_length": signals[0].shape[1],
        "feature_sha256": hashlib.sha256(result.features.tobytes()).hexdigest(),
        "peak_process_rss_bytes": peak_rss_bytes(),
        **statistics(timings, len(signals)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--windows", type=positive, help="Use the first N windows (default: all)")
    parser.add_argument("--workers", type=positive, nargs="+", default=[1, 2, 4])
    parser.add_argument("--repeats", type=positive, default=5)
    args = parser.parse_args()
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        cases = [
            pool.submit(benchmark, args.data, args.windows, workers, args.repeats).result()
            for workers in dict.fromkeys(args.workers)
        ]
    if len({case["feature_sha256"] for case in cases}) != 1:
        raise ValueError("Feature outputs differ across worker counts")
    write_report(
        args.out,
        {
            "scope": "Window assembly and feature extraction only; NPZ loading excluded from timings",
            "memory_scope": "Process lifetime high-water RSS per worker-count case, including NPZ load",
            "dataset_sha256": sha256_file(args.data),
            "machine": machine(),
            "packages": {name: version(name) for name in ("numpy", "scipy")},
            "warmup_calls_per_case": 1,
            "cases": cases,
        },
    )


if __name__ == "__main__":
    main()
