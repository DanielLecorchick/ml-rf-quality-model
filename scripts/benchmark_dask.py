#!/usr/bin/env python3
"""Benchmark serial and threaded feature preprocessing on an existing window NPZ."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

from _benchmark_utils import machine, peak_rss_bytes, positive, statistics, write_report

from rf_quality.dataset import WindowDataset, assemble_windows
from rf_quality.provenance import sha256_file


def benchmark(data: Path, windows: int | None, workers: int, repeats: int) -> dict:
    start = time.perf_counter()
    dataset = WindowDataset.load(data)
    load_seconds = time.perf_counter() - start
    if not len(dataset.signals) or not dataset.signals.shape[2]:
        raise ValueError("The NPZ must contain nonempty I/Q windows")
    if windows is not None and windows > len(dataset.signals):
        raise ValueError("--windows exceeds dataset size")
    selection = slice(windows)
    signals = list(dataset.signals[selection])
    stations = dataset.station_ids[selection].tolist()
    observations = dataset.observation_ids[selection].tolist()
    ids = dataset.window_ids[selection].tolist()

    def extract():
        return assemble_windows(signals, stations, observations, ids, feature_workers=workers)

    warmup = extract()  # Warm imports and feature extraction before collecting timings.
    feature_sha = hashlib.sha256(warmup.features.tobytes()).hexdigest()
    stored_parity = (
        warmup.feature_names == dataset.feature_names
        and feature_sha == hashlib.sha256(dataset.features[selection].tobytes()).hexdigest()
    )
    feature_names = warmup.feature_names
    del warmup
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = extract()
        timings.append(time.perf_counter() - start)
        if hashlib.sha256(result.features.tobytes()).hexdigest() != feature_sha:
            raise ValueError(f"Feature output changed across repeats for {workers} workers")
        del result
    return {
        "workers": workers,
        "scheduler": "serial" if workers == 1 else "dask-threads",
        "dask_version": version("dask") if workers > 1 else None,
        "dataset_origin": dataset.origin,
        "dataset_windows": len(dataset.signals),
        "npz_load_and_validate_seconds": load_seconds,
        "signal_length": signals[0].shape[1],
        "iq_channels": signals[0].shape[0],
        "selected_window_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "feature_names": feature_names,
        "feature_sha256": feature_sha,
        "matches_npz_features": stored_parity,
        "assembly_and_extraction_seconds": timings,
        "peak_process_rss_bytes": peak_rss_bytes(),
        **statistics(timings, len(signals)),
    }


def save_figure(path: Path, cases: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    labels = ["Serial" if row["workers"] == 1 else f'Dask {row["workers"]}' for row in cases]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for key, marker, label in (
        ("latency_ms_p50", "o", "Median"),
        ("latency_ms_p95", "x", "P95"),
    ):
        axes[0].plot(labels, [row[key] / 1000 for row in cases], marker=marker, label=label)
    axes[0].set(ylabel="Seconds per batch")
    axes[0].legend(frameon=False)
    axes[1].bar(labels, [row["items_per_second"] for row in cases], color="#17658a")
    axes[1].set(ylabel="Windows per second")
    fig.suptitle(
        f'{cases[0]["dataset_origin"]} I/Q assembly and features · '
        f'{cases[0]["items_per_call"]:,} windows × {cases[0]["signal_length"]} samples'
    )
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--windows", type=positive, help="Use the first N windows (default: all)")
    parser.add_argument("--workers", type=positive, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=positive, default=5)
    parser.add_argument("--qc-report", type=Path, help="Verify PSWS NPZ against its ingestion report")
    parser.add_argument("--figure", type=Path, help="Optional runtime and throughput figure")
    args = parser.parse_args()
    try:
        dataset_sha = sha256_file(args.data)
        qc = None
        if args.qc_report:
            qc = json.loads(args.qc_report.read_bytes())
            if not any(
                row["file"] == args.data.name and row["sha256"] == dataset_sha
                for row in qc["outputs"]
            ):
                raise ValueError("NPZ name or SHA-256 does not match the PSWS QC report")
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
        ) as pool:
            cases = [
                pool.submit(benchmark, args.data, args.windows, workers, args.repeats).result()
                for workers in dict.fromkeys(args.workers)
            ]
        for key in ("selected_window_ids_sha256", "signal_length", "feature_names", "feature_sha256"):
            if any(case[key] != cases[0][key] for case in cases):
                raise ValueError(f"Output parity check failed for {key}")
        if qc is not None and (
            cases[0]["dataset_origin"] != "psws"
            or cases[0]["dataset_windows"] != qc["generated_windows"]
        ):
            raise ValueError("PSWS NPZ origin or window count does not match the QC report")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    write_report(
        args.out,
        {
            "scope": "Window assembly and feature extraction only; NPZ loading excluded from timings",
            "memory_scope": "Whole-process peak RSS including imports, NPZ load and warmup",
            "scheduler_scope": "One host; Dask threaded scheduler in a fresh process per case",
            "dataset_sha256": dataset_sha,
            "qc_report_sha256": sha256_file(args.qc_report) if args.qc_report else None,
            "selection": "First N windows in NPZ order, or all when N is omitted",
            "feature_parity_across_cases": True if len(cases) > 1 else None,
            "machine": machine(),
            "packages": {name: version(name) for name in ("numpy", "scipy")},
            "warmup_calls_per_case": 1,
            "cases": cases,
        },
    )
    if args.figure:
        save_figure(args.figure, cases)


if __name__ == "__main__":
    main()
