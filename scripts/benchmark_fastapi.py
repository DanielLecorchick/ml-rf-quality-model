#!/usr/bin/env python3
"""Measure local ASGI request latency and warmed model throughput for a trusted artifact."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from _benchmark_utils import machine, peak_rss_bytes, positive, statistics, write_report
from fastapi.testclient import TestClient

from rf_quality.api import create_app
from rf_quality.artifacts import load_model_bundle, predict_bundle
from rf_quality.dataset import WindowDataset
from rf_quality.features import FEATURE_NAMES, extract_features
from rf_quality.provenance import sha256_file


def measure(call, repeats, warmup, size):
    for _ in range(warmup):
        call()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        timings.append(time.perf_counter() - start)
    return statistics(timings, size)


def benchmark_api(args, signals):
    payloads = [
        {"station_id": "benchmark", "i": signal[0].tolist(), "q": signal[1].tolist()}
        for signal in signals
    ]
    body_single = json.dumps(payloads[0], allow_nan=False)
    body_batch = json.dumps({"observations": payloads}, allow_nan=False)
    with tempfile.TemporaryDirectory(prefix="rf-quality-api-bench-") as temp:
        start = time.perf_counter()
        app = create_app(args.model, alert_db=Path(temp) / "alerts.sqlite")
        startup = time.perf_counter() - start
        with TestClient(app) as client:

            def post(route, body):
                response = client.post(
                    route, content=body, headers={"content-type": "application/json"}
                )
                response.raise_for_status()

            return startup, {
                "/predict": measure(
                    lambda: post("/predict", body_single), args.calls, args.warmup, 1
                ),
                "/predict/batch": measure(
                    lambda: post("/predict/batch", body_batch),
                    args.calls,
                    args.warmup,
                    len(signals),
                ),
            }


def benchmark_model(args, signals):
    features = np.stack([extract_features(signal) for signal in signals])
    model, manifest = load_model_bundle(args.model)
    direct = measure(
        lambda: predict_bundle(model, manifest, signals, features, FEATURE_NAMES),
        args.calls,
        args.warmup,
        len(signals),
    )
    return direct, str(getattr(model, "device", "cpu")), manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Trusted bundle directory")
    parser.add_argument("--data", type=Path, required=True, help="NPZ with compatible I/Q windows")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=positive, default=5)
    parser.add_argument("--calls", type=positive, default=100)
    parser.add_argument("--batch-size", type=positive, default=16)
    args = parser.parse_args()
    dataset = WindowDataset.load(args.data)
    if args.batch_size > min(len(dataset.signals), 64):
        parser.error("--batch-size must be at most 64 and at most the number of available windows")
    if dataset.feature_names != FEATURE_NAMES:
        parser.error("NPZ feature names must match the API schema")
    signals = dataset.signals[: args.batch_size]
    direct, device, manifest = benchmark_model(args, signals)
    startup, endpoints = benchmark_api(args, signals)
    write_report(
        args.out,
        {
            "scope": "Serial local TestClient/ASGI requests with pre-encoded JSON and fresh temporary SQLite",
            "model_scope": "Direct predict_bundle on precomputed features and loaded I/Q; batch timing",
            "memory_scope": "Whole process lifetime high-water RSS; excludes GPU memory",
            "dataset_origin": dataset.origin,
            "dataset_sha256": sha256_file(args.data),
            "model": manifest["name"],
            "model_manifest_sha256": sha256_file(args.model / "manifest.json"),
            "model_payload_sha256": manifest["sha256"],
            "model_device": device,
            "signal_length": manifest["signal_length"],
            "machine": machine(),
            "packages": {
                name: version(name) for name in ("numpy", "fastapi", "httpx", "starlette")
            },
            "training_library_versions": manifest["library_versions"],
            "warmup_calls_per_case": args.warmup,
            "startup_seconds": startup,
            "peak_process_rss_bytes": peak_rss_bytes(),
            "direct_model": direct,
            "endpoints": endpoints,
        },
    )


if __name__ == "__main__":
    main()
