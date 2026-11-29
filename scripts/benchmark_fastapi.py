#!/usr/bin/env python3
"""Measure local ASGI request latency and warmed model throughput for a trusted artifact."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
from _benchmark_utils import machine, peak_rss_bytes, positive, statistics, write_report
from fastapi.testclient import TestClient

from rf_quality.api import create_app
from rf_quality.artifacts import load_model_bundle, predict_bundle
from rf_quality.dataset import WindowDataset
from rf_quality.feature_artifacts import load_feature_bundle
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


def benchmark_api(args, signals, feature_rows):
    cases = {}

    def add_cases(route, payloads):
        cases[route] = (json.dumps(payloads[0], allow_nan=False), 1)
        cases[f"{route}/batch"] = (
            json.dumps({"observations": payloads}, allow_nan=False), len(payloads)
        )

    if signals is not None:
        add_cases("/predict", [
            {"station_id": "benchmark", "i": signal[0].tolist(), "q": signal[1].tolist()}
            for signal in signals
        ])
    if feature_rows is not None:
        add_cases("/predict/features", [{"features": row} for row in feature_rows])
    with tempfile.TemporaryDirectory(prefix="rf-quality-api-bench-") as temp:
        start = time.perf_counter()
        app = create_app(args.model, feature_directory=args.feature_model,
                         alert_db=Path(temp) / "alerts.sqlite")
        startup = time.perf_counter() - start
        with TestClient(app) as client:

            def post(route, body):
                response = client.post(
                    route, content=body, headers={"content-type": "application/json"}
                )
                response.raise_for_status()

            return startup, {
                route: measure(partial(post, route, body), args.calls, args.warmup, size)
                for route, (body, size) in cases.items()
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


def benchmark_features(args):
    import pandas as pd

    bundle = load_feature_bundle(args.feature_model)
    manifest = bundle.manifest
    provenance = manifest["provenance"]
    digest = sha256_file(args.feature_csv)
    if digest != provenance["dataset_sha256"]:
        raise ValueError("--feature-csv must match the bundle's recorded source SHA-256")
    ids = manifest["split"]["test_observation_ids"][:args.batch_size]
    if len(ids) != args.batch_size:
        raise ValueError("--batch-size exceeds the number of available held-out feature rows")
    names = list(bundle.feature_names)
    source = pd.read_csv(args.feature_csv, usecols=["observation_id", *names],
                         dtype={"observation_id": "string"})
    source["observation_id"] = source.observation_id.str.strip()
    values = source.set_index("observation_id").loc[ids, names].apply(pd.to_numeric)
    rows = [
        {key: None if pd.isna(value) else float(value)
         for key, value in zip(names, values_row, strict=True)}
        for values_row in values.itertuples(index=False, name=None)
    ]
    matrix = bundle.input_matrix(rows)
    return rows, {
        "dataset_origin": provenance["dataset_kind"],
        "dataset_sha256": digest,
        "input_scope": "First batch-size held-out observations in split order, scored without labels",
        "model": manifest["name"],
        "artifact_id": manifest["artifact_id"],
        "model_manifest_sha256": sha256_file(args.feature_model / "manifest.json"),
        "model_payload_sha256": manifest["model_payload_sha256"],
        "training_library_versions": manifest["library_versions"],
        "split_seed": manifest["split"]["seed"],
        "model_scope": "CPU predict on ordered, validated feature matrices including fitted preprocessing",
        "direct_single": measure(lambda: bundle.score(matrix[:1]), args.calls, args.warmup, 1),
        "direct_batch": measure(lambda: bundle.score(matrix), args.calls, args.warmup, len(rows)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Trusted I/Q bundle directory")
    parser.add_argument("--data", type=Path, help="NPZ with compatible I/Q windows")
    parser.add_argument("--feature-model", type=Path, help="Trusted dashboard feature bundle")
    parser.add_argument("--feature-csv", type=Path, help="Explicitly identified local CSV used for the bundle")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=positive, default=5)
    parser.add_argument("--calls", type=positive, default=100)
    parser.add_argument("--batch-size", type=positive, default=16)
    args = parser.parse_args()
    if (args.model is None) != (args.data is None):
        parser.error("--model and --data must be provided together")
    if (args.feature_model is None) != (args.feature_csv is None):
        parser.error("--feature-model and --feature-csv must be provided together")
    if args.model is None and args.feature_model is None:
        parser.error("Provide at least one benchmark model and its input")
    if args.batch_size > 64:
        parser.error("--batch-size must be at most 64")
    signals, feature_rows = None, None
    report = {
        "scope": "Serial in-process TestClient/ASGI requests with pre-encoded JSON. "
                 "I/Q endpoints write to fresh temporary SQLite. Feature monitoring is disabled.",
        "memory_scope": "Whole process lifetime high-water RSS; excludes GPU memory",
        "machine": machine(),
        "packages": {name: version(name) for name in ("numpy", "fastapi", "httpx", "starlette")},
        "warmup_calls_per_case": args.warmup,
    }
    if args.model is not None:
        dataset = WindowDataset.load(args.data)
        if args.batch_size > len(dataset.signals):
            parser.error("--batch-size exceeds the number of available I/Q windows")
        if dataset.feature_names != FEATURE_NAMES:
            parser.error("NPZ feature names must match the API schema")
        signals = dataset.signals[:args.batch_size]
        direct, device, manifest = benchmark_model(args, signals)
        report.update(
            model_scope="Direct predict_bundle on precomputed features and loaded I/Q; batch timing",
            dataset_origin=dataset.origin,
            dataset_sha256=sha256_file(args.data),
            model=manifest["name"],
            model_manifest_sha256=sha256_file(args.model / "manifest.json"),
            model_payload_sha256=manifest["sha256"],
            model_device=device,
            signal_length=manifest["signal_length"],
            training_library_versions=manifest["library_versions"],
            direct_model=direct,
        )
    if args.feature_model is not None:
        try:
            feature_rows, report["feature_model"] = benchmark_features(args)
        except ValueError as error:
            parser.error(str(error))
    startup, endpoints = benchmark_api(args, signals, feature_rows)
    report.update(startup_seconds=startup, endpoints=endpoints, peak_process_rss_bytes=peak_rss_bytes())
    write_report(args.out, report)


if __name__ == "__main__":
    main()
