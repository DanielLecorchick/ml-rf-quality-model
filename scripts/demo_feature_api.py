#!/usr/bin/env python3
"""Export a simulated CSV fixture and verify predictions and alerts over loopback HTTP."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from benchmark_dashboard_csv import (
    read_dataset,
    site_groups,
    split_groups,
    split_manifest,
    training_features,
)

RMS = "feature__rms_native_mean"
ENTROPY = "feature__spectral_entropy_mean"
SEED = 42
COOLDOWN = 5


def make_fixture(directory):
    csv_path = directory / "simulated.csv"
    rows = []
    for station in range(12):
        for hour in range(12):
            poor = hour % 2
            rows.append({
                "observation_id": f"fixture-{station}-{hour}",
                "station": f"fixture-{station}",
                "label_source": "simulation",
                "target_usable": 1 - poor,
                "start": f"2026-10-01T{hour:02}:00:00Z",
                RMS: 1.0 + 8.0 * poor + 0.01 * station,
                ENTROPY: 0.2 + 0.6 * poor + 0.001 * hour,
            })
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    raw = csv_path.read_bytes()
    frame, candidates = read_dataset(raw)
    groups = site_groups(frame, {})
    partitions = split_groups((1 - frame.target_usable).to_numpy(), groups, SEED)
    names = training_features(frame[candidates].iloc[partitions[0]])
    split_path = directory / "splits.json"
    split_path.write_text(json.dumps([split_manifest(frame, groups, SEED, partitions, names)]))
    return csv_path, split_path, hashlib.sha256(raw).hexdigest()


def request(port, path, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("GET" if body is None else "POST", path,
                           body=None if body is None else json.dumps(body, allow_nan=False),
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        result = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status} {result}")
        return result
    finally:
        connection.close()


def server_port(process, logs):
    deadline = time.monotonic() + 30
    while process.poll() is None and time.monotonic() < deadline:
        if match := re.search(r"Uvicorn running on http://127\.0\.0\.1:(\d+)", logs.read_text()):
            return int(match[1])
        time.sleep(0.05)
    raise RuntimeError(f"Loopback server failed to start. See {logs}")


def exercise(port, directory):
    def payload(index, poor):
        return {
            "station_id": "simulated-station",
            "observation_id": f"demo-{index}",
            "features": {RMS: 9.05 if poor else 1.05, ENTROPY: 0.805 if poor else 0.205},
        }

    metadata = request(port, "/model/features")
    single = payload(1, True)
    batch = {"observations": [payload(2, True), payload(3, False)]}
    (directory / "single.json").write_text(json.dumps(single, indent=2) + "\n")
    (directory / "batch.json").write_text(json.dumps(batch, indent=2) + "\n")
    first = request(port, "/predict/features", single)
    second, third = request(port, "/predict/features/batch", batch)["predictions"]
    assert [row["predicted_label"] for row in (first, second, third)] == [1, 1, 0]
    assert first["station"]["new_alert"] is None and second["station"]["new_alert"] is None
    trigger = third["station"]["new_alert"]
    assert trigger and trigger["poor_fraction"] == 2 / 3
    duplicate = request(port, "/predict/features", single)["station"]
    assert duplicate["duplicate"] and duplicate["history_count"] == 3
    suppressed = request(port, "/predict/features", payload(4, True))["station"]
    assert suppressed["flagged"] and suppressed["new_alert"] is None
    elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(trigger["created_at"])).total_seconds()
    time.sleep(max(0, COOLDOWN + 0.1 - elapsed))
    resumed = request(port, "/predict/features", payload(5, True))["station"]
    assert resumed["new_alert"]
    history = request(port, "/stations/simulated-station/features")
    alerts = request(port, "/alerts/features")
    assert history["history_count"] == 5 and len(alerts["alerts"]) == 2
    return {
        "transport": "Loopback HTTP (Uvicorn)", "model": metadata,
        "predictions": [first, second, third], "duplicate": duplicate,
        "during_cooldown": suppressed, "after_cooldown": resumed, "station": history, **alerts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New local output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    csv_path, split_path, digest = make_fixture(args.out)
    model = args.out / "artifact"
    subprocess.run([
        sys.executable, str(Path(__file__).with_name("benchmark_dashboard_csv.py")),
        "--csv", str(csv_path), "--out", str(model), "--export-model", "xgboost",
        "--split-manifest", str(split_path), "--split-seed", str(SEED),
        "--dataset-sha256", digest, "--dataset-kind", "synthetic",
    ], check=True)
    log_path = args.out / "uvicorn.log"
    with log_path.open("w") as logs, subprocess.Popen([
        sys.executable, "-m", "rf_quality", "serve", "--port", "0",
        "--feature-model", str(model), "--feature-alert-db", str(args.out / "simulated.sqlite"),
        "--min-windows", "3", "--poor-fraction", str(2 / 3), "--history-windows", "5",
        "--cooldown-seconds", str(COOLDOWN),
    ], stdout=logs, stderr=subprocess.STDOUT) as process:
        try:
            result = exercise(server_port(process, log_path), args.out)
        finally:
            if process.poll() is None:
                process.terminate()
    output = args.out / "demo.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified loopback predictions, deduplication, cooldown, and two local alerts. See {output}")


if __name__ == "__main__":
    main()
