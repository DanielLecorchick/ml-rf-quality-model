"""Run the performance CLIs on tiny synthetic inputs with local ASGI requests."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from rf_quality.artifacts import save_model_bundle
from rf_quality.models.adapters import XGBoostRF
from rf_quality.synthetic import generate_synthetic

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def benchmark_input(tmp_path):
    data = generate_synthetic(stations=3, per_station=4, length=32, seed=42)
    return data, data.save(tmp_path / "fixture.npz")


def run_benchmark(script, data_path, output, *options):
    invocation = subprocess.run(
        [sys.executable, str(SCRIPTS / script), "--data", str(data_path),
         "--out", str(output), *options],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert invocation.returncode == 0, invocation.stdout + invocation.stderr
    assert str(output) in invocation.stdout
    report = json.loads(output.read_text())
    assert report["dataset_sha256"] == hashlib.sha256(data_path.read_bytes()).hexdigest()
    assert report["scope"] and report["memory_scope"]
    assert report["machine"]["python"]
    assert report["packages"]["numpy"]
    return report


def assert_timings(report, *, calls, items):
    assert report["calls"] == calls
    assert report["items_per_call"] == items
    elapsed = report["elapsed_seconds"]
    p50, p95 = report["latency_ms_p50"], report["latency_ms_p95"]
    assert math.isfinite(elapsed) and elapsed > 0
    assert 0 < p50 <= p95 <= elapsed * 1_000
    assert report["items_per_second"] == pytest.approx(calls * items / elapsed)


def assert_rss(value):
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        assert isinstance(value, int) and value > 0
    else:
        assert value is None


def test_benchmark_dask_cli(benchmark_input, tmp_path):
    pytest.importorskip("dask")
    data, path = benchmark_input
    figure = tmp_path / "dask.png"
    report = run_benchmark(
        "benchmark_dask.py", path, tmp_path / "reports" / "dask.json",
        "--windows", "3", "--repeats", "2", "--figure", str(figure),
    )
    assert report["warmup_calls_per_case"] == 1
    assert report["packages"]["scipy"]
    assert report["feature_parity_across_cases"]
    assert figure.stat().st_size > 0
    serial, *threaded = report["cases"]
    assert (serial["workers"], serial["scheduler"], serial["dask_version"]) == (1, "serial", None)
    assert [row["workers"] for row in threaded] == [2, 4, 8]
    assert all(row["scheduler"] == "dask-threads" and row["dask_version"] for row in threaded)
    expected_features = hashlib.sha256(data.features[:3].tobytes()).hexdigest()
    for case in report["cases"]:
        assert case["dataset_origin"] == "synthetic"
        assert case["signal_length"] == 32
        assert case["feature_sha256"] == expected_features
        assert case["matches_npz_features"]
        assert case["selected_window_ids_sha256"] == serial["selected_window_ids_sha256"]
        assert case["npz_load_and_validate_seconds"] > 0
        assert sum(case["assembly_and_extraction_seconds"]) == case["elapsed_seconds"]
        assert_rss(case["peak_process_rss_bytes"])
        assert_timings(case, calls=2, items=3)


@pytest.mark.parametrize("bad_input", ["missing", "qc-mismatch", "too-many-windows"])
def test_benchmark_dask_rejects_bad_input(benchmark_input, tmp_path, bad_input):
    _, path = benchmark_input
    output = tmp_path / "dask.json"
    options = []
    if bad_input == "missing":
        path = tmp_path / "missing.npz"
    elif bad_input == "qc-mismatch":
        qc = tmp_path / "qc.json"
        qc.write_text(json.dumps({"outputs": [{"file": path.name, "sha256": "wrong"}]}))
        options = ["--qc-report", str(qc)]
    else:
        options = ["--windows", "100"]
    call = subprocess.run(
        [sys.executable, str(SCRIPTS / "benchmark_dask.py"), "--data", str(path),
         "--out", str(output), "--workers", "1", *options],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert call.returncode == 2
    assert not output.exists()
    messages = {"missing": "No such file", "qc-mismatch": "does not match",
                "too-many-windows": "exceeds dataset size"}
    assert messages[bad_input] in call.stderr


def test_benchmark_fastapi_cli(benchmark_input, tmp_path):
    for dependency in ("fastapi", "httpx", "xgboost"):
        pytest.importorskip(dependency)
    data, path = benchmark_input
    model = XGBoostRF(seed=42, n_estimators=2)
    model.fit(data.signals, data.features, data.labels)
    bundle = save_model_bundle(
        model, "xgboost", data, tmp_path / "bundle", seed=42, parameters={"n_estimators": 2}
    )
    report = run_benchmark(
        "benchmark_fastapi.py", path, tmp_path / "reports" / "fastapi.json",
        "--model", str(bundle), "--batch-size", "3", "--calls", "2", "--warmup", "1",
    )
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    payload = bundle / manifest["model_file"]
    assert report["model_manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert report["model_payload_sha256"] == hashlib.sha256(payload.read_bytes()).hexdigest()
    assert report["training_library_versions"] == manifest["library_versions"]
    assert report["model_scope"]
    assert (report["dataset_origin"], report["model"], report["model_device"]) == (
        "synthetic", "xgboost", "cpu",
    )
    assert report["signal_length"] == 32
    assert report["warmup_calls_per_case"] == 1
    assert 0 < report["startup_seconds"] < math.inf
    assert_rss(report["peak_process_rss_bytes"])
    assert_timings(report["direct_model"], calls=2, items=3)
    endpoints = report["endpoints"]
    assert set(endpoints) == {"/predict", "/predict/batch"}
    assert_timings(endpoints["/predict"], calls=2, items=1)
    assert_timings(endpoints["/predict/batch"], calls=2, items=3)
