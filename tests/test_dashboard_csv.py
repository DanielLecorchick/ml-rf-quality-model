"""CSV benchmark checks using generated fixtures only."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "benchmark_dashboard_csv",
    Path(__file__).resolve().parents[1] / "scripts" / "benchmark_dashboard_csv.py",
)
benchmark = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(benchmark)

RF = "feature__rms_native_mean"


def export(frame):
    return frame.to_csv(index=False).encode()


@pytest.fixture
def observations():
    return pd.DataFrame(
        [
            {
                "observation_id": f"{i:03}",
                "station": f"site{i // 4}",
                "station_pk": f"{i // 4}",
                "start": f"2026-10-{1 + i % 4:02} 00:00:00",
                "target_usable": i % 2,
                "label": "usable" if i % 2 else "not-usable",
                "label_source": "human",
                "frequency": "10.0000 MHz",
                "reviewer": "anonymous",
                "notes": "fixture",
                RF: float(i),
            }
            for i in range(24)
        ]
    )


def test_site_group_merges_known_nodes_and_shared_aliases(observations):
    observations.loc[:2, "station"] = ["KD1LE node 43-1", " kd1le node 43-3 ", "first alias"]
    with pytest.raises(ValueError, match="station_pk"):
        benchmark.site_groups(benchmark.read_dataset(export(observations))[0], {})
    df = benchmark.read_dataset(export(observations))[0].iloc[:3]
    groups = benchmark.site_groups(df, {"first alias": benchmark.KD1LE_SITE})
    assert len(set(groups)) == 1
    with pytest.raises(ValueError, match="keep all KD1LE nodes together"):
        benchmark.site_groups(df, {"kd1le node 43-1": "A", "kd1le node 43-3": "B"})


def test_group_split_never_reuses_site():
    y = np.tile([0, 1], 12)
    groups = np.repeat([f"S{i}" for i in range(12)], 2)
    first = benchmark.split_groups(y, groups, seed=42)
    tr, va, te = first
    assert set(groups[tr]).isdisjoint(groups[va])
    assert set(groups[tr]).isdisjoint(groups[te])
    assert set(groups[va]).isdisjoint(groups[te])
    assert all(set(y[i]) == {0, 1} for i in first)
    for a, b in zip(first, benchmark.split_groups(y, groups, seed=42), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("target_usable", "0.5", "must be 0 or 1"),
        ("label", "usable", "disagree"),
        ("observation_id", "001", "Duplicate observation_id"),
        ("start", "", "Missing observation start"),
        (RF, float("inf"), "Infinite RF"),
    ],
)
def test_reject_invalid_input(observations, field, value, message):
    observations[field] = observations[field].astype(object)
    observations.loc[0, field] = value
    with pytest.raises(ValueError, match=message):
        benchmark.read_dataset(export(observations))


def test_same_channel_duplicate_rejected_even_with_new_id(observations):
    duplicate = observations.iloc[[0]].assign(observation_id="copy", frequency="10 MHz")
    df, _ = benchmark.read_dataset(export(pd.concat([observations, duplicate])))
    with pytest.raises(ValueError, match="Duplicate station-channel"):
        benchmark.site_groups(df, {})
    df.loc[df.observation_id == "copy", "frequency"] = "15 MHz"
    benchmark.site_groups(df, {})


def test_feature_allowlist_and_train_only_screening(observations):
    leak = "feature__reviewer_id_mean"
    missing = "feature__spectral_entropy_mean"
    observations[leak] = np.arange(len(observations))
    observations[missing] = np.nan
    observations.loc[4:, missing] = 0.9
    observations.loc[0, RF] = np.nan
    df, features = benchmark.read_dataset(export(observations))
    assert features == [RF, missing]
    assert df.observation_id.iloc[0] == "000"
    assert benchmark.training_features(df[features].iloc[:4]) == [RF]
    assert benchmark.training_features(df[features].iloc[:4].assign(**{missing: 0.2})) == [RF]


@pytest.mark.parametrize("model", ["logistic", "xgboost", "isolation_forest"])
def test_missing_values_and_threshold_independent_of_test_scores(model):
    train = np.array([[0, 0], [1, np.nan], [2, 1], [3, 2], [5, 3], [6, 5]])
    y = np.array([0, 0, 0, 0, 1, 1])
    validation = np.array([[1, np.nan], [4, 3]])
    labels = np.array([0, 1])
    scores, threshold, _, _ = benchmark.score_model(
        model, train, y, validation, labels, validation, 42
    )
    scores2, threshold2, _, _ = benchmark.score_model(
        model, train, y, validation, labels, validation[::-1], 42
    )
    assert np.isfinite(scores).all()
    assert threshold == threshold2
    np.testing.assert_allclose(scores, scores2[::-1])


def test_chronological_split_drops_boundary_crossings():
    df = pd.DataFrame(
        {
            "start": pd.to_datetime(
                ["2026-10-03", "2026-10-03", "2026-10-04", "2026-10-05"], utc=True
            ),
            "end": pd.to_datetime(
                ["2026-10-04", "2026-10-05", "2026-10-05", "2026-10-06"], utc=True
            ),
        }
    )
    assert [part.tolist() for part in benchmark.chronological_split(df)] == [[0], [2], [3]]


def test_cli_regenerates_scores_and_manifests(observations, tmp_path, monkeypatch):
    path = tmp_path / "pilot.csv"
    path.write_bytes(export(observations))
    for dirname in ("first", "second"):
        output = tmp_path / dirname
        monkeypatch.setattr(
            sys, "argv", ["benchmark", "--csv", str(path), "--out", str(output), "--seeds", "1"]
        )
        benchmark.main()
    first, second = tmp_path / "first", tmp_path / "second"
    for name in (
        "splits.json",
        "chronological_split.json",
        "predictions_by_split.csv",
        "research_report.md",
    ):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    timings = ["model_fit_seconds", "threshold_selection_seconds", "test_scoring_seconds"]
    metrics = pd.read_csv(first / "metrics_by_split.csv").set_index("model").sort_index()
    assert metrics[timings].ge(0).all().all()
    assert metrics.loc["majority", "threshold_selection_seconds"] == 0
    assert metrics.drop(index="majority")["threshold_selection_seconds"].gt(0).all()
    assert metrics[timings].sum(axis=1).le(metrics["fit_seconds"] + 1e-12).all()
    summary = pd.read_csv(first / "model_summary.csv").set_index("model")
    for name in ["fit_seconds", *timings]:
        pd.testing.assert_series_equal(summary[f"{name}_mean"], metrics[name], check_names=False)
    assert set(timings).issubset(pd.read_csv(first / "chronological_results.csv").columns)
    profile = json.loads((first / "dataset_profile.json").read_text())
    assert profile["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    split = json.loads((first / "splits.json").read_text())[0]
    assert split["feature_names"] == [RF]
    assert split["seed"] == 42
    assert json.loads((first / "chronological_split.json").read_text())["status"].startswith(
        "skipped"
    )


@pytest.fixture
def export_inputs(tmp_path):
    rows = []
    for site in range(8):
        for hour in range(12):
            poor = hour % 2
            rows.append({
                "observation_id": f"{site:02}-{hour:02}",
                "station": f"simulated{site}",
                "target_usable": 1 - poor,
                "label_source": "simulation",
                "start": f"2026-10-01T{hour:02}:00:00Z",
                RF: 1 + 8 * poor + site / 100,
                "feature__spectral_entropy_mean": 0.2 + 0.6 * poor + hour / 1000
                if hour != 4 else None,
                "feature__zero_fraction_mean": 0.0,
                "feature__reviewer": site,
            })
    frame = pd.DataFrame(rows)
    df, columns = benchmark.read_dataset(export(frame))
    y = (1 - df.target_usable).to_numpy()
    groups = benchmark.site_groups(df, {})
    train, val, test = partitions = benchmark.split_groups(y, groups, 42)
    frame.loc[test, "feature__zero_fraction_mean"] = np.linspace(0, 1, len(test))
    path = tmp_path / "simulated.csv"
    path.write_bytes(export(frame))
    names = benchmark.training_features(df[columns].iloc[train])
    split = tmp_path / "splits.json"
    split.write_text(json.dumps([benchmark.split_manifest(df, groups, 42, partitions, names)]))
    return frame, path, split, names, y, (train, val, test)


def export_artifact(monkeypatch, path, split, output, model, *, kind="synthetic", digest=None):
    monkeypatch.setattr(sys, "argv", [
        "benchmark", "--csv", str(path), "--out", str(output), "--export-model", model,
        "--split-manifest", str(split), "--split-seed", "42", "--dataset-kind", kind,
        "--dataset-sha256", digest or hashlib.sha256(path.read_bytes()).hexdigest(),
    ])
    benchmark.main()
    return output


@pytest.mark.parametrize("name", ["xgboost", "isolation_forest"])
def test_feature_export_reload_and_test_independence(export_inputs, tmp_path, monkeypatch, name):
    from rf_quality.feature_artifacts import load_feature_bundle

    frame, path, split, names, y, (train, val, test) = export_inputs
    output = export_artifact(monkeypatch, path, split, tmp_path / "bundle", name)
    bundle = load_feature_bundle(output)
    matrix = frame[names].to_numpy(copy=True)
    scores, threshold, _, _ = benchmark.score_model(
        name, matrix[train], y[train], matrix[val], y[val], matrix[test], 42
    )
    np.testing.assert_array_equal(bundle.score(matrix[test]), scores)
    assert bundle.feature_names == tuple(names)
    assert bundle.manifest["split"] == json.loads(split.read_text())[0]
    assert bundle.manifest["decision_threshold"] == threshold
    assert bundle.manifest["class_mapping"] == {"0": "acceptable", "1": "poor"}
    assert bundle.manifest["score_is_probability"] == (name == "xgboost")
    assert bundle.manifest["score_is_calibrated"] is False

    frame.loc[test, names] = 1000
    frame.loc[test, "target_usable"] = 1
    path.write_bytes(export(frame))
    second = export_artifact(monkeypatch, path, split, tmp_path / "changed-test", name)
    altered = load_feature_bundle(second)
    assert altered.manifest["decision_threshold"] == threshold
    np.testing.assert_array_equal(altered.score(matrix[test]), scores)
    assert altered.manifest["model_payload_sha256"] == bundle.manifest["model_payload_sha256"]


def test_feature_artifact_integrity_and_provenance(export_inputs, tmp_path, monkeypatch):
    from rf_quality.feature_artifacts import _identifier, load_feature_bundle

    _, path, split, _, _, _ = export_inputs
    output = tmp_path / "bundle"
    with pytest.raises(SystemExit):
        export_artifact(monkeypatch, path, split, output, "isolation_forest", digest="wrong")
    assert not output.exists()
    export_artifact(monkeypatch, path, split, output, "isolation_forest")
    manifest_path = output / "manifest.json"
    raw = manifest_path.read_text()
    manifest = json.loads(raw)
    manifest["decision_threshold"] = 1.0
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest checksum"):
        load_feature_bundle(output)
    manifest["library_versions"]["numpy"] = "incompatible"
    manifest.pop("artifact_id")
    manifest["artifact_id"] = _identifier(manifest)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Dependency version changed: numpy"):
        load_feature_bundle(output)
    manifest_path.write_text(raw)
    (output / manifest["model_file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="payload checksum"):
        load_feature_bundle(output)


@pytest.mark.parametrize("name", ["xgboost", "isolation_forest"])
def test_feature_api_schema_scores_and_batch(export_inputs, tmp_path, monkeypatch, name):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from rf_quality.api import create_app
    from rf_quality.feature_artifacts import load_feature_bundle

    frame, path, split, names, _, (_, _, test) = export_inputs
    output = export_artifact(monkeypatch, path, split, tmp_path / "bundle", name,
                             kind="observational")
    model = load_feature_bundle(output)
    rows = frame.iloc[test[:6]][names].to_numpy()
    assert np.isnan(rows).any()
    observations = [
        {"observation_id": str(index), "station_id": "demo",
         "features": {key: float(value) if np.isfinite(value) else None
                      for key, value in reversed(list(zip(names, row, strict=True)))}}
        for index, row in enumerate(rows)
    ]
    db = tmp_path / "iq.sqlite"
    with pytest.raises(ValueError, match="synthetic training artifact"):
        create_app(feature_directory=output, feature_alert_db=tmp_path / "simulated.sqlite")
    with TestClient(create_app(feature_directory=output, alert_db=db)) as api:
        assert api.get("/model").status_code == 503
        assert api.get("/health").status_code == 200
        info = api.get("/model/features").json()
        assert info["feature_names"] == names
        batch = api.post("/predict/features/batch", json={"observations": observations})
        assert batch.status_code == 200, batch.text
        predictions = batch.json()["predictions"]
        direct = model.score(rows)
        np.testing.assert_array_equal([row["score"] for row in predictions], direct)
        assert api.post("/predict/features", json=observations[0]).json() == predictions[0]
        for obs, result in zip(observations, predictions, strict=True):
            assert result["observation_id"] == obs["observation_id"]
            assert result["artifact_id"] == info["artifact_id"]
            assert result["score_is_probability"] == (name == "xgboost")
            assert result["score_is_calibrated"] is False
            label = int(result["score"] >= result["decision_threshold"])
            assert result["predicted_label"] == label
            assert result["quality"] == info["class_mapping"][str(label)]
            assert result["station"] is None
        assert api.get("/alerts/features").status_code == 503
        assert api.post("/predict/features/batch", json={"observations": []}).status_code == 422
        assert api.post("/predict/features/batch", json={"observations": observations * 11}).status_code == 422
        valid = observations[0]["features"]
        for payload in [
            {"features": {names[0]: 1}},
            {"features": {**valid, "reviewer": 1}},
            {"features": {**valid, "frequency": 10}},
            {"features": {**valid, names[0]: True}},
            {"features": {**valid, names[0]: "1.23"}},
            {"features": {**valid, names[0]: 1e200}},
            {"features": valid, "start": "2026-10-01"},
            {"features": valid, "observation_id": 123},
        ]:
            assert api.post("/predict/features", json=payload).status_code == 422
        for nonfinite in (float("nan"), float("inf"), float("-inf")):
            for payload in ({"features": {**valid, names[0]: nonfinite}},
                            {"features": valid, "station_id": nonfinite}):
                response = api.post("/predict/features", content=json.dumps(payload),
                                    headers={"content-type": "application/json"})
                assert response.status_code == 422, response.text
                assert response.json()["detail"]
    assert not db.exists()


def test_feature_monitor_isolation_and_alerts(export_inputs, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from rf_quality.alerts import AlertPolicy
    from rf_quality.api import create_app
    from rf_quality.artifacts import save_model_bundle
    from rf_quality.delivery import dispatch_pending_alerts
    from rf_quality.models.adapters import XGBoostRF
    from rf_quality.synthetic import generate_synthetic

    _, path, split, names, _, _ = export_inputs
    output = export_artifact(monkeypatch, path, split, tmp_path / "features", "xgboost")
    data = generate_synthetic(stations=3, per_station=6, length=32)
    model = XGBoostRF(seed=1, n_estimators=2)
    model.fit(data.signals, data.features, data.labels)
    iq = save_model_bundle(model, "xgboost", data, tmp_path / "iq", seed=1,
                           parameters={"n_estimators": 2})
    iq_db, feature_db = tmp_path / "iq.sqlite", tmp_path / "simulated.sqlite"
    policy = AlertPolicy(min_windows=3, history_windows=4, poor_fraction=2 / 3, cooldown_seconds=3600)

    def payload(index, poor):
        return {"observation_id": str(index), "station_id": "same",
                "features": dict(zip(names, (9.03, 0.805) if poor else (1.03, 0.205),
                                     strict=True))}

    def fail_send(*args, **kwargs):
        pytest.fail("Unexpected external delivery")

    monkeypatch.setattr("requests.Session.post", fail_send)
    with TestClient(create_app(iq, alert_db=iq_db, feature_directory=output,
                               feature_alert_db=feature_db, policy=policy)) as api:
        sig = data.signals[0]
        res = api.post("/predict", json={"station_id": "same", "window_id": "1",
                                        "i": sig[0].tolist(), "q": sig[1].tolist()})
        assert res.json()["station"]["history_count"] == 1
        first = api.post("/predict/features", json=payload(1, True)).json()
        assert first["station"]["history_count"] == 1 and not first["station"]["duplicate"]
        response = api.post("/predict/features/batch", json={
            "observations": [payload(2, True), {"features": {}}]
        })
        assert response.status_code == 422
        assert api.get("/stations/same/features").json()["history_count"] == 1
        assert first["station"]["new_alert"] is None
        second, third = api.post("/predict/features/batch", json={
            "observations": [payload(2, True), payload(3, False)]
        }).json()["predictions"]
        assert [row["predicted_label"] for row in (first, second, third)] == [1, 1, 0]
        assert second["station"]["new_alert"] is None
        assert third["station"]["new_alert"]["poor_fraction"] == 2 / 3
        duplicate = api.post("/predict/features", json=payload(1, True)).json()["station"]
        assert duplicate["duplicate"] and duplicate["history_count"] == 3
        suppressed = api.post("/predict/features", json=payload(4, True)).json()["station"]
        assert suppressed["flagged"] and suppressed["new_alert"] is None
        without_id = api.post("/predict/features", json={
            "station_id": "same", "features": payload(5, True)["features"]
        })
        assert without_id.json()["station"] is None
        history = api.get("/stations/same/features").json()
        assert [row["observation_id"] for row in history["observations"]] == ["4", "3", "2", "1"]
        assert len(api.get("/alerts/features").json()["alerts"]) == 1
        assert api.get("/stations/same").json()["history_count"] == 1
        assert api.get("/alerts").json()["alerts"] == []
    with pytest.raises(ValueError, match="different prediction stream"):
        create_app(feature_directory=output, feature_alert_db=iq_db)
    with pytest.raises(ValueError, match="different prediction stream"):
        create_app(iq, alert_db=feature_db)
    assert dispatch_pending_alerts(feature_db).pending == 1
    with pytest.raises(ValueError, match="Simulated feature alerts are local only"):
        dispatch_pending_alerts(feature_db, endpoint="https://example.invalid", token="stub",
                                confirm_send=True)


def test_feature_benchmark_cli(export_inputs, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    _, path, split, _, _, _ = export_inputs
    bundle = export_artifact(monkeypatch, path, split, tmp_path / "bundle", "isolation_forest")
    output = tmp_path / "benchmark.json"
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_fastapi.py"
    run = subprocess.run([
        sys.executable, str(script), "--feature-model", str(bundle), "--feature-csv", str(path),
        "--out", str(output), "--batch-size", "6", "--calls", "2", "--warmup", "1",
    ], capture_output=True, text=True, timeout=60, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    report = json.loads(output.read_text())
    model = report["feature_model"]
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert model["artifact_id"] == manifest["artifact_id"]
    assert model["dataset_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert set(report["endpoints"]) == {"/predict/features", "/predict/features/batch"}
    for stats, items in [
        (model["direct_single"], 1), (model["direct_batch"], 6),
        (report["endpoints"]["/predict/features"], 1),
        (report["endpoints"]["/predict/features/batch"], 6),
    ]:
        assert stats["calls"] == 2 and stats["items_per_call"] == items
        assert 0 < stats["latency_ms_p50"] <= stats["latency_ms_p95"]
        assert stats["items_per_second"] == pytest.approx(2 * items / stats["elapsed_seconds"])
