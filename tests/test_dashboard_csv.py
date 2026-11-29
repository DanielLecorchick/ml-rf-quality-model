"""CSV benchmark checks using generated fixtures only."""

from __future__ import annotations

import hashlib
import importlib.util
import json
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
