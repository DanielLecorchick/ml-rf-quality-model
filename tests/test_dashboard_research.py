"""Exercise diagnostics and feature ablation with a generated observation export."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rf_quality.dashboard_features import COMPACT_FEATURES

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ENV = {**os.environ, **dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1")}


@pytest.fixture
def research_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import _dashboard_evaluation as reference
    import benchmark_dashboard_ablation as ablation
    import diagnose_dashboard_csv as diagnostics

    return reference, ablation, diagnostics


@pytest.fixture(scope="module")
def v1_reference(tmp_path_factory):
    root = tmp_path_factory.mktemp("v1-reference")
    csv = root / "fixture.csv"
    out = root / "v1"
    rows = []
    for index, station in enumerate(["KD1LE node 43-1", "KD1LE node 43-2", *"ABCDEFG"]):
        for i in range(6):
            rows.append({
                "observation_id": f"{index:02d}-{i}",
                "station": station,
                "frequency": "5.0000 MHz" if index == 1 else "10 MHz",
                "start": f"2026-10-0{1 + i}T00:00:00Z",
                "target_usable": int(i % 3 != 0),
                "label_source": "assistant-review" if i == 2 else "human",
                "feature__rms_native_mean": i + index / 3,
                "feature__fft_bin_width_hz_mean": index % 3,
                "feature__spectral_entropy_mean": (i + index) % 5,
                "feature__longest_gap_seconds_worst": (i * index) % 4,
                "feature__nonfinite_fraction_mean": 0,
                "feature__label_source": i % 3,
                "feature__rms_native_p95": i + index,
            })
    pd.DataFrame(rows).to_csv(csv, index=False)
    call = subprocess.run(
        [sys.executable, str(SCRIPTS / "benchmark_dashboard_csv.py"), "--csv", str(csv),
         "--out", str(out), "--seeds", "2"],
        capture_output=True, text=True, env=ENV, check=False, timeout=45,
    )
    assert call.returncode == 0, call.stdout + call.stderr
    return csv, out


def test_diagnostics_metric_definitions_and_single_class(research_modules):
    _, _, diagnostics = research_modules
    data = pd.DataFrame({
        "y_poor": [0, 0, 0, 1, 1], "pred_poor": [0, 0, 1, 1, 0],
        "score": [0.1, 0.2, 0.9, 0.8, 0.3],
    })
    row = diagnostics.diagnostic_metrics(data)
    assert [row[key] for key in ("tn", "fp", "fn", "tp")] == [2, 1, 1, 1]
    assert row["false_positive_rate"] == pytest.approx(1 / 3)
    assert row["false_negative_rate"] == row["f1_poor"] == 0.5
    assert row["balanced_accuracy"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    assert row["average_precision"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    single_class = diagnostics.diagnostic_metrics(data.loc[data.y_poor.eq(0)])
    assert all(np.isnan(single_class[key]) for key in (
        "false_negative_rate", "average_precision", "balanced_accuracy", "f1_poor",
    ))
    assert single_class["false_positive_rate"] == pytest.approx(1 / 3)
    assert diagnostics.frequency_groups(pd.DataFrame({
        "frequency": ["10.000 MHz", 10, "n/a", None, 0],
    })).tolist() == ["10", "10", "unknown", "unknown", "unknown"]


def test_seed_summaries_do_not_pool_repeated_observations(research_modules):
    _, _, diagnostics = research_modules
    rows = pd.DataFrame({
        "model": ["majority"] * 5, "seed": [42, 42, 42, 42, 43],
        "site": ["S"] * 5, "observation_id": ["a", "b", "c", "d", "a"],
        "y_poor": [0] * 5, "pred_poor": [1, 1, 1, 1, 0], "score": [1, 1, 1, 1, 0],
    })
    grouped = diagnostics.by_split(rows, ("site",))
    summary = diagnostics.summarize_groups(grouped, rows, "site").iloc[0]
    assert summary.false_positive_rate_mean == 0.5
    assert summary.false_positive_rate_std == pytest.approx(np.sqrt(0.5))
    assert summary.unique_observations == 4
    assert summary.false_positive_rate_count == 2
    assert summary.average_precision_count == 0


def test_diagnostics_use_manifest_ids_and_record_distinct_errors(
    research_modules, v1_reference, tmp_path,
):
    shared, _, diagnostics = research_modules
    csv, baseline = v1_reference
    out = tmp_path / "diagnostics"
    diagnostics.run(csv, baseline, out)
    ref = shared.load_reference(csv, baseline)
    grouped = pd.read_csv(out / "diagnostics_by_split.csv")
    expected = ref.scores.sort_values(["model", "seed"]).reset_index(drop=True)
    columns = ["n", "tn", "fp", "fn", "tp", "f1_poor", "average_precision", "balanced_accuracy"]
    pd.testing.assert_frame_equal(grouped[columns], expected[columns], check_exact=False)
    errors = pd.read_csv(out / "errors_by_observation.csv")
    assert not errors.duplicated(["model", "observation_id"]).any()
    assert errors.held_out_splits.max() == 2
    assert errors.loc[errors.station.str.startswith("KD1LE"), "site"].nunique() <= 1
    paired = pd.read_csv(out / "label_sensitivity_by_split.csv")
    matched = paired.loc[paired.cohort.eq("exclude_assistant_review")]
    np.testing.assert_allclose(matched.f1_poor_delta, matched.f1_poor - matched.f1_poor_all)
    assert set(paired.cohort) == {"all", "exclude_assistant_review", "human_only"}
    assert (out / "precision_recall.png").stat().st_size > 0
    assert json.loads((out / "diagnostics_manifest.json").read_text())["seeds"] == [42, 43]


def test_ablation_feature_membership_and_repeated_results(research_modules, v1_reference, tmp_path):
    shared, ablation, _ = research_modules
    families = ablation.feature_families()
    names = [feature for columns in families.values() for feature in columns]
    assert len(names) == len(set(names)) == len(COMPACT_FEATURES)
    assert set(names) == COMPACT_FEATURES
    assert "feature__noise_psd_db_native_per_hz_mean" in families["spectral_noise"]
    assert "feature__longest_gap_seconds_worst" in families["continuity_acquisition"]
    csv, baseline = v1_reference
    out = tmp_path / "ablation"
    ablation.run(csv, baseline, out)
    ref = shared.load_reference(csv, baseline)
    by_seed, fitted = ablation.evaluate_ablations(ref)
    compared, _ = ablation.compare_ablations(by_seed)
    saved = pd.read_csv(out / "metrics_by_split.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(compared, saved)
    manifest = json.loads((out / "feature_membership.json").read_text())
    assert manifest["full_feature_matches_reference"]
    assert manifest["fitted_features_by_seed_and_ablation"] == fitted
    for entry in fitted:
        assert "feature__label_source" not in entry["feature_names"]
        assert "feature__rms_native_p95" not in entry["feature_names"]
        assert "feature__nonfinite_fraction_mean" not in entry["feature_names"]
        if entry["ablation"] != "all":
            assert set(entry["feature_names"]).isdisjoint(
                families[entry["ablation"].removeprefix("without_")]
            )
    controls = compared.loc[compared.model.eq("majority")]
    assert controls.f1_poor_delta.eq(0).all()
    assert compared.eval("train_n + validation_n + test_n").eq(len(ref.frame)).all()


def test_ablation_thresholds_and_feature_screen_use_no_test_rows(
    research_modules, v1_reference, monkeypatch,
):
    shared, ablation, _ = research_modules
    ref = shared.load_reference(*v1_reference)
    seed, (train, validation, test) = next(iter(ref.splits.items()))
    ref.splits = {seed: ref.splits[seed]}
    original, _ = ablation.evaluate_ablations(ref)
    # This column gains variation exclusively in the test partition.
    ref.frame.loc[test, "feature__nonfinite_fraction_mean"] = np.arange(len(test))
    ref.frame.loc[test, "feature__rms_native_mean"] += 500
    ref.frame.loc[test, "y_poor"] = 1 - ref.frame.loc[test, "y_poor"]
    monkeypatch.setattr(ablation, "verify_full_result", lambda *args: None)
    changed, fitted = ablation.evaluate_ablations(ref)
    np.testing.assert_array_equal(original.feature_count, changed.feature_count)
    np.testing.assert_array_equal(original.threshold, changed.threshold)
    assert all("feature__nonfinite_fraction_mean" not in row["feature_names"] for row in fitted)
    assert set(train).isdisjoint(test) and set(validation).isdisjoint(test)


def test_missing_or_mismatched_v1_data_is_rejected(research_modules, v1_reference, tmp_path):
    shared, _, diagnostics = research_modules
    csv, baseline = v1_reference
    copied = tmp_path / "v1"
    shutil.copytree(baseline, copied)
    output = tmp_path / "diagnostics"
    with pytest.raises(ValueError, match="separate"):
        diagnostics.run(csv, baseline, baseline)
    changed = tmp_path / "changed.csv"
    changed.write_bytes(csv.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        diagnostics.run(changed, copied, output)
    manifest = copied / "splits.json"
    original = manifest.read_text()
    manifest.write_text("[]")
    with pytest.raises(ValueError, match="nonempty"):
        diagnostics.run(csv, copied, output)

    payload = json.loads(original)
    split = payload[0]
    train = split["train_observation_ids"]
    test = split["test_observation_ids"]
    test[0], train[0] = train[0], test[0]
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="physical sites"):
        shared.load_reference(csv, copied)

    manifest.write_text(original)
    predictions = copied / "predictions_by_split.csv"
    rows = pd.read_csv(predictions)
    rows = rows.drop(rows.index[0])
    rows.to_csv(predictions, index=False)
    with pytest.raises(ValueError, match="manifest test IDs"):
        diagnostics.run(csv, copied, output)
    predictions.unlink()
    with pytest.raises(FileNotFoundError, match="predictions_by_split"):
        diagnostics.run(csv, copied, output)
    assert not output.exists()


def test_ablation_reports_when_removal_leaves_no_features(research_modules, v1_reference, monkeypatch):
    shared, ablation, _ = research_modules
    ref = shared.load_reference(*v1_reference)
    ref.features = ["feature__rms_native_mean"]
    monkeypatch.setattr(ablation, "verify_full_result", lambda *args: None)
    by_seed, _ = ablation.evaluate_ablations(ref)
    affected = by_seed.loc[by_seed.ablation.eq("without_amplitude_power") & by_seed.model.ne("majority")]
    assert not affected.empty
    assert affected.status.eq("no_varying_training_features").all()
    assert affected.f1_poor.isna().all()
