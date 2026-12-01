"""Synthetic-only checks for the three-level observation-quality experiment."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location(
    "benchmark_dashboard_v2",
    Path(__file__).resolve().parents[1] / "scripts" / "benchmark_dashboard_v2.py",
)
study = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(study)


def fixture_rows() -> pd.DataFrame:
    rows = []
    for site in range(5):
        for label in study.CLASSES:
            for replicate in range(2):
                rows.append({
                    "observation_id": f"obs-{site}-{label}-{replicate}",
                    "station": f"site-{site}",
                    "station_pk": f"site-{site}",
                    "start": f"2026-10-{site + 1:02d}T00:00:00Z",
                    "end": f"2026-10-{site + 1:02d}T01:00:00Z",
                    "label": label,
                    "target_usable": (1 if label == "usable"
                                      else 0 if label == "not-usable" else np.nan),
                    "feature_version": "sqa-0.1",
                    "feature__rms_native_mean": (1 + site * 0.01 if label == "usable" else
                                                  .2 + site * .02 if label == "partially-usable"
                                                  else .001 + site * .0001),
                    "feature__spectral_entropy_mean": (.4 if label == "usable" else
                                                       .7 if label == "partially-usable" else .1)
                    + replicate * .02,
                    "feature__peak_amplitude_native_mean": (0.9 if label == "usable"
                                                             else 0.4 if label == "partially-usable"
                                                             else 0.003) + replicate * .01,
                })
    return pd.DataFrame(rows)


def test_three_labels_preserved_and_partial_target_blank():
    source = fixture_rows()
    result, features = study.read_v2(source.to_csv(index=False).encode())
    assert set(result.label) == set(study.CLASSES)
    assert result.loc[result.label == "partially-usable", "target_usable"].isna().all()
    assert len(features) == 3
    assert all(field.startswith("feature__") for field in features)
    assert "station" not in features and "target_usable" not in features


def test_rejects_partially_usable_labeled_as_failed():
    source = fixture_rows()
    source.loc[source.label == "partially-usable", "target_usable"] = 0
    with pytest.raises(ValueError, match="target_usable"):
        study.read_v2(source.to_csv(index=False).encode())


def test_rejects_duplicate_observation_ids():
    source = fixture_rows()
    source.loc[1, "observation_id"] = source.loc[0, "observation_id"]
    with pytest.raises(ValueError, match="Duplicate observation_id"):
        study.read_v2(source.to_csv(index=False).encode())


def test_train_only_variation_excludes_held_out_feature():
    df = pd.DataFrame({"good": [1, 2, 3, 4], "test_only": [5, 5, 5, 6]})
    assert study.train_columns(df, np.array([0, 1, 2])) == ["good"]


def test_site_groups_combine_known_node_aliases():
    df = pd.DataFrame({"station": ["KD1LE node 43-1", "KD1LE node 43-3", "Other"]})
    groups = study.site_groups(df)
    assert groups[0] == groups[1] and groups[1] != groups[2]


def test_partial_is_valid_in_first_stage(monkeypatch):
    # Check the semantic contract by inspecting labels passed to the first-stage fit.
    source = fixture_rows().iloc[:6]
    data = source[["feature__rms_native_mean", "feature__spectral_entropy_mean"]].to_numpy()
    original = study._fit
    captured = []

    def spy(name, X, y, seed):
        captured.append(np.asarray(y).copy())
        return original(name, X, y, seed)

    monkeypatch.setattr(study, "_fit", spy)
    y = source.label.map(study.LABEL_TO_INT).to_numpy()
    study.predict_policy("two_stage_logistic", data, y, data, seed=42)
    assert np.array_equal(captured[0], (y == 2).astype(int))
    assert captured[0][y == 1].sum() == 0


def test_fixed_policy_loso_covers_all_observations_without_leakage():
    df, features = study.read_v2(fixture_rows().to_csv(index=False).encode())
    groups = study.site_groups(df)
    results, predictions, splits = study.run_loso(df, features, groups)
    assert len(results) == len(study.MODELS)
    assert len(predictions) == len(df) * len(study.MODELS)
    assert len(splits) == 5
    for split in splits:
        assert set(split["train_observation_ids"]).isdisjoint(split["test_observation_ids"])
        assert len(split["train_selected_features"]) > 0
    assert all(result["n"] == len(df) for result in results)
    assert all(0 <= result["macro_f1"] <= 1 for result in results)
    assert {pred["true_label"] for pred in predictions} == set(study.CLASSES)


def test_multiclass_xgboost_skips_unused_eval_metric():
    df, features = study.read_v2(fixture_rows().to_csv(index=False).encode())
    x = df[features].to_numpy()
    y = df.label.map(study.LABEL_TO_INT).to_numpy()
    model = study._xgboost(x, y, seed=42)

    config = json.loads(model.get_booster().save_config())["learner"]
    assert config["metrics"] == []
    assert config["objective"]["name"] == "multi:softprob"
    assert model.predict_proba(x).shape == (len(df), len(study.CLASSES))


def test_report_uses_evaluated_cohort_and_failure_site_counts():
    profile = {"csv_sha256": "fixture", "observations": 30, "sites": 5,
               "label_counts": dict.fromkeys(study.CLASSES, 10),
               "not_usable_sites": [f"site-{i}" for i in range(5)]}
    report = study.report_text(profile, [])
    assert "All 30 observations participate" in report
    assert "Not-usable examples come from 5 physical site groups" in report


def test_three_class_metrics_separate_partial_from_failed():
    y = np.array([0, 1, 2, 0, 1, 2])
    predicted = np.array([0, 1, 2, 0, 2, 2])
    results = study.evaluate(y, predicted)
    assert results["confusion_matrix"] == [[2, 0, 0], [0, 1, 1], [0, 0, 2]]
    assert results["not_usable_recall"] == 1
    assert results["false_rejection_rate_valid"] == pytest.approx(0.25)


def test_missing_train_class_is_explicit_error():
    source = fixture_rows()
    source.loc[(source.station != "site-0") & (source.label == "not-usable"), "label"] = "partially-usable"
    source.loc[(source.station != "site-0") & (source.target_usable == 0), "target_usable"] = np.nan
    df, names = study.read_v2(source.to_csv(index=False).encode())
    with pytest.raises(ValueError, match="would lack a quality class"):
        study.run_loso(df, names, study.site_groups(df))
