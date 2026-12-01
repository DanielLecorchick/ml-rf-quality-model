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
from sklearn.metrics import balanced_accuracy_score, fbeta_score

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


@pytest.fixture
def optimization(research_modules):
    import benchmark_dashboard_optimization

    return benchmark_dashboard_optimization


@pytest.mark.parametrize("scores", [
    [0.8, 0.7, 0.6, 0.5, 0.5, 0.5, 0.2, 0.3],
    [0.4] * 8,
])
def test_optimization_thresholds_match_exhaustive_scores(optimization, scores):
    from benchmark_dashboard_csv import threshold_on_validation

    y = np.array([1, 0, 0, 1, 1, 0, 0, 0])
    scores = np.asarray(scores)
    selected = optimization.validation_thresholds(y, scores)
    assert selected["f1_poor"]["threshold"] == threshold_on_validation(y, scores)
    candidates = np.r_[np.unique(scores), np.nextafter(scores.max(), np.inf)]
    for objective, row in selected.items():
        rank = []
        for cutoff in candidates:
            pred = scores >= cutoff
            balanced = balanced_accuracy_score(y, pred)
            f1 = fbeta_score(y, pred, beta=1, zero_division=0)
            if objective == "balanced_accuracy":
                rank.append((balanced, f1))
            else:
                beta = {"f1_poor": 1, "f0_5_poor": 0.5, "f2_poor": 2}[objective]
                rank.append((fbeta_score(y, pred, beta=beta, zero_division=0), balanced))
        best = max(range(len(rank)), key=rank.__getitem__)
        assert row["threshold"] == candidates[best]
        assert row[objective] == pytest.approx(rank[best][0])
        assert row["specificity"] == pytest.approx(row["tn"] / (row["tn"] + row["fp"]))
        assert sum(row[key] for key in optimization.COUNTS) == len(y)
    assert len({row["average_precision"] for row in selected.values()}) == 1


def test_optimization_cli_preserves_v1_and_saves_reproducible_choices(
    optimization, v1_reference, tmp_path,
):
    csv, baseline = v1_reference
    original = {p.name: p.read_bytes() for p in baseline.iterdir()}
    out = tmp_path / "study"
    call = subprocess.run(
        [sys.executable, str(SCRIPTS / "benchmark_dashboard_optimization.py"), "--csv", str(csv),
         "--baseline", str(baseline), "--out", str(out)],
        capture_output=True, text=True, env=ENV, check=False, timeout=60,
    )
    assert call.returncode == 0, call.stdout + call.stderr
    assert {p.name: p.read_bytes() for p in baseline.iterdir()} == original
    with pytest.raises(ValueError, match="outside the v1"):
        optimization.run(csv, baseline, baseline / "study")
    with pytest.raises(FileExistsError, match="already exists"):
        optimization.run(csv, baseline, out)

    metrics = pd.read_csv(out / "metrics_by_split.csv", float_precision="round_trip")
    assert len(metrics) == 2 * 3 * (4 * 2 + 1) * 4
    assert metrics.status.eq("evaluated").all()
    assert metrics[list(optimization.METRICS)].notna().all().all()
    assert metrics.eval("tn + fp + fn + tp").eq(metrics.n).all()
    assert metrics.groupby(["seed", *optimization.KEYS[:-1]]).average_precision.nunique().eq(1).all()
    parity = metrics.query(
        "feature_policy == 'full' and parameter_policy == 'v1' and threshold_objective == 'f1_poor'"
    )
    for col in optimization.PAIRED_METRICS:
        np.testing.assert_allclose(parity[f"{col}_delta_v1"], 0, rtol=0, atol=1e-12)

    trials = pd.read_csv(out / "validation_trials.csv", float_precision="round_trip")
    assert len(trials) == 2 * 3 * 4 * 5 * 4
    keys = ["seed", "model", "feature_set", "threshold_objective"]
    assert trials.groupby(keys).parameters_selected.sum().eq(1).all()
    chosen = trials.loc[trials.parameters_selected, keys + ["average_precision"]]
    np.testing.assert_array_equal(
        chosen.set_index(keys).sort_index().average_precision,
        trials.groupby(keys).average_precision.max(),
    )
    joint = metrics.query("feature_policy == 'validation' and threshold_objective == 'f1_poor'")
    by_feature = trials.query("threshold_objective == 'f1_poor'").set_index(
        ["seed", "model", "feature_set", "parameters"],
    ).sort_index()
    for row in joint.itertuples():
        val = by_feature.loc[row.seed, row.model, row.selected_features, row.selected_parameters]
        assert val.average_precision == by_feature.loc[(row.seed, row.model)].average_precision.max()
        assert val.threshold == row.threshold

    manifest = json.loads((out / "study_manifest.json").read_text())
    assert manifest["v1_full_f1_refits_match"]
    assert manifest["seeds"] == [42, 43]
    expected = json.loads(original["splits.json"])
    splits = json.loads((out / "splits.json").read_text())
    for actual, v1 in zip(splits, expected, strict=True):
        assert {key: actual[key] for key in v1} == v1
        assert all("feature__label_source" not in names for names in actual["fitted_features"].values())
    exposure = pd.read_csv(out / "site_exposure.csv")
    assert exposure.test_splits.sum() == sum(len(split["test_sites"]) for split in expected)
    assert exposure.test_appearances.sum() == parity.loc[parity.model.eq("logistic")].n.sum()
    omitted = pd.read_csv(out / "site_omission_by_split.csv")
    assert set(omitted.omitted_test_site) == set(exposure.site)
    omitted = omitted.query("feature_policy == 'validation'")
    for split in splits:
        for site in split["test_sites"]:
            test_n = len(split["test_observation_ids"])
            site_n = exposure.loc[exposure.site.eq(site), "observations"].item()
            rows = omitted.loc[omitted.seed.eq(split["seed"]) & omitted.omitted_test_site.eq(site)]
            assert len(rows) == 3
            assert rows.n.eq(test_n - site_n).all()


def test_optimization_choices_invariant_to_outer_test(
    optimization, v1_reference, monkeypatch,
):
    ref = optimization.load_reference(*v1_reference)
    seed, (train, valid, test) = next(iter(ref.splits.items()))
    ref.splits = {seed: (train, valid, test)}
    rows, _, trials, manifest = optimization.evaluate(ref)
    ref.frame.loc[test, "feature__nonfinite_fraction_mean"] = np.arange(len(test))
    ref.frame.loc[test, "feature__spectral_entropy_mean"] += 500
    ref.frame.loc[test, "y_poor"] = 1 - ref.frame.loc[test, "y_poor"]
    # The saved v1 test predictions refer to the unmodified dataset.
    monkeypatch.setattr(optimization, "verify_full_result", lambda *args: None)
    changed, _, changed_trials, changed_manifest = optimization.evaluate(ref)
    pd.testing.assert_frame_equal(trials, changed_trials)
    assert changed_manifest == manifest
    locked = ["seed", *optimization.KEYS, "selected_features", "selected_parameters", "threshold"]
    pd.testing.assert_frame_equal(rows[locked], changed[locked])
    assert rows.f1_poor.ne(changed.f1_poor).any()


def test_optimization_records_unavailable_feature_sets(optimization, v1_reference, monkeypatch):
    ref = optimization.load_reference(*v1_reference)
    seed, parts = next(iter(ref.splits.items()))
    ref.splits = {seed: parts}
    ref.features = ["feature__rms_native_mean"]
    monkeypatch.setattr(optimization, "verify_full_result", lambda *args: None)
    rows, _, trials, _ = optimization.evaluate(ref)
    for frame, key in ((rows, "feature_policy"), (trials, "feature_set")):
        spectral = frame.loc[frame[key].eq("spectral_noise")]
        assert spectral.status.eq("no_fittable_features").all()
        assert spectral[["threshold", "average_precision", "tn"]].isna().all().all()
    assert set(rows.loc[rows.feature_policy.eq("validation"), "selected_features"]) == {"full"}


def test_augmented_cutoffs_keep_tied_scores_and_respect_rejection_budget(optimization):
    import _dashboard_augmented_optimization as augmented

    failures = np.array([True, True, False, False, False, False, False])
    scores = np.array([0.9, 0.8, 0.8, 0.8, 0.6, 0.5, 0.2])
    cutoff = augmented.f2_cutoff(failures, scores, 20)
    assert (cutoff.threshold, cutoff.true_rejections, cutoff.false_rejections) == (0.9, 1, 0)
    assert cutoff.f2 == pytest.approx(5 / 9)
    valid_only = augmented.valid_cutoff(scores[~failures], 20)
    assert valid_only > 0.8
    assert not (scores[~failures] >= valid_only).any()
    disabled = augmented.f2_cutoff(failures, 1 - scores, 20)
    assert np.isinf(disabled.threshold)
    assert disabled.record()["threshold"] is None


def test_failure_recall_ranks_preserve_ties_and_absent_comparators(optimization):
    from diagnose_dashboard_failure_recall import compare_rank

    probability = np.array([0.6, 0.3, 0.1])
    outranked, at_or_above = compare_rank(probability, np.array([0.25, 0.3, 0.5]))
    np.testing.assert_allclose(outranked, [1, 0.5, 0])
    np.testing.assert_array_equal(at_or_above, [0, 2, 3])
    for values in compare_rank(probability, np.array([])):
        assert np.isnan(values).all()


def test_cross_station_representation_is_label_blind_and_handles_missing_values(optimization):
    import benchmark_cross_station_rf as cross

    column = "feature__rms_native_mean"
    train = pd.DataFrame({column: [0, 1, 2, 4, 6, 9],
                          "label": ["usable"] * 4 + ["not-usable"] * 2})
    swapped = train.assign(label=["not-usable"] * 2 + ["usable"] * 4)
    a = cross.fit_detector("levels", train, [column])
    b = cross.fit_detector("levels", swapped, [column])
    assert a.scales == b.scales == {column: 4.0}
    np.testing.assert_array_equal(a.imputer.statistics_, b.imputer.statistics_)
    np.testing.assert_array_equal(a.scaler.center_, b.scaler.center_)
    np.testing.assert_array_equal(a.scaler.scale_, b.scaler.scale_)
    samples = pd.DataFrame({cross.BANDWIDTH: [0, 2, 2, np.nan], cross.BIN_WIDTH: [1, 0, 0.5, 1]})
    result = cross.add_relative_bandwidth(samples)
    np.testing.assert_allclose(result[cross.REL_BANDWIDTH], [0, np.nan, 4, np.nan], equal_nan=True)
    assert cross.REL_BANDWIDTH not in samples


def test_cross_station_blend_reduces_weight_on_site_sensitive_component(optimization):
    import benchmark_cross_station_rf as cross

    oof = pd.DataFrame({"physical_site": ["a", "a", "b", "b"],
                        "levels": [0, 0, 2, 2], "integrity": [1, 1, 1, 1]})
    weights, drift = cross.stability_weights(oof)
    np.testing.assert_allclose(drift, [1, 0])
    np.testing.assert_allclose(weights, [1 / 3, 2 / 3])
    np.testing.assert_allclose(cross.combine(oof, weights), [2 / 3, 2 / 3, 4 / 3, 4 / 3])
    np.testing.assert_allclose(cross.midrank([1, 2, 3], [1, 1, 3, 3]), [0.25, 0.5, 0.75])


@pytest.mark.parametrize("kind", ["logistic", "xgboost"])
def test_failure_probability_replay_keeps_outer_data_out_of_calibration(optimization, kind):
    from _dashboard_augmented_optimization import Config, valid_cutoff
    from diagnose_dashboard_failure_recall import matrix, probability_traces

    column = "feature__rms_native_mean"
    train = pd.DataFrame({column: [5, 4, 1, 6, 5, 2],
                          "label": ["usable", "partially-usable", "not-usable"] * 2})
    outer = pd.DataFrame({column: [-100, 100], "label": ["usable", "not-usable"]})
    inner = [(train.iloc[:3], np.arange(3, 6)), (train.iloc[3:], np.arange(3))]
    bounded = kind == "logistic"
    fit, first = probability_traces(kind, Config(), [column], train, train, inner, outer,
                                    bounded=bounded)
    altered = outer.assign(**{column: [2, 3], "label": ["not-usable", "usable"]})
    _, second = probability_traces(kind, Config(), [column], train, train, inner, altered,
                                   bounded=bounded)
    for earlier, later in zip(first[:2], second[:2], strict=True):
        for name in earlier:
            np.testing.assert_array_equal(earlier[name], later[name])
    valid = train.label.ne("not-usable")
    inner_valid = first[1]["failure_probability"][valid]
    assert (inner_valid >= valid_cutoff(inner_valid, 20)).sum() == 0
    if bounded:
        np.testing.assert_array_equal(matrix(fit, train, outer, bounded=True).ravel(), [1, 6])
        np.testing.assert_array_equal(matrix(fit, train, altered, bounded=True).ravel(), [2, 3])


def test_augmented_imported_training_filters_both_holdouts(optimization):
    import _dashboard_augmented_optimization as augmented

    frame = pd.DataFrame([
        ("fit", "fit-hash", None, "human"),
        ("outer", "outer-hash", None, "human"),
        ("inner", "inner-hash", "inner-source", "human"),
        ("outer-duplicate", "outer-hash", None, "human-folder"),
        ("inner-duplicate", "inner-hash", None, "human-folder"),
        ("inner-source-duplicate", "unique-hash", "inner-source", "human-folder"),
        ("independent", "independent-hash", None, "human-folder"),
    ], columns=["observation_id", "feature_sha256", "import_source_sha256", "label_source"])
    parts = {"imported": frame.iloc[3:]}
    result = augmented.append_imports(parts, frame.iloc[[0]], frame.iloc[[1]], frame.iloc[[2]])
    assert result.observation_id.tolist() == ["fit", "independent"]


def test_augmented_choices_lock_before_outer_test_and_flag_inner_fallback(optimization, monkeypatch):
    import _dashboard_augmented_optimization as augmented

    columns = ["feature__rms_native_mean", "feature__spectral_entropy_mean",
               "feature__peak_baseband_hz_mean", "feature__longest_gap_seconds_worst"]
    rows = []
    for i, site in enumerate(["A", "B", "KD1LE", "N5BRG", "WI6P"]):
        for j, label in enumerate(["usable"] * 3 + ["partially-usable"] * 3
                                  + ["not-usable"] * (4 if i in (2, 3) else 0)):
            identifier = f"{site}-{j}"
            rows.append({
                "observation_id": identifier, "station": site, "label": label,
                "label_source": "human", "feature_sha256": identifier, "import_source_sha256": None,
                **dict(zip(columns, [j + i, j * i, j - i, j / (i + 1)], strict=True)),
            })
    df = pd.DataFrame(rows)
    features = {name: sorted(set(columns) & values) for name, values in
                augmented.feature_options(optimization.feature_sets()).items()}
    monkeypatch.setattr(augmented, "grids", lambda: {
        name: (augmented.Config(),) for name in (*augmented.SUPERVISED, augmented.ANOMALY)
    })
    mask = df.station.eq("WI6P")
    train, test = df.loc[~mask], df.loc[mask].copy()
    groups = augmented.site_groups(train)
    fallback = train.loc[train.station.ne("KD1LE")]
    fallback_groups = augmented.site_groups(fallback)
    assert augmented.inner_splits(fallback, fallback_groups)[0] == "within_failure_site_stratified"
    assert augmented.inner_splits(fallback, fallback_groups, anomaly=True)[0] == "physical_site_loso"

    predictions, scores, choices, trials, splits = augmented.evaluate_fold(
        {}, features, train, test, groups, False,
    )
    test[columns] += 1e6
    test["label"] = "not-usable"
    _, changed_scores, changed_choices, changed_trials, changed_splits = augmented.evaluate_fold(
        {}, features, train, test, groups, False,
    )
    assert (choices, trials, splits) == (changed_choices, changed_trials, changed_splits)
    key = (augmented.PRIMARY, "logistic_tuned_20")
    assert len(predictions[key]) == len(test)
    assert not np.array_equal(scores[key]["stage1_score"], changed_scores[key]["stage1_score"])
    heldout_ids = set(test.observation_id)
    for split in splits["physical_site_loso"]:
        fit, valid = (set(split[key]) for key in ("fit_known_observation_ids",
                                                  "validation_observation_ids"))
        assert not fit & valid
        assert not heldout_ids & (fit | valid)
        assert not set(df.loc[df.observation_id.isin(fit), "station"]) & set(
            df.loc[df.observation_id.isin(valid), "station"],
        )
