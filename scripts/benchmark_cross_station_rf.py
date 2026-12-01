#!/usr/bin/env python3
"""Run focused RF representation, family-score, and imported-training comparisons."""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path, PureWindowsPath

import matplotlib
import numpy as np
import pandas as pd
from _dashboard_augmented_optimization import (
    ANOMALY,
    SEED,
    Config,
    append_imports,
    fit_config,
    labels,
    valid_cutoff,
)
from benchmark_dashboard_ablation import feature_families
from benchmark_dashboard_augmented import PRIMARY, partitions, read_augmented
from benchmark_dashboard_v2 import CLASSES, _logistic, site_groups, train_columns
from diagnose_dashboard_failure_recall import REFERENCE, check_split, feature_effects, summarize
from scipy.stats import kendalltau
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from rf_quality.provenance import sha256_file

PREFIX = "feature__"
LEVELS = frozenset(PREFIX + name for name in (
    "rms_native_mean", "peak_amplitude_native_mean", "power_db_native_mean",
    "noise_psd_db_native_per_hz_mean",
))
BANDWIDTH = PREFIX + "received_bandwidth_99_hz_mean"
BIN_WIDTH = PREFIX + "fft_bin_width_hz_mean"
REL_BANDWIDTH = PREFIX + "bandwidth_in_fft_bins"
LOG_UNIT = frozenset(PREFIX + name for name in (
    "longest_gap_seconds_worst", "longest_repeated_run_seconds_worst",
    "longest_zero_run_seconds_worst", "unreadable_samples_worst",
))
LOG_RELATIVE = frozenset(PREFIX + name for name in (
    "rms_native_mean", "peak_amplitude_native_mean", "repeat_pair_fraction_mean",
    "missing_fraction_worst", "zero_fraction_mean",
))
DETECTORS = ("raw", "log_robust", "log_bounded", "integrity", "levels")
ANOMALY_POLICIES = {
    "raw_valid_20": "Raw, calibrated",
    "log_robust_valid_20": "Log + robust",
    "log_bounded_valid_20": "Log + bounded",
    "integrity_valid_20": "Integrity only",
    "levels_valid_20": "Native level only",
    "stability_blend_valid_20": "Continuous blend",
}
IMPORTED_SENSITIVITY = "imported_training_sensitivity_unknown_site_frequency"
SUPERVISED_REFERENCE = "fixed_logistic_confirmed"
BUDGET = 20
ROBUST_BOUND = 6.0


def add_relative_bandwidth(frame):
    """Use the ratio of two existing summaries, with unresolved bins left missing."""
    if BANDWIDTH not in frame or BIN_WIDTH not in frame:
        return frame
    denominator = frame[BIN_WIDTH].where(frame[BIN_WIDTH] > 0)
    ratio = frame[BANDWIDTH].where(frame[BANDWIDTH] >= 0) / denominator
    return frame.assign(**{REL_BANDWIDTH: ratio.where(np.isfinite(ratio))})


def representation_columns(raw):
    families = feature_families()
    get = set(raw)
    shape = set().union(*families.values()) - LEVELS - set(families["frequency_bandwidth"])
    return {
        "raw": sorted(get), "log_robust": sorted(get), "log_bounded": sorted(get),
        "levels": sorted(get & LEVELS),
        "integrity": sorted((get & shape) | ({REL_BANDWIDTH} if {BANDWIDTH, BIN_WIDTH} <= get else set())),
    }


def fit_log_scales(frame):
    scales = {name: 1.0 for name in LOG_UNIT & set(frame)}
    for name in sorted(LOG_RELATIVE & set(frame)):
        positive = frame.loc[frame[name] > 0, name]
        if not positive.empty:
            scales[name] = float(positive.median())
    return scales


def transform_logs(frame, scales):
    transformed = frame.copy()
    for name, scale in scales.items():
        nonnegative = frame[name].where(frame[name] >= 0)
        transformed[name] = np.log1p(nonnegative / scale)
    return transformed


@dataclass
class Detector:
    model: object
    columns: list[str]
    center: float
    spread: float
    scales: dict | None = None
    imputer: SimpleImputer | None = None
    scaler: RobustScaler | None = None
    bounded: bool = False

    def raw_score(self, frame):
        selected = frame[self.columns]
        if self.scales is None:
            return -self.model.decision_function(selected.to_numpy(float))
        x = transform_logs(selected, self.scales).to_numpy(float)
        x = self.scaler.transform(self.imputer.transform(x))
        if self.bounded:
            x = np.clip(x, -ROBUST_BOUND, ROBUST_BOUND)
        return -self.model.decision_function(x)

    def score(self, frame):
        return (self.raw_score(frame) - self.center) / self.spread


def fit_detector(kind, train, columns):
    is_valid = train.label.ne("not-usable")
    if kind == "raw":
        # Preserve the reference's all-training column screen, even for the cutoff-only control.
        fit = fit_config(ANOMALY, Config(), train, columns, reference_screen=True)
        if fit is None:
            raise ValueError("No fittable reference columns")
        return Detector(fit.model, fit.columns, fit.center, fit.spread)
    # Representation parameters use the training feature matrix regardless of class.
    eligible = train_columns(train[columns], np.arange(len(train)))
    selected = train[eligible]
    scales = fit_log_scales(selected)
    x = transform_logs(selected, scales).to_numpy(float)
    imputer = SimpleImputer(strategy="median")
    scaler = RobustScaler()
    x = scaler.fit_transform(imputer.fit_transform(x))
    bounded = kind != "log_robust"
    if bounded:
        x = np.clip(x, -ROBUST_BOUND, ROBUST_BOUND)
    x = x[is_valid.to_numpy()]
    model = IsolationForest(n_estimators=160, contamination="auto", random_state=SEED, n_jobs=1)
    model.fit(x)
    lo, center, hi = np.quantile(-model.decision_function(x), [0.25, 0.5, 0.75])
    return Detector(model, eligible, float(center), float(max(hi - lo, 0.02)),
                    scales, imputer, scaler, bounded)


def valid_oof(train, columns):
    """Collect only valid inner held-out site scores, each from its own fit."""
    valid = train.loc[train.label.ne("not-usable")]
    scores = pd.DataFrame(index=valid.index, columns=DETECTORS, dtype=float)
    for site in sorted(set(valid.physical_site)):
        inner_fit = train.loc[train.physical_site.ne(site)]
        inner_test = valid.loc[valid.physical_site.eq(site)]
        for kind in DETECTORS:
            scores.loc[inner_test.index, kind] = fit_detector(kind, inner_fit, columns[kind]).score(inner_test)
    if not np.isfinite(scores).all().all():
        raise ValueError("Incomplete inner valid-site anomaly calibration")
    return scores.assign(physical_site=valid.physical_site)


def stability_weights(oof):
    """Penalize shifts in typical valid scores across inner held-out physical sites."""
    by_site = oof.groupby("physical_site")[["levels", "integrity"]].median()
    drift = ((by_site - by_site.median()) ** 2).mean() ** 0.5
    reliability = 1 / (1 + drift)
    return reliability / reliability.sum(), drift


def combine(scores, weights):
    return scores[["levels", "integrity"]].dot(weights)


def midrank(scores, validation):
    """Fraction of calibration scores below an observation, with half credit for ties."""
    sorted_scores = np.sort(validation)
    lower = np.searchsorted(sorted_scores, scores, side="left")
    upper = np.searchsorted(sorted_scores, scores, side="right")
    return (lower + upper) / (2 * len(sorted_scores))


def scored_rows(test, scenario, policy, score, threshold, partial, percentile):
    return pd.DataFrame({
        "scenario": scenario, "policy": policy, "heldout_site": test.physical_site.to_numpy(),
        "observation_id": test.observation_id.to_numpy(), "true_label": test.label.to_numpy(),
        "score": score, "threshold": threshold, "valid_percentile": percentile,
        "predicted_label": np.asarray(CLASSES)[np.where(score >= threshold, 2, partial)],
    })


def measure_inference(models, test, weights, repeats):
    def blend():
        scores = pd.DataFrame({name: models[name].score(test) for name in weights.index})
        return combine(scores, weights)

    scorers = {
        REFERENCE: lambda: models["raw"].raw_score(test),
        "log_robust_valid_20": lambda: models["log_robust"].score(test),
        "stability_blend_valid_20": blend,
    }
    rows = []
    for policy, score in scorers.items():
        score()
        elapsed = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            score()
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
        p50, p95 = np.quantile(elapsed, [0.50, 0.95])
        rows.append({"heldout_site": test.physical_site.iloc[0], "policy": policy,
                     "batch_n": len(test), "repeats": repeats, "p50_ms": p50, "p95_ms": p95})
    return rows


def anomaly_fold(train, test, columns, partial, *, timing_repeats=0):
    oof = valid_oof(train, columns)
    weights, drift = stability_weights(oof)
    models = {name: fit_detector(name, train, columns[name]) for name in DETECTORS}
    outer = pd.DataFrame({name: fit.score(test) for name, fit in models.items()}, index=test.index)
    outer["blend"] = combine(outer, weights)
    oof["blend"] = combine(oof, weights)
    rows = [scored_rows(test, PRIMARY, REFERENCE, models["raw"].raw_score(test), 0.0, partial,
                        midrank(outer["raw"], oof["raw"]))]
    settings = []
    for name, policy in zip((*DETECTORS, "blend"), ANOMALY_POLICIES, strict=True):
        cutoff = valid_cutoff(oof[name].to_numpy(), BUDGET)
        rows.append(scored_rows(test, PRIMARY, policy, outer[name], cutoff, partial,
                                midrank(outer[name], oof[name])))
        settings.append({
            "heldout_site": test.physical_site.iloc[0], "policy": policy, "threshold": cutoff,
            "inner_valid": len(oof), "inner_false_rejections": int(oof[name].ge(cutoff).sum()),
            "columns": models[name].columns if name in models else None,
        })
    info = {
        "heldout_site": test.physical_site.iloc[0],
        **{f"{name}_weight": weight for name, weight in weights.items()},
        **{f"{name}_site_drift": value for name, value in drift.items()},
    }
    timings = measure_inference(models, test, weights, timing_repeats) if timing_repeats else []
    return rows, settings, info, timings


def supervised_fold(parts, train, test, columns, partial, include_exploratory):
    fits = [(PRIMARY, SUPERVISED_REFERENCE, train)]
    if include_exploratory:
        expanded = append_imports(parts, train, test)
        known = expanded.label_source.eq("human")
        failed = expanded.label.eq("not-usable")
        fits += [
            (IMPORTED_SENSITIVITY, "fixed_logistic_imported_valid", expanded.loc[known | ~failed]),
            (IMPORTED_SENSITIVITY, "fixed_logistic_imported_failures", expanded.loc[known | failed]),
            (IMPORTED_SENSITIVITY, "fixed_logistic_all_imports", expanded),
        ]
    rows, counts, effects = [], [], []
    for scenario, policy, fit_rows in fits:
        fit = fit_config("logistic", Config(), fit_rows, columns)
        if fit is None:
            raise ValueError("No fittable supervised columns")
        score = fit.score(test)
        fit_valid = train.loc[train.label.ne("not-usable")]
        rows.append(scored_rows(test, scenario, policy, score, 0.5, partial,
                                midrank(score, fit.score(fit_valid))))
        tag = {"scenario": scenario, "policy": policy, "heldout_site": test.physical_site.iloc[0]}
        added = fit_rows.loc[fit_rows.label_source.eq("human-folder")]
        counts.append(tag | {"added_failures": int(added.label.eq("not-usable").sum()),
                             "added_valid": int(added.label.ne("not-usable").sum())})
        effects.extend(tag | row for row in feature_effects("logistic", fit, fit_rows, test))
    return rows, counts, effects


def rankings(test):
    rows = []
    for site, fold in test.groupby("heldout_site", sort=False):
        refs = {
            "anomaly": fold.loc[fold.policy.eq(REFERENCE)].set_index("observation_id").score,
            "logistic": fold.loc[fold.policy.eq(SUPERVISED_REFERENCE)].set_index("observation_id").score,
        }
        for (scenario, policy), group in fold.groupby(["scenario", "policy"], sort=False):
            family = "logistic" if policy.startswith("fixed_logistic") else "anomaly"
            group = group.set_index("observation_id")
            ref = refs[family].reindex(group.index)
            same_order = group.score.rank(method="average").equals(ref.rank(method="average"))
            failed = group.true_label.eq("not-usable")
            n_failures = int(failed.sum())
            rows.append({
                "scenario": scenario, "policy": policy, "heldout_site": site, "failures": n_failures,
                "same_order_as_family_reference": same_order,
                "kendall_tau_vs_family_reference": kendalltau(group.score, ref).statistic,
                "within_site_failure_roc_auc": roc_auc_score(failed, group.score)
                if 0 < n_failures < len(group) else None,
                "median_failure_score": group.loc[failed, "score"].median() if n_failures else None,
                "median_failure_valid_percentile": group.loc[failed, "valid_percentile"].median()
                if n_failures else None,
            })
    return pd.DataFrame(rows)


def provenance_audit(known, imported, data_root):
    def present(field):
        values = imported.get(field, pd.Series(index=imported.index, dtype="string"))
        return values.astype("string").str.strip().fillna("").ne("")

    paths = imported.get("import_source_path", pd.Series(index=imported.index, dtype="string"))
    paths = paths.loc[present("import_source_path")].tolist()
    basenames = [PureWindowsPath(value).name for value in paths]
    local = list((data_root / "raw").rglob("*")) + list((data_root / "extracted").rglob("*"))
    local_names = {entry.name for entry in local}
    lo = set(known.import_source_sha256.dropna())
    ro = set(imported.import_source_sha256.dropna())
    return {
        "imported_rows": len(imported),
        "nonblank_fields": {field: int(present(field).sum()) for field in (
            "station", "station_pk", "frequency", "reviewer", "reviewed_at", "start", "end",
            "import_source_path", "import_source_sha256",
        )},
        "distinct_declared_import_hashes": len(ro),
        "confirmed_records_with_source_hash": int(known.import_source_sha256.notna().sum()),
        "shared_declared_source_hashes": len(lo & ro),
        "shared_feature_fingerprints": len(set(known.feature_sha256) & set(imported.feature_sha256)),
        "shared_observation_ids": len(set(known.observation_id) & set(imported.observation_id)),
        "channel_style_path_basenames": sum(bool(re.fullmatch(r"ch\d+(?:-\d+)?", name, re.I))
                                            for name in basenames),
        "path_mhz_tokens": sum(bool(re.search(r"\b\d+(?:\.\d+)?\s*mhz\b", value, re.I))
                               for value in paths),
        "path_psws_station_tokens": sum(bool(re.search(r"(?<!\w)S\d{6}(?!\w)", value, re.I))
                                        for value in paths),
        "reachable_declared_absolute_paths": sum(Path(value).is_absolute() and Path(value).exists()
                                                 for value in paths),
        "matching_basenames_in_local_raw_or_extracted": len(set(basenames) & local_names),
        "distinct_error_type_entries": int(imported.get("error_types", pd.Series(dtype=str)).nunique()),
        "distinct_free_text_notes": int(imported.get("notes", pd.Series(dtype=str)).nunique()),
    }


def source_groups(known, imported):
    valid = known.label.ne("not-usable")
    groups = {"Confirmed valid": known.loc[valid]}
    for site, frame in known.loc[~valid].groupby("physical_site", sort=True):
        groups[f"{site.split()[0]} failures"] = frame
    imported_valid = imported.label.ne("not-usable")
    groups.update({"Imported valid": imported.loc[imported_valid],
                   "Imported failures": imported.loc[~imported_valid]})
    return groups


def source_summary(known, imported, columns):
    groups = source_groups(known, imported)
    groups.update({
        f"{source} / {label}": rows for source, frame in (("Confirmed", known), ("Imported", imported))
        for label, rows in frame.groupby("label")
    })
    return pd.DataFrame([
        {"group": name, "n": len(group), "feature": field, "observed": int(group[field].count()),
         "rows_with_missing_compact": int(group[columns].isna().any(axis=1).sum()),
         "min": group[field].min(), "median": group[field].median(), "max": group[field].max()}
        for name, group in groups.items() for field in columns
    ])


def verify_reference(predictions, history):
    keys = ["heldout_site", "observation_id"]
    for new, old in ((REFERENCE, REFERENCE), (SUPERVISED_REFERENCE, "two_stage_logistic")):
        actual = predictions.loc[predictions.policy.eq(new)].set_index(keys).sort_index()
        saved = history.loc[history.scenario.eq(PRIMARY) & history.policy.eq(old)].set_index(keys).sort_index()
        if actual.index.tolist() != saved.index.tolist():
            raise ValueError(f"Holdout rows differ from the saved reference for {old}")
        for field in ("predicted_label", "true_label"):
            np.testing.assert_array_equal(actual[field].to_numpy(), saved[field].to_numpy())
        if new == REFERENCE:
            np.testing.assert_allclose(actual.score, saved.stage1_score, rtol=0, atol=1e-12)


def anomaly_figure(out, metrics, sites, ranks):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    keys = [REFERENCE, *ANOMALY_POLICIES]
    names = ["Original Isolation Forest", *ANOMALY_POLICIES.values()]
    summary = metrics.set_index("policy").reindex(keys)
    stations = sites.loc[sites.heldout_site.str.startswith("WI6P")].set_index("policy").reindex(keys)
    wi6p = stations.false_rejections.fillna(0)
    y = np.arange(len(keys))
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.3, 4.2), layout="constrained", sharey=True,
    )
    left.barh(y, summary.true_rejections, color="#24796e")
    left.bar_label(left.containers[0], padding=4, fmt="%d")
    maximum = (summary.true_rejections + summary.missed_failures).max()
    left.set(xlim=(0, maximum + 1.5), xlabel="Failures detected")
    left.set_yticks(y, names)
    left.invert_yaxis()
    right.barh(y, wi6p, color="#795f92", label="WI6P")
    right.barh(y, summary.false_rejections - wi6p, left=wi6p, color="#98aeb9", label="Other sites")
    right.set(xlabel="Valid recordings rejected", xlim=(0, summary.false_rejections.max() + 2))
    right.legend(frameon=False)
    for ax in (left, right):
        ax.grid(axis="x", alpha=.19)
        ax.set_axisbelow(True)
    fig.savefig(out / "anomaly_operating_points.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.2), layout="constrained", sharey=True)
    for ax, prefix, column, xlabel in (
        (axes[0], "KD1LE", "median_failure_valid_percentile", "Median failure rank vs inner valid"),
        (axes[1], "N5BRG", "within_site_failure_roc_auc", "Within-site failure ROC AUC"),
    ):
        row = ranks.loc[ranks.heldout_site.str.startswith(prefix)].set_index("policy").reindex(keys)
        ax.barh(y, row[column], color="#326f80")
        ax.set(xlim=(0, 1.08), title=prefix, xlabel=xlabel)
        ax.bar_label(ax.containers[0], padding=3, fmt="%.2f")
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    fig.savefig(out / "anomaly_failure_rankings.png", dpi=160)
    plt.close(fig)


def import_figure(out, groups, test):
    from matplotlib import pyplot as plt

    panels = [
        (PREFIX + "rms_native_mean", "Native RMS", True),
        (PREFIX + "longest_zero_run_seconds_worst", "Longest zero run (s)", True),
        (PREFIX + "spectral_flatness_mean", "Spectral flatness", False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.4), layout="constrained")
    for ax, (field, title, log) in zip(axes.flat[:3], panels, strict=True):
        for index, (label, group) in enumerate(groups.items()):
            x = group[field].dropna().to_numpy()
            if len(x):
                color = "#815b99" if label.startswith("Imported") else "#287873"
                lo, med, hi = np.quantile(x, [0, .5, 1])
                ax.hlines(index, lo, hi, color=color)
                ax.scatter(med, index, color=color, s=23)
                ax.text(1.025, index, str(len(x)), transform=ax.get_yaxis_transform(),
                        fontsize=8, va="center", color=color)
        if log:
            ax.set_xscale("symlog", linthresh=0.001 if "rms" in field else 0.1)
        ax.set(title=title)
        ax.set_yticks(range(len(groups)), list(groups), fontsize=8)
        ax.invert_yaxis()
    ax = axes[1, 1]
    failures = test.loc[test.policy.str.startswith("fixed_logistic") & test.true_label.eq("not-usable")]
    for prefix, color in (("KD1LE", "#287873"), ("N5BRG", "#b4552a")):
        sub = failures.loc[failures.heldout_site.str.startswith(prefix)]
        values = sub.groupby("policy").score.median().reindex([
            SUPERVISED_REFERENCE, "fixed_logistic_imported_valid",
            "fixed_logistic_imported_failures", "fixed_logistic_all_imports",
        ])
        ax.plot(range(4), values, label=prefix, color=color, marker="o")
    ax.axhline(0.5, linestyle="--", color="#555555", linewidth=1)
    ax.set_xticks(range(4), ["Confirmed", "+ Valid imports", "+ Failure imports", "+ All imports"], rotation=20)
    ax.set(title="Exploratory training-source sensitivity", ylabel="Median failure probability", ylim=(-.05, 1.06))
    ax.legend(frameon=False)
    fig.savefig(out / "imported_feature_and_score_shift.png", dpi=160)
    plt.close(fig)


def run(csv, prior, out, include_exploratory, timing_repeats=0):
    if timing_repeats < 0:
        raise ValueError("Timing repeats must be nonnegative")
    if out.exists() or out.resolve().is_relative_to(prior.resolve()):
        raise ValueError("Choose a new output directory outside the prior study")
    frame, available, digest = read_augmented(csv)
    history_manifest = json.loads((prior / "study_manifest.json").read_text())
    if history_manifest["audit"]["csv_sha256"] != digest or history_manifest["seed"] != SEED:
        raise ValueError("CSV checksum or seed differs from the saved study")
    parts = partitions(frame)
    known = parts["known"]
    known = add_relative_bandwidth(known.assign(physical_site=site_groups(known)))
    columns = representation_columns(available)
    folds = {row["heldout_site"]: row for row in json.loads((prior / "splits.json").read_text())}
    if set(folds) != set(known.physical_site):
        raise ValueError("Saved physical sites differ from the replay")
    predictions, calibration, blend_weights, counts, effects = [], [], [], [], []
    timings = []
    for site, fold in sorted(folds.items()):
        is_test = known.physical_site.eq(site)
        train, test = known.loc[~is_test], known.loc[is_test]
        check_split(train, test, fold)
        print(f"Holding out {site}", flush=True)
        cols = train_columns(train[available], np.arange(len(train)))
        y = labels(train)
        stage2 = _logistic(train.loc[y < 2, cols].to_numpy(float), y[y < 2], SEED)
        partial = (stage2.predict_proba(test[cols].to_numpy(float))[:, 1] >= 0.5).astype(int)
        scored, settings, weights, elapsed = anomaly_fold(train, test, columns, partial, timing_repeats=timing_repeats)
        timings.extend(elapsed)
        predictions.extend(scored)
        calibration.extend(settings)
        blend_weights.append(weights)
        scored, added, shifts = supervised_fold(parts, train, test, available, partial, include_exploratory)
        predictions.extend(scored)
        counts.extend(added)
        effects.extend(shifts)
    test = pd.concat(predictions, ignore_index=True)
    history = pd.read_csv(prior / "predictions.csv", dtype={"observation_id": "string"},
                          float_precision="round_trip")
    verify_reference(test, history)
    metrics, sites, confusions = summarize(test)
    ranks = rankings(test)
    out.mkdir(parents=True)
    tables = {
        "predictions": test, "calibration": pd.DataFrame(calibration), "blend_weights": pd.DataFrame(blend_weights),
        "model_metrics": metrics, "per_site_metrics": sites, "rankings_by_site": ranks,
        "training_source_counts": pd.DataFrame(counts), "logistic_feature_effects": pd.DataFrame(effects),
    }
    if include_exploratory:
        tables["source_feature_distributions"] = source_summary(known, parts["imported"], available)
    if timings:
        tables["inference_runtime"] = pd.DataFrame(timings)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    manifest = {
        "csv_sha256": digest, "seed": SEED, "class_order": CLASSES, "budget_percent": BUDGET,
        "robust_bound_iqr": ROBUST_BOUND, "columns": columns,
        "source_sha256": sha256_file(Path(__file__)),
        "prior_sha256": {name: sha256_file(prior / name) for name in
                         ("study_manifest.json", "splits.json", "predictions.csv")},
        "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "xgboost")},
        "references_reproduced": True,
        "exploratory_imported_training": include_exploratory,
        "anomaly_rank_reference": "Training-only, pooled valid inner site holdouts",
        "logistic_rank_reference": "Confirmed valid outer training rows scored in-fit",
    }
    records = {"manifest": manifest, "confusion_matrices": confusions}
    if include_exploratory:
        records["import_provenance"] = provenance_audit(
            known, parts["imported"], Path(__file__).resolve().parents[1] / "data",
        )
    for name, result in records.items():
        (out / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    anomaly_figure(out, metrics, sites, ranks)
    if include_exploratory:
        import_figure(out, source_groups(known, parts["imported"]), test)
    print(metrics[["policy", "true_rejections", "false_rejections", "macro_f1"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--prior-study", type=Path, required=True, help="Saved augmented study for reference parity")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-exploratory", action="store_true",
                        help="Run imported-training sensitivity and audit its local source metadata")
    parser.add_argument("--timing-repeats", type=int, default=0,
                        help="Warm stage-one scoring repeats per policy and site batch (default: disabled)")
    args = parser.parse_args()
    try:
        run(args.csv, args.prior_study, args.out, args.include_exploratory, args.timing_repeats)
    except (OSError, ValueError, KeyError, AssertionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
