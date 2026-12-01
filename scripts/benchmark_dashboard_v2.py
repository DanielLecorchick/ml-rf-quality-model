#!/usr/bin/env python3
"""Exploratory three-level RF observation quality evaluation (PSWS dashboard v2).

This script deliberately does not modify the original v1 binary benchmark.
Partially usable means the observation remains usable WITH degradation, not a failure.
All models use fixed, declared hyperparameters and classification rules; leave-one-site-
out testing is the evaluation, not a place to tune models. With two poor sites in the
current dataset, a three-way site-disjoint train/validation/test is impossible.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from rf_quality.dashboard_features import COMPACT_FEATURES, RF_FEATURES

CLASSES = ("usable", "partially-usable", "not-usable")
LABEL_TO_INT = {name: i for i, name in enumerate(CLASSES)}
MODELS = (
    "majority",
    "multiclass_logistic",
    "multiclass_xgboost",
    "two_stage_logistic",
    "two_stage_xgboost",
    "two_stage_isolation_forest",
)
# The input export provides no source-independent low-amplitude defect threshold.
# These columns are descriptive evidence ONLY; no hand-labeled shortcut to the target.
SIGNAL_DIAGNOSTICS = (
    "feature__rms_native_mean", "feature__peak_amplitude_native_mean",
    "feature__crest_factor_db_mean", "feature__zero_fraction_mean",
    "feature__longest_zero_run_seconds_worst", "feature__noise_psd_db_native_per_hz_mean",
    "feature__spectral_flatness_mean", "feature__spectral_entropy_mean",
)


def read_v2(raw: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Validate the source labels before any modeling or optional site grouping."""
    header = next(csv.reader(io.StringIO(raw.decode("utf-8-sig"))), [])
    if len(header) != len(set(header)):
        raise ValueError("Duplicate CSV column names")
    df = pd.read_csv(io.BytesIO(raw), dtype={"observation_id": "string", "station_pk": "string"})
    required = {"observation_id", "station", "label", "start", "target_usable"}
    if missing := required.difference(df.columns):
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("No observations")
    for field in ("observation_id", "station", "label"):
        df[field] = df[field].astype("string").str.strip()
        if df[field].isna().any() or df[field].eq("").any():
            raise ValueError(f"Missing {field}")
    if df.observation_id.duplicated().any():
        raise ValueError("Duplicate observation_id")
    if not df.label.isin(CLASSES).all():
        raise ValueError(f"Unexpected labels; expected {CLASSES}")
    targets = pd.to_numeric(df.target_usable, errors="raise")
    expected = df.label.map({"usable": 1.0, "not-usable": 0.0})
    invalid = ((df.label != "partially-usable") & (targets != expected)) | (
        (df.label == "partially-usable") & targets.notna()
    )
    if invalid.any():
        raise ValueError("target_usable must be 1 usable, 0 not-usable, blank partially-usable")
    df["start"] = pd.to_datetime(df.start, utc=True, format="mixed", errors="raise")
    if df.start.isna().any():
        raise ValueError("Missing start time")
    if "end" in df:
        df["end"] = pd.to_datetime(df.end, utc=True, format="mixed", errors="raise")
        if df.end.isna().any() or (df.end <= df.start).any():
            raise ValueError("Observation end must follow start")
    if "feature_version" in df and df.feature_version.dropna().nunique() > 1:
        raise ValueError("Mixed feature versions cannot be fitted together")
    features = [col for col in df if col in COMPACT_FEATURES and col in RF_FEATURES]
    if not features:
        raise ValueError("No recognized compact RF features")
    for col in features:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    if np.isinf(df[features].to_numpy()).any():
        raise ValueError("Infinite feature values")
    # No station/frequency/reviewer/label metadata can enter the feature matrix.
    return df, features


def site_groups(df: pd.DataFrame, aliases: dict[str, str] | None = None) -> np.ndarray:
    aliases = aliases or {}
    result = []
    for station in df.station:
        key = str(station).casefold()
        canonical = "KD1LE (co-located nodes)" if key.startswith("kd1le") else str(station)
        result.append(aliases.get(key, canonical))
    groups = np.array(result, dtype=str)
    if "station_pk" in df:
        mapping = pd.DataFrame({"pk": df.station_pk, "group": groups}).dropna(subset=["pk"])
        if mapping.groupby("pk").group.nunique().gt(1).any():
            raise ValueError("A station_pk maps to multiple physical sites")
    return groups


def train_columns(X: pd.DataFrame, train_idx: np.ndarray) -> list[str]:
    selected = [c for c in X.columns if X.iloc[train_idx][c].nunique(dropna=True) > 1]
    if not selected:
        raise ValueError("No varying features in training partition")
    return selected


def _logistic(X: np.ndarray, y: np.ndarray, seed: int):
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(class_weight="balanced", C=0.1, max_iter=500, random_state=seed),
    )
    return model.fit(X, y)


def _xgboost(X: np.ndarray, y: np.ndarray, seed: int):
    classes = sorted(np.unique(y).tolist())
    if classes != list(range(len(classes))):
        raise ValueError("XGBoost training class IDs must start at zero and be contiguous")
    counts = np.bincount(y)
    weights = len(y) / (len(classes) * counts[y])
    common = dict(
        n_estimators=120, max_depth=2, learning_rate=0.05, subsample=0.85,
        colsample_bytree=0.9, n_jobs=1, reg_lambda=5, random_state=seed,
    )
    if len(classes) == 2:
        model = XGBClassifier(**common, objective="binary:logistic", eval_metric="logloss")
    else:
        # Fixed-round fits have no eval set. XGBoost 3.4.1 can initialize CUDA for
        # mlogloss even on CPU, so leave the unused metric disabled.
        model = XGBClassifier(**common, objective="multi:softprob", num_class=len(classes),
                              disable_default_eval_metric=True)
    return model.fit(X, y, sample_weight=weights)


def _iforest(X: np.ndarray, y: np.ndarray, seed: int):
    valid = X[y == 0]
    if len(valid) < 3:
        raise ValueError("Too few usable/partially-usable training observations")
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        IsolationForest(n_estimators=160, contamination="auto", random_state=seed, n_jobs=1),
    )
    return model.fit(valid)


def _fit(binary_model: str, X: np.ndarray, y: np.ndarray, seed: int):
    if binary_model == "logistic":
        return _logistic(X, y, seed)
    if binary_model == "xgboost":
        return _xgboost(X, y, seed)
    if binary_model == "isolation_forest":
        return _iforest(X, y, seed)
    raise ValueError(binary_model)


def predict_policy(policy: str, Xtr: np.ndarray, ytr: np.ndarray,
                   Xte: np.ndarray, seed: int) -> np.ndarray:
    """Fixed-policy predictions; class order: usable, partial, not usable.

    Stage 1: valid (usable OR partial, class=0) vs failed (class=1).
    Stage 2: among *true valid training examples only*, usable=0 vs partial=1.
    A partial observation is never used as an invalid training example.
    """
    if policy == "majority":
        return np.repeat(int(np.bincount(ytr, minlength=3).argmax()), len(Xte))
    if policy.startswith("multiclass_"):
        kind = policy.removeprefix("multiclass_")
        model = _fit(kind, Xtr, ytr, seed)
        return model.predict(Xte).astype(int)
    if not policy.startswith("two_stage_"):
        raise ValueError(policy)
    stage_kind = policy.removeprefix("two_stage_")
    # Flag invalid only when supported by first-stage signal-integrity model.
    invalid_target = (ytr == 2).astype(int)
    if set(invalid_target) != {0, 1}:
        raise ValueError("Need both signal-valid and not-usable examples in stage 1 training")
    bad_model = _fit(stage_kind, Xtr, invalid_target, seed)
    if stage_kind == "isolation_forest":
        invalid_prediction = (-bad_model.decision_function(Xte) >= 0.0).astype(int)
    else:
        invalid_prediction = (bad_model.predict_proba(Xte)[:, 1] >= 0.5).astype(int)
    valid_train = ytr < 2
    partial_target = (ytr[valid_train] == 1).astype(int)
    if set(partial_target) != {0, 1}:
        raise ValueError("Need both usable and partially-usable examples in stage 2 training")
    # Use the v1 logistic regularization to avoid a new tuning search on the held-out sites.
    partial_model = _logistic(Xtr[valid_train], partial_target, seed)
    partial_prediction = (partial_model.predict_proba(Xte)[:, 1] >= 0.5).astype(int)
    return np.where(invalid_prediction == 1, 2, partial_prediction)


def evaluate(y: np.ndarray, predicted: np.ndarray) -> dict:
    cm = confusion_matrix(y, predicted, labels=[0, 1, 2])
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=[0, 1, 2], zero_division=0
    )
    valid = y < 2
    return {
        "n": int(len(y)), "accuracy": float(accuracy_score(y, predicted)),
        "macro_f1": float(np.mean(f1)),
        "balanced_accuracy": float(np.mean(recall)),
        "usable_f1": float(f1[0]), "partially_usable_f1": float(f1[1]),
        "not_usable_f1": float(f1[2]),
        "usable_recall": float(recall[0]), "partially_usable_recall": float(recall[1]),
        "not_usable_recall": float(recall[2]),
        "not_usable_precision": float(precision[2]),
        "false_rejection_rate_valid": float(np.mean(predicted[valid] == 2)) if valid.any() else None,
        "support": support.astype(int).tolist(), "confusion_matrix": cm.tolist(),
    }


def run_loso(df: pd.DataFrame, features: list[str], groups: np.ndarray,
             *, seed: int = 42) -> tuple[list[dict], list[dict], list[dict]]:
    y = df.label.map(LABEL_TO_INT).to_numpy(dtype=int)
    X = df[features]
    if len(set(groups)) < 3:
        raise ValueError("Require >=3 distinct physical-site groups")
    preds_by_model = {name: np.full(len(df), -1, dtype=int) for name in MODELS}
    row_predictions, splits = [], []
    for site in sorted(set(groups)):
        test = np.flatnonzero(groups == site)
        train = np.flatnonzero(groups != site)
        if set(y[train]) != {0, 1, 2}:
            raise ValueError(f"Cannot leave out {site}: training would lack a quality class")
        selected = train_columns(X, train)
        Xtr = X.iloc[train][selected].to_numpy(dtype=float)
        Xte = X.iloc[test][selected].to_numpy(dtype=float)
        splits.append({
            "held_out_site": site, "train_observation_ids": df.observation_id.iloc[train].tolist(),
            "test_observation_ids": df.observation_id.iloc[test].tolist(),
            "train_class_counts": np.bincount(y[train], minlength=3).tolist(),
            "test_class_counts": np.bincount(y[test], minlength=3).tolist(),
            "train_selected_features": selected,
        })
        for model in MODELS:
            pred = predict_policy(model, Xtr, y[train], Xte, seed)
            preds_by_model[model][test] = pred
            for idx, p in zip(test, pred, strict=True):
                row_predictions.append({
                    "model": model, "observation_id": str(df.observation_id.iloc[idx]),
                    "physical_site": site, "station": str(df.station.iloc[idx]),
                    "true_label": CLASSES[y[idx]], "predicted_label": CLASSES[p],
                    "is_false_rejection": bool(y[idx] < 2 and p == 2),
                    "is_missed_failure": bool(y[idx] == 2 and p != 2),
                })
    results = []
    for model, pred in preds_by_model.items():
        if (pred < 0).any():
            raise AssertionError("Unscored observations")
        results.append({"model": model, "protocol": "fixed-policy-leave-one-physical-site-out",
                        **evaluate(y, pred)})
    return results, row_predictions, splits


def run_amplitude_audit(df: pd.DataFrame) -> list[dict]:
    rows = []
    for feature in SIGNAL_DIAGNOSTICS:
        if feature not in df:
            continue
        for label in CLASSES:
            series = df.loc[df.label == label, feature].dropna()
            rows.append({
                "feature": feature, "label": label, "available": int(len(series)),
                "missing": int((df.label == label).sum() - len(series)),
                "median": float(series.median()) if len(series) else None,
                "min": float(series.min()) if len(series) else None,
                "max": float(series.max()) if len(series) else None,
            })
    return rows


def plot_confusions(out: Path, results: list[dict]) -> None:
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    for result in results:
        cm = np.array(result["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(5.5, 4.7), layout="constrained")
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3), ["Usable", "Partial", "Not usable"], rotation=20)
        ax.set_yticks(range(3), ["Usable", "Partial", "Not usable"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(result["model"].replace("_", " ").title())
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
        fig.colorbar(im, ax=ax, label="Observations")
        fig.savefig(out / f"confusion_{result['model']}.png", dpi=150)
        plt.close(fig)


def reconcile_v1(original: Path, v2: pd.DataFrame, out: Path) -> dict:
    """Audit changed labels separately; never assume the v2 rows are only additions."""
    older = pd.read_csv(original, dtype={"observation_id": "string"})
    if not {"observation_id", "label"}.issubset(older.columns):
        raise ValueError("v1 export must include observation_id and label")
    if older.observation_id.duplicated().any():
        raise ValueError("Duplicate v1 observation IDs")
    old = older.set_index("observation_id")["label"].astype(str)
    new = v2.set_index("observation_id")["label"].astype(str)
    shared = old.index.intersection(new.index)
    changed = pd.DataFrame({
        "observation_id": shared,
        "v1_label": old.loc[shared].to_numpy(),
        "v2_label": new.loc[shared].to_numpy(),
    })
    changed = changed.loc[changed.v1_label != changed.v2_label]
    changed.to_csv(out / "v1_to_v2_changed_labels.csv", index=False)
    return {
        "shared": int(len(shared)), "added": int(len(new.index.difference(old.index))),
        "removed": int(len(old.index.difference(new.index))),
        "relabeled_shared": int(len(changed)),
        "v1_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
    }


def report_text(profile: dict, rows: list[dict]) -> str:
    text = [
        "# PSWS dashboard v2: three-level RF usability (exploratory)", "",
        "The labels are **usable**, **partially usable** (interference/degradation but still",
        "usable with warning), and **not usable** (failed usability). The partially usable",
        "class is *never* collapsed into not usable. This is a different prediction task",
        "from the original v1 63-observation binary benchmark.", "",
        f"- CSV SHA-256: `{profile['csv_sha256']}`",
        f"- Observations: {profile['observations']}; physical-site groups: {profile['sites']}",
        f"- Counts: {profile['label_counts']}",
        f"- Not-usable sites: {profile['not_usable_sites']}",
        f"- V1 reconciliation (if requested): {profile.get('v1_reconciliation', 'not run')}", "",
        "## Out-of-site evaluation", "",
        "| Model | Macro F1 | Balanced accuracy | Partial F1 | Not-usable recall | False rejection of valid |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        text.append(
            f"| {r['model']} | {r['macro_f1']:.3f} | {r['balanced_accuracy']:.3f} "
            f"| {r['partially_usable_f1']:.3f} | {r['not_usable_recall']:.3f} "
            f"| {r['false_rejection_rate_valid']:.3f} |"
        )
    text += [
        "", "## Design and caveats", "",
        f"All {profile['observations']} observations participate in every evaluated policy. Each physical site is held",
        "out once; models fit on other sites. Parameters and decision rules are prespecified,",
        "not selected using held-out test observations. In the two-stage models, the first",
        "model learns **not usable** versus **valid** (usable + partially usable); the second",
        "learns partial versus usable on valid training observations only. The Isolation",
        "Forest rejection model is fitted on both usable and partially usable examples.", "",
        f"Not-usable examples come from {len(profile['not_usable_sites'])} physical site groups.",
        "Interpret these results in light of that coverage and the changed label task relative to v1.",
        "Missing measurements and low amplitude require context from the underlying recording.", "",
        "The amplitude/flatness summary is descriptive; no threshold was derived from test",
        "labels. Review source metadata and RF trace evidence before using it operationally.", "",
        "## Files", "",
        "`model_metrics.csv`, `predictions.csv`, `splits.json`, `dataset_profile.json`,",
        "`amplitude_flatness_summary.csv`, `per_site_diagnostics.csv`,",
        "and model-specific confusion matrix PNGs.", "",
    ]
    return "\n".join(text)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--site-map", type=Path, help="Optional station-to-physical-site mapping JSON")
    parser.add_argument("--v1", type=Path, help="Optional original v1 CSV for label change audit")
    args = parser.parse_args(argv)
    raw = args.csv.read_bytes()
    df, features = read_v2(raw)
    aliases = None
    map_sha256 = None
    if args.site_map:
        mapping = json.loads(args.site_map.read_text())
        if not isinstance(mapping, dict) or any(
            not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
            for k, v in mapping.items()
        ):
            parser.error("--site-map must be a mapping of nonblank station names to site IDs")
        aliases = {k.strip().casefold(): v.strip() for k, v in mapping.items()}
        if len(aliases) != len(mapping):
            parser.error("Duplicate case-insensitive station name in --site-map")
        map_sha256 = hashlib.sha256(args.site_map.read_bytes()).hexdigest()
    groups = site_groups(df, aliases)
    results, predictions, splits = run_loso(df, features, groups)
    profile = {
        "csv_sha256": hashlib.sha256(raw).hexdigest(),
        "site_map_sha256": map_sha256,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "package_versions": {name: version(name) for name in (
            "numpy", "pandas", "scikit-learn", "xgboost", "matplotlib")},
        "observations": len(df),
        "sites": len(set(groups)), "label_counts": df.label.value_counts().to_dict(),
        "not_usable_sites": sorted(set(groups[df.label == "not-usable"])),
        "missing_compact_feature_cells": int(df[features].isna().sum().sum()),
        "compact_features": features, "label_definition": {
            "usable": "valid observation", "partially-usable": "valid with quality warning",
            "not-usable": "failed / cannot be used",
        },
        "split_protocol": "leave one physical site out; fixed parameters, no validation tuning",
        "warning": "exploratory site generalization; see not_usable_sites for failure coverage",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if args.v1:
        profile["v1_reconciliation"] = reconcile_v1(args.v1, df, args.out)
    flat = run_amplitude_audit(df)
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("support", "confusion_matrix")}
                  for r in results]).to_csv(args.out / "model_metrics.csv", index=False)
    prediction_df = pd.DataFrame(predictions)
    prediction_df.to_csv(args.out / "predictions.csv", index=False)
    site_rows = []
    for (model, site), group in prediction_df.groupby(["model", "physical_site"], sort=True):
        site_rows.append({
            "model": model, "physical_site": site, "observations": len(group),
            "actual_usable": int((group.true_label == "usable").sum()),
            "actual_partial": int((group.true_label == "partially-usable").sum()),
            "actual_not_usable": int((group.true_label == "not-usable").sum()),
            "false_rejected_valid": int(group.is_false_rejection.sum()),
            "missed_not_usable": int(group.is_missed_failure.sum()),
            "correct_partial": int(((group.true_label == "partially-usable") &
                                   (group.predicted_label == "partially-usable")).sum()),
        })
    pd.DataFrame(site_rows).to_csv(args.out / "per_site_diagnostics.csv", index=False)
    pd.DataFrame(flat).to_csv(args.out / "amplitude_flatness_summary.csv", index=False)
    for fname, obj in (("splits.json", splits), ("dataset_profile.json", profile),
                       ("confusion_matrices.json", {r["model"]: r["confusion_matrix"] for r in results})):
        (args.out / fname).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    (args.out / "report.md").write_text(report_text(profile, results))
    plot_confusions(args.out, results)
    for r in results:
        print(f"{r['model']:28s} macro F1={r['macro_f1']:.3f} "
              f"partial F1={r['partially_usable_f1']:.3f} "
              f"poor recall={r['not_usable_recall']:.3f} "
              f"false rejection={r['false_rejection_rate_valid']:.3f}")
    print(f"Results: {args.out}")


if __name__ == "__main__":
    main()
