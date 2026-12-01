#!/usr/bin/env python3
"""Provenance-aware exploratory evaluation of mixed real/synthetic RF summary CSV.

The primary test comprises only human-labeled, frequency-confirmed 10 MHz rows,
with one known physical station group held out per fold. External folder-labeled
and synthetic records lack site/frequency metadata: include them only in explicitly
marked exploratory *training* sensitivity experiments, never the trusted test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import re
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_dashboard_v2 import (
    CLASSES,
    LABEL_TO_INT,
    MODELS,
    _fit,
    _logistic,
    evaluate,
    predict_policy,
    site_groups,
    train_columns,
)
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from rf_quality.dashboard_features import COMPACT_FEATURES, RF_FEATURES

PRIMARY = "confirmed_10mhz_station_loso"
EXPERIMENTAL = (
    "imported_training_unknown_site_frequency",
    "imported_plus_synthetic_training_unknown_site_frequency",
    "unparented_synthetic_training_unknown_frequency",
)
EXPLORATORY_MODELS = ("multiclass_xgboost", "two_stage_logistic", "two_stage_isolation_forest")
REFINED_MODELS = (
    "two_stage_iforest_q90",
    "two_stage_iforest_q95",
    "two_stage_iforest_robust_q90",
    "two_stage_logistic_oof",
    "two_stage_xgboost_oof",
)


def read_augmented(path: Path) -> tuple[pd.DataFrame, list[str], str]:
    data = path.read_bytes()
    header = next(csv.reader(io.StringIO(data.decode("utf-8-sig"), newline="")), [])
    if len(header) != len(set(header)):
        raise ValueError("Duplicate CSV column names")
    df = pd.read_csv(
        io.BytesIO(data),
        dtype={"observation_id": "string", "station_pk": "string",
               "synthetic_parent_observation_id": "string"},
        low_memory=False,
    )
    required = {
        "observation_id",
        "label",
        "label_source",
        "feature_sha256",
        "feature_version",
        "frequency",
        "station",
        "synthetic_id",
        "synthetic_parent_observation_id",
        "import_source_sha256",
        "synthetic_parent_source_sha256",
        "training_only",
    }
    if missing := required - set(df.columns):
        raise ValueError(f"Augmented export missing required fields: {sorted(missing)}")
    if not df.label.isin(CLASSES).all():
        raise ValueError("Unrecognized three-class label")
    allowed_sources = {"human", "human-folder", "synthetic"}
    if not df.label_source.isin(allowed_sources).all():
        raise ValueError("Unknown label provenance")
    if df.feature_sha256.astype("string").str.strip().fillna("").eq("").any():
        raise ValueError("Missing RF feature fingerprint")
    ids = df.loc[df.label_source != "synthetic", "observation_id"]
    if ids.str.strip().fillna("").eq("").any():
        raise ValueError("Unidentified non-synthetic observation")
    if ids.duplicated().any():
        raise ValueError("Duplicate non-synthetic observation ID")
    if not df.loc[df.label_source == "synthetic", "training_only"].eq(True).all():
        raise ValueError("Synthetic rows must explicitly be training_only")
    if df.loc[df.label_source == "synthetic", "synthetic_id"].isna().any():
        raise ValueError("Missing synthetic provenance ID")
    if df.loc[df.label_source == "synthetic", "synthetic_id"].duplicated().any():
        raise ValueError("Duplicate synthetic provenance ID")
    if df.feature_version.dropna().nunique() > 1:
        raise ValueError("Mixed feature schema versions")
    features = sorted(set(df.columns) & COMPACT_FEATURES & RF_FEATURES)
    if not features:
        raise ValueError("No compact RF features available")
    df[features] = df[features].apply(pd.to_numeric, errors="raise")
    if np.isinf(df[features].to_numpy(float)).any():
        raise ValueError("Infinite feature values")
    # The export expresses nominal frequencies in MHz. Reject ambiguous strings and other units.
    nominal = df.frequency.astype("string").str.extract(
        r"^\s*(\d+(?:\.\d+)?)\s*(?:MHz)?\s*$", flags=re.IGNORECASE, expand=False,
    )
    numeric_mhz = pd.to_numeric(nominal, errors="coerce").rename("numeric_mhz")
    return pd.concat([df, numeric_mhz], axis=1), features, hashlib.sha256(data).hexdigest()


def partitions(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    known = df.loc[(df.label_source == "human") & df.numeric_mhz.eq(10)].copy()
    if known.station.astype("string").str.strip().fillna("").eq("").any():
        raise ValueError("Primary 10 MHz evaluation requires station identity")
    if known.training_only.eq(True).any():
        raise ValueError("Confirmed held-out records cannot be training-only")
    if len(known) < 3 or len(set(site_groups(known))) < 3:
        raise ValueError("Insufficient known physical sites")
    imported = df.loc[df.label_source == "human-folder"].copy()
    synthetic = df.loc[df.label_source == "synthetic"].copy()
    synthetic = synthetic.drop_duplicates("feature_sha256", keep="first").copy()
    unparented = synthetic.loc[synthetic.synthetic_parent_observation_id.isna()].copy()
    return {"known": known, "imported": imported, "synthetic": synthetic, "unparented": unparented}


def augmentation_pool(
    parts: dict[str, pd.DataFrame], scenario: str, heldout: pd.DataFrame
) -> pd.DataFrame:
    if scenario == PRIMARY:
        return parts["known"].iloc[:0].copy()
    if scenario == EXPERIMENTAL[0]:
        pool = parts["imported"]
    elif scenario == EXPERIMENTAL[1]:
        pool = pd.concat((parts["imported"], parts["synthetic"]), ignore_index=True)
    elif scenario == EXPERIMENTAL[2]:
        pool = parts["unparented"]
    else:
        raise ValueError(scenario)
    # Exact identity/fingerprint checks cannot prove different physical stations.
    hold_hash = set(heldout.feature_sha256.dropna().astype(str))
    hold_ids = set(heldout.observation_id.dropna().astype(str))
    hold_source = set(heldout.import_source_sha256.dropna().astype(str))
    good = ~pool.feature_sha256.astype(str).isin(hold_hash)
    if "import_source_sha256" in pool:
        good &= ~pool.import_source_sha256.astype("string").isin(hold_source)
    if "synthetic_parent_observation_id" in pool:
        good &= ~pool.synthetic_parent_observation_id.astype("string").isin(hold_ids).fillna(False)
    if "synthetic_parent_source_sha256" in pool:
        good &= ~pool.synthetic_parent_source_sha256.astype("string").isin(hold_source).fillna(
            False
        )
    if "observation_id" in pool:
        good &= ~pool.observation_id.astype("string").isin(hold_ids).fillna(False)
    return pool.loc[good].copy()


def select_oof_threshold(
    X: np.ndarray, y: np.ndarray, kind: str, seed: int = 42, max_valid_reject: float = 0.20
) -> float:
    """Inner train-only row-stratified OOF threshold; *not* site-independent validation.

    With at most two real failure sites, no sound three-part site-disjoint nested CV
    exists. Never compare a chosen threshold on the same outer held-out labels.
    """
    labels = (y == 2).astype(int)
    counts = np.bincount(labels, minlength=2)
    folds = min(3, int(counts.min()))
    if folds < 2:
        return 0.5
    scores = np.full(len(y), np.nan)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, va in cv.split(X, labels):
        model = _fit(kind, X[tr], labels[tr], seed)
        scores[va] = model.predict_proba(X[va])[:, 1]
    if not np.isfinite(scores).all():
        raise AssertionError("Incomplete inner threshold scores")
    candidates = sorted(set(np.r_[np.linspace(0.01, 0.99, 99), scores, 1.0]))
    best = (0.0, 0.0, 1.0)
    valid = labels == 0
    for threshold in candidates:
        predicted = scores >= threshold
        fpr = np.mean(predicted[valid])
        if fpr > max_valid_reject + 1e-12:
            continue
        tp = np.sum(predicted & (labels == 1))
        fp = np.sum(predicted & valid)
        fn = np.sum((~predicted) & (labels == 1))
        f2 = 5 * tp / (5 * tp + 4 * fn + fp) if (5 * tp + 4 * fn + fp) else 0.0
        rank = (float(f2), -float(fpr), float(threshold))
        if rank > best:
            best = rank
    return best[2]


def predict_refined(
    policy: str, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int
) -> tuple[np.ndarray, dict]:
    valid = ytr < 2
    partial_y = (ytr[valid] == 1).astype(int)
    if set(partial_y) != {0, 1}:
        raise ValueError("Need both valid subclasses for second stage")
    stage2 = _logistic(Xtr[valid], partial_y, seed)
    partial_prediction = (stage2.predict_proba(Xte)[:, 1] >= 0.5).astype(int)
    details: dict[str, float | int | str] = {}
    if policy.startswith("two_stage_iforest_"):
        quantile = 0.95 if policy.endswith("q95") else 0.90
        if "robust" in policy:
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                RobustScaler(),
                IsolationForest(
                    n_estimators=160, contamination="auto", random_state=seed, n_jobs=1
                ),
            )
            model.fit(Xtr[valid])
        else:
            model = _fit("isolation_forest", Xtr, (ytr == 2).astype(int), seed)
        train_anomaly = -model.decision_function(Xtr[valid])
        threshold = float(np.quantile(train_anomaly, quantile))
        test_anomaly = -model.decision_function(Xte)
        bad = test_anomaly > threshold
        details = {
            "stage1_rule": f"train_valid_anomaly_quantile_{quantile}",
            "threshold": threshold,
        }
    elif policy.endswith("_oof"):
        kind = policy.removeprefix("two_stage_").removesuffix("_oof")
        threshold = select_oof_threshold(Xtr, ytr, kind, seed)
        model = _fit(kind, Xtr, (ytr == 2).astype(int), seed)
        bad = model.predict_proba(Xte)[:, 1] >= threshold
        details = {
            "stage1_rule": "train_only_stratified_oof_max_fpr_0.20",
            "threshold": float(threshold),
        }
    else:
        raise ValueError(policy)
    return np.where(bad, 2, partial_prediction), details


def validate_no_primary_test_leakage(train: pd.DataFrame, test: pd.DataFrame) -> None:
    if set(train.observation_id.dropna()).intersection(test.observation_id.dropna()):
        raise AssertionError("Overlapping observation IDs across train/test")
    if set(train.feature_sha256.dropna()).intersection(test.feature_sha256.dropna()):
        raise AssertionError("Overlapping RF fingerprints across train/test")
    if (train.label_source == "synthetic").any() and not train.loc[
        train.label_source == "synthetic", "training_only"
    ].eq(True).all():
        raise AssertionError("Non-training-only synthetic row")


def evaluate_scenario(
    parts: dict[str, pd.DataFrame],
    features: list[str],
    scenario: str,
    policies: tuple[str, ...],
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    known = parts["known"]
    groups = site_groups(known)
    scores = {name: np.full(len(known), -1, dtype=int) for name in policies}
    site_metrics: list[dict] = []
    selection: list[dict] = []
    for site in sorted(set(groups)):
        tidx = np.flatnonzero(groups == site)
        tridx = np.flatnonzero(groups != site)
        heldout = known.iloc[tidx]
        base = known.iloc[tridx]
        aug = augmentation_pool(parts, scenario, heldout)
        train = pd.concat([base, aug], ignore_index=True)
        validate_no_primary_test_leakage(train, heldout)
        columns = train_columns(train[features], np.arange(len(train)))
        Xtr = train[columns].to_numpy(float)
        Xte = heldout[columns].to_numpy(float)
        ytr = train.label.map(LABEL_TO_INT).to_numpy(int)
        yte = heldout.label.map(LABEL_TO_INT).to_numpy(int)
        if set(ytr) != {0, 1, 2}:
            raise ValueError(f"Train lacks a class for {site}")
        for name in policies:
            if name in MODELS:
                pred = predict_policy(name, Xtr, ytr, Xte, seed)
                details = {}
            else:
                pred, details = predict_refined(name, Xtr, ytr, Xte, seed)
            scores[name][tidx] = pred
            result = evaluate(yte, pred)
            site_metrics.append(
                {
                    "scenario": scenario,
                    "model": name,
                    "heldout_site": site,
                    "observations": len(yte),
                    "valid_count": int(np.sum(yte < 2)),
                    "failed_count": int(np.sum(yte == 2)),
                    "macro_f1_site": result["macro_f1"],
                    "failure_recall_site": result["not_usable_recall"]
                    if np.any(yte == 2)
                    else None,
                    "false_rejections": int(np.sum((yte < 2) & (pred == 2))),
                    "missed_failures": int(np.sum((yte == 2) & (pred != 2))),
                }
            )
            selection.append(
                {
                    "scenario": scenario,
                    "model": name,
                    "heldout_site": site,
                    "train_known_count": len(base),
                    "train_imported_count": int(np.sum(aug.label_source == "human-folder")),
                    "train_synthetic_count": int(np.sum(aug.label_source == "synthetic")),
                    **details,
                }
            )
    y = known.label.map(LABEL_TO_INT).to_numpy(int)
    outcomes = []
    for name, yhat in scores.items():
        if (yhat < 0).any():
            raise AssertionError("Missing prediction")
        e = evaluate(y, yhat)
        rows = [
            r["macro_f1_site"]
            for r in site_metrics
            if r["scenario"] == scenario and r["model"] == name
        ]
        outcomes.append(
            {
                "scenario": scenario,
                "model": name,
                "tested_real_confirmed_10mhz": len(y),
                "heldout_sites": len(set(groups)),
                "site_macro_f1_mean": float(np.mean(rows)),
                "site_macro_f1_std": float(np.std(rows, ddof=1)),
                **{k: v for k, v in e.items() if k not in ("support", "confusion_matrix")},
                "support": e["support"],
                "confusion_matrix": e["confusion_matrix"],
            }
        )
    return outcomes, site_metrics, selection


def cross_source_block(
    parts: dict[str, pd.DataFrame], features: list[str], policies: tuple[str, ...], seed: int = 42
) -> list[dict]:
    """External folder source as one block, not site-independent or 10MHz-verified."""
    train = parts["known"]
    imported = parts["imported"]
    test = imported.loc[~imported.training_only.eq(True).fillna(False)]
    if test.empty:
        return []
    validate_no_primary_test_leakage(train, test)
    columns = train_columns(train[features], np.arange(len(train)))
    Xtr = train[columns].to_numpy(float)
    ytr = train.label.map(LABEL_TO_INT).to_numpy(int)
    Xte = test[columns].to_numpy(float)
    yte = test.label.map(LABEL_TO_INT).to_numpy(int)
    results = []
    for name in policies:
        if name in MODELS:
            predicted = predict_policy(name, Xtr, ytr, Xte, seed)
        else:
            predicted, _ = predict_refined(name, Xtr, ytr, Xte, seed)
        e = evaluate(yte, predicted)
        results.append(
            {
                "scenario": "imported_folder_holdout_unknown_site_frequency",
                "model": name,
                "tested_real_folder_labeled": len(yte),
                **e,
            }
        )
    return results


def build_audit(
    df: pd.DataFrame, parts: dict[str, pd.DataFrame], features: list[str], sha: str
) -> dict:
    source_table = {
        str(source): {str(k): int(v) for k, v in sub.label.value_counts().items()}
        for source, sub in df.groupby("label_source")
    }
    missing = df[features].isna().sum(axis=1)
    return {
        "csv_sha256": sha,
        "all_rows": len(df),
        "source_label_counts": source_table,
        "label_counts": df.label.value_counts().to_dict(),
        "source_counts": df.label_source.value_counts().to_dict(),
        "known_10mhz_real_rows": len(parts["known"]),
        "known_10mhz_label_counts": parts["known"].label.value_counts().to_dict(),
        "known_10mhz_site_count": len(set(site_groups(parts["known"]))),
        "known_15mhz_real_rows": int(((df.label_source == "human") & df.numeric_mhz.eq(15)).sum()),
        "imported_unknown_station_frequency": len(parts["imported"]),
        "synthetic_unknown_frequency": int((df.label_source == "synthetic").sum()),
        "synthetic_unique_feature_hashes": len(parts["synthetic"]),
        "synthetic_unique_unparented": len(parts["unparented"]),
        "synthetic_derived_parent_count": int(
            df.loc[df.label_source == "synthetic", "synthetic_parent_observation_id"].notna().sum()
        ),
        "synthetic_parent_in_imported": int(
            df.loc[df.label_source == "synthetic", "synthetic_parent_observation_id"]
            .dropna()
            .isin(parts["imported"].observation_id)
            .sum()
        ),
        "duplicate_feature_hash_groups": int((df.feature_sha256.value_counts() > 1).sum()),
        "largest_duplicate_feature_hash_group": int(df.feature_sha256.value_counts().max()),
        "all_feature_columns": int(sum(c.startswith("feature__") for c in df.columns)),
        "compact_feature_columns": len(features),
        "rows_with_missing_compact_features": int((missing > 0).sum()),
        "missing_compact_cells": int(missing.sum()),
        "label_source_review_note": "human-folder means category inferred from folder, reviewer ID absent",
        "risk_note": "Imported/synthetic rows lack verified station and frequency metadata; never part of trusted 10MHz LOSO test",
        "python": platform.python_version(),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--include-exploratory", action="store_true")
    a = p.parse_args(argv)
    try:
        df, features, sha = read_augmented(a.csv)
        parts = partitions(df)
    except (OSError, ValueError) as error:
        p.error(str(error))
    a.out.mkdir(parents=True, exist_ok=True)
    scenarios = [(PRIMARY, tuple(MODELS) + REFINED_MODELS)]
    if a.include_exploratory:
        scenarios.extend((s, EXPLORATORY_MODELS) for s in EXPERIMENTAL)
    allout = []
    allsites = []
    allselections = []
    for scenario, models in scenarios:
        print("Evaluating", scenario, "...", flush=True)
        results, sites, selection = evaluate_scenario(parts, features, scenario, models, a.seed)
        allout.extend(results)
        allsites.extend(sites)
        allselections.extend(selection)
        for r in results:
            print(
                f"  {r['model']:32s} macroF1 {r['macro_f1']:.3f} failure recall "
                f"{r['not_usable_recall']:.3f} valid reject "
                f"{r['false_rejection_rate_valid']:.3f}",
                flush=True,
            )
    external = []
    if a.include_exploratory:
        print("Evaluating imported folder-label domain shift...", flush=True)
        external = cross_source_block(
            parts,
            features,
            EXPLORATORY_MODELS + ("two_stage_iforest_q90", "two_stage_logistic_oof"),
            a.seed,
        )
    audit = build_audit(df, parts, features, sha)

    def csv_safe(rows: list[dict]) -> pd.DataFrame:
        return pd.DataFrame(
            [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in rows]
        )

    csv_safe(allout).to_csv(a.out / "model_metrics.csv", index=False)
    csv_safe(allsites).to_csv(a.out / "per_site_metrics.csv", index=False)
    csv_safe(allselections).to_csv(a.out / "thresholds_and_train_counts.csv", index=False)
    csv_safe(external).to_csv(a.out / "source_block_metrics.csv", index=False)
    (a.out / "aggregate_confusion_matrices.json").write_text(
        json.dumps(
            {f"{r['scenario']}__{r['model']}": r["confusion_matrix"] for r in allout}, indent=2
        )
    )
    (a.out / "source_block_confusions.json").write_text(
        json.dumps({r["model"]: r["confusion_matrix"] for r in external}, indent=2)
    )
    (a.out / "dataset_audit.json").write_text(json.dumps(audit, indent=2))
    print("Finished, results:", a.out)


if __name__ == "__main__":
    main()
