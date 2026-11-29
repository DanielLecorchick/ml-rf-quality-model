#!/usr/bin/env python3
"""Evaluate observation-level dashboard RF summaries on grouped and temporal splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import re
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from rf_quality.dashboard_features import COMPACT_FEATURES, FEATURE_PREFIX, RF_FEATURES
from rf_quality.feature_artifacts import MODEL_TYPES, save_feature_bundle, score_estimator

KD1LE_SITE = "KD1LE (three nodes)"
SEEDS = tuple(range(42, 62))
MODELS = ("majority", "logistic", "xgboost", "isolation_forest")
CHRONOLOGY = "Oct 1-3 train / Oct 4 validation / Oct 5-6 test"
VALIDATION_START = pd.Timestamp("2026-10-04", tz="UTC")
TEST_START = pd.Timestamp("2026-10-05", tz="UTC")


def group_site(station: str) -> str:
    """Group the dashboard's identified KD1LE frequency nodes."""
    station = station.strip()
    return KD1LE_SITE if re.match(r"(?i)^kd1le(?=$|[^a-z0-9])", station) else station


def read_dataset(raw: bytes) -> tuple[pd.DataFrame, list[str]]:
    header = next(csv.reader(io.StringIO(raw.decode("utf-8-sig"))), [])
    if len(header) != len(set(header)):
        raise ValueError("Duplicate CSV column names")
    df = pd.read_csv(io.BytesIO(raw), dtype={"observation_id": "string", "station_pk": "string"})
    required = {"observation_id", "target_usable", "station", "label_source", "start"}
    if missing := required.difference(df.columns):
        raise ValueError(f"CSV missing required columns: {', '.join(sorted(missing))}")
    if df.empty:
        raise ValueError("CSV contains no observations")
    for name in ("observation_id", "station", "label_source"):
        values = df[name].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ValueError(f"Missing {name}")
        df[name] = values
    if df.observation_id.duplicated().any():
        raise ValueError("Duplicate observation_id; reconcile observations before splitting")
    target = pd.to_numeric(df.target_usable, errors="raise")
    if not target.isin([0, 1]).all():
        raise ValueError("target_usable must be 0 or 1")
    df["target_usable"] = target.astype(int)
    if "label" in df and not df.label.eq(target.map({0: "not-usable", 1: "usable"})).all():
        raise ValueError("label and target_usable disagree")
    df["start"] = pd.to_datetime(df.start, utc=True, format="mixed", errors="raise")
    if df.start.isna().any():
        raise ValueError("Missing observation start")
    if "end" in df:
        df["end"] = pd.to_datetime(df.end, utc=True, format="mixed", errors="raise")
        if df.end.isna().any() or (df.end <= df.start).any():
            raise ValueError("Observation end must follow start")
    columns = [name for name in df if name in RF_FEATURES]
    if not COMPACT_FEATURES.intersection(columns):
        raise ValueError("No recognized compact RF features found")
    for name in columns:
        df[name] = pd.to_numeric(df[name], errors="raise").astype(float)
    if np.isinf(df[columns].to_numpy()).any():
        raise ValueError("Infinite RF feature values; use empty cells for missing measurements")
    return df, columns


def site_groups(df: pd.DataFrame, aliases: dict[str, str]) -> np.ndarray:
    kd1le_aliases = {
        aliases[name.casefold()].casefold(): aliases[name.casefold()]
        for name in df.station.unique()
        if group_site(name) == KD1LE_SITE and name.casefold() in aliases
    }
    if len(kd1le_aliases) > 1:
        raise ValueError("--site-map must keep all KD1LE nodes together")
    kd1le_site = next(iter(kd1le_aliases.values()), KD1LE_SITE)
    canonical = {}
    groups = []
    for station in df.station:
        default = group_site(station)
        display = kd1le_site if default == KD1LE_SITE else aliases.get(station.casefold(), default)
        groups.append(canonical.setdefault(display.casefold(), display))
    if "station_pk" in df:
        by_pk = pd.DataFrame(
            {"station_pk": df.station_pk.str.strip().replace("", pd.NA), "site": groups}
        )
        if by_pk.groupby("station_pk").site.nunique().gt(1).any():
            raise ValueError("A station_pk maps to multiple sites; resolve aliases with --site-map")
    # Same-channel duplicate exports may have different observation IDs. Simultaneous
    # measurements on separate frequency channels remain distinct observations.
    keys = pd.DataFrame({"station": df.station.str.casefold(), "start": df.start})
    if "frequency" in df:
        frequency = df.frequency.astype("string").str.strip().str.casefold()
        numeric = pd.to_numeric(frequency.str.removesuffix("mhz").str.strip(), errors="coerce")
        keys["frequency"] = numeric.astype("string").fillna(frequency)
    duplicate = keys.duplicated().any()
    if "station_pk" in df:
        pk = df.station_pk.str.strip().replace("", pd.NA)
        keyed = keys.drop(columns="station").assign(station_pk=pk)
        duplicate = duplicate or keyed.dropna(subset=["station_pk"]).duplicated().any()
    if duplicate:
        raise ValueError(
            "Duplicate station-channel and start time; reconcile observations before splitting"
        )
    return np.asarray(groups)


def training_features(X_train: pd.DataFrame) -> list[str]:
    names = [name for name in X_train if name in COMPACT_FEATURES and X_train[name].nunique() > 1]
    if not names:
        raise ValueError("No varying compact RF features in training partition")
    return names


def threshold_on_validation(y, score):
    candidates = np.r_[np.unique(score), np.nextafter(np.max(score), np.inf)]

    def objective(threshold):
        pred = (score >= threshold).astype(int)
        return f1_score(y, pred, zero_division=0), balanced_accuracy_score(y, pred)

    return float(max(candidates, key=objective))


def metrics(y, scores, cutoff):
    pred = (scores >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        n=len(y),
        bad=int(y.sum()),
        accuracy=accuracy_score(y, pred),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        f1_poor=f1_score(y, pred, zero_division=0),
        precision_poor=precision_score(y, pred, zero_division=0),
        recall_poor=recall_score(y, pred, zero_division=0),
        average_precision=average_precision_score(y, scores),
        roc_auc=roc_auc_score(y, scores),
        tp=int(tp),
        fp=int(fp),
        tn=int(tn),
        fn=int(fn),
    )


def split_groups(y, groups, seed):
    ids = np.arange(len(y))
    for attempt in range(500):
        train_val, test = next(
            GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed * 1000 + attempt).split(
                ids, y, groups
            )
        )
        tr, va = next(
            GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed * 2000 + attempt).split(
                train_val, y[train_val], groups[train_val]
            )
        )
        train, val = train_val[tr], train_val[va]
        if all(set(y[part]) == {0, 1} for part in (train, val, test)):
            return train, val, test
    raise ValueError("Could not create class-diverse held-out site splits")


def chronological_split(df):
    starts = df.start
    # Keep half-open intervals intact when the export supplies an end time.
    ends = df.end if "end" in df else starts
    return (
        np.flatnonzero((starts < VALIDATION_START) & (ends <= VALIDATION_START)),
        np.flatnonzero((starts >= VALIDATION_START) & (starts < TEST_START) & (ends <= TEST_START)),
        np.flatnonzero(starts >= TEST_START),
    )


def fit_model(name, Xtr, ytr, seed):
    if name == "logistic":
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=500, C=0.1, random_state=seed),
        )
        model.fit(Xtr, ytr)
    elif name == "xgboost":
        pos = ytr.sum()
        model = XGBClassifier(
            n_estimators=120,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.9,
            n_jobs=1,
            reg_lambda=5,
            scale_pos_weight=float((len(ytr) - pos) / pos),
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
        )
        model.fit(Xtr, ytr)
    elif name == "isolation_forest":
        clean = Xtr[ytr == 0]
        if len(clean) < 3:
            raise ValueError("Not enough acceptable training examples for Isolation Forest")
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            IsolationForest(n_estimators=160, contamination="auto", random_state=seed, n_jobs=1),
        ).fit(clean)
    else:
        raise ValueError(name)
    return model


def score_model(name, Xtr, ytr, Xval, yval, Xtest, seed):
    start = time.perf_counter()
    if name == "majority":
        poor_fraction = float(ytr.mean())
        test_start = time.perf_counter()
        scores = np.repeat(poor_fraction, len(Xtest))
        end = time.perf_counter()
        timings = {
            "fit_seconds": end - start,
            "model_fit_seconds": test_start - start,
            "threshold_selection_seconds": 0.0,
            "test_scoring_seconds": end - test_start,
        }
        return scores, 0.5, timings, None
    model = fit_model(name, Xtr, ytr, seed)
    fit_end = time.perf_counter()
    importance = model.feature_importances_ if name == "xgboost" else None

    validation_start = time.perf_counter()
    cutoff = threshold_on_validation(yval, score_estimator(name, model, Xval))
    test_start = time.perf_counter()
    scores = score_estimator(name, model, Xtest)
    end = time.perf_counter()
    timings = {
        "fit_seconds": end - start,
        "model_fit_seconds": fit_end - start,
        "threshold_selection_seconds": test_start - validation_start,
        "test_scoring_seconds": end - test_start,
    }
    return scores, cutoff, timings, importance


def split_manifest(df, groups, seed, partitions, names):
    manifest = {"seed": seed, "feature_names": names}
    for label, idx in zip(("train", "validation", "test"), partitions, strict=True):
        manifest[f"{label}_observation_ids"] = df.observation_id.iloc[idx].tolist()
        manifest[f"{label}_sites"] = sorted(set(groups[idx]))
    return manifest


def export_feature_model(df, groups, X, y, args, raw_sha256, mapping_bytes):
    """Refit one preselected model on existing grouped partitions without test evaluation."""
    split_bytes = args.split_manifest.read_bytes()
    splits = json.loads(split_bytes)
    if not isinstance(splits, list) or any(not isinstance(split, dict) for split in splits):
        raise ValueError("Expected the grouped benchmark splits.json")
    matches = [split for split in splits if split.get("seed") == args.split_seed]
    if len(matches) != 1:
        raise ValueError("Expected exactly one split for --split-seed")
    split = matches[0]
    row_by_id = {key: row for row, key in enumerate(df.observation_id)}
    partitions = []
    used_ids = set()
    used_sites = set()
    for label in ("train", "validation", "test"):
        ids = split.get(f"{label}_observation_ids")
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(key, str) or key not in row_by_id for key in ids)
                or len(ids) != len(set(ids)) or not used_ids.isdisjoint(ids)):
            raise ValueError(f"Invalid or overlapping {label} observation IDs in split manifest")
        idx = np.array([row_by_id[key] for key in ids])
        sites = set(groups[idx])
        if split.get(f"{label}_sites") != sorted(sites) or not used_sites.isdisjoint(sites):
            raise ValueError(f"Mismatched or overlapping {label} sites in split manifest")
        used_ids.update(ids)
        used_sites.update(sites)
        partitions.append(idx)
    if used_ids != row_by_id.keys():
        raise ValueError("Split does not cover the selected dataset subset")
    train, val, _ = partitions
    if any(set(y[idx]) != {0, 1} for idx in (train, val)):
        raise ValueError("Training and validation must each contain both classes")
    names = training_features(X.iloc[train])
    if split.get("feature_names") != names:
        raise ValueError("Training feature order differs from the split manifest")
    model = fit_model(args.export_model, X.iloc[train][names].to_numpy(), y[train], args.split_seed)
    cutoff = threshold_on_validation(
        y[val], score_estimator(args.export_model, model, X.iloc[val][names].to_numpy())
    )
    return save_feature_bundle(
        args.out, name=args.export_model, model=model, threshold=cutoff,
        split=split_manifest(df, groups, args.split_seed, partitions, names),
        provenance={
            "dataset_sha256": raw_sha256,
            "dataset_kind": args.dataset_kind,
            "subset": args.subset,
            "site_map_sha256": hashlib.sha256(mapping_bytes).hexdigest()
            if mapping_bytes is not None else None,
            "source_split_sha256": hashlib.sha256(split_bytes).hexdigest(),
            "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "lock_sha256": hashlib.sha256(
                Path(__file__).resolve().parents[1].joinpath("uv.lock").read_bytes()
            ).hexdigest(),
        },
    )


def evaluate(df, y, groups, X, seed, partitions):
    tr, va, te = partitions
    names = training_features(X.iloc[tr])
    matrix = X[names].to_numpy()
    rows, predictions = [], []
    importance_names = [feature for feature in X if feature in COMPACT_FEATURES]
    gains = pd.Series(0.0, index=importance_names)
    for name in MODELS:
        scores, cutoff, timings, importance = score_model(
            name, matrix[tr], y[tr], matrix[va], y[va], matrix[te], seed
        )
        rows.append(
            dict(
                model=name,
                seed=seed,
                threshold=cutoff,
                fit_seconds=timings.pop("fit_seconds"),
                train_n=len(tr),
                validation_n=len(va),
                test_n=len(te),
                **metrics(y[te], scores, cutoff),
                **timings,
            )
        )
        for idx, score in zip(te, scores, strict=True):
            obs = df.iloc[idx]
            predictions.append(
                dict(
                    model=name,
                    seed=seed,
                    observation_id=obs.observation_id,
                    station=obs.station,
                    site=groups[idx],
                    label_source=obs.label_source,
                    y_poor=int(y[idx]),
                    score=float(score),
                    pred_poor=int(score >= cutoff),
                )
            )
        if importance is not None:
            # Zero contribution when a candidate is absent from the fitted model.
            gains = pd.Series(importance, index=names).reindex(importance_names, fill_value=0)
    return rows, predictions, gains, names


def save_plots(out, grouped, summary, importance, sources):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    blue, orange = "#17658a", "#a44716"
    models = ("Majority", "Balanced logistic\nregression", "XGBoost", "Isolation Forest")
    positions = np.arange(len(MODELS))
    order = summary.set_index("model").loc[list(MODELS)]
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for pos, name in zip(positions, MODELS, strict=True):
        values = grouped.loc[grouped.model == name, "f1_poor"]
        jitter = np.linspace(-0.19, 0.19, len(values)) if len(values) > 1 else 0
        ax.scatter(
            pos + jitter, values, s=21, color=blue, alpha=0.55,
            label="Individual split" if pos == 0 else None, zorder=3,
        )
    sd = order.f1_std.fillna(0)
    ax.errorbar(
        positions, order.f1_mean, yerr=sd, fmt="D", color=orange,
        markersize=6, capsize=5, label="Mean ± between-split SD", zorder=4,
    )
    ax.set_xticks(positions, models)
    ax.set(
        ylabel="Poor-quality F1",
        ylim=(min(0, (order.f1_mean - sd).min()) - 0.04, max(1, (order.f1_mean + sd).max()) + 0.04),
    )
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2, frameon=False)
    ax.set_title("F1 on held-out PSWS sites", loc="left", fontweight="bold", y=1.12)
    fig.savefig(out / "station_holdout_f1.png", dpi=160)
    plt.close(fig)

    feature_labels = {
        "noise_psd_db_native_per_hz_mean": "Mean noise PSD (dB, native reference/Hz)",
        "peak_baseband_hz_mean": "Mean baseband peak (Hz)",
        "peak_amplitude_native_mean": "Mean peak amplitude (native units)",
        "crest_factor_db_mean": "Mean crest factor (dB)",
        "mean_component_power_fraction_mean": "Mean component power fraction",
        "max_step_over_rms_mean": "Mean maximum step / RMS",
        "longest_gap_seconds_worst": "Worst longest gap (s)",
        "received_bandwidth_99_hz_mean": "Mean 99% received bandwidth (Hz)",
        "power_db_native_mean": "Mean power (dB, native reference)",
        "spectral_flatness_mean": "Mean spectral flatness",
        "amplitude_kurtosis_mean": "Mean amplitude kurtosis",
        "missing_fraction_worst": "Worst missing fraction",
    }
    top = importance.head(12).iloc[::-1]
    labels = [
        feature_labels.get(name, name.replace("_", " ").capitalize())
        for name in top.feature.str.removeprefix(FEATURE_PREFIX)
    ]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.barh(labels, top.importance_mean, color=blue, zorder=3)
    ax.set(xlabel="Mean normalized gain (unitless)", xlim=(0, None))
    ax.set_title("XGBoost feature importance in training fits", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(out / "xgboost_importance.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    counts = sources.loc[sources.sum(axis=1).sort_values(kind="stable").index]
    counts.rename(columns={"not-usable": "Poor", "usable": "Usable"}).plot.barh(
        ax=ax, stacked=True, color=[orange, blue], width=0.6, zorder=3
    )
    for bars in ax.containers:
        labels = [str(int(value)) if value else "" for value in bars.datavalues]
        ax.bar_label(bars, labels=labels, label_type="center", color="white")
    ax.set(xlabel="Observations (count)", ylabel="")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Recorded quality labels by review source", loc="left", fontweight="bold")
    fig.savefig(out / "label_sources.png", dpi=160)
    plt.close(fig)


def write_report(out, profile, summary, chrono, importance, sources, frequencies):
    lines = [
        "# PSWS dashboard CSV pilot",
        "",
        f"{profile['rows']} observations, {profile['site_groups']} sites. "
        f"Subset: `{profile['subset']}`. Input SHA-256: `{profile['sha256']}`.",
        "",
        "Poor quality is the positive class. Features are screened on training rows only. "
        "Learned thresholds are selected on validation. Held-out sites are drawn with both "
        "classes represented in all three partitions. Repeated seeds share observations.",
        "",
        "## Station holdout",
        "",
        "| Model | Precision | Recall | F1 | F1 SD | AP | AP SD | Balanced accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        values = (
            row.precision_mean,
            row.recall_mean,
            row.f1_mean,
            row.f1_std,
            row.ap_mean,
            row.ap_std,
            row.balanced_accuracy_mean,
        )
        lines.append(
            f"| {row.model} | "
            + " | ".join("—" if pd.isna(value) else f"{value:.3f}" for value in values)
            + " |"
        )
    lines += ["", "![Held-out-site F1](station_holdout_f1.png)", "", "## Chronological check", ""]
    if chrono.empty:
        lines.append(
            "Skipped because a partition lacks both classes. See `chronological_split.json`."
        )
    else:
        lines += [
            f"{CHRONOLOGY} (2026 UTC, {chrono.test_n.iloc[0]} test observations). Sites may recur.",
            "",
            "| Model | Precision | Recall | F1 | AP | Balanced accuracy |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in chrono.itertuples(index=False):
            lines.append(
                f"| {row.model} | {row.precision_poor:.3f} | {row.recall_poor:.3f} | "
                f"{row.f1_poor:.3f} | {row.average_precision:.3f} | {row.balanced_accuracy:.3f} |"
            )
    lines += [
        "",
        "## XGBoost feature importance",
        "",
        "Mean normalized gain from held-out-site training fits. Omitted features contribute zero.",
        "",
        "| RF feature | Mean gain |",
        "|---|---:|",
        *(
            f"| `{row.feature}` | {row.importance_mean:.4f} |"
            for row in importance.head(5).itertuples(index=False)
        ),
        "",
        "![Training-fit feature importance](xgboost_importance.png)",
        "",
        "## Label and frequency coverage",
        "",
    ]
    for title, balance in (("Label source", sources), ("Frequency", frequencies)):
        lines += [f"| {title} | Usable | Poor |", "|---|---:|---:|"]
        for key, row in balance.iterrows():
            lines.append(f"| {key} | {row['usable']} | {row['not-usable']} |")
        lines.append("")
    lines += [
        "For the scientific interpretation and limitations, see the repository's CSV pilot study.",
        "",
    ]
    (out / "research_report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--seeds", type=int, default=len(SEEDS), help="Number of seeds starting at 42"
    )
    parser.add_argument(
        "--subset", choices=("all", "no-assistant-review", "ten-mhz"), default="all"
    )
    parser.add_argument(
        "--site-map", type=Path, help="Optional JSON mapping station names to physical sites"
    )
    parser.add_argument("--export-model", choices=MODEL_TYPES, help="Export a fitted feature bundle")
    parser.add_argument("--split-manifest", type=Path, help="Existing grouped benchmark splits.json")
    parser.add_argument("--split-seed", type=int, help="Exact seed to export from the manifest")
    parser.add_argument("--dataset-sha256", help="Expected SHA-256 for the export input")
    parser.add_argument("--dataset-kind", choices=("observational", "synthetic"), default="observational",
                        help="Synthetic is reserved for explicitly generated local fixtures")
    args = parser.parse_args()
    export_options = (args.split_manifest, args.split_seed, args.dataset_sha256)
    if args.export_model and (None in export_options or args.split_seed < 0):
        parser.error("Export requires --split-manifest, --split-seed and --dataset-sha256")
    if not args.export_model and (any(value is not None for value in export_options)
                                  or args.dataset_kind != "observational"):
        parser.error("Split and dataset identity options require --export-model")
    if not 1 <= args.seeds <= len(SEEDS):
        parser.error(f"--seeds must be between 1 and {len(SEEDS)}")

    raw = args.csv.read_bytes()
    raw_sha256 = hashlib.sha256(raw).hexdigest()
    if args.export_model and raw_sha256 != args.dataset_sha256:
        parser.error("CSV SHA-256 does not match --dataset-sha256")
    df, candidates = read_dataset(raw)
    aliases = {}
    mapping_bytes = args.site_map.read_bytes() if args.site_map else None
    if mapping_bytes is not None:
        mapping = json.loads(mapping_bytes)
        if not isinstance(mapping, dict) or not all(
            name.strip() and isinstance(site, str) and site.strip()
            for name, site in mapping.items()
        ):
            parser.error("--site-map must contain nonempty station-name and site strings")
        aliases = {name.strip().casefold(): site.strip() for name, site in mapping.items()}
        if len(aliases) != len(mapping):
            parser.error("--site-map contains duplicate normalized station names")
    groups = site_groups(df, aliases)
    frequency = df.get("frequency", pd.Series("unknown", index=df.index)).fillna("unknown")
    if args.subset == "ten-mhz" and "frequency" not in df:
        parser.error("--subset ten-mhz needs a frequency column")
    subset = {
        "all": np.ones(len(df), dtype=bool),
        "no-assistant-review": df.label_source.ne("assistant-review").to_numpy(),
        "ten-mhz": frequency.astype(str).str.fullmatch(r"\s*10(?:\.0+)?\s*(?:MHz)?\s*", case=False),
    }[args.subset]
    df, groups, frequency = (
        df.loc[subset].reset_index(drop=True),
        groups[subset],
        frequency.loc[subset],
    )
    if df.empty:
        parser.error("Selected subset has no observations")
    frequency = frequency.reset_index(drop=True)
    X, y = df[candidates], (1 - df.target_usable).to_numpy()
    if args.export_model:
        try:
            destination = export_feature_model(df, groups, X, y, args, raw_sha256, mapping_bytes)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        print(f"Exported {args.export_model} feature artifact to {destination}")
        return
    seeds = SEEDS[: args.seeds]
    rows, predictions, splits, gains_by_split = [], [], [], []
    for seed in seeds:
        partitions = split_groups(y, groups, seed)
        run_rows, run_predictions, gains, names = evaluate(df, y, groups, X, seed, partitions)
        rows.extend(run_rows)
        predictions.extend(run_predictions)
        gains_by_split.append(gains)
        splits.append(split_manifest(df, groups, seed, partitions, names))
    grouped = pd.DataFrame(rows)
    summary = (
        grouped.groupby("model")
        .agg(
            runs=("seed", "count"),
            f1_mean=("f1_poor", "mean"),
            f1_std=("f1_poor", "std"),
            ap_mean=("average_precision", "mean"),
            ap_std=("average_precision", "std"),
            recall_mean=("recall_poor", "mean"),
            precision_mean=("precision_poor", "mean"),
            accuracy_mean=("accuracy", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            fit_seconds_mean=("fit_seconds", "mean"),
            model_fit_seconds_mean=("model_fit_seconds", "mean"),
            threshold_selection_seconds_mean=("threshold_selection_seconds", "mean"),
            test_scoring_seconds_mean=("test_scoring_seconds", "mean"),
        )
        .reset_index()
    )
    importance = (
        pd.DataFrame(gains_by_split).mean().rename("importance_mean").rename_axis("feature")
    )
    importance = importance.sort_values(ascending=False, kind="stable").reset_index()

    partitions = chronological_split(df)
    chrono_rows, names = [], []
    if all(set(y[part]) == {0, 1} for part in partitions):
        chrono_rows, _, _, names = evaluate(df, y, groups, X, 42, partitions)
    chrono_split = split_manifest(df, groups, 42, partitions, names)
    chrono_split.update(
        status="evaluated" if chrono_rows else "skipped_single_class_or_empty_partition",
        excluded_observation_ids=df.observation_id.iloc[
            np.setdiff1d(np.arange(len(df)), np.concatenate(partitions))
        ].tolist(),
        validation_start=VALIDATION_START.isoformat(),
        test_start=TEST_START.isoformat(),
    )
    chrono = pd.DataFrame(chrono_rows, columns=grouped.columns).drop(columns="seed")
    chrono = chrono.rename(columns={"validation_n": "val_n"})
    chrono.insert(1, "split", CHRONOLOGY)
    label = df.target_usable.map({0: "not-usable", 1: "usable"})
    sources, stations, frequencies = (
        pd.crosstab(key, label).reindex(columns=["not-usable", "usable"], fill_value=0)
        for key in (df.label_source, df.station, frequency.rename("frequency"))
    )
    variation = X.nunique().gt(1)  # Descriptive only.
    profile = {
        "source_file": str(args.csv),
        "sha256": raw_sha256,
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "lock_sha256": hashlib.sha256(
            Path(__file__).resolve().parents[1].joinpath("uv.lock").read_bytes()
        ).hexdigest(),
        "site_map_sha256": hashlib.sha256(mapping_bytes).hexdigest()
        if mapping_bytes is not None
        else None,
        "subset": args.subset,
        "rows": len(df),
        "columns": len(df.columns),
        "feature_columns": len(candidates),
        "feature_columns_nonconstant": int(variation.sum()),
        "feature_columns_compact": int(
            variation.reindex(sorted(COMPACT_FEATURES), fill_value=False).sum()
        ),
        "feature_columns_compact_candidates": len(COMPACT_FEATURES.intersection(candidates)),
        "fitted_feature_count_by_seed": {
            split["seed"]: len(split["feature_names"]) for split in splits
        },
        "ignored_feature_columns": [
            c for c in df if c.startswith(FEATURE_PREFIX) and c not in RF_FEATURES
        ],
        "total_missing_feature_cells": int(X.isna().sum().sum()),
        "observations_unique": df.observation_id.nunique(),
        "station_names": df.station.nunique(),
        "site_groups": len(set(groups)),
        "date_min": str(df.start.min().date()),
        "date_max": str(df.start.max().date()),
        "labels_usable": int((y == 0).sum()),
        "labels_poor": int(y.sum()),
        "label_source_counts": df.label_source.value_counts().to_dict(),
        "class_by_label_source": sources.to_dict(),
        "feature_versions": df.feature_version.value_counts().to_dict()
        if "feature_version" in df
        else {},
        "label_schemas": df.label_schema.value_counts().to_dict() if "label_schema" in df else {},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pandas": version("pandas"),
        "scikit_learn": version("scikit-learn"),
        "xgboost": version("xgboost"),
        "other_packages": {name: version(name) for name in ("numpy", "scipy", "matplotlib")},
        "seeds": seeds,
    }
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("metrics_by_split", grouped),
        ("predictions_by_split", pd.DataFrame(predictions)),
        ("model_summary", summary),
        ("xgboost_feature_importance", importance),
        ("chronological_results", chrono),
        ("label_source_balance", sources.reset_index()),
        ("station_class_balance", stations.reset_index()),
        ("frequency_class_balance", frequencies.reset_index()),
    ):
        frame.to_csv(out / f"{name}.csv", index=False)
    for name, data in (
        ("splits", splits),
        ("chronological_split", chrono_split),
        ("dataset_profile", profile),
    ):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    save_plots(out, grouped, summary, importance, sources)
    write_report(out, profile, summary, chrono, importance, sources, frequencies)
    print(summary.to_string(index=False))
    print(f"Chronological evaluation: {chrono_split['status']}. Results at {out}")


if __name__ == "__main__":
    main()
