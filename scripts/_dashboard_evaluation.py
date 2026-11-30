"""Read and validate the v1 observation-level held-out-site artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_dashboard_csv import MODELS, metrics, read_dataset, site_groups, training_features

from rf_quality.provenance import sha256_file

PARTITIONS = ("train", "validation", "test")
SCORE_METRICS = (
    "accuracy", "balanced_accuracy", "f1_poor", "precision_poor", "recall_poor",
    "average_precision", "roc_auc",
)
REFERENCE_METRICS = ("n", "bad", "tn", "fp", "fn", "tp", *SCORE_METRICS)


@dataclass
class ReferenceRun:
    frame: pd.DataFrame
    features: list[str]
    splits: dict[int, tuple[np.ndarray, ...]]
    scores: pd.DataFrame
    predictions: pd.DataFrame
    provenance: dict


def check_output_directory(out: Path, baseline: Path) -> None:
    if out.resolve() == baseline.resolve() or (out / "dataset_profile.json").exists():
        raise ValueError("Output must use a separate directory from a v1 benchmark")


def validate_split(split, frame, groups, targets, features):
    seed = split["seed"]
    row_by_id = {key: row for row, key in enumerate(frame.observation_id)}
    seen_ids, seen_sites = set(), set()
    partitions = []
    for label in PARTITIONS:
        ids = split[f"{label}_observation_ids"]
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(key, str) or key not in row_by_id for key in ids)
                or len(set(ids)) != len(ids) or not seen_ids.isdisjoint(ids)):
            raise ValueError(f"Seed {seed}: invalid or overlapping {label} observation IDs")
        idx = np.array([row_by_id[key] for key in ids])
        sites = set(groups[idx])
        if split[f"{label}_sites"] != sorted(sites) or not seen_sites.isdisjoint(sites):
            raise ValueError(f"Seed {seed}: mismatched or overlapping {label} physical sites")
        if set(targets[idx]) != {0, 1}:
            raise ValueError(f"Seed {seed}: {label} must contain both classes")
        seen_ids.update(ids)
        seen_sites.update(sites)
        partitions.append(idx)
    if seen_ids != row_by_id.keys():
        raise ValueError(f"Seed {seed}: split does not cover the reviewed observations")
    if split["feature_names"] != training_features(frame.iloc[partitions[0]][features]):
        raise ValueError(f"Seed {seed}: training feature order differs from the manifest")
    return tuple(partitions)


def check_predictions(predictions, scores, frame, splits):
    columns = {"model", "seed", "observation_id", "station", "site", "label_source",
               "y_poor", "score", "pred_poor"}
    if not columns.issubset(predictions) or not {
        "model", "seed", "threshold", "train_n", "validation_n", "test_n", *REFERENCE_METRICS,
    }.issubset(scores):
        raise ValueError("Incomplete v1 metrics or predictions")
    if predictions.duplicated(["model", "seed", "observation_id"]).any():
        raise ValueError("Duplicate model/seed/observation prediction")
    expected = {(name, seed) for name in MODELS for seed in splits}
    if scores.duplicated(["model", "seed"]).any() or any(
        set(rows[["model", "seed"]].itertuples(index=False, name=None)) != expected
        for rows in (scores, predictions)
    ):
        raise ValueError("Saved metrics or predictions have missing or unexpected model/seed runs")
    by_run = scores.set_index(["model", "seed"])
    for key, rows in predictions.groupby(["model", "seed"], sort=False):
        train, validation, test = splits[key[1]]
        expected_test = frame.iloc[test].set_index("observation_id")
        if set(rows.observation_id) != set(expected_test.index):
            raise ValueError(f"{key}: predictions do not match manifest test IDs")
        fields = ["station", "site", "label_source", "y_poor"]
        if not np.array_equal(rows[fields], expected_test.loc[rows.observation_id, fields]):
            raise ValueError(f"{key}: prediction metadata or labels differ from the reviewed CSV")
        reference = by_run.loc[key]
        threshold = reference.threshold
        counts = [len(train), len(validation), len(test)]
        if (not np.isfinite(threshold) or not np.isfinite(rows.score).all()
                or not np.array_equal(rows.pred_poor, rows.score.ge(threshold).astype(int))
                or counts != reference[["train_n", "validation_n", "test_n"]].tolist()):
            raise ValueError(f"{key}: invalid scores, decisions or partition counts")
        recalculated = metrics(rows.y_poor.to_numpy(), rows.score.to_numpy(), threshold)
        if any(not np.isclose(recalculated[name], reference[name], rtol=0, atol=1e-12)
               for name in REFERENCE_METRICS):
            raise ValueError(f"{key}: saved metrics disagree with the predictions")


def load_reference(csv: Path, baseline: Path, site_map: Path | None = None) -> ReferenceRun:
    paths = {name: baseline / name for name in (
        "dataset_profile.json", "splits.json", "predictions_by_split.csv", "metrics_by_split.csv",
    )}
    profile = json.loads(paths["dataset_profile.json"].read_bytes())
    raw = csv.read_bytes()
    if hashlib.sha256(raw).hexdigest() != profile["sha256"]:
        raise ValueError("Reviewed CSV SHA-256 differs from the v1 dataset profile")
    if profile["subset"] != "all":
        raise ValueError("Use the full-cohort v1 site-held-out benchmark (subset=all)")
    site_sha = sha256_file(site_map) if site_map else None
    if site_sha != profile["site_map_sha256"]:
        raise ValueError("Site-map SHA-256 differs from the v1 dataset profile")
    aliases = (
        {name.strip().casefold(): site.strip()
         for name, site in json.loads(site_map.read_bytes()).items()}
        if site_map else {}
    )
    frame, features = read_dataset(raw)
    groups = site_groups(frame, aliases)
    if len(frame) != profile["rows"] or len(set(groups)) != profile["site_groups"]:
        raise ValueError("Reviewed CSV or physical sites disagree with the v1 profile")
    targets = (1 - frame.target_usable).to_numpy()
    frame = frame.copy().assign(site=groups, y_poor=targets)
    manifest = json.loads(paths["splits.json"].read_bytes())
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Expected a nonempty site-held-out split manifest")
    seeds = [row["seed"] for row in manifest]
    if len(set(seeds)) != len(seeds) or seeds != profile["seeds"]:
        raise ValueError("Split manifest and dataset profile must agree on unique seeds")
    splits = {row["seed"]: validate_split(row, frame, groups, targets, features) for row in manifest}
    predictions = pd.read_csv(
        paths["predictions_by_split.csv"], dtype={"observation_id": "string"},
        keep_default_na=False, float_precision="round_trip",
    )
    scores = pd.read_csv(paths["metrics_by_split.csv"], float_precision="round_trip")
    check_predictions(predictions, scores, frame, splits)
    provenance = {
        "prediction_unit": "observation",
        "evaluation": "physical-site-held-out",
        "positive_class": "poor quality",
        "dataset_sha256": profile["sha256"],
        "dataset_rows": len(frame),
        "physical_sites": len(set(groups)),
        "site_map_sha256": site_sha,
        "reference_artifact_sha256": {name: sha256_file(path) for name, path in paths.items()},
        "reference_benchmark_sha256": profile["benchmark_sha256"],
        "reference_lock_sha256": profile["lock_sha256"],
        "seeds": seeds,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in (
            "numpy", "scipy", "pandas", "scikit-learn", "xgboost", "matplotlib",
        )},
    }
    return ReferenceRun(frame, features, splits, scores, predictions, provenance)


def summarize_splits(frame: pd.DataFrame, keys: list[str], columns: tuple[str, ...]) -> pd.DataFrame:
    aggregates = {"seeds": ("seed", "size")}
    for name in columns:
        for stat in ("mean", "std", "min", "max", "count"):
            aggregates[f"{name}_{stat}"] = (name, stat)
    return frame.groupby(keys, sort=True, dropna=False).agg(**aggregates).reset_index()
