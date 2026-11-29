"""Versioned bundles for the dashboard CSV observation models.

Isolation Forest bundles contain joblib state. Only load trusted local bundles.
Checksums detect corruption and do not authenticate the bundle's origin.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from . import __version__
from .dashboard_features import COMPACT_FEATURES, FEATURE_SCHEMA
from .provenance import sha256_file

SCHEMA_VERSION = 1
MODEL_TYPES = ("xgboost", "isolation_forest")
MODEL_FILES = {"xgboost": "model.json", "isolation_forest": "model.joblib"}
MISSING_POLICIES = {"xgboost": "native_nan", "isolation_forest": "median_then_standard_scale"}
CLASS_MAPPING = {"0": "acceptable", "1": "poor"}
FLOAT32_MAX = float(np.finfo(np.float32).max)


def score_estimator(name: str, estimator: Any, matrix: np.ndarray) -> np.ndarray:
    """Return increasing poor-quality scores using the pilot's score definitions."""
    if name == "isolation_forest":
        return -estimator.decision_function(matrix)
    return estimator.predict_proba(matrix)[:, 1]


def _packages(name: str) -> tuple[str, ...]:
    if name == "xgboost":
        return "numpy", "scipy", "scikit-learn", "xgboost"
    return "numpy", "scipy", "scikit-learn", "joblib"


def _identifier(manifest: dict) -> str:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _parameters(name: str, model: Any) -> dict:
    if name == "isolation_forest":
        return model.named_steps["isolationforest"].get_params()
    parameters = model.get_params()
    # The native NaN sentinel is represented by the missing-value policy.
    parameters.pop("missing")
    return parameters


def save_feature_bundle(directory: Path, *, name: str, model: Any, threshold: float,
                        split: dict, provenance: dict) -> Path:
    """Publish a fitted artifact in a new local directory."""
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(f"Feature artifact output already exists: {directory}")
    filename = MODEL_FILES[name]
    with TemporaryDirectory(dir=directory.parent, prefix=".feature-artifact-") as staging:
        staged = Path(staging)
        payload = staged / filename
        if name == "xgboost":
            model.save_model(payload)
        else:
            import joblib

            joblib.dump(model, payload)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "model_version": __version__,
            "name": name,
            "feature_schema": FEATURE_SCHEMA,
            "feature_names": split["feature_names"],
            "parameters": _parameters(name, model),
            "decision_threshold": float(threshold),
            "class_mapping": CLASS_MAPPING,
            "score_is_probability": name == "xgboost",
            "score_is_calibrated": False,
            "missing_value_policy": MISSING_POLICIES[name],
            "model_file": filename,
            "model_payload_sha256": sha256_file(payload),
            "library_versions": {pkg: version(pkg) for pkg in (*_packages(name), "pandas")},
            "python_version": platform.python_version(),
            "split": split,
            "provenance": provenance,
        }
        manifest["artifact_id"] = _identifier(manifest)
        _validate_manifest(manifest)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        staged.rename(directory)
    return directory


@dataclass(frozen=True)
class FeatureBundle:
    estimator: Any
    manifest: dict

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(self.manifest["feature_names"])

    def input_matrix(self, rows: list[dict]) -> np.ndarray:
        """Validate JSON measurement values and restore trained column order."""
        names = self.feature_names
        expected = set(names)
        matrix = np.empty((len(rows), len(names)), dtype=np.float64)
        for idx, row in enumerate(rows):
            missing = expected - row.keys()
            unknown = row.keys() - expected
            if missing or unknown:
                raise ValueError(
                    f"Observation {idx + 1} feature schema mismatch. "
                    f"Missing: {sorted(missing)}. Unknown: {sorted(unknown)}."
                )
            for column, name in enumerate(names):
                value = row[name]
                if value is None:
                    # Both supported policies handle NaN using their fitted state.
                    matrix[idx, column] = np.nan
                elif type(value) in (int, float) and -FLOAT32_MAX <= value <= FLOAT32_MAX:
                    matrix[idx, column] = value
                else:
                    raise ValueError(
                        f"Observation {idx + 1} feature {name} must be a finite number "
                        "representable as float32, or null."
                    )
        return matrix

    def score(self, matrix: np.ndarray) -> np.ndarray:
        """Score a numeric matrix already arranged in the artifact's feature order."""
        scores = score_estimator(self.manifest["name"], self.estimator, matrix)
        if not np.isfinite(scores).all():
            raise RuntimeError("Feature model returned nonfinite scores")
        return scores


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _validate_manifest(manifest: dict) -> None:
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != SCHEMA_VERSION
            or manifest.get("feature_schema") != FEATURE_SCHEMA):
        raise ValueError("Unsupported feature artifact schema")
    name = manifest.get("name")
    if name not in MODEL_TYPES or manifest.get("model_file") != MODEL_FILES[name]:
        raise ValueError("Unknown feature model or unexpected payload filename")
    names = manifest.get("feature_names")
    if (not isinstance(names, list) or not names
            or any(not isinstance(key, str) or key not in COMPACT_FEATURES for key in names)
            or len(names) != len(set(names))):
        raise ValueError("Invalid ordered feature schema")
    threshold = manifest.get("decision_threshold")
    if (type(threshold) not in (int, float) or not math.isfinite(threshold)
            or manifest.get("class_mapping") != CLASS_MAPPING
            or manifest.get("score_is_probability") is not (name == "xgboost")
            or manifest.get("score_is_calibrated") is not False
            or manifest.get("missing_value_policy") != MISSING_POLICIES[name]):
        raise ValueError("Invalid feature model decision or preprocessing metadata")
    split = manifest.get("split")
    if (not isinstance(split, dict) or split.get("feature_names") != names
            or type(split.get("seed")) is not int or split["seed"] < 0):
        raise ValueError("Invalid feature model split")
    provenance = manifest.get("provenance")
    if (not isinstance(provenance, dict)
            or provenance.get("dataset_kind") not in ("observational", "synthetic")
            or not _is_digest(provenance.get("dataset_sha256"))
            or not _is_digest(provenance.get("source_split_sha256"))):
        raise ValueError("Invalid feature model provenance")
    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict) or parameters.get("n_jobs") != 1:
        raise ValueError("Invalid feature model parameters")
    if (not _is_digest(manifest.get("model_payload_sha256"))
            or manifest.get("artifact_id") != _identifier(
                {key: value for key, value in manifest.items() if key != "artifact_id"}
            )):
        raise ValueError("Feature artifact manifest checksum mismatch")


def load_feature_bundle(directory: Path) -> FeatureBundle:
    """Validate a compatible trusted bundle before deserializing its model."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    _validate_manifest(manifest)
    path = directory / manifest["model_file"]
    if sha256_file(path) != manifest["model_payload_sha256"]:
        raise ValueError("Feature model payload checksum mismatch")
    name = manifest["name"]
    versions = manifest.get("library_versions")
    python_version = manifest.get("python_version")
    if (not isinstance(python_version, str)
            or python_version.split(".")[:2] != platform.python_version().split(".")[:2]):
        raise ValueError("Feature model requires the Python major/minor used for training")
    for package in _packages(name):
        if not isinstance(versions, dict) or versions.get(package) != version(package):
            raise ValueError(
                f"Dependency version changed: {package}. Restore the locked training environment."
            )
    if name == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier(n_jobs=manifest["parameters"]["n_jobs"])
        model.load_model(path)
        # The pilot fits positional arrays. The exact column order is stored in the manifest.
        if model.n_classes_ != 2:
            raise ValueError("Expected a binary XGBoost feature model")
    else:
        import joblib
        from sklearn.ensemble import IsolationForest
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        model = joblib.load(path)
        if not isinstance(model, Pipeline) or [
            type(step) for _, step in model.steps
        ] != [SimpleImputer, StandardScaler, IsolationForest] or model.steps[0][1].strategy != "median":
            raise ValueError("Expected the fitted Isolation Forest preprocessing pipeline")
    if getattr(model, "n_features_in_", None) != len(manifest["feature_names"]):
        raise ValueError("Feature model payload width differs from its manifest")
    return FeatureBundle(model, manifest)
