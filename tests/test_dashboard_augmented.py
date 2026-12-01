"""Synthetic-fixture checks for augmented observation provenance and leakage controls."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_dashboard_augmented import (
    EXPERIMENTAL,
    PRIMARY,
    augmentation_pool,
    partitions,
    read_augmented,
    select_oof_threshold,
    validate_no_primary_test_leakage,
)


def _fixture() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "observation_id": "a",
                "station": "A",
                "frequency": "10.000 MHz",
                "label": "usable",
                "label_source": "human",
                "feature_sha256": "aa",
                "feature__rms_native_mean": 1.0,
            },
            {
                "observation_id": "b",
                "station": "B",
                "frequency": "10 MHz",
                "label": "partially-usable",
                "label_source": "human",
                "feature_sha256": "bb",
                "feature__rms_native_mean": 0.3,
            },
            {
                "observation_id": "c",
                "station": "C",
                "frequency": "10 MHz",
                "label": "not-usable",
                "label_source": "human",
                "feature_sha256": "cc",
                "feature__rms_native_mean": 0.0,
            },
            {
                "observation_id": "x",
                "station": "OTHER",
                "frequency": "15 MHz",
                "label": "usable",
                "label_source": "human",
                "feature_sha256": "xx",
                "feature__rms_native_mean": 0.8,
            },
            {
                "observation_id": "i",
                "station": None,
                "frequency": None,
                "label": "not-usable",
                "label_source": "human-folder",
                "feature_sha256": "ii",
                "import_source_sha256": "ii-src",
                "feature__rms_native_mean": 0.0,
            },
            {
                "observation_id": None,
                "station": None,
                "frequency": None,
                "label": "not-usable",
                "label_source": "synthetic",
                "feature_sha256": "ss",
                "synthetic_id": "s1",
                "training_only": True,
                "synthetic_parent_observation_id": "i",
                "synthetic_parent_source_sha256": "ii-src",
                "feature__rms_native_mean": 0.0,
            },
            {
                "observation_id": None,
                "station": None,
                "frequency": None,
                "label": "not-usable",
                "label_source": "synthetic",
                "feature_sha256": "ss",
                "synthetic_id": "s2",
                "training_only": True,
                "feature__rms_native_mean": 0.0,
            },
            {
                "observation_id": None,
                "station": None,
                "frequency": None,
                "label": "partially-usable",
                "label_source": "synthetic",
                "feature_sha256": "uu",
                "synthetic_id": "s3",
                "training_only": True,
                "feature__rms_native_mean": 0.5,
            },
        ]
    )


def _save(tmp_path, df):
    df = df.copy()
    df["feature_version"] = "sqa-0.1"
    f = tmp_path / "toy.csv"
    df.to_csv(f, index=False)
    return f


def test_unknown_frequency_not_in_primary_test(tmp_path):
    df, _, _ = read_augmented(_save(tmp_path, _fixture()))
    parts = partitions(df)
    assert len(parts["known"]) == 3
    assert set(parts["known"].observation_id) == {"a", "b", "c"}
    assert len(parts["imported"]) == 1
    assert len(parts["synthetic"]) == 2  # duplicate synthetic fingerprints removed
    assert len(parts["unparented"]) == 1


def test_synthetic_cannot_be_test():
    data = _fixture()
    data["numeric_mhz"] = pd.to_numeric(data.frequency.astype("string").str.extract(r"(\d+)")[0])
    parts = partitions(data)
    assert not (parts["known"].label_source == "synthetic").any()


def test_missing_source_metadata_stays_unverified(tmp_path):
    df, _, _ = read_augmented(_save(tmp_path, _fixture()))
    assert df.loc[df.observation_id == "i", "numeric_mhz"].isna().all()


def test_reject_synthetic_not_training_only(tmp_path):
    d = _fixture()
    d.loc[d.synthetic_id == "s1", "training_only"] = False
    with pytest.raises(ValueError, match="training_only"):
        read_augmented(_save(tmp_path, d))


def test_parent_matching_excluded_from_known_test(tmp_path):
    d = _fixture()
    d.loc[d.synthetic_id == "s1", "synthetic_parent_observation_id"] = "a"
    d.loc[d.synthetic_id == "s1", "feature_sha256"] = "new-synthetic"
    df, _, _ = read_augmented(_save(tmp_path, d))
    parts = partitions(df)
    test = parts["known"].loc[parts["known"].observation_id == "a"]
    aug = augmentation_pool(parts, EXPERIMENTAL[1], test)
    assert "s1" not in set(aug.synthetic_id.dropna())


def test_overlap_id_is_rejected():
    a = _fixture().iloc[[0]].copy()
    with pytest.raises(AssertionError, match="observation IDs"):
        validate_no_primary_test_leakage(a, a)


def test_overlap_fingerprint_is_rejected():
    d = _fixture()
    d.loc[1, "feature_sha256"] = "aa"
    with pytest.raises(AssertionError, match="fingerprints"):
        validate_no_primary_test_leakage(d.iloc[[0]], d.iloc[[1]])


def test_imported_never_appended_to_primary(tmp_path):
    df, _, _ = read_augmented(_save(tmp_path, _fixture()))
    parts = partitions(df)
    assert augmentation_pool(parts, PRIMARY, parts["known"].iloc[[0]]).empty


def test_inner_threshold_is_training_only_and_finite():
    x = np.arange(40, dtype=float).reshape(20, 2)
    y = np.array([0] * 8 + [1] * 8 + [2] * 4)
    v = select_oof_threshold(x, y, "logistic", seed=9)
    assert np.isfinite(v) and 0.0 <= v <= 1.0
    assert v == select_oof_threshold(x, y, "logistic", seed=9)


def test_reject_unrecognized_label(tmp_path):
    d = _fixture()
    d.loc[0, "label"] = "good"
    with pytest.raises(ValueError, match="three-class"):
        read_augmented(_save(tmp_path, d))
