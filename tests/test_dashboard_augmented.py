"""Synthetic-fixture checks for augmented observation provenance and leakage controls."""

from __future__ import annotations

import hashlib
import json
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


def test_submission_metrics_check_matrix_orientation_and_saved_values():
    from _cs523_submission_report import checked_rates, rates

    matrix = np.array([[42, 7, 6], [6, 13, 8], [0, 0, 13]])
    metrics = rates(matrix)
    assert metrics["precision"] == pytest.approx([42 / 48, 13 / 20, 13 / 27])
    assert metrics["recall"] == pytest.approx([42 / 55, 13 / 27, 1.0])
    assert metrics["f2"] == pytest.approx(65 / 79)
    saved = {
        "macro_f1": metrics["macro"], "partially_usable_f1": metrics["f1"][1],
        "not_usable_recall": 1.0, "not_usable_precision": 13 / 27,
        "false_rejection_rate_valid": 14 / 82,
    }
    assert checked_rates(matrix, saved)["false_rejected"] == 14
    with pytest.raises(ValueError, match="confirmed 95-row cohort"):
        rates(matrix.T)
    with pytest.raises(ValueError, match="false_rejection_rate_valid"):
        checked_rates(matrix, saved | {"false_rejection_rate_valid": 19 / 82})


def test_submission_manifest_rejects_mismatched_artifact(tmp_path):
    from _cs523_submission_report import build_publication

    dataset = tmp_path / "input.csv"
    dataset.write_bytes(b"fixture")
    benchmark = tmp_path / "augmented-reference"
    benchmark.mkdir()
    (benchmark / "dataset_audit.json").write_text("{}")
    manifest = {
        "datasets_sha256": {"augmented": hashlib.sha256(b"fixture").hexdigest()},
        "runs": {"augmented-reference": {"outputs_sha256": {"dataset_audit.json": "wrong"}}},
    }
    (tmp_path / "run_manifest.json").write_text(json.dumps(manifest))
    output = tmp_path / "report.md"
    with pytest.raises(ValueError, match="Artifact checksum mismatch"):
        build_publication(dataset, tmp_path, output)
    assert not output.exists()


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


def test_ambiguous_frequency_cannot_enter_confirmed_test(tmp_path):
    data = _fixture()
    ambiguous = data.iloc[[0] * 3].assign(
        observation_id=["khz", "range", "negative"],
        frequency=["10 kHz", "10–15 MHz", "-10 MHz"],
        feature_sha256=["kk", "rr", "nn"],
    )
    frame, _, _ = read_augmented(_save(tmp_path, pd.concat([data, ambiguous])))
    assert set(partitions(frame)["known"].observation_id) == {"a", "b", "c"}
    assert frame.loc[frame.observation_id.isin(ambiguous.observation_id), "numeric_mhz"].isna().all()


def test_augmented_schema_rejects_missing_fields_and_duplicate_headers(tmp_path):
    path = _save(tmp_path, _fixture().drop(columns="observation_id"))
    with pytest.raises(ValueError, match="missing required fields: .*observation_id"):
        read_augmented(path)

    path = _save(tmp_path, _fixture())
    data = path.read_text()
    path.write_text(data.replace("label_source,", "label,", 1))
    with pytest.raises(ValueError, match="Duplicate CSV column names"):
        read_augmented(path)


def test_training_only_reviewed_record_cannot_enter_primary(tmp_path):
    data = _fixture()
    data.loc[data.observation_id == "a", "training_only"] = True
    frame, _, _ = read_augmented(_save(tmp_path, data))
    with pytest.raises(ValueError, match="held-out records cannot be training-only"):
        partitions(frame)


def test_report_checks_input_checksum_and_exploratory_results(tmp_path, monkeypatch):
    import render_dashboard_augmented_report as report

    csv = _save(tmp_path, _fixture())
    audit = tmp_path / "dataset_audit.json"
    output = tmp_path / "publication" / "report.md"
    audit.write_text(json.dumps({"csv_sha256": "different"}))
    with pytest.raises(ValueError, match="checksum does not match"):
        report.render(csv, tmp_path, output, "fixture")

    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    audit.write_text(json.dumps({"csv_sha256": digest}))
    with pytest.raises(ValueError, match="published augmented CSV"):
        report.render(csv, tmp_path, output, "fixture")

    monkeypatch.setattr(report, "PUBLISHED_CSV_SHA256", digest)
    (tmp_path / "model_metrics.csv").write_text(f"scenario\n{PRIMARY}\n")
    with pytest.raises(ValueError, match="--include-exploratory"):
        report.render(csv, tmp_path, output, "fixture")
    assert not output.parent.exists()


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
