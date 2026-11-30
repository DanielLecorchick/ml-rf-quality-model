"""PSWS ingest checks with generated Digital RF and an opt-in real archive."""

import csv
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from rf_quality.cli import main
from rf_quality.dataset import WindowDataset
from rf_quality.features import FEATURE_NAMES, extract_features
from rf_quality.ingestion.psws_audit import build_audited_dataset
from rf_quality.ingestion.window_review import MANIFEST, SCHEMA, V1_IDENTITY
from rf_quality.labels import create_label_template
from rf_quality.provenance import sha256_file

PROJECT = Path(__file__).resolve().parents[1]
OBSERVATION_MAP = PROJECT / "configs/psws-w7lux-185810.json"
ARCHIVE_NAME = "S000068_2026-10-01_2026-10-01_ed56d63d2ac8.zip"


@pytest.fixture
def generated_archive(tmp_path):
    drf = pytest.importorskip("digital_rf")
    record = json.loads(OBSERVATION_MAP.read_text())[0]
    root = tmp_path / "inputs"
    channel = root / record["root"] / "ch0"
    metadata = channel / "metadata"
    metadata.mkdir(parents=True)
    start = 17_908_128_000
    vector = np.exp(np.arange(20, dtype=np.float32) * np.complex64(0.35j))
    writer = drf.DigitalRFWriter(
        str(channel), "<f4", 3600, 1000, start, 10, 1, is_continuous=False,
        marching_periods=False,
    )
    writer.rf_write(vector[:10])
    writer.rf_write(vector[10:], next_sample=20)
    writer.close()
    drf.DigitalMetadataWriter(str(metadata), 3600, 60, 10, 1, "metadata").write(
        start, {"center_frequencies": np.array([10.0])},
    )
    archive = tmp_path / "generated.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for path in sorted(root.rglob("*.h5")):
            handle.write(path, path.relative_to(root))
    record["archive_sha256"] = sha256_file(archive)
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps([record]))
    dashboard = tmp_path / "dashboard.csv"
    dashboard.write_text(
        "observation_id,station,start,end,frequency,instrument_type,label\n"
        "185810,W7LUX,2026-10-01 00:00:00,2026-10-01 23:59:00,10 MHz,Grape 1 DRF,usable\n"
    )
    return archive, mapping, dashboard, vector


def test_review_roundtrip_and_input_rejection(generated_archive, tmp_path):
    archive, mapping, dashboard, vector = generated_archive
    seed = tmp_path / "seed"
    args = ["psws-build", "--archive", str(archive), "--observation-map", str(mapping),
            "--dashboard", str(dashboard), "--seconds", "1", "--stride-seconds", "1"]
    assert main([*args, "--out", str(seed)]) == 0
    report = json.loads((seed / "qc_report.json").read_text())
    assert report["label_counts"] == {"-1": 2, "0": 0, "1": 0}
    assert report["observations"][0]["sample_gaps"][0]["sample_count"] == 10
    assert report["window_rejection_counts"] == {"missing_samples": 1}
    dataset = WindowDataset.load(seed / "windows.npz")
    reconstructed = dataset.signals[:, 0] + 1j * dataset.signals[:, 1]
    np.testing.assert_array_equal(reconstructed, vector.reshape(2, 10))

    reviews = tmp_path / "reviews.csv"
    create_label_template(dataset, reviews)
    with reviews.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    records[0].update(label="1", reviewer="test-reviewer", reviewed_at_utc="2026-10-02T00:00:00Z",
                      reason="Test fixture decision")

    def write_reviews():
        with reviews.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    write_reviews()
    reviewed = tmp_path / "reviewed"
    assert main([*args, "--reviews", str(reviews), "--out", str(reviewed)]) == 0
    saved = WindowDataset.load(reviewed / "windows.npz")
    assert saved.labels.tolist() == [1, -1]
    np.testing.assert_array_equal(saved.features, dataset.features)
    records[0]["iq_sha256"] = "0" * 64
    write_reviews()
    rejected = tmp_path / "rejected"
    assert main([*args, "--reviews", str(reviews), "--out", str(rejected)]) == 1
    assert not (rejected / "windows.npz").exists()
    assert "I/Q checksum mismatch" in (rejected / "qc_report.json").read_text()


def test_versioned_reviews_validate_and_keep_independent_decisions(generated_archive, tmp_path):
    archive, mapping, dashboard, _ = generated_archive
    args = ["psws-build", "--archive", str(archive), "--observation-map", str(mapping),
            "--dashboard", str(dashboard), "--seconds", "1", "--stride-seconds", "1"]
    seed = tmp_path / "seed"
    assert main([*args, "--out", str(seed)]) == 0
    manifest = json.loads((seed / MANIFEST).read_text())
    assert manifest["schema_version"] == SCHEMA
    for name, digest in manifest["artifacts"].items():
        assert sha256_file(seed / name) == digest
    first, second = json.loads((seed / "windows.json").read_text())

    def review(window, label, reviewer):
        return {field: window[field] for field in V1_IDENTITY} | {
            "schema_version": SCHEMA, "review_status": "reviewed", "label_source": "human",
            "label": label, "reviewer": reviewer, "reviewed_at_utc": "2026-10-02T00:00:00Z",
            "reason": "Test-only", "reviewer_notes": "Notes, including\na new line",
        }

    def write(path, *rows):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(alice))
            writer.writeheader()
            writer.writerows(rows)

    alice = review(first, "usable", "Alice")
    left, right = tmp_path / "alice.csv", tmp_path / "bob.csv"
    write(left, alice, review(second, "uncertain", "Alice"))
    write(right, review(first, "uncertain", "Bob"))
    conflicted = tmp_path / "conflicted"
    assert main([*args, "--reviews", str(left), "--reviews", str(right), "--out", str(conflicted)]) == 0
    qc = json.loads((conflicted / "qc_report.json").read_text())
    assert qc["window_reviews"] == {
        "window_counts": {"reviewed": 0, "unreviewed": 0, "uncertain": 1, "conflicting": 1},
        "conflicting_window_ids": [first["window_id"]],
    }
    assert qc["label_counts"] == {"-1": 2, "0": 0, "1": 0}
    rows = json.loads((conflicted / "windows.json").read_text())
    assert [row["decision"] for row in rows[0]["reviews"]] == ["usable", "uncertain"]
    assert (seed / "window_gaps.csv").read_bytes() == (conflicted / "window_gaps.csv").read_bytes()
    assert (seed / "windows.npz").read_bytes() == (conflicted / "windows.npz").read_bytes()

    write(left)
    empty = tmp_path / "empty"
    assert main([*args, "--reviews", str(left), "--out", str(empty)]) == 0
    qc = json.loads((empty / "qc_report.json").read_text())
    assert qc["window_reviews"]["window_counts"]["unreviewed"] == 2
    assert qc["status"] == "ready_for_review"

    write(left, alice)
    for index, (field, value, match) in enumerate([
        ("window_id", f'{alice["window_id"]} ', "Unknown reviewed window"),
        ("observation_id", "185811", "identity or I/Q checksum mismatch"),
        ("iq_sha256", "0" * 64, "identity or I/Q checksum mismatch"),
        ("archive_sha256", "0" * 64, "identity or I/Q checksum mismatch"),
        ("sample_index", 1, "identity or I/Q checksum mismatch"),
        ("label", "1", "Invalid v1 review"),
        ("label", "", "Invalid v1 review"),
        ("schema_version", "future", "Invalid v1 review"),
        ("reviewer", " ", "needs a reviewer"),
        ("reviewed_at_utc", "2026-10-02T00:00:00+01:00", "needs a reviewer"),
    ]):
        write(right, {**alice, field: value})
        out = tmp_path / f"bad-{index}-{field}"
        assert main([*args, "--reviews", str(right), "--out", str(out)]) == 1
        assert match in (out / "qc_report.json").read_text()
        assert not (out / MANIFEST).exists()
    write(right, review(first, "poor", " alice "))
    out = tmp_path / "duplicate"
    assert main([*args, "--reviews", str(left), "--reviews", str(right), "--out", str(out)]) == 1
    assert "Duplicate review" in (out / "qc_report.json").read_text()


@pytest.mark.parametrize("repeat_row", [True, False])
def test_reject_conflicting_dashboard(generated_archive, tmp_path, repeat_row):
    archive, mapping, dashboard, _ = generated_archive
    if repeat_row:
        with dashboard.open("a") as handle:
            handle.write(dashboard.read_text().splitlines()[-1] + "\n")
    else:
        dashboard.write_text(dashboard.read_text().replace("10 MHz", "5 MHz"))
    report = build_audited_dataset([archive], mapping, tmp_path / "qc", dashboard=dashboard)
    assert report["status"] == "failed"
    expected = "ambiguous_dashboard_id" if repeat_row else "dashboard_mismatch"
    assert report["observations"][0]["dashboard"]["status"] == expected
    assert not (tmp_path / "qc" / "windows.npz").exists()


def test_real_psws_w7lux_185810(tmp_path):
    pytest.importorskip("digital_rf")
    provided = os.environ.get("PSWS_TEST_ARCHIVE")
    archive = Path(provided) if provided else PROJECT / "data/raw" / ARCHIVE_NAME
    if not provided and not archive.is_file():
        pytest.skip("W7LUX PSWS archive unavailable; see docs/PSWS_INGESTION.md")
    assert archive.is_file(), f"PSWS_TEST_ARCHIVE does not exist: {archive}"
    dashboard = PROJECT / "data/processed/training_dataset.csv"
    if not dashboard.is_file():
        dashboard = None
    out = tmp_path / "real"
    report = build_audited_dataset([archive], OBSERVATION_MAP, out, dashboard=dashboard)
    assert report["status"] == "ready_for_review", report["errors"]
    observation, = report["observations"]
    assert observation["observation_id"] == "185810"
    assert observation["dashboard"]["status"] == ("matched" if dashboard else "dashboard_unavailable")
    assert observation["recorded_sample_count"] == 862_028
    assert observation["missing_sample_count"] == 1_378
    assert observation["stop_sample_exclusive"] == 17_908_991_579
    assert report["window_rejection_counts"] == {"missing_samples": 4}
    dataset = WindowDataset.load(out / "windows.npz")
    assert dataset.signals.shape == (1435, 2, 600)
    assert dataset.signals.dtype == dataset.features.dtype == np.float32
    assert dataset.feature_names == FEATURE_NAMES
    assert np.all(dataset.labels == -1)
    assert np.any(dataset.signals[:, 1])
    np.testing.assert_array_equal(dataset.features, np.stack([extract_features(iq) for iq in dataset.signals]))
