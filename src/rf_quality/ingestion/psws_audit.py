"""Build model-ready I/Q windows with traceable PSWS identity and review evidence."""

from __future__ import annotations

import csv
import json
import math
import re
import tempfile
import zipfile
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..dataset import WindowDataset, assemble_windows
from ..features import FEATURE_NAMES
from ..provenance import sha256_file, sha256_float32
from .archives import extract_observation_archives
from .digital_rf_reader import (
    DRFWindow,
    channel_bounds,
    find_observation_roots,
    open_channel,
    read_windows,
    sample_rate,
    window_samples,
)
from .psws_client import verify_download
from .psws_metadata import (
    ObservationSource,
    digital_frequency,
    load_dashboard,
    load_observation_map,
    reconcile,
    utc_time,
)
from .window_review import ARTIFACTS, MANIFEST, SCHEMA, TARGETS, apply_window_reviews

INPUT_ERRORS = (OSError, ValueError, RuntimeError, KeyError, csv.Error, zipfile.BadZipFile)
GAP_FIELDS = ["station_id", "observation_id", "sample_index", "sample_count",
              "sample_rate_hz", "timestamp_unix", "reason"]


def _input(path: Path) -> dict:
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _coverage(reader, channel: str, bounds: tuple[int, int], rate: float) -> dict:
    start, stop = bounds
    blocks = reader.get_continuous_blocks(start, stop - 1, channel)
    cursor = start
    gaps = []
    recorded = 0
    for first, count in sorted(blocks.items()):
        first, count = int(first), int(count)
        if first < cursor or count <= 0 or first + count > stop:
            raise ValueError("Invalid or overlapping Digital RF continuous blocks")
        if first > cursor:
            gaps.append({
                "start_sample": cursor, "stop_sample_exclusive": first, "sample_count": first - cursor,
                "start_utc": datetime.fromtimestamp(cursor / rate, timezone.utc).isoformat(),
                "stop_utc_exclusive": datetime.fromtimestamp(first / rate, timezone.utc).isoformat(),
                "duration_seconds": (first - cursor) / rate,
            })
        recorded += count
        cursor = first + count
    if not recorded or (gaps and gaps[0]["start_sample"] == start) or cursor != stop:
        raise ValueError("Digital RF bounds disagree with the continuous block index")
    return {"span_sample_count": stop - start, "recorded_sample_count": recorded,
            "missing_sample_count": stop - start - recorded, "sample_gaps": gaps}


def _check_identity(source: ObservationSource, root: Path, query: dict) -> None:
    start = utc_time(source.start_utc)
    station_ids = set(re.findall(r"(?<![A-Za-z0-9])[SN]\d{6,}(?![A-Za-z0-9])", source.root))
    if station_ids and station_ids != {source.station_id}:
        raise ValueError("Station ID in the ZIP path disagrees with the observation map")
    if root.name != start.strftime("OBS%Y-%m-%dT%H-%M"):
        raise ValueError("Digital RF observation directory disagrees with the mapped UTC start")
    if "station_id" in query and query["station_id"] != source.station_id:
        raise ValueError("Download query station disagrees with the observation map")
    if "frequency" in query and not _same_frequency(query["frequency"], source.frequency_mhz):
        raise ValueError("Download query frequency disagrees with the observation map")
    if query and not (query["start_date"] <= start.date().isoformat() <= query["end_date"]):
        raise ValueError("Download query dates disagree with the observation map")


def _same_frequency(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=0, abs_tol=1e-6)


def _inspect(root: Path, channel: str, source: ObservationSource, query: dict, entry: dict):
    _check_identity(source, root, query)
    reader = open_channel(root, channel)
    properties = reader.get_properties(channel)
    if properties.get("epoch") != "1970-01-01T00:00:00Z":
        raise ValueError("Expected the Digital RF UTC Unix epoch")
    bounds = channel_bounds(reader, channel)
    rate = sample_rate(reader, channel)
    entry.update({"actual_sample_rate_hz": rate, "first_sample": bounds[0],
                  "stop_sample_exclusive": bounds[1]})
    first = datetime.fromtimestamp(bounds[0] / rate, timezone.utc)
    last = datetime.fromtimestamp((bounds[1] - 1) / rate, timezone.utc)
    nominal_start, nominal_end = utc_time(source.start_utc), utc_time(source.end_utc)
    entry.update({"first_sample_utc": first.isoformat(), "last_sample_utc": last.isoformat(),
                  "start_offset_seconds": (first - nominal_start).total_seconds()})
    # The source records end times at minute precision, including the last reported minute.
    if first < nominal_start or last >= nominal_end + timedelta(minutes=1):
        raise ValueError("Digital RF sample timestamps fall outside the mapped observation")
    if rate != source.sample_rate_hz:
        raise ValueError("Digital RF sample rate disagrees with the observation map")
    frequency = digital_frequency(reader, channel, bounds, source.metadata_frequency_unit)
    entry["actual_frequency_mhz"] = frequency
    if not _same_frequency(frequency, source.frequency_mhz):
        raise ValueError("Digital RF center frequency disagrees with the observation map")
    entry.update(_coverage(reader, channel, bounds, rate))
    return reader, bounds, rate


def _read_archive(
    archive: Path, mapping: dict, dashboard: dict | None, settings: dict, report: dict,
    windows: list[DRFWindow], rejected: list[dict],
) -> None:
    source = _input(archive)
    digest = source["sha256"]
    if any(previous["sha256"] == digest for previous in report["archives"]):
        raise ValueError(f"Duplicate archive bytes: {archive.name}")
    report["archives"].append(source)
    if archive.with_suffix(".json").exists():
        source["download_manifest"] = _input(archive.with_suffix(".json"))
        source["download"] = verify_download(archive, sha256=digest)
    else:
        report["flags"].append(f"Download manifest unavailable for {archive.name}")

    channel = settings["channel"]
    with tempfile.TemporaryDirectory(prefix="psws-drf-") as staging:
        base = Path(staging)
        extract_observation_archives(archive, base)
        roots = find_observation_roots(base, channel)
        if not roots:
            raise ValueError(f"No Digital RF roots for {channel!r} in {archive.name}")
        root_names = {root.relative_to(base).as_posix() for root in roots}
        missing = sorted(name for sha, name in mapping if sha == digest and name not in root_names)
        if missing:
            report["errors"].append(f"Mapped roots missing from {archive.name}: {missing}")
        for root in roots:
            name = root.relative_to(base).as_posix()
            entry = {"archive_sha256": digest, "root": name, "channel": channel,
                     "observation_id": None, "generated_windows": 0}
            report["observations"].append(entry)
            try:
                entry["files"] = [_input(path) | {"file": path.relative_to(root).as_posix()}
                                  for path in sorted((root / channel).rglob("*")) if path.is_file()]
                record = mapping.get((digest, name))
                if record is None:
                    raise ValueError("No source identity matches this archive checksum and root")
                entry.update(asdict(record))
                entry["date_utc"] = utc_time(record.start_utc).date().isoformat()
                entry["dashboard"] = reconcile(record, dashboard)
                status = entry["dashboard"]["status"]
                if status in {"ambiguous_dashboard_id", "dashboard_mismatch"}:
                    raise ValueError(f"Dashboard reconciliation failed: {status}")
                if status != "matched":
                    report["flags"].append(f"Observation {record.observation_id}: {status}")
                reader, bounds, rate = _inspect(
                    root, channel, record, source.get("download", {}).get("params", {}), entry,
                )
                if windows and rate != windows[0].sample_rate_hz:
                    raise ValueError("Mixed sample rates require separate datasets")
                length, stride = window_samples(rate, settings["seconds"], settings["stride_seconds"])
                candidates = len(range(bounds[0], bounds[1] - length + 1, stride))
                before, skipped = len(windows), len(rejected)
                windows.extend(read_windows(
                    reader, channel, bounds, rate, length, stride, record.station_id,
                    record.observation_id, max_windows=settings["max_windows"] - before,
                    on_gap=rejected.append, id_prefix=f"psws:{record.observation_id}:{channel}:{length}",
                ))
                generated, failed = len(windows) - before, len(rejected) - skipped
                for item in rejected[skipped:]:
                    start = item["sample_index"]
                    stop = start + length
                    item["kind"] = "missing_samples" if any(
                        gap["start_sample"] < stop and start < gap["stop_sample_exclusive"]
                        for gap in entry["sample_gaps"]
                    ) else "unreadable_iq"
                entry.update({"window_sample_count": length, "stride_sample_count": stride,
                              "candidate_windows": candidates, "generated_windows": generated,
                              "rejected_windows": failed, "unexamined_windows": candidates - generated - failed})
                if not candidates:
                    report["flags"].append(f"Observation {record.observation_id} is shorter than one window")
                if candidates and not generated and failed == candidates:
                    report["errors"].append(f"Observation {record.observation_id} has no readable windows")
            except INPUT_ERRORS as exc:
                entry["error"] = str(exc)
                report["errors"].append(f"{archive.name}/{name}: {exc}")


def _write_dataset(out: Path, windows: list[DRFWindow], report: dict, reviews: list[Path]) -> None:
    dataset = assemble_windows(
        [w.iq for w in windows], [w.station_id for w in windows], [w.observation_id for w in windows],
        [w.window_id for w in windows], origin="psws",
        feature_workers=report["settings"]["feature_workers"], timestamps=[w.timestamp_unix for w in windows],
    )
    dataset.validate()
    if (dataset.feature_names != FEATURE_NAMES or dataset.signals.dtype != np.float32
            or dataset.features.dtype != np.float32
            or len({w.sample_rate_hz for w in windows}) != 1):
        raise ValueError("I/Q and feature arrays disagree with the window model schema")
    sources = {entry["observation_id"]: entry for entry in report["observations"]}
    rows = [{
        "window_id": w.window_id, "station_id": w.station_id, "observation_id": w.observation_id,
        **{key: sources[w.observation_id][key] for key in (
            "physical_site", "station_name", "archive_sha256", "channel",
        )},
        "subchannel": 0, "sample_index": w.sample_index,
        "sample_count": w.iq.shape[1], "sample_rate_hz": w.sample_rate_hz,
        "timestamp_unix": w.timestamp_unix, "iq_sha256": sha256_float32(w.iq),
        "features_sha256": sha256_float32(feature), "label": -1,
    } for w, feature in zip(windows, dataset.features, strict=True)]
    report["window_reviews"] = apply_window_reviews(dataset, rows, reviews)
    _write_json(out / "windows.json", rows)
    with tempfile.TemporaryDirectory(dir=out) as staging:
        temporary = dataset.save(Path(staging) / "windows.npz")
        reloaded = WindowDataset.load(temporary)
        for field in ("signals", "features", "labels", "station_ids", "observation_ids", "window_ids", "timestamps"):
            if not np.array_equal(getattr(dataset, field), getattr(reloaded, field)):
                raise ValueError(f"Saved dataset round-trip mismatch: {field}")
        if reloaded.feature_names != FEATURE_NAMES:
            raise ValueError("Saved dataset feature names disagree with the window schema")
        temporary.replace(out / "windows.npz")
    report["schema"] = {
        "iq_shape": list(dataset.signals.shape), "iq_dtype": str(dataset.signals.dtype), "iq_order": ["I", "Q"],
        "feature_shape": list(dataset.features.shape), "feature_dtype": str(dataset.features.dtype),
        "feature_names": list(FEATURE_NAMES), "sample_rate_hz": windows[0].sample_rate_hz,
        "iq_values_sha256": sha256_float32(dataset.signals),
        "feature_values_sha256": sha256_float32(dataset.features),
    }
    report["label_counts"] = {str(label): int(np.count_nonzero(dataset.labels == label)) for label in (-1, 0, 1)}
    report["all_zero_windows"] = int(np.count_nonzero(~np.any(dataset.signals, axis=(1, 2))))
    report["outputs"] = [_input(out / name) for name in ("windows.npz", "windows.json")]


def build_audited_dataset(
    archives: list[Path], observation_map: Path, out: Path, *, dashboard: Path | None = None,
    reviews: Path | list[Path] | None = None, channel: str = "ch0", seconds: float = 60,
    stride_seconds: float = 60, max_windows: int = 5000, feature_workers: int = 1,
) -> dict:
    """Write an audited run to a new directory, including QC when input validation fails."""
    out.mkdir(parents=True, exist_ok=False)
    review_paths = [reviews] if isinstance(reviews, Path) else reviews or []
    settings = {"channel": channel, "seconds": seconds, "stride_seconds": stride_seconds,
                "max_windows": max_windows, "feature_workers": feature_workers}
    report = {"schema_version": 1, "settings": settings.copy(), "archives": [], "observations": [],
              "errors": [], "flags": [], "label_policy": "direct_window_review_only"}
    windows: list[DRFWindow] = []
    rejected: list[dict] = []
    dashboard_rows = None
    try:
        if (not archives or not re.fullmatch(r"[\w-]+", channel) or max_windows < 1
                or feature_workers < 1 or not math.isfinite(seconds) or not math.isfinite(stride_seconds)
                or seconds <= 0 or stride_seconds <= 0):
            raise ValueError("Invalid archive, channel, window, stride, limit or worker arguments")
        report["versions"] = {name: version(name) for name in ("digital-rf", "numpy", "scipy", "h5py")}
        if feature_workers > 1:
            report["versions"]["dask"] = version("dask")
        report["inputs"] = {name: _input(path) if path is not None else None for name, path in (
            ("observation_map", observation_map), ("dashboard", dashboard),
        )}
        report["inputs"]["window_reviews"] = [_input(path) for path in review_paths]
        mapping = load_observation_map(observation_map)
        dashboard_rows = load_dashboard(dashboard) if dashboard is not None else None
        for archive in archives:
            try:
                _read_archive(archive, mapping, dashboard_rows, settings, report, windows, rejected)
            except INPUT_ERRORS as exc:
                report["errors"].append(f"{archive.name}: {exc}")
        if not windows:
            report["errors"].append("No readable, source-verified windows")
        if not report["errors"]:
            _write_dataset(out, windows, report, review_paths)
    except INPUT_ERRORS as exc:
        report["errors"].append(str(exc))

    counts = Counter(obs.get("dashboard", {}).get("status", "unresolved") for obs in report["observations"])
    report["dashboard_reconciliation_counts"] = dict(sorted(counts.items()))
    if dashboard_rows is not None:
        matched = {obs["observation_id"] for obs in report["observations"]
                   if obs.get("dashboard", {}).get("status") == "matched" and "error" not in obs}
        report["dashboard_ids_without_verified_archive"] = sorted(dashboard_rows.keys() - matched)
    report["generated_windows"] = len(windows)
    report["rejected_windows"] = len(rejected)
    report["unexamined_windows"] = sum(obs.get("unexamined_windows", 0) for obs in report["observations"])
    report["window_rejection_counts"] = dict(Counter(item["kind"] for item in rejected))
    if report["errors"]:
        report["status"] = "failed"
    else:
        unreviewed = report["window_reviews"]["window_counts"]["unreviewed"]
        report["status"] = "reviewed" if unreviewed < len(windows) else "ready_for_review"
    with (out / "window_gaps.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*GAP_FIELDS, "kind"])
        writer.writeheader()
        writer.writerows(rejected)
    report.setdefault("outputs", []).append(_input(out / "window_gaps.csv"))
    if not math.isfinite(seconds) or not math.isfinite(stride_seconds):
        report["settings"].update(seconds=str(seconds), stride_seconds=str(stride_seconds))
    _write_json(out / "qc_report.json", report)
    if not report["errors"]:
        # Publish the manifest last so a review client sees only complete runs.
        with tempfile.TemporaryDirectory(dir=out) as staging:
            manifest = Path(staging) / MANIFEST
            _write_json(manifest, {
                "schema_version": SCHEMA, "producer": "rf-quality psws-build",
                "label_targets": TARGETS,
                "artifacts": {name: sha256_file(out / name) for name in ARTIFACTS},
            })
            manifest.replace(out / MANIFEST)
    return report
