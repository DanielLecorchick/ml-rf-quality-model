"""Source identity and dashboard reconciliation for audited PSWS ZIPs."""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np


def utc_time(value: str) -> datetime:
    # PSWS dashboard strings without a timezone are UTC.
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


@dataclass(frozen=True)
class ObservationSource:
    archive_sha256: str
    root: str
    station_id: str
    physical_site: str
    station_name: str
    observation_id: str
    start_utc: str
    end_utc: str
    frequency_mhz: float
    sample_rate_hz: float
    metadata_frequency_unit: str
    instrument_type: str
    observation_source: str
    site_source: str

    def validate(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{64}", self.archive_sha256):
            raise ValueError("Expected an archive SHA-256 in the observation map")
        root = PurePosixPath(self.root)
        if root.is_absolute() or ".." in root.parts or root.as_posix() != self.root:
            raise ValueError(f"Invalid archive-relative observation root: {self.root}")
        if not re.fullmatch(r"[SN]\d{6,}", self.station_id):
            raise ValueError(f"Invalid PSWS station ID: {self.station_id}")
        if not re.fullmatch(r"[1-9]\d*", self.observation_id):
            raise ValueError(f"Invalid original observation ID: {self.observation_id}")
        if not all(value.strip() for value in (
            self.physical_site, self.station_name, self.instrument_type,
            self.observation_source, self.site_source,
        )):
            raise ValueError("Observation identity, physical site and source references are required")
        if utc_time(self.start_utc) > utc_time(self.end_utc):
            raise ValueError("Observation end precedes the start")
        if (not math.isfinite(self.frequency_mhz) or self.frequency_mhz <= 0
                or not math.isfinite(self.sample_rate_hz) or self.sample_rate_hz <= 0):
            raise ValueError("Frequency and sample rate must be positive and finite")
        if self.metadata_frequency_unit not in ("MHz", "Hz"):
            raise ValueError("metadata_frequency_unit must be MHz or Hz")


def load_observation_map(path: Path) -> dict[tuple[str, str], ObservationSource]:
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Duplicate field in observation map")
        return fields

    entries = json.loads(path.read_text(), object_pairs_hook=unique_fields)
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty observation map array")
    result = {}
    ids = set()
    sites = {}
    for entry in entries:
        try:
            record = ObservationSource(**entry)
            record.validate()
        except (TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid observation map record: {exc}") from exc
        key = (record.archive_sha256, record.root)
        if key in result or record.observation_id in ids:
            raise ValueError(f"Duplicate archive root or original observation ID: {record.observation_id}")
        if sites.setdefault(record.station_id, record.physical_site) != record.physical_site:
            raise ValueError(f"Conflicting physical sites for {record.station_id}")
        result[key] = record
        ids.add(record.observation_id)
    return result


def read_csv_table(path: Path, required: set[str]) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not required.issubset(fields):
            raise ValueError(f"Invalid CSV header in {path}; required fields are {sorted(required)}")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f"Inconsistent CSV column count in {path}")
        return fields, rows


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    _, rows = read_csv_table(path, required)
    return [{k: v.strip() for k, v in row.items()} for row in rows]


def load_dashboard(path: Path) -> dict[str, list[dict[str, str]]]:
    rows = read_csv(path, {"observation_id", "station", "start", "end", "frequency", "instrument_type"})
    result: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if not row["observation_id"]:
            raise ValueError("Dashboard contains a blank observation ID")
        result.setdefault(row["observation_id"], []).append(row)
    return result


def reconcile(source: ObservationSource, dashboard: dict | None) -> dict:
    if dashboard is None:
        return {"status": "dashboard_unavailable"}
    rows = dashboard.get(source.observation_id, [])
    if not rows:
        return {"status": "no_dashboard_match"}
    if len(rows) != 1:
        return {"status": "ambiguous_dashboard_id", "candidate_count": len(rows)}
    row = rows[0]
    frequency = re.fullmatch(r"(\d+(?:\.\d+)?)\s+MHz", row["frequency"], re.I)

    def same_time(field: str, source_time: str) -> bool:
        try:
            return utc_time(row[field]) == utc_time(source_time)
        except ValueError:
            return False

    checks = {
        "station": row["station"].casefold() == source.station_name.casefold(),
        "start": same_time("start", source.start_utc),
        "end": same_time("end", source.end_utc),
        "frequency": frequency is not None and math.isclose(
            float(frequency[1]), source.frequency_mhz, rel_tol=0, abs_tol=1e-6,
        ),
        "instrument_type": row["instrument_type"].casefold() == source.instrument_type.casefold(),
    }
    return {
        "status": "matched" if all(checks.values()) else "dashboard_mismatch",
        "observation_id": row["observation_id"],
        "station_pk": row.get("station_pk"),
        "checked_fields": checks,
        "observation_label": row.get("label") or None,
        "observation_label_source": row.get("label_source") or None,
        "observation_feature_sha256": row.get("feature_sha256") or None,
    }


def digital_frequency(reader, channel: str, bounds: tuple[int, int], unit: str) -> float:
    metadata = reader.get_digital_metadata(channel).read(bounds[0], bounds[1] - 1, method="ffill")
    if not metadata or min(metadata) > bounds[0]:
        raise ValueError("Digital Metadata does not cover the first recorded sample")
    frequencies = []
    for entry in metadata.values():
        values = np.asarray(entry.get("center_frequencies"), dtype=float)
        if values.size != 1 or not np.isfinite(values).all() or values.item() <= 0:
            raise ValueError("Missing or ambiguous Digital Metadata center frequency")
        frequencies.append(values.item() / (1e6 if unit == "Hz" else 1))
    if not np.allclose(frequencies, frequencies[0], rtol=0, atol=1e-6):
        raise ValueError("Digital Metadata center frequency changes within the observation")
    return frequencies[0]
