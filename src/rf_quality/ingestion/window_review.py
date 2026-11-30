"""The audited PSWS window-review contract and direct review import."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from ..dataset import WindowDataset
from ..provenance import sha256_file
from .psws_metadata import read_csv_table

SCHEMA = "psws-window-review-v1"
MANIFEST = "window_review_manifest.json"
ARTIFACTS = ("windows.json", "windows.npz", "qc_report.json", "window_gaps.csv")
IDENTITY = ("window_id", "observation_id", "station_id", "iq_sha256")
V1_IDENTITY = (*IDENTITY, "station_name", "physical_site", "channel", "subchannel",
               "sample_index", "sample_count", "archive_sha256")
REVIEW_FIELDS = {"label", "reviewer", "reviewed_at_utc", "reason", "reviewer_notes"}
V1_FIELDS = {"schema_version", "review_status", "label_source", *V1_IDENTITY, *REVIEW_FIELDS}
TARGETS = {"usable": 0, "poor": 1, "uncertain": -1}
LEGACY_LABELS = {"0": "usable", "1": "poor"}


def _validate_provenance(review: dict, key: str) -> None:
    try:
        when = datetime.fromisoformat(review["reviewed_at_utc"])
    except ValueError as exc:
        raise ValueError(f"Missing or invalid UTC review timestamp: {key}") from exc
    if (not review["reviewer"] or when.utcoffset() != timedelta(0)
            or not (review["reason"].strip() or review["reviewer_notes"].strip())):
        raise ValueError(f"Window review needs a reviewer, UTC timestamp and rationale: {key}")


def _read_reviews(paths: list[Path], by_id: dict) -> dict:
    decisions = defaultdict(dict)
    for path in paths:
        fields, reviews = read_csv_table(path, {*IDENTITY, *REVIEW_FIELDS})
        digest = sha256_file(path)
        versioned = bool({"schema_version", "review_status", "label_source"}.intersection(fields))
        if versioned and (missing := V1_FIELDS.difference(fields)):
            raise ValueError(f"Missing v1 window review fields in {path.name}: {sorted(missing)}")
        legacy_seen = set()
        legacy_binary = False
        for review in reviews:
            key = review["window_id"]
            if key not in by_id:
                raise ValueError(f"Unknown reviewed window: {key!r}")
            window = by_id[key]
            identity = V1_IDENTITY if versioned else IDENTITY
            if any(review[field] != str(window[field]) for field in identity):
                raise ValueError(f"Review identity or I/Q checksum mismatch: {key}")
            label = review["label"]
            if versioned:
                if (review["schema_version"] != SCHEMA or review["review_status"] != "reviewed"
                        or review["label_source"] != "human" or label not in TARGETS):
                    raise ValueError(f"Invalid v1 review status, source, schema or label: {key}")
            else:
                if key in legacy_seen:
                    raise ValueError(f"Duplicate window in legacy review CSV {path.name}: {key}")
                legacy_seen.add(key)
                label = label.strip()
                if not label:  # A blank template row is not a decision.
                    continue
                if label not in LEGACY_LABELS:
                    raise ValueError(f"Expected blank, 0 or 1 for legacy window review {key}")
                label = LEGACY_LABELS[label]
                legacy_binary = True
            reviewer = review["reviewer"].strip()
            review["reviewer"] = reviewer
            _validate_provenance(review, key)
            if reviewer.casefold() in decisions[key]:
                raise ValueError(f"Duplicate review for {key} by {reviewer!r}")
            decisions[key][reviewer.casefold()] = {
                **review, "decision": label, "input_file": path.name, "input_sha256": digest,
            }
        if not versioned and not legacy_binary:
            raise ValueError("Legacy review CSV contains no accepted binary window decisions")
    return decisions


def apply_window_reviews(dataset: WindowDataset, rows: list[dict], paths: list[Path]) -> dict:
    """Resolve independent reviews without letting file or row order pick a label."""
    decisions = _read_reviews(paths, {row["window_id"]: row for row in rows})
    statuses = Counter(unreviewed=0, reviewed=0, uncertain=0, conflicting=0)
    conflicts = []
    for idx, window in enumerate(rows):
        key = window["window_id"]
        reviews = decisions.get(key, {})
        labels = {row["decision"] for row in reviews.values()}
        status = "unreviewed"
        if len(labels) > 1:
            status = "conflicting"
            conflicts.append(key)
        elif labels:
            label, = labels
            status = "uncertain" if label == "uncertain" else "reviewed"
            dataset.labels[idx] = window["label"] = TARGETS[label]
        window["review_status"] = status
        window["reviews"] = [reviews[reviewer] for reviewer in sorted(reviews)]
        statuses[status] += 1
    return {"window_counts": dict(statuses), "conflicting_window_ids": conflicts}
