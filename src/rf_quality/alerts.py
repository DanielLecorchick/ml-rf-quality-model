"""Local-only station monitoring, backed by SQLite; no external notifications."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class AlertPolicy:
    min_windows: int = 5
    poor_fraction: float = 0.6
    history_windows: int = 20
    cooldown_seconds: int = 3600

    def __post_init__(self) -> None:
        if self.min_windows < 1 or self.history_windows < self.min_windows:
            raise ValueError("Require 1 <= min_windows <= history_windows")
        if not 0 < self.poor_fraction <= 1 or self.cooldown_seconds < 0:
            raise ValueError("Invalid alert threshold or cooldown")


class LocalStationMonitor:
    """Idempotently store predictions and emit local alerts on sustained degradation."""

    def __init__(self, path: Path, policy: AlertPolicy | None = None, *, stream: str = "iq"):
        if stream not in {"iq", "simulated_features"}:
            raise ValueError("Unknown station history stream")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.policy = policy or AlertPolicy()
        self._lock = threading.Lock()
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            legacy = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name IN ('observations','alerts')"
            ).fetchone()
            con.execute("CREATE TABLE IF NOT EXISTS monitor_stream "
                        "(id INTEGER PRIMARY KEY CHECK (id=1), name TEXT NOT NULL)")
            con.execute("INSERT OR IGNORE INTO monitor_stream VALUES (1, ?)",
                        ("iq" if legacy else stream,))
            if con.execute("SELECT name FROM monitor_stream WHERE id=1").fetchone()[0] != stream:
                raise ValueError("Station history database belongs to a different prediction stream")
            con.execute("""
                CREATE TABLE IF NOT EXISTS observations (
                    id TEXT NOT NULL, station_id TEXT NOT NULL, timestamp TEXT NOT NULL,
                    score REAL NOT NULL, poor INTEGER NOT NULL CHECK (poor IN (0,1)),
                    PRIMARY KEY (station_id, id)
                )
            """)
            con.execute("CREATE INDEX IF NOT EXISTS idx_station_observations "
                        "ON observations(station_id, timestamp)")
            con.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, station_id TEXT NOT NULL,
                    created_at TEXT NOT NULL, poor_fraction REAL NOT NULL,
                    window_count INTEGER NOT NULL, reason TEXT NOT NULL
                );
            """)

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def record(self, station_id: str, score: float, poor: bool,
               window_id: str | None = None, now: datetime | None = None) -> dict:
        if not station_id or len(station_id) > 128:
            raise ValueError("Invalid station ID")
        if not (float("-inf") < float(score) < float("inf")):
            raise ValueError("Nonfinite station score")
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        now = now.astimezone(timezone.utc)
        key = window_id or str(uuid.uuid4())
        with self._lock, self._connect() as con:
            row = con.execute(
                "INSERT INTO observations VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(station_id, id) DO NOTHING",
                (key, station_id, now.isoformat(), float(score), int(poor)),
            )
            if row.rowcount == 0:
                summary = self._summary(con, station_id)
                return {**summary, "duplicate": True, "new_alert": None}
            summary = self._summary(con, station_id)
            p = self.policy
            new_alert = None
            if (summary["history_count"] >= p.min_windows
                    and summary["poor_fraction"] >= p.poor_fraction):
                recent = con.execute(
                    "SELECT created_at FROM alerts WHERE station_id=? ORDER BY id DESC LIMIT 1",
                    (station_id,)).fetchone()
                can_alert = (recent is None or
                             (now - datetime.fromisoformat(recent[0])).total_seconds() >= p.cooldown_seconds)
                if can_alert:
                    reason = (f"Poor-quality rate {summary['poor_fraction']:.1%} across "
                              f"{summary['history_count']} recent observations")
                    row = con.execute(
                        "INSERT INTO alerts(station_id,created_at,poor_fraction,window_count,reason) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (station_id, now.isoformat(), summary["poor_fraction"],
                         summary["history_count"], reason),
                    )
                    new_alert = {"id": row.lastrowid, "station_id": station_id,
                                 "created_at": now.isoformat(), "reason": reason,
                                 "poor_fraction": summary["poor_fraction"]}
            return {**summary, "duplicate": False, "new_alert": new_alert}

    def _recent(self, con: sqlite3.Connection, station_id: str) -> list[dict]:
        con.row_factory = sqlite3.Row
        return [dict(row) for row in con.execute(
            "SELECT id AS observation_id, timestamp, score, poor FROM observations "
            "WHERE station_id=? ORDER BY rowid DESC LIMIT ?",
            (station_id, self.policy.history_windows),
        )]

    def _summarize(self, station_id: str, rows: list[dict]) -> dict:
        n = len(rows)
        poor = sum(row["poor"] for row in rows)
        fraction = poor / n if n else 0.0
        return {"station_id": station_id, "history_count": n,
                "poor_count": poor, "poor_fraction": fraction,
                "flagged": n >= self.policy.min_windows and fraction >= self.policy.poor_fraction}

    def _summary(self, con: sqlite3.Connection, station_id: str) -> dict:
        return self._summarize(station_id, self._recent(con, station_id))

    def station(self, station_id: str) -> dict:
        with self._connect() as con:
            return self._summary(con, station_id)

    def station_history(self, station_id: str) -> dict:
        with self._connect() as con:
            rows = self._recent(con, station_id)
            return {**self._summarize(station_id, rows), "observations": rows}

    def alerts(self, limit: int = 100) -> list[dict]:
        if not 1 <= limit <= 500:
            raise ValueError("limit must be 1..500")
        with self._connect() as con:
            con.row_factory = sqlite3.Row
            return [dict(x) for x in con.execute(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,))]
