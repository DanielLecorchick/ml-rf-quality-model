"""Stream time windows out of extracted Grape Digital RF/HDF5 observations.

The optional digital-rf distribution supplies the reader implementation.
A directory *above* ch0/ is the observation root; do not point at ch0 itself.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

LOG = logging.getLogger(__name__)


@dataclass
class DRFWindow:
    iq: np.ndarray  # float32 (2, T) real/imag
    station_id: str
    observation_id: str
    window_id: str
    sample_index: int
    sample_rate_hz: float
    timestamp_unix: float


def find_observation_roots(folder: Path, channel: str = "ch0") -> list[Path]:
    """Find Digital RF reader roots using the directory structure documented by HamSCI."""
    folder = folder.expanduser().resolve()
    if not folder.exists():
        raise FileNotFoundError(folder)
    candidates = [folder] if (folder / channel).is_dir() else []
    candidates.extend(p.parent for p in folder.rglob(channel) if p.is_dir())
    return sorted(set(candidates))


def sample_rate(reader, channel: str) -> float:
    properties = reader.get_properties(channel)
    num = properties.get("sample_rate_numerator")
    den = properties.get("sample_rate_denominator")
    if num is not None and den:
        rate = float(num) / float(den)
    else:
        rate = float(properties.get("samples_per_second", float("nan")))
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"Invalid or missing sample rate for channel {channel!r}")
    return rate


def open_channel(root: Path, channel: str):
    try:
        import digital_rf as drf
    except ImportError as exc:
        raise RuntimeError("Digital RF not installed. Run pip install -e '.[drf]'") from exc
    reader = drf.DigitalRFReader(str(root))
    channels = reader.get_channels()
    if channel not in channels:
        raise ValueError(f"Channel {channel!r} not in {channels!r}")
    properties = reader.get_properties(channel)
    if not properties.get("is_complex", True) or properties.get("num_subchannels", 1) != 1:
        raise ValueError(f"Channel {channel!r} must contain one complex I/Q subchannel")
    return reader


def channel_bounds(reader, channel: str) -> tuple[int, int]:
    first, last = reader.get_bounds(channel)
    if first is None or last is None or first > last:
        raise ValueError(f"Channel {channel!r} has no sample bounds")
    return int(first), int(last) + 1  # Digital RF returns an inclusive last index.


def window_samples(rate: float, seconds: float, stride_seconds: float) -> tuple[int, int]:
    if not all(math.isfinite(value * rate) for value in (seconds, stride_seconds)):
        raise ValueError("Window and stride durations must be finite")
    length, stride = round(seconds * rate), round(stride_seconds * rate)
    if length < 8 or stride < 1:
        raise ValueError("Window or stride has too few samples")
    return length, stride


def iter_drf_windows(
    root: Path,
    *,
    channel: str = "ch0",
    seconds: float = 60,
    stride_seconds: float = 60,
    station_id: str | None = None,
    max_windows: int | None = None,
    on_gap: Callable[[dict[str, object]], None] | None = None,
) -> Iterator[DRFWindow]:
    reader = open_channel(root, channel)
    rate = sample_rate(reader, channel)
    length, stride = window_samples(rate, seconds, stride_seconds)
    resolved_station = station_id or next(
        (match.group(0) for part in root.parts if (match := re.search(r"S\d{6,}", part))),
        f"unknown_{root.name}",
    )
    yield from read_windows(reader, channel, channel_bounds(reader, channel), rate, length,
                            stride, resolved_station, f"{resolved_station}:{root.name}",
                            max_windows=max_windows, on_gap=on_gap)


def read_windows(
    reader, channel: str, bounds: tuple[int, int], rate: float, window_len: int, stride: int,
    station_id: str, observation_id: str, *, max_windows: int | None = None,
    on_gap: Callable[[dict[str, object]], None] | None = None,
    id_prefix: str | None = None,
) -> Iterator[DRFWindow]:
    start, stop = bounds
    emitted = 0
    for idx in range(int(start), int(stop) - window_len + 1, stride):
        if max_windows is not None and emitted >= max_windows:
            break
        try:
            samples = np.asarray(reader.read_vector(idx, window_len, channel))
            if samples.shape != (window_len,) or not np.iscomplexobj(samples):
                raise ValueError("Expected a one-dimensional complex I/Q vector")
            with np.errstate(over="ignore", invalid="ignore"):
                iq = np.stack([samples.real, samples.imag]).astype(np.float32)
            if not np.isfinite(iq).all():
                raise ValueError("Non-finite float32 I/Q data")
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            LOG.warning("Skipping unreadable window %s/%s at %d: %s", observation_id, channel, idx, exc)
            if on_gap is not None:
                on_gap({"station_id": station_id, "observation_id": observation_id,
                        "sample_index": int(idx), "sample_count": int(window_len),
                        "sample_rate_hz": float(rate), "timestamp_unix": float(idx / rate),
                        "reason": str(exc)[:512]})
            continue
        yield DRFWindow(
            iq=iq, station_id=station_id, observation_id=observation_id,
            window_id=f"{id_prefix or observation_id}:{idx}", sample_index=idx, sample_rate_hz=rate,
            timestamp_unix=idx / rate,
        )
        emitted += 1
