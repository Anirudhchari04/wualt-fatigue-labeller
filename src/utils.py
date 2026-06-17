"""Shared helpers: logging, time formatting, signal smoothing, and JSON I/O.

Pure utilities with no MediaPipe / OpenCV dependency so they remain trivially
unit-testable.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import numpy as np
from scipy.signal import medfilt

_LOGGER_NAME = "fatigue_labeller"


def get_logger(name: str = _LOGGER_NAME) -> logging.Logger:
    """Return the package logger, configuring a sane default handler once."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def configure_logging(level: int = logging.INFO) -> None:
    """Set the package logger verbosity (e.g. ``logging.DEBUG``)."""
    get_logger().setLevel(level)


def seconds_to_timestamp(seconds: float) -> str:
    """Convert a number of seconds to a ``HH:MM:SS`` timestamp string."""
    seconds = max(0.0, float(seconds))
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def safe_median_filter(signal: Sequence[float], kernel: int = 5) -> np.ndarray:
    """Median-filter a 1-D signal, gracefully handling short inputs.

    A median filter suppresses single-frame spikes from camera jitter / vehicle
    vibration before any event detection runs.
    """
    arr = np.asarray(signal, dtype=float)
    if arr.size == 0:
        return arr
    k = min(kernel, arr.size if arr.size % 2 == 1 else arr.size - 1)
    if k < 3:
        return arr
    if k % 2 == 0:
        k -= 1
    return medfilt(arr, kernel_size=k)


def contiguous_runs(mask: Sequence[bool]) -> List[Tuple[int, int]]:
    """Return ``(start_index, length)`` for every contiguous ``True`` run."""
    runs: List[Tuple[int, int]] = []
    in_run = False
    start = 0
    for i, val in enumerate(mask):
        if val and not in_run:
            in_run, start = True, i
        elif not val and in_run:
            in_run = False
            runs.append((start, i - start))
    if in_run:
        runs.append((start, len(mask) - start))
    return runs


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp ``value`` into the closed interval ``[low, high]``."""
    return max(low, min(high, value))


def write_json(records: Any, path: str | Path, indent: int = 2) -> Path:
    """Serialise ``records`` to ``path`` as UTF-8 JSON and return the path."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=indent, ensure_ascii=False)
    return out_path
