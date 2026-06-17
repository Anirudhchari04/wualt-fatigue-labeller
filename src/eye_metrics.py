"""Eye-Aspect-Ratio (EAR) based eye-behaviour metrics.

All quantities are derived with classical geometry from MediaPipe FaceMesh
landmarks — no learned model beyond Google's frozen, pretrained FaceMesh.

References
----------
* Soukupova, T. & Cech, J. (2016). "Real-Time Eye Blink Detection using Facial
  Landmarks." (EAR definition.)
* Dinges, D.F. & Grace, R. (1998). "PERCLOS: A Valid Psychophysiological
  Measure of Alertness." NHTSA FHWA-MCRT-98-006.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .config import FatigueConfig
from .utils import contiguous_runs, safe_median_filter

# MediaPipe FaceMesh (478-point) eye landmarks, ordered [p1..p6] for the EAR
# formula: p1/p4 horizontal corners, (p2,p6) and (p3,p5) vertical pairs.
LEFT_EYE_IDX: tuple[int, ...] = (362, 385, 387, 263, 373, 380)
RIGHT_EYE_IDX: tuple[int, ...] = (33, 160, 158, 133, 153, 144)


def eye_aspect_ratio(points: np.ndarray) -> float:
    """Eye Aspect Ratio from six ordered eye landmarks ``[p1..p6]``.

    ``EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)``.
    Returns ``0.0`` for a degenerate (zero-width) eye.
    """
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] != 6:
        raise ValueError("eye_aspect_ratio expects exactly 6 landmark points")
    vertical = float(np.linalg.norm(pts[1] - pts[5]) + np.linalg.norm(pts[2] - pts[4]))
    horizontal = 2.0 * float(np.linalg.norm(pts[0] - pts[3]))
    return vertical / horizontal if horizontal else 0.0


@dataclass
class EyeMetrics:
    """Aggregated eye behaviour for a single analysis window."""

    eye_closure_pct: float          # PERCLOS as a percentage (0–100)
    blink_count: int
    average_blink_duration_sec: float
    max_eye_closure_sec: float
    microsleep_count: int
    longest_microsleep_sec: float


def _closed_mask(ear_series: Sequence[float], threshold: float, kernel: int) -> np.ndarray:
    arr = safe_median_filter(ear_series, kernel)
    if arr.size == 0:
        return np.zeros(0, dtype=bool)
    return arr < threshold


def compute_eye_metrics(
    ear_series: Sequence[float],
    fps: float,
    config: FatigueConfig,
) -> EyeMetrics:
    """Derive blink, PERCLOS, closure and microsleep metrics from an EAR series.

    Parameters
    ----------
    ear_series:
        Per-frame mean EAR (averaged across both eyes) for one window. Frames
        with no detected face should be omitted by the caller.
    fps:
        Effective sampling rate of ``ear_series`` (frames per second).
    """
    arr = np.asarray(ear_series, dtype=float)
    if arr.size == 0 or fps <= 0:
        return EyeMetrics(0.0, 0, 0.0, 0.0, 0, 0.0)

    closed = _closed_mask(arr, config.ear_threshold, config.median_filter_kernel)
    eye_closure_pct = 100.0 * float(np.mean(closed))

    runs = contiguous_runs(closed)
    blink_max_frames = config.blink_max_duration_sec * fps
    microsleep_min_frames = config.microsleep_threshold_sec * fps

    blink_durations = [
        length / fps for _, length in runs if 0 < length <= blink_max_frames
    ]
    closure_durations = [length / fps for _, length in runs]
    microsleep_durations = [
        length / fps for _, length in runs if length >= microsleep_min_frames
    ]

    return EyeMetrics(
        eye_closure_pct=round(eye_closure_pct, 2),
        blink_count=len(blink_durations),
        average_blink_duration_sec=round(float(np.mean(blink_durations)), 3)
        if blink_durations
        else 0.0,
        max_eye_closure_sec=round(max(closure_durations), 2) if closure_durations else 0.0,
        microsleep_count=len(microsleep_durations),
        longest_microsleep_sec=round(max(microsleep_durations), 2)
        if microsleep_durations
        else 0.0,
    )
