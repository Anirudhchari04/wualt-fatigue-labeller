"""Mouth-Aspect-Ratio (MAR) based yawn detection.

Classical geometry only — no learned model beyond pretrained FaceMesh.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .config import FatigueConfig
from .utils import contiguous_runs, safe_median_filter

# MediaPipe FaceMesh mouth landmarks ordered as
# [left_corner, right_corner, upper_inner, lower_inner, upper_top, lower_bottom].
MOUTH_IDX: tuple[int, ...] = (61, 291, 13, 14, 0, 17)


def mouth_aspect_ratio(points: np.ndarray) -> float:
    """Mouth Aspect Ratio from six ordered mouth landmarks.

    ``MAR = (|p3-p4| + |p5-p6|) / (2 * |p1-p2|)`` where ``p1,p2`` are the mouth
    corners and ``(p3,p4)``/``(p5,p6)`` are inner/outer vertical lip pairs.
    Returns ``0.0`` for a degenerate (zero-width) mouth.
    """
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] != 6:
        raise ValueError("mouth_aspect_ratio expects exactly 6 landmark points")
    vertical = float(np.linalg.norm(pts[2] - pts[3]) + np.linalg.norm(pts[4] - pts[5]))
    horizontal = 2.0 * float(np.linalg.norm(pts[0] - pts[1]))
    return vertical / horizontal if horizontal else 0.0


@dataclass
class MouthMetrics:
    """Aggregated yawning behaviour for a single analysis window."""

    yawn_count: int
    average_yawn_duration_sec: float
    max_yawn_duration_sec: float


def compute_mouth_metrics(
    mar_series: Sequence[float],
    fps: float,
    config: FatigueConfig,
) -> MouthMetrics:
    """Count yawns: wide-open-mouth runs lasting at least ``yawn_min_duration_sec``."""
    arr = safe_median_filter(mar_series, config.median_filter_kernel)
    if arr.size == 0 or fps <= 0:
        return MouthMetrics(0, 0.0, 0.0)

    open_mask = arr > config.mar_threshold
    min_frames = config.yawn_min_duration_sec * fps
    durations = [
        length / fps for _, length in contiguous_runs(open_mask) if length >= min_frames
    ]
    return MouthMetrics(
        yawn_count=len(durations),
        average_yawn_duration_sec=round(float(np.mean(durations)), 2) if durations else 0.0,
        max_yawn_duration_sec=round(max(durations), 2) if durations else 0.0,
    )
