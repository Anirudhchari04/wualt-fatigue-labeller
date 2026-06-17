"""Head-pose estimation (pitch / yaw / roll) and nod / forward-droop detection.

Pose is recovered with OpenCV ``solvePnP`` from a canonical 3-D face model and
six FaceMesh landmarks — a closed-form geometric solve, not a learned model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import FatigueConfig
from .utils import contiguous_runs, safe_median_filter

# FaceMesh landmark indices used for PnP pose estimation.
POSE_LANDMARK_IDX: tuple[int, ...] = (
    1,    # nose tip
    152,  # chin
    33,   # left eye outer corner
    263,  # right eye outer corner
    61,   # left mouth corner
    291,  # right mouth corner
)

# Canonical 3-D face model points (arbitrary mm units) matching POSE_LANDMARK_IDX.
_MODEL_POINTS_3D: np.ndarray = np.array(
    [
        (0.0, 0.0, 0.0),        # nose tip
        (0.0, -63.6, -12.5),    # chin
        (-43.3, 32.7, -26.0),   # left eye outer corner
        (43.3, 32.7, -26.0),    # right eye outer corner
        (-28.9, -28.9, -24.1),  # left mouth corner
        (28.9, -28.9, -24.1),   # right mouth corner
    ],
    dtype=np.float64,
)


@dataclass
class HeadPose:
    """Euler angles (degrees) for a single frame."""

    pitch: float
    yaw: float
    roll: float


@dataclass
class HeadMetrics:
    """Aggregated head-motion behaviour for a single analysis window."""

    head_nod_count: int
    mean_pitch: float
    mean_yaw: float
    mean_roll: float


def estimate_head_pose(
    image_points: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> Optional[HeadPose]:
    """Estimate pitch/yaw/roll (degrees) for one frame via ``solvePnP``.

    Parameters
    ----------
    image_points:
        Array shaped ``(6, 2)`` of pixel coordinates ordered as
        :data:`POSE_LANDMARK_IDX`.
    frame_width, frame_height:
        Frame dimensions, used to build an approximate pinhole camera matrix.

    Returns
    -------
    Optional[HeadPose]
        ``None`` if the solve fails.
    """
    pts = np.asarray(image_points, dtype=np.float64)
    if pts.shape != (6, 2):
        return None

    focal_length = float(frame_width)
    center = (frame_width / 2.0, frame_height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    ok, rotation_vec, _ = cv2.solvePnP(
        _MODEL_POINTS_3D,
        pts,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    # Decompose to Euler angles (degrees).
    sy = float(np.sqrt(rotation_mat[0, 0] ** 2 + rotation_mat[1, 0] ** 2))
    singular = sy < 1e-6
    if not singular:
        pitch = np.degrees(np.arctan2(rotation_mat[2, 1], rotation_mat[2, 2]))
        yaw = np.degrees(np.arctan2(-rotation_mat[2, 0], sy))
        roll = np.degrees(np.arctan2(rotation_mat[1, 0], rotation_mat[0, 0]))
    else:
        pitch = np.degrees(np.arctan2(-rotation_mat[1, 2], rotation_mat[1, 1]))
        yaw = np.degrees(np.arctan2(-rotation_mat[2, 0], sy))
        roll = 0.0
    return HeadPose(pitch=float(pitch), yaw=float(yaw), roll=float(roll))


def _normalise_pitch(pitch: float) -> float:
    """Fold pitch into ``[-90, 90]`` so the +/-180 wrap-around near a downward
    head tilt does not create spurious discontinuities."""
    p = ((pitch + 180.0) % 360.0) - 180.0
    if p > 90.0:
        p = 180.0 - p
    elif p < -90.0:
        p = -180.0 - p
    return p


def compute_head_metrics(
    poses: Sequence[Optional[HeadPose]],
    fps: float,
    config: FatigueConfig,
) -> HeadMetrics:
    """Count nods / forward droops from a per-frame head-pose series.

    A nod is a sustained downward pitch excursion of at least
    ``nod_pitch_delta_deg`` below the window's baseline pitch, lasting at least
    ``nod_min_duration_sec``.
    """
    pitches: List[float] = [
        _normalise_pitch(p.pitch) for p in poses if p is not None
    ]
    yaws = [p.yaw for p in poses if p is not None]
    rolls = [p.roll for p in poses if p is not None]

    if not pitches or fps <= 0:
        return HeadMetrics(0, 0.0, 0.0, 0.0)

    pitch_arr = safe_median_filter(pitches, config.median_filter_kernel)
    baseline = float(np.median(pitch_arr))
    # Downward droop: pitch drops below baseline by the configured delta.
    droop_mask = pitch_arr < (baseline - config.nod_pitch_delta_deg)
    min_frames = config.nod_min_duration_sec * fps
    nod_count = sum(
        1 for _, length in contiguous_runs(droop_mask) if length >= min_frames
    )

    return HeadMetrics(
        head_nod_count=nod_count,
        mean_pitch=round(float(np.mean(pitch_arr)), 2),
        mean_yaw=round(float(np.mean(yaws)), 2),
        mean_roll=round(float(np.mean(rolls)), 2),
    )
