"""Per-frame MediaPipe FaceMesh extraction and per-window feature aggregation.

This module owns the only learned component in the whole project: Google's
pretrained, frozen FaceMesh model. It is used purely for landmark localisation;
no training, fine-tuning, or classification network is involved. Everything
downstream is classical geometry and fuzzy logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import mediapipe as mp
import numpy as np

from .config import FatigueConfig
from .eye_metrics import LEFT_EYE_IDX, RIGHT_EYE_IDX, compute_eye_metrics, eye_aspect_ratio
from .head_pose import (
    POSE_LANDMARK_IDX,
    HeadPose,
    compute_head_metrics,
    estimate_head_pose,
)
from .mouth_metrics import MOUTH_IDX, compute_mouth_metrics, mouth_aspect_ratio
from .utils import get_logger

_logger = get_logger()


@dataclass
class FrameSignals:
    """Raw per-frame measurements extracted from one video frame."""

    face_detected: bool
    ear: Optional[float] = None
    mar: Optional[float] = None
    pose: Optional[HeadPose] = None
    brightness: float = 0.0


@dataclass
class WindowFeatures:
    """Fully aggregated behavioural features for one analysis window."""

    window_index: int
    start_sec: float
    end_sec: float

    # Coverage / quality
    frames_total: int
    frames_with_face: int
    face_visibility_pct: float
    landmark_success_rate: float
    dark_frame_fraction: float

    # Eye
    eye_closure_pct: float
    blink_count: int
    average_blink_duration_sec: float
    max_eye_closure_sec: float
    microsleep_count: int
    longest_microsleep_sec: float

    # Mouth
    yawn_count: int
    average_yawn_duration_sec: float

    # Head
    head_nod_count: int
    mean_pitch: float
    mean_yaw: float
    mean_roll: float


class FaceMeshExtractor:
    """Thin wrapper around MediaPipe FaceMesh for per-frame landmark extraction.

    Use as a context manager so the underlying graph is released::

        with FaceMeshExtractor(config) as extractor:
            signals = extractor.process_frame(frame_bgr)
    """

    def __init__(self, config: FatigueConfig) -> None:
        self._config = config
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def __enter__(self) -> "FaceMeshExtractor":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._mesh.close()

    def process_frame(self, frame_bgr: np.ndarray) -> FrameSignals:
        """Extract EAR, MAR, head pose and brightness from a single BGR frame."""
        signals, _ = self.process_frame_detailed(frame_bgr)
        return signals

    def process_frame_detailed(
        self, frame_bgr: np.ndarray
    ) -> tuple[FrameSignals, Optional[np.ndarray]]:
        """Like :meth:`process_frame` but also return the raw landmark pixels.

        Returns ``(signals, points)`` where ``points`` is an ``(N, 2)`` array of
        pixel coordinates (or ``None`` when no face is detected). Intended for
        visualisation / annotation; the core pipeline uses :meth:`process_frame`.
        """
        brightness = float(np.mean(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)))
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._mesh.process(rgb)

        if not result.multi_face_landmarks:
            return FrameSignals(face_detected=False, brightness=brightness), None

        landmarks = result.multi_face_landmarks[0].landmark
        h, w = frame_bgr.shape[:2]
        pts = np.array([(lm.x * w, lm.y * h) for lm in landmarks], dtype=np.float64)

        left_ear = eye_aspect_ratio(pts[list(LEFT_EYE_IDX)])
        right_ear = eye_aspect_ratio(pts[list(RIGHT_EYE_IDX)])
        ear = float((left_ear + right_ear) / 2.0)
        mar = mouth_aspect_ratio(pts[list(MOUTH_IDX)])
        pose = estimate_head_pose(pts[list(POSE_LANDMARK_IDX)], w, h)

        return (
            FrameSignals(
                face_detected=True,
                ear=ear,
                mar=mar,
                pose=pose,
                brightness=brightness,
            ),
            pts,
        )


def aggregate_window(
    signals: List[FrameSignals],
    window_index: int,
    start_sec: float,
    end_sec: float,
    fps: float,
    config: FatigueConfig,
) -> WindowFeatures:
    """Aggregate a list of per-frame :class:`FrameSignals` into window features."""
    frames_total = len(signals)
    face_signals = [s for s in signals if s.face_detected]
    frames_with_face = len(face_signals)

    visibility_pct = 100.0 * frames_with_face / frames_total if frames_total else 0.0
    success_rate = frames_with_face / frames_total if frames_total else 0.0
    dark_fraction = (
        sum(1 for s in signals if s.brightness < config.dark_frame_threshold)
        / frames_total
        if frames_total
        else 1.0
    )

    ear_series = [s.ear for s in face_signals if s.ear is not None]
    mar_series = [s.mar for s in face_signals if s.mar is not None]
    poses = [s.pose for s in face_signals]

    eye = compute_eye_metrics(ear_series, fps, config)
    mouth = compute_mouth_metrics(mar_series, fps, config)
    head = compute_head_metrics(poses, fps, config)

    return WindowFeatures(
        window_index=window_index,
        start_sec=start_sec,
        end_sec=end_sec,
        frames_total=frames_total,
        frames_with_face=frames_with_face,
        face_visibility_pct=round(visibility_pct, 2),
        landmark_success_rate=round(success_rate, 3),
        dark_frame_fraction=round(dark_fraction, 3),
        eye_closure_pct=eye.eye_closure_pct,
        blink_count=eye.blink_count,
        average_blink_duration_sec=eye.average_blink_duration_sec,
        max_eye_closure_sec=eye.max_eye_closure_sec,
        microsleep_count=eye.microsleep_count,
        longest_microsleep_sec=eye.longest_microsleep_sec,
        yawn_count=mouth.yawn_count,
        average_yawn_duration_sec=mouth.average_yawn_duration_sec,
        head_nod_count=head.head_nod_count,
        mean_pitch=head.mean_pitch,
        mean_yaw=head.mean_yaw,
        mean_roll=head.mean_roll,
    )
