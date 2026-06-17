"""Facial fatigue feature extraction from MediaPipe FaceMesh landmarks.

ALL features are computed with classical geometry on the 478 pretrained
FaceMesh landmarks. There is NO machine learning training or inference beyond
Google's pretrained, frozen FaceMesh model.

Primary references
------------------
* Wierwille, W.W. & Ellsworth, L.A. (1994). "Evaluation of driver drowsiness
  by trained raters." Accident Analysis & Prevention, 26(5), 571-581.
* NHTSA / Dinges, D.F. & Grace, R. (1998). "PERCLOS: A Valid Psychophysiological
  Measure of Alertness as Assessed by Psychomotor Vigilance." FHWA-MCRT-98-006.
* Soukupova, T. & Cech, J. (2016). "Real-Time Eye Blink Detection using Facial
  Landmarks." (EAR definition.)
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.signal import medfilt

# --------------------------------------------------------------------------- #
# Landmark index constants (MediaPipe FaceMesh, 478-point model).             #
# Ordered as [p1, p2, p3, p4, p5, p6] to match the EAR formula directly.      #
# --------------------------------------------------------------------------- #
LEFT_EYE_IDX: tuple[int, ...] = (362, 385, 387, 263, 373, 380)
RIGHT_EYE_IDX: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
# Mouth: [left_corner, right_corner, upper_inner, lower_inner, upper_top, lower_bottom]
MOUTH_IDX: tuple[int, ...] = (61, 291, 39, 181, 0, 17)
NOSE_TIP_IDX: int = 1  # nose tip, tracked vertically for head-nod detection

# --------------------------------------------------------------------------- #
# Feature-detection constants (NOT the fatigue-stage thresholds; those live   #
# in thresholds.py). These are signal-processing constants only.              #
# --------------------------------------------------------------------------- #
EAR_CLOSED_THRESHOLD: float = 0.20   # NHTSA PERCLOS: eye "closed" when EAR < 0.20
MAR_YAWN_THRESHOLD: float = 0.55     # mouth open wide enough to be a yawn
BLINK_MAX_DURATION_S: float = 0.40   # eye closure shorter than this = a blink
YAWN_MIN_DURATION_S: float = 1.50    # mouth must stay open this long to be a yawn
NOD_DISPLACEMENT_PX: float = 15.0    # nose-tip vertical drop counting as a nod
NOD_MIN_DURATION_S: float = 0.50     # nod must be sustained this long
MEDIAN_FILTER_KERNEL: int = 5        # de-noises vehicle vibration / jitter
DARK_BRIGHTNESS_THRESHOLD: float = 40.0   # mean frame luma below this = "dark"
EYE_QUALITY_MIN_CONF: float = 0.50   # below this eye landmarks are "occluded"
LONG_CLOSURE_MICROSLEEP_S: float = 3.0    # single closure this long = microsleep


# --------------------------------------------------------------------------- #
# Pure geometric helpers (unit-testable, no MediaPipe required).              #
# --------------------------------------------------------------------------- #
def _euclidean(a: np.ndarray, b: np.ndarray) -> float:
    """Return the Euclidean distance between two 2-D/3-D points."""
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def eye_aspect_ratio(points: np.ndarray) -> float:
    """Compute the Eye Aspect Ratio (EAR) from six ordered eye landmarks.

    Formula (Soukupova & Cech 2016):
        EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)

    Parameters
    ----------
    points:
        Array shaped (6, 2) or (6, 3) ordered [p1, p2, p3, p4, p5, p6].

    Returns
    -------
    float
        EAR value. Returns 0.0 if the horizontal span is degenerate.
    """
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] != 6:
        raise ValueError("eye_aspect_ratio expects exactly 6 landmark points")
    vertical = _euclidean(pts[1], pts[5]) + _euclidean(pts[2], pts[4])
    horizontal = 2.0 * _euclidean(pts[0], pts[3])
    if horizontal == 0.0:
        return 0.0
    return vertical / horizontal


def mouth_aspect_ratio(points: np.ndarray) -> float:
    """Compute the Mouth Aspect Ratio (MAR) from six ordered mouth landmarks.

    Formula (analogous to EAR, two vertical openings over the horizontal width):
        MAR = (|p3 - p4| + |p5 - p6|) / (2 * |p1 - p2|)
    where p1, p2 are the mouth corners (horizontal) and (p3,p4), (p5,p6) are
    the inner and outer vertical lip pairs.

    Parameters
    ----------
    points:
        Array shaped (6, 2) or (6, 3) ordered as MOUTH_IDX:
        [left_corner, right_corner, upper_inner, lower_inner, upper_top, lower_bottom].

    Returns
    -------
    float
        MAR value. Returns 0.0 if the horizontal span is degenerate.
    """
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] != 6:
        raise ValueError("mouth_aspect_ratio expects exactly 6 landmark points")
    vertical = _euclidean(pts[2], pts[3]) + _euclidean(pts[4], pts[5])
    horizontal = 2.0 * _euclidean(pts[0], pts[1])
    if horizontal == 0.0:
        return 0.0
    return vertical / horizontal


def _safe_medfilt(signal: np.ndarray, kernel: int = MEDIAN_FILTER_KERNEL) -> np.ndarray:
    """Apply a median filter, gracefully handling short signals.

    A median filter (kernel=5) suppresses single-frame spikes caused by vehicle
    vibration, camera jitter, and momentary landmark glitches before any event
    detection runs.
    """
    arr = np.asarray(signal, dtype=float)
    if arr.size == 0:
        return arr
    # medfilt needs an odd kernel no larger than the signal length.
    k = min(kernel, arr.size if arr.size % 2 == 1 else arr.size - 1)
    if k < 3:
        return arr  # too short to filter meaningfully
    if k % 2 == 0:
        k -= 1
    return medfilt(arr, kernel_size=k)


def _runs_where(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start_index, length) for every contiguous True run in a boolean mask."""
    runs: list[tuple[int, int]] = []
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


def compute_perclos(ear_series: np.ndarray, threshold: float = EAR_CLOSED_THRESHOLD) -> float:
    """PERCLOS = fraction of frames whose mean EAR is below the closed threshold.

    PERCLOS (PERcentage of eye CLOSure) is the NHTSA gold-standard drowsiness
    metric (Dinges & Grace 1998). Here it is the share of frames with EAR < 0.20.
    """
    arr = np.asarray(ear_series, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr < threshold))


def detect_blinks(
    ear_series: np.ndarray,
    fps: float,
    threshold: float = EAR_CLOSED_THRESHOLD,
    max_duration_s: float = BLINK_MAX_DURATION_S,
) -> int:
    """Count blinks: short EAR dips below threshold lasting < max_duration_s.

    A blink is a brief eye-closure event (EAR < 0.20) shorter than 0.4 s.
    Longer closures are NOT blinks (they are drowsy lid closures / microsleeps).
    """
    arr = _safe_medfilt(ear_series)
    if arr.size == 0 or fps <= 0:
        return 0
    closed = arr < threshold
    max_frames = max_duration_s * fps
    return sum(1 for _, length in _runs_where(closed) if 0 < length <= max_frames)


def longest_eye_closure_seconds(
    ear_series: np.ndarray,
    fps: float,
    threshold: float = EAR_CLOSED_THRESHOLD,
) -> float:
    """Return the duration (s) of the longest single eye-closure run.

    Used to flag microsleep risk: a single closure > 3.0 s (Stage 4 trigger).
    """
    arr = _safe_medfilt(ear_series)
    if arr.size == 0 or fps <= 0:
        return 0.0
    closed = arr < threshold
    runs = _runs_where(closed)
    if not runs:
        return 0.0
    return max(length for _, length in runs) / fps


def detect_yawns(
    mar_series: np.ndarray,
    fps: float,
    threshold: float = MAR_YAWN_THRESHOLD,
    min_duration_s: float = YAWN_MIN_DURATION_S,
) -> int:
    """Count yawns: MAR sustained above threshold for >= min_duration_s.

    The sustained-duration filter (>= 1.5 s) rejects brief mouth openings from
    talking or gutka chewing, which are short and intermittent. A median filter
    (kernel=5) is applied first to remove single-frame spikes.
    """
    arr = _safe_medfilt(mar_series)
    if arr.size == 0 or fps <= 0:
        return 0
    wide_open = arr > threshold
    min_frames = min_duration_s * fps
    return sum(1 for _, length in _runs_where(wide_open) if length >= min_frames)


def detect_nods(
    nose_y_series: np.ndarray,
    fps: float,
    displacement_px: float = NOD_DISPLACEMENT_PX,
    min_duration_s: float = NOD_MIN_DURATION_S,
) -> int:
    """Count head nods: nose-tip vertical drops > displacement_px sustained >= min_duration_s.

    Displacement is measured against the median (baseline) nose-tip height for
    the window, so it is robust to slow posture drift. A downward drop (image y
    increases downward) larger than 15 px held for >= 0.5 s counts as one nod.
    A median filter (kernel=5) suppresses vehicle-vibration jitter first.
    """
    arr = _safe_medfilt(nose_y_series)
    if arr.size == 0 or fps <= 0:
        return 0
    baseline = float(np.median(arr))
    dropped = (arr - baseline) > displacement_px  # positive y = downward in image space
    min_frames = min_duration_s * fps
    return sum(1 for _, length in _runs_where(dropped) if length >= min_frames)


# --------------------------------------------------------------------------- #
# The extractor class (wraps the pretrained MediaPipe FaceMesh).              #
# --------------------------------------------------------------------------- #
class FaceFeatureExtractor:
    """Extract per-frame landmark features and aggregate them per window.

    MediaPipe is imported lazily so that the pure-math helpers above can be
    unit-tested without the native dependency installed.
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """Create a FaceMesh extractor using Google's pretrained 478-point model."""
        import mediapipe as mp  # lazy import; pretrained, no training

        self._mp = mp
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,  # enables the 478-point (iris) model
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def close(self) -> None:
        """Release the underlying MediaPipe graph."""
        self._face_mesh.close()

    def __enter__(self) -> "FaceFeatureExtractor":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @staticmethod
    def _frame_brightness(frame: np.ndarray) -> float:
        """Return the mean luma (brightness) of a BGR frame in the range 0-255."""
        import cv2

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))

    def extract_frame(self, frame: np.ndarray) -> dict[str, Any]:
        """Extract raw landmark-derived values from a single BGR video frame.

        Parameters
        ----------
        frame:
            A BGR image (H, W, 3) as produced by OpenCV.

        Returns
        -------
        dict
            Keys: face_detected (bool), ear (float|None), mar (float|None),
            nose_y (float|None), brightness (float), is_dark (bool),
            eye_quality ('ok'|'occluded'|'no_face').
        """
        import cv2

        result: dict[str, Any] = {
            "face_detected": False,
            "ear": None,
            "mar": None,
            "nose_y": None,
            "brightness": float("nan"),
            "is_dark": False,
            "eye_quality": "no_face",
        }
        if frame is None or frame.size == 0:
            return result

        brightness = self._frame_brightness(frame)
        result["brightness"] = brightness
        # Failure mode 1: low light / night driving.
        result["is_dark"] = brightness < DARK_BRIGHTNESS_THRESHOLD

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_result = self._face_mesh.process(rgb)
        if not mp_result.multi_face_landmarks:
            return result

        h, w = frame.shape[:2]
        landmarks = mp_result.multi_face_landmarks[0].landmark

        def pt(idx: int) -> np.ndarray:
            lm = landmarks[idx]
            return np.array([lm.x * w, lm.y * h], dtype=float)

        left_eye = np.array([pt(i) for i in LEFT_EYE_IDX])
        right_eye = np.array([pt(i) for i in RIGHT_EYE_IDX])
        mouth = np.array([pt(i) for i in MOUTH_IDX])

        ear = 0.5 * (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye))
        mar = mouth_aspect_ratio(mouth)
        nose_y = float(pt(NOSE_TIP_IDX)[1])

        # Failure mode 2: occlusion (sunglasses / mask). MediaPipe exposes a
        # per-landmark "visibility" only on some graphs; when refine_landmarks is
        # on it is generally 0. We instead treat a collapsed / degenerate eye
        # geometry (near-zero horizontal span) as occluded, since sunglasses make
        # the eye landmarks unreliable. EAR exactly 0 means horizontal span failed.
        eye_quality = "ok"
        left_span = _euclidean(left_eye[0], left_eye[3])
        right_span = _euclidean(right_eye[0], right_eye[3])
        if left_span < 1.0 or right_span < 1.0 or ear == 0.0:
            eye_quality = "occluded"

        # Normalised (x, y) landmark positions — used by the video annotator to
        # draw eye/lip contours without re-running MediaPipe.
        lm_list: list[tuple[float, float]] = [
            (lm.x, lm.y) for lm in landmarks
        ]

        result.update(
            {
                "face_detected": True,
                "ear": ear,
                "mar": mar,
                "nose_y": nose_y,
                "eye_quality": eye_quality,
                "landmarks": lm_list,
            }
        )
        return result

    def compute_window_features(
        self, frame_results: list[dict[str, Any]], fps: float
    ) -> dict[str, Any]:
        """Aggregate per-frame results into window-level fatigue features.

        Parameters
        ----------
        frame_results:
            List of dicts returned by :meth:`extract_frame`, in frame order.
        fps:
            Frames per second of the source video.

        Returns
        -------
        dict
            perclos, blink_rate, yawn_count, nod_count, face_detection_rate,
            eye_quality, brightness_flag, longest_closure_s, usable_minutes,
            window_minutes, n_frames, plus raw per-frame series (ear_series,
            mar_series, nose_y_series) for defensibility logging.
        """
        n_frames = len(frame_results)
        if n_frames == 0 or fps <= 0:
            return self._empty_window_features(fps)

        window_seconds = n_frames / fps
        window_minutes = window_seconds / 60.0

        detected = [fr for fr in frame_results if fr.get("face_detected")]
        face_detection_rate = len(detected) / n_frames

        dark_frames = sum(1 for fr in frame_results if fr.get("is_dark"))
        dark_rate = dark_frames / n_frames
        # Failure mode 1: if >50% of the window is dark, signal is untrustworthy.
        brightness_flag = "dark" if dark_rate > 0.50 else "ok"

        # Failure mode 2: if most detected frames have occluded eyes, fall back
        # to mouth/head features only.
        occluded = sum(1 for fr in detected if fr.get("eye_quality") == "occluded")
        eye_quality = "occluded" if detected and occluded > 0.5 * len(detected) else "ok"

        # Raw per-frame series (only from frames where the face was detected).
        ear_series = np.array(
            [fr["ear"] for fr in detected if fr.get("ear") is not None], dtype=float
        )
        mar_series = np.array(
            [fr["mar"] for fr in detected if fr.get("mar") is not None], dtype=float
        )
        nose_y_series = np.array(
            [fr["nose_y"] for fr in detected if fr.get("nose_y") is not None], dtype=float
        )

        # If eyes are occluded, eye-based features (PERCLOS, blink) are not
        # trustworthy: zero them out so downstream logic relies on yawn/nod.
        if eye_quality == "occluded":
            perclos = 0.0
            blink_rate = 0.0
            longest_closure_s = 0.0
        else:
            perclos = compute_perclos(ear_series)
            blinks = detect_blinks(ear_series, fps)
            blink_rate = blinks / window_minutes if window_minutes > 0 else 0.0
            longest_closure_s = longest_eye_closure_seconds(ear_series, fps)

        yawn_count = detect_yawns(mar_series, fps)
        nod_count = detect_nods(nose_y_series, fps)

        # "Usable" minutes = minutes of detected, non-dark face data.
        usable_frames = sum(
            1 for fr in detected if not fr.get("is_dark", False)
        )
        usable_minutes = (usable_frames / fps) / 60.0 if fps > 0 else 0.0

        return {
            "perclos": perclos,
            "blink_rate": blink_rate,
            "yawn_count": int(yawn_count),
            "nod_count": int(nod_count),
            "face_detection_rate": face_detection_rate,
            "eye_quality": eye_quality,
            "brightness_flag": brightness_flag,
            "longest_closure_s": longest_closure_s,
            "usable_minutes": usable_minutes,
            "window_minutes": window_minutes,
            "n_frames": n_frames,
            # Raw series for audit / defensibility:
            "ear_series": ear_series.tolist(),
            "mar_series": mar_series.tolist(),
            "nose_y_series": nose_y_series.tolist(),
        }

    @staticmethod
    def _empty_window_features(fps: float) -> dict[str, Any]:
        """Return a zeroed feature dict for an empty / unreadable window."""
        return {
            "perclos": 0.0,
            "blink_rate": 0.0,
            "yawn_count": 0,
            "nod_count": 0,
            "face_detection_rate": 0.0,
            "eye_quality": "no_face",
            "brightness_flag": "ok",
            "longest_closure_s": 0.0,
            "usable_minutes": 0.0,
            "window_minutes": 0.0,
            "n_frames": 0,
            "ear_series": [],
            "mar_series": [],
            "nose_y_series": [],
        }
