"""Validate the fatigue rule engine on mock landmark data (no video, no MediaPipe).

This harness deliberately BYPASSES ``labeller/video_pipeline.py`` and
``labeller/face_features.py``. It reads pre-computed per-frame features
(EAR, MAR, nose_y) from ``data/sample_input/mock_landmarks.json``, aggregates
them into window features with small self-contained numpy helpers, and feeds
them straight into ``labeller/thresholds.py`` and ``labeller/output.py``.

Three 4-minute segments simulate increasing drowsiness:
    Window 1 -> expect Stage 0-1 (Alert / Mild)
    Window 2 -> expect Stage 2   (Moderate)
    Window 3 -> expect Stage 3-4 (Severe / Microsleep)

A PASS/FAIL line is printed for each window.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import numpy as np

# Allow running as a plain script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labeller.output import write_labels  # noqa: E402
from labeller.thresholds import STAGE_NAMES, features_to_stage  # noqa: E402

# --------------------------------------------------------------------------- #
# Signal-processing constants (mirror labeller/face_features.py exactly).      #
# Kept local so this harness has NO dependency on face_features.py.            #
# --------------------------------------------------------------------------- #
EAR_CLOSED_THRESHOLD: float = 0.20
MAR_YAWN_THRESHOLD: float = 0.55
BLINK_MAX_DURATION_S: float = 0.40
YAWN_MIN_DURATION_S: float = 1.50
NOD_DISPLACEMENT_PX: float = 15.0
NOD_MIN_DURATION_S: float = 0.50

DEFAULT_MOCK_PATH: str = os.path.join("data", "sample_input", "mock_landmarks.json")
DEFAULT_OUTPUT_PATH: str = os.path.join("data", "sample_output", "mock_labels.csv")

# Expected stage range per window (inclusive sets), in segment order.
EXPECTED_STAGES: list[set[int]] = [
    {0, 1},   # Window 1: Alert / Mild
    {2},      # Window 2: Moderate
    {3, 4},   # Window 3: Severe / Microsleep
]


def _runs_where(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start_index, length) for every contiguous True run in a mask."""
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


def compute_window_features(
    ear: np.ndarray,
    mar: np.ndarray,
    nose_y: np.ndarray,
    fps: float,
) -> dict[str, Any]:
    """Aggregate per-frame mock series into the feature dict the rule engine needs.

    Coverage fields are set to fully trustworthy values (face detected on every
    frame, well-lit, eyes visible) because this is synthetic ground-truth input:
    the harness exercises the decision table, not the coverage/quality gating.
    """
    ear = np.asarray(ear, dtype=float)
    mar = np.asarray(mar, dtype=float)
    nose_y = np.asarray(nose_y, dtype=float)

    n_frames = ear.size
    window_minutes = (n_frames / fps) / 60.0 if fps > 0 else 0.0

    # PERCLOS: fraction of frames with EAR below the closed threshold.
    perclos = float(np.mean(ear < EAR_CLOSED_THRESHOLD)) if n_frames else 0.0

    # Blinks: short closures (< 0.4 s); longest closure for the microsleep rule.
    closed = ear < EAR_CLOSED_THRESHOLD
    closure_runs = _runs_where(closed)
    blink_max_frames = BLINK_MAX_DURATION_S * fps
    blink_count = sum(1 for _, length in closure_runs if 0 < length <= blink_max_frames)
    blink_rate = blink_count / window_minutes if window_minutes > 0 else 0.0
    longest_closure_s = (
        max((length for _, length in closure_runs), default=0) / fps if fps > 0 else 0.0
    )

    # Yawns: MAR sustained above threshold for >= 1.5 s.
    yawn_min_frames = YAWN_MIN_DURATION_S * fps
    yawn_count = sum(
        1 for _, length in _runs_where(mar > MAR_YAWN_THRESHOLD)
        if length >= yawn_min_frames
    )

    # Nods: nose-tip drop > 15 px (vs window median) sustained for >= 0.5 s.
    baseline = float(np.median(nose_y)) if n_frames else 0.0
    dropped = (nose_y - baseline) > NOD_DISPLACEMENT_PX
    nod_min_frames = NOD_MIN_DURATION_S * fps
    nod_count = sum(
        1 for _, length in _runs_where(dropped) if length >= nod_min_frames
    )

    return {
        "perclos": perclos,
        "blink_rate": blink_rate,
        "yawn_count": int(yawn_count),
        "nod_count": int(nod_count),
        "longest_closure_s": longest_closure_s,
        # Synthetic ground truth => fully trustworthy coverage.
        "face_detection_rate": 1.0,
        "usable_minutes": 30.0,
        "brightness_flag": "ok",
        "eye_quality": "ok",
        "window_minutes": window_minutes,
        "n_frames": n_frames,
    }


def _format_clock(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def label_window(
    ear: np.ndarray,
    mar: np.ndarray,
    nose_y: np.ndarray,
    fps: float,
    window_index: int,
    start_seconds: float,
) -> dict[str, Any]:
    """Build a complete labels.csv row for one window of mock frames."""
    features = compute_window_features(ear, mar, nose_y, fps)
    label = features_to_stage(features)

    end_seconds = start_seconds + (len(ear) / fps if fps > 0 else 0.0)
    label["window_id"] = f"{window_index + 1:02d}"
    label["start_time"] = _format_clock(start_seconds)
    label["end_time"] = _format_clock(end_seconds)
    label["kss_stage"] = None
    label["method"] = "mock"
    label["_start_seconds"] = start_seconds
    label["_end_seconds"] = end_seconds
    return label


def run_mock_test(
    mock_path: str = DEFAULT_MOCK_PATH,
    output_path: str = DEFAULT_OUTPUT_PATH,
) -> list[dict[str, Any]]:
    """Load mock landmarks, label each segment, write mock_labels.csv, print PASS/FAIL."""
    if not os.path.isfile(mock_path):
        raise FileNotFoundError(
            f"Mock landmarks not found: {mock_path}. "
            f"Run: python scripts/generate_test_video.py --mode landmark_mock"
        )

    with open(mock_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    fps = float(payload["fps"])
    seg_frames = int(payload["segment_frames"])
    ear = np.asarray(payload["ear"], dtype=float)
    mar = np.asarray(payload["mar"], dtype=float)
    nose_y = np.asarray(payload["nose_y"], dtype=float)

    labels: list[dict[str, Any]] = []
    n_windows = len(ear) // seg_frames
    for w in range(n_windows):
        lo, hi = w * seg_frames, (w + 1) * seg_frames
        label = label_window(
            ear[lo:hi], mar[lo:hi], nose_y[lo:hi], fps, w, lo / fps
        )
        labels.append(label)

    write_labels(labels, output_path)

    print("=" * 78)
    print("MOCK RULE-ENGINE VALIDATION")
    print("=" * 78)
    all_pass = True
    for w, label in enumerate(labels):
        stage = int(label["fatigue_stage"])
        expected = EXPECTED_STAGES[w] if w < len(EXPECTED_STAGES) else set()
        ok = stage in expected
        all_pass = all_pass and ok
        status = "PASS" if ok else "FAIL"
        exp_str = "/".join(str(s) for s in sorted(expected))
        print(
            f"[{status}] Window {label['window_id']}: "
            f"Stage {stage} ({STAGE_NAMES.get(stage, 'Unknown')}) "
            f"| expected {{{exp_str}}} "
            f"| driver={label.get('primary_feature', 'none')}"
        )
    print("-" * 78)
    print(f"Wrote {len(labels)} window label(s) to: {output_path}")
    print("RESULT:", "ALL WINDOWS PASS" if all_pass else "ONE OR MORE WINDOWS FAILED")
    print("=" * 78)
    return labels


def main() -> None:
    """Entry point: run the mock validation and exit non-zero on any FAIL."""
    labels = run_mock_test()
    for w, label in enumerate(labels):
        expected = EXPECTED_STAGES[w] if w < len(EXPECTED_STAGES) else set()
        if int(label["fatigue_stage"]) not in expected:
            sys.exit(1)


if __name__ == "__main__":
    main()
