"""Unit tests for the fatigue labeller (pytest, no external data required)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

# Make the repository root importable when running `pytest` from anywhere.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labeller.face_features import (  # noqa: E402
    compute_perclos,
    detect_blinks,
    detect_nods,
    detect_yawns,
    eye_aspect_ratio,
    longest_eye_closure_seconds,
    mouth_aspect_ratio,
)
from labeller.kss_merger import kss_to_stage, merge_kss  # noqa: E402
from labeller.output import OUTPUT_COLUMNS, write_labels  # noqa: E402
from labeller.thresholds import features_to_stage  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #
def _good_coverage(**overrides):
    """Return a feature dict with full, trustworthy coverage, plus overrides."""
    base = {
        "perclos": 0.0,
        "blink_rate": 15.0,
        "yawn_count": 0,
        "nod_count": 0,
        "longest_closure_s": 0.0,
        "face_detection_rate": 0.95,
        "usable_minutes": 30.0,
        "brightness_flag": "ok",
        "eye_quality": "ok",
    }
    base.update(overrides)
    return base


# --------------------------------------------------------------------------- #
# EAR / MAR geometry                                                          #
# --------------------------------------------------------------------------- #
def test_ear_known_coordinates():
    """EAR of a symmetric eye should equal the hand-computed value 0.5."""
    # p1..p6: horizontal span 4, two vertical openings of 2 each.
    pts = np.array(
        [[0, 0], [1, 1], [3, 1], [4, 0], [3, -1], [1, -1]], dtype=float
    )
    # vertical = |p2-p6| + |p3-p5| = 2 + 2 = 4
    # horizontal = 2 * |p1-p4| = 2 * 4 = 8
    # EAR = 4 / 8 = 0.5
    assert eye_aspect_ratio(pts) == pytest.approx(0.5)


def test_ear_closed_eye_is_small():
    """A flattened (closed) eye should yield a near-zero EAR."""
    pts = np.array(
        [[0, 0], [1, 0.01], [3, 0.01], [4, 0], [3, -0.01], [1, -0.01]], dtype=float
    )
    assert eye_aspect_ratio(pts) < 0.05


def test_mar_open_mouth():
    """A wide-open mouth should produce a large MAR."""
    # corners 6 apart horizontally; vertical openings of 4 + 4.
    pts = np.array(
        [[0, 0], [6, 0], [3, 2], [3, -2], [3, 2], [3, -2]], dtype=float
    )
    # vertical = 4 + 4 = 8 ; horizontal = 2 * 6 = 12 ; MAR = 8/12 = 0.667
    assert mouth_aspect_ratio(pts) == pytest.approx(8.0 / 12.0)


# --------------------------------------------------------------------------- #
# PERCLOS aggregation                                                         #
# --------------------------------------------------------------------------- #
def test_perclos_aggregation():
    """PERCLOS is the fraction of frames with EAR below 0.20."""
    ear = np.array([0.30, 0.30, 0.10, 0.10, 0.10])  # 3 of 5 closed
    assert compute_perclos(ear) == pytest.approx(0.6)


def test_perclos_empty_series():
    """An empty EAR series yields PERCLOS 0.0 (no crash)."""
    assert compute_perclos(np.array([])) == 0.0


# --------------------------------------------------------------------------- #
# Blink / closure detection                                                   #
# --------------------------------------------------------------------------- #
def test_blink_detection_single_blink():
    """One short dip below 0.20 (< 0.4 s) counts as exactly one blink."""
    fps = 30.0
    ear = np.concatenate([
        np.full(30, 0.30),   # open
        np.full(6, 0.10),    # 0.2 s dip -> a blink
        np.full(30, 0.30),   # open
    ])
    assert detect_blinks(ear, fps) == 1


def test_long_closure_not_counted_as_blink():
    """A long closure (> 0.4 s) is not a blink but is a long closure."""
    fps = 30.0
    ear = np.concatenate([
        np.full(30, 0.30),
        np.full(120, 0.05),   # 4 s closure
        np.full(30, 0.30),
    ])
    assert detect_blinks(ear, fps) == 0
    assert longest_eye_closure_seconds(ear, fps) == pytest.approx(4.0, abs=0.1)


# --------------------------------------------------------------------------- #
# Yawn / nod detection                                                        #
# --------------------------------------------------------------------------- #
def test_nod_detection():
    """A sustained nose-tip drop > 15 px for >= 0.5 s counts as one nod."""
    fps = 30.0
    nose_y = np.concatenate([
        np.full(60, 100.0),   # baseline
        np.full(30, 130.0),   # 1 s, +30 px drop -> one nod
        np.full(60, 100.0),
    ])
    assert detect_nods(nose_y, fps) == 1


# --------------------------------------------------------------------------- #
# Stage mapping                                                               #
# --------------------------------------------------------------------------- #
def test_stage_alert():
    """Low PERCLOS, normal blink, no yawns/nods -> Stage 0, high confidence."""
    out = features_to_stage(_good_coverage(perclos=0.02, blink_rate=15.0))
    assert out["fatigue_stage"] == 0
    assert out["confidence"] == "high"
    assert out["primary_feature"] == "perclos"


def test_stage_moderate_from_perclos():
    """PERCLOS in 0.15-0.25 -> Stage 2."""
    out = features_to_stage(_good_coverage(perclos=0.20))
    assert out["fatigue_stage"] == 2
    assert out["primary_feature"] == "perclos"


def test_stage_severe_from_yawns():
    """More than 5 yawns -> Stage 3 even with low PERCLOS (max rule)."""
    out = features_to_stage(_good_coverage(perclos=0.02, yawn_count=6))
    assert out["fatigue_stage"] == 3
    assert out["primary_feature"] == "yawn_count"


def test_stage_microsleep_from_long_closure():
    """A single closure > 3 s forces Stage 4."""
    out = features_to_stage(_good_coverage(perclos=0.10, longest_closure_s=4.0))
    assert out["fatigue_stage"] == 4


def test_stage_unknown_low_detection():
    """Face detected < 30% of frames -> Stage -1, confidence unknown."""
    out = features_to_stage(_good_coverage(face_detection_rate=0.20))
    assert out["fatigue_stage"] == -1
    assert out["confidence"] == "unknown"


def test_stage_unknown_partial_window():
    """Less than 10 usable minutes -> unknown (no guess)."""
    out = features_to_stage(_good_coverage(usable_minutes=5.0, perclos=0.30))
    assert out["fatigue_stage"] == -1
    assert out["confidence"] == "unknown"


def test_max_rule_takes_highest_stage():
    """When features disagree, the maximum stage wins and is recorded."""
    out = features_to_stage(_good_coverage(perclos=0.10, yawn_count=6, nod_count=4))
    assert out["fatigue_stage"] == 3  # severe from both yawns and nods


# --------------------------------------------------------------------------- #
# KSS merge                                                                   #
# --------------------------------------------------------------------------- #
def _kss_df(ts: float, score: int) -> pd.DataFrame:
    return pd.DataFrame({"timestamp_unix": [ts], "kss_score": [score]})


def test_kss_mapping():
    """KSS score bands map to the expected fatigue stages."""
    assert kss_to_stage(1) == 0
    assert kss_to_stage(4) == 1
    assert kss_to_stage(6) == 2
    assert kss_to_stage(8) == 3
    assert kss_to_stage(9) == 4


def test_kss_agree():
    """KSS within one stage of the video label -> hybrid, confidence kept."""
    video = {"fatigue_stage": 2, "confidence": "high",
             "primary_feature": "perclos", "feature_value": 0.20, "notes": ""}
    out = merge_kss(video, _kss_df(100.0, 6), 0.0, 1800.0)  # KSS 6 -> stage 2
    assert out["method"] == "hybrid"
    assert out["confidence"] == "high"
    assert out["kss_stage"] == 2
    assert "kss_agree" in out["notes"]


def test_kss_conflict_downgrades_confidence():
    """KSS more than one stage off -> downgrade confidence, note conflict."""
    video = {"fatigue_stage": 0, "confidence": "high",
             "primary_feature": "perclos", "feature_value": 0.02, "notes": ""}
    out = merge_kss(video, _kss_df(100.0, 8), 0.0, 1800.0)  # KSS 8 -> stage 3
    assert out["method"] == "hybrid"
    assert out["confidence"] == "medium"  # downgraded one level
    assert "kss_conflict" in out["notes"]


def test_kss_used_when_video_unknown():
    """Video unknown + KSS present -> adopt KSS, confidence low, method kss."""
    video = {"fatigue_stage": -1, "confidence": "unknown",
             "primary_feature": "none", "feature_value": 0.0, "notes": ""}
    out = merge_kss(video, _kss_df(100.0, 6), 0.0, 1800.0)  # KSS 6 -> stage 2
    assert out["fatigue_stage"] == 2
    assert out["confidence"] == "low"
    assert out["method"] == "kss"


def test_kss_absent_keeps_video():
    """No KSS probe in window -> method video, kss_stage None."""
    video = {"fatigue_stage": 1, "confidence": "medium",
             "primary_feature": "blink_rate", "feature_value": 8.0, "notes": ""}
    out = merge_kss(video, _kss_df(9999.0, 6), 0.0, 1800.0)  # probe outside window
    assert out["method"] == "video"
    assert out["kss_stage"] is None


# --------------------------------------------------------------------------- #
# Expanded, scenario-specific tests                                           #
# --------------------------------------------------------------------------- #
def _eye_points(ear_target: float, horizontal: float = 10.0) -> np.ndarray:
    """Build 6 ordered eye landmarks whose EAR equals ``ear_target`` exactly.

    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|). With a horizontal span H and each
    of the two vertical openings set to v, EAR = (2v) / (2H) = v / H, so
    v = ear_target * H.
    """
    v = ear_target * horizontal
    half = v / 2.0
    return np.array(
        [
            [0.0, 0.0],                 # p1 (left corner)
            [horizontal / 5.0, half],   # p2 (upper-left)
            [4 * horizontal / 5.0, half],   # p3 (upper-right)
            [horizontal, 0.0],          # p4 (right corner)
            [4 * horizontal / 5.0, -half],  # p5 (lower-right)
            [horizontal / 5.0, -half],  # p6 (lower-left)
        ],
        dtype=float,
    )


def test_ear_calculation():
    """EAR of a wide-open eye is ~0.35 and of a closed eye ~0.05 (tol 0.02)."""
    assert eye_aspect_ratio(_eye_points(0.35)) == pytest.approx(0.35, abs=0.02)
    assert eye_aspect_ratio(_eye_points(0.05)) == pytest.approx(0.05, abs=0.02)


def test_perclos_alert():
    """1800 frames (1 min) of EAR=0.35 -> PERCLOS 0.0."""
    ear = np.full(1800, 0.35)
    assert compute_perclos(ear) == pytest.approx(0.0)


def test_perclos_severe():
    """1800 frames with 45% below 0.20 -> PERCLOS ~0.45."""
    ear = np.concatenate([np.full(810, 0.10), np.full(990, 0.35)])  # 810/1800 = 0.45
    assert compute_perclos(ear) == pytest.approx(0.45, abs=0.001)


def test_blink_detection():
    """A 0.27 s dip (8 frames @ 30 fps) below 0.20 counts as exactly one blink."""
    fps = 30.0
    ear = np.concatenate([
        np.full(20, 0.35),   # open
        np.full(8, 0.12),    # 0.27 s dip -> a valid blink
        np.full(20, 0.35),   # open
    ])
    assert detect_blinks(ear, fps) == 1


def test_blink_not_counted_if_too_long():
    """A 0.67 s dip (20 frames @ 30 fps) exceeds the 0.4 s blink ceiling -> 0 blinks."""
    fps = 30.0
    ear = np.concatenate([
        np.full(20, 0.35),
        np.full(20, 0.12),   # 0.67 s closure -> NOT a blink
        np.full(20, 0.35),
    ])
    assert detect_blinks(ear, fps) == 0


def test_yawn_detection():
    """A MAR spike to 0.65 for 60 frames (2.0 s) counts as exactly one yawn."""
    fps = 30.0
    mar = np.concatenate([
        np.full(60, 0.10),   # closed baseline
        np.full(60, 0.65),   # 2.0 s wide open -> one yawn
        np.full(60, 0.10),
    ])
    assert detect_yawns(mar, fps) == 1


def test_yawn_not_counted_if_too_short():
    """A 1.0 s MAR spike (30 frames) is below the 1.5 s yawn floor -> 0 yawns."""
    fps = 30.0
    mar = np.concatenate([
        np.full(60, 0.10),
        np.full(30, 0.65),   # 1.0 s open (talking / chewing) -> not a yawn
        np.full(60, 0.10),
    ])
    assert detect_yawns(mar, fps) == 0


def test_head_nod_detection():
    """A nose-tip drop to 260 for 20 frames (0.67 s) counts as exactly one nod."""
    fps = 30.0
    nose_y = np.concatenate([
        np.full(60, 240.0),   # baseline
        np.full(20, 260.0),   # +20 px drop for 0.67 s -> one nod
        np.full(60, 240.0),
    ])
    assert detect_nods(nose_y, fps) == 1


def test_stage_mapping_perclos():
    """Each PERCLOS band maps to the expected stage (blink rate normal)."""
    assert features_to_stage(
        _good_coverage(perclos=0.05, blink_rate=15))["fatigue_stage"] == 0
    assert features_to_stage(
        _good_coverage(perclos=0.12, blink_rate=15))["fatigue_stage"] == 1
    assert features_to_stage(
        _good_coverage(perclos=0.20, blink_rate=15))["fatigue_stage"] == 2
    assert features_to_stage(
        _good_coverage(perclos=0.30, blink_rate=15))["fatigue_stage"] == 3
    assert features_to_stage(
        _good_coverage(perclos=0.45, blink_rate=15))["fatigue_stage"] == 4


def test_max_stage_wins():
    """PERCLOS implies Stage 1 but yawns imply Stage 3 -> Stage 3 wins."""
    out = features_to_stage(
        _good_coverage(perclos=0.12, blink_rate=15, yawn_count=6)
    )
    assert out["fatigue_stage"] == 3
    assert out["primary_feature"] == "yawn_count"


def test_confidence_high():
    """> 80% detection with PERCLOS as the driver -> high confidence."""
    out = features_to_stage(
        _good_coverage(perclos=0.20, blink_rate=15, face_detection_rate=0.85)
    )
    assert out["primary_feature"] == "perclos"
    assert out["confidence"] == "high"


def test_confidence_unknown():
    """< 30% detection -> unknown confidence and Stage -1 (no guess)."""
    out = features_to_stage(_good_coverage(face_detection_rate=0.25))
    assert out["confidence"] == "unknown"
    assert out["fatigue_stage"] == -1


def test_kss_merge_conflict():
    """Video Stage 2 vs KSS Stage 0 (> 1 apart) -> downgrade + 'kss_conflict' note."""
    video = {"fatigue_stage": 2, "confidence": "high",
             "primary_feature": "perclos", "feature_value": 0.20, "notes": ""}
    out = merge_kss(video, _kss_df(100.0, 1), 0.0, 1800.0)  # KSS 1 -> stage 0
    assert out["confidence"] != "high"          # downgraded
    assert out["confidence"] == "medium"
    assert "kss_conflict" in out["notes"]


def test_kss_merge_unknown_video():
    """Unknown video + KSS 7 (-> stage 3) -> adopt KSS, method kss, confidence low."""
    video = {"fatigue_stage": -1, "confidence": "unknown",
             "primary_feature": "none", "feature_value": 0.0, "notes": ""}
    out = merge_kss(video, _kss_df(100.0, 7), 0.0, 1800.0)  # KSS 7 -> stage 3
    assert out["fatigue_stage"] == 3
    assert out["method"] == "kss"
    assert out["confidence"] == "low"


def test_output_format(tmp_path):
    """A full 3-window mock pipeline writes a well-formed labels.csv."""
    windows = [
        _good_coverage(perclos=0.02, blink_rate=15),   # alert
        _good_coverage(perclos=0.20, blink_rate=15),   # moderate
        _good_coverage(perclos=0.45, blink_rate=15),   # microsleep
    ]
    labels = []
    for i, feats in enumerate(windows):
        label = features_to_stage(feats)
        label["window_id"] = f"{i + 1:02d}"
        label["start_time"] = "00:00:00"
        label["end_time"] = "00:04:00"
        label["kss_stage"] = None
        label["method"] = "mock"
        labels.append(label)

    out_path = tmp_path / "labels.csv"
    write_labels(labels, str(out_path))

    df = pd.read_csv(out_path)
    assert list(df.columns) == OUTPUT_COLUMNS

    required = [
        "window_id", "start_time", "end_time", "fatigue_stage",
        "confidence", "primary_feature", "feature_value", "method",
    ]
    for col in required:
        assert df[col].notna().all()

    assert set(df["fatigue_stage"]).issubset({-1, 0, 1, 2, 3, 4})
