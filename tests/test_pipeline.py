"""Unit tests for the explainable fatigue labeller (no video required)."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import FatigueConfig
from src.eye_metrics import compute_eye_metrics, eye_aspect_ratio
from src.feature_extractor import WindowFeatures
from src.fuzzy_engine import FatigueFuzzyEngine
from src.head_pose import compute_head_metrics, estimate_head_pose
from src.label_generator import LabelGenerator, score_to_stage
from src.mouth_metrics import compute_mouth_metrics, mouth_aspect_ratio
from src.utils import contiguous_runs, seconds_to_timestamp

CFG = FatigueConfig(window_size_minutes=5)


# --------------------------------------------------------------------------- #
# Geometry                                                                    #
# --------------------------------------------------------------------------- #
def test_ear_open_vs_closed():
    open_eye = np.array([[0, 0], [1, 2], [3, 2], [4, 0], [3, -2], [1, -2]], float)
    closed_eye = np.array([[0, 0], [1, 0.1], [3, 0.1], [4, 0], [3, -0.1], [1, -0.1]], float)
    assert eye_aspect_ratio(open_eye) > eye_aspect_ratio(closed_eye)


def test_mar_open_vs_closed():
    closed = np.array([[0, 0], [4, 0], [2, 0.1], [2, -0.1], [2, 0.2], [2, -0.2]], float)
    wide = np.array([[0, 0], [4, 0], [2, 1.5], [2, -1.5], [2, 2.0], [2, -2.0]], float)
    assert mouth_aspect_ratio(wide) > mouth_aspect_ratio(closed)


def test_contiguous_runs():
    assert contiguous_runs([0, 1, 1, 0, 1]) == [(1, 2), (4, 1)]


def test_seconds_to_timestamp():
    assert seconds_to_timestamp(0) == "00:00:00"
    assert seconds_to_timestamp(3661) == "01:01:01"


# --------------------------------------------------------------------------- #
# Eye / mouth metrics                                                          #
# --------------------------------------------------------------------------- #
def test_eye_metrics_detects_microsleep():
    fps = 10.0
    # 3 seconds (30 frames) of closed eyes => one microsleep > 2s.
    ear = [0.3] * 20 + [0.05] * 30 + [0.3] * 20
    m = compute_eye_metrics(ear, fps, CFG)
    assert m.microsleep_count == 1
    assert m.longest_microsleep_sec >= 2.0
    assert m.eye_closure_pct > 0


def test_mouth_metrics_counts_yawn():
    fps = 10.0
    # 2 seconds of wide-open mouth => one yawn.
    mar = [0.2] * 10 + [0.8] * 20 + [0.2] * 10
    m = compute_mouth_metrics(mar, fps, CFG)
    assert m.yawn_count == 1


# --------------------------------------------------------------------------- #
# Head pose                                                                    #
# --------------------------------------------------------------------------- #
def test_head_pose_runs():
    pts = np.array(
        [[320, 240], [320, 360], [260, 200], [380, 200], [285, 300], [355, 300]],
        float,
    )
    pose = estimate_head_pose(pts, 640, 480)
    assert pose is not None


# --------------------------------------------------------------------------- #
# Fuzzy engine                                                                 #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "eye,yawn_rate,nod_rate,closure,expected_stage",
    [
        (3, 0.0, 0.0, 0.2, 0),     # clearly alert
        (16, 1.0, 1.0, 0.5, 1),    # a single clear yawn -> Mild (not Alert)
        (35, 3.0, 2.0, 1.0, 2),    # moderate vigilance decline
        (50, 4.0, 4.0, 1.8, 3),    # severe
        (85, 0.0, 0.0, 4.0, 4),    # microsleep risk via long closure
    ],
)
def test_fuzzy_monotonic_stages(eye, yawn_rate, nod_rate, closure, expected_stage):
    engine = FatigueFuzzyEngine()
    result = engine.evaluate(eye, yawn_rate, nod_rate, closure)
    assert 0 <= result.fatigue_score <= 100
    assert score_to_stage(result.fatigue_score) == expected_stage


def test_clear_yawn_is_not_alert():
    """A clearly yawning driver (>=1 yawn/min) must never be labelled Alert."""
    engine = FatigueFuzzyEngine()
    score = engine.evaluate(15, 1.0, 0.0, 0.5).fatigue_score
    assert score_to_stage(score) >= 1


def test_fuzzy_score_increases_with_fatigue():
    engine = FatigueFuzzyEngine()
    low = engine.evaluate(3, 0, 0, 0.2).fatigue_score
    high = engine.evaluate(70, 8, 6, 4.0).fatigue_score
    assert high > low


# --------------------------------------------------------------------------- #
# Stage mapping                                                                #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "score,stage", [(0, 0), (19.9, 0), (20, 1), (40, 2), (60, 3), (80, 4), (100, 4)]
)
def test_score_to_stage_bands(score, stage):
    assert score_to_stage(score) == stage


# --------------------------------------------------------------------------- #
# Label generator / Unknown gating                                            #
# --------------------------------------------------------------------------- #
def _features(**kw) -> WindowFeatures:
    base = dict(
        window_index=0, start_sec=0, end_sec=300, frames_total=4500,
        frames_with_face=4400, face_visibility_pct=97.8, landmark_success_rate=0.978,
        dark_frame_fraction=0.02, eye_closure_pct=5, blink_count=40,
        average_blink_duration_sec=0.2, max_eye_closure_sec=0.3, microsleep_count=0,
        longest_microsleep_sec=0, yawn_count=0, average_yawn_duration_sec=0,
        head_nod_count=0, mean_pitch=2, mean_yaw=1, mean_roll=0,
    )
    base.update(kw)
    return WindowFeatures(**base)


def test_label_alert_path():
    gen = LabelGenerator(CFG)
    label = gen.generate(_features())
    assert label.fatigue_stage == 0
    assert 0.0 <= label.confidence <= 1.0
    assert "eye_closure_pct" in label.evidence


def test_label_unknown_on_poor_visibility():
    gen = LabelGenerator(CFG)
    label = gen.generate(_features(face_visibility_pct=20, landmark_success_rate=0.2))
    assert label.fatigue_stage == "unknown"
    assert label.reason == "poor_visibility"
    assert label.fatigue_score is None


def test_label_unknown_on_dark_frames():
    gen = LabelGenerator(CFG)
    label = gen.generate(_features(dark_frame_fraction=0.9))
    assert label.fatigue_stage == "unknown"
    assert label.reason == "poor_quality"
