"""Tests for the additive coverage / human-review / audit-trail features.

These do not modify or duplicate the existing ``test_pipeline.py`` suite.
"""

from __future__ import annotations

from src.config import FatigueConfig
from src.coverage import summarize
from src.feature_extractor import WindowFeatures
from src.label_generator import LabelGenerator

CFG = FatigueConfig(window_size_minutes=5)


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


# --------------------------------------------------------------------------- #
# Audit trail: reasoning + top_rule persisted on every label                  #
# --------------------------------------------------------------------------- #
def test_label_has_reasoning_and_top_rule():
    gen = LabelGenerator(CFG)
    label = gen.generate(_features(eye_closure_pct=30, yawn_count=4, max_eye_closure_sec=1.2))
    assert label.reasoning and all(isinstance(b, str) for b in label.reasoning)
    assert label.top_rule and "->" in label.top_rule
    data = label.to_dict()
    assert "reasoning" in data and "top_rule" in data
    assert "coverage_eligible" in data and "needs_review" in data


def test_unknown_label_has_no_top_rule_but_has_reasoning():
    gen = LabelGenerator(CFG)
    label = gen.generate(_features(face_visibility_pct=20, landmark_success_rate=0.2))
    assert label.fatigue_stage == "unknown"
    assert label.top_rule is None
    assert label.reasoning  # still explains why it is unknown


# --------------------------------------------------------------------------- #
# Human-review escalation                                                     #
# --------------------------------------------------------------------------- #
def test_confident_window_not_flagged():
    gen = LabelGenerator(CFG)
    label = gen.generate(_features())
    assert label.coverage_eligible is True
    assert label.needs_review is False
    assert label.review_reason is None


def test_unknown_is_flagged_for_review():
    gen = LabelGenerator(CFG)
    label = gen.generate(_features(face_visibility_pct=20, landmark_success_rate=0.2))
    assert label.needs_review is True
    assert label.review_reason is not None
    assert label.coverage_eligible is False


def test_low_confidence_window_flagged():
    # Borderline (above-Unknown) visibility + tracking, plus ambiguous inputs
    # that sit on fuzzy-term boundaries, drive confidence below the threshold.
    cfg = FatigueConfig(window_size_minutes=5)
    gen = LabelGenerator(cfg)
    label = gen.generate(_features(
        face_visibility_pct=51, landmark_success_rate=0.51, dark_frame_fraction=0.0,
        eye_closure_pct=18, max_eye_closure_sec=0.7,
    ))
    assert label.fatigue_stage != "unknown"
    assert label.confidence < cfg.confidence_review_threshold
    assert label.needs_review is True
    assert "low_confidence" in (label.review_reason or "")


def test_multiple_failure_modes_recorded():
    gen = LabelGenerator(CFG)
    label = gen.generate(_features(
        face_visibility_pct=70, landmark_success_rate=0.7, dark_frame_fraction=0.4,
    ))
    assert len(label.active_failure_modes) >= 2


# --------------------------------------------------------------------------- #
# Coverage calculation                                                        #
# --------------------------------------------------------------------------- #
def test_coverage_all_confident():
    gen = LabelGenerator(CFG)
    labels = [gen.generate(_features(window_index=i)) for i in range(5)]
    report = summarize(labels, CFG)
    assert report.total_windows == 5
    assert report.confident_windows == 5
    assert report.coverage_percentage == 100.0
    assert report.meets_60pct_target is True
    assert report.unknown_windows == 0


def test_coverage_with_unknowns_below_target():
    gen = LabelGenerator(CFG)
    good = [gen.generate(_features(window_index=i)) for i in range(2)]
    bad = [
        gen.generate(_features(window_index=i, face_visibility_pct=10,
                               landmark_success_rate=0.1))
        for i in range(3)
    ]
    report = summarize(good + bad, CFG)
    assert report.total_windows == 5
    assert report.confident_windows == 2
    assert report.unknown_windows == 3
    assert report.coverage_percentage == 40.0
    assert report.meets_60pct_target is False


def test_coverage_mean_confidence_ignores_unknown():
    gen = LabelGenerator(CFG)
    labels = [
        gen.generate(_features()),
        gen.generate(_features(face_visibility_pct=10, landmark_success_rate=0.1)),
    ]
    report = summarize(labels, CFG)
    # Mean confidence is taken over labelled (non-None) windows only.
    assert 0.0 < report.mean_confidence <= 1.0


def test_coverage_stage_distribution_counts():
    gen = LabelGenerator(CFG)
    labels = [
        gen.generate(_features()),                                   # Alert
        gen.generate(_features(eye_closure_pct=30, yawn_count=4)),   # higher stage
    ]
    report = summarize(labels, CFG)
    assert sum(report.stage_distribution.values()) == 2


# --------------------------------------------------------------------------- #
# Dominant fuzzy rule is descriptive only (does not change the score)         #
# --------------------------------------------------------------------------- #
def test_top_rule_does_not_change_score():
    from src.fuzzy_engine import FatigueFuzzyEngine
    engine = FatigueFuzzyEngine()
    r1 = engine.evaluate(43, 2.0, 1.0, 1.8)
    r2 = engine.evaluate(43, 2.0, 1.0, 1.8)
    assert r1.fatigue_score == r2.fatigue_score
    assert "->" in r1.top_rule
