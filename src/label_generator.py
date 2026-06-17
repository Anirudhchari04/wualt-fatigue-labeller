"""Turn fuzzy scores + window features into explainable fatigue labels.

Responsibilities
----------------
* Map ``fatigue_score`` (0–100) to a discrete stage (0–4) via fixed bands.
* Compute a ``confidence`` in ``[0, 1]`` from face visibility, landmark-
  detection success rate, and fuzzy-rule activation strength.
* Emit ``Unknown`` (never a forced label) when the data is too poor to trust.
* Attach an ``evidence`` block so every label is auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .config import (
    STAGE_ALERT,
    STAGE_MICROSLEEP,
    STAGE_MILD,
    STAGE_MODERATE,
    STAGE_NAMES,
    STAGE_SEVERE,
    STAGE_UNKNOWN,
    FatigueConfig,
)
from .feature_extractor import WindowFeatures
from .fuzzy_engine import FatigueFuzzyEngine, FuzzyResult
from .utils import clamp, seconds_to_timestamp


def score_to_stage(score: float) -> int:
    """Map a 0–100 fatigue score to a discrete stage using fixed bands.

    ``0–20 → 0, 20–40 → 1, 40–60 → 2, 60–80 → 3, 80–100 → 4`` (upper-exclusive
    except the top band).
    """
    if score < 20:
        return STAGE_ALERT
    if score < 40:
        return STAGE_MILD
    if score < 60:
        return STAGE_MODERATE
    if score < 80:
        return STAGE_SEVERE
    return STAGE_MICROSLEEP


@dataclass
class FatigueLabel:
    """One explainable label for one analysis window."""

    window_start: str
    window_end: str
    fatigue_stage: Any            # int 0–4 or the string "unknown"
    stage_name: str
    fatigue_score: Optional[float]
    confidence: Optional[float]
    evidence: Dict[str, Any] = field(default_factory=dict)
    reason: Optional[str] = None
    # --- Human-review escalation & audit trail (additive, explainability) #
    needs_review: bool = False
    review_reason: Optional[str] = None
    coverage_eligible: bool = False
    top_rule: Optional[str] = None
    reasoning: List[str] = field(default_factory=list)
    active_failure_modes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to the output schema.

        ``reason`` is dropped for valid labels; ``active_failure_modes`` is kept
        on the object (for the review queue) but omitted from the per-window
        label record to keep ``labels.json`` clean.
        """
        data: Dict[str, Any] = {
            "window_start": self.window_start,
            "window_end": self.window_end,
            "fatigue_stage": self.fatigue_stage,
            "stage_name": self.stage_name,
            "fatigue_score": self.fatigue_score,
            "confidence": self.confidence,
            "needs_review": self.needs_review,
            "review_reason": self.review_reason,
            "coverage_eligible": self.coverage_eligible,
            "top_rule": self.top_rule,
            "reasoning": list(self.reasoning),
            "evidence": self.evidence,
        }
        if self.reason is not None:
            data["reason"] = self.reason
        return data


def _quality_reason(features: WindowFeatures, config: FatigueConfig) -> Optional[str]:
    """Return an Unknown reason string if the window is untrustworthy, else None."""
    if features.frames_total == 0:
        return "no_frames"
    if features.face_visibility_pct < config.min_face_visibility_pct:
        return "poor_visibility"
    if features.landmark_success_rate < config.min_landmark_success_rate:
        return "insufficient_landmarks"
    if features.dark_frame_fraction > config.max_dark_frame_fraction:
        return "poor_quality"
    return None


def _active_failure_modes(features: WindowFeatures, config: FatigueConfig) -> List[str]:
    """List soft data-quality issues present in a window (above the hard cut-offs).

    These do not by themselves force an ``Unknown`` label, but two or more of
    them signal borderline data that warrants human review.
    """
    modes: List[str] = []
    if features.face_visibility_pct < config.partial_visibility_pct:
        modes.append("partial_visibility")
    if features.dark_frame_fraction > config.elevated_dark_fraction:
        modes.append("elevated_darkness")
    if features.landmark_success_rate < config.reduced_landmark_success_rate:
        modes.append("reduced_landmark_tracking")
    return modes


def _compute_confidence(
    features: WindowFeatures, fuzzy: FuzzyResult, config: FatigueConfig
) -> float:
    """Blend visibility, detection success, and rule strength into [0, 1]."""
    w_vis = config.confidence_visibility_weight
    w_det = config.confidence_detection_weight
    w_rule = config.confidence_rule_weight
    total = w_vis + w_det + w_rule or 1.0

    confidence = (
        w_vis * (features.face_visibility_pct / 100.0)
        + w_det * features.landmark_success_rate
        + w_rule * fuzzy.rule_activation_strength
    ) / total
    return round(clamp(confidence), 3)


def _evidence(features: WindowFeatures) -> Dict[str, Any]:
    """Assemble the auditable evidence block for a label."""
    return {
        "eye_closure_pct": round(features.eye_closure_pct, 1),
        "yawn_count": features.yawn_count,
        "head_nods": features.head_nod_count,
        "max_eye_closure_sec": features.max_eye_closure_sec,
        "blink_count": features.blink_count,
        "average_blink_duration_sec": features.average_blink_duration_sec,
        "average_yawn_duration_sec": features.average_yawn_duration_sec,
        "microsleep_count": features.microsleep_count,
        "longest_microsleep_sec": features.longest_microsleep_sec,
        "face_visibility_pct": features.face_visibility_pct,
    }


def _reasoning_for(
    features: WindowFeatures, label: "FatigueLabel", config: FatigueConfig
) -> List[str]:
    """Build the plain-English reasoning bullets for a label.

    Imported locally to avoid a circular import (``reasoning`` depends on
    :class:`FatigueLabel`).
    """
    from .reasoning import explain

    return explain(features, label, config)


class LabelGenerator:
    """Produce :class:`FatigueLabel` records from :class:`WindowFeatures`."""

    def __init__(self, config: FatigueConfig, engine: Optional[FatigueFuzzyEngine] = None) -> None:
        self._config = config
        self._engine = engine or FatigueFuzzyEngine()

    def generate(self, features: WindowFeatures) -> FatigueLabel:
        """Generate one explainable label for one window of features."""
        start = seconds_to_timestamp(features.start_sec)
        end = seconds_to_timestamp(features.end_sec)
        failure_modes = _active_failure_modes(features, self._config)

        reason = _quality_reason(features, self._config)
        if reason is not None:
            label = FatigueLabel(
                window_start=start,
                window_end=end,
                fatigue_stage="unknown",
                stage_name=STAGE_NAMES[STAGE_UNKNOWN],
                fatigue_score=None,
                confidence=None,
                evidence=_evidence(features),
                reason=reason,
                needs_review=True,
                review_reason=f"unknown:{reason}",
                coverage_eligible=False,
                top_rule=None,
                active_failure_modes=failure_modes,
            )
            label.reasoning = _reasoning_for(features, label, self._config)
            return label

        # Normalise behaviour counts to per-minute rates so the fuzzy system is
        # window-length invariant. A 1-minute floor on the effective duration
        # prevents very short demo clips from over-amplifying a single event.
        duration_min = max((features.end_sec - features.start_sec) / 60.0, 1.0)
        yawn_rate = features.yawn_count / duration_min
        nod_rate = features.head_nod_count / duration_min

        fuzzy = self._engine.evaluate(
            eye_closure_pct=features.eye_closure_pct,
            yawn_rate_per_min=yawn_rate,
            head_nod_rate_per_min=nod_rate,
            longest_eye_closure_sec=features.max_eye_closure_sec,
        )
        stage = score_to_stage(fuzzy.fatigue_score)
        confidence = _compute_confidence(features, fuzzy, self._config)

        # Human-review escalation (flag only — never changes the label/score).
        threshold = self._config.confidence_review_threshold
        coverage_eligible = confidence >= threshold
        review_reasons: List[str] = []
        if confidence < threshold:
            review_reasons.append("low_confidence")
        if len(failure_modes) >= 2:
            review_reasons.append("multiple_failure_modes")
        needs_review = bool(review_reasons)

        label = FatigueLabel(
            window_start=start,
            window_end=end,
            fatigue_stage=stage,
            stage_name=STAGE_NAMES[stage],
            fatigue_score=round(fuzzy.fatigue_score, 1),
            confidence=confidence,
            evidence=_evidence(features),
            needs_review=needs_review,
            review_reason=", ".join(review_reasons) if review_reasons else None,
            coverage_eligible=coverage_eligible,
            top_rule=fuzzy.top_rule,
            active_failure_modes=failure_modes,
        )
        label.reasoning = _reasoning_for(features, label, self._config)
        return label

    def generate_all(self, windows: List[WindowFeatures]) -> List[FatigueLabel]:
        """Generate labels for every window in order."""
        return [self.generate(w) for w in windows]
