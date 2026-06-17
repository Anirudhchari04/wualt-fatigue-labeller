"""Human-readable reasoning for a fatigue label.

Turns the numeric :class:`~src.feature_extractor.WindowFeatures` and the emitted
:class:`~src.label_generator.FatigueLabel` into plain-English bullet points that
explain *why* a stage was assigned. Pure formatting — no new analysis.
"""

from __future__ import annotations

from typing import List

from .config import FatigueConfig
from .feature_extractor import WindowFeatures
from .label_generator import FatigueLabel


def _eye_reason(f: WindowFeatures, cfg: FatigueConfig) -> str:
    pct = f.eye_closure_pct
    if pct < 8:
        return f"Eyes open almost continuously (PERCLOS {pct:.0f}%) — a clear alertness sign."
    if pct < 15:
        return f"Slightly elevated eye-closure (PERCLOS {pct:.0f}%) — early drowsiness."
    if pct < 25:
        return f"Moderate eye-closure (PERCLOS {pct:.0f}%) — vigilance is declining."
    if pct < 40:
        return f"High eye-closure (PERCLOS {pct:.0f}%) — strong drowsiness indicator."
    return f"Very high eye-closure (PERCLOS {pct:.0f}%) — eyes shut much of the window."


def _closure_reason(f: WindowFeatures, cfg: FatigueConfig) -> str:
    s = f.max_eye_closure_sec
    if f.microsleep_count > 0:
        return (
            f"Detected {f.microsleep_count} microsleep event(s); the longest single "
            f"eye-closure lasted {f.longest_microsleep_sec:.1f}s "
            f"(>= {cfg.microsleep_threshold_sec:.0f}s threshold) — microsleep risk."
        )
    if s >= 1.0:
        return f"Longest single eye-closure was {s:.1f}s — longer than a normal blink."
    return f"Longest eye-closure was only {s:.1f}s — consistent with normal blinking."


def _yawn_reason(f: WindowFeatures) -> str:
    n = f.yawn_count
    if n == 0:
        return "No yawns detected."
    if n <= 2:
        return f"{n} yawn(s) detected — a mild fatigue cue."
    if n <= 5:
        return f"{n} yawns detected — repeated yawning suggests growing fatigue."
    return f"{n} yawns detected — frequent yawning is a strong drowsiness sign."


def _nod_reason(f: WindowFeatures) -> str:
    n = f.head_nod_count
    if n == 0:
        return "No head nods / forward droops."
    if n <= 2:
        return f"{n} head nod(s) — occasional downward head motion."
    return f"{n} head nods — repeated head-bobbing is a late-stage drowsiness sign."


def _quality_reason(f: WindowFeatures, cfg: FatigueConfig) -> str:
    return (
        f"Face visible in {f.face_visibility_pct:.0f}% of frames, "
        f"landmark success {f.landmark_success_rate * 100:.0f}%, "
        f"dark frames {f.dark_frame_fraction * 100:.0f}%."
    )


def explain(features: WindowFeatures, label: FatigueLabel, cfg: FatigueConfig) -> List[str]:
    """Return a list of plain-English reasoning bullets for one window."""
    bullets: List[str] = []

    if label.fatigue_stage == "unknown":
        reason_map = {
            "poor_visibility": "the face was visible in too few frames",
            "insufficient_landmarks": "facial landmarks could not be reliably tracked",
            "poor_quality": "too many frames were too dark to analyse",
            "no_frames": "the window contained no usable frames",
        }
        why = reason_map.get(label.reason or "", label.reason or "unknown")
        bullets.append(f"Labelled UNKNOWN because {why} — we never force a label on poor data.")
        bullets.append(_quality_reason(features, cfg))
        return bullets

    bullets.append(_eye_reason(features, cfg))
    bullets.append(_closure_reason(features, cfg))
    bullets.append(_yawn_reason(features))
    bullets.append(_nod_reason(features))
    bullets.append(
        f"Fuzzy inference combined these into a fatigue score of "
        f"{label.fatigue_score}/100, mapping to Stage {label.fatigue_stage} "
        f"({label.stage_name})."
    )
    bullets.append(
        f"Confidence {label.confidence} — blended from face visibility, "
        f"landmark success, and how cleanly the inputs matched the fuzzy rules."
    )
    bullets.append(_quality_reason(features, cfg))
    return bullets
