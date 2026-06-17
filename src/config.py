"""Central configuration for the explainable fatigue labeller.

Every tunable threshold lives here as a typed :class:`dataclasses.dataclass`
field so the whole pipeline can be driven from one object. Nothing in this file
performs any machine-learning training or inference — the values are classical
signal-processing thresholds with documented physiological justification.

Fatigue stages
--------------
    0 = Alert
    1 = Mild Drowsiness
    2 = Moderate Vigilance Decline
    3 = Severe Drowsiness
    4 = Microsleep Risk
   -1 = Unknown (data too poor to label — we never force a label)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

# --------------------------------------------------------------------------- #
# Fatigue-stage constants                                                     #
# --------------------------------------------------------------------------- #
STAGE_ALERT: int = 0
STAGE_MILD: int = 1
STAGE_MODERATE: int = 2
STAGE_SEVERE: int = 3
STAGE_MICROSLEEP: int = 4
STAGE_UNKNOWN: int = -1

STAGE_NAMES: Dict[int, str] = {
    STAGE_ALERT: "Alert",
    STAGE_MILD: "Mild Drowsiness",
    STAGE_MODERATE: "Moderate Vigilance Decline",
    STAGE_SEVERE: "Severe Drowsiness",
    STAGE_MICROSLEEP: "Microsleep Risk",
    STAGE_UNKNOWN: "Unknown",
}

# Allowed analysis-window sizes (minutes), per the assignment specification.
ALLOWED_WINDOW_SIZES_MINUTES: tuple[int, ...] = (1, 5, 10, 30)


@dataclass(frozen=True)
class FatigueConfig:
    """Immutable configuration for one labelling run.

    Attributes
    ----------
    window_size_minutes:
        Length of each analysis window. Must be one of
        :data:`ALLOWED_WINDOW_SIZES_MINUTES`.
    target_fps:
        Frames-per-second to sample from the source video. The pipeline
        sub-samples to this rate so arbitrarily long videos stay tractable.
        Set to ``0`` to use every frame at the source frame rate.
    ear_threshold:
        Eye-Aspect-Ratio below which an eye is considered *closed*
        (Soukupova & Cech 2016; NHTSA PERCLOS convention).
    mar_threshold:
        Mouth-Aspect-Ratio above which the mouth is considered *wide open*
        (a candidate yawn).
    blink_max_duration_sec:
        Eye closures shorter than this are blinks; longer closures are drowsy
        lid closures / microsleeps.
    yawn_min_duration_sec:
        A wide-open mouth must persist at least this long to count as a yawn
        (filters out talking / brief mouth movement).
    microsleep_threshold_sec:
        A single continuous eye closure at or beyond this duration is a
        microsleep event.
    nod_pitch_delta_deg:
        Downward head-pitch excursion (degrees from the window baseline) that
        counts as a nod / forward droop.
    nod_min_duration_sec:
        A nod must be sustained at least this long (filters jitter).
    min_face_visibility_pct:
        If the face is visible in fewer than this percentage of frames the
        window is labelled ``Unknown`` (reason ``poor_visibility``).
    min_landmark_success_rate:
        Minimum landmark-detection success rate (0–1) required to trust a
        window. Below this we emit ``Unknown``.
    dark_frame_threshold:
        Mean frame luma below which a frame is considered too dark to trust.
    max_dark_frame_fraction:
        If more than this fraction of frames are dark the window is labelled
        ``Unknown`` (reason ``poor_quality``).
    confidence_visibility_weight / confidence_detection_weight /
    confidence_rule_weight:
        Blend weights (sum normalised internally) for the three confidence
        signals: face visibility, landmark-detection success, and fuzzy-rule
        activation strength.
    """

    # --- Windowing -------------------------------------------------------- #
    window_size_minutes: int = 5
    target_fps: float = 15.0

    # --- Eye / EAR -------------------------------------------------------- #
    ear_threshold: float = 0.20
    blink_max_duration_sec: float = 0.40

    # --- Mouth / MAR ------------------------------------------------------ #
    mar_threshold: float = 0.55
    yawn_min_duration_sec: float = 1.0

    # --- Microsleep ------------------------------------------------------- #
    microsleep_threshold_sec: float = 2.0

    # --- Head pose -------------------------------------------------------- #
    nod_pitch_delta_deg: float = 12.0
    nod_min_duration_sec: float = 0.40

    # --- Signal smoothing ------------------------------------------------- #
    median_filter_kernel: int = 5

    # --- Quality / Unknown gating ----------------------------------------- #
    min_face_visibility_pct: float = 50.0
    min_landmark_success_rate: float = 0.50
    dark_frame_threshold: float = 35.0
    max_dark_frame_fraction: float = 0.60

    # --- Confidence blend weights ---------------------------------------- #
    confidence_visibility_weight: float = 0.4
    confidence_detection_weight: float = 0.3
    confidence_rule_weight: float = 0.3

    # --- Coverage / human-review escalation ------------------------------ #
    # A labelled window counts as "confident" (coverage-eligible) only when its
    # confidence reaches this threshold; otherwise it is escalated for review.
    confidence_review_threshold: float = 0.6
    # Soft quality margins (above the hard Unknown cut-offs). A window that
    # trips two or more of these is flagged for human review even if it was
    # still confidently labelled — it signals borderline data quality.
    partial_visibility_pct: float = 80.0       # below this = partial visibility
    elevated_dark_fraction: float = 0.30       # above this = elevated darkness
    reduced_landmark_success_rate: float = 0.80  # below this = reduced tracking
    # Minimum fraction of windows that should receive a confident label.
    coverage_target_pct: float = 60.0

    def __post_init__(self) -> None:
        if self.window_size_minutes not in ALLOWED_WINDOW_SIZES_MINUTES:
            raise ValueError(
                f"window_size_minutes must be one of "
                f"{ALLOWED_WINDOW_SIZES_MINUTES}, got {self.window_size_minutes}"
            )
        if self.target_fps < 0:
            raise ValueError("target_fps must be >= 0")

    @property
    def window_size_seconds(self) -> float:
        """Window length expressed in seconds."""
        return self.window_size_minutes * 60.0


# A ready-to-use default instance for quick scripting / tests.
DEFAULT_CONFIG: FatigueConfig = FatigueConfig()
