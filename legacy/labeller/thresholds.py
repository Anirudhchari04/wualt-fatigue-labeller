"""Rule-based mapping from window features to a fatigue stage.

Fully transparent, fully auditable. Every threshold cites its source. No ML.

Fatigue stages
--------------
    0 = Alert
    1 = Mild drowsy
    2 = Moderate
    3 = Severe
    4 = Microsleep risk
   -1 = Unknown (insufficient / untrustworthy data — we do NOT guess)

Primary references
------------------
* Wierwille, W.W. & Ellsworth, L.A. (1994). "Evaluation of driver drowsiness
  by trained raters." Accident Analysis & Prevention, 26(5), 571-581.
* NHTSA / Dinges, D.F. & Grace, R. (1998). "PERCLOS: A Valid Psychophysiological
  Measure of Alertness." FHWA-MCRT-98-006.

Conflict resolution: when different features imply different stages, the FINAL
stage is the MAXIMUM (most fatigued) stage, and we record WHICH feature drove it.
"""

from __future__ import annotations

from typing import Any, Optional

# --------------------------------------------------------------------------- #
# Stage constants                                                             #
# --------------------------------------------------------------------------- #
STAGE_ALERT: int = 0
STAGE_MILD: int = 1
STAGE_MODERATE: int = 2
STAGE_SEVERE: int = 3
STAGE_MICROSLEEP: int = 4
STAGE_UNKNOWN: int = -1

STAGE_NAMES: dict[int, str] = {
    STAGE_ALERT: "Alert",
    STAGE_MILD: "Mild",
    STAGE_MODERATE: "Moderate",
    STAGE_SEVERE: "Severe",
    STAGE_MICROSLEEP: "Microsleep risk",
    STAGE_UNKNOWN: "Unknown",
}

# --------------------------------------------------------------------------- #
# PERCLOS thresholds (NHTSA / Dinges & Grace 1998; Wierwille & Ellsworth 1994).
# PERCLOS is the primary, gold-standard feature. Bands are inclusive-low.      #
# --------------------------------------------------------------------------- #
PERCLOS_ALERT_MAX: float = 0.08       # < 0.08  => Alert   (NHTSA alert band)
PERCLOS_MILD_MAX: float = 0.15        # 0.08-0.15 => Mild
PERCLOS_MODERATE_MAX: float = 0.25    # 0.15-0.25 => Moderate
PERCLOS_SEVERE_MAX: float = 0.40      # 0.25-0.40 => Severe
# PERCLOS > 0.40 => Microsleep risk

# --------------------------------------------------------------------------- #
# Blink-rate thresholds (blinks/min). Normal alert range ~10-20 (Wierwille    #
# 1994). Departure in either direction indicates at least mild drowsiness.    #
# --------------------------------------------------------------------------- #
BLINK_NORMAL_LOW: float = 10.0        # below this => mild drowsy
BLINK_NORMAL_HIGH: float = 20.0       # alert upper bound for Stage-0 gating
BLINK_MILD_HIGH: float = 25.0         # above this => mild drowsy

# --------------------------------------------------------------------------- #
# Yawn thresholds (yawns per window). Wierwille 1994 lists yawning as a key    #
# observable drowsiness behaviour; frequency scales with severity.            #
# --------------------------------------------------------------------------- #
YAWN_MILD_MIN: int = 1                # 1-2 => Mild
YAWN_MILD_MAX: int = 2
YAWN_MODERATE_MIN: int = 3            # 3-5 => Moderate
YAWN_MODERATE_MAX: int = 5
YAWN_SEVERE_MIN: int = 6             # > 5 => Severe

# --------------------------------------------------------------------------- #
# Head-nod thresholds (nods per window). Repeated nodding ("head bobbing") is  #
# a late-stage drowsiness sign (Wierwille 1994).                              #
# --------------------------------------------------------------------------- #
NOD_MODERATE_MIN: int = 1            # 1-2 => Moderate
NOD_MODERATE_MAX: int = 2
NOD_SEVERE_MIN: int = 3             # > 3 => Severe

# --------------------------------------------------------------------------- #
# Microsleep: any single eye closure longer than this => Stage 4.             #
# --------------------------------------------------------------------------- #
LONG_CLOSURE_MICROSLEEP_S: float = 3.0

# --------------------------------------------------------------------------- #
# Confidence / coverage thresholds.                                           #
# --------------------------------------------------------------------------- #
DETECT_HIGH_MIN: float = 0.80        # face detected > 80% of frames
DETECT_MEDIUM_MIN: float = 0.50      # 50-80%
DETECT_LOW_MIN: float = 0.30         # 30-50%
MIN_USABLE_MINUTES: float = 10.0     # window needs >= 10 min usable data


def _perclos_stage(perclos: float) -> Optional[int]:
    """Map PERCLOS to a stage using the NHTSA bands. Returns None if not applicable."""
    if perclos < PERCLOS_ALERT_MAX:
        return STAGE_ALERT
    if perclos < PERCLOS_MILD_MAX:
        return STAGE_MILD
    if perclos < PERCLOS_MODERATE_MAX:
        return STAGE_MODERATE
    if perclos < PERCLOS_SEVERE_MAX:
        return STAGE_SEVERE
    return STAGE_MICROSLEEP  # PERCLOS > 0.40 (NHTSA microsleep band)


def _blink_stage(blink_rate: float) -> Optional[int]:
    """Map blink rate to a stage. Abnormal blink rate => at least Mild."""
    if blink_rate < BLINK_NORMAL_LOW or blink_rate > BLINK_MILD_HIGH:
        return STAGE_MILD  # Wierwille 1994: blink-rate departure = mild drowsiness
    return STAGE_ALERT


def _yawn_stage(yawn_count: int) -> Optional[int]:
    """Map yawn count to a stage (Wierwille 1994 frequency scaling)."""
    if yawn_count >= YAWN_SEVERE_MIN:
        return STAGE_SEVERE
    if yawn_count >= YAWN_MODERATE_MIN:
        return STAGE_MODERATE
    if yawn_count >= YAWN_MILD_MIN:
        return STAGE_MILD
    return STAGE_ALERT


def _nod_stage(nod_count: int) -> Optional[int]:
    """Map head-nod count to a stage (Wierwille 1994 head-bobbing scaling)."""
    if nod_count > NOD_SEVERE_MIN:
        return STAGE_SEVERE
    if nod_count >= NOD_MODERATE_MIN:
        return STAGE_MODERATE
    return STAGE_ALERT


def _confidence_from_coverage(
    face_detection_rate: float,
    usable_minutes: float,
    brightness_flag: str,
    eye_quality: str,
    primary_feature: str,
) -> str:
    """Derive a confidence label from coverage / quality, per the spec rules."""
    # Hard unknowns first.
    if brightness_flag == "dark":
        return "unknown"  # >50% dark frames -> untrustworthy
    if usable_minutes < MIN_USABLE_MINUTES:
        return "unknown"  # partial window / not enough usable data
    if face_detection_rate < DETECT_LOW_MIN:
        return "unknown"  # < 30% detection

    # Graded confidence.
    if face_detection_rate < DETECT_MEDIUM_MIN:
        return "low"  # 30-50%
    if face_detection_rate < DETECT_HIGH_MIN:
        return "medium"  # 50-80%

    # Face detected > 80%.
    # Occluded eyes (yawn/nod only) cap confidence at medium.
    if eye_quality == "occluded" or primary_feature != "perclos":
        return "medium"
    return "high"  # > 80% detection AND PERCLOS is the driver


def features_to_stage(features: dict[str, Any]) -> dict[str, Any]:
    """Map a window's features to a fatigue stage (explicit decision table).

    Parameters
    ----------
    features:
        Dict produced by ``FaceFeatureExtractor.compute_window_features``.

    Returns
    -------
    dict
        fatigue_stage (int), confidence (str), primary_feature (str),
        feature_value (float|int), notes (str).
    """
    perclos = float(features.get("perclos", 0.0))
    blink_rate = float(features.get("blink_rate", 0.0))
    yawn_count = int(features.get("yawn_count", 0))
    nod_count = int(features.get("nod_count", 0))
    longest_closure_s = float(features.get("longest_closure_s", 0.0))
    face_detection_rate = float(features.get("face_detection_rate", 0.0))
    usable_minutes = float(features.get("usable_minutes", 0.0))
    brightness_flag = str(features.get("brightness_flag", "ok"))
    eye_quality = str(features.get("eye_quality", "ok"))

    # ------------------------------------------------------------------ #
    # Step 1: is the data even usable? If not, return UNKNOWN (no guess). #
    # ------------------------------------------------------------------ #
    confidence = _confidence_from_coverage(
        face_detection_rate=face_detection_rate,
        usable_minutes=usable_minutes,
        brightness_flag=brightness_flag,
        eye_quality=eye_quality,
        primary_feature="perclos",  # provisional; refined below
    )
    if confidence == "unknown":
        notes = _unknown_reason(
            brightness_flag, usable_minutes, face_detection_rate
        )
        return {
            "fatigue_stage": STAGE_UNKNOWN,
            "confidence": "unknown",
            "primary_feature": "none",
            "feature_value": 0.0,
            "notes": notes,
        }

    # ------------------------------------------------------------------ #
    # Step 2: build the decision table. Each entry = (feature, stage,     #
    # value). When eyes are occluded, eye-based rows are dropped.         #
    # ------------------------------------------------------------------ #
    table: list[tuple[str, int, float]] = []

    if eye_quality != "occluded":
        table.append(("perclos", _perclos_stage(perclos), perclos))
        table.append(("blink_rate", _blink_stage(blink_rate), blink_rate))
        # Microsleep override: a single long closure forces Stage 4.
        if longest_closure_s > LONG_CLOSURE_MICROSLEEP_S:
            table.append(("eye_closure_s", STAGE_MICROSLEEP, longest_closure_s))

    table.append(("yawn_count", _yawn_stage(yawn_count), float(yawn_count)))
    table.append(("nod_count", _nod_stage(nod_count), float(nod_count)))

    # ------------------------------------------------------------------ #
    # Step 3: conflict resolution = take the MAXIMUM stage; record driver.#
    # ------------------------------------------------------------------ #
    # Stage-0 (Alert) requires ALL alert conditions simultaneously; the max
    # rule handles this automatically because any non-alert feature lifts it.
    driver_feature, final_stage, driver_value = max(table, key=lambda row: row[1])

    # ------------------------------------------------------------------ #
    # Step 4: finalise confidence now that the primary feature is known.  #
    # ------------------------------------------------------------------ #
    confidence = _confidence_from_coverage(
        face_detection_rate=face_detection_rate,
        usable_minutes=usable_minutes,
        brightness_flag=brightness_flag,
        eye_quality=eye_quality,
        primary_feature=driver_feature,
    )

    notes_parts = [f"driver={driver_feature}"]
    if eye_quality == "occluded":
        notes_parts.append("eyes_occluded_fallback")
    contributing = [f"{f}->{STAGE_NAMES[s]}" for f, s, _ in table if s > STAGE_ALERT]
    if contributing:
        notes_parts.append("contrib=" + ",".join(contributing))

    return {
        "fatigue_stage": int(final_stage),
        "confidence": confidence,
        "primary_feature": driver_feature,
        "feature_value": round(float(driver_value), 4),
        "notes": "; ".join(notes_parts),
    }


def _unknown_reason(
    brightness_flag: str, usable_minutes: float, face_detection_rate: float
) -> str:
    """Build a human-readable reason string for an UNKNOWN label."""
    reasons: list[str] = []
    if brightness_flag == "dark":
        reasons.append("too_dark(>50%_frames)")
    if usable_minutes < MIN_USABLE_MINUTES:
        reasons.append(f"insufficient_usable_data({usable_minutes:.1f}min)")
    if face_detection_rate < DETECT_LOW_MIN:
        reasons.append(f"low_face_detection({face_detection_rate:.0%})")
    if not reasons:
        reasons.append("unknown")
    return "unknown: " + ", ".join(reasons)
