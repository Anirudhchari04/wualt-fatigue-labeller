"""Merge optional KSS (Karolinska Sleepiness Scale) self-reports with video labels.

KSS is a 1-9 subjective sleepiness scale. A driver may tap a probe periodically;
each probe is a (unix_timestamp, kss_score) pair. We use KSS as a corroborating
or fallback signal, never silently overriding the objective video label.

KSS -> fatigue stage mapping (clinical convention):
    1-2 -> 0 (Alert)
    3-4 -> 1 (Mild)
    5-6 -> 2 (Moderate)
    7-8 -> 3 (Severe)
    9   -> 4 (Microsleep risk)
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

# Confidence ordering, worst -> best, for one-level downgrades.
_CONFIDENCE_ORDER: list[str] = ["unknown", "low", "medium", "high"]


def kss_to_stage(kss_score: float) -> int:
    """Map a KSS score (1-9) to a fatigue stage (0-4)."""
    if kss_score <= 2:
        return 0
    if kss_score <= 4:
        return 1
    if kss_score <= 6:
        return 2
    if kss_score <= 8:
        return 3
    return 4  # KSS == 9


def _downgrade(confidence: str) -> str:
    """Return the confidence one level below the given one (floored at 'unknown')."""
    if confidence not in _CONFIDENCE_ORDER:
        return "unknown"
    idx = _CONFIDENCE_ORDER.index(confidence)
    return _CONFIDENCE_ORDER[max(0, idx - 1)]


def _kss_in_window(
    kss_df: Optional[pd.DataFrame], window_start: float, window_end: float
) -> Optional[float]:
    """Return the mean KSS score of probes falling inside [start, end), or None.

    Expects columns ``timestamp_unix`` and ``kss_score``. Tolerates a couple of
    common alternative column names.
    """
    if kss_df is None or len(kss_df) == 0:
        return None

    ts_col = _first_present(kss_df, ["timestamp_unix", "timestamp", "time"])
    score_col = _first_present(kss_df, ["kss_score", "kss", "score"])
    if ts_col is None or score_col is None:
        return None

    in_window = kss_df[
        (kss_df[ts_col] >= window_start) & (kss_df[ts_col] < window_end)
    ]
    if len(in_window) == 0:
        return None
    return float(in_window[score_col].mean())


def _first_present(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    """Return the first candidate column name present in the DataFrame, else None."""
    for name in candidates:
        if name in df.columns:
            return name
    return None


def merge_kss(
    window_label: dict[str, Any],
    kss_df: Optional[pd.DataFrame],
    window_start: float,
    window_end: float,
) -> dict[str, Any]:
    """Merge a KSS self-report into a video-derived window label.

    Rules
    -----
    * No KSS probe in window           -> unchanged, method='video', kss_stage=None.
    * Video confidence == 'unknown'    -> adopt KSS label, confidence='low',
                                          method='kss'.
    * KSS agrees (<= 1 stage apart)    -> method='hybrid', keep confidence.
    * KSS conflicts (> 1 stage apart)  -> downgrade confidence one level,
                                          add note 'kss_conflict', method='hybrid'.

    Parameters
    ----------
    window_label:
        Output of ``features_to_stage`` (mutated copy is returned, not in place).
    kss_df:
        Optional DataFrame of KSS probes, or None.
    window_start, window_end:
        Absolute unix timestamps bounding the window.

    Returns
    -------
    dict
        A new label dict with added keys: kss_stage, method (and possibly an
        updated confidence / notes).
    """
    label = dict(window_label)  # never mutate caller's dict
    label.setdefault("notes", "")

    kss_mean = _kss_in_window(kss_df, window_start, window_end)

    # Case A: no KSS probe in this window -> pure video.
    if kss_mean is None:
        label["kss_stage"] = None
        label["method"] = "video"
        return label

    kss_stage = kss_to_stage(kss_mean)
    label["kss_stage"] = kss_stage
    video_stage = int(label.get("fatigue_stage", -1))

    # Case B: video was unknown -> fall back to KSS.
    if label.get("confidence") == "unknown" or video_stage == -1:
        label["fatigue_stage"] = kss_stage
        label["confidence"] = "low"
        label["method"] = "kss"
        label["primary_feature"] = "kss"
        label["feature_value"] = round(float(kss_mean), 2)
        label["notes"] = _append_note(label["notes"], "video_unknown_used_kss")
        return label

    # Case C/D: both present -> compare.
    label["method"] = "hybrid"
    if abs(video_stage - kss_stage) > 1:
        # Conflict: disagree by more than one stage.
        label["confidence"] = _downgrade(label.get("confidence", "low"))
        label["notes"] = _append_note(label["notes"], "kss_conflict")
    else:
        # Agreement (within one stage): corroborated, keep confidence.
        label["notes"] = _append_note(label["notes"], "kss_agree")
    return label


def _append_note(existing: str, addition: str) -> str:
    """Append a note fragment, separated by '; ', skipping empties."""
    existing = (existing or "").strip()
    if not existing:
        return addition
    return f"{existing}; {addition}"
