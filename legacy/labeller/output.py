"""Write labels.csv and print a human-readable run summary."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd

from labeller.thresholds import STAGE_NAMES

# Canonical output column order (the labels.csv contract).
OUTPUT_COLUMNS: list[str] = [
    "window_id",
    "start_time",
    "end_time",
    "fatigue_stage",
    "confidence",
    "primary_feature",
    "feature_value",
    "kss_stage",
    "method",
    "notes",
]


def _format_clock(seconds: float) -> str:
    """Format a number of seconds as HH:MM:SS."""
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def write_labels(labels: list[dict[str, Any]], output_path: str) -> None:
    """Write the list of window-label dicts to a CSV at ``output_path``.

    Missing columns are filled with empty values; extra keys are dropped so the
    output always matches the OUTPUT_COLUMNS contract.

    Parameters
    ----------
    labels:
        One dict per window.
    output_path:
        Destination CSV path. Parent directories are created if needed.
    """
    parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(parent, exist_ok=True)

    if not labels:
        # Still write a valid, empty CSV with just the header.
        pd.DataFrame(columns=OUTPUT_COLUMNS).to_csv(output_path, index=False)
        return

    df = pd.DataFrame(labels)
    for col in OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[OUTPUT_COLUMNS]  # enforce order and drop audit-only columns
    df.to_csv(output_path, index=False)


def print_summary(labels: list[dict[str, Any]]) -> None:
    """Print a human-readable, per-window summary to stdout.

    Example line::

        Window 01 [00:00:00-00:30:00]: Stage 2 (Moderate) | PERCLOS=0.21 | confidence=high
    """
    if not labels:
        print("No windows were produced (empty or unreadable video).")
        return

    print("=" * 78)
    print("FATIGUE LABELLING SUMMARY")
    print("=" * 78)

    stage_counts: dict[int, int] = {}
    for label in labels:
        wid = str(label.get("window_id", "??"))
        start = _format_clock(float(label.get("_start_seconds", 0.0)))
        end = _format_clock(float(label.get("_end_seconds", 0.0)))
        stage = int(label.get("fatigue_stage", -1))
        stage_name = STAGE_NAMES.get(stage, "Unknown")
        confidence = label.get("confidence", "unknown")
        feat = str(label.get("primary_feature", "none")).upper()
        value = label.get("feature_value", 0.0)
        method = label.get("method", "video")

        stage_counts[stage] = stage_counts.get(stage, 0) + 1

        print(
            f"Window {wid} [{start}-{end}]: "
            f"Stage {stage} ({stage_name}) | "
            f"{feat}={value} | "
            f"confidence={confidence} | method={method}"
        )

    print("-" * 78)
    print("Stage distribution:")
    for stage in sorted(stage_counts):
        name = STAGE_NAMES.get(stage, "Unknown")
        print(f"  Stage {stage} ({name}): {stage_counts[stage]} window(s)")

    total = len(labels)
    unknown = stage_counts.get(-1, 0)
    labelled = total - unknown
    coverage = (labelled / total * 100.0) if total else 0.0
    print("-" * 78)
    print(f"Coverage: {labelled}/{total} windows labelled ({coverage:.0f}%), "
          f"{unknown} unknown.")
    print("=" * 78)
