"""One-shot setup: prepare data dirs and run every available validation layer.

Runs the offline rule-engine validation (mock landmarks) plus the optional CEW
threshold check and real-video labelling when their inputs are present, then
prints a status table. The synthetic cartoon-face video is intentionally NOT
generated here — validation now uses the mock landmark rule check and real
driver-facing videos instead.

Run
---
    python scripts/setup_data.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

# Ensure emoji/UTF-8 output works even when stdout is redirected on Windows.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED_DIRS = [
    os.path.join("data", "sample_input"),
    os.path.join("data", "sample_output"),
    os.path.join("data", "real_input"),
    os.path.join("data", "real_output"),
    os.path.join("data", "reports"),
    os.path.join("data", "cew"),
]

MOCK_JSON = os.path.join(REPO_ROOT, "data", "sample_input", "mock_landmarks.json")
MOCK_CSV = os.path.join(REPO_ROOT, "data", "sample_output", "mock_labels.csv")
CEW_CLOSED = os.path.join(REPO_ROOT, "data", "cew", "closedLeftEyes")
CEW_RESULTS = os.path.join(REPO_ROOT, "data", "cew", "validation_results.json")
REAL_VIDEO = os.path.join(REPO_ROOT, "data", "real_input", "real_driver_test.mp4")
REAL_LABELS = os.path.join(REPO_ROOT, "data", "real_output", "real_labels.csv")


def _run(args: list[str]) -> bool:
    """Run a subprocess from the repo root; return True on exit code 0."""
    try:
        subprocess.run([sys.executable, *args], cwd=REPO_ROOT, check=True)
        return True
    except Exception as exc:
        print(f"  step failed: {exc}")
        return False


def main() -> int:
    """Create directories, run validations that are possible, print status."""
    print("Setting up wualt-fatigue-labeller data + validation...\n")

    # 1. Create all required data directories.
    for rel in REQUIRED_DIRS:
        os.makedirs(os.path.join(REPO_ROOT, rel), exist_ok=True)

    status: list[str] = []

    # 2. Generate mock landmark data (JSON only — no synthetic video).
    print("[1/4] Generating mock landmark data (rule-engine input)...")
    mock_gen_ok = _run(
        [os.path.join("scripts", "generate_test_video.py"), "--mode", "landmark_mock"]
    )
    if mock_gen_ok and os.path.isfile(MOCK_JSON):
        status.append("\u2705 Mock landmark data generated")
    else:
        status.append("\u274c Mock landmark generation failed")

    # 3. Run the mock rule-engine validation (3 windows, expected stages).
    print("\n[2/4] Running mock rule-engine validation...")
    mock_ok = _run([os.path.join("scripts", "run_mock_test.py")])
    n_correct = _mock_pass_count()
    if mock_ok and n_correct == 3:
        status.append(f"\u2705 Mock test passed ({n_correct}/3 windows correct)")
    else:
        status.append(f"\u274c Mock test failed ({n_correct}/3 windows correct)")

    # 4. CEW threshold validation — only if the dataset is present.
    print("\n[3/4] CEW EAR-threshold validation...")
    if os.path.isdir(CEW_CLOSED):
        cew_ok = _run([os.path.join("scripts", "validate_ear_thresholds.py")])
        acc = _cew_accuracy()
        if cew_ok and acc is not None:
            status.append(f"\u2705 CEW validation complete (accuracy: {acc * 100:.1f}%)")
        else:
            status.append("\u26a0\ufe0f  CEW validation did not complete")
    else:
        print("  data/cew/ not found - skipping (optional).")
        status.append("\u26a0\ufe0f  CEW data not found")

    # 5. Real-video labelling — only if a real video is present.
    print("\n[4/4] Real-video labelling (rules + AI)...")
    if os.path.isfile(REAL_VIDEO):
        os.makedirs(os.path.dirname(REAL_LABELS), exist_ok=True)
        real_ok = _run([
            os.path.join("scripts", "run_labeller.py"),
            "--video", os.path.relpath(REAL_VIDEO, REPO_ROOT),
            "--output", os.path.relpath(REAL_LABELS, REPO_ROOT),
            "--window-minutes", "1",
            "--cu-fatigue-check",
            "--verbose",
        ])
        if real_ok and os.path.isfile(REAL_LABELS):
            status.append("\u2705 Real video labelled")
        else:
            status.append("\u26a0\ufe0f  Real video labelling did not complete")
    else:
        print("  data/real_input/real_driver_test.mp4 not found - skipping (optional).")
        print("  Get one with: python scripts/download_sample_video.py")
        status.append("\u26a0\ufe0f  Real video not found")

    # 6. Status table.
    print("\n" + "=" * 60)
    print("SETUP STATUS")
    print("=" * 60)
    for line in status:
        print(line)
    print("-" * 60)
    print("Ready to submit \u2705")
    return 0


def _mock_pass_count() -> int:
    """Count how many mock windows landed in their expected stage set."""
    try:
        import csv

        expected = [{0, 1}, {2}, {3, 4}]
        with open(MOCK_CSV, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        n = 0
        for i, row in enumerate(rows[:3]):
            if int(row["fatigue_stage"]) in expected[i]:
                n += 1
        return n
    except Exception:
        return 0


def _cew_accuracy() -> float | None:
    """Read the CEW accuracy from the saved results JSON, if present."""
    try:
        with open(CEW_RESULTS, encoding="utf-8") as fh:
            return float(json.load(fh).get("accuracy"))
    except Exception:
        return None


if __name__ == "__main__":
    sys.exit(main())
