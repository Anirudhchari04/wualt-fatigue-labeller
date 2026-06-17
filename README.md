# Explainable Driver-Fatigue Ground-Truth Labeller

> Generate **defensible, evidence-bearing fatigue-stage labels** from driver-facing video using observable behaviour and a **Mamdani fuzzy inference system** — fully offline, with no model training.

<p>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white">
  <img alt="MediaPipe FaceMesh" src="https://img.shields.io/badge/MediaPipe-FaceMesh-00897B">
  <img alt="scikit-fuzzy" src="https://img.shields.io/badge/Fuzzy-scikit--fuzzy-orange">
  <img alt="Runs offline" src="https://img.shields.io/badge/Runs-100%25%20offline-success">
  <img alt="No model training" src="https://img.shields.io/badge/Model%20training-none-lightgrey">
</p>

**Repository:** https://github.com/Anirudhchari04/wualt-fatigue-labeller

This is a **labelling / ground-truth-generation** tool — **not** a machine-learning
classifier and **not** a fatigue-prediction model. **No neural network is trained
anywhere.** The only pretrained component is Google's frozen MediaPipe FaceMesh,
used purely for landmark localisation. Everything downstream is classical geometry
+ transparent fuzzy logic, running **fully offline** with **no cloud APIs**.

### Why it's different
- 🔍 **Explainable by design** — every label ships with the raw `evidence`, the dominant fuzzy rule, and plain-English `reasoning`.
- 🤔 **Never guesses** — when the face isn't reliably visible the pipeline emits `unknown` and routes the window to human review instead of forcing a stage.
- 📊 **Auditable** — a coverage report, review queue, and per-window justification are produced on every run.
- 🖥️ **Interactive demo** — a Tkinter app lets you watch the pipeline reason on real clips in real time.

---

## Table of Contents
- [Demo](#demo)
- [Quickstart](#quickstart)
- [Problem Statement](#1-problem-statement)
- [Architecture](#2-architecture)
- [Feature Extraction](#3-feature-extraction)
- [Fuzzy Logic Design](#4-fuzzy-logic-design)
- [Label Generation](#5-label-generation)
- [How to Run](#6-how-to-run)
- [Example Output](#7-example-output)
- [Limitations](#8-limitations)
- [Project Structure](#project-structure)

---

## Demo

The interactive Tkinter app (`python -m scripts.gui`) runs the full offline
pipeline and visualises the reasoning behind every analysis window. Its four tabs
cover **Live Analysis**, a **Run Summary** dashboard, the **Human Review** queue,
and an **Assignment Demo** overview.

### Live analysis — per-window reasoning + evidence
![Live analysis tab showing a Microsleep Risk window with reasoning bullets](docs/images/live-analysis.png)

### Honest "Unknown" — the system declines to label poor data
![Unknown window because the face is not visible in enough frames](docs/images/unknown-window.png)

### Run summary — coverage, confidence & outcome dashboard
![Run summary dashboard with stage distribution and aggregated evidence](docs/images/run-summary.png)

> The three screenshots above live in [`docs/images/`](docs/images). If they don't
> render, add `live-analysis.png`, `unknown-window.png`, and `run-summary.png` to
> that folder.

---

## Quickstart

```bash
# 1. install dependencies (Python 3.12)
pip install -r requirements.txt

# 2a. launch the interactive demo
python -m scripts.gui

# 2b. or label a video from the command line
python -m src.main --video path/to/d_1.mp4 --output outputs/d_1.json
```

The demo's **sample buttons** span the full label range — Alert, Mild, Moderate,
Severe, Microsleep Risk, plus an **Unknown** (no-face) example. Sample clips are
read from a local **SUST-DDD** dataset (not bundled — see [Dataset](#dataset-sust-ddd));
buttons appear disabled if the dataset isn't present.

---

## Dataset (SUST-DDD)

This project is validated against the **SUST Driver Drowsiness Dataset
(SUST-DDD)** — real-drive, driver-facing clips from 19 participants recorded on
their own phones. Each clip is labelled by behaviour:

| Folder | Naming | Meaning |
|--------|--------|---------|
| `drowsiness/`     | `d_X.mp4` | participant exhibits drowsy behaviour |
| `not drowsiness/` | `n_X.mp4` | participant exhibits non-drowsy behaviour |

> **The dataset is *not* included in this repository.** It is ~4.4 GB across
> ~2,000 videos — far beyond what a Git repository should hold. Download it from
> the original authors (search for *"SUST-DDD: A Real-Drive Dataset for Driver
> Drowsiness Detection"*) and **please cite their article** if you use it.

### Expected local layout

Point the tools at your local copy. The GUI looks for either a workspace copy or
the dataset on disk, in this order:

```
data/sust_ddd/not drowsiness/   # or  data/not drowsiness/
SUST Driver Drowsiness Dataset/not drowsiness/
SUST Driver Drowsiness Dataset/drowsiness/
```

If no dataset is found the demo still launches — the sample buttons are simply
disabled. The command-line labeller works on any `--video` path regardless.

---

## 1. Problem Statement

Given an arbitrary-length driver-facing video, emit one **fatigue label per
analysis window**, where each label carries the **evidence** that produced it.
Stages:

| Stage | Meaning                       |
|:-----:|-------------------------------|
| 0     | Alert                         |
| 1     | Mild Drowsiness               |
| 2     | Moderate Vigilance Decline    |
| 3     | Severe Drowsiness             |
| 4     | Microsleep Risk               |
| `unknown` | Data too poor to label (never forced) |

The pipeline is validated against the **SUST Driver Drowsiness Dataset (SUST-DDD)**.

---

## 2. Architecture

```
Video
  -> MediaPipe Face Mesh (478 landmarks, frame-by-frame)
  -> Behaviour Extraction (EAR / MAR / Head-Pose / Visibility / Microsleep)
  -> Per-window Feature Aggregation
  -> Mamdani Fuzzy Inference System (scikit-fuzzy)
  -> Fatigue Label Generator (stage mapping + confidence + Unknown gating)
  -> JSON Output
```

| Module | Responsibility |
|--------|----------------|
| [src/config.py](src/config.py) | All tunable thresholds as a typed `dataclass` |
| [src/utils.py](src/utils.py) | Logging, timestamps, smoothing, JSON I/O |
| [src/eye_metrics.py](src/eye_metrics.py) | EAR, blinks, PERCLOS, microsleep |
| [src/mouth_metrics.py](src/mouth_metrics.py) | MAR, yawn detection |
| [src/head_pose.py](src/head_pose.py) | Pitch/yaw/roll via `solvePnP`, nod detection |
| [src/feature_extractor.py](src/feature_extractor.py) | FaceMesh per-frame + window aggregation |
| [src/video_processor.py](src/video_processor.py) | Frame streaming + windowing |
| [src/fuzzy_engine.py](src/fuzzy_engine.py) | Mamdani fuzzy inference system |
| [src/label_generator.py](src/label_generator.py) | Score→stage, confidence, Unknown |
| [src/main.py](src/main.py) | Command-line entry point |

---

## 3. Feature Extraction

For every sampled frame the 478-point FaceMesh is computed; behaviours are then
aggregated per window.

### Eye Aspect Ratio (EAR)
`EAR = (|p2-p6| + |p3-p5|) / (2·|p1-p4|)` (Soukupova & Cech 2016). An eye is
*closed* when `EAR < 0.20`. Derived outputs: **eye_closure_pct** (PERCLOS,
the NHTSA gold-standard metric), **blink_count**, **average_blink_duration**,
**max_eye_closure_sec**.

### Mouth Aspect Ratio (MAR)
Wide-open-mouth runs (`MAR > 0.55`) lasting ≥ 1.5 s are **yawns**. Outputs:
**yawn_count**, **average_yawn_duration**.

### Head Pose
Pitch/yaw/roll recovered with OpenCV `solvePnP` from a canonical 3-D face model.
Sustained downward pitch excursions below the window baseline are **head nods /
forward droops**. Output: **head_nod_count**.

### Face Visibility
Fraction of frames with a usable face mesh → **face_visibility_pct**, used for
confidence and Unknown gating.

### Microsleep Events
A single continuous eye closure ≥ 2 s is a **microsleep**. Outputs:
**microsleep_count**, **longest_microsleep_sec**.

---

## 4. Fuzzy Logic Design

A **Mamdani** FIS (centroid defuzzification) built with `scikit-fuzzy`.

**Inputs / membership functions**

| Input | Terms |
|-------|-------|
| `eye_closure_pct` | Low / Medium / High |
| `yawn_count` | Few / Moderate / Frequent |
| `head_nod_count` | Low / Medium / High |
| `longest_eye_closure_sec` | Short / Medium / Long |

**Output** `fatigue_score` ∈ [0, 100] with terms
Alert / Mild / Moderate / Severe / MicrosleepRisk.

**Rule base:** 20 transparent rules (see [src/fuzzy_engine.py](src/fuzzy_engine.py)). Examples:

```
IF eye_closure IS Low    AND yawns ARE Few       THEN fatigue IS Alert
IF eye_closure IS Medium AND yawns ARE Moderate  THEN fatigue IS Moderate
IF eye_closure IS High   AND yawns ARE Frequent  THEN fatigue IS Severe
IF eye_closure IS High   AND head_nods ARE High  THEN fatigue IS Severe
IF longest_eye_closure_sec IS Long               THEN fatigue IS MicrosleepRisk
```

---

## 5. Label Generation

**Stage mapping** from `fatigue_score`:

| Score | Stage |
|-------|-------|
| 0–20  | 0 Alert |
| 20–40 | 1 Mild Drowsiness |
| 40–60 | 2 Moderate Vigilance Decline |
| 60–80 | 3 Severe Drowsiness |
| 80–100| 4 Microsleep Risk |

**Confidence (0.0–1.0)** blends three signals (default weights 0.4 / 0.3 / 0.3):
`face_visibility_pct`, `landmark_success_rate`, and `rule_activation_strength`
(how cleanly the inputs activated their fuzzy terms).

**Unknown (never forced):** a window is labelled `"unknown"` with a `reason` when
`face_visibility_pct < 50%` (`poor_visibility`), the landmark success rate is too
low (`insufficient_landmarks`), or too many frames are dark (`poor_quality`).

---

## 5a. Coverage Tracking

Every run produces a **coverage report** ([src/coverage.py](src/coverage.py))
summarising how many windows received a *confident* label. A window is
**confident / coverage-eligible** only when it is **not `Unknown`** *and* its
`confidence >= confidence_review_threshold` (default **0.6**, in
[src/config.py](src/config.py)).

```json
{
  "total_windows": 6,
  "confident_windows": 5,
  "unknown_windows": 1,
  "review_windows": 1,
  "coverage_percentage": 83.3,
  "mean_confidence": 0.907,
  "stage_distribution": { "Alert": 1, "Mild Drowsiness": 1, "...": 1 },
  "meets_60pct_target": true
}
```

`coverage_percentage = confident_windows / total_windows × 100`. The run logs a
**warning if coverage falls below the 60% target** so a reviewer knows the batch
needs attention. Written to `coverage_report.json` next to the labels.

## 5b. Human Review Workflow

The system **escalates uncertain windows instead of guessing**. Every label
carries `needs_review` and `review_reason`. A window is flagged when:

- `fatigue_stage == "unknown"`, **or**
- `confidence < confidence_review_threshold`, **or**
- **two or more** active failure modes are present (`partial_visibility`,
  `elevated_darkness`, `reduced_landmark_tracking`).

Flagged windows are collected into **`review_queue.json`** with the video name,
timestamps, stage, confidence, `review_reason`, and `active_failure_modes` — a
ready-made work-list for a human auditor. Flagging **never changes** the emitted
stage, score, or confidence; it only routes borderline windows for a second look.

## 5c. Audit Trail

Each label is **self-justifying**. The output persists:

- **`reasoning`** — plain-English bullets explaining the decision
  ([src/reasoning.py](src/reasoning.py)), e.g. *"Moderate eye-closure (PERCLOS
  28%) — vigilance is declining."*
- **`top_rule`** — the dominant fuzzy rule, e.g.
  `"high eye-closure + frequent yawns -> Severe"`. This is **descriptive only**;
  it is derived from the strongest input/output memberships and does **not**
  affect scoring.
- **`evidence`** — the raw numeric features behind the label.

## 5d. Label Defensibility

Because the score comes from a transparent Mamdani rule base and every record
ships with `evidence`, `top_rule`, and `reasoning`, **every emitted label can be
justified after the fact** without re-running the video. The decision path is
`features → fuzzy rules → score → stage`, all inspectable.

## 5e. Unknown Label Policy

> **The system prioritises defensible labels and human review over forcing
> potentially incorrect classifications.**

When the data is untrustworthy the pipeline emits `"unknown"` with a `reason`
rather than a guessed stage, and routes the window to the review queue. This
trades raw coverage for trustworthiness — a wrong "Alert" on a fatigued driver
is far costlier than an honest "Unknown".

---

## 6. How to Run

```bash
pip install -r requirements.txt
```

Label a single video (default 5-minute windows):

```bash
python -m src.main --video path/to/d_1.mp4 --output outputs/d_1.json
```

Batch a folder, with 1-minute windows:

```bash
python -m src.main --input-dir "data/videos" --window 1 --output outputs/labels.json
```

Run on the SUST-DDD dataset:

```bash
python -m src.main --video "<archive>/SUST Driver Drowsiness Dataset/drowsiness/d_1.mp4"
```

**Options:** `--window {1,5,10,30}` (minutes), `--fps` (sampling rate; `0` = source),
`--ear-threshold`, `--mar-threshold`, `--microsleep-sec`, `--verbose`.

Each run writes **three artifacts** next to `--output`:

| File | Contents |
|------|----------|
| `labels.json` | one record per window (stage, score, confidence, `needs_review`, `top_rule`, `reasoning`, `evidence`) |
| `review_queue.json` | only the windows flagged `needs_review` (for a human auditor) |
| `coverage_report.json` | run-level coverage %, mean confidence, stage distribution, `meets_60pct_target` |

Run the tests:

```bash
python -m pytest tests/ -q
```

---

## 7. Example Output

One record per window (see [outputs/sample_labels.json](outputs/sample_labels.json)):

```json
{
  "window_start": "00:00:00",
  "window_end": "00:05:00",
  "fatigue_stage": 3,
  "stage_name": "Severe Drowsiness",
  "fatigue_score": 68.8,
  "confidence": 0.85,
  "evidence": {
    "eye_closure_pct": 43,
    "yawn_count": 6,
    "head_nods": 4,
    "max_eye_closure_sec": 2.3,
    "microsleep_count": 1,
    "longest_microsleep_sec": 2.3,
    "face_visibility_pct": 97.8
  }
}
```

An Unknown record:

```json
{
  "window_start": "00:25:00",
  "window_end": "00:30:00",
  "fatigue_stage": "unknown",
  "reason": "poor_visibility",
  "evidence": { "face_visibility_pct": 22.0 }
}
```

---

## 8. Limitations

- FaceMesh requires a reasonably visible, front-ish face; severe occlusion,
  extreme angles, sunglasses, or darkness reduce coverage (handled via `unknown`).
- Yawn/nod thresholds are geometric heuristics, not per-driver calibrated.
- Head-pose `solvePnP` uses a generic 3-D model, so absolute angles are
  approximate; nod detection relies on *relative* pitch within a window.
- The SUST-DDD clips are short; multi-window behaviour is exercised on longer
  footage and validated by the windowing tests.

## 9. Future Improvements

- Per-driver baseline calibration (personalised EAR/MAR/pitch baselines).
- Adaptive thresholds for lighting and camera placement.
- Optional gaze / iris cues from FaceMesh refined landmarks.
- Temporal smoothing of stage labels across adjacent windows.
- Tunable rule weights and an evaluation notebook against SUST-DDD labels.

---

## Project Structure

```
src/                 # core offline pipeline
  config.py            # tunable thresholds (typed dataclass)
  utils.py             # logging, timestamps, smoothing, JSON I/O
  eye_metrics.py       # EAR, blinks, PERCLOS, microsleep
  mouth_metrics.py     # MAR, yawn detection
  head_pose.py         # pitch/yaw/roll via solvePnP, nod detection
  feature_extractor.py # FaceMesh per-frame + window aggregation
  video_processor.py   # frame streaming + windowing
  fuzzy_engine.py      # Mamdani fuzzy inference system
  label_generator.py   # score → stage, confidence, Unknown gating
  coverage.py          # run-level coverage report
  reasoning.py         # plain-English explanation bullets
  main.py              # command-line entry point
scripts/
  gui.py               # interactive Tkinter demo (python -m scripts.gui)
  annotate_video.py    # render landmark overlays
  rank_videos.py       # batch ranking helper
docs/images/           # README screenshots
outputs/
  sample_labels.json   # example output
tests/
  test_pipeline.py
  test_coverage_review.py
legacy/                # previous (pre-refactor) implementation, archived
requirements.txt
README.md
```

