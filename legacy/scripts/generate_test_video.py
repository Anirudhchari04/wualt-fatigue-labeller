"""Generate synthetic test assets for the fatigue labeller.

Two modes are supported via ``--mode``:

* ``synthetic_face`` (default): draws a simple cartoon face whose eye openness
  changes over three segments so the pipeline has deterministic input. NOTE:
  MediaPipe FaceMesh is trained on real human faces; a cartoon face may not
  always be detected. This generator is for smoke-testing the plumbing
  end-to-end, not for accuracy validation — use the NTHU-DDD instructions in
  the notebook for real evaluation.

* ``landmark_mock``: bypasses video entirely and writes
  ``data/sample_input/mock_landmarks.json`` — pre-computed per-frame feature
  values (EAR, MAR, nose_y) that simulate three drowsiness segments. This lets
  the rule engine be validated WITHOUT relying on real face detection.

Segments (12 minutes total @ 30 fps, 640x480):
    Segment 1 (min 0-4):  eyes open,          EAR ~ 0.35  -> expect Stage 0-1
    Segment 2 (min 4-8):  eyes half closed,   EAR ~ 0.18  -> expect Stage 2
    Segment 3 (min 8-12): eyes mostly closed, EAR ~ 0.08  -> expect Stage 3-4
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

# Allow running as a plain script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --------------------------------------------------------------------------- #
# Video constants                                                             #
# --------------------------------------------------------------------------- #
WIDTH: int = 640
HEIGHT: int = 480
FPS: int = 30
DURATION_MIN: int = 12
TOTAL_FRAMES: int = DURATION_MIN * 60 * FPS

FACE_CENTER: tuple[int, int] = (WIDTH // 2, HEIGHT // 2)
FACE_RADIUS: int = 150
EYE_OFFSET_X: int = 55          # horizontal distance of each eye from centre
EYE_OFFSET_Y: int = 40          # eyes sit above face centre
EYE_HALF_WIDTH: int = 35        # horizontal eye radius (constant)
MOUTH_Y_OFFSET: int = 70        # mouth below face centre
MOUTH_HALF_WIDTH: int = 60

OUTPUT_VIDEO: str = os.path.join("data", "sample_input", "test_video.mp4")
OUTPUT_KSS: str = os.path.join("data", "sample_input", "sample_kss.csv")
OUTPUT_MOCK: str = os.path.join("data", "sample_input", "mock_landmarks.json")

# --------------------------------------------------------------------------- #
# Mock-landmark segment layout (frames @ 30 fps). Each segment is 4 minutes.  #
# The per-frame EAR/MAR/nose_y values are chosen so the rule engine produces a #
# clean, graded result WITHOUT needing real face detection:                   #
#     Segment 1 -> Stage 0/1 (alert, normal blinking)                         #
#     Segment 2 -> Stage 2   (moderate, driven by 3 yawns)                    #
#     Segment 3 -> Stage 3/4 (severe/microsleep: long closures + head nods)   #
# NOTE: Segment 2's eyes are kept OPEN (EAR 0.30) so the 3 yawns drive the     #
# Moderate label. A literal EAR of 0.17 would put PERCLOS at 1.0 (100% eye     #
# closure), which the NHTSA bands map straight to Stage 4 — masking the        #
# yawn-driven Moderate stage we want to demonstrate here.                      #
# --------------------------------------------------------------------------- #
SEG_FRAMES: int = 4 * 60 * FPS            # 7200 frames per 4-minute segment
EAR_OPEN: float = 0.35
EAR_SEG2_OPEN: float = 0.30
EAR_BLINK: float = 0.10
EAR_CLOSED: float = 0.08
EAR_DEEP_CLOSED: float = 0.05
MAR_CLOSED: float = 0.10
MAR_SEG2_BASE: float = 0.15
MAR_SEG3_BASE: float = 0.12
MAR_YAWN: float = 0.65
NOSE_SEG1: float = 240.0
NOSE_SEG2: float = 242.0
NOSE_SEG3: float = 245.0
NOSE_NOD: float = 265.0           # +20 px drop, exceeds the 15 px nod threshold


def _draw_face(
    eye_openness: float,
    mouth_openness: float,
    nod_offset: int = 0,
) -> np.ndarray:
    """Render one BGR frame of the cartoon face.

    Parameters
    ----------
    eye_openness:
        0.0 (fully closed) to 1.0 (wide open). Controls eye ellipse height.
    mouth_openness:
        0.0 (closed line) to 1.0 (wide-open ellipse). Controls mouth height.
    nod_offset:
        Vertical pixel offset of the whole face, to simulate a head nod.

    Returns
    -------
    np.ndarray
        A (HEIGHT, WIDTH, 3) BGR image.
    """
    frame = np.full((HEIGHT, WIDTH, 3), 220, dtype=np.uint8)  # light background
    cx, cy = FACE_CENTER[0], FACE_CENTER[1] + nod_offset

    # Head.
    cv2.circle(frame, (cx, cy), FACE_RADIUS, (180, 200, 230), thickness=-1)
    cv2.circle(frame, (cx, cy), FACE_RADIUS, (90, 90, 90), thickness=3)

    # Eyes: half-height scales with openness (min 1 px = closed line).
    eye_half_height = max(1, int(round(28 * eye_openness)))
    for sign in (-1, 1):
        ex = cx + sign * EYE_OFFSET_X
        ey = cy - EYE_OFFSET_Y
        cv2.ellipse(
            frame, (ex, ey), (EYE_HALF_WIDTH, eye_half_height),
            0, 0, 360, (255, 255, 255), thickness=-1,
        )
        cv2.ellipse(
            frame, (ex, ey), (EYE_HALF_WIDTH, eye_half_height),
            0, 0, 360, (40, 40, 40), thickness=2,
        )
        # Pupil only visible when the eye is open enough.
        if eye_openness > 0.25:
            cv2.circle(frame, (ex, ey), 10, (20, 20, 20), thickness=-1)

    # Mouth: a line when closed, an ellipse when open (for yawns).
    mouth_half_height = max(1, int(round(45 * mouth_openness)))
    my = cy + MOUTH_Y_OFFSET
    if mouth_openness < 0.1:
        cv2.line(frame, (cx - MOUTH_HALF_WIDTH, my), (cx + MOUTH_HALF_WIDTH, my),
                 (40, 40, 40), thickness=4)
    else:
        cv2.ellipse(frame, (cx, my), (MOUTH_HALF_WIDTH, mouth_half_height),
                    0, 0, 360, (60, 40, 40), thickness=-1)

    # Nose tip marker (helps the head-nod signal have something to track).
    cv2.circle(frame, (cx, cy + 5), 6, (120, 90, 90), thickness=-1)
    return frame


def _segment_params(frame_idx: int) -> tuple[float, float, int]:
    """Return (eye_openness, mouth_openness, nod_offset) for a given frame index.

    Encodes the three drowsiness segments plus periodic blinks, yawns and nods.
    """
    seconds = frame_idx / FPS
    minute = seconds / 60.0

    # Baseline eye openness per segment (maps roughly to the target EAR).
    if minute < 4:
        base_open = 1.0     # EAR ~ 0.35 (wide open)
        long_close = False
    elif minute < 8:
        base_open = 0.45    # EAR ~ 0.18 (half closed)
        long_close = False
    else:
        base_open = 0.18    # EAR ~ 0.08 (mostly closed)
        long_close = True

    eye_openness = base_open

    # Periodic blinks (~ every 4 s, lasting ~0.2 s) in segments 1 and 2.
    if minute < 8 and (frame_idx % (4 * FPS)) < int(0.2 * FPS):
        eye_openness = 0.05

    # Segment 3: multiple 3-second-plus full closures (microsleep) every 20 s.
    if long_close and (frame_idx % (20 * FPS)) < int(3.5 * FPS):
        eye_openness = 0.02

    # Yawns: in segment 2, a 2-second wide-mouth yawn every ~60 s.
    mouth_openness = 0.0
    if 4 <= minute < 8 and (frame_idx % (60 * FPS)) < int(2.0 * FPS):
        mouth_openness = 1.0

    # Head nods: in segment 3, a downward nod (~0.8 s) every ~15 s.
    nod_offset = 0
    if minute >= 8 and (frame_idx % (15 * FPS)) < int(0.8 * FPS):
        nod_offset = 30  # 30 px downward, exceeds the 15 px nod threshold

    return eye_openness, mouth_openness, nod_offset


def generate_video(output_path: str = OUTPUT_VIDEO) -> str:
    """Write the synthetic test video to ``output_path``. Returns the path."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {output_path}")

    try:
        for frame_idx in range(TOTAL_FRAMES):
            eye_open, mouth_open, nod = _segment_params(frame_idx)
            writer.write(_draw_face(eye_open, mouth_open, nod))
            if frame_idx % (FPS * 30) == 0:
                done_min = frame_idx / FPS / 60.0
                print(f"  ... generated {done_min:.1f}/{DURATION_MIN} min", flush=True)
    finally:
        writer.release()

    print(f"Wrote test video: {output_path} ({TOTAL_FRAMES} frames, {FPS} fps)")
    return output_path


def generate_kss(output_path: str = OUTPUT_KSS) -> str:
    """Write a 3-row sample KSS CSV (timestamps in seconds-from-start)."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    # One probe per segment, escalating sleepiness (KSS 1-9).
    rows = [
        (120.0, 2),   # min 2: alert         -> stage 0
        (360.0, 6),   # min 6: moderate      -> stage 2
        (600.0, 8),   # min 10: severe       -> stage 3
    ]
    with open(output_path, "w", encoding="utf-8", newline="") as fh:
        fh.write("timestamp_unix,kss_score\n")
        for ts, score in rows:
            fh.write(f"{ts},{score}\n")
    print(f"Wrote sample KSS: {output_path}")
    return output_path


def generate_mock_landmarks(output_path: str = OUTPUT_MOCK) -> str:
    """Write pre-computed per-frame EAR/MAR/nose_y values to a JSON file.

    The output bypasses real face detection: ``scripts/run_mock_test.py`` feeds
    these arrays straight into the rule engine. Three 4-minute segments simulate
    increasing drowsiness (see module docstring for the design rationale).

    Returns
    -------
    str
        The path that was written.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    ear: list[float] = []
    mar: list[float] = []
    nose_y: list[float] = []

    # ---- Segment 1: alert, eyes open, regular blinks (~15 blinks/min). ---- #
    for j in range(SEG_FRAMES):
        is_blink = (j % (4 * FPS)) < 6           # 6-frame blink every 4 s
        ear.append(EAR_BLINK if is_blink else EAR_OPEN)
        mar.append(MAR_CLOSED)
        nose_y.append(NOSE_SEG1)

    # ---- Segment 2: moderate, eyes open but 3 sustained yawns. ---- #
    yawn_starts = (600, 3600, 6000)              # 3 yawns, 50 frames (1.67 s) each
    for j in range(SEG_FRAMES):
        ear.append(EAR_SEG2_OPEN)
        is_yawn = any(s <= j < s + 50 for s in yawn_starts)
        mar.append(MAR_YAWN if is_yawn else MAR_SEG2_BASE)
        nose_y.append(NOSE_SEG2)

    # ---- Segment 3: severe/microsleep, eyes closed + long closures + nods. ---- #
    closure_starts = (1000, 4000)                # 2 deep closures, 100 frames (3.3 s)
    nod_starts = (500, 2000, 3500, 5500)         # 4 nods, 20 frames (0.67 s) each
    for j in range(SEG_FRAMES):
        is_closure = any(s <= j < s + 100 for s in closure_starts)
        ear.append(EAR_DEEP_CLOSED if is_closure else EAR_CLOSED)
        mar.append(MAR_SEG3_BASE)
        is_nod = any(s <= j < s + 20 for s in nod_starts)
        nose_y.append(NOSE_NOD if is_nod else NOSE_SEG3)

    payload = {
        "fps": FPS,
        "n_frames": len(ear),
        "segment_frames": SEG_FRAMES,
        "description": (
            "Per-frame mock landmark features for offline rule-engine testing. "
            "3 segments (4 min each): alert -> moderate(yawns) -> severe(closures+nods)."
        ),
        "ear": [round(v, 3) for v in ear],
        "mar": [round(v, 3) for v in mar],
        "nose_y": [round(v, 1) for v in nose_y],
    }
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    print(f"Wrote mock landmarks: {output_path} ({len(ear)} frames, {FPS} fps)")
    return output_path


def main() -> None:
    """Generate synthetic test assets according to ``--mode``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("synthetic_face", "landmark_mock"),
        default="synthetic_face",
        help=(
            "synthetic_face: draw a cartoon-face MP4 (+ KSS CSV). "
            "landmark_mock: write mock_landmarks.json and skip the video."
        ),
    )
    args = parser.parse_args()

    if args.mode == "landmark_mock":
        print("Generating mock landmark data...")
        generate_mock_landmarks()
        print("Done.")
        return

    print("Generating synthetic test assets...")
    generate_video()
    generate_kss()
    print("Done.")


if __name__ == "__main__":
    main()
