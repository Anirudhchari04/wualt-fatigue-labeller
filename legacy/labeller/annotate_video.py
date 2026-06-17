"""Render an annotated copy of a driver-facing video.

For every frame the overlay shows:
  - Coloured stage badge  (green=Alert … red=Microsleep)
  - PERCLOS, EAR, MAR, blinks/min, yawns, nods from the window that frame
    belongs to
  - MediaPipe face-mesh landmarks (eye + mouth contours only — keeps it clean)
  - Confidence + primary feature text

Usage (standalone)
------------------
    python -m labeller.annotate_video \\
        --video  data/real_input/real_driver_test.mp4 \\
        --labels data/real_output/real_labels.csv \\
        --output data/real_output/real_driver_annotated.mp4

Called from run_labeller.py via annotate_video(video_path, labels, output_path).
"""

from __future__ import annotations

import math
import os
from typing import Any

import cv2
import numpy as np

# ── Stage display configuration ────────────────────────────────────────────────
_STAGE_META: dict[int, tuple[str, tuple[int, int, int]]] = {
    # stage: (label text,  BGR colour)
    0: ("ALERT",        (0,   200,  0)),
    1: ("MILD",         (0,   200, 200)),
    2: ("MODERATE",     (0,   165, 255)),
    3: ("SEVERE",       (0,    60, 255)),
    4: ("MICROSLEEP",   (0,     0, 200)),
    -1: ("UNKNOWN",     (150, 150, 150)),
}

# MediaPipe face-mesh indices for eyes + lips (subset — enough to show shape)
_LEFT_EYE_IDX  = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
_RIGHT_EYE_IDX = [33,  7,   163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
_LIPS_IDX      = [61,  185, 40,  39,  37,  0,   267, 269, 270, 409, 291,
                  375, 321, 405, 314, 17,  84,  181, 91,  146, 61]


def _draw_landmarks(frame: np.ndarray, landmarks: list[tuple[float, float]]) -> None:
    """Draw eye and lip contours onto *frame* in-place."""
    h, w = frame.shape[:2]

    def pt(idx: int) -> tuple[int, int]:
        x, y = landmarks[idx]
        return int(x * w), int(y * h)

    for group, colour in (
        (_LEFT_EYE_IDX,  (0, 255,   0)),
        (_RIGHT_EYE_IDX, (0, 255,   0)),
        (_LIPS_IDX,      (0, 200, 200)),
    ):
        pts = np.array([pt(i) for i in group], dtype=np.int32)
        cv2.polylines(frame, [pts], isClosed=True, color=colour, thickness=1)


def _draw_overlay(
    frame: np.ndarray,
    label: dict[str, Any],
    frame_ear: float | None,
    frame_mar: float | None,
    landmarks: list[tuple[float, float]] | None,
) -> None:
    """Burn text + coloured badge onto *frame* in-place."""
    h, w = frame.shape[:2]

    stage = label.get("fatigue_stage", -1)
    stage_name, colour = _STAGE_META.get(stage, _STAGE_META[-1])
    conf  = label.get("confidence", "?")
    feat  = label.get("primary_feature", "")
    perclos = label.get("perclos", None)
    blink   = label.get("blink_rate", None)
    yawns   = label.get("yawn_count", None)
    nods    = label.get("nod_count", None)
    method  = label.get("method", "video")

    # ── stage badge (top-right) ────────────────────────────────────────────────
    badge_w, badge_h = 220, 40
    x0, y0 = w - badge_w - 8, 8
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + badge_w, y0 + badge_h), colour, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(
        frame, stage_name,
        (x0 + 8, y0 + badge_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA,
    )

    # ── metrics panel (top-left) ───────────────────────────────────────────────
    lines: list[str] = []
    if perclos is not None:
        lines.append(f"PERCLOS : {perclos:.3f}")
    if frame_ear is not None:
        lines.append(f"EAR     : {frame_ear:.3f}")
    if frame_mar is not None:
        lines.append(f"MAR     : {frame_mar:.3f}")
    if blink is not None:
        lines.append(f"Blinks  : {blink:.1f}/min")
    if yawns is not None:
        lines.append(f"Yawns   : {yawns}")
    if nods is not None:
        lines.append(f"Nods    : {nods}")
    lines.append(f"Conf    : {conf}")
    if feat:
        lines.append(f"Feature : {feat}")
    if method and method != "video":
        lines.append(f"Method  : {method}")

    font_scale, thickness, line_h = 0.45, 1, 18
    pad = 6
    panel_w = 190
    panel_h = len(lines) * line_h + pad * 2
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (4, 4), (4 + panel_w, 4 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay2, 0.45, frame, 0.55, 0, frame)
    for i, text in enumerate(lines):
        cv2.putText(
            frame, text,
            (8, pad + (i + 1) * line_h),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA,
        )

    # ── face landmarks ────────────────────────────────────────────────────────
    if landmarks:
        _draw_landmarks(frame, landmarks)


def annotate_video(
    video_path: str,
    labels: list[dict[str, Any]],
    output_path: str,
    window_minutes: float = 30.0,
) -> None:
    """Write *output_path* — a copy of *video_path* with fatigue annotations.

    Parameters
    ----------
    video_path:
        Original (un-annotated) driver video.
    labels:
        List of window-label dicts returned by ``FatigueLabelPipeline.run()``.
    output_path:
        Where to write the annotated video (MP4 / H.264).
    window_minutes:
        Must match the window length used during labelling.
    """
    from labeller.face_features import FaceFeatureExtractor

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for annotation: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    window_frames = max(1, int(round(window_minutes * 60.0 * fps)))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    extractor = FaceFeatureExtractor()
    frame_index = 0

    try:
        print(f"Rendering annotated video → {output_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        from tqdm import tqdm
        pbar = tqdm(total=total if total > 0 else None, desc="Annotating", unit="frame")

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Which window does this frame belong to?
            win_idx = frame_index // window_frames
            win_idx = min(win_idx, len(labels) - 1)
            label = labels[win_idx]

            # Re-extract frame-level features for live EAR/MAR + landmarks.
            try:
                fr = extractor.extract_frame(frame)
                ear = fr.get("ear")
                mar = fr.get("mar")
                # FaceFeatureExtractor stores raw landmark list in the result
                # only when face_detected=True (added in this annotate pass).
                lm: list[tuple[float, float]] | None = fr.get("landmarks")
            except Exception:
                ear, mar, lm = None, None, None

            _draw_overlay(frame, label, ear, mar, lm)
            out.write(frame)
            frame_index += 1
            pbar.update(1)

        pbar.close()
    finally:
        extractor.close()
        cap.release()
        out.release()

    print(f"Done. Wrote {frame_index} annotated frames to: {output_path}")


# ── CLI entry point ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description="Render annotated fatigue video.")
    parser.add_argument("--video",  required=True, help="Input video path.")
    parser.add_argument("--labels", required=True, help="labels.csv written by the pipeline.")
    parser.add_argument("--output", required=True, help="Output annotated .mp4 path.")
    parser.add_argument("--window-minutes", type=float, default=30.0,
                        help="Window length used when labelling (default 30).")
    args = parser.parse_args()

    df = pd.read_csv(args.labels)
    label_list = df.to_dict("records")
    annotate_video(args.video, label_list, args.output, args.window_minutes)
