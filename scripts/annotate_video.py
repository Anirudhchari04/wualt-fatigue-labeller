"""Annotate a driver video with live metrics and fatigue labels (visual demo).

Produces an output video where every frame shows:
  * the tracked eye / mouth / head-pose landmarks,
  * live EAR, MAR and head pitch,
  * a colour-coded banner with the CURRENT analysis-window fatigue stage,
    score, confidence and the evidence that drove it.

Because SUST-DDD clips are short, this demo uses a configurable *seconds*-length
window (default 5 s) so the label updates several times within a clip. The
labelling logic itself is identical to the production pipeline.

Examples
--------
    python -m scripts.annotate_video \
        --video "<archive>/SUST Driver Drowsiness Dataset/drowsiness/d_1.mp4" \
        --output outputs/d_1_annotated.mp4

    # Stitch several clips into one longer annotated reel:
    python -m scripts.annotate_video \
        --video clipA.mp4 --video clipB.mp4 --output outputs/demo.mp4 --window-seconds 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from src.config import FatigueConfig
from src.eye_metrics import LEFT_EYE_IDX, RIGHT_EYE_IDX
from src.feature_extractor import (
    FaceMeshExtractor,
    FrameSignals,
    aggregate_window,
)
from src.head_pose import POSE_LANDMARK_IDX
from src.label_generator import LabelGenerator
from src.mouth_metrics import MOUTH_IDX
from src.utils import get_logger, seconds_to_timestamp

_logger = get_logger()

# Stage -> BGR banner colour (green -> red), plus grey for unknown.
_STAGE_COLOURS = {
    0: (80, 175, 76),     # green
    1: (60, 200, 180),    # lime/yellow
    2: (0, 200, 255),     # amber
    3: (0, 140, 255),     # orange
    4: (60, 60, 230),     # red
    "unknown": (150, 150, 150),
}


def _draw_points(frame: np.ndarray, pts: np.ndarray, idx, colour) -> None:
    for i in idx:
        x, y = int(pts[i][0]), int(pts[i][1])
        cv2.circle(frame, (x, y), 2, colour, -1)


def _overlay(
    frame: np.ndarray,
    signals: FrameSignals,
    pts: Optional[np.ndarray],
    label_dict: Optional[dict],
) -> None:
    h, w = frame.shape[:2]

    # --- landmark dots -------------------------------------------------- #
    if pts is not None:
        _draw_points(frame, pts, LEFT_EYE_IDX, (0, 255, 0))
        _draw_points(frame, pts, RIGHT_EYE_IDX, (0, 255, 0))
        _draw_points(frame, pts, MOUTH_IDX, (255, 200, 0))
        _draw_points(frame, pts, POSE_LANDMARK_IDX, (255, 0, 255))

    # --- live per-frame metrics (top-left) ------------------------------ #
    ear = f"{signals.ear:.3f}" if signals.ear is not None else "--"
    mar = f"{signals.mar:.3f}" if signals.mar is not None else "--"
    pitch = f"{signals.pose.pitch:+.1f}" if signals.pose else "--"
    lines = [f"EAR {ear}", f"MAR {mar}", f"Pitch {pitch}"]
    if not signals.face_detected:
        lines = ["NO FACE"]
    for i, text in enumerate(lines):
        y = 24 + i * 22
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # --- fatigue banner (bottom) ---------------------------------------- #
    banner_h = 96
    if label_dict is None:
        colour = (90, 90, 90)
        title = "Analysing first window..."
        sub = ""
    else:
        stage = label_dict["fatigue_stage"]
        colour = _STAGE_COLOURS.get(stage, (150, 150, 150))
        if stage == "unknown":
            title = f"UNKNOWN  ({label_dict.get('reason', '')})"
            sub = f"face_visibility {label_dict['evidence']['face_visibility_pct']}%"
        else:
            ev = label_dict["evidence"]
            title = (
                f"STAGE {stage}: {label_dict['stage_name']}   "
                f"score {label_dict['fatigue_score']}   "
                f"conf {label_dict['confidence']}"
            )
            sub = (
                f"eye_closure {ev['eye_closure_pct']}%  "
                f"yawns {ev['yawn_count']}  nods {ev['head_nods']}  "
                f"max_closure {ev['max_eye_closure_sec']}s"
            )

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - banner_h), (w, h), colour, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    cv2.putText(frame, title, (14, h - banner_h + 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    if sub:
        cv2.putText(frame, sub, (14, h - banner_h + 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def annotate(
    videos: List[Path],
    output: Path,
    window_seconds: float,
    target_fps: float,
) -> None:
    config = FatigueConfig(window_size_minutes=1)  # supplies thresholds only
    generator = LabelGenerator(config)

    # Probe the first video for output geometry.
    first = cv2.VideoCapture(str(videos[0]))
    if not first.isOpened():
        raise FileNotFoundError(videos[0])
    src_fps = float(first.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(first.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(first.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first.release()

    effective_fps = target_fps if 0 < target_fps < src_fps else src_fps
    frame_step = max(1, int(round(src_fps / effective_fps)))
    window_frames = max(1, int(round(window_seconds * effective_fps)))

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), effective_fps, (width, height)
    )

    buffer: List[FrameSignals] = []
    current_label: Optional[dict] = None
    window_index = 0
    global_time = 0.0

    _logger.info(
        "Annotating %d video(s) -> %s | %.1f fps out | %.0fs windows",
        len(videos), output, effective_fps, window_seconds,
    )

    with FaceMeshExtractor(config) as extractor:
        for video in videos:
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                _logger.warning("Skipping unreadable %s", video)
                continue
            raw_index = -1
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                raw_index += 1
                if raw_index % frame_step != 0:
                    continue
                if (frame.shape[1], frame.shape[0]) != (width, height):
                    frame = cv2.resize(frame, (width, height))

                signals, pts = extractor.process_frame_detailed(frame)
                buffer.append(signals)

                _overlay(frame, signals, pts, current_label)
                writer.write(frame)
                global_time += 1.0 / effective_fps

                if len(buffer) >= window_frames:
                    start = window_index * window_seconds
                    feats = aggregate_window(
                        buffer, window_index, start, start + window_seconds,
                        effective_fps, config,
                    )
                    current_label = generator.generate(feats).to_dict()
                    _logger.info(
                        "Window %d (%s): stage=%s score=%s",
                        window_index,
                        seconds_to_timestamp(start),
                        current_label["fatigue_stage"],
                        current_label.get("fatigue_score"),
                    )
                    buffer = []
                    window_index += 1
            cap.release()

    writer.release()
    _logger.info("Wrote annotated video: %s", output)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Annotate driver video with fatigue labels.")
    parser.add_argument("--video", action="append", required=True,
                        help="Input video (repeat to stitch several clips).")
    parser.add_argument("--output", default="outputs/annotated.mp4", help="Output mp4 path.")
    parser.add_argument("--window-seconds", type=float, default=5.0,
                        help="Demo analysis-window length in seconds (default 5).")
    parser.add_argument("--fps", type=float, default=15.0,
                        help="Target/output FPS; 0 = source FPS (default 15).")
    args = parser.parse_args(argv)

    videos = [Path(v) for v in args.video]
    missing = [v for v in videos if not v.exists()]
    if missing:
        parser.error(f"Missing video(s): {', '.join(str(m) for m in missing)}")

    annotate(videos, Path(args.output), args.window_seconds, args.fps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
