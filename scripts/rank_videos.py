"""Rank dataset videos by peak fatigue score (batch analysis).

Processes a set of videos with the standard pipeline and ranks them by the
highest single-window fatigue score each one reaches. Useful for finding the
most-fatigued clips in a dataset for review or demos.

Example
-------
    python -m scripts.rank_videos \
        --input-dir "<archive>/SUST Driver Drowsiness Dataset/drowsiness" \
        --window-seconds 5 --limit 80 --top 15
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2

from src.config import FatigueConfig
from src.feature_extractor import FaceMeshExtractor, FrameSignals, aggregate_window
from src.label_generator import LabelGenerator
from src.utils import get_logger

_logger = get_logger()


def analyse_video(
    path: Path,
    extractor: FaceMeshExtractor,
    generator: LabelGenerator,
    config: FatigueConfig,
    window_seconds: float,
    target_fps: float,
) -> Optional[dict]:
    """Return the peak-fatigue window summary for one video (or None if unreadable)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    eff_fps = target_fps if 0 < target_fps < src_fps else src_fps
    step = max(1, int(round(src_fps / eff_fps)))
    win_frames = max(1, int(round(window_seconds * eff_fps)))

    buffer: List[FrameSignals] = []
    win_index = 0
    raw = -1
    best: Optional[dict] = None
    n_windows = 0

    def consider(feats) -> None:
        nonlocal best, n_windows
        label = generator.generate(feats)
        n_windows += 1
        score = label.fatigue_score if label.fatigue_score is not None else -1.0
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "stage": label.fatigue_stage,
                "stage_name": label.stage_name,
                "evidence": label.evidence,
                "confidence": label.confidence,
            }

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw += 1
        if raw % step != 0:
            continue
        buffer.append(extractor.process_frame(frame))
        if len(buffer) >= win_frames:
            start = win_index * window_seconds
            consider(aggregate_window(buffer, win_index, start, start + window_seconds,
                                      eff_fps, config))
            buffer = []
            win_index += 1
    if buffer:
        start = win_index * window_seconds
        consider(aggregate_window(buffer, win_index, start,
                                  start + len(buffer) / eff_fps, eff_fps, config))
    cap.release()

    if best is None:
        return None
    best["video"] = path.name
    best["windows"] = n_windows
    return best


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rank videos by peak fatigue score.")
    parser.add_argument("--input-dir", required=True, help="Directory of videos.")
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--limit", type=int, default=0,
                        help="Max number of videos to process (0 = all).")
    parser.add_argument("--top", type=int, default=15, help="How many to print.")
    args = parser.parse_args(argv)

    in_dir = Path(args.input_dir)
    videos: List[Path] = []
    for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
        videos.extend(sorted(in_dir.glob(ext)))
    if args.limit > 0:
        videos = videos[: args.limit]
    if not videos:
        parser.error(f"No videos found in {in_dir}")

    config = FatigueConfig(window_size_minutes=1)
    generator = LabelGenerator(config)
    results: List[dict] = []

    _logger.info("Ranking %d videos (window=%.0fs)...", len(videos), args.window_seconds)
    with FaceMeshExtractor(config) as extractor:
        for i, video in enumerate(videos, 1):
            res = analyse_video(video, extractor, generator, config,
                                args.window_seconds, args.fps)
            if res:
                results.append(res)
            if i % 10 == 0:
                _logger.info("  processed %d/%d", i, len(videos))

    results.sort(key=lambda r: r["score"], reverse=True)

    print("\n=== Peak fatigue score per video (highest first) ===")
    print(f"{'rank':>4}  {'video':<12} {'score':>6} {'stage':>5}  {'stage_name':<26} "
          f"{'eye%':>5} {'yawns':>5} {'nods':>4} {'maxclose':>8}")
    for rank, r in enumerate(results[: args.top], 1):
        ev = r["evidence"]
        print(f"{rank:>4}  {r['video']:<12} {r['score']:>6.1f} {str(r['stage']):>5}  "
              f"{r['stage_name']:<26} {ev['eye_closure_pct']:>5} {ev['yawn_count']:>5} "
              f"{ev['head_nods']:>4} {ev['max_eye_closure_sec']:>7}s")

    if results:
        top = results[0]
        print(f"\nHighest fatigue: {top['video']} -> score {top['score']:.1f} "
              f"(Stage {top['stage']}: {top['stage_name']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
