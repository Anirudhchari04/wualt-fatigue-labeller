"""Command-line entry point for the explainable fatigue labeller.

Examples
--------
Label a single video with the default 5-minute windows::

    python -m src.main --video path/to/d_1.mp4 --output outputs/d_1.json

Use 1-minute windows and label every ``.mp4`` in a folder::

    python -m src.main --input-dir "data/videos" --window 1 --output outputs/labels.json

Run on the SUST-DDD dataset sample::

    python -m src.main --video "C:/.../d_1.mp4"
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

from .config import ALLOWED_WINDOW_SIZES_MINUTES, FatigueConfig
from .label_generator import FatigueLabel, LabelGenerator
from .coverage import summarize
from .utils import configure_logging, get_logger, write_json
from .video_processor import process_video

_logger = get_logger()


def _build_config(args: argparse.Namespace) -> FatigueConfig:
    return FatigueConfig(
        window_size_minutes=args.window,
        target_fps=args.fps,
        ear_threshold=args.ear_threshold,
        mar_threshold=args.mar_threshold,
        microsleep_threshold_sec=args.microsleep_sec,
    )


def _collect_videos(args: argparse.Namespace) -> List[Path]:
    videos: List[Path] = []
    if args.video:
        videos.append(Path(args.video))
    if args.input_dir:
        in_dir = Path(args.input_dir)
        for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
            videos.extend(sorted(in_dir.glob(ext)))
    return videos


def label_video(
    path: Path, config: FatigueConfig, generator: LabelGenerator
) -> List[tuple[FatigueLabel, Dict[str, Any]]]:
    """Process one video and return ``(label, record_dict)`` pairs.

    The record dict is the serialised label plus the ``source_video`` name; the
    label object is retained so the caller can build the coverage report and
    review queue without re-deriving anything.
    """
    _logger.info("Processing %s", path.name)
    windows = process_video(path, config)
    labels = generator.generate_all(windows)
    pairs: List[tuple[FatigueLabel, Dict[str, Any]]] = []
    for label in labels:
        record = label.to_dict()
        record["source_video"] = path.name
        pairs.append((label, record))
    return pairs


def _review_record(label: FatigueLabel, source_video: str) -> Dict[str, Any]:
    """Build a compact review-queue entry for a flagged window."""
    return {
        "video": source_video,
        "window_start": label.window_start,
        "window_end": label.window_end,
        "stage": label.fatigue_stage,
        "confidence": label.confidence,
        "review_reason": label.review_reason,
        "active_failure_modes": list(label.active_failure_modes),
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fatigue-labeller",
        description="Generate explainable driver-fatigue labels from video.",
    )
    parser.add_argument("--video", help="Path to a single input video file.")
    parser.add_argument("--input-dir", help="Directory of videos to label (batch mode).")
    parser.add_argument(
        "--output",
        default="outputs/labels.json",
        help="Path to the JSON output file (default: outputs/labels.json).",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=5,
        choices=ALLOWED_WINDOW_SIZES_MINUTES,
        help="Analysis window size in minutes (default: 5).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=15.0,
        help="Target sampling FPS; 0 = use source FPS (default: 15).",
    )
    parser.add_argument("--ear-threshold", type=float, default=0.20, help="EAR closed threshold.")
    parser.add_argument("--mar-threshold", type=float, default=0.55, help="MAR yawn threshold.")
    parser.add_argument(
        "--microsleep-sec", type=float, default=2.0, help="Microsleep closure threshold (s)."
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    args = parser.parse_args(argv)

    if args.verbose:
        configure_logging(logging.DEBUG)

    videos = _collect_videos(args)
    if not videos:
        parser.error("Provide --video or --input-dir with at least one video.")

    config = _build_config(args)
    generator = LabelGenerator(config)

    all_records: List[Dict[str, Any]] = []
    all_labels: List[FatigueLabel] = []
    review_queue: List[Dict[str, Any]] = []
    for video in videos:
        if not video.exists():
            _logger.warning("Skipping missing file: %s", video)
            continue
        try:
            for label, record in label_video(video, config, generator):
                all_records.append(record)
                all_labels.append(label)
                if label.needs_review:
                    review_queue.append(_review_record(label, video.name))
        except Exception as exc:  # noqa: BLE001 - report and continue batch
            _logger.error("Failed to process %s: %s", video.name, exc)

    if not all_records:
        _logger.error("No labels produced.")
        return 1

    # --- Artifact 1: per-window labels ----------------------------------- #
    out_path = write_json(all_records, args.output)
    _logger.info("Wrote %d label record(s) to %s", len(all_records), out_path)

    # --- Artifact 2: human-review queue ---------------------------------- #
    out_dir = out_path.parent
    review_path = write_json(review_queue, out_dir / "review_queue.json")
    _logger.info("Wrote %d window(s) needing review to %s", len(review_queue), review_path)

    # --- Artifact 3: coverage report ------------------------------------- #
    report = summarize(all_labels, config)
    coverage_path = write_json(report.to_dict(), out_dir / "coverage_report.json")
    _logger.info("Wrote coverage report to %s", coverage_path)

    # --- Console summary -------------------------------------------------- #
    _logger.info("---- Run summary ----")
    _logger.info("Coverage:        %.1f%% (%d/%d confident windows)",
                 report.coverage_percentage, report.confident_windows, report.total_windows)
    _logger.info("Mean confidence: %.3f", report.mean_confidence)
    _logger.info("Unknown windows: %d", report.unknown_windows)
    _logger.info("Review queue:    %d", report.review_windows)
    if not report.meets_60pct_target:
        _logger.warning(
            "Coverage %.1f%% is below the %.0f%% target — many windows need review.",
            report.coverage_percentage, config.coverage_target_pct,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
