"""Video reading, frame sub-sampling, and analysis-window orchestration.

Supports arbitrarily long videos by streaming frames and grouping them into
fixed-length windows. Each window is aggregated into a
:class:`~src.feature_extractor.WindowFeatures` as soon as it is complete, so
memory use stays bounded regardless of video duration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List

import cv2

from .config import FatigueConfig
from .feature_extractor import (
    FaceMeshExtractor,
    FrameSignals,
    WindowFeatures,
    aggregate_window,
)
from .utils import get_logger

_logger = get_logger()


@dataclass
class VideoMetadata:
    """Basic properties of the source video."""

    path: str
    source_fps: float
    frame_count: int
    duration_sec: float
    width: int
    height: int


def probe_video(path: str | Path) -> VideoMetadata:
    """Read basic metadata (fps, dimensions, duration) without decoding frames."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    duration = frame_count / fps if fps > 0 else 0.0
    return VideoMetadata(
        path=str(path),
        source_fps=fps if fps > 0 else 30.0,
        frame_count=frame_count,
        duration_sec=duration,
        width=width,
        height=height,
    )


def process_video(path: str | Path, config: FatigueConfig) -> List[WindowFeatures]:
    """Decode ``path`` and return aggregated :class:`WindowFeatures` per window.

    Frames are sub-sampled to ``config.target_fps`` (or kept at source rate when
    ``target_fps == 0``). Frames are bucketed into windows of
    ``config.window_size_seconds``; any trailing partial window is still
    emitted (its shorter coverage will be reflected in its features).
    """
    meta = probe_video(path)
    source_fps = meta.source_fps
    effective_fps = (
        config.target_fps if 0 < config.target_fps < source_fps else source_fps
    )
    frame_step = max(1, int(round(source_fps / effective_fps)))
    window_frames = max(1, int(round(config.window_size_seconds * effective_fps)))

    _logger.info(
        "Video %s | %.1f fps source, sampling at ~%.1f fps (step %d) | "
        "%.1fs duration | %d-frame windows",
        Path(path).name,
        source_fps,
        effective_fps,
        frame_step,
        meta.duration_sec,
        window_frames,
    )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")

    windows: List[WindowFeatures] = []
    buffer: List[FrameSignals] = []
    window_index = 0
    sampled_in_window = 0
    raw_index = -1

    try:
        with FaceMeshExtractor(config) as extractor:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                raw_index += 1
                if raw_index % frame_step != 0:
                    continue

                buffer.append(extractor.process_frame(frame))
                sampled_in_window += 1

                if sampled_in_window >= window_frames:
                    start_sec = window_index * config.window_size_seconds
                    end_sec = start_sec + config.window_size_seconds
                    windows.append(
                        aggregate_window(
                            buffer, window_index, start_sec, end_sec,
                            effective_fps, config,
                        )
                    )
                    _logger.info("Window %d aggregated (%d frames)", window_index, len(buffer))
                    buffer = []
                    sampled_in_window = 0
                    window_index += 1
    finally:
        cap.release()

    # Flush a trailing partial window if it holds any frames.
    if buffer:
        start_sec = window_index * config.window_size_seconds
        covered_sec = len(buffer) / effective_fps if effective_fps > 0 else 0.0
        end_sec = start_sec + min(config.window_size_seconds, covered_sec)
        windows.append(
            aggregate_window(
                buffer, window_index, start_sec, end_sec, effective_fps, config
            )
        )
        _logger.info("Final partial window %d aggregated (%d frames)", window_index, len(buffer))

    return windows
