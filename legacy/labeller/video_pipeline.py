"""End-to-end batch labelling pipeline: video (+ optional KSS) -> labels.

Chunks a driver-facing video into fixed windows (default 30 min), extracts
facial fatigue features per frame, aggregates per window, maps to a fatigue
stage, optionally merges KSS self-reports, and writes labels.csv.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import pandas as pd
from tqdm import tqdm

from labeller.face_features import (
    MAR_YAWN_THRESHOLD,
    YAWN_MIN_DURATION_S,
    FaceFeatureExtractor,
)
from labeller.kss_merger import merge_kss
from labeller.output import write_labels
from labeller.thresholds import DETECT_LOW_MIN, features_to_stage


def _format_clock(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


# Per-frame result used when a frame is corrupt / unreadable.
_CORRUPT_FRAME_RESULT: dict[str, Any] = {
    "face_detected": False,
    "ear": None,
    "mar": None,
    "nose_y": None,
    "brightness": float("nan"),
    "is_dark": False,
    "eye_quality": "no_face",
}


class FatigueLabelPipeline:
    """Run offline batch fatigue labelling over a single video file."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """Store extractor configuration (the extractor itself is built in run)."""
        self._min_detection_confidence = min_detection_confidence
        self._min_tracking_confidence = min_tracking_confidence

    @staticmethod
    def _load_kss(kss_path: Optional[str]) -> Optional[pd.DataFrame]:
        """Load the optional KSS CSV, or return None.

        Raises
        ------
        FileNotFoundError
            If a path was given but does not exist.
        """
        if kss_path is None:
            return None
        if not os.path.isfile(kss_path):
            raise FileNotFoundError(f"KSS file not found: {kss_path}")
        return pd.read_csv(kss_path)

    def run(
        self,
        video_path: str,
        output_path: str = "labels.csv",
        kss_path: Optional[str] = None,
        window_minutes: float = 30.0,
        video_start_epoch: float = 0.0,
        verbose: bool = False,
        yawn_verifier: Optional[Any] = None,
        cu_analyzer: Optional[Any] = None,
    ) -> list[dict[str, Any]]:
        """Label a video and write labels.csv.

        Parameters
        ----------
        video_path:
            Path to the driver-facing video file.
        output_path:
            Where to write labels.csv.
        kss_path:
            Optional KSS self-report CSV (columns: timestamp_unix, kss_score).
            Timestamps are interpreted on the same clock as ``video_start_epoch``
            plus elapsed video seconds.
        window_minutes:
            Window length in minutes (default 30).
        video_start_epoch:
            Unix timestamp of frame 0, used to align KSS probes. Default 0 means
            KSS timestamps are treated as seconds-from-start-of-video.
        verbose:
            If True, print per-window diagnostics while running.
        yawn_verifier:
            Optional ``FoundryYawnVerifier``. When provided and enabled, short
            frame bursts around each MAR-triggered yawn candidate are sent to
            GPT-4o to confirm a real yawn (filtering talking/chewing/gutka).
            When None or disabled, the offline MAR yawn count is used unchanged.

        Returns
        -------
        list[dict]
            The window-label dicts that were written.

        Raises
        ------
        FileNotFoundError
            If the video (or a provided KSS file) does not exist.
        RuntimeError
            If the video cannot be opened by OpenCV.
        """
        import cv2

        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        kss_df = self._load_kss(kss_path)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 30.0  # sensible default for dashcams when metadata is missing
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        window_frames = max(1, int(round(window_minutes * 60.0 * fps)))

        # Only capture raw yawn-candidate bursts when a verifier is active.
        verify_yawns = bool(yawn_verifier is not None and getattr(yawn_verifier, "enabled", False))
        yawn_min_frames = YAWN_MIN_DURATION_S * fps
        max_burst_frames = int(round(3.0 * fps))  # cap a candidate burst at ~3 s

        # Retain a bounded set of raw frames per window only when the CU
        # whole-window fatigue analyzer is active (else we keep memory flat).
        cu_enabled = bool(cu_analyzer is not None and getattr(cu_analyzer, "enabled", False))
        cu_frame_cap = int(round(window_frames))  # analyzer samples down internally

        labels: list[dict[str, Any]] = []
        extractor = FaceFeatureExtractor(
            min_detection_confidence=self._min_detection_confidence,
            min_tracking_confidence=self._min_tracking_confidence,
        )

        try:
            progress = tqdm(
                total=total_frames if total_frames > 0 else None,
                desc="Labelling",
                unit="frame",
            )
            frame_buffer: list[dict[str, Any]] = []
            window_index = 0
            frame_index = 0
            # Per-window yawn-candidate capture state (only used when verifying).
            yawn_candidates: list[dict[str, Any]] = []
            open_run_frames: list[Any] = []
            # Per-window raw-frame buffer (only used when CU analysis is active).
            cu_frames: list[Any] = []

            while True:
                ok, frame = cap.read()
                if not ok:
                    break  # end of stream or unreadable tail
                try:
                    fr = extractor.extract_frame(frame)
                    frame_buffer.append(fr)
                except Exception:
                    # Failure mode: corrupt/garbled frame. Record it as an
                    # undetected frame and keep going rather than aborting.
                    fr = _CORRUPT_FRAME_RESULT.copy()
                    frame_buffer.append(fr)

                if cu_enabled and len(cu_frames) < cu_frame_cap:
                    cu_frames.append(frame)

                # Capture raw frames spanning each sustained mouth-open run so a
                # completed yawn candidate can be sent to GPT-4o for verification.
                if verify_yawns:
                    mar = fr.get("mar")
                    if mar is not None and mar > MAR_YAWN_THRESHOLD:
                        if len(open_run_frames) < max_burst_frames:
                            open_run_frames.append(frame)
                    else:
                        if (
                            len(open_run_frames) >= yawn_min_frames
                            and len(yawn_candidates) < 10
                        ):
                            yawn_candidates.append({
                                "frames": open_run_frames,
                                "timestamp": (frame_index - len(open_run_frames)) / fps,
                            })
                        open_run_frames = []

                frame_index += 1
                progress.update(1)

                if len(frame_buffer) >= window_frames:
                    label = self._finalise_window(
                        extractor, frame_buffer, fps, window_index,
                        window_frames, video_start_epoch, kss_df, verbose,
                        yawn_verifier if verify_yawns else None, yawn_candidates,
                        cu_analyzer if cu_enabled else None, cu_frames,
                    )
                    labels.append(label)
                    frame_buffer = []
                    window_index += 1
                    yawn_candidates = []
                    open_run_frames = []
                    cu_frames = []

            # Flush the trailing partial window (handled as possibly-unknown).
            if frame_buffer:
                if verify_yawns and len(open_run_frames) >= yawn_min_frames and len(yawn_candidates) < 10:
                    yawn_candidates.append({
                        "frames": open_run_frames,
                        "timestamp": (frame_index - len(open_run_frames)) / fps,
                    })
                label = self._finalise_window(
                    extractor, frame_buffer, fps, window_index,
                    window_frames, video_start_epoch, kss_df, verbose,
                    yawn_verifier if verify_yawns else None, yawn_candidates,
                    cu_analyzer if cu_enabled else None, cu_frames,
                )
                labels.append(label)

            progress.close()
        finally:
            extractor.close()
            cap.release()

        write_labels(labels, output_path)
        return labels

    def _finalise_window(
        self,
        extractor: FaceFeatureExtractor,
        frame_buffer: list[dict[str, Any]],
        fps: float,
        window_index: int,
        window_frames: int,
        video_start_epoch: float,
        kss_df: Optional[pd.DataFrame],
        verbose: bool,
        yawn_verifier: Optional[Any] = None,
        yawn_candidates: Optional[list[dict[str, Any]]] = None,
        cu_analyzer: Optional[Any] = None,
        cu_frames: Optional[list[Any]] = None,
    ) -> dict[str, Any]:
        """Aggregate one window's frames into a finished label row."""
        features = extractor.compute_window_features(frame_buffer, fps)

        # Optional GPT-4o yawn verification. Only runs on trustworthy windows
        # (face detected, not dark) that actually have yawn candidates, and it
        # can only ever lower the yawn count (filter false positives), never
        # invent yawns. Any failure passes through and leaves the count as-is.
        if (
            yawn_verifier is not None
            and yawn_candidates
            and features.get("yawn_count", 0) > 0
            and features.get("brightness_flag") != "dark"
            and features.get("face_detection_rate", 0.0) >= DETECT_LOW_MIN
        ):
            verified = yawn_verifier.verify_batch(yawn_candidates)
            n_verified = sum(
                1 for c in verified if c.get("foundry_verified", {}).get("verified", True)
            )
            original = int(features["yawn_count"])
            features["yawn_count"] = min(original, n_verified)
            features["yawn_verified_by"] = "foundry_gpt4o"
            features["yawn_original_count"] = original

        label = features_to_stage(features)
        if "yawn_verified_by" in features:
            label["notes"] = (label.get("notes", "") + "; ").lstrip("; ") + (
                f"yawn_verified=foundry({features['yawn_original_count']}"
                f"->{features['yawn_count']})"
            )

        # Window timing (relative seconds + absolute epoch for KSS).
        start_seconds = (window_index * window_frames) / fps
        end_seconds = start_seconds + (len(frame_buffer) / fps)
        window_start_epoch = video_start_epoch + start_seconds
        window_end_epoch = video_start_epoch + end_seconds

        label = merge_kss(label, kss_df, window_start_epoch, window_end_epoch)

        # Optional Content Understanding whole-driver fatigue assessment. This
        # is the broad "identify all fatigue" layer: it can catch blank-stare /
        # head-loll fatigue the geometry misses, fill an Unknown window, or
        # corroborate a confident one. Skipped on dark windows (untrustworthy
        # video) to save API calls. Any failure returns None -> label unchanged.
        if (
            cu_analyzer is not None
            and cu_frames
            and features.get("brightness_flag") != "dark"
        ):
            from labeller.content_understanding_verifier import merge_cu_assessment

            assessment = cu_analyzer.analyze_window(cu_frames, fps)
            label = merge_cu_assessment(label, assessment)

        label["window_id"] = f"{window_index + 1:02d}"
        label["start_time"] = _format_clock(start_seconds)
        label["end_time"] = _format_clock(end_seconds)
        label.setdefault("kss_stage", None)
        label.setdefault("method", "video")
        # Audit-only fields (kept off the CSV by output.write_labels):
        label["_start_seconds"] = start_seconds
        label["_end_seconds"] = end_seconds

        if verbose:
            print(
                f"[window {label['window_id']}] "
                f"PERCLOS={features['perclos']:.3f} "
                f"blink/min={features['blink_rate']:.1f} "
                f"yawns={features['yawn_count']} nods={features['nod_count']} "
                f"detect={features['face_detection_rate']:.0%} "
                f"-> stage={label['fatigue_stage']} "
                f"conf={label['confidence']} method={label['method']}"
            )
        return label
