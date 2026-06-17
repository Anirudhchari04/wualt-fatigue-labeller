"""Explainable driver-fatigue ground-truth labeller.

A fully offline, rule-and-fuzzy-logic pipeline (no ML training, no cloud APIs)
that turns driver-facing video into defensible, evidence-bearing fatigue labels.
"""

from __future__ import annotations

from .config import (
    DEFAULT_CONFIG,
    STAGE_NAMES,
    FatigueConfig,
)
from .coverage import CoverageReport, summarize
from .feature_extractor import WindowFeatures
from .fuzzy_engine import FatigueFuzzyEngine, FuzzyResult
from .label_generator import FatigueLabel, LabelGenerator, score_to_stage
from .video_processor import process_video, probe_video

__all__ = [
    "DEFAULT_CONFIG",
    "STAGE_NAMES",
    "FatigueConfig",
    "CoverageReport",
    "summarize",
    "WindowFeatures",
    "FatigueFuzzyEngine",
    "FuzzyResult",
    "FatigueLabel",
    "LabelGenerator",
    "score_to_stage",
    "process_video",
    "probe_video",
]

__version__ = "1.0.0"
