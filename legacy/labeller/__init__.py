"""wualt-fatigue-labeller.

Offline, batch ground-truth fatigue labelling for commercial truck drivers
using a driver-facing camera. PERCLOS-anchored, rule-based, fully transparent.

This is a LABELLING system, not a real-time prediction system. All facial
features are computed with classical math on pretrained MediaPipe FaceMesh
landmarks (no ML training or fine-tuning anywhere in this package).
"""

from labeller.face_features import FaceFeatureExtractor
from labeller.kss_merger import merge_kss
from labeller.output import print_summary, write_labels
from labeller.thresholds import features_to_stage
from labeller.video_pipeline import FatigueLabelPipeline

__all__ = [
    "FaceFeatureExtractor",
    "FatigueLabelPipeline",
    "features_to_stage",
    "merge_kss",
    "print_summary",
    "write_labels",
]

__version__ = "1.0.0"
