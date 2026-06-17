"""Run-level coverage tracking for a batch of fatigue labels.

Computes how many analysis windows received a *confident* label so a reviewer
can see, at a glance, whether the run meets the coverage target (default 60%).
A window is "confident" / coverage-eligible only when it is not ``Unknown`` and
its confidence reaches ``confidence_review_threshold``.

No labelling, scoring, or stage logic lives here — this is pure aggregation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List

from .config import FatigueConfig
from .label_generator import FatigueLabel


@dataclass
class CoverageReport:
    """Aggregate coverage statistics for one labelling run."""

    total_windows: int
    confident_windows: int
    unknown_windows: int
    review_windows: int
    coverage_percentage: float
    mean_confidence: float
    stage_distribution: Dict[str, int] = field(default_factory=dict)
    meets_60pct_target: bool = False

    def to_dict(self) -> Dict[str, object]:
        """Serialise the report to a plain dict for JSON output."""
        return asdict(self)


def summarize(
    labels: List[FatigueLabel], config: FatigueConfig
) -> CoverageReport:
    """Aggregate a list of :class:`FatigueLabel` into a :class:`CoverageReport`.

    Parameters
    ----------
    labels:
        All labels produced in the run (across one or more videos).
    config:
        Supplies ``confidence_review_threshold`` and ``coverage_target_pct``.
    """
    total = len(labels)

    confident = sum(1 for lbl in labels if lbl.coverage_eligible)
    unknown = sum(1 for lbl in labels if lbl.fatigue_stage == "unknown")
    review = sum(1 for lbl in labels if lbl.needs_review)

    confidences = [lbl.confidence for lbl in labels if lbl.confidence is not None]
    mean_conf = round(sum(confidences) / len(confidences), 3) if confidences else 0.0

    stage_distribution: Dict[str, int] = {}
    for lbl in labels:
        stage_distribution[lbl.stage_name] = stage_distribution.get(lbl.stage_name, 0) + 1

    coverage_pct = round(100.0 * confident / total, 1) if total else 0.0
    meets_target = coverage_pct >= config.coverage_target_pct

    return CoverageReport(
        total_windows=total,
        confident_windows=confident,
        unknown_windows=unknown,
        review_windows=review,
        coverage_percentage=coverage_pct,
        mean_confidence=mean_conf,
        stage_distribution=stage_distribution,
        meets_60pct_target=meets_target,
    )
