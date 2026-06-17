"""Optional GPT-4o (Azure AI Foundry) plain-English shift report generator.

After all 30-minute windows are labelled, this turns the machine-readable
labels.csv into a short safety report a non-technical fleet supervisor can act
on. If Foundry is not configured it falls back to a deterministic local text
summary, so the feature is always safe to call.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from labeller.foundry_verifier import _load_env
from labeller.thresholds import STAGE_NAMES

logger = logging.getLogger(__name__)

_REQUEST_TIMEOUT_S: float = 30.0

_SYSTEM_PROMPT: str = (
    "You are a fleet safety analyst reviewing driver fatigue data for "
    "Indian commercial truck drivers. You are reviewing ground-truth "
    "fatigue labels generated from a driver-facing camera system.\n"
    "Write a clear, plain-English shift safety report for a fleet supervisor.\n"
    "The supervisor is not technical. Use simple language.\n"
    "Structure: \n"
    "1. Overall shift safety rating (Safe/Caution/Danger)\n"
    "2. Peak fatigue periods (which windows, what time)\n"
    "3. Pattern observations (fatigue building over time?)\n"
    "4. Recommended actions (rest break timing, alert thresholds)\n"
    "5. Data quality notes (any unknown windows, why)\n"
    "Keep it under 300 words. Be direct. No jargon."
)


class FoundryShiftAnalyst:
    """Generate a supervisor-facing shift fatigue report (optional GPT-4o)."""

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str | None = None,
        deployment: str = "gpt-4o",
    ) -> None:
        """Read credentials from args or environment; disable cleanly if absent."""
        _load_env()
        self.endpoint = endpoint or os.getenv("AZURE_FOUNDRY_ENDPOINT")
        self.api_key = api_key or os.getenv("AZURE_FOUNDRY_KEY")
        self.deployment = (
            deployment or os.getenv("AZURE_FOUNDRY_DEPLOYMENT") or "gpt-4o"
        )
        self.api_version = os.getenv("AZURE_FOUNDRY_API_VERSION", "2024-08-01-preview")

        self.enabled = bool(self.endpoint and self.api_key)
        self._client: Any = None

        if not self.enabled:
            logger.warning(
                "FoundryShiftAnalyst disabled: set AZURE_FOUNDRY_ENDPOINT and "
                "AZURE_FOUNDRY_KEY to enable GPT-4o shift reports. "
                "Falling back to a local text summary."
            )

    def _get_client(self) -> Any:
        """Lazily build the Azure OpenAI client (import kept optional)."""
        if self._client is None:
            from openai import AzureOpenAI

            self._client = AzureOpenAI(
                azure_endpoint=self.endpoint,
                api_key=self.api_key,
                api_version=self.api_version,
            )
        return self._client

    @staticmethod
    def _labels_table(labels: list[dict[str, Any]]) -> str:
        """Render labels as a compact pipe-delimited table for the prompt."""
        header = (
            "window_id | start | end | stage | stage_name | confidence | "
            "primary_feature | value | method | notes"
        )
        lines = [header, "-" * len(header)]
        for lb in labels:
            stage = int(lb.get("fatigue_stage", -1))
            lines.append(
                " | ".join(
                    str(x)
                    for x in (
                        lb.get("window_id", "??"),
                        lb.get("start_time", "?"),
                        lb.get("end_time", "?"),
                        stage,
                        STAGE_NAMES.get(stage, "Unknown"),
                        lb.get("confidence", "unknown"),
                        lb.get("primary_feature", "none"),
                        lb.get("feature_value", 0.0),
                        lb.get("method", "video"),
                        lb.get("notes", ""),
                    )
                )
            )
        return "\n".join(lines)

    def _local_summary(
        self, labels: list[dict[str, Any]], driver_id: str, shift_date: str
    ) -> str:
        """Deterministic offline fallback report (no network needed)."""
        total = len(labels)
        stage_counts: dict[int, int] = {}
        peak_stage = -1
        peak_window = None
        for lb in labels:
            stage = int(lb.get("fatigue_stage", -1))
            stage_counts[stage] = stage_counts.get(stage, 0) + 1
            if stage > peak_stage:
                peak_stage = stage
                peak_window = lb
        unknown = stage_counts.get(-1, 0)
        labelled = total - unknown

        if peak_stage >= 4:
            rating = "Danger"
        elif peak_stage >= 2:
            rating = "Caution"
        else:
            rating = "Safe"

        lines = [
            f"SHIFT FATIGUE REPORT (local summary) - driver {driver_id}, {shift_date}",
            "=" * 70,
            f"1. Overall shift safety rating: {rating}",
        ]
        if peak_window is not None and peak_stage >= 0:
            lines.append(
                f"2. Peak fatigue: window {peak_window.get('window_id')} "
                f"[{peak_window.get('start_time')}-{peak_window.get('end_time')}] "
                f"reached Stage {peak_stage} "
                f"({STAGE_NAMES.get(peak_stage, 'Unknown')})."
            )
        else:
            lines.append("2. Peak fatigue: no confident fatigue windows.")
        lines.append("3. Stage distribution:")
        for stage in sorted(stage_counts):
            lines.append(
                f"   Stage {stage} ({STAGE_NAMES.get(stage, 'Unknown')}): "
                f"{stage_counts[stage]} window(s)"
            )
        lines.append(
            "4. Recommended action: schedule a rest break before the peak-fatigue "
            "period above; review any Stage 3-4 windows on camera."
        )
        lines.append(
            f"5. Data quality: {labelled}/{total} windows labelled, "
            f"{unknown} marked unknown (too dark / face not detected / partial)."
        )
        return "\n".join(lines)

    def generate_report(
        self, labels: list[dict[str, Any]], driver_id: str, shift_date: str
    ) -> str:
        """Produce a supervisor report and save it under data/reports/.

        Returns the report text. Uses GPT-4o when enabled, otherwise a local
        deterministic summary. Never raises on a Foundry failure.
        """
        if not self.enabled:
            report = self._local_summary(labels, driver_id, shift_date)
        else:
            try:
                client = self._get_client()
                response = client.chat.completions.create(
                    model=self.deployment,
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Driver: {driver_id}\nShift date: {shift_date}\n\n"
                                f"Fatigue labels (one row per 30-min window):\n"
                                f"{self._labels_table(labels)}"
                            ),
                        },
                    ],
                    max_tokens=600,
                    temperature=0.2,
                    timeout=_REQUEST_TIMEOUT_S,
                )
                report = response.choices[0].message.content.strip()
            except Exception as exc:
                logger.warning(
                    "Foundry shift report failed (%s); using local summary.", exc
                )
                report = self._local_summary(labels, driver_id, shift_date)

        self._save_report(report, driver_id, shift_date)
        return report

    @staticmethod
    def _save_report(report: str, driver_id: str, shift_date: str) -> str:
        """Write the report to data/reports/{driver_id}_{shift_date}_report.txt."""
        out_dir = os.path.join("data", "reports")
        os.makedirs(out_dir, exist_ok=True)
        safe_driver = "".join(c if c.isalnum() or c in "-_" else "_" for c in driver_id)
        safe_date = "".join(c if c.isalnum() or c in "-_" else "_" for c in shift_date)
        path = os.path.join(out_dir, f"{safe_driver}_{safe_date}_report.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(report)
        logger.info("Wrote shift report: %s", path)
        return path
