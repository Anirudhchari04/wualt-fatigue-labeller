"""CLI entry point for the offline fatigue labeller.

Example
-------
    python scripts/run_labeller.py --video data/sample_input/test_video.mp4 \
        --kss data/sample_input/sample_kss.csv --output labels.csv --verbose
"""

from __future__ import annotations

import datetime as _dt
import os
import sys

import click

# Allow running as a plain script (python scripts/run_labeller.py) by making
# the repository root importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labeller.output import print_summary  # noqa: E402
from labeller.video_pipeline import FatigueLabelPipeline  # noqa: E402


@click.command()
@click.option(
    "--video",
    "video",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to the driver-facing video file.",
)
@click.option(
    "--kss",
    "kss",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Optional KSS self-report CSV (columns: timestamp_unix, kss_score).",
)
@click.option(
    "--output",
    "output",
    default="labels.csv",
    type=click.Path(dir_okay=False),
    help="Output labels CSV path (default: labels.csv).",
)
@click.option(
    "--window-minutes",
    "window_minutes",
    default=30.0,
    type=float,
    help="Window length in minutes (default: 30).",
)
@click.option(
    "--video-start-epoch",
    "video_start_epoch",
    default=0.0,
    type=float,
    help="Unix timestamp of frame 0, used to align KSS probes (default: 0).",
)
@click.option(
    "--verbose",
    is_flag=True,
    default=False,
    help="Print per-window diagnostics while running.",
)
@click.option(
    "--foundry-verify-yawns",
    "foundry_verify_yawns",
    is_flag=True,
    default=False,
    help="Verify yawn candidates with GPT-4o (Azure AI Foundry). Needs internet.",
)
@click.option(
    "--foundry-shift-report",
    "foundry_shift_report",
    is_flag=True,
    default=False,
    help="Generate a plain-English shift report with GPT-4o after labelling.",
)
@click.option(
    "--cu-fatigue-check",
    "cu_fatigue_check",
    is_flag=True,
    default=False,
    help=(
        "Run an Azure AI Content Understanding whole-driver fatigue check per "
        "window (catches blank-stare fatigue, fills Unknown windows). Needs internet."
    ),
)
@click.option(
    "--foundry-endpoint",
    "foundry_endpoint",
    default=None,
    help="Azure AI Foundry endpoint (else uses AZURE_FOUNDRY_ENDPOINT env var).",
)
@click.option(
    "--foundry-key",
    "foundry_key",
    default=None,
    help="Azure AI Foundry API key (else uses AZURE_FOUNDRY_KEY env var).",
)
@click.option(
    "--driver-id",
    "driver_id",
    default="unknown",
    help="Driver identifier, used to name the shift report (default: unknown).",
)
@click.option(
    "--shift-date",
    "shift_date",
    default=None,
    help="Shift date for report naming (default: today, YYYY-MM-DD).",
)
@click.option(
    "--annotate-output",
    "annotate_output",
    default=None,
    type=click.Path(dir_okay=False),
    help=(
        "If set, write an annotated copy of the video to this path with EAR, "
        "PERCLOS, fatigue-stage badge, and face landmarks burned in per frame."
    ),
)
def main(
    video: str,
    kss: str | None,
    output: str,
    window_minutes: float,
    video_start_epoch: float,
    verbose: bool,
    foundry_verify_yawns: bool,
    foundry_shift_report: bool,
    cu_fatigue_check: bool,
    foundry_endpoint: str | None,
    foundry_key: str | None,
    driver_id: str,
    shift_date: str | None,
    annotate_output: str | None,
) -> None:
    """Run offline batch fatigue labelling on a video and write labels.csv."""
    pipeline = FatigueLabelPipeline()

    # Optional Foundry yawn verifier (disables itself cleanly without creds).
    yawn_verifier = None
    if foundry_verify_yawns:
        from labeller.foundry_verifier import FoundryYawnVerifier

        yawn_verifier = FoundryYawnVerifier(
            endpoint=foundry_endpoint, api_key=foundry_key
        )
        if not yawn_verifier.enabled:
            click.echo(
                "WARNING: --foundry-verify-yawns set but no Foundry credentials "
                "found; running offline (yawn counts unchanged)."
            )

    # Optional Content Understanding whole-window fatigue analyzer.
    cu_analyzer = None
    if cu_fatigue_check:
        from labeller.content_understanding_verifier import (
            ContentUnderstandingFatigueAnalyzer,
        )

        cu_analyzer = ContentUnderstandingFatigueAnalyzer()
        if not cu_analyzer.enabled:
            click.echo(
                "WARNING: --cu-fatigue-check set but no Content Understanding "
                "credentials found; running offline (labels unchanged)."
            )

    try:
        labels = pipeline.run(
            video_path=video,
            output_path=output,
            kss_path=kss,
            window_minutes=window_minutes,
            video_start_epoch=video_start_epoch,
            verbose=verbose,
            yawn_verifier=yawn_verifier,
            cu_analyzer=cu_analyzer,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        raise click.ClickException(str(exc))

    print_summary(labels)
    click.echo(f"\nWrote {len(labels)} window label(s) to: {output}")

    # Optional annotated video output.
    if annotate_output:
        from labeller.annotate_video import annotate_video

        annotate_video(video, labels, annotate_output, window_minutes)
        click.echo(f"Annotated video written to: {annotate_output}")


    # Optional GPT-4o shift report (falls back to a local summary without creds).
    if foundry_shift_report:
        from labeller.foundry_shift_analyst import FoundryShiftAnalyst

        resolved_date = shift_date or _dt.date.today().isoformat()
        analyst = FoundryShiftAnalyst(
            endpoint=foundry_endpoint, api_key=foundry_key
        )
        report = analyst.generate_report(labels, driver_id, resolved_date)
        click.echo("\n" + "=" * 78)
        click.echo("SHIFT REPORT")
        click.echo("=" * 78)
        click.echo(report)
        click.echo(
            f"\nSaved report to: data/reports/{driver_id}_{resolved_date}_report.txt"
        )


if __name__ == "__main__":
    main()
