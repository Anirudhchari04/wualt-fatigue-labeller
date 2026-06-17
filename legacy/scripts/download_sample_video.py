"""Download a public driver-facing demo video and label it with rules + AI.

Downloads a publicly available drowsy-driving research/demo clip (real human
face) so the pipeline can be validated on something other than synthetic data,
then runs the labeller with the Azure AI Content Understanding fatigue layer
turned ON so the AI assessment runs **alongside** the geometric rules.

Uses yt-dlp (free, open source). No paid services.

Run
---
    python scripts/download_sample_video.py
"""

from __future__ import annotations

import os
import subprocess
import sys

# Allow running as a plain script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(REPO_ROOT, "data", "real_input")
OUTPUT_VIDEO = os.path.join(OUTPUT_DIR, "real_driver_test.mp4")
REAL_OUTPUT = os.path.join(REPO_ROOT, "data", "real_output", "real_labels.csv")
ANNOTATED_VIDEO = os.path.join(REPO_ROOT, "data", "real_output", "real_driver_annotated.mp4")

# Default yt-dlp search used only when no URL is passed on the command line.
SEARCH_QUERY = "ytsearch1:drowsy driver detection research demo"
MAX_DURATION_S = 300  # cap at 5 minutes


def _ensure_yt_dlp() -> bool:
    """Make sure yt-dlp is importable/runnable; install it if missing."""
    try:
        subprocess.run(
            [sys.executable, "-m", "yt_dlp", "--version"],
            capture_output=True, check=True,
        )
        return True
    except Exception:
        print("yt-dlp not found; installing (free, open source)...")
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "yt-dlp"], check=True
            )
            return True
        except Exception as exc:
            print(f"Could not install yt-dlp automatically: {exc}")
            return False


def _manual_instructions() -> None:
    """Print fallback instructions when the download cannot proceed."""
    print("-" * 70)
    print("Automatic download failed. To validate on a real video manually:")
    print("  1. Find ANY driver-facing video (your own clip is fine).")
    print(f"  2. Save it as: {OUTPUT_VIDEO}")
    print("  3. Re-run this script, or run the labeller directly:")
    print("       python scripts/run_labeller.py \\")
    print(f"         --video {os.path.relpath(OUTPUT_VIDEO, REPO_ROOT)} \\")
    print(f"         --output {os.path.relpath(REAL_OUTPUT, REPO_ROOT)} \\")
    print("         --window-minutes 1 --cu-fatigue-check --verbose")
    print("-" * 70)


def download_sample(url: str | None = None) -> bool:
    """Download the sample video to data/real_input/. Returns True on success.

    Parameters
    ----------
    url:
        A YouTube URL to download, e.g.
        ``https://www.youtube.com/watch?v=XXXX``. When None, yt-dlp searches
        for a drowsy-driver demo clip automatically.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if os.path.isfile(OUTPUT_VIDEO):
        print(f"Sample video already present: {OUTPUT_VIDEO}")
        return True

    if not _ensure_yt_dlp():
        _manual_instructions()
        return False

    target = url if url else SEARCH_QUERY
    print(f"Downloading: {target}")

    # -f: prefer a compact mp4; --match-filter caps duration; -o sets the path.
    cmd = [
        sys.executable, "-m", "yt_dlp",
        target,
        "--match-filter", f"duration < {MAX_DURATION_S}",
        "-f", "mp4/best",
        "--no-playlist",
        "-o", OUTPUT_VIDEO,
    ]
    try:
        subprocess.run(cmd, check=True)
    except Exception as exc:
        print(f"yt-dlp download failed: {exc}")
        _manual_instructions()
        return False

    if not os.path.isfile(OUTPUT_VIDEO):
        print("Download reported success but no file was written.")
        _manual_instructions()
        return False

    print("Downloaded real test video for pipeline validation")
    return True


def label_sample() -> bool:
    """Run the labeller on the downloaded video with rules + AI (CU) together."""
    os.makedirs(os.path.dirname(REAL_OUTPUT), exist_ok=True)
    cmd = [
        sys.executable, os.path.join("scripts", "run_labeller.py"),
        "--video", os.path.relpath(OUTPUT_VIDEO, REPO_ROOT),
        "--output", os.path.relpath(REAL_OUTPUT, REPO_ROOT),
        # Short windows so a <=5 min clip still yields labels (default is 30 min).
        "--window-minutes", "1",
        # Run the Content Understanding fatigue assessment ALONGSIDE the rules.
        # Disables itself cleanly if no Azure credentials are configured.
        "--cu-fatigue-check",
        "--verbose",
        # Write an annotated video with stage badges + landmarks burned in.
        "--annotate-output", os.path.relpath(ANNOTATED_VIDEO, REPO_ROOT),
    ]
    print("\nRunning labeller (geometric rules + Content Understanding AI)...")
    try:
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)
        return True
    except Exception as exc:
        print(f"Labelling failed: {exc}")
        return False


def main() -> int:
    """Download the sample video then label it with rules + AI.

    Usage
    -----
    Auto-search (finds a drowsy-driver demo clip):
        python scripts/download_sample_video.py

    Paste a specific YouTube link:
        python scripts/download_sample_video.py https://www.youtube.com/watch?v=XXXX
    """
    url = sys.argv[1] if len(sys.argv) > 1 else None
    if url and not url.startswith(("http://", "https://", "www.")):
        print(f"Unrecognised argument: {url!r}")
        print("Usage: python scripts/download_sample_video.py [YouTube-URL]")
        return 1
    if not download_sample(url):
        return 1
    if not label_sample():
        return 1
    print(f"\nWrote real-video labels to: {os.path.relpath(REAL_OUTPUT, REPO_ROOT)}")
    print(f"Annotated video:             {os.path.relpath(ANNOTATED_VIDEO, REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
