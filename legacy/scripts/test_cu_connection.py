"""Smoke-test the Azure AI Content Understanding connection.

Reads credentials from the environment (or a local .env), creates the yawn
analyzer (idempotent), and reports whether the service is reachable. Never
touches the core labelling pipeline.

Usage
-----
    python scripts/test_cu_connection.py
"""

from __future__ import annotations

import os
import sys

# Ensure emoji/UTF-8 output works even when stdout is redirected on Windows.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Allow running as a plain script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Cost-estimate assumptions (documented so they are easy to challenge).
# 14 h shift = 28 windows of 30 min; one whole-window fatigue call per window,
# plus up to a few yawn-verification calls. CU bills per content unit / minute
# of media analysed; this is a rough order-of-magnitude figure only.
WINDOWS_PER_SHIFT: int = 28
CALLS_PER_WINDOW: int = 1
USD_PER_CALL: float = 0.04   # ~5 s sampled clip per window, approximate.


def main() -> int:
    """Create the analyzer and print a verdict + rough cost estimate."""
    from labeller.content_understanding_verifier import (
        ContentUnderstandingYawnVerifier,
    )

    verifier = ContentUnderstandingYawnVerifier()
    if not verifier.enabled:
        print(
            "\u274c Content Understanding connection failed: "
            "AZURE_CONTENT_UNDERSTANDING_ENDPOINT / "
            "AZURE_CONTENT_UNDERSTANDING_KEY not set. "
            "Copy .env.example to .env and fill them in."
        )
        return 1

    if verifier._ensure_analyzer():
        print("\u2705 Content Understanding connection working "
              f"(analyzer '{verifier.analyzer_id}' ready)")
    else:
        print("\u274c Content Understanding reachable but analyzer setup failed "
              "(check the key, endpoint region, and that the resource has "
              "Content Understanding enabled).")
        return 1

    calls = WINDOWS_PER_SHIFT * CALLS_PER_WINDOW
    cost = calls * USD_PER_CALL
    print(
        f"~{calls} API calls per 14h shift "
        f"= ~${cost:.2f} per shift at Content Understanding pricing (estimate)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
