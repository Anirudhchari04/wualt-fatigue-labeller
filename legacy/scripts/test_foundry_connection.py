"""Smoke-test the optional Azure AI Foundry (GPT-4o) connection.

Reads credentials from the environment (or a local .env), sends one tiny text
request, and prints whether the connection works plus a rough per-shift cost
estimate. This never touches the core labelling pipeline.

Usage
-----
    python scripts/test_foundry_connection.py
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

# ----------------------------------------------------------------------------- #
# Cost-estimate assumptions (documented so they are easy to challenge).          #
# A 14 h shift = 28 windows of 30 min. With yawn verification we budget up to    #
# ~10 vision calls per window (the per-window cap), but in practice most windows #
# have 0-2 yawn candidates, so we estimate a typical ~3 calls/window, plus 1     #
# shift-report call. Pricing is a rough GPT-4o figure (USD) and will drift.      #
# ----------------------------------------------------------------------------- #
WINDOWS_PER_SHIFT: int = 28
TYPICAL_CALLS_PER_WINDOW: int = 3
SHIFT_REPORT_CALLS: int = 1
USD_PER_VISION_CALL: float = 0.01   # ~6 small images + short reply, approx.


def main() -> int:
    """Run the connection check and print a verdict + cost estimate."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass

    endpoint = os.getenv("AZURE_FOUNDRY_ENDPOINT")
    api_key = os.getenv("AZURE_FOUNDRY_KEY")
    deployment = os.getenv("AZURE_FOUNDRY_DEPLOYMENT", "gpt-4o")
    api_version = os.getenv("AZURE_FOUNDRY_API_VERSION", "2024-08-01-preview")

    if not endpoint or not api_key:
        print("\u274c Foundry connection failed: AZURE_FOUNDRY_ENDPOINT / "
              "AZURE_FOUNDRY_KEY not set. Copy .env.example to .env and fill it in.")
        return 1

    try:
        from openai import AzureOpenAI

        client = AzureOpenAI(
            azure_endpoint=endpoint, api_key=api_key, api_version=api_version
        )
        response = client.chat.completions.create(
            model=deployment,
            messages=[{"role": "user", "content": "Reply with: FOUNDRY_OK"}],
            max_tokens=10,
            temperature=0.0,
            timeout=15.0,
        )
        reply = (response.choices[0].message.content or "").strip()
        if "FOUNDRY_OK" in reply.upper():
            print("\u2705 Foundry connection working")
        else:
            print(f"\u26a0\ufe0f  Foundry responded but unexpected reply: {reply!r}")
    except Exception as exc:
        print(f"\u274c Foundry connection failed: {exc}")
        return 1

    calls_per_shift = (
        WINDOWS_PER_SHIFT * TYPICAL_CALLS_PER_WINDOW + SHIFT_REPORT_CALLS
    )
    cost = calls_per_shift * USD_PER_VISION_CALL
    print(
        f"~{calls_per_shift} API calls per 14h shift "
        f"= ~${cost:.2f} per shift at GPT-4o pricing"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
