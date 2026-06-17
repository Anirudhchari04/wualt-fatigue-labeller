"""Optional GPT-4o (Azure AI Foundry) verification of yawn candidates.

WHY THIS EXISTS
---------------
The MAR (mouth-aspect-ratio) yawn detector has one big confound for Indian
commercial drivers: gutka/paan chewing, animated talking, drinking tea and
singing all open the mouth and can survive the 1.5 s sustained-MAR filter. This
module sends a short burst of frames around each yawn *candidate* to GPT-4o
vision and asks "is this actually a yawn?", so we only count true yawns.

DESIGN RULES (do not weaken these)
----------------------------------
* This layer is OPTIONAL. If credentials are missing it disables itself and the
  core PERCLOS pipeline runs exactly as before.
* Every network call is wrapped in try/except with a *passthrough* fallback so a
  Foundry outage can NEVER crash or stall the labelling run.
* No calls are made on dark / undetected windows (the caller gates that).
"""

from __future__ import annotations

import base64
import json
import logging
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Request timeout (seconds) for a single Foundry vision call.
_REQUEST_TIMEOUT_S: float = 5.0
# Cost control: never verify more than this many candidates per 30-min window.
_MAX_CALLS_PER_WINDOW: int = 10
# Sample one frame in this many from the ~2 s candidate burst.
_FRAME_SAMPLE_STRIDE: int = 10

_YAWN_PROMPT: str = (
    "You are analyzing a driver-facing camera image from a commercial truck.\n"
    "Look at the driver's mouth region carefully.\n"
    "Is the driver YAWNING in this image?\n"
    "A yawn is: mouth wide open (vertically), sustained, involuntary.\n"
    "NOT a yawn: talking, chewing, drinking, singing, coughing.\n"
    "Answer in JSON only: \n"
    "{verified: bool, confidence: 0-1, reason: string}\n"
    "reason should be one of: yawning, talking, chewing, unclear"
)


def _load_env() -> None:
    """Best-effort load of a local .env file (no error if python-dotenv absent)."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:  # pragma: no cover - optional dependency
        pass


class FoundryYawnVerifier:
    """Verify MAR-triggered yawn candidates with GPT-4o vision (optional)."""

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str | None = None,
        deployment: str = "gpt-4o",
    ) -> None:
        """Read credentials from args or environment; disable cleanly if absent.

        Environment variables (used when the matching argument is None):
            AZURE_FOUNDRY_ENDPOINT, AZURE_FOUNDRY_KEY, AZURE_FOUNDRY_DEPLOYMENT
        """
        _load_env()
        self.endpoint = endpoint or os.getenv("AZURE_FOUNDRY_ENDPOINT")
        self.api_key = api_key or os.getenv("AZURE_FOUNDRY_KEY")
        self.deployment = (
            deployment
            or os.getenv("AZURE_FOUNDRY_DEPLOYMENT")
            or "gpt-4o"
        )
        self.api_version = os.getenv("AZURE_FOUNDRY_API_VERSION", "2024-08-01-preview")

        self.enabled = bool(self.endpoint and self.api_key)
        self._client: Any = None

        if not self.enabled:
            logger.warning(
                "FoundryYawnVerifier disabled: set AZURE_FOUNDRY_ENDPOINT and "
                "AZURE_FOUNDRY_KEY to enable GPT-4o yawn verification. "
                "Core pipeline continues normally."
            )

    # ------------------------------------------------------------------ #
    # Internal helpers                                                    #
    # ------------------------------------------------------------------ #
    def _get_client(self) -> Any:
        """Lazily build the Azure OpenAI client (import kept optional)."""
        if self._client is None:
            from openai import AzureOpenAI  # lazy: only needed when enabled

            self._client = AzureOpenAI(
                azure_endpoint=self.endpoint,
                api_key=self.api_key,
                api_version=self.api_version,
            )
        return self._client

    @staticmethod
    def _encode_jpeg(frame: np.ndarray) -> str | None:
        """Encode a BGR frame as a base64 JPEG data URI payload, or None."""
        try:
            import cv2

            ok, buf = cv2.imencode(".jpg", frame)
            if not ok:
                return None
            return base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception:
            return None

    @staticmethod
    def _parse_json_response(text: str) -> dict[str, Any]:
        """Parse the model's JSON reply, tolerating code fences / extra prose."""
        cleaned = text.strip()
        if cleaned.startswith("```"):
            # Strip ```json ... ``` fences.
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:]
        # Grab the outermost {...} block if there is surrounding prose.
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
        return json.loads(cleaned)

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #
    def verify_yawn(self, frames: list[np.ndarray], timestamp: float) -> dict[str, Any]:
        """Verify a single yawn candidate from ~2 s of frames.

        Parameters
        ----------
        frames:
            Raw BGR frames spanning the candidate (~60 frames at 30 fps).
        timestamp:
            Seconds-from-start of the candidate, for the audit trail.

        Returns
        -------
        dict
            ``{verified, confidence, reason, timestamp, method}``. Always returns
            a usable dict — on any failure it falls back to a passthrough that
            keeps the candidate counted (we never silently drop a yawn).
        """
        if not self.enabled:
            return {
                "verified": True,
                "confidence": 1.0,
                "reason": "foundry_disabled_passthrough",
                "timestamp": timestamp,
                "method": "foundry_gpt4o",
            }

        # Sample every 10th frame -> up to 6 representative frames.
        sampled = frames[::_FRAME_SAMPLE_STRIDE][:6]
        content: list[dict[str, Any]] = [{"type": "text", "text": _YAWN_PROMPT}]
        for frame in sampled:
            b64 = self._encode_jpeg(frame)
            if b64 is None:
                continue
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )

        # If nothing encoded, pass through rather than calling with no images.
        if len(content) == 1:
            return {
                "verified": True,
                "confidence": 0.5,
                "reason": "api_error_passthrough",
                "timestamp": timestamp,
                "method": "foundry_gpt4o",
            }

        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.deployment,
                messages=[{"role": "user", "content": content}],
                max_tokens=120,
                temperature=0.0,
                timeout=_REQUEST_TIMEOUT_S,
            )
            parsed = self._parse_json_response(response.choices[0].message.content)
            return {
                "verified": bool(parsed.get("verified", True)),
                "confidence": float(parsed.get("confidence", 0.5)),
                "reason": str(parsed.get("reason", "unclear")),
                "timestamp": timestamp,
                "method": "foundry_gpt4o",
            }
        except Exception as exc:  # network error, timeout, bad JSON, etc.
            logger.warning("Foundry yawn verification failed (%s); passthrough.", exc)
            return {
                "verified": True,
                "confidence": 0.5,
                "reason": "api_error_passthrough",
                "timestamp": timestamp,
                "method": "foundry_gpt4o",
            }

    def verify_batch(self, yawn_candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Verify several yawn candidates, capped at 10 calls per window.

        Parameters
        ----------
        yawn_candidates:
            Each dict should carry ``frames`` (list[np.ndarray]) and
            ``timestamp`` (float).

        Returns
        -------
        list[dict]
            The same candidates with a ``foundry_verified`` field added. Any
            candidates beyond the per-window cap are passed through unverified
            (counted) so we never under-report due to a rate limit.
        """
        results: list[dict[str, Any]] = []
        for i, candidate in enumerate(yawn_candidates):
            updated = dict(candidate)
            if i < _MAX_CALLS_PER_WINDOW:
                updated["foundry_verified"] = self.verify_yawn(
                    candidate.get("frames", []),
                    float(candidate.get("timestamp", 0.0)),
                )
            else:
                updated["foundry_verified"] = {
                    "verified": True,
                    "confidence": 0.5,
                    "reason": "rate_limit_passthrough",
                    "timestamp": float(candidate.get("timestamp", 0.0)),
                    "method": "foundry_gpt4o",
                }
            results.append(updated)
        return results
