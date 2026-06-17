"""Optional Azure AI Content Understanding verification of yawn candidates.

WHY THIS EXISTS
---------------
Same job as ``FoundryYawnVerifier`` (filter false-positive yawns from gutka
chewing / talking / drinking), but using **Azure AI Content Understanding**
instead of GPT-4o chat. Content Understanding analyses the short 2-second video
clip *directly* (it sees motion, not 6 stills) and returns structured fields,
which is cheaper and cleaner for offline batch labelling.

This class is a DROP-IN for ``FoundryYawnVerifier``: same ``__init__`` shape,
same ``verify_yawn`` / ``verify_batch`` signatures and return dicts, so the
pipeline and CLI need no changes to switch backends.

DESIGN RULES (do not weaken these)
----------------------------------
* OPTIONAL. Missing credentials -> ``self.enabled = False`` and the core
  PERCLOS pipeline runs unchanged.
* Every network call is wrapped in try/except with a *passthrough* fallback so
  an outage can NEVER crash or stall a labelling run.
* No calls on dark / undetected windows (the caller gates that).
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from typing import Any

import numpy as np

from labeller.foundry_verifier import _load_env

logger = logging.getLogger(__name__)

# Timeouts / limits.
_SUBMIT_TIMEOUT_S: float = 10.0
_POLL_TIMEOUT_S: float = 20.0      # total seconds to wait for an async result
_POLL_INTERVAL_S: float = 1.0
_MAX_CALLS_PER_WINDOW: int = 10    # cost control, mirrors the Foundry verifier
_DEFAULT_API_VERSION: str = "2024-12-01-preview"

# A compact analyzer schema describing exactly what we want extracted from the
# clip. mouth_state is the field that resolves the yawn-vs-chewing confound.
_YAWN_ANALYZER_FIELDS: dict[str, Any] = {
    "mouth_state": {
        "type": "string",
        "method": "classify",
        "description": (
            "The driver's mouth activity in the clip. 'yawning' = mouth wide "
            "open vertically, sustained and involuntary. Otherwise classify the "
            "actual activity."
        ),
        "enum": ["yawning", "talking", "chewing", "drinking", "closed", "unclear"],
    },
    "confidence": {
        "type": "number",
        "method": "generate",
        "description": "0-1 confidence that mouth_state is correct.",
    },
}


class ContentUnderstandingYawnVerifier:
    """Verify MAR-triggered yawn candidates with Azure AI Content Understanding."""

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str | None = None,
        analyzer_id: str = "wualt-yawn-verifier",
    ) -> None:
        """Read credentials from args or environment; disable cleanly if absent.

        Environment variables (used when the matching argument is None):
            AZURE_CONTENT_UNDERSTANDING_ENDPOINT
            AZURE_CONTENT_UNDERSTANDING_KEY
            AZURE_CONTENT_UNDERSTANDING_ANALYZER (optional)
            AZURE_CONTENT_UNDERSTANDING_API_VERSION (optional)
        """
        _load_env()
        self.endpoint = (
            endpoint or os.getenv("AZURE_CONTENT_UNDERSTANDING_ENDPOINT")
        )
        self.api_key = api_key or os.getenv("AZURE_CONTENT_UNDERSTANDING_KEY")
        self.analyzer_id = (
            analyzer_id
            or os.getenv("AZURE_CONTENT_UNDERSTANDING_ANALYZER")
            or "wualt-yawn-verifier"
        )
        self.api_version = os.getenv(
            "AZURE_CONTENT_UNDERSTANDING_API_VERSION", _DEFAULT_API_VERSION
        )

        if self.endpoint:
            self.endpoint = self.endpoint.rstrip("/")
        self.enabled = bool(self.endpoint and self.api_key)
        self._analyzer_ready = False

        if not self.enabled:
            logger.warning(
                "ContentUnderstandingYawnVerifier disabled: set "
                "AZURE_CONTENT_UNDERSTANDING_ENDPOINT and "
                "AZURE_CONTENT_UNDERSTANDING_KEY to enable. "
                "Core pipeline continues normally."
            )

    # ------------------------------------------------------------------ #
    # Internal helpers                                                    #
    # ------------------------------------------------------------------ #
    def _headers(self) -> dict[str, str]:
        """Auth + content headers for the Content Understanding REST API."""
        return {
            "Ocp-Apim-Subscription-Key": self.api_key,
            "Content-Type": "application/json",
        }

    def _ensure_analyzer(self) -> bool:
        """Create the yawn analyzer if it does not exist yet (idempotent).

        Returns True if the analyzer is usable, False on any failure (caller
        then passes through). Safe to call repeatedly; only acts once.
        """
        if self._analyzer_ready:
            return True
        import requests

        url = (
            f"{self.endpoint}/contentunderstanding/analyzers/"
            f"{self.analyzer_id}?api-version={self.api_version}"
        )
        body = {
            "description": "WUALT driver yawn vs chewing/talking verifier.",
            "scenario": "videoShot",
            "fieldSchema": {"fields": _YAWN_ANALYZER_FIELDS},
        }
        try:
            resp = requests.put(
                url, headers=self._headers(), json=body, timeout=_SUBMIT_TIMEOUT_S
            )
            # 200/201 = created, 409 = already exists -> both fine.
            if resp.status_code in (200, 201, 409):
                self._analyzer_ready = True
                return True
            logger.warning(
                "Content Understanding analyzer setup returned %s: %s",
                resp.status_code, resp.text[:200],
            )
            return False
        except Exception as exc:
            logger.warning("Content Understanding analyzer setup failed: %s", exc)
            return False

    @staticmethod
    def _write_clip(frames: list[np.ndarray], fps: float = 30.0) -> str | None:
        """Write frames to a temporary .mp4 and return its path, or None."""
        if not frames:
            return None
        try:
            import cv2

            h, w = frames[0].shape[:2]
            fd, path = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            writer = cv2.VideoWriter(
                path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
            )
            if not writer.isOpened():
                return None
            for fr in frames:
                writer.write(fr)
            writer.release()
            return path
        except Exception:
            return None

    def _analyze_clip(self, clip_path: str) -> dict[str, Any] | None:
        """Submit a clip, poll for the structured result, return parsed fields."""
        import requests

        # Submit (binary upload).
        submit_url = (
            f"{self.endpoint}/contentunderstanding/analyzers/{self.analyzer_id}:analyze"
            f"?api-version={self.api_version}"
        )
        try:
            with open(clip_path, "rb") as fh:
                resp = requests.post(
                    submit_url,
                    headers={
                        "Ocp-Apim-Subscription-Key": self.api_key,
                        "Content-Type": "video/mp4",
                    },
                    data=fh.read(),
                    timeout=_SUBMIT_TIMEOUT_S,
                )
            if resp.status_code not in (200, 202):
                logger.warning(
                    "Content Understanding analyze returned %s", resp.status_code
                )
                return None

            # Async: follow the operation-location until it succeeds.
            op_url = resp.headers.get("operation-location")
            if resp.status_code == 200 and not op_url:
                return self._extract_fields(resp.json())
            if not op_url:
                return None

            deadline = time.monotonic() + _POLL_TIMEOUT_S
            while time.monotonic() < deadline:
                poll = requests.get(
                    op_url, headers=self._headers(), timeout=_SUBMIT_TIMEOUT_S
                )
                data = poll.json()
                status = str(data.get("status", "")).lower()
                if status in ("succeeded", "completed"):
                    return self._extract_fields(data)
                if status in ("failed", "error"):
                    return None
                time.sleep(_POLL_INTERVAL_S)
            return None  # timed out
        except Exception as exc:
            logger.warning("Content Understanding analyze failed: %s", exc)
            return None

    @staticmethod
    def _extract_fields(payload: dict[str, Any]) -> dict[str, Any]:
        """Pull mouth_state / confidence out of a CU result envelope."""
        # The result shape varies by API version; probe the common locations.
        result = payload.get("result", payload)
        contents = result.get("contents") or result.get("documents") or []
        fields: dict[str, Any] = {}
        if contents:
            fields = contents[0].get("fields", {})
        elif "fields" in result:
            fields = result["fields"]

        def _val(name: str) -> Any:
            f = fields.get(name, {})
            if isinstance(f, dict):
                return (
                    f.get("valueString")
                    or f.get("valueNumber")
                    or f.get("value")
                )
            return f

        return {
            "mouth_state": _val("mouth_state"),
            "confidence": _val("confidence"),
        }

    # ------------------------------------------------------------------ #
    # Public API (identical signatures to FoundryYawnVerifier)            #
    # ------------------------------------------------------------------ #
    def verify_yawn(self, frames: list[np.ndarray], timestamp: float) -> dict[str, Any]:
        """Verify a single yawn candidate from ~2 s of frames.

        Returns a dict ``{verified, confidence, reason, timestamp, method}``.
        Always returns a usable dict; any failure falls back to a passthrough
        that keeps the candidate counted (we never silently drop a yawn).
        """
        if not self.enabled:
            return {
                "verified": True,
                "confidence": 1.0,
                "reason": "content_understanding_disabled_passthrough",
                "timestamp": timestamp,
                "method": "content_understanding",
            }

        if not self._ensure_analyzer():
            return self._passthrough(timestamp)

        clip_path = self._write_clip(frames)
        if clip_path is None:
            return self._passthrough(timestamp)

        try:
            fields = self._analyze_clip(clip_path)
        finally:
            try:
                os.remove(clip_path)
            except OSError:
                pass

        if not fields or fields.get("mouth_state") is None:
            return self._passthrough(timestamp)

        reason = str(fields["mouth_state"]).lower()
        try:
            confidence = float(fields.get("confidence") or 0.5)
        except (TypeError, ValueError):
            confidence = 0.5

        return {
            "verified": reason == "yawning",
            "confidence": confidence,
            "reason": reason,
            "timestamp": timestamp,
            "method": "content_understanding",
        }

    @staticmethod
    def _passthrough(timestamp: float) -> dict[str, Any]:
        """Error passthrough: keep the candidate counted (verified=True)."""
        return {
            "verified": True,
            "confidence": 0.5,
            "reason": "api_error_passthrough",
            "timestamp": timestamp,
            "method": "content_understanding",
        }

    def verify_batch(self, yawn_candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Verify several yawn candidates, capped at 10 calls per window."""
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
                    "method": "content_understanding",
                }
            results.append(updated)
        return results


# --------------------------------------------------------------------------- #
# Full-window fatigue assessment (the broader "identify all fatigue" layer).  #
# --------------------------------------------------------------------------- #
# This analyser looks at the WHOLE driver, not just the mouth, so it can catch
# the one failure mode the geometric rule engine is blind to: a fatigued driver
# who shows NO yawning and NO obvious blink change but has a glazed, blank stare
# or a slow head loll. It returns a stage 0-4 with a plain-text visual reason.
_FATIGUE_ANALYZER_FIELDS: dict[str, Any] = {
    "fatigue_stage": {
        "type": "string",
        "method": "classify",
        "description": (
            "Overall driver fatigue from visible cues across the clip. "
            "0=alert; 1=mild (occasional long blinks, mild yawning); "
            "2=moderate (frequent yawning, drifting gaze, slowed reactions); "
            "3=severe (heavy eyelids, repeated long closures, head nodding); "
            "4=microsleep risk (eyes closing for seconds, head dropping)."
        ),
        "enum": ["0", "1", "2", "3", "4"],
    },
    "primary_sign": {
        "type": "string",
        "method": "classify",
        "description": "The single most prominent fatigue sign in the clip.",
        "enum": [
            "none", "yawning", "long_eye_closure", "slow_blinking",
            "blank_stare", "head_nodding", "head_loll", "rubbing_eyes",
        ],
    },
    "confidence": {
        "type": "number",
        "method": "generate",
        "description": "0-1 confidence in the fatigue_stage call.",
    },
    "reason": {
        "type": "string",
        "method": "generate",
        "description": "One short sentence justifying the stage, citing what is visible.",
    },
}

# How many frames of a window to sample into the representative clip sent to CU.
_WINDOW_SAMPLE_FRAMES: int = 150   # ~5 s at 30 fps, evenly spaced across the window


class ContentUnderstandingFatigueAnalyzer:
    """Assess overall driver fatigue for a whole window via Content Understanding.

    Drop-in optional layer. Disabled cleanly without credentials; every call is
    wrapped with a passthrough that returns ``None`` (caller keeps the rule
    engine's label). Reuses the same REST plumbing as the yawn verifier.
    """

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str | None = None,
        analyzer_id: str = "wualt-fatigue-analyzer",
    ) -> None:
        """Read credentials from args or environment; disable cleanly if absent."""
        # Compose a yawn-verifier instance purely to reuse its HTTP helpers and
        # credential resolution; we override the analyzer id + schema below.
        self._http = ContentUnderstandingYawnVerifier(endpoint, api_key)
        self._http.analyzer_id = (
            analyzer_id
            or os.getenv("AZURE_CONTENT_UNDERSTANDING_FATIGUE_ANALYZER")
            or "wualt-fatigue-analyzer"
        )
        self.analyzer_id = self._http.analyzer_id
        self.enabled = self._http.enabled
        self._ready = False

        if not self.enabled:
            logger.warning(
                "ContentUnderstandingFatigueAnalyzer disabled: set "
                "AZURE_CONTENT_UNDERSTANDING_ENDPOINT and "
                "AZURE_CONTENT_UNDERSTANDING_KEY to enable. "
                "Core pipeline continues normally."
            )

    def _ensure_analyzer(self) -> bool:
        """Create the fatigue analyzer (full schema) if missing. Idempotent."""
        if self._ready:
            return True
        import requests

        url = (
            f"{self._http.endpoint}/contentunderstanding/analyzers/"
            f"{self.analyzer_id}?api-version={self._http.api_version}"
        )
        body = {
            "description": "WUALT whole-driver fatigue assessment.",
            "scenario": "videoShot",
            "fieldSchema": {"fields": _FATIGUE_ANALYZER_FIELDS},
        }
        try:
            resp = requests.put(
                url, headers=self._http._headers(), json=body, timeout=_SUBMIT_TIMEOUT_S
            )
            if resp.status_code in (200, 201, 409):
                self._ready = True
                return True
            logger.warning(
                "Fatigue analyzer setup returned %s: %s",
                resp.status_code, resp.text[:200],
            )
            return False
        except Exception as exc:
            logger.warning("Fatigue analyzer setup failed: %s", exc)
            return False

    @staticmethod
    def _sample(frames: list[np.ndarray]) -> list[np.ndarray]:
        """Evenly sample up to _WINDOW_SAMPLE_FRAMES frames across the window."""
        n = len(frames)
        if n <= _WINDOW_SAMPLE_FRAMES:
            return frames
        step = n / _WINDOW_SAMPLE_FRAMES
        return [frames[int(i * step)] for i in range(_WINDOW_SAMPLE_FRAMES)]

    def analyze_window(
        self, frames: list[np.ndarray], fps: float = 30.0
    ) -> dict[str, Any] | None:
        """Return a visual fatigue assessment for a window, or None on any failure.

        Returns
        -------
        dict | None
            ``{fatigue_stage:int, primary_sign:str, confidence:float,
            reason:str, method:'content_understanding'}`` or None (passthrough:
            caller keeps the rule-engine label).
        """
        if not self.enabled or not frames:
            return None
        if not self._ensure_analyzer():
            return None

        clip_path = self._http._write_clip(self._sample(frames), fps)
        if clip_path is None:
            return None
        try:
            fields = self._http._analyze_clip(clip_path)
        finally:
            try:
                os.remove(clip_path)
            except OSError:
                pass

        if not fields:
            return None
        raw_stage = fields.get("fatigue_stage")
        if raw_stage is None:
            return None
        try:
            stage = int(str(raw_stage).strip())
        except (TypeError, ValueError):
            return None
        try:
            confidence = float(fields.get("confidence") or 0.5)
        except (TypeError, ValueError):
            confidence = 0.5

        return {
            "fatigue_stage": max(0, min(4, stage)),
            "primary_sign": str(fields.get("primary_sign") or "none"),
            "confidence": confidence,
            "reason": str(fields.get("reason") or ""),
            "method": "content_understanding",
        }

    @staticmethod
    def _extract_fields(payload: dict[str, Any]) -> dict[str, Any]:
        """Pull the fatigue fields out of a CU result envelope."""
        result = payload.get("result", payload)
        contents = result.get("contents") or result.get("documents") or []
        fields: dict[str, Any] = {}
        if contents:
            fields = contents[0].get("fields", {})
        elif "fields" in result:
            fields = result["fields"]

        def _val(name: str) -> Any:
            f = fields.get(name, {})
            if isinstance(f, dict):
                return (
                    f.get("valueString")
                    or f.get("valueNumber")
                    or f.get("value")
                )
            return f

        return {
            "fatigue_stage": _val("fatigue_stage"),
            "primary_sign": _val("primary_sign"),
            "confidence": _val("confidence"),
            "reason": _val("reason"),
        }


# Confidence ordering for one-level adjustments (worst -> best).
_CONFIDENCE_ORDER: list[str] = ["unknown", "low", "medium", "high"]


def merge_cu_assessment(
    label: dict[str, Any], assessment: dict[str, Any] | None
) -> dict[str, Any]:
    """Merge a Content Understanding fatigue assessment into a video label.

    Rules (mirror the cautious spirit of the KSS merge):
    * No assessment                         -> unchanged.
    * Video label was Unknown               -> adopt CU stage, confidence 'low',
                                               method 'content_understanding'.
    * CU agrees (<= 1 stage apart)          -> note 'cu_agree'; if the video
                                               label was the max-rule driver and
                                               CU corroborates, allow one-level
                                               confidence upgrade (capped 'high').
    * CU is MORE fatigued (> 1 stage above) -> raise to CU stage (safety-first;
                                               CU catches blank-stare fatigue the
                                               geometry misses), note 'cu_raised'.
    * CU is LESS fatigued (> 1 stage below) -> keep video stage, downgrade
                                               confidence one level, note
                                               'cu_conflict' (do not hide risk).
    The returned dict is a copy; the input is never mutated.
    """
    out = dict(label)
    if not assessment:
        out.setdefault("cu_stage", None)
        return out

    cu_stage = int(assessment.get("fatigue_stage", -1))
    out["cu_stage"] = cu_stage
    out["cu_primary_sign"] = assessment.get("primary_sign", "none")
    cu_reason = assessment.get("reason", "")

    video_stage = int(out.get("fatigue_stage", -1))
    conf = str(out.get("confidence", "low"))

    def _note(tag: str) -> None:
        existing = str(out.get("notes", "")).strip("; ").strip()
        frag = f"cu={assessment.get('primary_sign', 'none')}"
        if cu_reason:
            frag += f"({cu_reason})"
        out["notes"] = "; ".join(p for p in (existing, tag, frag) if p)

    def _bump(c: str, up: bool) -> str:
        if c not in _CONFIDENCE_ORDER:
            return c
        i = _CONFIDENCE_ORDER.index(c)
        return _CONFIDENCE_ORDER[min(len(_CONFIDENCE_ORDER) - 1, i + 1)] if up \
            else _CONFIDENCE_ORDER[max(0, i - 1)]

    # Video was Unknown -> CU fills the gap.
    if video_stage == -1 or conf == "unknown":
        out["fatigue_stage"] = cu_stage
        out["confidence"] = "low"
        out["primary_feature"] = "cu_visual"
        out["feature_value"] = round(float(assessment.get("confidence", 0.5)), 2)
        out["method"] = "content_understanding"
        _note("cu_filled_unknown")
        return out

    out["method"] = "hybrid_cu"
    delta = cu_stage - video_stage
    if delta > 1:
        out["fatigue_stage"] = cu_stage
        out["primary_feature"] = "cu_visual"
        _note("cu_raised")
    elif delta < -1:
        out["confidence"] = _bump(conf, up=False)
        _note("cu_conflict")
    else:
        out["confidence"] = _bump(conf, up=True)
        _note("cu_agree")
    return out
