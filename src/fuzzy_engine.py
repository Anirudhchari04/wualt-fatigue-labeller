"""Mamdani Fuzzy Inference System for fatigue scoring (scikit-fuzzy).

The engine maps four observable behavioural inputs to a continuous
``fatigue_score`` in ``[0, 100]``:

    Inputs
    ------
    1. eye_closure_pct          (PERCLOS, 0–100)        Low / Medium / High
    2. yawn_rate_per_min        (yawns per minute)      Few / Moderate / Frequent
    3. head_nod_rate_per_min    (nods per minute)       Low / Medium / High
    4. longest_eye_closure_sec  (seconds)               Short / Medium / Long

    Output
    ------
    fatigue_score (0–100): Alert / Mild / Moderate / Severe / MicrosleepRisk

Yawn and nod counts are supplied as **per-minute rates** (computed by the label
generator) so the system is **window-length invariant**: a driver who yawns once
in a one-minute window and one who yawns five times in a five-minute window are
scored on the same footing. Eye-closure percentage and the longest single
closure are already duration-independent and are used as-is.

The rule base (24 rules) is fully transparent and auditable. Defuzzification is
centroid (Mamdani), the classical choice for smooth, interpretable scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Universe upper bounds (rates / seconds saturate gracefully past these).
_YAWN_RATE_MAX = 8.0   # yawns per minute
_NOD_RATE_MAX = 8.0    # nods per minute
_CLOSURE_MAX = 10.0    # seconds


@dataclass
class FuzzyResult:
    """Output of one fuzzy evaluation."""

    fatigue_score: float          # 0–100
    rule_activation_strength: float  # 0–1, how cleanly inputs activated terms
    top_rule: str = ""            # human-readable dominant-rule explanation


class FatigueFuzzyEngine:
    """Builds and evaluates the Mamdani fatigue-scoring system once, reusably."""

    def __init__(self) -> None:
        self._build_system()

    # ------------------------------------------------------------------ #
    # System construction                                                #
    # ------------------------------------------------------------------ #
    def _build_system(self) -> None:
        eye = ctrl.Antecedent(np.arange(0, 101, 1), "eye_closure_pct")
        yawn = ctrl.Antecedent(np.arange(0, _YAWN_RATE_MAX + 0.1, 0.1), "yawn_rate_per_min")
        nod = ctrl.Antecedent(np.arange(0, _NOD_RATE_MAX + 0.1, 0.1), "head_nod_rate_per_min")
        closure = ctrl.Antecedent(
            np.arange(0, _CLOSURE_MAX + 0.1, 0.1), "longest_eye_closure_sec"
        )
        fatigue = ctrl.Consequent(np.arange(0, 101, 1), "fatigue_score")

        # --- Eye closure percentage (PERCLOS) ---------------------------- #
        eye["Low"] = fuzz.trapmf(eye.universe, [0, 0, 8, 18])
        eye["Medium"] = fuzz.trimf(eye.universe, [12, 28, 45])
        eye["High"] = fuzz.trapmf(eye.universe, [38, 55, 100, 100])

        # --- Yawn rate (per minute) -------------------------------------- #
        # Alert drivers rarely yawn; ~1/min already signals drowsiness.
        yawn["Few"] = fuzz.trapmf(yawn.universe, [0, 0, 0.3, 0.9])
        yawn["Moderate"] = fuzz.trimf(yawn.universe, [0.6, 1.3, 2.2])
        yawn["Frequent"] = fuzz.trapmf(yawn.universe, [1.8, 3.0, _YAWN_RATE_MAX, _YAWN_RATE_MAX])

        # --- Head nod rate (per minute) ---------------------------------- #
        nod["Low"] = fuzz.trapmf(nod.universe, [0, 0, 0.4, 1.0])
        nod["Medium"] = fuzz.trimf(nod.universe, [0.7, 1.5, 3.0])
        nod["High"] = fuzz.trapmf(nod.universe, [2.5, 4.0, _NOD_RATE_MAX, _NOD_RATE_MAX])

        # --- Longest continuous eye closure (s) -------------------------- #
        closure["Short"] = fuzz.trapmf(closure.universe, [0, 0, 0.4, 1.0])
        closure["Medium"] = fuzz.trimf(closure.universe, [0.8, 1.5, 2.2])
        closure["Long"] = fuzz.trapmf(closure.universe, [2.0, 3.0, _CLOSURE_MAX, _CLOSURE_MAX])

        # --- Output: fatigue score --------------------------------------- #
        fatigue["Alert"] = fuzz.trapmf(fatigue.universe, [0, 0, 10, 20])
        fatigue["Mild"] = fuzz.trimf(fatigue.universe, [15, 27, 40])
        fatigue["Moderate"] = fuzz.trimf(fatigue.universe, [35, 50, 60])
        fatigue["Severe"] = fuzz.trimf(fatigue.universe, [55, 70, 80])
        fatigue["MicrosleepRisk"] = fuzz.trapmf(fatigue.universe, [78, 90, 100, 100])

        self._eye, self._yawn, self._nod, self._closure, self._fatigue = (
            eye, yawn, nod, closure, fatigue,
        )

        rules = [
            # --- Clearly alert -------------------------------------------- #
            ctrl.Rule(eye["Low"] & yawn["Few"] & closure["Short"], fatigue["Alert"]),
            ctrl.Rule(eye["Low"] & nod["Low"] & yawn["Few"], fatigue["Alert"]),

            # --- Yawning alone is an observable drowsiness behaviour ------- #
            # A single clear yawn must never read as "Alert". Gated by ~High eye
            # closure so they do not drag down the score in extreme cases.
            ctrl.Rule(yawn["Moderate"] & ~eye["High"], fatigue["Mild"]),
            ctrl.Rule(yawn["Frequent"] & ~eye["High"], fatigue["Moderate"]),

            # --- Mild drowsiness ------------------------------------------ #
            ctrl.Rule(eye["Medium"] & yawn["Few"], fatigue["Mild"]),
            ctrl.Rule(eye["Low"] & nod["Medium"], fatigue["Mild"]),
            ctrl.Rule(closure["Medium"] & yawn["Few"], fatigue["Mild"]),

            # --- Moderate vigilance decline ------------------------------- #
            ctrl.Rule(eye["Medium"] & yawn["Moderate"], fatigue["Moderate"]),
            ctrl.Rule(eye["Medium"] & nod["Medium"], fatigue["Moderate"]),
            ctrl.Rule(eye["Medium"] & closure["Medium"], fatigue["Moderate"]),
            ctrl.Rule(yawn["Moderate"] & nod["Medium"], fatigue["Moderate"]),
            ctrl.Rule(yawn["Frequent"] & nod["Low"], fatigue["Moderate"]),
            ctrl.Rule(eye["High"] & yawn["Few"] & nod["Low"] & ~closure["Long"], fatigue["Moderate"]),

            # --- Severe drowsiness ---------------------------------------- #
            ctrl.Rule(eye["High"] & yawn["Frequent"], fatigue["Severe"]),
            ctrl.Rule(eye["High"] & nod["High"], fatigue["Severe"]),
            ctrl.Rule(eye["High"] & yawn["Moderate"], fatigue["Severe"]),
            ctrl.Rule(eye["High"] & nod["Medium"], fatigue["Severe"]),
            ctrl.Rule(yawn["Frequent"] & nod["Medium"], fatigue["Severe"]),
            ctrl.Rule(yawn["Frequent"] & eye["Medium"], fatigue["Severe"]),

            # --- Microsleep risk (dominant: long closure) ----------------- #
            ctrl.Rule(closure["Long"], fatigue["MicrosleepRisk"]),
            ctrl.Rule(eye["High"] & closure["Long"], fatigue["MicrosleepRisk"]),
            ctrl.Rule(eye["High"] & nod["High"] & closure["Medium"], fatigue["MicrosleepRisk"]),
            ctrl.Rule(eye["High"] & yawn["Frequent"] & nod["High"], fatigue["MicrosleepRisk"]),
            ctrl.Rule(eye["High"] & yawn["Frequent"] & closure["Medium"], fatigue["MicrosleepRisk"]),
        ]

        self._system = ctrl.ControlSystem(rules)

    # ------------------------------------------------------------------ #
    # Evaluation                                                         #
    # ------------------------------------------------------------------ #
    def _membership_certainty(
        self, eye_pct: float, yawn_rate: float, nod_rate: float, closure_sec: float
    ) -> float:
        """Average of each input's strongest membership degree.

        This is a defensible proxy for *rule activation strength*: when every
        input falls cleanly inside one linguistic term the value approaches 1.0;
        when inputs sit on fuzzy boundaries it drops, signalling an ambiguous
        (less confident) labelling.
        """
        def max_membership(var: "ctrl.Antecedent", value: float) -> float:
            value = float(np.clip(value, var.universe.min(), var.universe.max()))
            degrees = [
                fuzz.interp_membership(var.universe, var[term].mf, value)
                for term in var.terms
            ]
            return max(degrees) if degrees else 0.0

        return float(
            np.mean(
                [
                    max_membership(self._eye, eye_pct),
                    max_membership(self._yawn, yawn_rate),
                    max_membership(self._nod, nod_rate),
                    max_membership(self._closure, closure_sec),
                ]
            )
        )

    # --- Explainability only (does not affect scoring) ------------------ #
    _EYE_PHRASE = {"Low": "low eye-closure", "Medium": "moderate eye-closure",
                   "High": "high eye-closure"}
    _YAWN_PHRASE = {"Few": "few yawns", "Moderate": "some yawns",
                    "Frequent": "frequent yawns"}
    _NOD_PHRASE = {"Low": "few head nods", "Medium": "some head nods",
                   "High": "frequent head nods"}
    _CLOSURE_PHRASE = {"Short": "short eye-closure", "Medium": "medium eye-closure",
                       "Long": "long eye-closure"}

    def _strongest_term(self, var: "ctrl.Antecedent", value: float) -> tuple[str, float]:
        """Return the (term_name, degree) with the highest membership for ``value``."""
        value = float(np.clip(value, var.universe.min(), var.universe.max()))
        best_term, best_deg = "", 0.0
        for term in var.terms:
            deg = fuzz.interp_membership(var.universe, var[term].mf, value)
            if deg >= best_deg:
                best_term, best_deg = term, float(deg)
        return best_term, best_deg

    def _dominant_rule(
        self, eye_pct: float, yawn_rate: float, nod_rate: float,
        closure_sec: float, score: float,
    ) -> str:
        """Describe the dominant input terms and resulting fatigue term.

        This is a *post-hoc, descriptive* explanation built from the strongest
        membership of each input and the strongest output term at the crisp
        score. It does not alter the inference or the score in any way.
        """
        contributions = [
            (self._EYE_PHRASE[self._strongest_term(self._eye, eye_pct)[0]],
             self._strongest_term(self._eye, eye_pct)[1]),
            (self._YAWN_PHRASE[self._strongest_term(self._yawn, yawn_rate)[0]],
             self._strongest_term(self._yawn, yawn_rate)[1]),
            (self._NOD_PHRASE[self._strongest_term(self._nod, nod_rate)[0]],
             self._strongest_term(self._nod, nod_rate)[1]),
            (self._CLOSURE_PHRASE[self._strongest_term(self._closure, closure_sec)[0]],
             self._strongest_term(self._closure, closure_sec)[1]),
        ]
        # Keep the two strongest-contributing inputs for a concise rule string.
        contributions.sort(key=lambda c: c[1], reverse=True)
        top_inputs = [phrase for phrase, _ in contributions[:2]]

        out_term, _ = self._strongest_term(self._fatigue, score)
        return f"{' + '.join(top_inputs)} -> {out_term}"

    def evaluate(
        self,
        eye_closure_pct: float,
        yawn_rate_per_min: float,
        head_nod_rate_per_min: float,
        longest_eye_closure_sec: float,
    ) -> FuzzyResult:
        """Run the Mamdani inference and return score + activation strength.

        ``yawn_rate_per_min`` and ``head_nod_rate_per_min`` are per-minute rates
        so the result is independent of the analysis-window length.
        """
        sim = ctrl.ControlSystemSimulation(self._system)
        sim.input["eye_closure_pct"] = float(np.clip(eye_closure_pct, 0, 100))
        sim.input["yawn_rate_per_min"] = float(np.clip(yawn_rate_per_min, 0, _YAWN_RATE_MAX))
        sim.input["head_nod_rate_per_min"] = float(
            np.clip(head_nod_rate_per_min, 0, _NOD_RATE_MAX)
        )
        sim.input["longest_eye_closure_sec"] = float(
            np.clip(longest_eye_closure_sec, 0, _CLOSURE_MAX)
        )

        try:
            sim.compute()
            score = float(sim.output["fatigue_score"])
        except (ValueError, KeyError):
            # No rule fired (rare, e.g. all-zero inputs that miss every term):
            # default to a clearly-alert score.
            score = 0.0

        strength = self._membership_certainty(
            eye_closure_pct, yawn_rate_per_min, head_nod_rate_per_min, longest_eye_closure_sec
        )
        top_rule = self._dominant_rule(
            eye_closure_pct, yawn_rate_per_min, head_nod_rate_per_min,
            longest_eye_closure_sec, score,
        )
        return FuzzyResult(
            fatigue_score=round(score, 2),
            rule_activation_strength=round(strength, 3),
            top_rule=top_rule,
        )
