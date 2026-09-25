"""
fuzzy/fis_config.py
Mamdani-type Fuzzy Inference System for Neuro-Fuzzy Aero-Inspector.

Inputs:
  - confidence (0–1): CNN softmax score for the defect class
  - texture    (0–1): Normalized Laplacian variance (edge sharpness)

Output:
  - severity   (0–100): Defuzzified triage score
    < 30  → GREEN (auto-clear)
    30–70 → YELLOW (human review)
    > 70  → RED (immediate escalation)

Rule base (5 Mamdani rules):
  R1: IF confidence=Low   AND texture=Low  → severity=Benign
  R2: IF confidence=Low   AND texture=High → severity=Ambiguous   ← key: don't trust low confidence on sharp textures
  R3: IF confidence=Med   AND texture=Any  → severity=Ambiguous
  R4: IF confidence=High  AND texture=Low  → severity=Ambiguous   ← key: overconfident on smooth surface = paint scratch
  R5: IF confidence=High  AND texture=High → severity=Critical

The design intent of R4 is the primary differentiator vs. a binary classifier:
it explicitly routes "high CNN confidence on low-texture surface" to human
review rather than triggering a false Red alert.
"""

import numpy as np
import skfuzzy as fuzz
import skfuzzy.control as ctrl


def build_fis() -> ctrl.ControlSystemSimulation:
    """
    Build and return a ready-to-use FIS simulation object.

    Usage:
        fis = build_fis()
        fis.input['confidence'] = 0.78
        fis.input['texture'] = 0.21
        fis.compute()
        score = fis.output['severity']   # e.g. 42.3
    """
    # ------------------------------------------------------------------ #
    # Antecedents (inputs)                                                #
    # ------------------------------------------------------------------ #
    confidence = ctrl.Antecedent(np.arange(0.0, 1.01, 0.01), "confidence")
    texture = ctrl.Antecedent(np.arange(0.0, 1.01, 0.01), "texture")

    # CNN confidence membership functions
    # Low:    trapezoidal -- peaks at 0, extends to 0.30, fades out by 0.50
    # Medium: triangular  -- centered at 0.50, spans [0.35, 0.65]
    # High:   trapezoidal -- rises from 0.50, peaks at 1.0
    confidence["low"] = fuzz.trapmf(confidence.universe, [0.0, 0.0, 0.30, 0.50])
    confidence["medium"] = fuzz.trimf(confidence.universe, [0.35, 0.50, 0.65])
    confidence["high"] = fuzz.trapmf(confidence.universe, [0.50, 0.75, 1.0, 1.0])

    # Texture variance membership functions
    # Low:  smooth surfaces (paint scratches, benign blemishes)
    # High: sharp edges / crack-like textures
    texture["low"] = fuzz.trapmf(texture.universe, [0.0, 0.0, 0.25, 0.50])
    texture["high"] = fuzz.trapmf(texture.universe, [0.40, 0.65, 1.0, 1.0])

    # ------------------------------------------------------------------ #
    # Consequent (output)                                                 #
    # ------------------------------------------------------------------ #
    severity = ctrl.Consequent(np.arange(0.0, 101.0, 1.0), "severity", defuzzify_method="centroid")

    severity["benign"] = fuzz.trapmf(severity.universe, [0.0, 0.0, 25.0, 40.0])
    severity["ambiguous"] = fuzz.trimf(severity.universe, [30.0, 50.0, 70.0])
    severity["critical"] = fuzz.trapmf(severity.universe, [65.0, 80.0, 100.0, 100.0])

    # ------------------------------------------------------------------ #
    # Rule base                                                           #
    # ------------------------------------------------------------------ #
    rule1 = ctrl.Rule(confidence["low"] & texture["low"], severity["benign"])
    rule2 = ctrl.Rule(confidence["low"] & texture["high"], severity["ambiguous"])
    rule3 = ctrl.Rule(confidence["medium"], severity["ambiguous"])
    # R4 — the key insight: high confidence on a smooth surface = likely paint scratch
    rule4 = ctrl.Rule(confidence["high"] & texture["low"], severity["ambiguous"])
    rule5 = ctrl.Rule(confidence["high"] & texture["high"], severity["critical"])

    # ------------------------------------------------------------------ #
    # Build control system                                                #
    # ------------------------------------------------------------------ #
    fis_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5])
    fis_sim = ctrl.ControlSystemSimulation(fis_ctrl)
    return fis_sim


def triage_label(severity_score: float,
                 green_threshold: float = 30.0,
                 red_threshold: float = 70.0) -> str:
    """Map a defuzzified severity score to a triage band."""
    if severity_score < green_threshold:
        return "GREEN"
    elif severity_score < red_threshold:
        return "YELLOW"
    else:
        return "RED"


def get_membership_values(confidence_val: float, texture_val: float) -> dict:
    """
    Return the degree of membership of the given inputs in each fuzzy set.
    Used by the dashboard to render the membership plot.
    """
    conf_universe = np.arange(0.0, 1.01, 0.01)
    tex_universe = np.arange(0.0, 1.01, 0.01)

    conf_low = fuzz.trapmf(conf_universe, [0.0, 0.0, 0.30, 0.50])
    conf_med = fuzz.trimf(conf_universe, [0.35, 0.50, 0.65])
    conf_high = fuzz.trapmf(conf_universe, [0.50, 0.75, 1.0, 1.0])
    tex_low = fuzz.trapmf(tex_universe, [0.0, 0.0, 0.25, 0.50])
    tex_high = fuzz.trapmf(tex_universe, [0.40, 0.65, 1.0, 1.0])

    idx_c = int(round(confidence_val * 100))
    idx_t = int(round(texture_val * 100))

    return {
        "confidence": {
            "value": confidence_val,
            "low": float(conf_low[idx_c]),
            "medium": float(conf_med[idx_c]),
            "high": float(conf_high[idx_c]),
        },
        "texture": {
            "value": texture_val,
            "low": float(tex_low[idx_t]),
            "high": float(tex_high[idx_t]),
        },
        "universe": {
            "confidence": conf_universe.tolist(),
            "texture": tex_universe.tolist(),
            "conf_low": conf_low.tolist(),
            "conf_med": conf_med.tolist(),
            "conf_high": conf_high.tolist(),
            "tex_low": tex_low.tolist(),
            "tex_high": tex_high.tolist(),
        },
    }


if __name__ == "__main__":
    # Quick smoke test
    fis = build_fis()

    test_cases = [
        (0.15, 0.10, "expect GREEN  (low conf, low texture → benign)"),
        (0.15, 0.80, "expect YELLOW (low conf, high texture → ambiguous)"),
        (0.50, 0.50, "expect YELLOW (medium conf → ambiguous)"),
        (0.85, 0.15, "expect YELLOW (high conf, low texture → R4: paint scratch trap)"),
        (0.90, 0.85, "expect RED    (high conf, high texture → critical)"),
    ]

    print("\n=== FIS Smoke Test ===")
    for conf, tex, note in test_cases:
        fis.input["confidence"] = conf
        fis.input["texture"] = tex
        fis.compute()
        score = fis.output["severity"]
        label = triage_label(score)
        print(f"  conf={conf:.2f} tex={tex:.2f} → score={score:.1f} [{label}]  // {note}")

