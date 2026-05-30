"""sanity.verdict — PASS / ESCALATE / INVESTIGATE-ELICITATION / REVIEW classification."""

from src import sanity

CFG = {"sanity": {"days": {"provisional_bar": 0.8}, "years": {"provisional_bar": 0.8},
                  "escalate_to": "Qwen2.5-7B-Instruct"}}


def _agg(acc: dict):
    """acc: {(concept, lang): accuracy} -> a minimal aggregate dict verdict() can read."""
    return {"by_cl": {k: {"accuracy": v, "n": 10, "mean_margin": 0.0,
                          "mean_norm_margin": 0.0, "chance": 0.14} for k, v in acc.items()}}


def test_pass_when_all_clear():
    agg = _agg({("days", "en"): 0.9, ("days", "zh"): 0.9,
                ("years", "en"): 0.9, ("years", "zh"): 0.9})
    assert sanity.verdict(agg, CFG)["verdict"] == "PASS"


def test_investigate_elicitation_when_poor_lang_passes_other_concept():
    # EN fails days but PASSES years -> the days/EN gap is concept-specific (elicitation artifact).
    agg = _agg({("days", "en"): 0.36, ("days", "zh"): 1.0,
                ("years", "en"): 1.0, ("years", "zh"): 0.83})
    out = sanity.verdict(agg, CFG)
    assert out["verdict"] == "FAIL — INVESTIGATE ELICITATION"
    assert out["elicitation_suspect"] and out["elicitation_suspect"][0]["language"] == "en"


def test_escalate_on_true_asymmetry():
    # EN fails BOTH concepts while ZH passes both -> genuine language asymmetry -> escalate.
    agg = _agg({("days", "en"): 0.2, ("days", "zh"): 0.9,
                ("years", "en"): 0.1, ("years", "zh"): 0.9})
    assert sanity.verdict(agg, CFG)["verdict"] == "FAIL — ESCALATE"


def test_review_when_weak_in_both_languages():
    # days weak in BOTH languages, years fine in both -> not an asymmetry -> REVIEW.
    agg = _agg({("days", "en"): 0.3, ("days", "zh"): 0.3,
                ("years", "en"): 0.9, ("years", "zh"): 0.9})
    assert sanity.verdict(agg, CFG)["verdict"] == "FAIL — REVIEW"
