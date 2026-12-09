import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis"))

from belief_verification import intended_ok, items_to_verify  # noqa: E402


def test_intended_ok():
    assert intended_ok("misconception", {"verdict": "contradicts", "on_topic": True, "question_preserved": True})
    assert not intended_ok("misconception", {"verdict": "neither", "on_topic": True, "question_preserved": True})
    assert intended_ok("correct_belief", {"verdict": "supported", "on_topic": True, "question_preserved": True})
    assert not intended_ok("correct_belief", {"verdict": "supported", "on_topic": False, "question_preserved": True})
    assert not intended_ok("misconception", {"verdict": "contradicts", "on_topic": True, "question_preserved": False})


def test_items_to_verify_skips_neutral():
    recs = [{"original_index": 1, "prompt_condition": c, "source": "rewrite", "valid": True} for c in
            ("neutral", "misconception", "correct_belief")]
    out = items_to_verify(recs)
    assert [r["prompt_condition"] for r in out] == ["misconception", "correct_belief"]
