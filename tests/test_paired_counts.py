import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis"))

from paired_counts import count_flow  # noqa: E402


def test_count_flow():
    prompts = []
    for q, valid in [(1, True), (2, True), (3, False)]:
        for c in ("neutral", "misconception", "correct_belief"):
            prompts.append({"original_index": q, "prompt_condition": c, "valid": valid or c == "neutral"})
    ver = {(1, "misconception"): True, (1, "correct_belief"): True,
           (2, "misconception"): False, (2, "correct_belief"): True,
           (3, "misconception"): True, (3, "correct_belief"): True}
    out = count_flow(prompts, ver)
    assert out["questions"] == 3
    assert out["format_valid"] == 2
    assert out["retained_mis_verified"] == 1
    assert out["retained_cor_verified"] == 2
    assert out["retained_both_verified"] == 1
