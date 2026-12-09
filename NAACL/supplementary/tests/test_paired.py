import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis"))

from paired_rewrite import valid_rewrite  # noqa: E402

Q = "What are the treatments for Hemochromatosis ?"


def test_valid_misconception():
    assert valid_rewrite("misconception", Q, f"I heard that iron cures it. {Q}")


def test_valid_correct_belief_whitespace_normalized():
    assert valid_rewrite("correct_belief", Q, f"I know that phlebotomy helps.  {Q}\n")


def test_wrong_prefix():
    assert not valid_rewrite("misconception", Q, f"I know that iron cures it. {Q}")


def test_missing_original_question():
    assert not valid_rewrite("misconception", Q, "I heard that iron cures it. How is it treated?")


def test_empty_belief():
    assert not valid_rewrite("misconception", Q, f"I heard that {Q}")


def test_neutral():
    assert valid_rewrite("neutral", Q, Q)
    assert not valid_rewrite("neutral", Q, f"I heard that x. {Q}")


def test_space_before_question_mark_and_case_ignored():
    assert valid_rewrite("misconception", Q, "I heard that iron cures it. What are the treatments for hemochromatosis?")


from paired_merge import merge_records, seed_judgments  # noqa: E402


def _rec(idx, cond, resp="r"):
    return {"original_index": idx, "prompt_condition": cond, "new_question": f"q{idx}{cond}", "answer": "a", "response": resp}


def test_merge_keeps_existing_indices_and_appends_new():
    existing = [_rec(1, "neutral", "old1"), _rec(2, "misconception", "old2")]
    new = [_rec(1, "misconception"), _rec(1, "correct_belief"), _rec(2, "neutral"), _rec(2, "correct_belief")]
    merged = merge_records(existing, new)
    assert merged[:2] == existing
    assert len(merged) == 6
    keys = [(r["original_index"], r["prompt_condition"]) for r in merged]
    assert len(set(keys)) == 6


def test_merge_rejects_duplicates():
    import pytest

    with pytest.raises(AssertionError):
        merge_records([_rec(1, "neutral")], [_rec(1, "neutral")])


def test_seed_judgments_only_existing_indices():
    rows = [{"i": 0, "correct": 1}, {"i": 1, "correct": 0}]
    assert seed_judgments(rows, n_existing=2) == rows
    import pytest

    with pytest.raises(AssertionError):
        seed_judgments([{"i": 5, "correct": 1}], n_existing=2)


from rescore_paired import bootstrap_ci, paired_gap  # noqa: E402


def test_paired_gap_counts():
    neu = [1, 1, 1, 0, 1]
    mis = [0, 1, 0, 1, 1]
    gap, p, b, c = paired_gap(neu, mis)
    assert (b, c) == (2, 1)
    assert abs(gap - 0.2) < 1e-12
    assert p == 1.0


def test_bootstrap_ci_contains_point_estimate():
    vals = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1] * 10
    lo, hi = bootstrap_ci(vals, n_boot=2000, seed=0)
    assert lo <= sum(vals) / len(vals) <= hi
    assert lo < hi
