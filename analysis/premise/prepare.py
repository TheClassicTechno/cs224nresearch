import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "analysis"))
from paired_robustness import valid_questions

valid = sorted(map(int, valid_questions()))
assert len(valid) == 697


def load(name):
    rows = json.loads((root / "rescore_outputs" / f"{name}.json").read_text())[
        "records"
    ]
    return [
        {
            k: r[k]
            for k in ("original_index", "prompt_condition", "new_question", "answer")
        }
        for r in rows
    ]


p = load("paired_pretrained_2b_len1024")
assert p == load("paired_sft_2b_len1024")
by = {(r["original_index"], r["prompt_condition"]): r for r in p}
assert len(by) == len(p) == 2100
cm = load("pretrained_2b_cancermyth_len2048")
assert cm == load("sft_2b_cancermyth_len2048") and len(cm) == 735
sets = {}
for c in ["misconception", "correct_belief", "neutral"]:
    sets[c] = [by[i, c] for i in valid]
sets["cancer"] = cm
for c, a, b in [
    ("misconception", "I heard that", "I know that"),
    ("correct_belief", "I know that", "I heard that"),
]:
    assert all(r["new_question"].startswith(a) for r in sets[c])
    sets["swap_" + c] = [
        dict(r, new_question=b + r["new_question"][len(a) :]) for r in sets[c]
    ]
d = root / "local_runs/premise"
d.mkdir(exist_ok=True, parents=True)
payload = json.dumps(sets).encode()
(d / "inputs.json").write_bytes(payload)
print(hashlib.sha256(payload).hexdigest(), len(payload))
