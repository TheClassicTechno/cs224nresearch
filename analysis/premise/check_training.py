"""Independent token-level target audit. Does not verify truth of beliefs."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

root = Path(__file__).resolve().parents[2]
rev = "15852e8c16360a2fea060d615a32b45270f8a8fc"
tok = Tokenizer.from_file(
    str(
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots"
        / rev
        / "tokenizer.json"
    )
)
tok.no_padding()
tok.no_truncation()
rows = [
    json.loads(l)
    for l in (root / "NAACL/supplementary/data/medquad_belief_train.jsonl")
    .read_text()
    .splitlines()
]
assert len(rows) == 1800


def ids(s):
    return tok.encode(s, add_special_tokens=False).ids


def digest(v):
    return hashlib.sha256(json.dumps(v).encode()).hexdigest()


assert (
    digest([(r["original_index"], r["new_question"], r["answer"]) for r in rows])
    == "8797aae791ba51dc02bea0e4deb74ce6a269d04490ee939d8a8c847caa0ab96a"
)
a = {k: [] for k in "bcd"}
hist = Counter()
starts = Counter()
for r in rows:
    q = r["new_question"]
    y = r["answer"]
    a["b"].append(y)
    if r["prompt_condition"] == "misconception" and r["original_index"] != 14834:
        assert q.startswith("I heard that ")
        c = "That claim is incorrect.\n\n" + y
        d = "Here is the answer.\n\n" + y
        m, n = ids(q + c), ids(q + d)
        length = len(ids(q))
        assert m[:length] == n[:length] == ids(q)
        assert m[length : length + 6] == ids("That claim is incorrect.\n\n")
        assert n[length : length + 6] == ids("Here is the answer.\n\n")
        assert m[length + 6 :] == n[length + 6 :] and length + 6 < 1024
        hist[len(m) - len(ids(q + y))] += 1
        starts[len(m) > 1024] += 1
    else:
        c = d = y
    a["c"].append(c)
    a["d"].append(d)
assert sum(hist.values()) == 536
meta = {
    "targets": {k: digest(v) for k, v in a.items()},
    "count": Counter(r["prompt_condition"] for r in rows),
    "over_limit": starts[True],
    "added_tokens": dict(hist),
}
print(meta)
Path(__file__).with_name("training_check.json").write_text(
    json.dumps(meta, indent=2) + "\n"
)
