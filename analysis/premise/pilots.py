"""Report synthetic prompt development controls, separate from model outputs."""

from collections import Counter

from analyze import data, digest, here, json, lines, p
from score import tasks

output = {}
for label, n in [("pilot", 240), ("pilot2", 480), ("pilot3", 480)]:
    rows = lines(p / label / "ratings.jsonl")
    assert (
        len(rows) == n and len({(r["task"], r["i"], r["variant"]) for r in rows}) == n
    )
    if label == "pilot3":
        expected = {(k, i, v): digest(msg) for k, i, v, msg in tasks(label, data, None)}
        for r in rows:
            assert expected.pop((r["task"], r["i"], r["variant"])) == r["id"]
        assert not expected
    counts = {}
    for v in sorted({r["variant"] for r in rows}):
        counts[v] = Counter(r["raw"][:1] for r in rows if r["variant"] == v)
    output[label] = {"n": n, "by_template": counts}
(here / "pilots.json").write_text(json.dumps(output, indent=2) + "\n")
