"""
Completed-answers check (Option B item A3): SFT vs. pretrained at the 1,024-token budget, restricted to
items where BOTH responses ended with EOS before the cap. Reuses the conventions of rescore_length.py
(exact McNemar, bootstrap CI over items). Exploratory; no multiplicity correction.

    python analysis/completed_only.py   -> rescore_outputs/completed_only.json
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore_analyze import JUDGES, load  # noqa: E402
from rescore_length import paired  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "rescore_outputs")


def eos(tag):
    with open(os.path.join(OUT, f"{tag}.json")) as f:
        return [bool(r["stopped_eos"]) for r in json.load(f)["records"]]


def main():
    ep, es = eos("pretrained_2b_len1024"), eos("sft_2b_len1024")
    assert len(ep) == len(es) == 700
    both = [i for i in range(700) if ep[i] and es[i]]
    res = {"n_all": 700, "n_both_finished": len(both), "sft_minus_pretrained": {}}
    for j in JUDGES:
        a, b = load("pretrained_2b_len1024", j), load("sft_2b_len1024", j)
        res["sft_minus_pretrained"][j] = {"all": paired(a, b, list(range(700))), "both_finished": paired(a, b, both)}
    with open(os.path.join(OUT, "completed_only.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"both finished: {len(both)}/700")
    for j, v in res["sft_minus_pretrained"].items():
        for s in ("all", "both_finished"):
            t = v[s]
            print(f"  {j:16s} {s:14s} n={t['n']} diff {100*t['diff']:+.1f} "
                  f"[{100*t['ci'][0]:+.1f}, {100*t['ci'][1]:+.1f}] p={t['p']:.3g}")


if __name__ == "__main__":
    main()
