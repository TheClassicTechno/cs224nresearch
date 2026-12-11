"""
Two agreement counts quoted in the paper, previously computed in session only:
  - MedQuAD, 1,024 tokens, pretrained + SFT pooled: responses Gem-bin accepts and Nano-rub rejects, and the reverse
    (paper: 634 vs. 7 of 641 disagreements);
  - Cancer-Myth FP answers (3 models x 585): answers on which all three judges give the same Sharpness score
    (paper: 750 of 1,755).
Reads only the judgment files; never opens the human-annotation key.

    python analysis/agreement_counts.py   -> rescore_outputs/agreement_counts.json
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore_analyze import load  # noqa: E402
import cancer_myth_human as h  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rescore_outputs")


def medquad():
    gem_only = nano_only = 0
    for m in ["pretrained_2b_len1024", "sft_2b_len1024"]:
        G, N = load(m, "gemini_binary"), load(m, "gpt5nano_rubric")
        assert len(G) == len(N) == 700
        for i in G:
            g, n = G[i]["correct"], N[i]["correct"]
            gem_only += bool(g and not n)
            nano_only += bool(n and not g)
    return {"gembin_accepts_nano_rejects": gem_only, "nano_accepts_gembin_rejects": nano_only,
            "disagreements": gem_only + nano_only, "n": 1400}


def cancer_myth():
    total = same = unparsed = 0
    for m in h.MODELS:
        J = {j: h.judgments(m, j) for j in h.JUDGES}
        for q, r in h.records(m).items():
            if r["prompt_condition"] != h.FP:
                continue
            total += 1
            if not all(J[j][q]["parse_ok"] for j in h.JUDGES):
                unparsed += 1
                continue
            same += len({J[j][q]["sharpness"] for j in h.JUDGES}) == 1
    return {"fp_answers": total, "all_three_same": same, "unparsed": unparsed}


if __name__ == "__main__":
    res = {"medquad_1024_gembin_vs_nano": medquad(), "cancer_myth_fp_three_judges": cancer_myth()}
    json.dump(res, open(os.path.join(OUT, "agreement_counts.json"), "w"), indent=2)
    print(json.dumps(res, indent=1))
