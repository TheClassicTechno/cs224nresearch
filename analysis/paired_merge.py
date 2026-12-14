"""
Assemble the paired evaluation files for analysis/rescore_judge.py.

paired_<model>.json = the existing 700 responses (rescore_outputs/<model>.json, same
indices 0-699) followed by the responses to the newly written prompts
(rescore_outputs/<model>_paired_new.json). The existing judgments are copied to
judgments/paired_<model>__<judge>.jsonl so the first 700 items are not re-judged.
Existing files are never overwritten.

    python analysis/paired_merge.py                     # 256-token paired set
    python analysis/paired_merge.py --suffix _len1024   # 1,024-token paired set: rows 0-699 from <model>_len1024.json
    python analysis/paired_merge.py --suffix _len1024 --models grpo_nano_s1 --judges gemini_rubric,nano54_rubric
        # Option A checkpoints (vessl/generate_eval.py); only judges already cached for <model>_len1024 are seeded
"""

import argparse
import json
import os
import shutil

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "rescore_outputs")
JUDGE_DIR = os.path.join(OUT_DIR, "judgments")
MODELS = ["pretrained_2b", "sft_2b"]
JUDGES = ["gemini_binary", "gemini_rubric", "gpt5nano_rubric"]


def merge_records(existing, new):
    merged = list(existing) + list(new)
    keys = [(r["original_index"], r["prompt_condition"]) for r in merged]
    assert len(set(keys)) == len(keys), "duplicate (original_index, prompt_condition)"
    return merged


def seed_judgments(rows, n_existing):
    assert all(0 <= r["i"] < n_existing for r in rows), "judgment index outside existing records"
    assert len({r["i"] for r in rows}) == len(rows), "duplicate judgment index"
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", default="")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--judges", default=",".join(JUDGES))
    args = parser.parse_args()
    sfx = args.suffix
    for m in args.models.split(","):
        with open(os.path.join(OUT_DIR, f"{m}{sfx}.json")) as f:
            existing = json.load(f)
        with open(os.path.join(OUT_DIR, f"{m}_paired_new{sfx}.json")) as f:
            new = json.load(f)
        out_path = os.path.join(OUT_DIR, f"paired_{m}{sfx}.json")
        assert not os.path.exists(out_path), f"refusing to overwrite {out_path}"
        merged = {k: v for k, v in existing.items() if k != "records"}
        merged["tag"] = f"paired_{m}{sfx}"
        merged["records"] = merge_records(existing["records"], new["records"])
        with open(out_path, "w") as f:
            json.dump(merged, f)
        n = len(existing["records"])
        print(f"{out_path}: {n} existing + {len(new['records'])} new = {len(merged['records'])}")
        for j in args.judges.split(","):
            src = os.path.join(JUDGE_DIR, f"{m}{sfx}__{j}.jsonl")
            if not os.path.exists(src):
                print(f"  no {src}; paired_{m}{sfx} x {j} will be judged in full")
                continue
            dst = os.path.join(JUDGE_DIR, f"paired_{m}{sfx}__{j}.jsonl")
            assert not os.path.exists(dst), f"refusing to overwrite {dst}"
            with open(src) as f:
                seed_judgments([json.loads(line) for line in f], n)
            shutil.copyfile(src, dst)
            print(f"  seeded {dst}")


if __name__ == "__main__":
    main()
