"""Seed paired_pretrained_2b_len1024 x <judge> from pretrained_2b_len1024 x <judge>, as paired_merge.py does (rows 0-699 identical)."""
import json, os, shutil, sys
R = "/Users/julih/Documents/cs224nresearch/rescore_outputs"
j = sys.argv[1]
a = json.load(open(f"{R}/pretrained_2b_len1024.json"))["records"]
b = json.load(open(f"{R}/paired_pretrained_2b_len1024.json"))["records"]
assert len(a) == 700 and b[:700] == a, "paired rows 0-699 differ from pretrained_2b_len1024"
src, dst = f"{R}/judgments/pretrained_2b_len1024__{j}.jsonl", f"{R}/judgments/paired_pretrained_2b_len1024__{j}.jsonl"
assert not os.path.exists(dst), f"refusing to overwrite {dst}"
rows = [json.loads(l) for l in open(src)]
assert len(rows) == 700 and sorted(r["i"] for r in rows) == list(range(700))
shutil.copyfile(src, dst); print("seeded", dst)
