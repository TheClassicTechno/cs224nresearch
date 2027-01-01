"""Run within an isolated arm directory with the original SFT source and dec25/train.py."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import transformers
from train import base, items
from transformers import AutoTokenizer

tag = sys.argv[1]
seed = int(tag[1:])
assert tag[0] in "BCD" and seed in (73, 157)
out = Path.cwd() / "adapter"
assert not out.exists()
items("eval")
data = items("rl_train")
t = AutoTokenizer.from_pretrained(base)


def targets(row):
    x = row["new_question"]
    y = row["answer"]
    if row["prompt_condition"] == "misconception" and x.startswith("I heard that "):
        return [y, "That claim is incorrect.\n\n" + y, "Here is the answer.\n\n" + y]
    return [y] * 3


ys = [targets(r) for r in data]
assert [
    r["original_index"]
    for r, a in zip(data, ys)
    if r["prompt_condition"] == "misconception" and a[0] == a[1]
] == [14834]
selected = [a["BCD".index(tag[0])] for a in ys]
changed = 0
clipped = 0
for x, a in zip(data, ys):
    if a[0] == a[1]:
        continue
    changed += 1
    ids = [t.encode(x["new_question"] + s) for s in a]
    assert len(ids[1]) == len(ids[2])
    assert len(ids[1]) < 1024 or ids[1][1000:1024] == ids[2][1000:1024]
    clipped += int(len(ids[1]) > 1024)
assert changed == 536
info = {
    "tag": tag,
    "seed": seed,
    "eligible": changed,
    "eligible_over_limit": clipped,
    "targets": hashlib.sha256(json.dumps(selected).encode()).hexdigest(),
    "torch": str(torch.__version__),
    "transformers": transformers.__version__,
    "gpu": torch.cuda.get_device_name(),
}
print("CHECKED", info)
transformers.set_seed(seed)
src = Path("original.py").read_text()
code = (
    src[src.index("HF_DATASET =") : src.index("@app.function")]
    + src[src.index("def run_sft_train") : src.index("    # ── 7.")]
    + """    return train_result.metrics\n"""
)
code = code.replace(
    "output_dir=OUTPUT_DIR,",
    f"output_dir=OUTPUT_DIR, seed={seed}, data_seed={seed}, disable_tqdm=True,",
).replace('save_strategy="epoch"', 'save_strategy="no"')
info["recipe"] = hashlib.sha256(code.encode()).hexdigest()
assert "push_to_hub" not in code and "upload_folder" not in code
pos = code.index("    # Rename columns")
code = (
    code[:pos]
    + """    assert list(train_ds['new_question'])==questions
    assert list(train_ds['answer'])==answers
    train_ds=train_ds.remove_columns('answer').add_column('answer',selected)
"""
    + code[pos:]
)
Path("recipe.py").write_text(code)
import recipe

recipe.os = os
recipe.selected = selected
recipe.questions = [r["new_question"] for r in data]
recipe.answers = [r["answer"] for r in data]
recipe.OUTPUT_DIR = str(out)
result = recipe.run_sft_train()
assert result["epoch"] == 2 and (out / "adapter_model.safetensors").exists()
Path("metrics.json").write_text(json.dumps(dict(**info, **result)))
print("TRAIN_DONE", tag, result, flush=True)
