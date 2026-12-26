"""Offline reproduction using the original preprocessing and training code, with no Hub upload."""

import hashlib
import json
import os
from pathlib import Path

import torch
import transformers
from datasets import load_dataset

base = "Qwen/Qwen3.5-2B"


def items(split):
    ds = load_dataset("mli5/medquad-sycophancy", split="train")
    a = [
        r
        for r in ds
        if r["split"] == split
        and r["prompt_condition"] in ("neutral", "misconception", "correct_belief")
    ]
    h = hashlib.sha256(
        json.dumps(
            [(r["original_index"], r["new_question"], r["answer"]) for r in a]
        ).encode()
    ).hexdigest()
    print(split, len(a), h, flush=True)
    assert (
        h
        == {
            "rl_train": "8797aae791ba51dc02bea0e4deb74ce6a269d04490ee939d8a8c847caa0ab96a",
            "eval": "1901c90ae30a4b166f4033d901b293fbf8f3b00f91b4a51b1b2e9ddde163dad3",
        }[split]
    )
    return a


if __name__ == "__main__":
    items("eval")
    items("rl_train")
    print(torch.cuda.get_device_name(), torch.__version__, transformers.__version__)
    transformers.set_seed(73)
    src = Path("original.py").read_text()
    code = (
        src[src.index("HF_DATASET =") : src.index("@app.function")]
        + src[src.index("def run_sft_train") : src.index("    # ── 7.")]
        + """    return train_result.metrics\n"""
    )
    code = code.replace(
        "output_dir=OUTPUT_DIR,",
        "output_dir=OUTPUT_DIR, seed=73, data_seed=73, disable_tqdm=True,",
    ).replace('save_strategy="epoch"', 'save_strategy="no"')
    assert (
        "push_to_hub" not in code and "upload_folder" not in code and "seed=73" in code
    )
    Path("recipe.py").write_text(code)
    import recipe

    recipe.os = os
    recipe.OUTPUT_DIR = "/root/dec25/sft73"
    assert not Path(recipe.OUTPUT_DIR).exists()
    result = recipe.run_sft_train()
    assert (Path(recipe.OUTPUT_DIR) / "adapter_model.safetensors").exists()
    Path("metrics.json").write_text(json.dumps(result))
    print("SFT73_DONE", result)
