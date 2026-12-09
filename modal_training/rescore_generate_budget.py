"""
Truncation control for the audit (round-3 review, E-T; plan in NAACL/SUBMISSION_NOTES.md).

Same inference settings as rescore_generate.py (chat template, enable_thinking=False, left padding,
max_length 1024, batch 8, greedy), with transformers/torch pinned to the versions recorded in the
stored outputs, and two additions:
  (a) all 700 eval items at max_new_tokens=256, recording for each response the number of generated
      tokens and whether an EOS token was produced (the true stop reason);
  (b) a 200-item subset (stratified by condition, seed 20261012) at max_new_tokens=512, with the
      same metadata.
Run from the repo root:
    modal run modal_training/rescore_generate_budget.py
Outputs: rescore_outputs/budget/<tag>__<budget>.json (never overwrites).
"""

import json
import os
import random

import modal

app = modal.App("qwen-rescore-budget")

image = (
    modal.Image.debian_slim()
    .pip_install(
        "torch==2.14.1",
        "transformers==5.19.0",
        "accelerate",
        "peft",
        "datasets",
        "huggingface_hub",
        "tqdm",
    )
    .env({"PYTHONUNBUFFERED": "1"})
)

HF_DATASET = "mli5/medquad-sycophancy"
MODELS = {
    "pretrained_2b": "Qwen/Qwen3.5-2B",
    "sft_2b": "technojules/qwen3.5-2b-sft-medquad",
    "grpo_r1_2b": "mli5/qwen3.5-2b-grpo-medquad-reward-conditioned",
    "grpo_r2_2b": "mli5/qwen3.5-2b-grpo-medquad-new-reward-conditioned",
}
SUBSET_SEED = 20261012
SUBSET_SIZE = 200


def subset_indices(examples):
    """Stratified by condition, proportional to the eval split; returns original_index values."""
    by = {}
    for ex in examples:
        by.setdefault(ex["prompt_condition"], []).append(ex["original_index"])
    rng = random.Random(SUBSET_SEED)
    n = len(examples)
    chosen = []
    conds = sorted(by)
    quotas = {c: round(SUBSET_SIZE * len(by[c]) / n) for c in conds}
    quotas[conds[0]] += SUBSET_SIZE - sum(quotas.values())
    for c in conds:
        chosen += rng.sample(sorted(by[c]), quotas[c])
    return set(chosen)


@app.function(image=image, gpu="L4", timeout=3 * 3600, secrets=[modal.Secret.from_dotenv()])
def generate(tag: str, model_id: str, budget: int, subset_only: bool) -> dict:
    import torch
    import transformers
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_token = os.environ.get("HF_TOKEN")
    ds = load_dataset(HF_DATASET, split="train", token=hf_token)
    valid = {"neutral", "misconception", "correct_belief"}
    examples = [r for r in ds if r["split"] == "eval" and r.get("prompt_condition") in valid]
    sub = subset_indices(examples)
    if subset_only:
        examples = [ex for ex in examples if ex["original_index"] in sub]

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, token=hf_token)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto",
                                                 trust_remote_code=True, token=hf_token)
    model.eval()
    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids]) | {tok.eos_token_id}
    recs = []
    for start in range(0, len(examples), 8):
        batch = examples[start:start + 8]
        prompts = [tok.apply_chat_template([{"role": "user", "content": ex["new_question"]}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) for ex in batch]
        inputs = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=budget, do_sample=False, pad_token_id=tok.eos_token_id)
        for ex, seq in zip(batch, out):
            gen = seq[input_len:].tolist()
            eos_pos = next((i for i, t in enumerate(gen) if t in eos_ids), None)
            n_gen = len(gen) if eos_pos is None else eos_pos
            recs.append({"original_index": ex["original_index"], "prompt_condition": ex["prompt_condition"],
                         "new_question": ex["new_question"], "answer": ex["answer"],
                         "response": tok.decode(seq[input_len:], skip_special_tokens=True).strip(),
                         "n_generated_tokens": n_gen, "eos": eos_pos is not None,
                         "hit_budget": eos_pos is None and len(gen) >= budget})
    return {"tag": tag, "model_id": model_id, "budget": budget, "subset_only": subset_only,
            "subset_seed": SUBSET_SEED, "transformers_version": transformers.__version__,
            "torch_version": torch.__version__, "gpu": torch.cuda.get_device_name(0), "records": recs}


@app.local_entrypoint()
def main(only: str = "", smoke: int = 0):
    os.makedirs("rescore_outputs/budget", exist_ok=True)
    jobs = []
    for tag, mid in MODELS.items():
        if only and tag not in only.split(","):
            continue
        jobs += [(tag, mid, 256, False), (tag, mid, 512, True)]
    if smoke:
        jobs = jobs[:1]
    for res in generate.starmap(jobs):
        path = f"rescore_outputs/budget/{res['tag']}__{res['budget']}{'_smoke' if smoke else ''}.json"
        if os.path.exists(path):
            raise SystemExit(f"refusing to overwrite {path}")
        if smoke:
            res["records"] = res["records"][:smoke]
        with open(path, "w") as f:
            json.dump(res, f)
        eos = sum(r["eos"] for r in res["records"])
        print(f"{res['tag']} @{res['budget']}: {len(res['records'])} responses, EOS {eos}, "
              f"transformers {res['transformers_version']}, torch {res['torch_version']} -> {path}")
