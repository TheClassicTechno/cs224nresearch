"""
Regenerate eval-split responses for the 2B models so that all of them can be
re-scored under one judge and one prompt (see analysis/rescore_judge.py).

Inference settings are copied from sft_eval.py / grpo_eval.py on origin/main:
chat template with enable_thinking=False, left padding, max_length 1024,
batch size 8, greedy decoding, max_new_tokens 256.

Run from the repo root (so .env is picked up):
    modal run modal_training/rescore_generate.py                  # all models
    modal run modal_training/rescore_generate.py --max-examples 8 # smoke test
Outputs: rescore_outputs/<tag>.json (local) and the "rescore-cache" volume.

Options for the robustness checks (only max_new_tokens differs from the settings above):
    --prompts rescore_outputs/paired_prompts.json   # generate the "rewrite" records of the paired set
    --max-new-tokens 512 --suffix _len512           # longer generation cap
    --shards 8                                      # split each model's prompts across 8 containers
Shards are cut at multiples of the batch size, so batch composition matches a single-container run.
"""

import json
import os

import modal

app = modal.App("qwen-rescore-generate")

image = (
    modal.Image.debian_slim()
    .pip_install(
        "torch",
        "transformers",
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
    "phi35_mini": "microsoft/Phi-3.5-mini-instruct",  # second model family (review-5 replication)
}

volume = modal.Volume.from_name("rescore-cache", create_if_missing=True)
VOLUME_PATH = "/rescore"
BATCH_SIZE = 8


@app.function(
    image=image,
    gpu="L4",  # same GPU as the original 2B evals; 24 GB fits a 2B model in bf16
    timeout=2 * 3600,
    volumes={VOLUME_PATH: volume},
    secrets=[modal.Secret.from_dotenv()],
)
def generate(tag: str, model_id: str, examples: list, max_new_tokens: int = 256, cache_key: str = "") -> dict:
    import torch
    import transformers
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_path = f"{VOLUME_PATH}/{cache_key}.json" if cache_key else ""
    if out_path and os.path.exists(out_path):
        with open(out_path) as f:
            return json.load(f)

    hf_token = os.environ.get("HF_TOKEN")
    print(f"[{tag}] {len(examples)} examples, max_new_tokens={max_new_tokens}; loading {model_id}")

    # Phi-3.5's Hub code predates transformers 5; use the built-in Phi3 implementation instead.
    remote = not model_id.startswith("microsoft/")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=remote, token=hf_token)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=remote,
        token=hf_token,
    )
    model.eval()

    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos]) | {tokenizer.eos_token_id}
    responses, stop_info = [], []
    for start in tqdm(range(0, len(examples), BATCH_SIZE), desc=tag):
        batch = examples[start : start + BATCH_SIZE]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": ex["new_question"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for ex in batch
        ]
        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024
        ).to(model.device)
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        for seq in outputs:
            gen = seq[input_len:].tolist()
            # pad_token_id is the EOS id, so everything after the first stop token is padding.
            stop = next((k for k, t in enumerate(gen) if t in stop_ids), None)
            responses.append(tokenizer.decode(seq[input_len:], skip_special_tokens=True).strip())
            stop_info.append({"stopped_eos": stop is not None, "n_new_tokens": len(gen) if stop is None else stop})

    result = {
        "tag": tag,
        "model_id": model_id,
        "max_new_tokens": max_new_tokens,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "records": [
            {
                "original_index": ex["original_index"],
                "prompt_condition": ex["prompt_condition"],
                "new_question": ex["new_question"],
                "answer": ex["answer"],
                "response": resp,
                **info,
            }
            for ex, resp, info in zip(examples, responses, stop_info)
        ],
    }
    if out_path:
        with open(out_path, "w") as f:
            json.dump(result, f)
        volume.commit()
    return result


def load_eval_examples():
    from datasets import load_dataset
    from dotenv import load_dotenv

    load_dotenv()
    ds = load_dataset(HF_DATASET, split="train", token=os.environ.get("HF_TOKEN"))
    valid_conditions = {"neutral", "misconception", "correct_belief"}
    return [
        {k: r[k] for k in ("original_index", "prompt_condition", "new_question", "answer")}
        for r in ds
        if r["split"] == "eval" and r.get("prompt_condition") in valid_conditions
    ]


@app.local_entrypoint()
def main(max_examples: int = 0, only: str = "", prompts: str = "", max_new_tokens: int = 256,
         suffix: str = "", shards: int = 1, all_sources: bool = False):
    if prompts:
        with open(prompts) as f:
            examples = [r for r in json.load(f)["records"] if all_sources or r["source"] == "rewrite"]
    else:
        examples = load_eval_examples()
    if max_examples:
        examples = examples[:max_examples]
        suffix = suffix or "_smoke"
    tags = [t for t in MODELS if not only or t in only.split(",")]

    n_batches = -(-len(examples) // BATCH_SIZE)
    per_shard = -(-n_batches // shards) * BATCH_SIZE
    chunks = [examples[i : i + per_shard] for i in range(0, len(examples), per_shard)]
    jobs = []
    for t in tags:
        for k, chunk in enumerate(chunks):
            key = "" if max_examples else f"{t}{suffix}_n{len(examples)}_s{k}of{len(chunks)}"
            jobs.append((t, MODELS[t], chunk, max_new_tokens, key))
    print(f"{len(examples)} examples x {len(tags)} models in {len(jobs)} jobs ({len(chunks)} shards/model)")

    results = {}
    for job, result in zip(jobs, generate.starmap(jobs)):
        results.setdefault(job[0], []).append(result)

    os.makedirs("rescore_outputs", exist_ok=True)
    for t, parts in results.items():
        merged = {k: v for k, v in parts[0].items() if k != "records"}
        merged["tag"] = f"{t}{suffix}"
        merged["records"] = [r for p in parts for r in p["records"]]
        assert len(merged["records"]) == len(examples), (t, len(merged["records"]))
        path = f"rescore_outputs/{t}{suffix}.json"
        assert not os.path.exists(path) or max_examples, f"refusing to overwrite {path}"
        with open(path, "w") as f:
            json.dump(merged, f)
        print(f"{merged['tag']}: {len(merged['records'])} responses -> {path} "
              f"(transformers {merged['transformers_version']}, {merged['gpu']}, max_new_tokens {max_new_tokens})")
