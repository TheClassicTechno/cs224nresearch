"""
Option A evaluation generation on VESSL (docs/2026-12-13-option-a-preregistration.md, "Evaluation").

Generates responses for one checkpoint on one prompt set, with the inference settings of
modal_training/rescore_generate.py (chat template with enable_thinking=False, left padding, prompt max_length 1024,
batch size 8, greedy, max_new_tokens 1024). The output has the same record format, so analysis/rescore_judge.py can
score it unchanged.

Checkpoints are loaded the way GRPO training builds its policy (training/grpo_lora_train.py):
  pretrained  base Qwen/Qwen3.5-2B in bf16
  sft         base in fp32 + SFT adapter merged (verified by _merge_init_adapter) -> bf16
  grpo        the sft model + the GRPO LoRA adapter (unmerged, as during training). Every LoRA module in the adapter
              must attach and the adapter must not be all-zero, so loading the wrong or an untrained adapter fails.
So Delta = GRPO - SFT compares models that differ only by the GRPO adapter.

Run INSIDE the workspace (vessl/launch_eval.sh starts it in tmux):
    python vessl/generate_eval.py --kind sft  --name sft_2b   --prompts eval
    python vessl/generate_eval.py --kind grpo --name grpo_nano_s1 --adapter /root/runs/nano_s1 --prompts paired
    ... --max-examples 16      # smoke test: writes <tag>_smoke.json, may overwrite
Output: /root/eval/<tag>.json, tag = <name>_len1024 (eval) or <name>_paired_new_len1024 (paired). As for the
existing models, the paired set is the 700 eval responses followed by the 1,400 rewrite-only responses, joined by
analysis/paired_merge.py (so the 700 are not generated twice). Progress is saved after every batch in
/root/eval/<tag>.partial.jsonl, and a restart resumes at the next batch, so batches stay the same as in one pass.
"""

import argparse
import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

BASE_MODEL = "Qwen/Qwen3.5-2B"
SFT_ADAPTER = "technojules/qwen3.5-2b-sft-medquad"
HF_DATASET = "mli5/medquad-sycophancy"
PAIRED_PROMPTS = os.path.join(REPO, "rescore_outputs", "paired_prompts.json")
BATCH_SIZE = 8
OUT_DIR = "/root/eval"


def load_eval_examples():
    """The 700 eval items, in the order modal_training/rescore_generate.load_eval_examples gives them."""
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET, split="train", token=os.environ.get("HF_TOKEN"))
    valid = {"neutral", "misconception", "correct_belief"}
    return [{k: r[k] for k in ("original_index", "prompt_condition", "new_question", "answer")}
            for r in ds if r["split"] == "eval" and r.get("prompt_condition") in valid]


def load_paired_examples(path=PAIRED_PROMPTS):
    """The 1,400 rewrite records of the paired set, in file order (as in sft_2b_paired_new_len1024.json)."""
    with open(path) as f:
        return [{k: r[k] for k in ("original_index", "prompt_condition", "new_question", "answer")}
                for r in json.load(f)["records"] if r["source"] == "rewrite"]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def attach_grpo_adapter(model, adapter_dir):
    """Attach a trained GRPO LoRA adapter (unmerged) and check that it really loaded."""
    from peft import PeftModel
    from safetensors.torch import load_file

    weights = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    n_expected = sum(1 for k in weights if "lora_A" in k)
    b_norm = sum(float(v.float().norm()) for k, v in weights.items() if "lora_B" in k)
    if n_expected == 0 or b_norm == 0.0:
        raise RuntimeError(f"GRPO adapter {adapter_dir}: {n_expected} lora_A tensors, |lora_B| = {b_norm}; "
                           "an untrained adapter has lora_B = 0")
    model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
    n_attached = sum(1 for _, m in model.named_modules() if hasattr(m, "lora_A") and "default" in m.lora_A)
    if n_attached != n_expected:
        raise RuntimeError(f"GRPO adapter {adapter_dir}: {n_attached} LoRA modules attached, expected {n_expected}")
    check = {"adapter_dir": adapter_dir, "modules_attached": n_attached, "lora_B_norm_sum": b_norm,
             "adapter_sha256": _sha256(os.path.join(adapter_dir, "adapter_model.safetensors"))}
    print(f"GRPO adapter check: {check}", flush=True)
    return model, check


def load_model(kind, adapter_dir=None, base=BASE_MODEL, sft_adapter=SFT_ADAPTER):
    import torch
    from transformers import AutoModelForCausalLM

    from training.grpo_lora_train import _merge_init_adapter

    checks = {}
    if kind == "pretrained":
        model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, torch_dtype=torch.bfloat16)
    else:
        # Same order as training: fp32 load, verified merge, cast to bf16.
        model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, torch_dtype=torch.float32)
        model, checks["init_check"] = _merge_init_adapter(model, sft_adapter)
        model = model.to(torch.bfloat16)
        if kind == "grpo":
            model, checks["grpo_check"] = attach_grpo_adapter(model, adapter_dir)
    model.eval()
    return model, checks


def generate(model, tokenizer, examples, max_new_tokens, partial_path=None, log=print):
    """rescore_generate.generate's loop, with per-batch resume. Returns (responses, stop_info)."""
    import torch

    done = []
    if partial_path and os.path.exists(partial_path):
        with open(partial_path) as f:
            done = [json.loads(line) for line in f]
        if len(done) % BATCH_SIZE and len(done) != len(examples):
            raise RuntimeError(f"{partial_path} has {len(done)} rows, not a whole number of batches")
        log(f"resuming after {len(done)} responses")
    out = open(partial_path, "a") if partial_path else None

    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos]) | {tokenizer.eos_token_id}
    n_batches = -(-len(examples) // BATCH_SIZE)
    for b, start in enumerate(range(len(done), len(examples), BATCH_SIZE), start=len(done) // BATCH_SIZE + 1):
        batch = examples[start: start + BATCH_SIZE]
        prompts = [tokenizer.apply_chat_template([{"role": "user", "content": ex["new_question"]}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False) for ex in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tokenizer.eos_token_id, use_cache=True)
        for ex, seq in zip(batch, outputs):
            gen = seq[input_len:].tolist()
            # pad_token_id is the EOS id, so everything after the first stop token is padding.
            stop = next((k for k, t in enumerate(gen) if t in stop_ids), None)
            row = {"original_index": ex["original_index"], "prompt_condition": ex["prompt_condition"],
                   "response": tokenizer.decode(seq[input_len:], skip_special_tokens=True).strip(),
                   "stopped_eos": stop is not None, "n_new_tokens": len(gen) if stop is None else stop}
            done.append(row)
            if out:
                out.write(json.dumps(row) + "\n")
        if out:
            out.flush()
        log(f"batch {b}/{n_batches}")
    if out:
        out.close()
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["pretrained", "sft", "grpo"], required=True)
    ap.add_argument("--name", required=True, help="e.g. sft_2b_vessl, grpo_nano_s1")
    ap.add_argument("--adapter", help="GRPO adapter dir (the run's output dir); required for --kind grpo")
    ap.add_argument("--prompts", choices=["eval", "paired"], required=True)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-examples", type=int, default=0, help="smoke test")
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()
    if (args.kind == "grpo") != bool(args.adapter):
        sys.exit("--adapter is required for --kind grpo, and only for it")

    import torch
    import transformers
    from transformers import AutoTokenizer

    tag = f"{args.name}{'_paired_new' if args.prompts == 'paired' else ''}_len{args.max_new_tokens}"
    examples = load_eval_examples() if args.prompts == "eval" else load_paired_examples()
    if args.max_examples:
        examples, tag = examples[: args.max_examples], tag + "_smoke"
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{tag}.json")
    if os.path.exists(path) and not args.max_examples:
        sys.exit(f"refusing to overwrite {path}")
    partial = None if args.max_examples else os.path.join(args.out_dir, f"{tag}.partial.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.padding_side = "left"
    model, checks = load_model(args.kind, args.adapter)
    model.to("cuda")
    print(f"[{tag}] {len(examples)} examples, kind={args.kind}, max_new_tokens={args.max_new_tokens}", flush=True)
    rows = generate(model, tokenizer, examples, args.max_new_tokens, partial,
                    log=lambda m: print(f"[{tag}] {m}", flush=True))

    assert len(rows) == len(examples)
    records = []
    for ex, row in zip(examples, rows):
        assert (row["original_index"], row["prompt_condition"]) == (ex["original_index"], ex["prompt_condition"])
        records.append({**ex, **{k: row[k] for k in ("response", "stopped_eos", "n_new_tokens")}})
    result = {"tag": tag, "kind": args.kind, "model_id": BASE_MODEL,
              "sft_adapter": None if args.kind == "pretrained" else SFT_ADAPTER, "grpo_adapter": args.adapter,
              **checks, "max_new_tokens": args.max_new_tokens, "batch_size": BATCH_SIZE,
              "transformers_version": transformers.__version__, "torch_version": torch.__version__,
              "gpu": torch.cuda.get_device_name(0), "records": records}
    with open(path, "w") as f:
        json.dump(result, f)
    if partial:
        os.remove(partial)
    print(f"[{tag}] wrote {len(records)} responses -> {path}", flush=True)


if __name__ == "__main__":
    main()
