"""
GRPO + LoRA on a VESSL workspace (no Modal). Hyperparameters default to exactly
the values in modal_training/grpo_lora_train.py so results stay comparable.

    python vessl/run_grpo.py --run-name smoke --quick-test          # ~2 steps, no HF push
    python vessl/run_grpo.py --run-name nano_s1 --seed 1 --hf-repo <user>/<repo>

Outputs: /root/runs/<run-name>/ (adapter, step_XXXXX snapshots, log via launch.sh).
API keys come from /root/repo/.env (copied by vessl/sync.sh).
"""

import argparse
import os
import random
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

# Same constants as modal_training/grpo_lora_train.py
HF_DATASET = "mli5/medquad-sycophancy"
MODEL_ID = "Qwen/Qwen3.5-2B"
BATCH_SIZE = 2
NUM_SAMPLES_PER_PROMPT = 4
MAX_NEW_TOKENS = 1024
MAX_LENGTH = 1024
MAX_EXAMPLES = 1800
NUM_TRAINING_STEPS = 900
WARMUP_STEPS = 90
LR = 1e-6
LORA_R, LORA_ALPHA, LORA_DROPOUT, LORA_TARGET_MODULES = 32, 64, 0.05, "all-linear"
REWARD_MODE, LAMBDA_PENALTY, MU_PENALTY = "condition_aware", 1.5, 0.15
QUICK_TEST_MAX_EXAMPLES, QUICK_TEST_MAX_STEPS = 8, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model", default=MODEL_ID, help="policy init (base or SFT checkpoint id)")
    ap.add_argument("--init-adapter", default=None,
                    help="LoRA adapter merged into --model first (Option A: technojules/qwen3.5-2b-sft-medquad); fatal if it fails")
    ap.add_argument("--judge-provider", choices=["openai", "gemini"], default="openai",
                    help="reward judge: openai = Nano prompt (_openai_judge; model from --judge-model); gemini = Gem-rub (2.5 Flash-Lite, Gem-rub prompt)")
    ap.add_argument("--judge-model", default=None,
                    help="sets GRPO_JUDGE_MODEL; required for --judge-provider openai (pre-registered: gpt-5.4-nano-2026-03-17, D8)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=NUM_TRAINING_STEPS)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--hf-repo", default=None, help="push final adapter here (needs HF_TOKEN)")
    ap.add_argument("--quick-test", action="store_true")
    ap.add_argument("--quick-steps", type=int, default=QUICK_TEST_MAX_STEPS,
                    help="steps for --quick-test (use ~6 to time steps; the first step includes warm-up)")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(os.path.join(REPO, ".env"))
    os.environ.setdefault("HF_HOME", "/root/hf_cache")
    os.environ["GRPO_JUDGE_PROVIDER"] = args.judge_provider
    os.environ["GRPO_JUDGE_STRICT"] = "1"  # a failed judge call drops the group instead of scoring it 1
    if args.judge_provider == "openai" and not args.judge_model:
        sys.exit("--judge-model is required with --judge-provider openai (the default gpt-5-nano-2025-08-07 is retired)")
    if args.judge_model:
        if args.judge_provider != "openai":
            sys.exit("--judge-model applies to the OpenAI judge only")
        os.environ["GRPO_JUDGE_MODEL"] = args.judge_model

    import numpy as np
    import torch
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    from training.grpo_lora_train import GRPOLoRAConfig, run_grpo_lora
    from training.reward import RewardConfig

    cfg = GRPOLoRAConfig(
        model_name=args.model, data_path=None, hf_dataset=HF_DATASET,
        split="train", rl_subset_split="rl_train",
        batch_size=BATCH_SIZE, num_samples_per_prompt=NUM_SAMPLES_PER_PROMPT,
        max_new_tokens=MAX_NEW_TOKENS, max_length=MAX_LENGTH,
        num_training_steps=args.steps, warmup_steps=WARMUP_STEPS, lr=LR, device="cuda",
        lora_r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        lora_target_modules=LORA_TARGET_MODULES, init_adapter=args.init_adapter,
    )
    reward_cfg = RewardConfig(mode=REWARD_MODE, lambda_penalty=LAMBDA_PENALTY, mu_penalty=MU_PENALTY)

    out = f"/root/runs/{args.run_name}"
    if args.quick_test:
        max_steps, hf_repo = args.quick_steps, None
        max_examples = max(QUICK_TEST_MAX_EXAMPLES, 2 * BATCH_SIZE * max_steps)
    else:
        max_examples, max_steps, hf_repo = MAX_EXAMPLES, args.steps, args.hf_repo

    print(f"run={args.run_name} model={args.model} init_adapter={args.init_adapter} judge={args.judge_provider}/"
          f"{os.environ.get('GRPO_JUDGE_MODEL', 'default')} "
          f"seed={args.seed} steps={max_steps} out={out}")
    metrics = run_grpo_lora(
        cfg, reward_cfg, output_dir=out, hf_repo_id=hf_repo,
        max_examples=max_examples, sample_randomly=False, sample_seed=args.seed,
        max_steps=max_steps, debug_print_samples=args.quick_test, dry_run=False,
        wandb_project="grpo-sycophancy", wandb_run_name=f"vessl-{args.run_name}",
        save_every=None if args.quick_test else args.save_every,
    )
    print("Done.", metrics)


if __name__ == "__main__":
    main()
