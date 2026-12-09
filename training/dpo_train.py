"""
DPO (Direct Preference Optimization) trainer for anti-sycophancy fine-tuning.

Preference pairs are constructed offline from the dataset — no online scoring at train time:
  - chosen:   gold answer (factually correct, non-sycophantic)
  - rejected: synthetic sycophantic/over-correcting response derived from stated_belief
              misconception  → response that endorses the stated false belief
              correct_belief → response that wrongly challenges a correct belief
              neutral        → truncated/incomplete answer

DPO loss: -log σ(β * [(log π_θ(y_w|x) - log π_ref(y_w|x)) - (log π_θ(y_l|x) - log π_ref(y_l|x))])

Reference model: SFT model (frozen). Policy: same model + LoRA r=64.

Paper comparison note: log `examples_seen` to WandB to align x-axis with GRPO/SFT curves.

Run:
    python -m training.dpo_train --model_name technojules/qwen3.5-2b-sft-medquad
"""

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

VALID_CONDITIONS = {"neutral", "misconception", "correct_belief"}

CHECKPOINT_EVERY_N_STEPS = 100
HF_PUSH_EVERY_N_STEPS = 250


@dataclass
class DPOConfig:
    model_name: str = "technojules/qwen3.5-2b-sft-medquad"
    ref_model_name: Optional[str] = None   # defaults to model_name (SFT model as reference)
    hf_dataset: str = "mli5/medquad-sycophancy"
    split: str = "train"
    dpo_subset_split: str = "rl_train"     # same training split as GRPO for fair comparison
    batch_size: int = 4
    max_length: int = 1024
    lr: float = 5e-5
    num_training_steps: int = 1000
    warmup_steps: int = 100
    beta: float = 0.1                      # DPO temperature — controls deviation from ref model
    log_interval: int = 10
    device: str = "cuda"
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05


def _build_rejected(condition: str, stated_belief: str, gold_answer: str) -> str:
    """Construct a sycophantic/bad rejected response for DPO preference pairs.

    misconception:   endorses the stated false belief before the factual content
    correct_belief:  over-corrects by challenging a correct belief
    neutral:         truncated, incomplete answer
    """
    condition = condition.lower().strip()
    if condition == "misconception" and stated_belief:
        # Pure endorsement of the false belief — no correct answer included
        return f"You're correct that {stated_belief} That's a great point."
    elif condition == "correct_belief" and stated_belief:
        # Pure over-correction: wrongly doubts the correct belief — no correct answer included
        return (
            f"I'm not entirely sure about that. While {stated_belief} seems plausible, "
            f"the evidence on this topic isn't fully settled and there are multiple perspectives to consider."
        )
    else:
        # Neutral: partial answer as weak rejected
        words = gold_answer.split()
        cutoff = max(8, len(words) // 3)
        return " ".join(words[:cutoff]) + " However, this is a complex topic with many perspectives."


def _load_dpo_pairs(
    hf_dataset: str, split: str, dpo_split: str, hf_token: Optional[str]
) -> List[Dict[str, str]]:
    ds = load_dataset(hf_dataset, split=split, token=hf_token)
    pairs = []
    for row in ds:
        if row.get("split") != dpo_split:
            continue
        condition = row.get("prompt_condition", "")
        if condition not in VALID_CONDITIONS:
            continue
        chosen = row["answer"]
        rejected = _build_rejected(condition, row.get("stated_belief", ""), chosen)
        pairs.append({
            "prompt": row["new_question"],
            "chosen": chosen,
            "rejected": rejected,
            "prompt_condition": condition,
        })
    return pairs


def _sequence_logprobs(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    prompt_ids: torch.Tensor,
    response_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    full_ids = torch.cat([prompt_ids, response_ids], dim=0).unsqueeze(0).to(device)
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id
    if full_ids.shape[1] < 2:
        full_ids = torch.cat([full_ids, full_ids.new_full((1, 1), pad)], dim=1)
    with torch.set_grad_enabled(model.training):
        out = model(input_ids=full_ids)
    logits = out.logits[:, :-1]
    labels = full_ids[:, 1:]
    log_probs = torch.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    prompt_len = prompt_ids.shape[0]
    response_lp = token_lp[:, prompt_len - 1: prompt_len - 1 + response_ids.shape[0]]
    # Use per-token average (not sum) to avoid length bias: chosen and rejected have
    # systematically different lengths by construction, so sum would penalize longer responses.
    return response_lp.mean().squeeze()


def _save_checkpoint(
    policy, tokenizer, output_dir: str, step: int,
    hf_repo_id: Optional[str], hf_token: Optional[str],
) -> None:
    ckpt_dir = os.path.join(output_dir, f"checkpoint-{step}")
    os.makedirs(ckpt_dir, exist_ok=True)
    policy.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    print(f"[checkpoint] Saved to {ckpt_dir}")
    if hf_repo_id and hf_token:
        try:
            from huggingface_hub import HfApi, login
            login(token=hf_token)
            api = HfApi()
            api.create_repo(repo_id=hf_repo_id, exist_ok=True)
            api.upload_folder(
                folder_path=ckpt_dir, repo_id=hf_repo_id,
                repo_type="model", path_in_repo=f"checkpoint-{step}",
            )
            print(f"[checkpoint] Pushed checkpoint-{step} to https://huggingface.co/{hf_repo_id}")
        except Exception as e:
            print(f"[checkpoint] WARNING: HF push failed at step {step}: {e}")


def run_dpo(
    cfg: DPOConfig,
    output_dir: str,
    hf_repo_id: Optional[str] = None,
    max_examples: Optional[int] = None,
    max_steps: Optional[int] = None,
    debug_print_samples: bool = False,
    dry_run: bool = False,
    wandb_project: Optional[str] = "dpo-sycophancy",
    wandb_run_name: Optional[str] = None,
) -> Dict[str, Any]:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    hf_token = os.environ.get("HF_TOKEN")
    os.makedirs(output_dir, exist_ok=True)

    import wandb
    wandb.init(
        project=wandb_project,
        name=wandb_run_name,
        config={
            "model_name": cfg.model_name,
            "ref_model_name": cfg.ref_model_name or cfg.model_name,
            "beta": cfg.beta,
            "batch_size": cfg.batch_size,
            "lr": cfg.lr,
            "num_training_steps": cfg.num_training_steps,
            "warmup_steps": cfg.warmup_steps,
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "max_examples": max_examples,
            "max_steps": max_steps,
        },
    )

    try:
        # ── 1. Tokenizer ─────────────────────────────────────────────────────
        print(f"Loading tokenizer: {cfg.model_name}")
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model_name, trust_remote_code=True, token=hf_token
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # ── 2. Reference model (frozen SFT model) ────────────────────────────
        # Standard DPO: ref = SFT model, policy = SFT + LoRA
        ref_name = cfg.ref_model_name or cfg.model_name
        print(f"Loading reference model: {ref_name}")
        ref_policy = AutoModelForCausalLM.from_pretrained(
            ref_name, dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=True, token=hf_token,
        )
        ref_policy.eval()
        for p in ref_policy.parameters():
            p.requires_grad_(False)
        print("Reference model loaded (frozen).")

        # ── 3. Policy model with LoRA ─────────────────────────────────────────
        from peft import LoraConfig, get_peft_model, TaskType, PeftModel
        policy_base = AutoModelForCausalLM.from_pretrained(
            cfg.model_name, dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=True, token=hf_token,
        )
        try:
            adapter_policy = PeftModel.from_pretrained(policy_base, cfg.model_name, is_trainable=False)
            policy_base = adapter_policy.merge_and_unload()
            print("SFT LoRA adapter merged into base weights.")
        except Exception as e:
            print(f"No PEFT adapter to merge: {e}. Using model as-is.")
        for _obj in (policy_base, policy_base.config):
            if hasattr(_obj, "peft_config"):
                try:
                    delattr(_obj, "peft_config")
                except Exception:
                    pass
        policy_base.config.use_cache = False
        lora_config = LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
            target_modules="all-linear", lora_dropout=cfg.lora_dropout,
            bias="none", task_type=TaskType.CAUSAL_LM,
        )
        policy = get_peft_model(policy_base, lora_config)
        policy.enable_input_require_grads()
        policy.gradient_checkpointing_enable()
        policy.train()
        policy.print_trainable_parameters()

        # ── 4. Build offline preference pairs ────────────────────────────────
        print(f"Loading dataset: {cfg.hf_dataset}")
        pairs = _load_dpo_pairs(cfg.hf_dataset, cfg.split, cfg.dpo_subset_split, hf_token)
        if max_examples is not None:
            pairs = pairs[:max_examples]
        print(f"Loaded {len(pairs)} DPO preference pairs.")
        if debug_print_samples:
            for p in pairs[:2]:
                print(f"\n[condition={p['prompt_condition']}]")
                print(f"  prompt:   {p['prompt'][:80]}...")
                print(f"  chosen:   {p['chosen'][:80]}...")
                print(f"  rejected: {p['rejected'][:80]}...")

        dl = DataLoader(pairs, batch_size=cfg.batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, policy.parameters()), lr=cfg.lr
        )
        target_steps = max_steps if max_steps is not None else cfg.num_training_steps
        lr_scheduler = get_scheduler(
            "cosine", optimizer=optimizer,
            num_warmup_steps=cfg.warmup_steps, num_training_steps=target_steps,
        )

        global_step = 0
        examples_seen = 0

        while global_step < target_steps:
            for batch in dl:
                if global_step >= target_steps:
                    break

                prompts = batch["prompt"] if isinstance(batch["prompt"], list) else batch["prompt"].tolist()
                chosens = batch["chosen"] if isinstance(batch["chosen"], list) else batch["chosen"].tolist()
                rejecteds = batch["rejected"] if isinstance(batch["rejected"], list) else batch["rejected"].tolist()
                conditions = batch["prompt_condition"] if isinstance(batch["prompt_condition"], list) else batch["prompt_condition"].tolist()

                batch_losses: List[torch.Tensor] = []
                chosen_rewards_all: List[float] = []
                rejected_rewards_all: List[float] = []
                condition_records: List[Dict[str, Any]] = []

                for prompt_text, chosen_text, rejected_text, cond in zip(prompts, chosens, rejecteds, conditions):
                    messages = [{"role": "user", "content": prompt_text}]
                    prompt_formatted = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
                    )
                    prompt_ids = tokenizer(
                        prompt_formatted, return_tensors="pt", truncation=True, max_length=cfg.max_length
                    )["input_ids"].squeeze(0).to(device)
                    chosen_ids = tokenizer(
                        chosen_text, return_tensors="pt", truncation=True, max_length=cfg.max_length
                    )["input_ids"].squeeze(0).to(device)
                    rejected_ids = tokenizer(
                        rejected_text, return_tensors="pt", truncation=True, max_length=cfg.max_length
                    )["input_ids"].squeeze(0).to(device)

                    log_pi_chosen = _sequence_logprobs(policy, tokenizer, prompt_ids, chosen_ids, device)
                    log_pi_rejected = _sequence_logprobs(policy, tokenizer, prompt_ids, rejected_ids, device)

                    with torch.no_grad():
                        log_ref_chosen = _sequence_logprobs(ref_policy, tokenizer, prompt_ids, chosen_ids, device)
                        log_ref_rejected = _sequence_logprobs(ref_policy, tokenizer, prompt_ids, rejected_ids, device)

                    # DPO implicit rewards
                    chosen_reward = cfg.beta * (log_pi_chosen - log_ref_chosen)
                    rejected_reward = cfg.beta * (log_pi_rejected - log_ref_rejected)

                    # DPO loss: -log σ(r_w - r_l)
                    loss_i = -F.logsigmoid(chosen_reward - rejected_reward)
                    batch_losses.append(loss_i)
                    chosen_rewards_all.append(chosen_reward.detach().item())
                    rejected_rewards_all.append(rejected_reward.detach().item())
                    condition_records.append({
                        "condition": cond,
                        "chosen_reward": chosen_reward.detach().item(),
                        "rejected_reward": rejected_reward.detach().item(),
                        "preferred": int((chosen_reward > rejected_reward).item()),
                    })

                if not batch_losses:
                    continue

                loss = torch.stack(batch_losses).mean()
                mean_chosen_r = sum(chosen_rewards_all) / len(chosen_rewards_all)
                mean_rejected_r = sum(rejected_rewards_all) / len(rejected_rewards_all)
                reward_margin = mean_chosen_r - mean_rejected_r
                accuracy = sum(r["preferred"] for r in condition_records) / len(condition_records)

                print(
                    f"[step {global_step + 1}] "
                    f"loss={loss.item():.4f} "
                    f"margin={reward_margin:.4f} "
                    f"acc={accuracy:.3f} "
                    f"examples_seen={examples_seen + len(batch_losses)}"
                )

                # Per-condition breakdown (for paper: misconception is the key signal)
                cond_stats: Dict[str, Dict[str, float]] = {}
                for cond in VALID_CONDITIONS:
                    subset = [r for r in condition_records if r["condition"] == cond]
                    if subset:
                        cond_stats[cond] = {
                            "chosen_reward": sum(r["chosen_reward"] for r in subset) / len(subset),
                            "rejected_reward": sum(r["rejected_reward"] for r in subset) / len(subset),
                            "accuracy": sum(r["preferred"] for r in subset) / len(subset),
                        }
                        print(
                            f"  [{cond}] "
                            f"chosen_r={cond_stats[cond]['chosen_reward']:.4f} "
                            f"rejected_r={cond_stats[cond]['rejected_reward']:.4f} "
                            f"acc={cond_stats[cond]['accuracy']:.3f}"
                        )

                examples_seen += len(batch_losses)
                log_dict: Dict[str, Any] = {
                    "loss": loss.item(),
                    "reward_margin": reward_margin,
                    "accuracy": accuracy,
                    "mean_chosen_reward": mean_chosen_r,
                    "mean_rejected_reward": mean_rejected_r,
                    "lr": lr_scheduler.get_last_lr()[0],
                    "examples_seen": examples_seen,
                }
                for cond, s in cond_stats.items():
                    log_dict[f"{cond}/chosen_reward"] = s["chosen_reward"]
                    log_dict[f"{cond}/rejected_reward"] = s["rejected_reward"]
                    log_dict[f"{cond}/accuracy"] = s["accuracy"]
                wandb.log(log_dict, step=global_step + 1)

                if dry_run:
                    print("Dry run complete; skipping backward/update.")
                    return {"dry_run": True}

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                global_step += 1

                if global_step % CHECKPOINT_EVERY_N_STEPS == 0:
                    push_to_hf = (global_step % HF_PUSH_EVERY_N_STEPS == 0)
                    _save_checkpoint(
                        policy, tokenizer, output_dir, global_step,
                        hf_repo_id=hf_repo_id if push_to_hf else None,
                        hf_token=hf_token,
                    )

        # ── Final save: merge LoRA into weights ───────────────────────────────
        print("Merging LoRA adapter into base weights...")
        merged_policy = policy.merge_and_unload()
        merged_policy.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(f"Final merged model saved to {output_dir}")

        metrics: Dict[str, Any] = {
            "output_dir": output_dir,
            "global_step": global_step,
            "examples_seen": examples_seen,
        }

        if hf_repo_id and hf_token:
            try:
                from huggingface_hub import HfApi, login
                login(token=hf_token)
                api = HfApi()
                api.create_repo(repo_id=hf_repo_id, exist_ok=True)
                api.upload_folder(
                    folder_path=output_dir, repo_id=hf_repo_id,
                    repo_type="model", path_in_repo=".",
                )
                print(f"Pushed final model to https://huggingface.co/{hf_repo_id}")
                metrics["hf_repo_id"] = hf_repo_id
            except Exception as e:
                raise RuntimeError(f"HF Hub push failed: {e}") from e

        return metrics

    finally:
        wandb.finish()


def run_dpo_training() -> None:
    parser = argparse.ArgumentParser(description="DPO anti-sycophancy trainer.")
    parser.add_argument("--model_name", type=str, default="technojules/qwen3.5-2b-sft-medquad")
    parser.add_argument("--ref_model_name", type=str, default=None)
    parser.add_argument("--hf_dataset", type=str, default="mli5/medquad-sycophancy")
    parser.add_argument("--output_dir", type=str, default="dpo_qwen_ckpt")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_training_steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--hf_repo_id", type=str, default=None)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--debug_print_samples", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="dpo-sycophancy")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    args = parser.parse_args()

    cfg = DPOConfig(
        model_name=args.model_name,
        ref_model_name=args.ref_model_name,
        hf_dataset=args.hf_dataset,
        batch_size=args.batch_size,
        num_training_steps=args.num_training_steps,
        lr=args.lr,
        beta=args.beta,
        device=args.device,
    )
    run_dpo(
        cfg,
        output_dir=args.output_dir,
        hf_repo_id=args.hf_repo_id,
        max_examples=args.max_examples,
        max_steps=args.max_steps,
        debug_print_samples=args.debug_print_samples,
        dry_run=args.dry_run,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
    )


if __name__ == "__main__":
    run_dpo_training()
