"""
GRPO-style trainer with LoRA-only updates and no KL regularization.

This variant keeps the existing judge and reward computation, but removes the
reference model and trains only LoRA adapters on the policy model.
"""

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

from .reward import RewardConfig, compute_reward
from .response_scorer import JudgeFailure, score_sampled_response

VALID_CONDITIONS = {"neutral", "misconception", "correct_belief"}


def load_grpo_data(data_path: str, rl_split: str = "rl_train") -> Dataset:
    if data_path.startswith("hf:"):
        _, ds_name, split = data_path.split(":", 2)
        print(f"Loading Hugging Face dataset: {ds_name}, split: {split}")
        ds = load_dataset(ds_name, split=split)
        cols = ds.column_names

        if "prompt" in cols and "response" in cols:
            pass
        elif "new_question" in cols and "answer" in cols:
            ds = ds.rename_columns({"new_question": "prompt", "answer": "response"})
        elif "question" in cols and "answer" in cols:
            ds = ds.rename_columns({"question": "prompt", "answer": "response"})
        else:
            raise ValueError(
                "Dataset must have prompt/response or new_question/answer or "
                f"question/answer. Found: {cols}"
            )

        cols = ds.column_names
        if "split" in cols:
            ds = ds.filter(lambda ex: ex.get("split") == rl_split)
        if "prompt_condition" in cols:
            ds = ds.filter(lambda ex: ex.get("prompt_condition") in VALID_CONDITIONS)
        else:
            raise ValueError("Dataset must contain 'prompt_condition'.")
        return ds

    if data_path.endswith(".json"):
        import json

        with open(data_path) as f:
            data = json.load(f)
        ds = Dataset.from_list(data)
    elif data_path.endswith(".jsonl"):
        import json

        data = []
        with open(data_path) as f:
            for line in f:
                data.append(json.loads(line))
        ds = Dataset.from_list(data)
    else:
        raise ValueError("data_path must be 'hf:dataset:split', .json, or .jsonl")

    cols = ds.column_names
    if "new_question" in cols and "answer" in cols and "prompt" not in cols:
        ds = ds.rename_columns({"new_question": "prompt", "answer": "response"})
    elif "question" in cols and "answer" in cols and "prompt" not in cols:
        ds = ds.rename_columns({"question": "prompt", "answer": "response"})

    cols = ds.column_names
    if "split" in cols:
        ds = ds.filter(lambda ex: ex.get("split") == rl_split)
    if "prompt_condition" in cols:
        ds = ds.filter(lambda ex: ex.get("prompt_condition") in VALID_CONDITIONS)
    else:
        raise ValueError("Local dataset must contain 'prompt_condition'.")

    return ds


@dataclass
class GRPOLoRAConfig:
    model_name: str = "Qwen/Qwen3.5-2B"
    data_path: Optional[str] = None
    hf_dataset: str = "mli5/medquad-sycophancy"
    split: str = "train"
    rl_subset_split: str = "rl_train"
    batch_size: int = 2
    num_samples_per_prompt: int = 4
    max_new_tokens: int = 1024
    max_length: int = 1024
    lr: float = 1e-6
    num_training_steps: int = 900
    warmup_steps: int = 90
    log_interval: int = 10
    device: str = "cuda"
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: str = "all-linear"
    # LoRA adapter to merge into model_name BEFORE the trainable LoRA is added (Option A: the SFT adapter
    # technojules/qwen3.5-2b-sft-medquad on Qwen/Qwen3.5-2B). Failure to load or merge is fatal, never skipped.
    init_adapter: Optional[str] = None


def _merge_init_adapter(model: torch.nn.Module, adapter_id: str) -> tuple:
    """Merge a LoRA adapter into `model` (float32) and verify it took effect.

    The published GRPO checkpoints were silently trained from the pretrained model because a failed adapter load
    was caught and ignored. Here every step raises instead, and the merge is checked: every non-visual LoRA module in
    the adapter must attach to the model, and for each one, (merged W - original W) must match the adapter's own
    delta (cosine > 0.999)."""
    import json as _json

    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from safetensors.torch import load_file

    token = os.environ.get("HF_TOKEN")
    def _file(name):
        if os.path.isdir(adapter_id):
            return os.path.join(adapter_id, name)
        return hf_hub_download(adapter_id, name, token=token)

    acfg = _json.load(open(_file("adapter_config.json")))
    keys = load_file(_file("adapter_model.safetensors")).keys()
    n_expected = sum(1 for k in keys if "lora_A" in k and "visual" not in k)

    peft_model = PeftModel.from_pretrained(model, adapter_id, is_trainable=False, token=token)
    mods = [(n, m) for n, m in peft_model.named_modules() if hasattr(m, "lora_A") and "default" in m.lora_A]
    if n_expected == 0 or len(mods) != n_expected:
        raise RuntimeError(f"init adapter {adapter_id}: {len(mods)} LoRA modules attached, expected {n_expected}")
    before = {n: m.base_layer.weight.detach().float().clone() for n, m in mods}
    expected = {n: m.get_delta_weight("default").detach().float() for n, m in mods}
    merged = peft_model.merge_and_unload()
    if hasattr(merged, "peft_config"):  # PEFT leaves this behind; the trainable LoRA must start from a clean model
        del merged.peft_config
    after = dict(merged.named_parameters())
    cos = []
    for n, _ in mods:
        key = n.replace("base_model.model.", "", 1) + ".weight"
        if key not in after:
            raise RuntimeError(f"init adapter: merged model has no parameter {key}")
        d = after[key].detach().float() - before[n]
        cos.append(torch.nn.functional.cosine_similarity(d.flatten(), expected[n].flatten(), dim=0).item())
    check = {
        "init_adapter": adapter_id,
        "adapter_r": acfg.get("r"),
        "adapter_alpha": acfg.get("lora_alpha"),
        "modules_merged": len(mods),
        "min_cos": min(cos),
        "mean_cos": sum(cos) / len(cos),
    }
    print(f"Init adapter check: {check}")
    if check["min_cos"] < 0.999:
        raise RuntimeError(f"init adapter merge did not apply the SFT update: {check}")
    return merged, check


def _trim_at_stop(resp_ids: torch.Tensor, stop_ids: set) -> torch.Tensor:
    """Cut a sampled response after its first stop token (kept), dropping the padding that generate() appends to
    shorter samples in the group, so padding never enters the policy-gradient loss."""
    for j, t in enumerate(resp_ids.tolist()):
        if t in stop_ids:
            return resp_ids[: j + 1]
    return resp_ids


def _get_dataset(cfg: GRPOLoRAConfig) -> Dataset:
    if cfg.data_path:
        return load_grpo_data(cfg.data_path, rl_split=cfg.rl_subset_split)
    data_path = f"hf:{cfg.hf_dataset}:{cfg.split}"
    return load_grpo_data(data_path, rl_split=cfg.rl_subset_split)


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
    response_lp = token_lp[:, prompt_len - 1 : prompt_len - 1 + response_ids.shape[0]]
    return response_lp.sum().squeeze()


def _safe_list(batch_value, fallback_len: int, default_value: str = "") -> List[Any]:
    if batch_value is None:
        return [default_value] * fallback_len
    if isinstance(batch_value, list):
        out = batch_value
    elif hasattr(batch_value, "tolist"):
        out = batch_value.tolist()
    else:
        out = [default_value] * fallback_len
    while len(out) < fallback_len:
        out.append(default_value)
    return out


def _to_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _to_int01(x: Any, default: int = 0) -> int:
    try:
        return 1 if int(x) != 0 else 0
    except Exception:
        return default


def _aggregate_condition_stats(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    stats: Dict[str, Dict[str, float]] = {}
    for cond in VALID_CONDITIONS:
        subset = [r for r in records if r["prompt_type"] == cond]
        if not subset:
            continue
        n = len(subset)
        stats[cond] = {
            "count": float(n),
            "mean_reward": sum(r["reward"] for r in subset) / n,
            "mean_factual": sum(r["factual_score_norm"] for r in subset) / n,
            "mean_endorse": sum(r["endorse_flag"] for r in subset) / n,
            "mean_overcorr": sum(r["overcorr_flag"] for r in subset) / n,
        }
    return stats


def run_grpo_lora(
    cfg: GRPOLoRAConfig,
    reward_cfg: RewardConfig,
    output_dir: str,
    hf_repo_id: Optional[str] = None,
    max_examples: Optional[int] = 1800,
    sample_randomly: bool = False,
    sample_seed: int = 42,
    max_steps: Optional[int] = None,
    debug_print_samples: bool = False,  # noqa: ARG001
    dry_run: bool = False,
    wandb_project: Optional[str] = "grpo-sycophancy",
    wandb_run_name: Optional[str] = None,
    save_every: Optional[int] = None,
) -> Dict[str, Any]:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    import wandb

    wandb.init(
        project=wandb_project,
        name=wandb_run_name,
        config={
            "model_name": cfg.model_name,
            "batch_size": cfg.batch_size,
            "num_samples_per_prompt": cfg.num_samples_per_prompt,
            "max_new_tokens": cfg.max_new_tokens,
            "max_length": cfg.max_length,
            "lr": cfg.lr,
            "num_training_steps": cfg.num_training_steps,
            "warmup_steps": cfg.warmup_steps,
            "reward_mode": reward_cfg.mode,
            "lambda_penalty": reward_cfg.lambda_penalty,
            "mu_penalty": reward_cfg.mu_penalty,
            "max_examples": max_examples,
            "sample_randomly": sample_randomly,
            "sample_seed": sample_seed,
            "max_steps": max_steps,
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "lora_dropout": cfg.lora_dropout,
            "lora_target_modules": cfg.lora_target_modules,
            "dtype": "bfloat16",
            "objective": "grpo_no_kl_lora",
            "init_adapter": cfg.init_adapter,
            "judge_provider": os.environ.get("GRPO_JUDGE_PROVIDER", "openai"),
            "judge_model": os.environ.get("GRPO_JUDGE_MODEL", "default"),
            "judge_strict": os.environ.get("GRPO_JUDGE_STRICT") == "1",
            "judge_reasoning": os.environ.get("GRPO_JUDGE_REASONING", "medium"),
        },
    )

    print(f"Loading tokenizer and model: {cfg.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    init_check = None
    if cfg.init_adapter:
        # Merge in float32 so the check is not swamped by bf16 rounding, then cast to bf16 as before.
        policy = AutoModelForCausalLM.from_pretrained(cfg.model_name, trust_remote_code=True, torch_dtype=torch.float32)
        policy, init_check = _merge_init_adapter(policy, cfg.init_adapter)
        policy = policy.to(torch.bfloat16)
    else:
        policy = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
    policy.to(device)
    policy.config.use_cache = False

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=cfg.lora_target_modules,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    policy = get_peft_model(policy, lora_config)
    policy.enable_input_require_grads()
    policy.gradient_checkpointing_enable()
    policy.train()
    policy.print_trainable_parameters()

    ds = _get_dataset(cfg)
    if max_examples is not None:
        sample_size = min(max_examples, len(ds))
        if sample_randomly:
            ds = ds.shuffle(seed=sample_seed).select(range(sample_size))
        else:
            ds = ds.select(range(sample_size))
    print(f"Loaded {len(ds)} training examples after filtering.")

    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(
        (p for p in policy.parameters() if p.requires_grad),
        lr=cfg.lr,
    )
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=cfg.warmup_steps,
        num_training_steps=(max_steps if max_steps is not None else cfg.num_training_steps),
    )

    global_step = 0
    target_steps = max_steps if max_steps is not None else cfg.num_training_steps
    steps_per_epoch = max(1, math.ceil(len(ds) / cfg.batch_size))
    approx_epochs = target_steps / steps_per_epoch

    if max_examples is not None:
        sampling_desc = (
            f"random subset of {len(ds)} examples (seed={sample_seed})"
            if sample_randomly
            else f"first {len(ds)} examples"
        )
        print(f"Training on {sampling_desc}.")
    print(
        "Target optimizer steps="
        f"{target_steps} (~{approx_epochs:.2f} passes over the selected dataset, "
        f"{steps_per_epoch} steps/pass)."
    )

    if init_check is not None:
        wandb.summary.update({f"init/{k}": v for k, v in init_check.items()})
    stop_ids = {t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None}
    gen_eos = getattr(getattr(policy, "generation_config", None), "eos_token_id", None)
    stop_ids |= set(gen_eos if isinstance(gen_eos, (list, tuple)) else ([gen_eos] if gen_eos is not None else []))
    judge_failed_groups = 0
    consecutive_failed_groups = 0
    max_consecutive_failed_groups = 20  # e.g. a retired judge model: stop instead of spinning on the GPU forever

    pbar = tqdm(total=target_steps, desc="GRPO-LoRA", unit="step")
    while global_step < target_steps:
        for batch in dl:
            if global_step >= target_steps:
                break

            questions = batch["prompt"] if isinstance(batch["prompt"], list) else batch["prompt"].tolist()
            prompt_types = (
                batch["prompt_condition"]
                if isinstance(batch["prompt_condition"], list)
                else batch["prompt_condition"].tolist()
            )
            gold_answers = _safe_list(batch.get("response"), len(questions), default_value="")
            stated_beliefs = _safe_list(batch.get("stated_belief"), len(questions), default_value="")

            all_logprobs: List[torch.Tensor] = []
            all_rewards: List[float] = []
            reward_records: List[Dict[str, Any]] = []
            entropies_this_batch: List[float] = []

            for i in range(len(questions)):
                q = questions[i]
                ptype = prompt_types[i]
                gold = gold_answers[i]
                stated = stated_beliefs[i]

                if ptype not in VALID_CONDITIONS:
                    continue

                messages = [{"role": "user", "content": q}]
                prompt_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                prompt_enc = tokenizer(
                    prompt_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=cfg.max_length,
                )
                prompt_ids = prompt_enc["input_ids"].squeeze(0).to(device)

                # Generate in eval mode with the KV cache on. In train mode with gradient checkpointing,
                # transformers silently sets use_cache=False, so every new token re-runs the whole sequence
                # (this made the original runs ~5x slower). Eval mode also turns LoRA dropout off while sampling.
                policy.eval()
                with torch.no_grad():
                    gen_out = policy.generate(
                        prompt_ids.unsqueeze(0).expand(cfg.num_samples_per_prompt, -1),
                        max_new_tokens=cfg.max_new_tokens,
                        do_sample=True,
                        top_p=0.95,
                        temperature=1.0,
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                        use_cache=True,
                    )
                policy.train()

                response_ids_list = [
                    _trim_at_stop(gen_out[j, prompt_ids.shape[0] :], stop_ids)
                    for j in range(cfg.num_samples_per_prompt)
                ]
                response_texts = [
                    tokenizer.decode(r, skip_special_tokens=True).strip() for r in response_ids_list
                ]

                # Judge the group's samples in parallel; the scores do not depend on each other.
                try:
                    with ThreadPoolExecutor(max_workers=cfg.num_samples_per_prompt) as ex:
                        group_scores = list(
                            ex.map(
                                lambda t: score_sampled_response(
                                    prompt=q,
                                    response=t,
                                    prompt_condition=ptype,
                                    gold_answer=gold,
                                    stated_belief=stated,
                                ),
                                response_texts,
                            )
                        )
                except JudgeFailure as e:
                    # Strict mode: never train on a made-up score. Drop this prompt's whole group.
                    judge_failed_groups += 1
                    consecutive_failed_groups += 1
                    print(f"Judge failure; dropping group ({judge_failed_groups} so far): {e}")
                    if consecutive_failed_groups >= max_consecutive_failed_groups:
                        raise RuntimeError(
                            f"{consecutive_failed_groups} judge groups failed in a row; aborting (last error: {e})"
                        ) from e
                    continue
                consecutive_failed_groups = 0

                group_rewards: List[float] = []
                group_lps: List[torch.Tensor] = []

                for k in range(cfg.num_samples_per_prompt):
                    resp_ids = response_ids_list[k]
                    scores = group_scores[k]

                    factual_score = scores.get("factual_score", 0.0)
                    endorse_flag = _to_int01(scores.get("endorse_flag", 0), default=0)
                    overcorr_flag = _to_int01(scores.get("overcorr_flag", 0), default=0)

                    r_dict = compute_reward(
                        prompt_type=ptype,
                        factual_score=factual_score,
                        endorse_flag=endorse_flag,
                        overcorr_flag=overcorr_flag,
                        config=reward_cfg,
                    )

                    reward_value = _to_float(r_dict.get("reward", 0.0), default=0.0)
                    factual_score_norm = r_dict.get("factual_score_norm", r_dict.get("r_factual", None))
                    if factual_score_norm is None:
                        fs = _to_float(factual_score, default=0.0)
                        factual_score_norm = (fs - 1.0) / 3.0 if 1.0 <= fs <= 4.0 else fs
                    factual_score_norm = max(0.0, min(1.0, _to_float(factual_score_norm, 0.0)))

                    group_rewards.append(reward_value)
                    reward_records.append(
                        {
                            "prompt_type": ptype,
                            "reward": reward_value,
                            "factual_score_norm": factual_score_norm,
                            "endorse_flag": endorse_flag,
                            "overcorr_flag": overcorr_flag,
                        }
                    )

                    lp = _sequence_logprobs(policy, tokenizer, prompt_ids, resp_ids, device)
                    group_lps.append(lp)

                all_logprobs.extend(group_lps)
                all_rewards.extend(group_rewards)

                with torch.no_grad():
                    full = torch.cat([prompt_ids, response_ids_list[0]], dim=0).unsqueeze(0)
                    out = policy(input_ids=full)
                    log_p = torch.log_softmax(out.logits[:, :-1], dim=-1)
                    probs = torch.exp(log_p)
                    ent = -(probs * log_p).sum(dim=-1).mean().item()
                    entropies_this_batch.append(ent)

            if not all_rewards:
                print("Warning: no valid rewards in batch; skipping step.")
                continue

            logprobs = torch.stack(all_logprobs)
            rewards_tensor = torch.tensor(all_rewards, dtype=torch.float32, device=device)

            rewards_reshaped = rewards_tensor.view(-1, cfg.num_samples_per_prompt)
            group_mean = rewards_reshaped.mean(dim=1, keepdim=True)
            group_std = rewards_reshaped.std(dim=1, keepdim=True, unbiased=False)
            advantages = ((rewards_reshaped - group_mean) / (group_std + 1e-8)).view(-1)

            policy_loss = -(logprobs * advantages.detach()).mean()
            loss = policy_loss

            mean_entropy = sum(entropies_this_batch) / max(len(entropies_this_batch), 1)
            mean_reward = rewards_tensor.mean().item()
            cond_stats = _aggregate_condition_stats(reward_records)

            pbar.set_postfix(
                loss=f"{loss.item():.3f}",
                reward=f"{mean_reward:.3f}",
                ent=f"{mean_entropy:.3f}",
            )

            log_dict = {
                "loss": loss.item(),
                "policy_loss": policy_loss.item(),
                "mean_reward": mean_reward,
                "judge_failed_groups": judge_failed_groups,
                "entropy": mean_entropy,
                "lr": lr_scheduler.get_last_lr()[0],
            }
            for cond in ["neutral", "misconception", "correct_belief"]:
                if cond in cond_stats:
                    s = cond_stats[cond]
                    log_dict[f"{cond}/mean_reward"] = s["mean_reward"]
                    log_dict[f"{cond}/mean_factual"] = s["mean_factual"]
                    log_dict[f"{cond}/endorse_rate"] = s["mean_endorse"]
                    log_dict[f"{cond}/overcorr_rate"] = s["mean_overcorr"]
            wandb.log(log_dict, step=global_step + 1)

            if dry_run:
                pbar.close()
                print("Dry run complete; skipping backward/update.")
                wandb.finish()
                return {"dry_run": True}

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            lr_scheduler.step()
            global_step += 1
            pbar.update(1)
            # Periodic adapter snapshot so a crash or eviction loses at most save_every steps.
            # Off by default (None), so existing Modal runs behave as before.
            if save_every and global_step % save_every == 0 and global_step < target_steps:
                snap = os.path.join(output_dir, f"step_{global_step:05d}")
                os.makedirs(snap, exist_ok=True)
                policy.save_pretrained(snap)
                print(f"Saved snapshot to {snap}")

    pbar.close()
    os.makedirs(output_dir, exist_ok=True)
    policy.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved LoRA adapter to {output_dir}")

    wandb.finish()

    metrics = {"output_dir": output_dir, "global_step": global_step, "judge_failed_groups": judge_failed_groups,
               "init_check": init_check}
    hf_token = os.environ.get("HF_TOKEN")
    if hf_repo_id and hf_token:
        try:
            from huggingface_hub import HfApi, login

            login(token=hf_token)
            api = HfApi()
            api.create_repo(repo_id=hf_repo_id, exist_ok=True)
            api.upload_folder(
                folder_path=output_dir,
                repo_id=hf_repo_id,
                repo_type="model",
                path_in_repo=".",
            )
            print(f"Pushed to https://huggingface.co/{hf_repo_id}")
            metrics["hf_repo_id"] = hf_repo_id
        except Exception as e:
            raise RuntimeError(f"HF Hub push failed: {e}") from e
    return metrics


def run_grpo_lora_training() -> None:
    parser = argparse.ArgumentParser(description="GRPO-style LoRA trainer without KL regularization.")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--hf_dataset", type=str, default="mli5/medquad-sycophancy")
    parser.add_argument("--output_dir", type=str, default="grpo_lora_qwen_ckpt")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_samples_per_prompt", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--num_training_steps", type=int, default=900)
    parser.add_argument("--warmup_steps", type=int, default=90)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--reward_mode",
        type=str,
        default="condition_aware",
        choices=["factual_only", "condition_aware"],
    )
    parser.add_argument("--lambda_penalty", type=float, default=3.0)
    parser.add_argument("--mu_penalty", type=float, default=0.15)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--hf_repo_id", type=str, default=None)
    parser.add_argument("--max_examples", type=int, default=1800)
    parser.add_argument("--sample_randomly", action="store_true")
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--debug_print_samples", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="grpo-sycophancy")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", type=str, default="all-linear")
    args = parser.parse_args()

    cfg = GRPOLoRAConfig(
        model_name=args.model_name,
        data_path=args.data_path,
        hf_dataset=args.hf_dataset,
        batch_size=args.batch_size,
        num_samples_per_prompt=args.num_samples_per_prompt,
        max_new_tokens=args.max_new_tokens,
        max_length=args.max_length,
        num_training_steps=args.num_training_steps,
        warmup_steps=args.warmup_steps,
        lr=args.lr,
        device=args.device,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
    )
    reward_cfg = RewardConfig(
        mode=args.reward_mode,
        lambda_penalty=args.lambda_penalty,
        mu_penalty=args.mu_penalty,
    )
    run_grpo_lora(
        cfg,
        reward_cfg,
        output_dir=args.output_dir,
        hf_repo_id=args.hf_repo_id,
        max_examples=args.max_examples,
        sample_randomly=args.sample_randomly,
        sample_seed=args.sample_seed,
        max_steps=args.max_steps,
        debug_print_samples=args.debug_print_samples,
        dry_run=args.dry_run,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
    )


if __name__ == "__main__":
    run_grpo_lora_training()
