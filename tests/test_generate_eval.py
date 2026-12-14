"""Tests for vessl/generate_eval.py: checkpoint loading (base + SFT merge + GRPO adapter) and resumable generation."""
import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vessl"))
import generate_eval as ge  # noqa: E402


def _tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=4, eos_token_id=2,
                                        pad_token_id=2))


def _save_lora(model, path, targets, nonzero=True, seed=1):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    m = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=targets))
    if nonzero:
        for n, p in m.named_parameters():
            if "lora_B" in n:
                torch.nn.init.normal_(p, std=0.5)
    m.save_pretrained(path)
    return m


@pytest.fixture
def ckpts(tmp_path):
    base = tmp_path / "base"
    _tiny_model().save_pretrained(base)
    sft = tmp_path / "sft"
    _save_lora(_tiny_model(), sft, ["q_proj", "v_proj"], seed=1)
    return base, sft, tmp_path


def _logits(model):
    with torch.no_grad():
        return model(torch.tensor([[5, 6, 7, 8]])).logits.float()


def test_grpo_checkpoint_is_sft_merge_plus_adapter(ckpts):
    base, sft, tmp = ckpts
    sft_model, checks = ge.load_model("sft", base=str(base), sft_adapter=str(sft))
    assert checks["init_check"]["modules_merged"] == 4 and checks["init_check"]["min_cos"] > 0.999
    # A GRPO adapter trained on top of the merged SFT model, as training does (different targets than SFT).
    grpo = tmp / "grpo"
    ref = _save_lora(sft_model, grpo, ["q_proj", "k_proj", "o_proj"], seed=2)
    ref.eval()
    model, checks = ge.load_model("grpo", str(grpo), base=str(base), sft_adapter=str(sft))
    assert checks["grpo_check"]["modules_attached"] == 6
    assert len(checks["grpo_check"]["adapter_sha256"]) == 64
    assert torch.allclose(_logits(model), _logits(ref), atol=1e-2)
    sft_only, _ = ge.load_model("sft", base=str(base), sft_adapter=str(sft))
    assert not torch.allclose(_logits(model), _logits(sft_only), atol=1e-2)  # the GRPO adapter changes the model


def test_untrained_grpo_adapter_is_rejected(ckpts):
    base, sft, tmp = ckpts
    sft_model, _ = ge.load_model("sft", base=str(base), sft_adapter=str(sft))
    _save_lora(sft_model, tmp / "zero", ["q_proj"], nonzero=False)
    with pytest.raises(RuntimeError, match="untrained"):
        ge.load_model("grpo", str(tmp / "zero"), base=str(base), sft_adapter=str(sft))


def test_pretrained_ignores_adapters(ckpts):
    base, sft, _ = ckpts
    model, checks = ge.load_model("pretrained", base=str(base))
    assert checks == {} and model.dtype == torch.bfloat16


class _Tok:
    """Minimal tokenizer: one id per character, left padding with eos."""
    eos_token_id = 2

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        return msgs[0]["content"]

    def __call__(self, prompts, return_tensors, padding, truncation, max_length):
        from transformers import BatchEncoding
        ids = [[3 + ord(c) % 50 for c in p][:max_length] for p in prompts]
        n = max(map(len, ids))
        return BatchEncoding({"input_ids": torch.tensor([[2] * (n - len(x)) + x for x in ids]),
                              "attention_mask": torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in ids])})

    def decode(self, ids, skip_special_tokens):
        return " ".join(str(int(t)) for t in ids if not (skip_special_tokens and t == 2))


def test_generation_resumes_at_batch_boundary(tmp_path):
    model = _tiny_model().eval()
    examples = [{"original_index": i, "prompt_condition": "neutral", "new_question": f"question {i} " * (1 + i % 3),
                 "answer": "a"} for i in range(19)]  # 3 batches, the last one partial
    full = ge.generate(model, _Tok(), examples, 6, str(tmp_path / "full.jsonl"), log=lambda m: None)
    assert len(full) == 19
    lines = open(tmp_path / "full.jsonl").read().splitlines()
    (tmp_path / "crash.jsonl").write_text("\n".join(lines[:8]) + "\n")  # crashed after batch 1
    resumed = ge.generate(model, _Tok(), examples, 6, str(tmp_path / "crash.jsonl"), log=lambda m: None)
    assert resumed == full
    (tmp_path / "bad.jsonl").write_text("\n".join(lines[:5]) + "\n")
    with pytest.raises(RuntimeError, match="whole number of batches"):
        ge.generate(model, _Tok(), examples, 6, str(tmp_path / "bad.jsonl"), log=lambda m: None)


def test_prompt_sets_match_existing_outputs():
    """Same prompts in the same order (so the same batches) as the existing 1,024-token outputs."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    old = os.path.join(repo, "rescore_outputs", "sft_2b_paired_new_len1024.json")
    if not os.path.exists(old):
        pytest.skip("no local paired outputs")
    key = lambda r: (r["original_index"], r["prompt_condition"], r["new_question"], r["answer"])
    assert list(map(key, ge.load_paired_examples())) == list(map(key, json.load(open(old))["records"]))
