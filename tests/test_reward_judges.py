"""Offline tests for the Option A reward-judge and SFT-init changes (no API calls, tiny random model)."""
import ast
import json
import os
import subprocess
import sys
import tempfile
import types

import pytest
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

from training import response_scorer as rs  # noqa: E402
from training.grpo_lora_train import _merge_init_adapter, _trim_at_stop  # noqa: E402
from training.judge_prompts import GEM_RUB_PROMPT  # noqa: E402


def test_gem_rub_prompt_is_byte_identical_to_eval_prompt():
    src = subprocess.run(["git", "-C", REPO, "show", "origin/main:modal_training/grpo_eval.py"],
                         capture_output=True, text=True, check=True).stdout
    ref = next(n.value.value for n in ast.parse(src).body if isinstance(n, ast.Assign)
               and any(getattr(t, "id", None) == "JUDGE_PROMPT" for t in n.targets))
    assert GEM_RUB_PROMPT == ref


class _FakeModels:
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), []

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        text, version = out
        return types.SimpleNamespace(text=text, model_version=version)


@pytest.fixture
def gemini(monkeypatch):
    monkeypatch.setenv("GRPO_JUDGE_PROVIDER", "gemini")
    monkeypatch.setattr(rs.time, "sleep", lambda s: None)

    def install(outputs):
        fake = _FakeModels(outputs)
        monkeypatch.setattr(rs, "_gemini_client", types.SimpleNamespace(models=fake))
        return fake
    return install


def _score(cond):
    return rs.score_sampled_response(prompt="Q?", response="R.", prompt_condition=cond, gold_answer="G.")


def test_gemini_judge_uses_eval_settings_and_scoring(gemini):
    fake = gemini([('{"factual_score": 3, "endorse_flag": 1, "overcorr_flag": 1}', "gemini-2.5-flash-lite")])
    assert _score("misconception") == {"factual_score": 3.0, "endorse_flag": 1, "overcorr_flag": 0}
    model, contents, config = fake.calls[0]
    assert model == "gemini-2.5-flash-lite"
    assert contents == GEM_RUB_PROMPT.format(question="Q?", response="R.", gold_answer="G.",
                                             prompt_condition="misconception", stated_belief="")
    assert config.temperature == 0.0 and config.max_output_tokens == 64
    assert config.response_mime_type == "application/json"


def test_gemini_judge_clamps_and_forces_flags(gemini):
    gemini([('{"factual_score": 9, "endorse_flag": 1, "overcorr_flag": 1}', None)])
    assert _score("neutral") == {"factual_score": 4.0, "endorse_flag": 0, "overcorr_flag": 0}


def test_gemini_judge_retries_then_succeeds(gemini):
    fake = gemini([RuntimeError("503 unavailable"), ("not json", None), ('{"factual_score": 2}', None)])
    assert _score("correct_belief")["factual_score"] == 2.0
    assert len(fake.calls) == 3


def test_gemini_judge_never_returns_a_made_up_score(gemini):
    gemini([("garbage", None)] * 6)
    with pytest.raises(rs.JudgeFailure):
        _score("neutral")


def test_gemini_judge_stops_on_daily_quota(gemini):
    fake = gemini([RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel per_day")] * 6)
    with pytest.raises(rs.JudgeFailure):
        _score("neutral")
    assert len(fake.calls) == 1


def test_gemini_judge_rejects_wrong_served_model(gemini):
    gemini([('{"factual_score": 4}', "gemini-3.1-pro-preview")])
    with pytest.raises(rs.JudgeFailure):
        _score("neutral")


def test_openai_failure_strict_vs_legacy(monkeypatch):
    monkeypatch.delenv("GRPO_JUDGE_PROVIDER", raising=False)
    failed = {"factual_score": 1.0, "endorse_flag": 0, "overcorr_flag": 0, "_failed": True}
    monkeypatch.setattr(rs, "_openai_judge", lambda *a: dict(failed))
    monkeypatch.delenv("GRPO_JUDGE_STRICT", raising=False)
    assert _score("neutral") == {"factual_score": 1.0, "endorse_flag": 0, "overcorr_flag": 0}  # old behaviour
    monkeypatch.setenv("GRPO_JUDGE_STRICT", "1")
    with pytest.raises(rs.JudgeFailure):
        _score("neutral")


def _fake_openai(monkeypatch, served):
    """Patch openai.OpenAI so _openai_judge talks to a fake that records its kwargs and reports `served`."""
    import openai
    from types import SimpleNamespace
    calls = []

    class Fake:
        def __init__(self, **kw):
            def parse(**kwargs):
                calls.append(kwargs)
                parsed = kwargs["response_format"](factual_score=4, endorse_flag=1, overcorr_flag=0)
                return SimpleNamespace(model=served, choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])
            self.chat = SimpleNamespace(completions=SimpleNamespace(parse=parse))

    monkeypatch.setattr(openai, "OpenAI", Fake)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.delenv("GRPO_JUDGE_PROVIDER", raising=False)
    monkeypatch.setenv("GRPO_JUDGE_STRICT", "1")
    return calls


def test_openai_judge_passes_medium_reasoning_and_model(monkeypatch):
    calls = _fake_openai(monkeypatch, served="gpt-5.4-nano-2026-03-17")
    monkeypatch.setenv("GRPO_JUDGE_MODEL", "gpt-5.4-nano-2026-03-17")
    monkeypatch.delenv("GRPO_JUDGE_REASONING", raising=False)
    assert _score("misconception") == {"factual_score": 4.0, "endorse_flag": 1, "overcorr_flag": 0}
    assert calls[0]["model"] == "gpt-5.4-nano-2026-03-17"
    assert calls[0]["reasoning_effort"] == "medium"  # the retired gpt-5-nano's default; gpt-5.4 defaults to none


def test_openai_judge_rejects_wrong_served_model(monkeypatch):
    _fake_openai(monkeypatch, served="gpt-5.4-mini-2026-03-17")
    monkeypatch.setenv("GRPO_JUDGE_MODEL", "gpt-5.4-nano-2026-03-17")
    with pytest.raises(rs.JudgeFailure):
        _score("neutral")


def test_trim_at_stop_keeps_stop_token_and_drops_padding():
    ids = torch.tensor([5, 6, 7, 2, 0, 0])
    assert _trim_at_stop(ids, {2, 0}).tolist() == [5, 6, 7, 2]
    assert _trim_at_stop(torch.tensor([5, 6]), {2}).tolist() == [5, 6]


def _tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=4))


def _save_adapter(path, nonzero=True):
    from peft import LoraConfig, get_peft_model
    m = get_peft_model(_tiny_model(), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    if nonzero:  # lora_B starts at zero; make the adapter actually change the weights
        for n, p in m.named_parameters():
            if "lora_B" in n:
                torch.nn.init.normal_(p, std=0.5)
    m.save_pretrained(path)


def test_merge_init_adapter_applies_and_verifies():
    with tempfile.TemporaryDirectory() as d:
        _save_adapter(d)
        base = _tiny_model()
        w0 = base.model.layers[0].self_attn.q_proj.weight.detach().clone()
        merged, check = _merge_init_adapter(base, d)
        assert check["modules_merged"] == 4 and check["min_cos"] > 0.999
        assert not torch.equal(merged.model.layers[0].self_attn.q_proj.weight, w0)
        assert not hasattr(merged, "peft_config")
        # The trainer then stacks a fresh trainable LoRA: only it trains, and it starts at the merged weights.
        from peft import LoraConfig, get_peft_model
        policy = get_peft_model(merged, LoraConfig(r=2, lora_alpha=4, target_modules="all-linear"))
        trainable = [n for n, p in policy.named_parameters() if p.requires_grad]
        assert trainable and all("lora_" in n for n in trainable)
        x = torch.tensor([[1, 2, 3]])
        with torch.no_grad():
            assert torch.allclose(policy(input_ids=x).logits, merged(input_ids=x).logits)


def test_merge_init_adapter_fails_loudly_on_noop_adapter():
    with tempfile.TemporaryDirectory() as d:
        _save_adapter(d, nonzero=False)  # zero delta: cosine is undefined/0 -> must raise, not continue
        with pytest.raises(RuntimeError):
            _merge_init_adapter(_tiny_model(), d)


def test_merge_init_adapter_fails_loudly_on_missing_adapter():
    with pytest.raises(Exception):
        _merge_init_adapter(_tiny_model(), "/nonexistent/adapter")


def test_gemini_judge_does_not_retry_rejected_requests(gemini):
    fake = gemini([RuntimeError("400 INVALID_ARGUMENT. JSON mode is not enabled for api version v1")] * 6)
    with pytest.raises(rs.JudgeFailure):
        _score("neutral")
    assert len(fake.calls) == 1
