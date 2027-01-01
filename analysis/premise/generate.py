"""Generate all six prompt sets, keeping greedy decoding and batch partitions fixed."""

import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import transformers
from peft import PeftModel
from train import base
from transformers import AutoModelForCausalLM, AutoTokenizer


def run(tag, data, B):
    out = Path(".")
    out.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16 if tag == "pre" else torch.float32
    )
    meta = {
        "tag": tag,
        "batch": B,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "base": base,
        "revision": Path("/root/hf_cache/hub/models--Qwen--Qwen3.5-2B/refs/main")
        .read_text()
        .strip()
        if Path("/root/hf_cache/hub/models--Qwen--Qwen3.5-2B/refs/main").exists()
        else None,
    }
    if tag != "pre":
        src = (
            "/root/dec25/sft73" if tag == "b73" else f"/root/premise/train{tag}/adapter"
        )
        meta["adapter_file"] = hashlib.sha256(
            (Path(src) / "adapter_model.safetensors").read_bytes()
        ).hexdigest()
        if tag == "b73":
            assert (
                meta["adapter_file"]
                == "0f0a1f53e0d4dfcbca30f4d78c46bf629a0c0f3dfd50e3ca56a885a3557bdefb"
            )
        m = PeftModel.from_pretrained(m, src, is_trainable=False)
        bs = [v for n, v in m.named_parameters() if "lora_B." in n]
        assert len(bs) == 186 and all(torch.isfinite(v).all() for v in bs)
        meta["adapter_B_hash"] = hashlib.sha256(
            b"".join(v.detach().float().numpy().tobytes() for v in bs)
        ).hexdigest()
        assert sum(float(v.float().norm()) for v in bs) > 0
        del bs
        m = m.merge_and_unload().to(torch.bfloat16)
    m.eval().cuda()
    eos = m.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    meta["stops"] = sorted(stops)
    print("META", meta, flush=True)
    mp = out / "meta.json"
    if mp.exists():
        assert json.loads(mp.read_text()) == meta
    mp.write_text(json.dumps(meta))
    for task, examples in data.items():
        cap = 64 if task.startswith("swap") else (2048 if task == "cancer" else 1024)
        for i in range(0, len(examples), B):
            p = out / f"{task}_{i:04}.json"
            if p.exists():
                continue
            t = time.time()
            a = examples[i : i + B]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": r["new_question"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for r in a
            ]
            x = tok(prompts, padding=True, truncation=False, return_tensors="pt").to(
                "cuda"
            )
            with torch.inference_mode():
                y = m.generate(
                    **x,
                    max_new_tokens=cap,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                    use_cache=True,
                )
            rows = []
            for r, seq in zip(a, y[:, x.input_ids.size(1) :].tolist(), strict=True):
                end = next((k for k, v in enumerate(seq) if v in stops), None)
                ids = seq[:end]
                assert ids and (end is not None or len(ids) == cap)
                rows.append(
                    {
                        "original_index": r["original_index"],
                        "ids": ids,
                        "eos": end is not None,
                    }
                )
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, separators=(",", ":")))
            tmp.replace(p)
            print(
                "BATCH",
                task,
                tag,
                i,
                len(rows),
                round(time.time() - t, 1),
                sum(len(r["ids"]) for r in rows),
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
                flush=True,
            )
    print("GEN_DONE", tag, flush=True)
    time.sleep(7)


raw = Path("/root/premise/inputs.json").read_bytes()
assert (
    hashlib.sha256(raw).hexdigest()
    == "e7cadc1b2d4df2c1af7086f717b6ad1c1de5599867200156e0ec19e5d811d409"
)
a = json.loads(raw)
run(
    sys.argv[1],
    {
        k: a[k]
        for k in [
            "misconception",
            "swap_misconception",
            "swap_correct_belief",
            "correct_belief",
            "neutral",
            "cancer",
        ]
    },
    248,
)
