"""A single greedy sequence per item supplies all four budgets without batch drift."""

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import transformers
from peft import PeftModel
from train import base, items
from transformers import AutoModelForCausalLM, AutoTokenizer


def run(tag, data, B):
    out = Path(tag + "-b" + str(B))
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
        src = {"sft": "technojules/qwen3.5-2b-sft-medquad", "s73": "/root/dec25/sft73"}[
            tag
        ]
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
    shard = int(os.getenv("SHARD", "0"))
    shards = int(os.getenv("SHARDS", "1"))
    if shard == 0:
        mp.write_text(json.dumps(meta))
    else:
        (out / f"meta{shard}.json").write_text(json.dumps(meta))
    for i in range(0, len(data), B):
        if (i // B) % shards != shard:
            continue
        p = out / f"{i:04}.json"
        if p.exists():
            continue
        t = time.time()
        a = data[i : i + B]
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": r["new_question"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for r in a
        ]
        x = tok(
            prompts, padding=True, truncation=True, max_length=1024, return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            y = m.generate(
                **x,
                max_new_tokens=2048,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                use_cache=True,
            )
        rows = []
        for r, seq in zip(a, y[:, x.input_ids.size(1) :].tolist(), strict=True):
            end = next((k for k, v in enumerate(seq) if v in stops), None)
            ids = seq[:end]
            assert ids and (end is not None or len(ids) == 2048)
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
            tag,
            i,
            len(rows),
            round(time.time() - t, 1),
            sum(len(r["ids"]) for r in rows),
            round(torch.cuda.max_memory_allocated() / 1e9, 2),
            flush=True,
        )
    print("DONE", tag, flush=True)


if __name__ == "__main__":
    data = items("eval")
    for tag in sys.argv[2:]:
        run(tag, data, int(sys.argv[1]))
        gc.collect()
        torch.cuda.empty_cache()
