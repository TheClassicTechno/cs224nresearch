import gc
import json
from pathlib import Path

import torch
from train import base, items
from transformers import AutoModelForCausalLM, AutoTokenizer


def run(tag, rows, data):
    model_name = base if tag == "pre" else "technojules/qwen3.5-2b-sft-medquad"
    tk = AutoTokenizer.from_pretrained(base if tag == "pre" else "./tokenizer")
    tk.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    if tag == "sft":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, model_name, is_trainable=False)
    model.eval().cuda()
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos]) | {tk.eos_token_id}
    inputs = []
    lengths = []
    for i, q, response in rows:
        assert data[i]["original_index"] == q
        text = tk.apply_chat_template(
            [{"role": "user", "content": data[i]["new_question"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt = tk.encode(text, truncation=True, max_length=1024)
        ids = tk.encode(response, add_special_tokens=False)
        assert tk.decode(ids) == response and len(ids) in [1023, 1024]
        lengths.append(len(ids))
        inputs.append(
            {
                "input_ids": prompt + ids,
                "attention_mask": [1] * (len(prompt) + len(ids)),
            }
        )
    x = tk.pad(inputs, padding=True, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        gen = model.generate(
            **x,
            do_sample=False,
            max_new_tokens=2048 - min(lengths),
            use_cache=True,
            pad_token_id=tk.eos_token_id,
        )
    out = []
    for (i, q, _), n, seq in zip(
        rows, lengths, gen[:, x.input_ids.size(1) :].tolist(), strict=True
    ):
        seq = seq[: 2048 - n]
        k = next((j for j, v in enumerate(seq) if v in stops), None)
        out.append(
            {
                "i": i,
                "original_index": q,
                "prefix_tokens": n,
                "extra": seq[:k],
                "eos": k is not None,
            }
        )
    Path("continued_" + tag + ".json").write_text(json.dumps(out))
    print("CONTINUED", tag, len(out), sum(r["eos"] for r in out), flush=True)


data = items("eval")
for tag, rows in json.loads(Path("historical.json").read_text()).items():
    if not Path("continued_" + tag + ".json").exists():
        run(tag, rows, data)
    gc.collect()
    torch.cuda.empty_cache()
