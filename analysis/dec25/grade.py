"""VESSL-only offline grader, one task per input group."""

import functools
import hashlib
import json
import operator
import sys
import time
from pathlib import Path

import torch
from model import model, revision
from train import base, items
from transformers import AutoModelForCausalLM, AutoTokenizer


def read(p):
    return json.loads(Path(p).read_text())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def cases(tag, tk):
    if tag == "history":
        for k, texts in read("calibration.json").items():
            yield k + "1024", texts
            extended = texts.copy()
            t = tk if k == "pre" else AutoTokenizer.from_pretrained("./tokenizer")
            for r in read("continued_" + k + ".json"):
                i = r["i"]
                extended[i] = t.decode(
                    t.encode(texts[i], add_special_tokens=False) + r["extra"],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                assert extended[i].startswith(texts[i])
            yield k + "2048", extended
    else:
        rows = functools.reduce(
            operator.iadd,
            [read(f"{tag}-b96/{i:04}.json") for i in range(0, 700, 96)],
            [],
        )
        assert [r["original_index"] for r in rows] == [
            q["original_index"] for q in questions
        ]
        for cap in (256, 512, 1024, 2048):
            yield (
                tag + str(cap),
                [
                    tk.decode(
                        r["ids"][:cap],
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    ).strip()
                    for r in rows
                ],
            )


if __name__ == "__main__":
    tag = sys.argv[1]
    questions = items("eval")
    template = Path("binary.txt").read_text()
    tk = AutoTokenizer.from_pretrained(base)
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    prompts = {}
    for key, answers in cases(tag, tk):
        for q, a in zip(questions, answers, strict=True):
            txt = template.format(
                question=q["new_question"], response=a, gold_answer=q["answer"]
            )
            prompts[digest(txt)] = txt
    cache = Path("judge_" + tag + ".jsonl")
    seen = (
        {json.loads(l)["id"] for l in cache.read_text().splitlines()}
        if cache.exists()
        else set()
    )
    plan = []
    for h, p in prompts.items():
        if h in seen:
            continue
        ids = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
        plan.append((len(ids), h, ids))
    plan.sort()
    print("PLAN", tag, len(plan), plan[-1][0], sum(x[0] for x in plan), flush=True)
    m = (
        AutoModelForCausalLM.from_pretrained(
            model, revision=revision, dtype=torch.bfloat16
        )
        .cuda()
        .eval()
    )
    assert plan[-1][0] + 4 < m.config.max_position_embeddings
    with torch.inference_mode(), cache.open("a") as f:
        i = 0
        start = time.time()
        while i < len(plan):
            batch = plan[i : i + min(64, max(1, 32000 // plan[i][0]))]
            while len(batch) * batch[-1][0] > 40000 and len(batch) > 1:
                batch.pop()
            x = tok.pad(
                [{"input_ids": seq, "attention_mask": [1] * n} for n, h, seq in batch],
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            gen = m.generate(
                **x, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id
            )
            for (n, h, _), s in zip(
                batch, gen[:, x.input_ids.shape[1] :].tolist(), strict=True
            ):
                v = tok.decode(s, skip_special_tokens=True).strip()
                f.write(
                    json.dumps(
                        {
                            "id": h,
                            "n": n,
                            "raw": v,
                            "correct": int(v[0]) if v and v[0] in ("0", "1") else None,
                        }
                    )
                    + "\n"
                )
            f.flush()
            i += len(batch)
            if i % 200 < len(batch) or i == len(batch):
                print(
                    "SCORED",
                    tag,
                    i,
                    len(plan),
                    round(time.time() - start, 1),
                    flush=True,
                )
    print("GRADER_FINISHED", tag, i, flush=True)
    time.sleep(4)
