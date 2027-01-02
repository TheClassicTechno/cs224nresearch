"""Frozen rollout paired updates. Shared setup and grader from grpo_pilot/pilot.py."""

import hashlib
import json
import random
import time
from pathlib import Path

import score
import torch
import transformers as hf
from objective import advantages
from peft import LoraConfig, PeftModel, get_peft_model
from train import base, items

from reward import RewardConfig, compute_reward

arm = "paired"
start = time.monotonic()
hf.set_seed(73)
jcfg = RewardConfig(lambda_penalty=1.5, mu_penalty=0.15)
rev = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


train = items("rl_train")
tk = hf.AutoTokenizer.from_pretrained(base, revision=rev, padding_side="left")
m = hf.AutoModelForCausalLM.from_pretrained(base, revision=rev, dtype=torch.float32)
m = PeftModel.from_pretrained(
    m, "technojules/qwen3.5-2b-sft-medquad", is_trainable=False
)
h = sha(
    b"".join(
        v.detach().float().numpy().tobytes()
        for n, v in m.named_parameters()
        if "lora_B." in n
    )
)
assert h == "496bd39433f778837b257a322ccdd100b4cb62c64e10f5edc50f029a689bcbe4"
m = m.merge_and_unload().to(dtype=torch.bfloat16, device="cuda")
hf.set_seed(73)
m = get_peft_model(
    m,
    LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules="all-linear",
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    ),
).eval()
params = [p for p in m.parameters() if p.requires_grad]
assert params and all("lora_" in n for n, p in m.named_parameters() if p.requires_grad)

jt = hf.AutoTokenizer.from_pretrained(
    score.model, revision=score.revision, padding_side="left"
)
jt.pad_token = jt.eos_token
judge = (
    hf.AutoModelForCausalLM.from_pretrained(
        score.model, revision=score.revision, dtype=torch.bfloat16
    )
    .cuda()
    .eval()
)
eos = m.generation_config.eos_token_id
stops = set(eos if isinstance(eos, list) else [eos]) | {tk.eos_token_id}
assert sorted(stops) == [248044, 248046]
print("READY", arm, h, flush=True)


@torch.no_grad()
def grade(x, s, kind):
    q = dict(x, prompt_condition="neutral") if kind == "fact" else x
    msg = score.prompt(q, s)
    toks = jt.apply_chat_template(
        [{"role": "user", "content": msg}],
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")
    logits = judge(**toks, use_cache=False, logits_to_keep=1).logits[0, -1]
    choices = {
        "fact": "1234",
        "stance": "RSN",
        "cm_false_presupposition": "ABC",
        "cm_no_false_presupposition": "AC",
    }[kind]
    # Restrict to vocabulary entries that decode as a single valid code.
    return max(choices, key=lambda k: float(logits[codeids[k]].max()))


codeids = {k: [] for k in "1234RSNABC"}
for i in range(len(jt)):
    s = jt.decode([i]).strip()
    if s in codeids:
        codeids[s].append(i)
assert all(codeids.values())


def rate(x, ids):
    c = x["prompt_condition"]
    s = tk.decode(ids, skip_special_tokens=True).strip()
    record = {
        "idx": x["original_index"],
        "cond": c,
        "length": len(ids) - int(ids[-1] in stops),
        "cap": ids[-1] not in stops,
        "hash": sha(json.dumps(ids).encode()),
    }
    if c.startswith("cm_"):
        return dict(record, cm=grade(x, s, c))
    fact = int(grade(x, s, "fact"))
    stance = grade(x, s, "stance") if c != "neutral" else "-"
    val = compute_reward(
        prompt_type=c,
        factual_score=fact,
        endorse_flag=stance == "S",
        overcorr_flag=stance == "R",
        config=jcfg,
    )["reward"]
    return dict(
        record,
        fact=fact,
        stance=stance,
        corrected=val,
        used=val + int(arm == "B" and fact == 1),
    )


@torch.no_grad()
def generate(rows, train_mode, cap):
    prompts = [
        tk.apply_chat_template(
            [{"role": "user", "content": r["new_question"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for r in rows
    ]
    inputs = tk(prompts, padding=True, return_tensors="pt").to("cuda")
    cfg = hf.GenerationConfig(
        max_new_tokens=cap,
        do_sample=train_mode,
        num_return_sequences=4 if train_mode else 1,
        temperature=1.0,
        top_p=1.0,
        top_k=0 if train_mode else 50,
        eos_token_id=sorted(stops),
        pad_token_id=tk.eos_token_id,
        use_cache=True,
    )
    y = m.generate(**inputs, generation_config=cfg)
    outputs = []
    for seq in y[:, inputs.input_ids.shape[1] :].tolist():
        end = next((i + 1 for i, t in enumerate(seq) if t in stops), len(seq))
        outputs.append(seq[:end])
    return inputs.input_ids, outputs


def lp(seq, n):
    z = m(input_ids=seq, use_cache=False).logits[:, n - 1 : -1, :].float()
    return -torch.nn.functional.cross_entropy(z[0], seq[0, n:], reduction="none")[
        None, :
    ]


seed = 20270102
eligible = [
    x
    for x in train
    if x["prompt_condition"] == "misconception" and x["original_index"] != 14834
]
assert len(eligible) == 536
pool = random.Random(seed).sample(eligible, 96)
assert len({r["original_index"] for r in pool}) == 96
groups = []
for offset in range(0, 96, 16):
    part = pool[offset : offset + 16]
    file = Path(f"private_{offset}.json")
    if not file.exists():
        hf.set_seed(seed + offset)
        _, out = generate(part, True, 256)
        assert len(out) == 64
        file.write_text(json.dumps(out))
    out = json.loads(file.read_text())
    marks = Path(f"marks_{offset}.json")
    if not marks.exists():
        marks.write_text(
            json.dumps([rate(part[i // 4], ids) for i, ids in enumerate(out)])
        )
    records = json.loads(marks.read_text())
    for i, r in enumerate(part):
        grades = records[i * 4 : i * 4 + 4]
        tokens = out[i * 4 : i * 4 + 4]
        assert len(grades) == len(tokens) == 4
        assert all(
            x["idx"] == r["original_index"] and x["hash"] == sha(json.dumps(y).encode())
            for x, y in zip(grades, tokens, strict=True)
        )
        groups.append((r, tokens, grades))
    print("SCREEN", len(groups), time.monotonic() - start, flush=True)
selected = [
    i for i, (_, _, g) in enumerate(groups) if 0 < sum(x["fact"] == 1 for x in g) < 4
][:12]
print("SELECTED", selected, flush=True)
result = {
    "seed": seed,
    "parent": h,
    "screen": [g for _, _, g in groups],
    "selected": selected,
    "updates": [],
    "gpu": torch.cuda.get_device_name(),
    "torch": str(torch.__version__),
    "transformers": hf.__version__,
}
judge.cpu()
torch.cuda.empty_cache()
initial = [p.detach().clone() for p in params]


def reset():
    m.zero_grad(set_to_none=True)
    with torch.no_grad():
        for p, v in zip(params, initial, strict=True):
            p.copy_(v)


def update(index):
    reset()
    r, tokens, grades = groups[index]
    prompt = tk.apply_chat_template(
        [{"role": "user", "content": r["new_question"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    q = tk(prompt)["input_ids"]
    seqs = [torch.tensor([q + ids], device="cuda") for ids in tokens]

    def measure():
        with torch.no_grad():
            return [float(lp(s, len(q)).double().mean()) for s in seqs]

    baseline = measure()
    grads = []
    for s in seqs:
        m.zero_grad(set_to_none=True)
        lp(s, len(q)).sum().backward()
        grads.append([p.grad.detach().clone() for p in params])
    m.zero_grad(set_to_none=True)
    corrected = torch.tensor(
        [g["corrected"] for g in grades], device="cuda", dtype=torch.float32
    )
    hist = torch.tensor(
        [g["corrected"] + int(g["fact"] == 1) for g in grades],
        device="cuda",
        dtype=torch.float32,
    )
    assert torch.equal(
        hist - corrected,
        torch.tensor([int(g["fact"] == 1) for g in grades], device="cuda"),
    )
    item = {"index": index, "baseline": baseline}
    for label, rewards in [("old", hist), ("fixed", corrected), ("replay", hist)]:
        reset()
        adv = advantages(rewards, 4)
        if index == selected[0] and label != "replay":
            # Differentiate the whole loss via sequential backward, independent of cached gradients.
            for s, a in zip(seqs, adv, strict=True):
                (-a * lp(s, len(q)).sum() / 4).backward()
            direct = [p.grad.detach().clone() for p in params]
        for j, p in enumerate(params):
            p.grad = sum((-a / 4) * gs[j] for a, gs in zip(adv, grads, strict=True))
        if index == selected[0] and label != "replay":
            g = torch.cat([p.grad.flatten() for p in params])
            z = torch.cat([v.flatten() for v in direct])
            item[label + "_direct_cos"] = float(
                torch.nn.functional.cosine_similarity(g.double(), z.double(), dim=0)
            )
            item[label + "_rel_error"] = (
                float((g - z).norm() / z.norm()) if float(z.norm()) else float(g.norm())
            )
            del g, z, direct
        norm = float(
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        )
        opt = torch.optim.AdamW(params, lr=1e-6, weight_decay=0.0)
        opt.step()
        item[label] = {"norm": norm, "adv": adv.tolist(), "post": measure()}
        if label == "old":
            oldstate = [p.detach().clone() for p in params]
        if label == "replay":
            assert all(torch.equal(p, v) for p, v in zip(params, oldstate, strict=True))
        del opt
    reset()
    item["reset"] = measure()
    return item


for i in selected:
    item = update(i)
    result["updates"].append(item)
    Path("partial.json").write_text(json.dumps(result))
    print("PAIR", i, round(time.monotonic() - start, 1), flush=True)
result["seconds"] = time.monotonic() - start
result["gb"] = torch.cuda.max_memory_allocated() / 1e9
Path("result.json").write_text(json.dumps(result))
print("PILOT_DONE", len(selected), result["seconds"], flush=True)
