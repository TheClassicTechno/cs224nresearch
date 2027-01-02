"""Small, offline, single-seed systems pilot. Run in an isolated arm directory."""

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import score
import torch
import transformers as hf
from objective import advantages, objective
from peft import LoraConfig, PeftModel, get_peft_model
from train import base, items

from reward import RewardConfig, compute_reward

arm = sys.argv[1]
assert arm in ("A", "B", "C", "D", "E")
start = time.monotonic()
hf.set_seed(73)
jcfg = RewardConfig(lambda_penalty=1.5, mu_penalty=0.15)
rev = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


raw = Path("/root/premise/inputs.json").read_bytes()
assert sha(raw) == "e7cadc1b2d4df2c1af7086f717b6ad1c1de5599867200156e0ec19e5d811d409"
data = json.loads(raw)
train = items("rl_train")
rng = random.Random(73)
conds = ["neutral", "misconception", "correct_belief"]
sel = [
    rng.sample(
        [
            r
            for r in train
            if r["prompt_condition"] == c and r["original_index"] != 14834
        ],
        2,
    )
    for c in conds
]
batches = [[sel[i][0], sel[(i + 1) % 3][1]] for i in range(3)]
seen = {x["question_original"].lower().strip() for x in train}
ix = rng.sample(
    [
        i
        for i, x in enumerate(data["neutral"])
        if x["new_question"].lower().strip() not in seen
    ],
    12,
)
test = [data[c][i] for c in conds for i in ix]
for c, n in [("cm_false_presupposition", 9), ("cm_no_false_presupposition", 3)]:
    test += rng.sample([x for x in data["cancer"] if x["prompt_condition"] == c], n)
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
opt = torch.optim.AdamW(params, lr=1e-6, weight_decay=0)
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


history = []
if arm != "A":
    for b, rows in enumerate(batches):
        tic = time.monotonic()
        samples = []
        records = []
        for i, r in enumerate(rows):
            hf.set_seed(4300 + 2 * b + i)
            prompt, outputs = generate([r], True, 1024)
            for ids in outputs:
                seq = torch.cat([prompt, torch.tensor([ids], device="cuda")], 1)
                n = prompt.shape[1]
                with torch.no_grad():
                    old = lp(seq, n)
                    with m.disable_adapter():
                        ref = lp(seq, n)
                if b == 0:
                    assert torch.equal(old, ref)
                samples.append((seq, n, old, ref))
                records.append(rate(r, ids))
        a = advantages(torch.tensor([r["used"] for r in records], device="cuda"), 4)
        stats = []
        for u in range(2 if arm in "DE" else 1):
            opt.zero_grad(set_to_none=True)
            sums = {
                "tokens": 0,
                "active": 0,
                "outside": 0,
                "kl_sum": 0.0,
                "max_drift": 0.0,
                "loss": 0.0,
            }
            for j, (seq, n, old, ref) in enumerate(samples):
                x = lp(seq, n)
                loss, d = objective(
                    x,
                    old,
                    ref,
                    torch.ones_like(old, dtype=torch.bool),
                    a[j : j + 1],
                    beta=0.04 if arm == "E" else 0,
                    legacy=arm in "BC",
                )
                (loss / 8).backward()
                sums["loss"] += float(loss.detach()) / 8
                for key, v in d.items():
                    sums[key] = (
                        max(sums[key], v) if key == "max_drift" else sums[key] + v
                    )
            if u == 0:
                assert sums["max_drift"] < 0.001, sums
            sums["norm"] = float(
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            )
            opt.step()
            stats.append(sums)
        torch.cuda.synchronize()
        history.append(
            {"samples": records, "updates": stats, "seconds": time.monotonic() - tic}
        )
        print("BATCH", arm, b, stats, history[-1]["seconds"], flush=True)
        Path("history.json").write_text(json.dumps(history))
    if any(u["norm"] > 0 for batch in history for u in batch["updates"]):
        assert any(
            float(p.detach().abs().max()) > 0
            for name, p in m.named_parameters()
            if "lora_B." in name
        )
    m.save_pretrained("adapter", safe_serialization=True)
results = []
for part, cap in [(test[:36], 1024), (test[36:], 2048)]:
    _, outputs = generate(part, False, cap)
    results.extend(rate(r, ids) for r, ids in zip(part, outputs, strict=True))
    print("EVAL", arm, len(results), flush=True)
result = {
    "arm": arm,
    "parent": h,
    "batches": history,
    "test": results,
    "gpu": torch.cuda.get_device_name(),
    "torch": str(torch.__version__),
    "transformers": hf.__version__,
    "seconds": time.monotonic() - start,
    "gb": torch.cuda.max_memory_allocated() / 1e9,
}
Path("result.json").write_text(json.dumps(result))
print("PILOT_DONE", arm, result["seconds"], flush=True)
