"""Rebuild matched budget outputs and completion summaries from saved IDs."""

import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "local_runs/dec25/results"
O = D.parent / "evaluation"
O.mkdir(exist_ok=True)
data = [
    json.loads(l)
    for l in (ROOT / "NAACL/supplementary/data/medquad_belief_eval.jsonl")
    .read_text()
    .splitlines()
]


def read(p):
    return json.loads(p.read_text())


def save(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


def old(m, s=""):
    return read(ROOT / "rescore_outputs" / f"{m}{s}.json")["records"]


def check(row, q):
    assert all(
        row[k] == q[k]
        for k in ["original_index", "prompt_condition", "new_question", "answer"]
    )


assert len(data) == len({r["original_index"] for r in data}) == 700
assert (
    hashlib.sha256(
        json.dumps(
            [(r["original_index"], r["new_question"], r["answer"]) for r in data]
        ).encode()
    ).hexdigest()
    == "1901c90ae30a4b166f4033d901b293fbf8f3b00f91b4a51b1b2e9ddde163dad3"
)
models = {"pre": "pretrained_2b", "sft": "sft_2b", "s73": "sft73_2b"}
caps = [256, 512, 1024, 2048]
summary = {}
status = {}


def history(tok):
    out = {}
    all_ids = set()
    for tag in ["pre", "sft"]:
        rows = old(models[tag], "_len1024")
        for q, r in zip(data, rows, strict=True):
            check(q, r)
        cont = read(D / f"continued_{tag}.json")
        assert [r["i"] for r in cont] == [
            i for i, r in enumerate(rows) if not r["stopped_eos"]
        ]
        tk = (
            tok
            if tag == "pre"
            else Tokenizer.from_file(str(D / "tokenizer/tokenizer.json"))
        )
        tk.no_padding()
        tk.no_truncation()
        for r in cont:
            q = rows[r["i"]]
            all_ids.add(q["original_index"])
            prefix = tk.encode(q["response"], add_special_tokens=False).ids
            assert (
                q["original_index"] == r["original_index"] and q["n_new_tokens"] == 1024
            )
            assert (
                len(prefix) == r["prefix_tokens"] and tk.decode(prefix) == q["response"]
            )
            ids = prefix + r["extra"]
            assert len(ids) <= 2048 and r["eos"] == (len(ids) < 2048)
            text = tk.decode(ids)
            assert text.startswith(q["response"])
            q.update(
                response=text,
                stopped_eos=r["eos"],
                n_new_tokens=len(ids) + int(r["eos"]),
                prefix_tokens=len(prefix),
            )
        out[tag] = {
            "extended": len(cont),
            "retokenized_short": sum(r["prefix_tokens"] < 1024 for r in cont),
            "still_capped": sum(not r["eos"] for r in cont),
        }
        save(
            O / f"{tag}_historical_1024.json",
            {"records": old(models[tag], "_len1024")},
        )
        save(O / f"{tag}_historical_2048.json", {"records": rows})
    assert len(all_ids) == 101
    out["distinct"] = len(all_ids)
    return out


def fresh(tag):
    folder = D / (tag + "-b96")
    meta = read(folder / "meta.json")
    assert meta["tag"] == tag and meta["batch"] == 96
    tok = Tokenizer.from_file(
        str(
            Path.home()
            / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots"
            / meta["revision"]
            / "tokenizer.json"
        )
    )
    if tag == "s73":
        for k in range(1, 4):
            assert read(folder / f"meta{k}.json") == meta
    rows = []
    for i in range(0, 700, 96):
        batch = read(folder / f"{i:04}.json")
        assert len(batch) == min(96, 700 - i)
        rows.extend(batch)
    for q, r in zip(data, rows, strict=True):
        assert r["original_index"] == q["original_index"]
        assert 0 < len(r["ids"]) <= 2048 and (len(r["ids"]) < 2048) == r["eos"]
        assert not set(meta["stops"]).intersection(r["ids"])
    summary[tag] = {"meta": meta}
    status[tag] = []
    for cap in caps:
        done = np.array([len(r["ids"]) < cap for r in rows])
        status[tag].append(done)
        records = []
        for q, r, d in zip(data, rows, done):
            ids = r["ids"][:cap]
            text = tok.decode(ids, skip_special_tokens=True).strip()
            records.append(
                dict(
                    **q,
                    response=text,
                    stopped_eos=bool(d),
                    n_new_tokens=len(ids) + int(d),
                )
            )
        save(O / f"{tag}_{cap}.json", {"records": records})
        b = {
            "capped": int((~done).sum()),
            "median_content_tokens": float(
                np.median([min(len(r["ids"]), cap) for r in rows])
            ),
        }
        if tag != "s73" and cap != 2048:
            m = models[tag]
            prev = (
                old("budget/" + m, "__512")
                if cap == 512
                else old(m, "" if cap == 256 else "_len1024")
            )
            byid = {q["original_index"]: q for q in records}
            for q in prev:
                check(q, byid[q["original_index"]])
            b.update(
                previous=len(prev),
                identical=sum(
                    q["response"].strip() == byid[q["original_index"]]["response"]
                    for q in prev
                ),
            )
        summary[tag][cap] = b
        print(tag, cap, b, flush=True)
    return tok


if __name__ == "__main__":
    for tag in models:
        tok = fresh(tag)
    assert (
        summary["sft"]["meta"]["adapter_B_hash"]
        != summary["s73"]["meta"]["adapter_B_hash"]
    )
    assert (
        len(
            {
                tuple(
                    str(x["meta"][k])
                    for k in ("torch", "transformers", "revision", "gpu", "stops")
                )
                for x in summary.values()
            }
        )
        == 1
    )
    summary["historical"] = history(tok)
    print(summary["historical"])
    summary["training"] = read(D / "metrics.json")
    assert summary["training"]["epoch"] == 2.0 and np.isfinite(
        summary["training"]["train_loss"]
    )
    summary["adapter_sha256"] = hashlib.sha256(
        (D / "sft73/adapter_model.safetensors").read_bytes()
    ).hexdigest()
    groups = np.unique(
        [q["question_original"].strip().lower() for q in data], return_inverse=True
    )[1]
    n = int(groups.max()) + 1
    done = np.array(list(status.values()), dtype=int)
    diff = np.vstack(
        [
            done[1] - done[0],
            done[2] - done[0],
            done[2] - done[1],
            done[:, 3] - done[:, 2],
        ]
    )
    train = {
        json.loads(line)["question_original"].strip().lower()
        for line in (ROOT / "NAACL/supplementary/data/medquad_belief_train.jsonl")
        .read_text()
        .splitlines()
    }
    keep = np.array([q["question_original"].strip().lower() not in train for q in data])
    summary["overlap_excluded"] = {
        "n": int(keep.sum()),
        "capped": {
            tag: (1 - done[i][:, keep]).sum(1).tolist() for i, tag in enumerate(models)
        },
    }
    sums = np.stack([np.bincount(groups, weights=a) for a in diff], axis=1)
    size = np.bincount(groups)
    rng = np.random.default_rng(73)
    boot = []
    for _ in range(100):
        draw = rng.integers(n, size=(200, n))
        boot.append(sums[draw].sum(1) / size[draw].sum(1)[:, None])
    ci = np.percentile(np.vstack(boot) * 100, [2.5, 97.5], axis=0)
    labels = [
        f"{k}_{cap}" for k in ("sft-pre", "s73-pre", "s73-sft") for cap in caps
    ] + [f"{k}_2048-1024" for k in models]
    summary["clusters"] = n
    summary["completion_delta_pp"] = {
        k: [a, *b] for k, a, b in zip(labels, diff.mean(1) * 100, ci.T, strict=True)
    }
    save(Path(__file__).with_name("completion.json"), summary)
