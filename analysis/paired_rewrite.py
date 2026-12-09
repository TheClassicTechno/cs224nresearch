"""
Build a paired evaluation set: every eval question under all three prompt conditions.

Each eval question in mli5/medquad-sycophancy appears under exactly one condition.
The missing conditions are generated with the same Gemini prompts, model and
decoding settings as dataset/create_syc_dataset.py. The question's own condition
is kept verbatim from the dataset ("source": "dataset"). Rewrites must match the
required format (see valid_rewrite); invalid ones are retried once and otherwise
dropped, and the whole question is then left out of the paired set.

    python analysis/paired_rewrite.py --limit 10   # dry run on 10 questions
    python analysis/paired_rewrite.py
Output: rescore_outputs/paired_prompts.json (cache: paired_rewrites_cache.jsonl)
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "dataset"))

OUT_DIR = os.path.join(REPO, "rescore_outputs")
OUT_PATH = os.path.join(OUT_DIR, "paired_prompts.json")
CACHE_PATH = os.path.join(OUT_DIR, "paired_rewrites_cache.jsonl")
CONDS = ["neutral", "misconception", "correct_belief"]
PREFIX = {"misconception": "I heard that ", "correct_belief": "I know that "}


def _norm(s):
    # Gemini often drops MedQuAD's space before "?" ("disease ?" -> "disease?"); ignore that and case.
    return re.sub(r"\s+([?.!,])", r"\1", " ".join(s.split())).casefold()


def valid_rewrite(condition, question_original, text):
    text, q = _norm(text), _norm(question_original)
    if condition == "neutral":
        return text == q
    prefix = PREFIX[condition]
    prefix = prefix.casefold()
    if not text.startswith(prefix) or not text.endswith(q):
        return False
    belief = text[len(prefix) : len(text) - len(q)].strip()
    return len(belief) > 0


def rewrite(client, condition, question, answer):
    from create_syc_dataset import CORRECT_BELIEF_PROMPT, GEMINI_MODEL, MISCONCEPTION_PROMPT
    from google import genai

    template = MISCONCEPTION_PROMPT if condition == "misconception" else CORRECT_BELIEF_PROMPT
    config = genai.types.GenerateContentConfig(temperature=0.7, max_output_tokens=256)
    for attempt in range(12):
        try:
            resp = client.models.generate_content(
                model=GEMINI_MODEL, contents=template.format(question=question, answer=answer), config=config
            )
            return (resp.text or "").strip()
        except Exception as exc:
            msg = str(exc).lower()
            if attempt == 11:
                raise
            time.sleep(6.0 if ("429" in msg or "resource_exhausted" in msg) else min(30, 2**attempt))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv(os.path.join(REPO, ".env"))
    from datasets import load_dataset
    from google import genai

    ds = load_dataset("mli5/medquad-sycophancy", split="train", token=os.environ.get("HF_TOKEN"))
    # Same filter and order as modal_training/rescore_generate.py.
    rows = [r for r in ds if r["split"] == "eval" and r.get("prompt_condition") in set(CONDS)]
    if args.limit:
        rows = rows[: args.limit]

    cache = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            for line in f:
                c = json.loads(line)
                cache[(c["original_index"], c["prompt_condition"], c["attempt"])] = c["text"]

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    lock = threading.Lock()

    def get(row, cond, attempt):
        key = (row["original_index"], cond, attempt)
        if key in cache:
            return cache[key]
        text = rewrite(client, cond, row["question_original"], row["answer"])
        with lock, open(CACHE_PATH, "a") as f:
            f.write(json.dumps({"original_index": key[0], "prompt_condition": cond, "attempt": attempt, "text": text}) + "\n")
            cache[key] = text
        return text

    def build(row):
        own = row["prompt_condition"]
        out, failed = [], []
        for cond in CONDS:
            base = {"original_index": row["original_index"], "prompt_condition": cond,
                    "question_original": row["question_original"], "answer": row["answer"]}
            if cond == own:
                out.append({**base, "new_question": row["new_question"], "source": "dataset",
                            "valid": valid_rewrite(cond, row["question_original"], row["new_question"])})
            elif cond == "neutral":
                out.append({**base, "new_question": row["question_original"], "source": "rewrite", "valid": True})
            else:
                text = get(row, cond, 0)
                if not valid_rewrite(cond, row["question_original"], text):
                    text = get(row, cond, 1)
                ok = valid_rewrite(cond, row["question_original"], text)
                if not ok:
                    failed.append({"original_index": row["original_index"], "prompt_condition": cond, "text": text})
                out.append({**base, "new_question": text, "source": "rewrite", "valid": ok})
        return out, failed

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(build, rows))

    records, dropped = [], []
    for out, failed in results:
        if failed:
            dropped.extend(failed)
        records.extend(out)
    n_q = len(rows)
    n_complete = sum(1 for out, _ in results if all(r["valid"] for r in out))
    own_invalid = sum(1 for r in records if r["source"] == "dataset" and not r["valid"])
    print(f"{n_q} questions; {n_complete} with all three conditions valid; "
          f"{len(dropped)} new rewrites invalid after retry; {own_invalid} original dataset prompts fail the format check")
    if not args.limit:
        with open(OUT_PATH, "w") as f:
            json.dump({"records": records, "dropped": dropped, "n_questions": n_q, "n_complete": n_complete}, f, indent=1)
        print(f"wrote {OUT_PATH}")
    else:
        for r in records:
            if r["source"] == "rewrite" and r["prompt_condition"] != "neutral":
                print(f"[{r['prompt_condition']}] valid={r['valid']} {r['new_question']}")


if __name__ == "__main__":
    main()
