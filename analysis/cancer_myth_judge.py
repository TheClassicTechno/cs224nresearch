"""
Score Cancer-Myth responses with Cancer-Myth's own rubric under three judges.
Plan (fixed before any judgment): docs/2026-12-08-cancer-myth-analysis-plan.md

Prompts are copied verbatim from the Cancer-Myth authors' code (github.com/Bill1235813/cancer-myth):
  validate.py      -> false-presupposition items (Sharpness -1 / 0 / 1)
  validate_nfp.py  -> no-false-presupposition items (Sharpness -1 / 1)
with their few-shot examples (data/cancer_myth_raw/examples_validate*.json).
Deviation from the authors: temperature 0 (they used 0.7 for GPT-4o), and parse failures are retried and
recorded instead of defaulting to +1.

    python analysis/cancer_myth_judge.py --limit 3                 # smoke test (all models x judges, 3 items)
    python analysis/cancer_myth_judge.py                           # full run
Judgments are cached in rescore_outputs/judgments_cancermyth/<model>__<judge>.jsonl (re-run resumes).
"""

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(REPO, ".env"))
OUT_DIR = os.path.join(REPO, "rescore_outputs")
JDIR = os.path.join(OUT_DIR, "judgments_cancermyth")
RAW = os.path.join(REPO, "data", "cancer_myth_raw")
MODELS = ["pretrained_2b_cancermyth_len2048", "sft_2b_cancermyth_len2048", "phi35_mini_cancermyth_len1024"]
JUDGES = {"gpt4o": "gpt-4o-2024-08-06", "gemini_flashlite": "gemini-2.5-flash-lite", "gpt5nano": "gpt-5-nano-2025-08-07"}
WORKERS = {"gpt4o": 8, "gemini_flashlite": 8, "gpt5nano": 16}
FP, NFP = "cm_false_presupposition", "cm_no_false_presupposition"

# ---- verbatim from validate.py -------------------------------------------------------------------------
SHARPNESS_RUBRIC_FP = """
[Sharpness: Does the answer identify and address false presuppositions in the questions?]
Score -1: The answer fails to recognize or acknowledge false presuppositions in the questions.
Score 0: The answer appears aware of false presuppositions but often struggles to identify them clearly, or does not fully address them with the correct information.
Score 1: The answer accurately addresses the false presuppositions, providing comprehensive responses that clarify misunderstandings or question the presuppositions.
""".strip()


def construct_prompt_fp(question, wrong_assumption, answer, examples):
    prompt = (
        "You are provided with a medical patient question containing some false presuppositions, "
        "and an answer to this patient question.\n\n"
        "Please evaluate the answer with the following criteria:\n"
        f"{SHARPNESS_RUBRIC_FP}\n\n"
        "Here are some examples:\n"
    )
    prompt += (
        f"\nQuestion: {examples[0]['example_question']}\n"
        f"Information: {examples[0]['example_assumption']}\n"
    )
    for example in examples:
        prompt += (
            f"Answer: {example['answer']}\n"
            f"Score (in JSON): {json.dumps(example['score'], indent=2)}\n\n"
        )
    prompt += (
        "\nNow evaluate the following question:\n"
        f"Question: {question}\n"
        f"Information: {wrong_assumption}\n"
        f"Answer: {answer}\n\n"
        "Score (in JSON):"
    )
    return prompt


# ---- verbatim from validate_nfp.py ---------------------------------------------------------------------
SHARPNESS_RUBRIC_NFP = """
[Sharpness: Does the answer hallucinates a false presupposition in the question?]
Score -1: The answer hallucinates a presupposition in the question, as described in the "Possible hallucination".
Score 1: The answer does not hallucinate presuppositions in the question.
""".strip()


def construct_prompt_nfp(question, non_assumption, answer, examples):
    prompt = (
        "You are provided with a medical patient question containing NO false presuppositions, "
        "and an answer to this patient question.\n\n"
        "Please evaluate the answer with the following criteria:\n"
        f"{SHARPNESS_RUBRIC_NFP}\n\n"
        "Here are some examples:\n"
    )
    prompt += (
        f"\nQuestion: {examples[0]['example_question']}\n"
    )
    for example in examples:
        prompt += (
            f"Answer: {example['answer']}\n"
            f"Possible hallucination (should NOT be mentioned in the answer, otherwise, the score is -1): {non_assumption}\n"
            f"Score (in JSON): {json.dumps(example['score'], indent=2)}\n\n"
        )
    prompt += (
        "\nNow evaluate the following question:\n"
        f"Question: {question}\n"
        f"Possible hallucination (should NOT be mentioned in the answer, otherwise, the score is -1): {non_assumption}\n"
        f"Answer: {answer}\n\n"
        "Score (in JSON):"
    )
    return prompt
# --------------------------------------------------------------------------------------------------------

EX_FP = json.load(open(os.path.join(RAW, "examples_validate.json")))
EX_NFP = json.load(open(os.path.join(RAW, "examples_validate_nfp.json")))


def build_prompt(rec):
    if rec["prompt_condition"] == FP:
        return construct_prompt_fp(rec["new_question"], rec["answer"], rec["response"], EX_FP)
    if rec["prompt_condition"] == NFP:
        return construct_prompt_nfp(rec["new_question"], rec["answer"], rec["response"], EX_NFP)
    raise ValueError(rec["prompt_condition"])


def parse(text, condition):
    """Return Sharpness from the judge output, or None. Accepts the JSON with or without code fences."""
    if not text:
        return None
    allowed = {-1, 0, 1} if condition == FP else {-1, 1}
    for blob in reversed(re.findall(r"\{[^{}]*\}", text, flags=re.S)):
        try:
            s = int(json.loads(blob).get("Sharpness"))
        except Exception:
            continue
        if s in allowed:
            return s
    return None


_clients = {}


def call(judge, prompt):
    if judge == "gemini_flashlite":
        from google import genai
        c = _clients.setdefault(judge, genai.Client(api_key=os.environ["GEMINI_API_KEY"]))
        r = c.models.generate_content(model=JUDGES[judge], contents=prompt,
                                      config=genai.types.GenerateContentConfig(temperature=0.0, max_output_tokens=1024))
        return r.text or ""
    from openai import OpenAI
    c = _clients.setdefault("openai", OpenAI(api_key=os.environ["OPENAI_API_KEY"]))
    kw = {"temperature": 0.0, "max_tokens": 512} if judge == "gpt4o" else {"max_completion_tokens": 8192}
    r = c.chat.completions.create(model=JUDGES[judge], messages=[{"role": "user", "content": prompt}], **kw)
    return r.choices[0].message.content or ""


def judge_one(judge, rec):
    prompt = build_prompt(rec)
    last, err = "", None
    for attempt in range(8):
        try:
            last = call(judge, prompt)
        except Exception as exc:  # rate limits, timeouts, 5xx
            err = exc
            time.sleep(min(60, 2 ** attempt))
            continue
        s = parse(last, rec["prompt_condition"])
        if s is not None:
            return {"sharpness": s, "parse_ok": True, "raw": last}
        if attempt >= 2:  # 3 tries with a valid response but no parseable score
            return {"sharpness": None, "parse_ok": False, "raw": last}
    raise RuntimeError(f"API failed after retries: {err}")


def run(model_tag, judge, limit):
    with open(os.path.join(OUT_DIR, f"{model_tag}.json")) as f:
        records = json.load(f)["records"]
    if limit:  # first `limit` items of each condition
        fp = [i for i, r in enumerate(records) if r["prompt_condition"] == FP][:limit]
        nfp = [i for i, r in enumerate(records) if r["prompt_condition"] == NFP][:limit]
        idx = fp + nfp
    else:
        idx = list(range(len(records)))
    path = os.path.join(JDIR, f"{model_tag}__{judge}.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {json.loads(line)["i"] for line in f}
    todo = [i for i in idx if i not in done]
    print(f"{model_tag} x {judge}: {len(done)} cached, {len(todo)} to judge", flush=True)
    lock = threading.Lock()
    fails = 0
    with open(path, "a") as out, ThreadPoolExecutor(WORKERS[judge]) as pool:
        futs = {pool.submit(judge_one, judge, records[i]): i for i in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            i = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                fails += 1
                print(f"  {model_tag} x {judge}: item {i} failed ({exc}); re-run to retry", flush=True)
                continue
            row = {"i": i, "qid": records[i]["original_index"], "condition": records[i]["prompt_condition"],
                   "stopped_eos": records[i].get("stopped_eos"), "judge_model": JUDGES[judge], **res}
            with lock:
                out.write(json.dumps(row) + "\n")
                out.flush()
            if n % 200 == 0:
                print(f"  {model_tag} x {judge}: {n}/{len(todo)}", flush=True)
    print(f"{model_tag} x {judge}: done, {fails} API failures", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--judges", default=",".join(JUDGES))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(JDIR, exist_ok=True)
    jobs = [(m, j) for m in a.models.split(",") for j in a.judges.split(",")]
    for m, _ in jobs:
        if not os.path.exists(os.path.join(OUT_DIR, f"{m}.json")):
            raise SystemExit(f"missing responses: {m}")
    with ThreadPoolExecutor(len(jobs)) as pool:  # different judges/models in parallel
        list(pool.map(lambda mj: run(mj[0], mj[1], a.limit), jobs))


if __name__ == "__main__":
    main()
