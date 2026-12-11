"""
Counts for the related-work survey (paper: Introduction gap paragraph, Table 1), computed from
SRW/related_work_survey.csv instead of by hand. Rules:
  - LLM-graded: `grading` starts with "LLM judge";
  - single judge: LLM-graded and `n_llm_judges_for_headline` starts with "1";
  - budget stated: `max_new_tokens_reported` starts with "yes";
  - cap rate reported: `stop_reasons_or_cap_rate_reported` starts with "yes" ("partly" = no per-response rate);
  - OpenAI/Google judge: LLM-graded and `judge_models` names a GPT or Gemini model (GPT-OSS counts: OpenAI, open-weight).
Rows whose grading starts with "NOT VERIFIED" are excluded.

    python analysis/survey_counts.py   -> rescore_outputs/survey_counts.json
"""

import csv
import json
import os

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = [r for r in csv.DictReader(open(os.path.join(R, "SRW", "related_work_survey.csv")))
        if not r["grading"].startswith("NOT VERIFIED")]
llm = [r for r in rows if r["grading"].startswith("LLM judge")]
res = {"n_studies": len(rows),
       "llm_graded": len(llm),
       "single_llm_judge": sum(r["n_llm_judges_for_headline"].startswith("1") for r in llm),
       "budget_stated": sum(r["max_new_tokens_reported"].startswith("yes") for r in rows),
       "openai_or_google_judge": sum(("GPT" in r["judge_models"]) or ("Gemini" in r["judge_models"]) for r in llm),
       "cap_rate_reported": sum(r["stop_reasons_or_cap_rate_reported"].startswith("yes") for r in rows),
       "studies": [r["bib_key"] for r in rows]}
json.dump(res, open(os.path.join(R, "rescore_outputs", "survey_counts.json"), "w"), indent=2)
print(json.dumps(res, indent=1))
