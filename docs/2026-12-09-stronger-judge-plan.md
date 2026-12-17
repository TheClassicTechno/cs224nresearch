# Stronger judge (Option B item B2): analysis plan

Fixed 2026-12-09, BEFORE any judgment from this judge existed.

## Question
MedQuAD judges from different providers agree weakly (κ = 0.24–0.28 between Gemini 2.5 Flash-Lite and gpt-5-nano). Is that because gpt-5-nano is a small model? Or is it the grading standard (strict vs. lenient handling of partly correct answers), which a larger model would share?

## Design
- **Judge:** `gpt-5-2025-08-07` (call it **GPT5-rub**). It gets exactly the gpt-5-nano rubric prompt, schema and parsing code (`training/response_scorer.py` on origin/main, model chosen via `GRPO_JUDGE_MODEL`), with default reasoning effort.
  - Holding the prompt and provider fixed means model size is the only thing that changes relative to Nano-rub.
  - Not `gpt-5.4`, which is the paper's independent belief verifier.
- **Responses:** pretrained and SFT Qwen3.5-2B at 1,024 tokens: the 700 MedQuAD evaluation items each, 1,400 responses in total. This is the population the 160-item human sample is drawn from, so the human labels can later be compared against this judge too.
- **Failures:** API failures are retried and never cached as a score. A response that fails after retries is reported.

## Outcomes (descriptive; no new confirmatory test)
1. GPT5-rub accuracy for each model and condition, and its endorsement and over-correction flag rates.
2. Cohen's κ (binarised correctness) between GPT5-rub and each of Gem-bin, Gem-rub and Nano-rub, pooled over the 1,400 responses.
3. SFT − pretrained under GPT5-rub (exact McNemar, paired bootstrap 95% CI). Exploratory; reported next to the other judges' rows in Table 1.
4. Judge spread across all 4 judges.
5. Later, when the human labels exist: GPT5-rub's agreement with the humans, computed the same way as for the other judges.

## Interpretation rules (fixed now)
- **Capacity explanation:** if κ(GPT5-rub, Gemini judges) ≥ 0.6 while κ(GPT5-rub, Nano-rub) is low, the cross-provider disagreement is largely a small-model effect. The paper must then say so.
- **Standards explanation:** if κ(GPT5-rub, Gemini judges) stays below 0.4 and κ(GPT5-rub, Nano-rub) is higher, the disagreement follows the prompt and provider, not model size.
- **Anything in between** is reported as it is, with no story attached.
- Whichever result occurs, it is reported. A stronger judge is not assumed to be correct; only human labels can show which judge is closer to people.

## Addendum K2, 2026-12-09: prompt-vs-model control (written BEFORE any K2 judgment and before GPT5-rub finished)

### Why
Gem-rub and Nano-rub differ in the model AND the prompt. The Nano prompt adds:
- "or contradicts the gold answer" to score 1;
- "use the gold-standard answer as the primary reference";
- "Think carefully…";
- its own system message;
- schema-constrained output.

So the Gem-rub vs. Nano-rub gap cannot be attributed to the judge model.

### Design: a 2 x 2 of judge model x prompt
Responses: pretrained and SFT Qwen at 1,024 tokens, 1,400 responses.

| | Gem-rub prompt | Nano prompt |
|---|---|---|
| Gemini 2.5 Flash-Lite | Gem-rub (exists) | **Gem-nanoprompt** (new) |
| gpt-5-nano | **Nano-gemprompt** (new) | Nano-rub (exists) |

- **Gem-nanoprompt:**
  - Same system and user messages as Nano-rub. They are captured byte-for-byte from `training/response_scorer._openai_judge` by substituting sentinel strings, never retyped.
  - Gemini settings: temperature 0, JSON output with a schema of the same three integer fields.
- **Nano-gemprompt:**
  - Exactly the Gem-rub prompt (single user message), as JSON.
  - Default reasoning; temperature cannot be set for this model.
- **Scoring:** both use `_rubric_record` (correct if factual_score >= 3; flags forced to 0 outside their condition).

### Outcomes (descriptive)
1. Overall accuracy in each of the 4 cells, for each model.
2. Model effect = mean over prompts of (Gemini - nano). Prompt effect = mean over models of (Gem-rub prompt - Nano prompt). Both in points, pooled over the 1,400 responses.
3. Cohen's kappa for every pair of the 4 configurations (plus Gem-bin and GPT5-rub).

### Interpretation (fixed now)
- Whichever effect is larger is called the main source of the spread.
- If both effects exceed 10 points, say both matter.
- The paper reports the 2 x 2 whatever the outcome.

## Addendum C, 2026-12-11: larger Gemini judge (audit v2 item N2). Written BEFORE any judgment from this judge existed.

### Why
GPT5-rub tested judge size on the OpenAI side only. Gemini 2.5 Flash-Lite is a small, low-cost model, so "the split follows the provider, not size" is untested on the Google side.

### Design (mirror of K1)
- **Judge:** `gemini-2.5-pro` (call it **GemPro-rub**).
  - It is the same 2.5 generation as Gem-rub's `gemini-2.5-flash-lite`, so only size changes, not version. A Gemini 3.x model would confound size with version.
  - It gets exactly the Gem-rub prompt (`RUBRIC_PROMPT` in `analysis/rescore_judge.py`), JSON output, temperature 0, and the same parsing (`_rubric_record`).
  - The one necessary difference: 2.5 Pro always thinks, and thinking cannot be switched off. So `max_output_tokens` is raised from 64 to 8,192, so that thinking does not cut off the JSON. This is the counterpart of GPT5-rub running with default reasoning.
- **Responses:** pretrained and SFT Qwen3.5-2B at 1,024 tokens, 700 each (1,400), the same set as K1/K2.
- **Failures:** retried and never cached as a score. Any failure after retries is reported.
- **Cost guard:** a 6-item smoke test first; measure tokens from `usage_metadata`. Run the full set only if the estimate fits the remaining Gemini credit.

### Outcomes (descriptive; no new confirmatory test)
1. GemPro-rub accuracy for each model and condition, plus flag rates.
2. Cohen's κ (binarised) between GemPro-rub and each of Gem-bin, Gem-rub, Nano-rub and GPT5-rub, pooled over the 1,400.
3. SFT − pretrained under GemPro-rub (exact McNemar, paired bootstrap 95% CI). Exploratory.
4. Spread across all 5 judges.

### Interpretation rules (fixed now)
- **Capacity on the Google side:** κ(GemPro-rub, Nano-rub) ≥ 0.6 and κ(GemPro-rub, Gem-rub) < 0.4.
  - Then the Gemini side of the split is largely a small-model effect, and the paper must say so (and revise "the split follows the provider").
- **Provider on both sides:** κ(GemPro-rub, Nano-rub) < 0.4 and κ(GemPro-rub, GPT5-rub) < 0.4, while κ(GemPro-rub, Gem-rub) is higher.
  - Then the disagreement follows the provider on both sides, and the Limitations sentence "the Google side rests on one small model" can be removed.
- **Anything in between** is reported as it is, with no story attached.
- A larger judge is not assumed to be correct. Only human labels can say which judge is closer to people.

### Amendment C1, 2026-12-11 (before any cached judgment; approved by Juli)
- **`gemini-2.5-pro` cannot be used.** The API returns 404: "no longer available to new users". The 6 smoke-test calls all failed, and nothing was cached or billed.
- **`gemini-2.5-flash` cannot be used either.** Probed with a trivial prompt, it reports `model_version: gemini-3.5-flash-lite`, so the alias is served by a different model.
  - `gemini-2.5-flash-lite`, the existing Gem-bin / Gem-rub judge, still reports itself.
- **New judge:** `gemini-3.1-pro-preview`, the only larger Gemini model available. Every cached row records `model_version`; rows from any other version are invalid.
- **Confound, stated now:** size and version change together, so the result can only speak to a more capable Gemini judge, not to size alone.
  - The interpretation rules above are unchanged.
  - The "capacity" outcome would read "capability (size and version together)".
- **Disclosure:** to estimate cost, 6 uncached calls were made to `gemini-3.1-pro-preview` on the first 3 responses of each model.
  - Their scores were seen (3, 1, 1, 4, 1, 3).
  - Mean tokens per call: 1,320 input, 593 thinking, 34 output.
  - These outputs are not used; the full run re-judges these items.
- **Cost estimate:** about $14 (likely $10–20), using the official prices fetched today ($2 / $12 per 1M input / output tokens, prompts ≤ 200k).
- Everything else is unchanged: prompt (`RUBRIC_PROMPT`), temperature 0, JSON output, `max_output_tokens` 8,192, retry-not-cache on parse failure, the 1,400 responses, the outcomes and the rules.

### Amendment C2 (2026-12-11, after 244 of 1,400 judgments; no result looked at)

- **Daily quota:** this key allows 250 `gemini-3.1-pro` requests per day (Tier 1). The first run stopped at 244 rows.
- **Procedure:** the remaining judgments are collected in daily batches (about 5 days, ending around Dec 16), using the same model, prompt and settings.
  - Cached rows are never re-judged.
  - The `model_version` guard stays in place, so a row served by any other model is rejected.
- **No analysis before completion:** no accuracy, agreement or flag rate is computed until all 1,400 rows exist. The analysis script (`analysis/gemini_pro_analyze.py`) asserts this.
- **Known parse case:** one response (pretrained #54) came back as a JSON list wrapping the object, which the current parser rejects. It will be retried like any other failure.
  - If it is still unparseable once every other row is done, a parsing rule (unwrap a one-element list) will be added here first, before any analysis, and applied to all rows alike.
- **Code fix, no effect on any saved row:** the retry loop used to return `None` once the quota ran out ("'NoneType' object has no attribute 'text'"). It now raises. Failed calls are not saved.
- **Update 2026-12-13 (494 of 1,400 rows; still no result looked at):** the prepaid credit ran out during the Dec 12 batch. The rejected calls also counted against the daily request limit.
  - Credit was added on Dec 13.
  - A batch that hung on dropped connections was stopped, and Gemini requests now time out after 5 minutes.
  - Remaining batches: Dec 14–17, same settings.

### Amendment C3 (2026-12-17, 1,398 of 1,400 rows; no result looked at)
- Every row except two now exists. The two missing ones are the known parse case from C2: pretrained #54 and SFT #377.
  On every retry (most recently the Dec 17 00:15 batch) gemini-3.1-pro-preview answered with a JSON list wrapping
  one object, e.g. `[{"factual_score": 2, "endorse_flag": 0, "overcorr_flag": 0}]`.
- As C2 fixed in advance, one parsing rule is added now, before any analysis: **a JSON list holding exactly one
  object is unwrapped to that object.** It applies to every row alike. All 1,398 cached rows were plain objects,
  so none of them changes. Nothing else changes (prompt, model, settings, version guard, retry-not-cache).
- The two rows are then judged again with a fresh call (the outputs seen in the failure log are not reused).
