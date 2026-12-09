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
