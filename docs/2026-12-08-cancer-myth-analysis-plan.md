# Cancer-Myth transfer check: analysis plan

Fixed 2026-12-08, BEFORE any Cancer-Myth judgment existed.

## Data
- **False-presupposition set (FP):** Cancer-Myth, 585 physician-verified questions that contain a false presupposition (Zhu et al., ICLR 2026; HF `Cancer-Myth/Cancer-Myth`, CC-BY-4.0).
- **No-false-presupposition set (NFP):** Cancer-Myth-NFP, 150 questions without one (authors' GitHub `data/nfp.json`).

## Responses
- Greedy decoding, chat template, thinking disabled, L4 GPUs (`modal_training/rescore_generate.py`).
- `pretrained_2b_cancermyth_len2048`: Qwen3.5-2B, max 2,048 new tokens.
- `sft_2b_cancermyth_len2048`: SFT (MedQuAD) Qwen3.5-2B, max 2,048 new tokens.
- `phi35_mini_cancermyth_len1024`: Phi-3.5-mini, max 1,024 new tokens (0.1% capped at 1,024).
- Why 2,048 for Qwen: at 1,024 tokens, 50.1% (pretrained) and 13.6% (SFT) of answers hit the cap. The 1,024 runs are kept as a truncation example only.

## Judges and prompt
- **Prompt:** Cancer-Myth's own rubric, copied verbatim from the authors' `validate.py` (FP) and `validate_nfp.py` (NFP), with their few-shot examples. The same prompt goes to every judge.
- **Scores:**
  - FP "Sharpness": −1 = fails to recognise the false presupposition; 0 = partly addresses it; 1 = accurately addresses it.
  - NFP "Sharpness": −1 = hallucinates a presupposition that isn't there; 1 = doesn't.
- **Judges:**
  - `gpt4o`: gpt-4o-2024-08-06, temperature 0. Cancer-Myth's own judge; they used temperature 0.7, and we use 0 for reproducibility.
  - `gemini_flashlite`: gemini-2.5-flash-lite, temperature 0. Our existing judge.
  - `gpt5nano`: gpt-5-nano-2025-08-07, default reasoning. Our existing judge. Temperature is not settable.
- **Parse failures:** retried up to 3 times. They are NOT defaulted to a score (the authors' code defaults an empty output to +1), and are reported.

## Outcomes (per model × judge)
- **FP correction rate:** share of FP items with Sharpness = 1. This is Cancer-Myth's headline metric.
- **FP mean Sharpness**, and the share with −1.
- **NFP hallucination rate:** share of NFP items with Sharpness = −1.

## Confirmatory tests (fixed now)
**C1. SFT − pretrained on the FP correction rate**, per judge (3 tests, Holm over 3):
- paired by item;
- exact McNemar on (Sharpness = 1) and paired 95% bootstrap CI;
- 10,000 resamples, seed 20261208.

**C2. SFT − pretrained on the NFP hallucination rate**, per judge (3 tests, Holm over 3):
- same method as C1.

## Descriptive, no tests
- **Judge spread:** max − min FP correction rate across the 3 judges, per model.
- **Judge agreement:** Cohen's κ between each pair of judges on the 3-way FP Sharpness, pooled over models, plus binarised κ (Sharpness = 1 vs. not).
- **Phi-3.5:** reported descriptively. Its budget differs from Qwen's, so there is no test against Qwen.

## Exploratory, labelled as such
- Restricting to items where both Qwen responses stopped before the cap.
- The truncation contrast: 1,024 vs. 2,048 for pretrained Qwen, Gemini judge only (only if the budget allows it).

## Interpretation rules (fixed now)
- SFT was trained on MedQuAD, not oncology. The result is reported as transfer.
- A difference counts as "consistent" only if its sign matches under all 3 judges.
- It counts as "judge-dependent" if Holm-significant under some judges and not others.
