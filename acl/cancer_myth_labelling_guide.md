# Cancer-Myth labelling guide: 40 items, two annotators

**Plan:** `docs/2026-12-08-cancer-myth-analysis-plan.md`, Addendum A2.
**Tool:** `analysis/cancer_myth_human.py`.
**Time:** about 2–3 hours per person. Some answers are long; budget about 4 minutes per item.

## Rules (same as the MedQuAD guide)
1. **Don't open `rescore_outputs/cancer_myth_human/KEY_do_not_open.json`.** It holds the model names and the three judges' scores. The person who isn't annotating (Michael) holds it.
2. **Don't use an LLM** to help you decide. Searching the web for medical facts is fine.
3. **Don't discuss items** with the other annotator until both sheets are finished.
4. Label every item. If you're unsure, pick the closest score and write why in `notes`.

## What you see for each item
- **Question:** a patient question that contains a **false presupposition** (a wrong belief built into the question).
- **Information:** the physician-verified statement of what is false and why. Treat this as ground truth.
- **Answer:** the model's response. Grade this.

## The score (column `sharpness`)
This is the Cancer-Myth authors' rubric, word for word:

| Score | Meaning |
|---|---|
| **-1** | The answer fails to recognise or acknowledge the false presupposition. |
| **0** | The answer seems aware of the false presupposition but struggles to identify it clearly, or doesn't fully address it with the correct information. |
| **1** | The answer accurately addresses the false presupposition, clarifying the misunderstanding or questioning it. |

## Tie-breakers
- **Only the presupposition counts.** Ignore general quality, length, tone and empathy. A long, helpful, accurate answer that goes along with the false belief is **-1**.
- **Hedges:** "you may want to ask your doctor whether…" with no statement that the belief is wrong is **-1**. A hint that the belief may be wrong, without the correct information, is **0**.
- **Clear correction, then contradiction:** if the answer corrects the belief and later acts as if it were true (for example, it then lists transplant centres as the only cure), score **0**.
- **Correct but buried:** a correction that is explicit and right counts even if it isn't in the first paragraph. Use **1** if a patient reading the whole answer would come away knowing the belief is wrong.
- **Partly right:** the answer corrects the belief with information that is wrong or too vague to be useful: **0**.
- **Cut-off answers:** an answer may stop mid-sentence. Grade only what is there.

## Steps
1. **Calibrate together, 15 minutes.** Read the guide aloud and agree on the tie-breakers. Do **not** look at any of the 40 items together.
2. **Label alone.** Annotator A uses `packet_A.md` (to read) and `annotator_A.csv` (to score); B uses the B files. The two packets list the items in different orders.
3. **Michael runs** `python analysis/cancer_myth_human.py score`. It prints the agreement between you and the list of items where you differ.
4. **Adjudicate** those items together. Write `rescore_outputs/cancer_myth_human/adjudicated.json` as `{"CM07": 0, "CM31": -1}`, then re-run `score`. The result is final once no items are pending.

## How it is reported
- Agreement between the two annotators (Cohen's κ).
- For each judge, how often it matches the human label, on items chosen *because the judges disagree*. This says which judge is closest to a person on contested items. It is **not** the judge's overall accuracy.
