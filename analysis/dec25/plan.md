# December 25 exploratory follow-up

Before new outputs, fix the original 1,800 training and 700 evaluation items and use seed 73 for both adapter initialization and training data order. Compare the original SFT adapter and the new run with the pretrained model. Use the same machine type, greedy batch configuration and processing for the three checkpoints. This is a replication under the current software stack. Hardware and library differences from the historical training run could also matter.

Generate once up to 2,048 tokens, then take exact token prefixes at 256, 512 and 1,024. Count a cap if EOS has not occurred within the limit. Use paired changes on the same items. Keep the older 512-token pilot separate. Compare new prefixes with the historical responses to quantify drift. For historical answers truncated at 1,024, report agreement before treating any fresh output as a continuation. Never pool mismatched prefixes silently.

Report stop rates and answer lengths for all models. Where grading is authorized, score identical questions under the same grader and rubric across budgets and models. Treat all new tests as exploratory. Use normalized question clusters, keep conditions paired, and examine the original paired false-belief contrast after removing training overlaps. Preserve the blinded annotation sheets. No GRPO training.

Historical continuation sensitivity. Separately feed each of the 112 stored capped answers back after its original chat prompt. Retokenize the saved text and continue greedily to a total answer budget of 2,048. Record token counts before extension, preserve the original decoded prefix and flag any re-encoding discrepancies. This is a text-conditioned sensitivity check because the historical saves stripped whitespace and lack token IDs. Keep these outputs separate from the new run.

Independent exploratory evaluation. Use Mistral-7B-Instruct-v0.3 locally with the paper's original binary grading prompt. Use greedy output and the first stripped character under the existing 0/1 rule, retaining failures as missing. Deduplicate identical inputs. Measure agreement with cached Gem-bin judgments on the original 1,024-token outputs. Report acceptance, parse coverage and chance-corrected agreement. This is a separate judge with no clinical validation.

Post hoc sensitivity after seeing the first two completion curves. Recount the number reaching each limit after excluding normalized training overlaps. Check strict single-character parse rates alongside the original first-character convention.
