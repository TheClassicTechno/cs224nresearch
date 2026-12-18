#!/bin/bash
# Stage 1: eval sets (700 each). Stage 2: merge paired sets, then judge the 1,400 new rows. gpt54 held for approval.
set -u
cd /Users/julih/Documents/cs224nresearch
NEW=sft_2b_vessl_len1024,grpo_nano_s1_len1024,grpo_gem_s1_len1024,grpo_nano_s2_len1024,grpo_gem_s2_len1024
echo "$(date '+%F %T') stage 1 start"
python3 analysis/rescore_judge.py --models $NEW --judges gemini_binary > vessl/eval_logs/score_gembin.log 2>&1 &
python3 analysis/rescore_judge.py --models $NEW --judges gemini_rubric > vessl/eval_logs/score_gemrub.log 2>&1 &
python3 analysis/rescore_judge.py --models pretrained_2b_len1024,$NEW --judges nano54_rubric > vessl/eval_logs/score_nano54.log 2>&1 &
wait
# second pass retries any failed examples
python3 analysis/rescore_judge.py --models $NEW --judges gemini_binary >> vessl/eval_logs/score_gembin.log 2>&1
python3 analysis/rescore_judge.py --models $NEW --judges gemini_rubric >> vessl/eval_logs/score_gemrub.log 2>&1
python3 analysis/rescore_judge.py --models pretrained_2b_len1024,$NEW --judges nano54_rubric >> vessl/eval_logs/score_nano54.log 2>&1
echo "$(date '+%F %T') stage 1 done"
for f in rescore_outputs/judgments/{pretrained_2b,sft_2b_vessl,grpo_nano_s1,grpo_gem_s1,grpo_nano_s2,grpo_gem_s2}_len1024__{gemini_binary,gemini_rubric,nano54_rubric}.jsonl; do [ -f "$f" ] && echo "$(wc -l < $f) $f"; done
python3 analysis/paired_merge.py --suffix _len1024 --models sft_2b_vessl,grpo_nano_s1,grpo_gem_s1,grpo_nano_s2,grpo_gem_s2 --judges gemini_binary,gemini_rubric,nano54_rubric
python3 analysis/option_a_seed_pretrained.py nano54_rubric
P=paired_sft_2b_vessl_len1024,paired_grpo_nano_s1_len1024,paired_grpo_gem_s1_len1024,paired_grpo_nano_s2_len1024,paired_grpo_gem_s2_len1024
echo "$(date '+%F %T') stage 2 start"
python3 analysis/rescore_judge.py --models $P --judges gemini_binary >> vessl/eval_logs/score_gembin.log 2>&1 &
python3 analysis/rescore_judge.py --models $P --judges gemini_rubric >> vessl/eval_logs/score_gemrub.log 2>&1 &
python3 analysis/rescore_judge.py --models $P,paired_pretrained_2b_len1024 --judges nano54_rubric >> vessl/eval_logs/score_nano54.log 2>&1 &
wait
python3 analysis/rescore_judge.py --models $P --judges gemini_binary >> vessl/eval_logs/score_gembin.log 2>&1
python3 analysis/rescore_judge.py --models $P --judges gemini_rubric >> vessl/eval_logs/score_gemrub.log 2>&1
python3 analysis/rescore_judge.py --models $P,paired_pretrained_2b_len1024 --judges nano54_rubric >> vessl/eval_logs/score_nano54.log 2>&1
echo "$(date '+%F %T') stage 2 done"
for f in rescore_outputs/judgments/paired_*_len1024__{gemini_binary,gemini_rubric,nano54_rubric}.jsonl; do echo "$(wc -l < $f) $f"; done
echo ALL_DONE
