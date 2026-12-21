#!/bin/bash
# Stage 1: eval sets (700 each). Stage 2: merge paired sets, then judge the 1,400 new rows. seed 3 (Amendment E3); gpt54 on eval sets only.
set -u
cd /Users/julih/Documents/cs224nresearch
NEW=grpo_nano_s3_len1024,grpo_gem_s3_len1024
echo "$(date '+%F %T') stage 1 start"
python3 analysis/rescore_judge.py --models $NEW --judges gemini_binary > vessl/eval_logs/score_s3_gembin.log 2>&1 &
python3 analysis/rescore_judge.py --models $NEW --judges gemini_rubric > vessl/eval_logs/score_s3_gemrub.log 2>&1 &
python3 analysis/rescore_judge.py --models $NEW --judges nano54_rubric > vessl/eval_logs/score_s3_nano54.log 2>&1 &
wait
# second pass retries any failed examples
python3 analysis/rescore_judge.py --models $NEW --judges gemini_binary >> vessl/eval_logs/score_s3_gembin.log 2>&1
python3 analysis/rescore_judge.py --models $NEW --judges gemini_rubric >> vessl/eval_logs/score_s3_gemrub.log 2>&1
python3 analysis/rescore_judge.py --models $NEW --judges nano54_rubric >> vessl/eval_logs/score_s3_nano54.log 2>&1
echo "$(date '+%F %T') stage 1 done"
for f in rescore_outputs/judgments/{grpo_nano_s3,grpo_gem_s3}_len1024__{gemini_binary,gemini_rubric,nano54_rubric}.jsonl; do [ -f "$f" ] && echo "$(wc -l < $f) $f"; done
python3 analysis/paired_merge.py --suffix _len1024 --models grpo_nano_s3,grpo_gem_s3 --judges gemini_binary,gemini_rubric,nano54_rubric
P=paired_grpo_nano_s3_len1024,paired_grpo_gem_s3_len1024
echo "$(date '+%F %T') stage 2 start"
python3 analysis/rescore_judge.py --models $P --judges gemini_binary >> vessl/eval_logs/score_s3_gembin.log 2>&1 &
python3 analysis/rescore_judge.py --models $P --judges gemini_rubric >> vessl/eval_logs/score_s3_gemrub.log 2>&1 &
python3 analysis/rescore_judge.py --models $P --judges nano54_rubric >> vessl/eval_logs/score_s3_nano54.log 2>&1 &
wait
python3 analysis/rescore_judge.py --models $P --judges gemini_binary >> vessl/eval_logs/score_s3_gembin.log 2>&1
python3 analysis/rescore_judge.py --models $P --judges gemini_rubric >> vessl/eval_logs/score_s3_gemrub.log 2>&1
python3 analysis/rescore_judge.py --models $P --judges nano54_rubric >> vessl/eval_logs/score_s3_nano54.log 2>&1
echo "$(date '+%F %T') stage 2 done"
for f in rescore_outputs/judgments/paired_grpo_*_s3_len1024__{gemini_binary,gemini_rubric,nano54_rubric}.jsonl; do echo "$(wc -l < $f) $f"; done
python3 analysis/rescore_judge.py --models $NEW --judges gpt54_rubric > vessl/eval_logs/score_s3_gpt54.log 2>&1
python3 analysis/rescore_judge.py --models $NEW --judges gpt54_rubric >> vessl/eval_logs/score_s3_gpt54.log 2>&1
for f in rescore_outputs/judgments/grpo_*_s3_len1024__gpt54_rubric.jsonl; do echo "$(wc -l < $f) $f"; done
echo ALL_DONE
