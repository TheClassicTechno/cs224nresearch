#!/usr/bin/env bash
# Amendment E3: train nano_s3 + gem_s3, watch until both end (watcher pauses the A100), then generate their eval
# answers (run_eval.py; skips outputs that already exist, fetches, pauses). Run on the Mac:
#   ( nohup caffeinate -dimsu bash vessl/seed3_pipeline.sh > vessl/seed3_pipeline.log 2>&1 < /dev/null & )
set -u
cd "$(dirname "$0")/.."
PY=/opt/homebrew/Caskroom/miniconda/base/bin/python
export OPTION_A_RUNS=nano_s3,gem_s3 VESSL_SLUG=wsp-n04u8j09x433
echo "$(date '+%F %T') launch"
$PY vessl/launch_real.py || { echo "$(date '+%F %T') launch FAILED (workspace paused by launcher)"; exit 1; }
echo "$(date '+%F %T') training; watcher started"
$PY vessl/watch_training.py
if ! tail -3 vessl/watch_training.log | grep -q "runs finished OK"; then
  echo "$(date '+%F %T') training did not finish OK; no eval"; exit 1
fi
echo "$(date '+%F %T') eval generation"
EVAL_CAP_H=12 $PY vessl/run_eval.py
echo "$(date '+%F %T') pipeline done rc=$?"
