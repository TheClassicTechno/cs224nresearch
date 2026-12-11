#!/bin/bash
# Daily batches for the pre-registered larger Gemini judge (Addendum C/C1).
# gemini-3.1-pro on this key allows 250 requests/day (resets at midnight Pacific). Started detached from a terminal
# (launchd and cron cannot read ~/Documents on this Mac). Each day at 00:15 it runs one batch; cached rows are
# skipped, so only missing judgments are sent. Exits when all 1,400 rows exist. Restart after a reboot with:
#   nohup analysis/run_geminipro_daily.sh >/dev/null 2>&1 &
cd /Users/julih/Documents/cs224nresearch || exit 1
LOG=local_runs/geminipro_daily.log
rows() { cat rescore_outputs/judgments/*__geminipro_rubric.jsonl 2>/dev/null | wc -l | tr -d ' '; }
echo "=== loop started $(date), pid $$, rows $(rows) / 1400 ===" >> "$LOG"
while [ "$(rows)" -lt 1400 ]; do
  now=$(date +%s); next=$(date -v0H -v15M -v0S +%s)
  [ "$next" -le "$now" ] && next=$(date -v+1d -v0H -v15M -v0S +%s)
  echo "sleeping until $(date -r "$next")" >> "$LOG"
  while [ "$(date +%s)" -lt "$next" ]; do sleep 300; done   # short naps so system sleep cannot push the run far past 00:15
  echo "=== batch $(date) ===" >> "$LOG"
  /opt/homebrew/Caskroom/miniconda/base/bin/python analysis/rescore_judge.py \
    --models pretrained_2b_len1024,sft_2b_len1024 --judges geminipro_rubric >> "$LOG" 2>&1
  echo "rows now: $(rows) / 1400 (failed this batch: see lines above)" >> "$LOG"
done
echo "COMPLETE $(date): 1400 rows" >> "$LOG"
