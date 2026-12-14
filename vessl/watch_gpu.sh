#!/usr/bin/env bash
# Polls VESSL every 5 min (free: read-only CLI call) until a GPU this account can use is
# available: A100/L40S frees up, or H100/H200 becomes USABLE=true. Then notifies and exits.
export PATH="$HOME/.local/bin:$PATH"
LOG=/Users/julih/Documents/cs224nresearch/vessl/watch_gpu.log
while true; do
  out=$(vesslctl resource-spec list 2>&1)
  hit=$(echo "$out" | awk -F'\t' 'NR>1 && $5!="-" && $9=="true" && $10!="unavailable"')
  echo "$(date '+%F %T') checked; hits: ${hit:-none}" >> "$LOG"
  if [ -n "$hit" ]; then
    echo "$hit" | tee -a "$LOG"
    osascript -e 'display notification "A VESSL GPU your account can use is available" with title "VESSL GPU free" sound name "Glass"' 2>/dev/null
    exit 0
  fi
  if echo "$out" | grep -qi "not logged in\|unauthorized"; then echo "auth lost" | tee -a "$LOG"; exit 2; fi
  sleep 300
done
