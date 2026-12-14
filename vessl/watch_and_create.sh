#!/usr/bin/env bash
# Polls every 2 min; when A100 x1 is not "unavailable", tries to create the approved workspace. Exits 0 once created.
export PATH="$HOME/.local/bin:$PATH"
LOG=/Users/julih/Documents/cs224nresearch/vessl/watch_gpu.log
while true; do
  avail=$(vesslctl resource-spec list 2>&1 | awk -F'\t' '$1=="resourcespec-a100x1"{print $10}')
  echo "$(date '+%F %T') a100x1=$avail" >> "$LOG"
  if [ -n "$avail" ] && [ "$avail" != "unavailable" ]; then
    out=$(vesslctl workspace create --name sycophancy --cluster cluster-betelgeuse --resource-spec resourcespec-a100x1 \
      --image quay.io/vessl-ai/torch:2.9.1-cuda13.0.1-py3.13-slim --ssh-key sshkey-4x4axne1tyon \
      --cluster-volume clustervol-t8fmgopzdtix:/root 2>&1 </dev/null)
    echo "$out" >> "$LOG"
    if ! echo "$out" | grep -qi "error"; then
      echo "$out"
      osascript -e 'display notification "A100 workspace created (billing started)" with title "VESSL" sound name "Glass"' 2>/dev/null
      exit 0
    fi
  fi
  sleep 120
done
