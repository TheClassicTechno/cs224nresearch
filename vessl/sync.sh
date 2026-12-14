#!/usr/bin/env bash
# Run on your Mac. Copies the code GRPO and evaluation need (and .env with API keys, and the paired prompts)
# to the workspace.
# Uses tar over ssh, because the slim VESSL image has no rsync.
#   bash vessl/sync.sh            # host alias defaults to vessl-grpo (see ~/.ssh/config)
set -euo pipefail
HOST="${1:-vessl-grpo}"
cd "$(dirname "$0")/.."
COPYFILE_DISABLE=1 tar --no-xattrs -czf - --exclude __pycache__ --exclude 'vessl/smoke_logs' --exclude 'vessl/*.log' \
  training vessl requirements.txt .env rescore_outputs/paired_prompts.json | \
  ssh "$HOST" 'rm -rf /root/repo/training /root/repo/vessl && mkdir -p /root/repo && tar -xzf - -C /root/repo && chmod 600 /root/repo/.env'
echo "synced to $HOST:/root/repo"
