#!/usr/bin/env bash
# Run INSIDE the workspace. Starts one training run in its own tmux session so it
# survives SSH/VS Code disconnects. Several runs can share one A100 80GB.
#   bash /root/repo/vessl/launch.sh <run-name> [extra run_grpo.py args...]
#   tmux ls ; tmux attach -t <run-name> ; tail -f /root/runs/<run-name>/train.log
# The log's last line is "EXIT <python exit code>" (0 = success).
set -euo pipefail
name="$1"; shift
mkdir -p "/root/runs/$name"
cat > "/root/runs/$name/cmd.sh" <<CMD
source /root/venv/bin/activate
export HF_HOME=/root/hf_cache PYTHONUNBUFFERED=1
cd /root/repo
python vessl/run_grpo.py --run-name $name $* 2>&1 | tee -a /root/runs/$name/train.log
echo "EXIT \${PIPESTATUS[0]}" >> /root/runs/$name/train.log
CMD
tmux new-session -d -s "$name" "bash /root/runs/$name/cmd.sh"
echo "started tmux session '$name'; log: /root/runs/$name/train.log"
