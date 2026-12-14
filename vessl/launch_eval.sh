#!/usr/bin/env bash
# Run INSIDE the workspace. Starts one evaluation-generation job in its own tmux session.
#   bash /root/repo/vessl/launch_eval.sh <job-name> [generate_eval.py args...]
#   e.g. bash /root/repo/vessl/launch_eval.sh ev_sft_eval --kind sft --name sft_2b --prompts eval
# Log: /root/eval/logs/<job-name>.log; its last line is "EXIT <python exit code>" (0 = success).
set -euo pipefail
name="$1"; shift
mkdir -p /root/eval/logs
cat > "/root/eval/logs/$name.sh" <<CMD
source /root/venv/bin/activate
export HF_HOME=/root/hf_cache PYTHONUNBUFFERED=1
cd /root/repo
python vessl/generate_eval.py $* 2>&1 | tee -a /root/eval/logs/$name.log
echo "EXIT \${PIPESTATUS[0]}" >> /root/eval/logs/$name.log
CMD
tmux new-session -d -s "$name" "bash /root/eval/logs/$name.sh"
echo "started tmux session '$name'; log: /root/eval/logs/$name.log"
