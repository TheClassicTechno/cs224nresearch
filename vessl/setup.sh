#!/usr/bin/env bash
# Run INSIDE the VESSL workspace after every start/resume:  bash /root/repo/vessl/setup.sh
# /root is the cluster-storage volume, so the venv, HF cache and checkpoints survive a pause.
# The container's own disk is wiped on pause, which is why apt packages are reinstalled here.
set -euo pipefail

apt-get update -qq && apt-get install -y -qq tmux rsync >/dev/null || echo "WARN: apt install failed (tmux/rsync)"

if [ ! -x /root/venv/bin/python ]; then
  # Reuse the image's CUDA build of torch instead of downloading another one.
  python3 -m venv --system-site-packages /root/venv
fi
source /root/venv/bin/activate
pip install -q -U "transformers==5.19.0"  # same version as the existing 1,024-token generations
pip install -q -U accelerate peft datasets tqdm huggingface_hub \
  openai pydantic wandb python-dotenv "google-genai==1.66.0"  # same as the Mac that ran the evaluation judges
# The image's system cryptography lacks cffi, which breaks google-auth; install a private copy in the venv.
pip install -q --ignore-installed cryptography cffi
# Fast kernel for Qwen3.5's linear-attention layers; without it transformers falls back
# to the slow reference path (see rescore_outputs/generate_len1024_log.txt).
pip install -q flash-linear-attention || echo "WARN: flash-linear-attention failed to install; runs will be slower"

grep -q 'HF_HOME=/root/hf_cache' /root/.bashrc 2>/dev/null || cat >> /root/.bashrc <<'RC'
export HF_HOME=/root/hf_cache
export PYTHONUNBUFFERED=1
source /root/venv/bin/activate
RC

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
try:
    import fla; print("flash-linear-attention OK")
except Exception as e:
    print("flash-linear-attention missing:", e)
PY
echo "setup done"
