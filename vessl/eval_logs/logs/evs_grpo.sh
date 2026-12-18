source /root/venv/bin/activate
export HF_HOME=/root/hf_cache PYTHONUNBUFFERED=1
cd /root/repo
python vessl/generate_eval.py --kind grpo --name smoke_grpo --adapter /root/runs/smoke_nano54 --prompts paired --max-examples 24 2>&1 | tee -a /root/eval/logs/evs_grpo.log
echo "EXIT ${PIPESTATUS[0]}" >> /root/eval/logs/evs_grpo.log
