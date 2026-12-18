source /root/venv/bin/activate
export HF_HOME=/root/hf_cache PYTHONUNBUFFERED=1
cd /root/repo
python vessl/generate_eval.py --kind grpo --name grpo_nano_s1 --adapter /root/runs/nano_s1 --prompts paired 2>&1 | tee -a /root/eval/logs/ev_nano_s1_p.log
echo "EXIT ${PIPESTATUS[0]}" >> /root/eval/logs/ev_nano_s1_p.log
