source /root/venv/bin/activate
export HF_HOME=/root/hf_cache PYTHONUNBUFFERED=1
cd /root/repo
python vessl/generate_eval.py --kind grpo --name grpo_gem_s3 --adapter /root/runs/gem_s3 --prompts paired 2>&1 | tee -a /root/eval/logs/ev_gem_s3_p.log
echo "EXIT ${PIPESTATUS[0]}" >> /root/eval/logs/ev_gem_s3_p.log
