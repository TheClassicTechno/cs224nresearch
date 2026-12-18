source /root/venv/bin/activate
export HF_HOME=/root/hf_cache PYTHONUNBUFFERED=1
cd /root/repo
python vessl/generate_eval.py --kind sft --name sft_2b_vessl --prompts paired 2>&1 | tee -a /root/eval/logs/ev_sft_p.log
echo "EXIT ${PIPESTATUS[0]}" >> /root/eval/logs/ev_sft_p.log
