source /root/venv/bin/activate
export HF_HOME=/root/hf_cache PYTHONUNBUFFERED=1
cd /root/repo
python vessl/generate_eval.py --kind sft --name smoke_sft --prompts eval --max-examples 24 2>&1 | tee -a /root/eval/logs/evs_sft.log
echo "EXIT ${PIPESTATUS[0]}" >> /root/eval/logs/evs_sft.log
