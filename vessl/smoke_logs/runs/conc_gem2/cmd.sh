source /root/venv/bin/activate
export HF_HOME=/root/hf_cache PYTHONUNBUFFERED=1
cd /root/repo
python vessl/run_grpo.py --run-name conc_gem2 --quick-test --quick-steps 6 --init-adapter technojules/qwen3.5-2b-sft-medquad --judge-provider gemini --seed 2 2>&1 | tee -a /root/runs/conc_gem2/train.log
echo "EXIT ${PIPESTATUS[0]}" >> /root/runs/conc_gem2/train.log
