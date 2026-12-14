source /root/venv/bin/activate
export HF_HOME=/root/hf_cache PYTHONUNBUFFERED=1
cd /root/repo
python vessl/run_grpo.py --run-name conc_gem1 --quick-test --quick-steps 6 --init-adapter technojules/qwen3.5-2b-sft-medquad --judge-provider gemini --seed 1 2>&1 | tee -a /root/runs/conc_gem1/train.log
echo "EXIT ${PIPESTATUS[0]}" >> /root/runs/conc_gem1/train.log
