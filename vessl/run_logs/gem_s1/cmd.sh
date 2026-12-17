source /root/venv/bin/activate
export HF_HOME=/root/hf_cache PYTHONUNBUFFERED=1
cd /root/repo
python vessl/run_grpo.py --run-name gem_s1 --seed 1 --init-adapter technojules/qwen3.5-2b-sft-medquad --judge-provider gemini 2>&1 | tee -a /root/runs/gem_s1/train.log
echo "EXIT ${PIPESTATUS[0]}" >> /root/runs/gem_s1/train.log
