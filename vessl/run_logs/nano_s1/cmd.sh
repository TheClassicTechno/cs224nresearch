source /root/venv/bin/activate
export HF_HOME=/root/hf_cache PYTHONUNBUFFERED=1
cd /root/repo
python vessl/run_grpo.py --run-name nano_s1 --seed 1 --init-adapter technojules/qwen3.5-2b-sft-medquad --judge-provider openai --judge-model gpt-5.4-nano-2026-03-17 2>&1 | tee -a /root/runs/nano_s1/train.log
echo "EXIT ${PIPESTATUS[0]}" >> /root/runs/nano_s1/train.log
