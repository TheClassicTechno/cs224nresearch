"""Produce a paired run manifest and a historical runtime projection. No launches."""
from pathlib import Path
import json,re,hashlib
ROOT=Path(__file__).resolve().parents[1]
def manifest():
    rows=[]
    for seed in (1,2,3):
        for tag,provider in [('nano','openai'),('gem','gemini')]:
            name=f'{tag}_s{seed}'
            log=(ROOT/f'vessl/run_logs/{name}/train.log').read_text()
            stamp=re.findall(r'900/900 \[(\d+:\d+:\d+)',log)[-1]
            h,m,s=map(int,stamp.split(':'))
            args=['python','vessl/run_grpo.py','--run-name','corrected_v1_'+name,'--seed',str(seed),'--init-adapter','technojules/qwen3.5-2b-sft-medquad','--judge-provider',provider,'--steps','900']
            if tag=='nano':args.extend(['--judge-model','gpt-5.4-nano-2026-03-17'])
            rows.append(dict(arguments=args,historical_seconds=h*3600+m*60+s))
    return dict(status='planned',files={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['training/reward.py','training/grpo_lora_train.py','training/response_scorer.py','training/judge_prompts.py','vessl/run_grpo.py']},runs=rows)
if __name__=='__main__':print(json.dumps(manifest(),indent=2))
