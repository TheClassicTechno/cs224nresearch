# Running Option A GRPO on VESSL Cloud ($200 credit)

## Facts that drive the plan (docs.cloud.vessl.ai, checked 2026-12-13)
- No A10G/L4. Cheapest GPU: **A100 SXM 80GB, $1.77/h** (`a100-sxm-1`). L40S 48GB $1.80/h, H100 $3.57/h.
  $200 ≈ **113 A100-hours**. Top-ups are $20 minimum and the credits are non-refundable.
- **Pause** stops billing (`vesslctl workspace pause <slug>`). The container disk is wiped when the workspace stops;
  only **Cluster storage** persists ($0.20/GiB/month). Mount it at `/root`.
- When credits hit zero, workspaces pause immediately and are **deleted after 24 h** unless you top up.
- No documented max runtime, so the 24-h Modal timeout problem goes away.

## Account state (checked 2026-12-13)
- Logged in: org `JuliResearch`, team `Default`; balance $200.00.
- SSH key registered: `mac-ed25519` = `sshkey-4x4axne1tyon` (~/.ssh/id_ed25519).
- Usable GPUs for this org: A100 x1 (`resourcespec-a100x1`) and L40S x1 (`resourcespec-eaac8rxxpz6j`) on `cluster-betelgeuse`,
  both **"unavailable"** at check time. H100 (`cluster-capella`) and H200 show availability but `USABLE=false` for this org.
- No Cluster storage exists yet (only an empty object storage). Create one with `vesslctl storage create` when a GPU is free.

## One-time setup
1. `vesslctl auth login` (browser)  → pick org/team.
2. `vesslctl ssh-key add --name mac-ed25519 --public-key-file ~/.ssh/id_ed25519.pub`
3. `vesslctl cluster list ; vesslctl resource-spec list --usable-only`
4. Cluster-storage volume (~50 GiB is plenty: 2B model + adapters + venv): console → Volumes → Create
   (Cluster storage, same cluster as the A100 spec). The volume CLI needs a storage slug and team; see `vesslctl storage list`.
5. Create the workspace (billing starts here):
   ```
   vesslctl workspace create --name grpo-a100 --cluster <cluster> --resource-spec a100-sxm-1 \
     --image quay.io/vessl-ai/torch:2.9.1-cuda13.0.1-py3.13-slim \
     --ssh-key <key-slug> --cluster-volume <volume-slug>:/root
   ```
6. Connect tab → "SSH host setup for VS Code" → paste into `~/.ssh/config`, renaming `Host` to `vessl-grpo`
   and setting `IdentityFile ~/.ssh/id_ed25519`. Host/port can change after pause/resume, so recheck them then.
7. VS Code: Remote-SSH: Connect to Host… → `vessl-grpo`.

## Every session
```
bash vessl/sync.sh                        # Mac: push training/ + vessl/ + .env
ssh vessl-grpo 'bash /root/repo/vessl/setup.sh'   # after every start/resume
ssh vessl-grpo 'bash /root/repo/vessl/launch.sh smoke --quick-test'
ssh vessl-grpo 'tail -f /root/runs/smoke/train.log'
vesslctl workspace pause <slug>           # ALWAYS when idle: ~$42/day otherwise
```

## Measured cost (smoke test 2026-12-13, vessl/smoke_logs/timing.txt)
- 1 run alone: 91 s/step → 900 steps ≈ 22.6 h ≈ $40.
- 3 runs at once: 158 s/step each (1.72× throughput) → three 900-step runs ≈ 39.5 h ≈ $70 total.
- So 4 Qwen runs ≈ $95–110 of A100 time, plus evaluation generation. The whole smoke test cost $3.13.
- `gpt-5-nano-2025-08-07` and `gpt-5-2025-08-07` are retired (404). The R-Nano arm uses `gpt-5.4-nano-2026-03-17`
  (pre-registration D8); `--judge-model` is required for `--judge-provider openai`.

## Option A runs (docs/2026-12-13-option-a-preregistration.md, decisions D1–D9)
```
# 4 runs: 2 arms x seeds 1, 2, same A100 (D6). Outputs persist in /root/runs (cluster storage).
INIT="--init-adapter technojules/qwen3.5-2b-sft-medquad"
for S in 1 2; do
  bash /root/repo/vessl/launch.sh nano_s$S --seed $S $INIT --judge-provider openai --judge-model gpt-5.4-nano-2026-03-17
  bash /root/repo/vessl/launch.sh gem_s$S  --seed $S $INIT --judge-provider gemini
done
```
Check the log for `Init adapter check: ... min_cos` (must be > 0.999). The run stops if it isn't.

## Evaluation generation (pre-registration Amendment E1)
```
# SFT (regenerated here, loaded like the GRPO starting point) and each GRPO run, eval set + paired rewrites
bash /root/repo/vessl/launch_eval.sh ev_sft      --kind sft --name sft_2b_vessl --prompts eval
bash /root/repo/vessl/launch_eval.sh ev_sft_p    --kind sft --name sft_2b_vessl --prompts paired
bash /root/repo/vessl/launch_eval.sh ev_nano_s1  --kind grpo --name grpo_nano_s1 --adapter /root/runs/nano_s1 --prompts eval
bash /root/repo/vessl/launch_eval.sh ev_nano_s1p --kind grpo --name grpo_nano_s1 --adapter /root/runs/nano_s1 --prompts paired
# ... same for nano_s2, gem_s1, gem_s2. Smoke test: add --max-examples 16.
```
Outputs land in `/root/eval/` (cluster storage). A restarted job resumes at the next batch. On the Mac:
`ssh vessl-grpo 'cd /root/eval && tar -czf - *.json' | tar -xzf - -C rescore_outputs`, then
`python analysis/paired_merge.py --suffix _len1024 --models <names> --judges <judges>` and
`python analysis/rescore_judge.py --models <tags> --judges <judge>` (one OpenAI judge per call).
