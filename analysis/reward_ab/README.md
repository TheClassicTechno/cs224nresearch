# Reward mapping audit and targeted training

See the [dated plan](PLAN.md), its [local checksum](LOCK.txt) and the [findings](RESULTS.md). The checksum records what was written locally before data extraction. It provides no independent timestamp. No human annotations or external judge calls.

## Reproduce A

From the repository root with Python, NumPy, pytest and the repository's Git history:

```sh
tail -1 analysis/reward_ab/LOCK.txt | shasum -a 256 -c -
python3 analysis/reward_ab/history.py
python3 -m pytest -q analysis/reward_ab/test_audit.py
```

[marginals.json](marginals.json) contains histograms of step-by-condition cells. Each row holds condition, number of responses (4 or 8), sum of historical factual rewards in thirds, count of applicable penalty flags, and multiplicity. Each run includes the SHA-256 of its source W&B file. [bounds.json](bounds.json) reports separate extrema for each quantity. The summaries use the penalty flag for that condition only. The neutral flag entry is a structural zero. To audit private source files, place the six .wandb files under local_runs/reward_ab/results/run-*/ with original directory names from vessl/run_logs/*/train.log. Use wandb 0.19.11 to run extract.py, then run history.py --extract. This checks each history, including step numbers, zero failed groups, condition means, both progress entries and aggregate rewards.

The tests compare all 8,448 ordered grade/flag groups against both versions of the reward code and independently enumerate pairs of unordered groups. A response is counted once for each generation, including repeated text. The extrema describe possible exact arithmetic signs, not float32 rounding noise. 'groups_changed' counts changes to centered rewards, not necessarily changes after scaling by the standard deviation. 'positive_to_nonpositive' includes ties. The two strict reversal directions have separate upper bounds that usually cannot both be attained at once.

## Reproduce B

From the root, run `python3 analysis/reward_ab/paired_results.py` to recheck telemetry and compute the paired effects. Rebuilding requires the training split at NAACL/supplementary/data/medquad_belief_train.jsonl. Keep generated token files private.

For a fresh GPU replication, use a new empty work directory in the same offline environment as analysis/grpo_pilot. Copy analysis/reward_ab/paired.py, analysis/grpo_pilot/objective.py, analysis/dec25/train.py, training/reward.py and analysis/premise/score.py into it. Use the original cached model snapshots and dataset with HF_HUB_OFFLINE=1. Run `python paired.py`. The script checks the parent adapter hash and data digest, saves tokens and marks, and runs the selected groups. Sampling uses six batches of 16 prompts and seeds 20270102 plus each starting offset. Relative to the previous pilot, the comparison uses one prompt per independent optimization step. The same-mapping replay asserts identical updated weights. The first selected group also receives a direct backward pass to check gradient agreement. Results can differ on regeneration due to GPU numerical variation. To import raw logs and verify the 384 token hashes and lengths, use `python3 analysis/reward_ab/paired_results.py /path/to/workdir` in a separate checkout since that refreshes the saved telemetry.
