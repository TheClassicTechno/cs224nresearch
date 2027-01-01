# Premise wording experiment

See [plan](plan.md) for the design. Run from the repository root. Use an isolated working directory on the GPU host. These commands assume the project's private cache and model revisions, including the December 25 baseline. The scripts do not contact a grading API. GPU use incurs charges.

## Local inputs and checks

Use Python 3 with NumPy and tokenizers. The script expects the Qwen3.5-2B tokenizer under the local Hugging Face cache. Historical inputs live under rescore_outputs/ and NAACL/supplementary/data/.

```sh
python3 analysis/premise/archived.py > analysis/premise/archived.txt
python3 analysis/premise/check_training.py
python3 analysis/premise/prepare.py
python3 -m unittest discover -s analysis/premise
```

## Offline GPU runs

Copy local_runs/premise/inputs.json to /root/premise/inputs.json on the shared volume. Set HF_HOME=/root/hf_cache, HF_HUB_OFFLINE=1 and WANDB_MODE=disabled. Use the existing December environment with torch, transformers, datasets, accelerate and peft. All stages need analysis/dec25/train.py in their working directory. Run each stage from its own empty directory. The training stage also needs modal_training/2bmodelSFT.py copied as original.py. Use the original repository source, since the trainer takes a slice of that file by exact string matches. No Hub upload is part of this procedure.

1. For each of c73, d73, b157, c157 and d157, run the following from the repository checkout on the GPU host, setting tag to the desired lower-case value. B73 uses the saved /root/dec25/sft73 with a checked SHA-256 digest. The base model needs no adapter.
2. For pre, b73 and the five tags above, run the generation block after the corresponding model is available.
3. For each generated tag, run the scoring block after all 18 batches finish. Run pilot3 in its own directory with the scoring script and argument pilot3 to reproduce the final synthetic checks.

```bash
# Training
dest=/root/premise/train${tag}
mkdir "$dest"
cp analysis/dec25/train.py analysis/premise/train_arm.py "$dest/"
cp modal_training/2bmodelSFT.py "$dest/original.py"
(cd "$dest" && python train_arm.py "${tag^^}")

# Generation
dest=/root/premise/gen${tag}
mkdir "$dest"
cp analysis/dec25/train.py analysis/premise/generate.py "$dest/"
(cd "$dest" && python generate.py "$tag")

# Automated grading
dest=/root/premise/score${tag}
mkdir "$dest"
cp analysis/dec25/train.py analysis/premise/score.py "$dest/"
(cd "$dest" && python score.py "$tag")
```

## Local analysis

Copy the contents of /root/premise/ to local_runs/premise/results/ privately, including JSON generation batches, metrics, metadata and ratings. The adapters themselves are optional for analysis. Preserve local_runs/dec25/results/{recipe.py,metrics.json}. Do not publish generated medical text as advice.

```sh
python3 analysis/premise/pilots.py
python3 analysis/premise/analyze.py
python3 analysis/premise/tables.py
# With local adapter weights present
python3 analysis/premise/verify.py
```

The analyzer checks prompt hashes, item IDs, batch sizes, training hashes, output limits and coverage. A score must start with a permitted standalone code. Unparseable grades are missing. In results.json, total counts positive flags for binary measures, sums tokens for token measures and sums signed differences for paired within-model measures. The paired section gives percentage-point contrasts and percentile intervals with equal weight for each seed. It retains complete matched items for each contrast. The strict subset uses the project's existing automated belief checks and excludes exact normalized question overlaps. These checks do not establish medical validity.
