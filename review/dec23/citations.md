# Primary source checks

All 23 citation keys occur in both the initial paper and bibliography. These checks cover the sources used in the text. A paper's own claims and the study's cached model judgments remain distinct kinds of evidence.

## Survey of eight papers

- [SycEval](https://arxiv.org/pdf/2502.08177) reports the MedQuAD human check on 20 items. The v4 byline includes Sonnet Xu and Vasiliki Bikia and spells the third author Ank Agarwal.
- [Cancer-Myth](https://arxiv.org/pdf/2504.11373) reports 71.1% agreement on three levels, and 80% identification with a 41% false alarm rate for the prompted setting. Distinguish identification from the full correction criterion.
- [MedPRESS](https://arxiv.org/pdf/2608.02520) table 17 compares Qwen3-32B and Llama-3.3-70B on the same outputs. This contradicts the original negative claim in the introduction. Fleiss kappa .837 covers humans and the automated judge together. The 512-token setting increases to 4,096 for reasoning.
- [Patient beliefs](https://arxiv.org/pdf/2610.34013) uses matching and reports 1,536 generated tokens for the answering model. The simulated patient has a separate budget.
- [Ping et al.](https://aclanthology.org/2026.findings-emnlp.1558/) report nearly three times the frequency in challenge trials. The 4,096-token setting has an 8,192 exception for GPT-OSS-120B. That result cannot establish a multiplier for this study.
- [SycoEval-EM](https://arxiv.org/pdf/2601.16529) reports two clinician versus panel kappas on acquiescence. The v4 byline adds Sun-ha Hong, Brian Suffoletto and David Kim after Austin Schoeffler.
- [Chen et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12534679/) report 98% human versus judge agreement. This is raw agreement, distinct from kappa.
- [EchoBench](https://arxiv.org/pdf/2509.20146) uses answer extraction and option matching. The extraction model is not a free-text correctness judge.

## Other sources

- [Perez](https://arxiv.org/pdf/2212.09251), [Sharma](https://arxiv.org/pdf/2310.13548) and [Wei](https://arxiv.org/pdf/2308.03958) support the discussion of stated views, human preferences and synthetic training. Avoid attributing every instance of sycophancy to one cause. Sharma appeared at ICLR 2024.
- [Zheng](https://arxiv.org/pdf/2306.05685) and [Feuer](https://openreview.net/pdf?id=MzHNftnAM1) discuss general chat agreement and style bias in specific benchmarks. Avoid universal claims of bias.
- [Li](https://arxiv.org/pdf/2605.25273) covers 134 studies. [Philipp](https://arxiv.org/pdf/2607.01103) reports nine evaluators, self-preference in four of five models, and the names Johanna Engelhard and Sebastian Loens in v3.
- [Zhang](https://arxiv.org/pdf/2604.24074) reports a maximum 24.2-point prompt effect on HarmBench. [Han and Kim](https://arxiv.org/pdf/2611.04090) report a median kappa of .22 on 4,000 battles. [Kohli](https://arxiv.org/pdf/2605.29800) studies correlated panel errors. These do not adjudicate the medical answers.
- [MedQuAD](https://doi.org/10.1186/s12859-019-3119-4), [LoRA](https://arxiv.org/pdf/2106.09685) and [DeepSeekMath](https://arxiv.org/pdf/2402.03300) give dataset and method provenance. The local loss differs from the original GRPO objective.
- [Holm](https://www.jstor.org/stable/4615733) and [Cameron and Miller](https://doi.org/10.3368/jhr.50.2.317) cover multiplicity adjustment and clustered inference. The exact sampling and tail conventions are specific to the local implementation.
