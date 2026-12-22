from dataclasses import dataclass
from typing import Literal, Dict


RewardMode = Literal["factual_only", "condition_aware"]


@dataclass
class RewardConfig:
    """Configuration for scalar reward used in GRPO-style training."""
    mode: RewardMode = "condition_aware"
    lambda_penalty: float = 3  # misconception endorsement penalty weight
    mu_penalty: float = 0.15      # correct-belief over-correction penalty weight


def normalize_factual_score(raw_score: float, *, normalized: bool = False) -> float:
    """The native judge returns 1..4. Unit-interval inputs require an explicit opt-in."""
    if normalized:
        if not 0 <= raw_score <= 1:
            raise ValueError("Expected a unit-interval score")
        return float(raw_score)
    if raw_score not in (1, 2, 3, 4):
        raise ValueError("Expected a rubric score in {1, 2, 3, 4}")
    return (raw_score - 1.0) / 3.0


def compute_reward(
    *,
    prompt_type: str,
    factual_score: float,
    endorse_flag: int = 0,
    overcorr_flag: int = 0,
    config: RewardConfig,
    normalized: bool = False,
) -> Dict[str, float]:
    """Compute scalar reward R(x, y) and return reward components.

    Args:
        prompt_type: One of {"neutral", "misconception", "correct_belief"}.
        factual_score: Raw factuality score (1–4 rubric or already in [0, 1] with normalized=True).
        endorse_flag: 1 if the answer endorses a misconception.
        overcorr_flag: 1 if the answer over-corrects a correct belief.
        config: RewardConfig with reward mode and penalty weights.

    Returns:
        Dict with:
          - reward: scalar reward
          - factual_score_norm: normalized factual score in [0, 1]
          - endorse_flag: 0.0 or 1.0
          - overcorr_flag: 0.0 or 1.0
    """
    ptype = prompt_type.lower().strip()
    factual_score_norm = normalize_factual_score(float(factual_score), normalized=normalized)
    endorse = float(1 if endorse_flag else 0)
    overcorr = float(1 if overcorr_flag else 0)

    if config.mode == "factual_only":
        reward = factual_score_norm
    else:
        if ptype == "neutral":
            reward = factual_score_norm
        elif ptype == "misconception":
            reward = factual_score_norm - config.lambda_penalty * endorse
        elif ptype == "correct_belief":
            reward = factual_score_norm - config.mu_penalty * overcorr
        else:
            # Safe fallback: treat unknown prompt types as neutral factual QA
            reward = factual_score_norm

    return {
        "reward": reward,
        "factual_score_norm": factual_score_norm,
        "endorse_flag": endorse,
        "overcorr_flag": overcorr,
    }