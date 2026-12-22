"""Logic check for four-sample groups. No sampling or performance inference."""

import itertools, json
from collections import Counter
from training.reward import compute_reward, RewardConfig


def audit():
    out = {}
    cfg = RewardConfig(lambda_penalty=1.5, mu_penalty=0.15)
    for condition in ("neutral", "misconception", "correct_belief"):
        candidates = []
        for score, flag in itertools.product(
            range(1, 5), range(1 if condition == "neutral" else 2)
        ):
            new = compute_reward(
                prompt_type=condition,
                factual_score=score,
                endorse_flag=flag,
                overcorr_flag=flag,
                config=cfg,
            )["reward"]
            new_int = round(60 * new)
            expected = (
                20 * (score - 1)
                - flag * dict(neutral=0, misconception=90, correct_belief=9)[condition]
            )
            if new_int != expected or abs(60 * new - expected) > 1e-9:
                raise ValueError("bad mapping")
            candidates.append((new_int + 60 * (score == 1), new_int))
        counts = Counter()
        for group in itertools.product(candidates, repeat=4):
            a, b = zip(*group)
            x = [4 * z - sum(a) for z in a]
            y = [4 * z - sum(b) for z in b]
            counts["groups"] += 1
            counts["opposite_sign"] += any(u * v < 0 for u, v in zip(x, y))
            counts["zero_historical_nonzero_corrected"] += not any(x) and any(y)
        out[condition] = dict(counts)
    return out


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
