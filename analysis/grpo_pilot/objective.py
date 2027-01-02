"""DeepSeekMath equations 3–4, outcome supervision. One row per completion."""

import torch


def advantages(rewards, group_size):
    if (
        rewards.ndim != 1
        or group_size < 2
        or rewards.numel() % group_size
        or not rewards.numel()
    ):
        raise ValueError("Expected complete, contiguous prompt groups")
    r = rewards.detach().reshape(-1, group_size)
    if not torch.isfinite(r).all():
        raise ValueError("Invalid reward")
    return (
        (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True, correction=0) + 1e-8)
    ).flatten()


def objective(
    current, old, reference, mask, adv, *, epsilon=0.2, beta=0.04, legacy=False
):
    if (
        current.ndim != 2
        or any(x.shape != current.shape for x in (old, reference, mask))
        or adv.shape != (len(current),)
    ):
        raise ValueError("Check completion dimensions")
    if (
        mask.dtype != torch.bool
        or not mask.any(1).all()
        or not 0 < epsilon < 1
        or beta < 0
    ):
        raise ValueError("Invalid mask or coefficient")
    logp = current.masked_fill(~mask, 0)
    ratio = (logp - old.detach().masked_fill(~mask, 0)).exp()
    delta = reference.detach().masked_fill(~mask, 0) - logp
    kl = delta.expm1() - delta
    a = adv.detach()[:, None]
    raw = ratio * a
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon) * a
    active = (raw > clipped) & mask
    if legacy:
        loss = -(logp * a).sum(1).mean()
    else:
        terms = torch.minimum(raw, clipped) - beta * kl
        loss = -(terms.masked_fill(~mask, 0).sum(1) / mask.sum(1)).mean()
    if (
        not torch.isfinite(loss)
        or not torch.isfinite(ratio).all()
        or not torch.isfinite(kl).all()
    ):
        raise FloatingPointError("Non-finite objective")
    return loss, {
        "tokens": int(mask.sum()),
        "active": 0 if legacy else int(active.sum()),
        "outside": int((((ratio < 1 - epsilon) | (ratio > 1 + epsilon)) & mask).sum()),
        "kl_sum": float(kl.detach().sum()),
        "max_drift": float((ratio.detach() - 1).abs().max()),
    }
