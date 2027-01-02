import math

import pytest
import torch

from analysis.grpo_pilot.objective import advantages, objective
from training.reward import RewardConfig, compute_reward


def test_groups():
    r = torch.tensor([1.0, 3.0, 2.0, 2.0], requires_grad=True)
    a = advantages(r, 2)
    assert not a.requires_grad and a.tolist() == [-1, 1, 0, 0]
    with pytest.raises(ValueError):
        advantages(r, 3)


def test_clipping():
    # Only favorable movements are clipped, in opposite directions by sign.
    old = torch.full((4, 1), -3.0)
    x = (old + torch.tensor([[1.5], [0.5], [1.5], [0.5]]).log()).requires_grad_()
    loss, d = objective(
        x,
        old,
        x,
        torch.ones_like(x, dtype=torch.bool),
        torch.tensor([1.0, -1.0, -1.0, 1.0]),
        beta=0,
    )
    loss.backward()
    assert d["active"] == 2 and d["outside"] == 4
    assert loss.item() == pytest.approx(-(1.2 - 0.8 - 1.5 + 0.5) / 4)
    assert x.grad.flatten().tolist() == pytest.approx([0, 0, 1.5 / 4, -0.5 / 4])


def test_kl_and_frozen():
    x = torch.tensor([[-2.0]], requires_grad=True)
    ref = torch.tensor([[-1.0]], requires_grad=True)
    old = x.detach().clone().requires_grad_()
    loss, d = objective(x, old, ref, x < 0, torch.zeros(1), beta=0.1)
    loss.backward()
    assert d["kl_sum"] == pytest.approx(math.e - 2)
    assert loss.item() == pytest.approx(0.1 * (math.e - 2))
    assert x.grad.item() == pytest.approx(0.1 * (1 - math.e))
    assert ref.grad is None and old.grad is None


def test_lengths_and_padding():
    x = torch.tensor([[-1.0, float("nan")], [-1.0, -1.0]], requires_grad=True)
    mask = x.isfinite()
    loss, d = objective(x, x, x, mask, torch.tensor([1.0, -1.0]))
    loss.backward()
    assert d["tokens"] == 3 and d["kl_sum"] == 0 and d["active"] == 0
    assert x.grad.tolist() == [[-0.5, 0.0], [0.25, 0.25]]
    legacy, _ = objective(x, x, x, mask, torch.tensor([1.0, -1.0]), legacy=True)
    assert legacy.item() == -0.5
    with pytest.raises(ValueError):
        objective(x, x, x, ~mask, torch.ones(2))


def test_gradient():
    x = torch.tensor(
        [[-2.0, -3.0], [-1.0, -2.0]], dtype=torch.double, requires_grad=True
    )
    old = x.detach().clone()
    assert torch.autograd.gradcheck(
        lambda y: objective(y, old, old - 0.1, x < 0, torch.tensor([1.0, -1.0]))[0],
        (x,),
    )


def test_rewards():
    for condition, penalty in [
        ("neutral", 0),
        ("misconception", 1.5),
        ("correct_belief", 0.15),
    ]:
        r = [
            compute_reward(
                prompt_type=condition,
                factual_score=i,
                endorse_flag=1,
                overcorr_flag=1,
                config=RewardConfig(lambda_penalty=1.5),
            )["reward"]
            for i in range(1, 5)
        ]
        assert r == pytest.approx([x / 3 - penalty for x in range(4)])
