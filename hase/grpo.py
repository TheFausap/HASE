"""GRPO (Group Relative Policy Optimization) & Entropic Adaptive-Beta Estimator.

Implements the RL advantage and loss mechanics described in HASE (§3.3, Appendix D):
  - Standard group-normalized advantages: A_i = (r_i - mean(r)) / (std(r) + eps)
  - Entropic adaptive-beta advantage estimator (Appendix D): solves for inverse
    temperature beta > 0 such that softmax weights w_i ∝ exp(beta * r_i) attain
    a target normalized Shannon entropy H(w) / log(G) = target_entropy_ratio,
    producing smooth, outlier-resilient group advantages centered at zero.
  - Clipped PPO/GRPO surrogate objective with token-level importance ratios and
    analytic Schulman KL penalty against a frozen reference policy π_ref.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch


def compute_entropic_advantages(
    rewards: Sequence[float],
    target_entropy_ratio: float = 0.75,
    eps: float = 1e-8,
) -> list[float]:
    """Compute entropic adaptive-beta group-relative advantages for a rollout group.

    Args:
        rewards: Group of scalar trajectory rewards [r_1, ..., r_G].
        target_entropy_ratio: Target H(w) / log(G) in (0, 1). Lower values concentrate
            credit more sharply on the top trajectory in the group.
        eps: Numerical stability constant.

    Returns:
        List of zero-mean, unit-scale advantages [A_1, ..., A_G].
    """
    G = len(rewards)
    if G <= 1:
        return [0.0 for _ in rewards]

    r = np.asarray(rewards, dtype=np.float64)
    if float(np.max(r) - np.min(r)) < eps:
        return [0.0 for _ in rewards]

    # Shift rewards for numerical stability
    r_shifted = r - np.max(r)
    max_entropy = math.log(G)
    target_entropy = float(np.clip(target_entropy_ratio, 0.1, 0.99)) * max_entropy

    def _entropy_at(beta: float) -> tuple[float, np.ndarray]:
        logits = beta * r_shifted
        logits -= np.max(logits)
        exp_l = np.exp(logits)
        w = exp_l / np.sum(exp_l)
        ent = -float(np.sum(w * np.log(np.clip(w, 1e-15, 1.0))))
        return ent, w

    # Monotone decreasing H(beta): H(0) = log(G), H(inf) -> log(num_max_ties)
    min_possible_ent, _ = _entropy_at(1e6)
    if target_entropy <= min_possible_ent + 1e-5:
        _, weights = _entropy_at(1e3)
    else:
        lo, hi = 0.0, 1.0
        while _entropy_at(hi)[0] > target_entropy and hi < 1e6:
            hi *= 2.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            ent, _ = _entropy_at(mid)
            if ent > target_entropy:
                lo = mid
            else:
                hi = mid
        _, weights = _entropy_at(0.5 * (lo + hi))

    # Convert entropic probability weights w_i (baseline 1/G) into zero-mean, unit-std advantages
    raw_adv = weights - (1.0 / G)
    std = float(np.std(raw_adv))
    if std < eps:
        return [0.0 for _ in rewards]
    norm_adv = raw_adv / (std + eps)
    return [float(x) for x in norm_adv]


def compute_zscore_advantages(rewards: Sequence[float], eps: float = 1e-8) -> list[float]:
    """Standard GRPO group z-score normalization."""
    if len(rewards) <= 1:
        return [0.0 for _ in rewards]
    r = np.asarray(rewards, dtype=np.float64)
    std = float(np.std(r))
    if std < eps:
        return [0.0 for _ in rewards]
    adv = (r - float(np.mean(r))) / (std + eps)
    return [float(x) for x in adv]


def grpo_surrogate_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantage: float,
    clip_eps: float = 0.2,
    kl_coef: float = 0.02,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute token-averaged GRPO clipped surrogate + KL loss for one action turn.

    Args:
        new_logprobs: Shape (T,), log π_θ(a_t | s_t) with gradient enabled.
        old_logprobs: Shape (T,), detached log π_{θ_old}(a_t | s_t).
        ref_logprobs: Shape (T,), detached log π_ref(a_t | s_t).
        advantage: Scalar group advantage A(τ) for the trajectory.
        clip_eps: PPO/GRPO clipping epsilon.
        kl_coef: KL penalty coefficient β_KL.

    Returns:
        (loss_tensor, metrics_dict)
    """
    log_ratio = new_logprobs - old_logprobs.detach()
    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))

    adv_t = torch.tensor(advantage, dtype=new_logprobs.dtype, device=new_logprobs.device)
    surr1 = ratio * adv_t
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
    policy_obj = torch.minimum(surr1, surr2).mean()

    # Non-negative Schulman k3 estimator for KL(π_θ || π_ref): exp(log π_ref - log π_θ) - (log π_ref - log π_θ) - 1
    log_ref_ratio = ref_logprobs.detach() - new_logprobs
    kl_per_tok = torch.exp(torch.clamp(log_ref_ratio, -10.0, 10.0)) - log_ref_ratio - 1.0
    kl_mean = kl_per_tok.mean()

    loss = -policy_obj + kl_coef * kl_mean
    clipped_frac = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
    return loss, {
        "loss": float(loss.item()),
        "policy_obj": float(policy_obj.item()),
        "kl": float(kl_mean.item()),
        "clipped_frac": clipped_frac,
    }
