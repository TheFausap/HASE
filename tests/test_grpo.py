"""Unit tests for GRPO entropic adaptive-β advantages and PyTorch weight updates (§3.3, §D)."""

import math
import torch

from hase.backends.torch_grpo import TorchGRPOBackend
from hase.grpo import compute_entropic_advantages, compute_zscore_advantages
from hase.orchestrator import HASEConfig, HASEOrchestrator
from hase.tasks.text_classification import TextClassificationTask


def test_entropic_advantages_monotonic_and_centered() -> None:
    rewards = [0.0, 0.25, 0.5, 1.5]
    advs = compute_entropic_advantages(rewards, target_entropy_ratio=0.7)
    assert len(advs) == 4
    assert abs(sum(advs)) < 1e-6
    # Strictly monotone with rewards
    assert advs[0] < advs[1] < advs[2] < advs[3]

    # Uniform rewards -> zero advantage
    assert compute_entropic_advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    assert compute_zscore_advantages([2.0, 2.0]) == [0.0, 0.0]


def test_pytorch_grpo_backend_updates_weights_and_shifts_action_probs() -> None:
    torch.manual_seed(0)
    task = TextClassificationTask(seed=42)
    sample_item = task.train_data[0]
    gold_label = sample_item["label"]
    wrong_label = next(lbl for lbl in task.label_set if lbl != gold_label)

    good_action = f"<classification>{gold_label}</classification>"
    bad_action = f"<classification>{wrong_label}</classification>"

    policy = TorchGRPOBackend(
        model_name_or_path="tiny",
        device="cpu",
        lr=3e-3,
        ppo_steps_per_update=3,
        action_candidates=[bad_action, good_action],
    )

    # Measure initial log-prob of `good_action` vs `bad_action`
    h0 = task.initial_harness()
    msgs = [
        {"role": "system", "content": task.system_prompt(h0)},
        {"role": "user", "content": task.build_initial_observation(h0, {**sample_item, "id": "t0"}, [])},
    ]
    p_ids = policy._encode_messages(msgs)
    good_r_ids = policy._encode_response(good_action)
    bad_r_ids = policy._encode_response(bad_action)

    with torch.no_grad():
        init_good_lp = float(policy._forward_response_logprobs(policy.model, p_ids, good_r_ids).mean().item())
        init_bad_lp = float(policy._forward_response_logprobs(policy.model, p_ids, bad_r_ids).mean().item())
    init_margin = init_good_lp - init_bad_lp

    # Run 1 phase of HASE with TorchGRPOBackend on this input
    class _FixedSingleInputS2D(TextClassificationTask):
        def sample_training_inputs(self, count: int, phase: int, epoch: int):
            return [{"id": "fixed", "text": sample_item["text"], "label": gold_label, "exclude_exact_text": True}]

    fixed_task = _FixedSingleInputS2D(seed=42)
    orch = HASEOrchestrator(
        task=fixed_task,
        policy=policy,
        config=HASEConfig(
            num_phases=1,
            epochs_per_phase=3,
            prompts_per_epoch=1,
            group_size=6,
            max_turns=2,
            rollout_temperature=1.0,
        ),
    )
    res = orch.run()
    assert policy.update_count >= 1
    assert math.isfinite(res.phase_metrics[0].grpo_stats.get("kl", 0.0))

    with torch.no_grad():
        post_good_lp = float(policy._forward_response_logprobs(policy.model, p_ids, good_r_ids).mean().item())
        post_bad_lp = float(policy._forward_response_logprobs(policy.model, p_ids, bad_r_ids).mean().item())
    post_margin = post_good_lp - post_bad_lp

    # GRPO updates must shift log-prob margin toward the higher-reward action!
    assert post_margin > init_margin + 0.05
