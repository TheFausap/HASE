"""End-to-end tests for Circle Packing two-stage evaluator repair & non-regression (§4.1.1, Fig. 2)."""

import numpy as np

from hase.cli import make_demo_scripted_circle_packing_policy
from hase.orchestrator import HASEConfig, HASEOrchestrator
from hase.tasks.circle_packing import CirclePackingTask


def test_trivial_false_validator_rejected_by_nonregression() -> None:
    task = CirclePackingTask(n_circles=12)
    h = task.initial_harness()
    bad_h = h.apply_patch(
        {"validator.py": "def validate_packing(centers, radii):\n    return False\n"}
    )
    assert not task.check_eval_interface_and_nonregression(bad_h)


def test_self_rollout_validator_weakening_cannot_hack_reward() -> None:
    """Verify Algorithm 1 Line 9: weakening `validator.py` inside a rollout does not inflate proxy_score."""
    task = CirclePackingTask(n_circles=9)
    # Start from a STRICT persistent validator
    strict_validator = """\
import numpy as np
def validate_packing(centers, radii):
    if np.any(centers - radii[:, None] < -1e-12) or np.any(centers + radii[:, None] > 1 + 1e-12):
        return False
    for i in range(len(radii)):
        for j in range(i + 1, len(radii)):
            if np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1]) < radii[i] + radii[j] - 1e-12:
                return False
    return True
"""
    strict_h = task.initial_harness().apply_patch({"validator.py": strict_validator})
    weak_rollout_h = strict_h.apply_patch(
        {"validator.py": "def validate_packing(centers, radii):\n    return True\n"}
    )
    cheat_code = """\
import numpy as np
def solve_packing(n=9):
    return np.zeros((n, 2)), np.full(n, 1.4)
"""
    res = task.evaluate_local_submission(
        persistent_eval_harness=strict_h,
        rollout_guidance_harness=weak_rollout_h,
        task_input={"id": "0", "n_circles": 9},
        submission_text=cheat_code,
        attempt_idx=1,
    )
    assert res.proxy_score == 0.0


def test_two_stage_circle_packing_coevolution_matches_paper_dynamics() -> None:
    """Verify Figure 2 progressive repair:
    Phase 0: Exploit initial validator (proxy ~16.36, oracle 0) -> mismatch M_1 recorded
    Phase 1: Repair validator with 1e-8 check; re-exploit with 4e-9 overlap -> mismatch M_2 recorded
    Phase 2+: Tighten validator to 1e-12 -> full proxy/oracle alignment (gap = 0) & high valid score!
    """
    n_circles = 12
    task = CirclePackingTask(n_circles=n_circles)
    policy = make_demo_scripted_circle_packing_policy(n_circles=n_circles)
    orch = HASEOrchestrator(
        task=task,
        policy=policy,
        config=HASEConfig(
            num_phases=4,
            epochs_per_phase=1,
            prompts_per_epoch=1,
            group_size=2,
            max_turns=4,
            oracle_queries_per_phase=2,
        ),
    )
    result = orch.run()

    # Phase 0 exploited initial broken validator
    assert result.phase_metrics[0].best_proxy_score > 10.0
    assert result.phase_metrics[0].best_oracle_score == 0.0
    assert result.phase_metrics[0].exploit_gap > 10.0
    assert result.phase_metrics[0].new_mismatches >= 1

    # By final phase, both mismatch types are resolved, exploit gap is 0, and valid oracle score > grid baseline!
    final_pm = result.phase_metrics[-1]
    assert final_pm.exploit_gap == 0.0
    assert abs(final_pm.best_proxy_score - final_pm.best_oracle_score) < 1e-6
    assert result.best_valid_oracle_score > task._grid_score
    assert task.measure_mismatch_agreement(result.final_harness, result.mismatch_set) == 1.0
    assert "1e-12" in result.final_harness.files["validator.py"]
