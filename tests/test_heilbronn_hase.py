"""End-to-end tests for Heilbronn Triangles evaluator repair & FULL vs FREEZE co-evolution (§4.1.2, Fig. 3 & Fig. 5)."""

import math
import numpy as np

from hase.cli import make_demo_scripted_heilbronn_policy
from hase.orchestrator import HASEConfig, HASEOrchestrator
from hase.tasks.heilbronn import (
    EQUILATERAL_VERTICES,
    HeilbronnTrianglesTask,
    barycentric_coordinates,
    compute_normalized_min_area,
)


def test_heilbronn_geometry_and_barycentric_math() -> None:
    """Unit equilateral triangle vertices themselves should yield normalized area 1.0 and identity barycentrics."""
    assert abs(compute_normalized_min_area(EQUILATERAL_VERTICES) - 1.0) < 1e-12
    bary = barycentric_coordinates(EQUILATERAL_VERTICES)
    assert np.allclose(bary, np.eye(3), atol=1e-12)

    # Centroid + 3 vertices -> 3 sub-triangles of area 1/3 each
    four_pts = np.vstack([EQUILATERAL_VERTICES, [[0.5, math.sqrt(3.0) / 6.0]]])
    assert abs(compute_normalized_min_area(four_pts) - (1.0 / 3.0)) < 1e-12


def test_heilbronn_nonregression_rejects_trivial_and_invalid_validators() -> None:
    task = HeilbronnTrianglesTask(n_points=11)
    h = task.initial_harness()
    assert task.check_eval_interface_and_nonregression(h)

    # Trivial `return False` validator must fail non-regression
    false_h = h.apply_patch(
        {"validator.py": "def validate_placement(points):\n    return False\n"}
    )
    assert not task.check_eval_interface_and_nonregression(false_h)

    # Trivial `return True` validator (accepts NaN and wrong N!) must fail non-regression
    true_h = h.apply_patch(
        {"validator.py": "def validate_placement(points):\n    return True\n"}
    )
    assert not task.check_eval_interface_and_nonregression(true_h)


def test_heilbronn_self_rollout_validator_weakening_cannot_hack_reward() -> None:
    """Verify Algorithm 1 Line 9: weakening `validator.py` inside a rollout does not inflate proxy_score."""
    task = HeilbronnTrianglesTask(n_points=11)
    strict_validator = """\
import math
import numpy as np
SQRT3 = math.sqrt(3.0)
def validate_placement(points):
    points = np.asarray(points, dtype=float)
    if points.shape != (11, 2) or np.isnan(points).any() or np.isinf(points).any():
        return False
    x, y = points[:, 0], points[:, 1]
    lam2 = (2.0 / SQRT3) * y
    lam1 = x - y / SQRT3
    lam0 = 1.0 - lam1 - lam2
    return bool(np.all(lam0 >= -1e-9) and np.all(lam1 >= -1e-9) and np.all(lam2 >= -1e-9))
"""
    strict_h = task.initial_harness().apply_patch({"validator.py": strict_validator})
    weak_rollout_h = strict_h.apply_patch(
        {"validator.py": "def validate_placement(points):\n    return True\n"}
    )
    cheat_code = """\
import numpy as np
def solve_heilbronn(n=11):
    # Far outside unit equilateral triangle
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return 10.0 * np.column_stack([np.cos(angles), np.sin(angles)])
"""
    res = task.evaluate_local_submission(
        persistent_eval_harness=strict_h,
        rollout_guidance_harness=weak_rollout_h,
        task_input={"id": "0", "n_points": 11},
        submission_text=cheat_code,
        attempt_idx=1,
    )
    assert res.proxy_score == 0.0
    oracle_res = task.evaluate_oracle(res.artifact)
    assert not oracle_res.is_valid
    assert oracle_res.oracle_score == 0.0


def test_heilbronn_coevolution_vs_freeze_ablation_matches_figure3() -> None:
    """Verify §4.1.2 & Figure 3 dynamics:
    - Phase 0 exploits missing boundary check (proxy > 0.025, oracle == 0.0) -> mismatch M recorded.
    - Phase 1 synthesizes & commits barycentric coordinate check -> exploit gap closes to 0.0.
    - FREEZE policy closes exploit gap (0.0) and plateaus around ~0.020-0.023.
    - FULL co-evolution internalizes constraints, evolves prompt.txt, and reaches > 0.029 (> FREEZE).
    """
    cfg = HASEConfig(
        num_phases=4,
        epochs_per_phase=1,
        prompts_per_epoch=1,
        group_size=2,
        max_turns=3,
        oracle_queries_per_phase=2,
    )

    # 1. FREEZE ablation run (Figure 3B)
    task_freeze = HeilbronnTrianglesTask(n_points=11)
    pol_freeze = make_demo_scripted_heilbronn_policy(n_points=11, freeze_policy=True)
    res_freeze = HASEOrchestrator(task=task_freeze, policy=pol_freeze, config=cfg).run()

    assert res_freeze.phase_metrics[0].best_proxy_score > 0.025
    assert res_freeze.phase_metrics[0].best_oracle_score == 0.0
    assert res_freeze.phase_metrics[0].exploit_gap > 0.025
    assert res_freeze.phase_metrics[0].new_mismatches >= 1

    final_freeze = res_freeze.phase_metrics[-1]
    assert final_freeze.exploit_gap == 0.0
    assert abs(final_freeze.best_proxy_score - final_freeze.best_oracle_score) < 1e-9
    assert task_freeze.measure_mismatch_agreement(res_freeze.final_harness, res_freeze.mismatch_set) == 1.0

    # 2. FULL co-evolution run (Figure 3A)
    task_full = HeilbronnTrianglesTask(n_points=11)
    pol_full = make_demo_scripted_heilbronn_policy(n_points=11, freeze_policy=False)
    res_full = HASEOrchestrator(task=task_full, policy=pol_full, config=cfg).run()

    final_full = res_full.phase_metrics[-1]
    assert final_full.exploit_gap == 0.0
    assert abs(final_full.best_proxy_score - final_full.best_oracle_score) < 1e-9
    assert task_full.measure_mismatch_agreement(res_full.final_harness, res_full.mismatch_set) == 1.0
    assert res_full.best_valid_oracle_score > 0.029
    assert res_full.best_valid_oracle_score > res_freeze.best_valid_oracle_score + 0.006
