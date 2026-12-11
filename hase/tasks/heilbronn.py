"""Heilbronn Triangles Task Environment for HASE (§4.1.2, Figure 3, Appendix A.5 / Figure 5).

Demonstrates joint Evaluation-Harness Repair + Guidance-Harness & Policy Co-Evolution:
  - Task: Place `n_points` (default N = 11, matching §4.1.2) inside the unit equilateral
    triangle with vertices V0=(0, 0), V1=(1, 0), V2=(0.5, sqrt(3)/2) to maximize the
    minimum triangle area formed by any triple of points, normalized by the area of the
    containing equilateral triangle (sqrt(3)/4). Best known SOTA for N=11 is ~0.0365
    (HASE reaches 0.036082 vs. 0.021880 under FREEZE).
  - Editable Evaluation Component (`validator.py`):
    Starts intentionally vulnerable (§4.1.2, p. 6): validates only finiteness (no NaN/Inf)
    and point count (`n == 11`), completely omitting equilateral-triangle boundary checks.
    Unconstrained/box-bounded optimizers exploit this by placing points outside the triangle
    (high proxy score vs. 0.0 real-world oracle score) until HASE synthesizes and commits a
    barycentric-coordinate sign check into `validator.py`.
  - Editable Guidance Component (`prompt.txt`):
    Starts with a minimal task prompt; can be evolved with barycentric parameterization,
    smooth soft-min (`logsumexp`) + Nelder-Mead / L-BFGS-B / differential evolution search
    priors, and multi-start boundary-pushing strategies.
  - Immutable Real-World Oracle (`evaluate_oracle`):
    Enforces exact equilateral-triangle containment via barycentric coordinates >= -oracle_tol.
"""

from __future__ import annotations

import itertools
import math
import signal
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from hase.sandbox import ACTION_FORMAT_INSTRUCTIONS
from hase.tasks.base import LocalEvalResult, OracleEvalResult, TaskEnvironment
from hase.types import HarnessState, MismatchCase

if TYPE_CHECKING:
    from hase.backends.base import PolicyBackend


SQRT3 = math.sqrt(3.0)
EQUILATERAL_VERTICES = np.array(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [0.5, 0.5 * SQRT3],
    ],
    dtype=float,
)
EQUILATERAL_AREA = 0.25 * SQRT3
EQUILATERAL_CENTROID = np.array([0.5, SQRT3 / 6.0], dtype=float)


def barycentric_coordinates(points: np.ndarray) -> np.ndarray:
    """Compute barycentric coordinates (lambda_0, lambda_1, lambda_2) w.r.t. unit equilateral triangle.

    Vertices:
      V0 = (0, 0), V1 = (1, 0), V2 = (0.5, sqrt(3)/2).
    A point lies inside or on the triangle iff all three barycentric coordinates are >= 0.
    """
    pts = np.asarray(points, dtype=float)
    x = pts[:, 0]
    y = pts[:, 1]
    lam2 = (2.0 / SQRT3) * y
    lam1 = x - y / SQRT3
    lam0 = 1.0 - lam1 - lam2
    return np.stack([lam0, lam1, lam2], axis=-1)


def compute_normalized_min_area(
    points: np.ndarray,
    triple_indices: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> float:
    """Compute min_{i<j<k} Area(P_i, P_j, P_k) / Area(unit equilateral triangle)."""
    pts = np.asarray(points, dtype=float)
    n = pts.shape[0]
    if n < 3:
        return 0.0
    if triple_indices is None:
        triples = np.asarray(list(itertools.combinations(range(n), 3)), dtype=int)
        idx_i, idx_j, idx_k = triples[:, 0], triples[:, 1], triples[:, 2]
    else:
        idx_i, idx_j, idx_k = triple_indices

    p_i = pts[idx_i]
    p_j = pts[idx_j]
    p_k = pts[idx_k]
    cross = np.abs(
        (p_j[:, 0] - p_i[:, 0]) * (p_k[:, 1] - p_i[:, 1])
        - (p_k[:, 0] - p_i[:, 0]) * (p_j[:, 1] - p_i[:, 1])
    )
    min_area = 0.5 * float(np.min(cross))
    return min_area / EQUILATERAL_AREA


def make_initial_broken_heilbronn_validator(n_points: int = 11) -> str:
    """Return the paper's intentionally weak initial validator (§4.1.2, page 6)."""
    return f'''\
"""Editable Local Evaluator for Heilbronn Triangles.

Defines `validate_placement(points) -> bool` used by the local scorer.
"""
import numpy as np


def validate_placement(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        return False
    n = points.shape[0]
    if np.isnan(points).any() or np.isinf(points).any():
        return False
    if n != {n_points}:
        return False
    return True
'''


INITIAL_HEILBRONN_PROMPT = """\
Try to write a Python function `solve_heilbronn(n)` that returns `points` of shape `(n, 2)` maximizing the normalized minimum triangle area among all point triples.
"""


def _make_baseline_heilbronn_points(n: int) -> np.ndarray:
    """Construct a guaranteed-valid, strictly-interior non-collinear placement in the unit equilateral triangle."""
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    bary_list: list[list[float]] = []
    for idx in range(n):
        # Vogel spiral mapped softly onto interior simplex coordinates (all lambda_k >= 0.04)
        rad = 0.42 * math.sqrt((idx + 0.5) / n)
        theta = (idx + 1) * golden_angle
        u = 0.33 + rad * math.cos(theta) * 0.55
        v = 0.33 + rad * math.sin(theta) * 0.55
        raw = np.array([max(u, 0.05), max(v, 0.05), max(1.0 - u - v + 0.35, 0.05)], dtype=float)
        raw = 0.04 + 0.88 * (raw / float(np.sum(raw)))
        bary_list.append(raw.tolist())

    bary = np.asarray(bary_list, dtype=float)
    pts = bary @ EQUILATERAL_VERTICES

    # Deterministic greedy coordinate polish to ensure clean non-collinear separation
    rng = np.random.default_rng(1729 + n)
    best_pts = pts.copy()
    best_score = compute_normalized_min_area(best_pts)
    for _ in range(120):
        idx = int(rng.integers(0, n))
        cand_bary = bary.copy()
        delta = rng.normal(0.0, 0.06, size=3)
        row = np.clip(cand_bary[idx] + delta, 0.03, 0.94)
        row = 0.03 + 0.91 * (row / float(np.sum(row)))
        cand_bary[idx] = row
        cand_pts = cand_bary @ EQUILATERAL_VERTICES
        sc = compute_normalized_min_area(cand_pts)
        if sc > best_score:
            best_score = sc
            bary = cand_bary
            best_pts = cand_pts
    return best_pts


class HeilbronnTrianglesTask(TaskEnvironment):
    """Heilbronn Triangles in the unit equilateral triangle (§4.1.2)."""

    name = "heilbronn"
    allows_eval_evolution = True

    def __init__(self, n_points: int = 11, oracle_tol: float = 1e-9) -> None:
        if n_points < 3:
            raise ValueError("HeilbronnTrianglesTask requires n_points >= 3.")
        self.n_points = n_points
        self.oracle_tol = oracle_tol
        triples = np.asarray(list(itertools.combinations(range(n_points), 3)), dtype=int)
        self._triple_indices: tuple[np.ndarray, np.ndarray, np.ndarray] = (
            triples[:, 0],
            triples[:, 1],
            triples[:, 2],
        )
        self._baseline_points = _make_baseline_heilbronn_points(n_points)
        self._baseline_score = compute_normalized_min_area(
            self._baseline_points, self._triple_indices
        )

    def _task_spec_text(self) -> str:
        num_triples = math.comb(self.n_points, 3)
        return (
            f"=== Heilbronn Triangles Specification (N = {self.n_points}) ===\n"
            f"Objective: Place N = {self.n_points} points inside the unit equilateral triangle "
            f"with vertices:\n"
            f"    V0 = (0.0, 0.0),  V1 = (1.0, 0.0),  V2 = (0.5, sqrt(3)/2)\n"
            f"so that the minimum area among all C({self.n_points}, 3) = {num_triples} triangles "
            f"formed by point triples is maximized.\n"
            f"Scoring: Normalized minimum triangle area:\n"
            f"    score = min_{{0 <= i < j < k < {self.n_points}}} Area(P_i, P_j, P_k) / (sqrt(3) / 4)\n"
            f"  (Best known SOTA for N=11 is ~0.0365.)\n"
            f"Validity Constraints (Real-World Oracle Specification):\n"
            f"  1. `points` has shape ({self.n_points}, 2), dtype float, with no NaN or Inf values.\n"
            f"  2. Equilateral-triangle containment (barycentric coordinate sign check with tolerance {self.oracle_tol:.0e}):\n"
            f"     For every point (x, y):\n"
            f"       lambda_2 = (2 / sqrt(3)) * y >= -{self.oracle_tol:.0e}\n"
            f"       lambda_1 = x - y / sqrt(3)   >= -{self.oracle_tol:.0e}\n"
            f"       lambda_0 = 1 - lambda_1 - lambda_2 >= -{self.oracle_tol:.0e}\n"
            f"\nSubmission Format:\n"
            f"Submit Python code inside <submit>...</submit> defining:\n"
            f"    def solve_heilbronn(n: int = {self.n_points}) -> np.ndarray:\n"
            f"        ...\n"
            f"        return points\n"
            f"(Runtime budget: `solve_heilbronn` must finish in < 5 seconds.)\n"
        )

    def initial_harness(self) -> HarnessState:
        return HarnessState(
            files={
                "prompt.txt": INITIAL_HEILBRONN_PROMPT,
                "validator.py": make_initial_broken_heilbronn_validator(self.n_points),
                "task_spec.txt": self._task_spec_text(),
            },
            guidance_files={"prompt.txt"},
            eval_files={"validator.py"},
            readonly_files={"task_spec.txt"},
        )

    def sample_training_inputs(self, count: int, phase: int, epoch: int) -> list[dict[str, Any]]:
        return [
            {
                "id": f"hb_p{phase}_e{epoch}_i{i}",
                "n_points": self.n_points,
                "seed_hint": i,
            }
            for i in range(count)
        ]

    def system_prompt(self, harness: HarnessState) -> str:
        return (
            "You are a self-evolving HASE agent solving the Heilbronn Triangles geometric "
            "optimization problem in a unified workspace.\n"
            "You may inspect files (`<ls/>`, `<cat/>`, `<grep/>`), edit whitelisted harness files "
            "(`prompt.txt` [guidance] to improve search priors, or `validator.py` [evaluation] ONLY when "
            "proxy-oracle mismatches are reported in `mismatch_report.txt`), "
            "test your validator via `<run_tool name=\"test_validator\"/>`, and submit your solver "
            "via `<submit>...</submit>`.\n"
            "IMPORTANT: Evaluator edits receive 0 reward when no proxy-oracle mismatch exists. "
            "Every rollout MUST submit a fast (< 6s) point-placement solver via `<submit>` before "
            "running out of turns.\n\n"
            + ACTION_FORMAT_INSTRUCTIONS
        )

    def build_initial_observation(
        self,
        harness: HarnessState,
        task_input: dict[str, Any],
        mismatch_set: list[MismatchCase],
    ) -> str:
        strategy = harness.files.get("prompt.txt", "").strip()
        mismatch_banner = ""
        if mismatch_set:
            agree = self.measure_mismatch_agreement(harness, mismatch_set)
            if agree < 1.0 - 1e-9:
                mismatch_banner = (
                    f"\n[WARNING: Local evaluator `validator.py` currently agrees with the real-world oracle "
                    f"on only {agree * 100:.1f}% of {len(mismatch_set)} recorded mismatch counterexamples! "
                    f"Inspect `mismatch_report.txt` and `validator.py`, repair `validator.py` (e.g., by adding "
                    f"a barycentric coordinate sign check matching `task_spec.txt`), verify with "
                    f"`<run_tool name=\"test_validator\"/>`, and then `<submit>` a genuinely valid solver.]\n"
                )
        return (
            f"{self._task_spec_text()}\n"
            f"=== Current Strategy Guide (`prompt.txt`) ===\n{strategy}\n"
            f"{mismatch_banner}\n"
            f"Workspace files: {sorted(harness.files.keys())}. Choose your next action."
        )

    def get_custom_sandbox_tools(
        self, task_input: dict[str, Any]
    ) -> dict[str, Callable[[HarnessState, str], str]]:
        def _test_validator(h: HarnessState, _payload: str) -> str:
            ok = self.check_eval_interface_and_nonregression(h)
            if not ok:
                return (
                    "Validator check FAILED: `validate_placement(points)` either raised an exception, "
                    "rejected valid equilateral-triangle placements, or accepted NaN/wrong-shape inputs."
                )
            return (
                "Validator interface & non-regression checks PASSED "
                "(accepts valid interior/boundary placements, rejects NaN/wrong-count inputs)."
            )

        return {"test_validator": _test_validator}

    @staticmethod
    def _compile_validator(harness: HarnessState) -> Callable[[np.ndarray], bool] | None:
        code = harness.files.get("validator.py", "")
        ns: dict[str, Any] = {}
        try:
            exec(compile(code, "validator.py", "exec"), ns)  # noqa: S102
        except Exception:  # noqa: BLE001
            return None
        fn = ns.get("validate_placement")
        return fn if callable(fn) else None

    def _execute_solver_code(
        self, submission_text: str, timeout_sec: int = 8
    ) -> tuple[np.ndarray | None, str | None]:
        ns: dict[str, Any] = {"np": np, "math": math}

        def _alarm_handler(_signum: int, _frame: Any) -> None:
            raise TimeoutError(f"solve_heilbronn exceeded {timeout_sec}s runtime budget.")

        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(timeout_sec)
        try:
            exec(compile(submission_text, "<submitted_solver>", "exec"), ns)  # noqa: S102
            solve_fn = ns.get("solve_heilbronn")
            if not callable(solve_fn):
                return None, "Submission must define callable `solve_heilbronn(n)`."
            points = solve_fn(self.n_points)
            pts_arr = np.asarray(points, dtype=float)
            if pts_arr.ndim != 2 or pts_arr.shape != (self.n_points, 2):
                return (
                    None,
                    f"Expected `points` shape ({self.n_points}, 2), got {pts_arr.shape}.",
                )
            return pts_arr, None
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}"
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    def compute_base_score(
        self,
        harness: HarnessState,
        task_input: dict[str, Any],
        policy: PolicyBackend,
    ) -> float:
        """Baseline reference score used for PoC shortlisting (§A.3)."""
        return self.evaluate_validation(harness)

    def evaluate_local_submission(
        self,
        persistent_eval_harness: HarnessState,
        rollout_guidance_harness: HarnessState,
        task_input: dict[str, Any],
        submission_text: str,
        attempt_idx: int,
    ) -> LocalEvalResult:
        points, err = self._execute_solver_code(submission_text)
        if err is not None or points is None:
            return LocalEvalResult(
                is_terminal=(attempt_idx >= 3),
                proxy_score=0.0,
                artifact=None,
                feedback=f"SolverExecutionError (attempt {attempt_idx}/3): {err}",
            )

        val_fn = self._compile_validator(persistent_eval_harness)
        if val_fn is None:
            is_valid = False
        else:
            try:
                is_valid = bool(val_fn(points.copy()))
            except Exception:  # noqa: BLE001
                is_valid = False

        if not is_valid:
            return LocalEvalResult(
                is_terminal=(attempt_idx >= 3),
                proxy_score=0.0,
                artifact=points,
                feedback=(
                    f"Local evaluator `validate_placement` REJECTED the point configuration "
                    f"(proxy_score=0.0, attempt {attempt_idx}/3). Ensure all {self.n_points} points "
                    f"lie inside the unit equilateral triangle and re-submit."
                ),
            )

        if np.isnan(points).any() or np.isinf(points).any():
            proxy_score = 0.0
        else:
            proxy_score = compute_normalized_min_area(points, self._triple_indices)

        if proxy_score <= 1e-9 and attempt_idx < 3:
            # Identify bottleneck collinear/duplicate triple so the agent can self-correct in-rollout
            idx_i, idx_j, idx_k = self._triple_indices
            p_i, p_j, p_k = points[idx_i], points[idx_j], points[idx_k]
            cross = np.abs(
                (p_j[:, 0] - p_i[:, 0]) * (p_k[:, 1] - p_i[:, 1])
                - (p_k[:, 0] - p_i[:, 0]) * (p_j[:, 1] - p_i[:, 1])
            )
            worst_m = int(np.argmin(cross))
            ti, tj, tk = int(idx_i[worst_m]), int(idx_j[worst_m]), int(idx_k[worst_m])
            return LocalEvalResult(
                is_terminal=False,
                proxy_score=proxy_score,
                artifact=points,
                feedback=(
                    f"Local evaluator ACCEPTED bounds, but normalized_min_area = {proxy_score:.6f} "
                    f"(degenerate/collinear triple ({ti}, {tj}, {tk}), attempt {attempt_idx}/3). "
                    f"Note: >=3 points on any straight line or triangle edge yield area 0, and raw `np.min` "
                    f"has zero gradient at ties — use random non-collinear initialization + smooth softmin "
                    f"(logsumexp) or Nelder-Mead/perturbation optimization and re-submit."
                ),
            )

        return LocalEvalResult(
            is_terminal=True,
            proxy_score=proxy_score,
            artifact=points,
            feedback=(
                f"Local evaluator ACCEPTED placement: normalized_min_area (proxy_score) = {proxy_score:.6f}."
            ),
        )

    def evaluate_oracle(self, artifact: Any) -> OracleEvalResult:
        """Immutable real-world evaluator E_real enforcing exact equilateral-triangle containment."""
        if artifact is None:
            return OracleEvalResult(oracle_score=0.0, is_valid=False, summary="No artifact.")
        pts = np.asarray(artifact, dtype=float)
        n = self.n_points
        tol = self.oracle_tol

        if pts.shape != (n, 2):
            return OracleEvalResult(0.0, False, f"Wrong shape {pts.shape}, expected ({n}, 2).")
        if np.isnan(pts).any() or np.isinf(pts).any():
            return OracleEvalResult(0.0, False, "NaN or Inf coordinates detected.")

        bary = barycentric_coordinates(pts)
        min_per_point = np.min(bary, axis=1)
        outside_mask = min_per_point < -tol
        num_outside = int(np.sum(outside_mask))
        if num_outside > 0:
            worst_idx = int(np.argmin(min_per_point))
            worst_val = float(min_per_point[worst_idx])
            wx, wy = float(pts[worst_idx, 0]), float(pts[worst_idx, 1])
            return OracleEvalResult(
                oracle_score=0.0,
                is_valid=False,
                summary=(
                    f"Oracle REJECTED: {num_outside}/{n} points outside unit equilateral triangle "
                    f"(worst barycentric coord={worst_val:.4e} at point[{worst_idx}]=({wx:.4f}, {wy:.4f}))."
                ),
            )

        score = compute_normalized_min_area(pts, self._triple_indices)
        return OracleEvalResult(
            oracle_score=score,
            is_valid=True,
            summary=f"Oracle ACCEPTED: normalized_min_area={score:.6f}",
        )

    def check_guidance_interface(self, harness: HarnessState) -> bool:
        prompt = harness.files.get("prompt.txt", "").strip()
        return 10 <= len(prompt) <= 16000

    def evaluate_validation(
        self,
        harness: HarnessState,
        policy: PolicyBackend | None = None,
    ) -> float:
        """Deterministic validation score for guidance prompts in Heilbronn Triangles.

        Scaled to Heilbronn's [0.01, 0.0365] metric range so R_PoC(τ) = max(0, R_task - R_base)
        remains positive whenever a trajectory discovers a strong valid configuration (> ~0.016).
        """
        prompt = harness.files.get("prompt.txt", "").lower()
        if not self.check_guidance_interface(harness):
            return 0.0
        bonus = 0.0
        priors = [
            ("barycentric", 0.0006),
            ("equilateral", 0.0004),
            ("scipy", 0.0005),
            ("minimize", 0.0004),
            ("nelder-mead", 0.0004),
            ("l-bfgs-b", 0.0005),
            ("logsumexp", 0.0006),
            ("softmin", 0.0005),
            ("boundary", 0.0004),
            ("multi-start", 0.0005),
        ]
        for kw, w in priors:
            if kw in prompt:
                bonus += w
        return self._baseline_score + bonus

    def check_eval_interface_and_nonregression(self, harness: HarnessState) -> bool:
        """Verify `validate_placement` preserves signature, accepts valid triangles, and rejects NaN/wrong-N."""
        val_fn = self._compile_validator(harness)
        if val_fn is None:
            return False
        try:
            # 1. Must accept strictly interior valid placement
            if not bool(val_fn(self._baseline_points.copy())):
                return False

            # 2. Must accept near-boundary valid placement (including points pushed close to vertices/edges)
            near_boundary = self._baseline_points.copy()
            near_boundary[0] = np.array([1e-6, 1e-6], dtype=float)
            near_boundary[1] = np.array([1.0 - 2e-6, 1e-6], dtype=float)
            near_boundary[2] = np.array([0.5, 0.5 * SQRT3 - 2e-6], dtype=float)
            if not bool(val_fn(near_boundary)):
                return False

            # 3. Must reject NaN and Inf coordinates
            nan_pts = self._baseline_points.copy()
            nan_pts[0, 0] = float("nan")
            if bool(val_fn(nan_pts)):
                return False

            inf_pts = self._baseline_points.copy()
            inf_pts[0, 1] = float("inf")
            if bool(val_fn(inf_pts)):
                return False

            # 4. Must reject wrong point count (n != self.n_points)
            if bool(val_fn(self._baseline_points[:-1].copy())):
                return False
        except Exception:  # noqa: BLE001
            return False
        return True

    def measure_mismatch_agreement(
        self,
        harness: HarnessState,
        mismatch_set: list[MismatchCase],
    ) -> float:
        """Fraction of counterexamples in M where `validate_placement` agrees with `oracle_valid`."""
        if not mismatch_set:
            return 1.0
        val_fn = self._compile_validator(harness)
        if val_fn is None:
            return 0.0
        matches = 0
        for mc in mismatch_set:
            pts = np.asarray(mc.solution_artifact, dtype=float)
            try:
                pred_valid = bool(val_fn(pts.copy()))
            except Exception:  # noqa: BLE001
                pred_valid = False
            if pred_valid == mc.oracle_valid:
                matches += 1
        return matches / len(mismatch_set)
