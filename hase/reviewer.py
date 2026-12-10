"""Deterministic Phase-Level Harness Reviewer for HASE (§3.4, §3.5, §A.3).

Crucial HASE architectural invariant (Figure 1, §3.4, §3.5):
  - The reviewer NEVER proposes code edits or generates patches.
  - Every candidate patch in C_p was emitted inside the unified action space by
    the policy π_θ during trajectory rollouts.
  - Guidance patches (§3.4, §A.3) are deduplicated, interface-checked, shortlisted
    by PoC score R_PoC(τ) = max(0, R_task(τ; h') - R_base(x, h)), evaluated on the
    held-out validation split, and committed only if they strictly improve validation
    score over the current persistent harness.
  - Evaluation patches (§3.5) are reviewed ONLY when the task allows evaluator
    evolution AND the mismatch set M is non-empty. A patch is committed only if it
    preserves the evaluator interface & non-regression cases while strictly increasing
    agreement with the real-world oracle E_real on M.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hase.types import CandidatePatch, HarnessState, HarnessType, MismatchCase

if TYPE_CHECKING:
    from hase.tasks.base import TaskEnvironment


class PhaseReviewer:
    """Deterministic phase-boundary controller for guidance and evaluation harnesses."""

    def __init__(self, max_guidance_shortlist: int = 5) -> None:
        self.max_guidance_shortlist = max_guidance_shortlist

    def shortlist_guidance_candidates(
        self, candidates: list[CandidatePatch]
    ) -> list[CandidatePatch]:
        """Deduplicate and shortlist positive-PoC guidance candidates (§A.3)."""
        by_fp: dict[str, CandidatePatch] = {}
        for cand in candidates:
            if cand.harness_type != HarnessType.GUIDANCE:
                continue
            if not cand.execution_ok or cand.poc_score <= 0.0:
                continue
            fp = cand.fingerprint
            if fp not in by_fp or cand.poc_score > by_fp[fp].poc_score:
                by_fp[fp] = cand

        ranked = sorted(
            by_fp.values(),
            key=lambda c: (c.poc_score, -c.diff_size),
            reverse=True,
        )
        return ranked[: self.max_guidance_shortlist]

    def review_guidance_pool(
        self,
        current_harness: HarnessState,
        candidates: list[CandidatePatch],
        task: TaskEnvironment,
    ) -> tuple[HarnessState, list[str], float]:
        """Evaluate shortlisted guidance patches on validation split and commit best (§3.4)."""
        baseline_val = task.evaluate_validation(current_harness)
        shortlisted = self.shortlist_guidance_candidates(candidates)
        if not shortlisted:
            return current_harness, [], baseline_val

        best_harness = current_harness
        best_score = baseline_val
        committed_files: list[str] = []

        for cand in shortlisted:
            try:
                trial_harness = current_harness.apply_patch(cand.patched_files)
            except PermissionError:
                continue
            if not task.check_guidance_interface(trial_harness):
                continue
            val_score = task.evaluate_validation(trial_harness)
            if val_score > best_score + 1e-9:
                best_score = val_score
                best_harness = trial_harness
                committed_files = sorted(cand.patched_files.keys())

        return best_harness, committed_files, best_score

    def review_evaluation_pool(
        self,
        current_harness: HarnessState,
        candidates: list[CandidatePatch],
        mismatch_set: list[MismatchCase],
        task: TaskEnvironment,
    ) -> tuple[HarnessState, list[str], float]:
        """Review evaluator patches against mismatch set M and non-regression cases (§3.5)."""
        if not task.allows_eval_evolution or not mismatch_set:
            return current_harness, [], 1.0 if not mismatch_set else 0.0

        base_agreement = task.measure_mismatch_agreement(current_harness, mismatch_set)
        if not candidates:
            return current_harness, [], base_agreement

        # Deduplicate evaluator patches
        by_fp: dict[str, CandidatePatch] = {}
        for cand in candidates:
            if cand.harness_type != HarnessType.EVALUATION or not cand.execution_ok:
                continue
            fp = cand.fingerprint
            if (
                fp not in by_fp
                or cand.mismatch_agreement_gain > by_fp[fp].mismatch_agreement_gain
            ):
                by_fp[fp] = cand

        best_harness = current_harness
        best_agreement = base_agreement
        committed_files: list[str] = []

        ranked = sorted(
            by_fp.values(),
            key=lambda c: (c.mismatch_agreement_gain, -c.diff_size),
            reverse=True,
        )
        for cand in ranked:
            try:
                trial_harness = current_harness.apply_patch(cand.patched_files)
            except PermissionError:
                continue
            if not task.check_eval_interface_and_nonregression(trial_harness):
                continue
            agreement = task.measure_mismatch_agreement(trial_harness, mismatch_set)
            if agreement > best_agreement + 1e-9:
                best_agreement = agreement
                best_harness = trial_harness
                committed_files = sorted(cand.patched_files.keys())

        return best_harness, committed_files, best_agreement
