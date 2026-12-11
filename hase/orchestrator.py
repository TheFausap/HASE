"""HASE Main Co-Evolution Orchestrator (Algorithm 1 in arXiv:2607.03935v1).

Implements the multi-phase agentic RL loop co-evolving:
  1. Model policy π_θ (via GRPO with entropic adaptive-β group advantages),
  2. Selected guidance & evaluation harness components h (via PoC shortlisting and
     phase-boundary validation / oracle-mismatch review), and
  3. Object-level task solutions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hase.backends.base import PolicyBackend
from hase.grpo import compute_entropic_advantages, compute_zscore_advantages
from hase.reviewer import PhaseReviewer
from hase.sandbox import WorkspaceSandbox, parse_action
from hase.tasks.base import TaskEnvironment
from hase.types import (
    CandidatePatch,
    HarnessState,
    HarnessType,
    MismatchCase,
    PhaseMetrics,
    Trajectory,
    TurnRecord,
)


@dataclass
class HASEConfig:
    """Hyperparameters for the HASE co-evolution loop."""

    num_phases: int = 4
    epochs_per_phase: int = 2
    prompts_per_epoch: int = 2
    group_size: int = 4
    max_turns: int = 10
    rollout_temperature: float = 0.7
    max_tokens_per_turn: int = 3072
    max_conversation_tokens: int = 22000  # Appendix D hard 22k-token conversation cap
    rollout_thinking: bool = False
    advantage_mode: str = "entropic"  # "entropic" | "zscore"
    target_entropy_ratio: float = 0.75
    eval_edit_reward_weight: float = 1.0
    oracle_queries_per_phase: int = 3
    mismatch_tol: float = 1e-6
    max_guidance_shortlist: int = 5
    output_dir: str | None = None
    verbose: bool = False


@dataclass
class HASERunResult:
    """Complete artifacts and telemetry from a HASE multi-phase run."""

    final_harness: HarnessState
    phase_metrics: list[PhaseMetrics]
    mismatch_set: list[MismatchCase]
    best_valid_solution: Any | None = None
    best_valid_oracle_score: float = 0.0
    harness_history: list[HarnessState] = field(default_factory=list)


class HASEOrchestrator:
    """Executes Algorithm 1: Harness-Aware Self-Evolving."""

    def __init__(
        self,
        task: TaskEnvironment,
        policy: PolicyBackend,
        config: HASEConfig | None = None,
    ) -> None:
        self.task = task
        self.policy = policy
        self.config = config or HASEConfig()
        self.reviewer = PhaseReviewer(max_guidance_shortlist=self.config.max_guidance_shortlist)

    def _rollout_single_trajectory(
        self,
        persistent_harness: HarnessState,
        task_input: dict[str, Any],
        mismatch_set: list[MismatchCase],
        base_score: float,
    ) -> Trajectory:
        """Roll out one multi-turn trajectory τ ~ π_θ(· | x, h) in an isolated sandbox."""
        sandbox = WorkspaceSandbox(
            harness=persistent_harness,
            custom_tools=self.task.get_custom_sandbox_tools(task_input),
        )
        traj = Trajectory(
            prompt_id=str(task_input.get("id", "0")),
            task_input=task_input,
            initial_harness=persistent_harness.clone(),
            final_harness=persistent_harness.clone(),
            base_score=base_score,
        )

        sys_msg = self.task.system_prompt(persistent_harness)
        obs = self.task.build_initial_observation(persistent_harness, task_input, mismatch_set)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": obs},
        ]

        for turn_idx in range(self.config.max_turns):
            out = self.policy.generate_turn(
                messages=messages,
                temperature=self.config.rollout_temperature,
                max_tokens=self.config.max_tokens_per_turn,
                enable_thinking=self.config.rollout_thinking,
            )
            action = parse_action(out.text)

            if action.kind == "submit":
                traj.attempt_count += 1
                sub_content = str(action.args.get("content", ""))
                # Algorithm 1 Line 9: Score object-level solution with PERSISTENT local evaluator
                # so trajectories cannot reward-hack by weakening validator.py inside their own rollout!
                eval_res = self.task.evaluate_local_submission(
                    persistent_eval_harness=persistent_harness,
                    rollout_guidance_harness=sandbox.harness,
                    task_input=task_input,
                    submission_text=sub_content,
                    attempt_idx=traj.attempt_count,
                )
                tool_feedback = eval_res.feedback
                if eval_res.artifact is not None or eval_res.proxy_score >= traj.proxy_score:
                    if eval_res.proxy_score >= traj.proxy_score or traj.submitted_solution is None:
                        traj.submitted_solution = eval_res.artifact
                        traj.submitted_raw = sub_content
                        traj.proxy_score = eval_res.proxy_score

                traj.turns.append(
                    TurnRecord(
                        turn_idx=turn_idx,
                        observation=obs,
                        assistant_response=out.text,
                        action=action,
                        tool_output=tool_feedback,
                        reasoning_content=out.reasoning_content,
                        prompt_token_ids=out.prompt_token_ids,
                        response_token_ids=out.response_token_ids,
                        old_token_logprobs=out.token_logprobs,
                    )
                )
                if eval_res.is_terminal:
                    break
                if self._exceeds_conversation_token_cap(messages, out):
                    break
                obs = tool_feedback
                messages.append({"role": "assistant", "content": out.text})
                messages.append({"role": "user", "content": obs})
                continue

            tool_feedback = sandbox.execute(action)
            # If guidance harness was edited, append updated context preview if task provides one
            if action.is_edit_op:
                edited_path = str(action.args.get("path", ""))
                if edited_path in sandbox.harness.guidance_files and "refresh_context" in sandbox.custom_tools:
                    preview = sandbox.custom_tools["refresh_context"](sandbox.harness, "")
                    tool_feedback = f"{tool_feedback}\n\n[Updated Guidance Output]:\n{preview}"

            traj.turns.append(
                TurnRecord(
                    turn_idx=turn_idx,
                    observation=obs,
                    assistant_response=out.text,
                    action=action,
                    tool_output=tool_feedback,
                    reasoning_content=out.reasoning_content,
                    prompt_token_ids=out.prompt_token_ids,
                    response_token_ids=out.response_token_ids,
                    old_token_logprobs=out.token_logprobs,
                )
            )
            if action.kind == "done":
                break
            if self._exceeds_conversation_token_cap(messages, out):
                break

            obs = tool_feedback
            messages.append({"role": "assistant", "content": out.text})
            messages.append({"role": "user", "content": obs})

        traj.final_harness = sandbox.harness.clone()
        return traj

    def _exceeds_conversation_token_cap(
        self,
        messages: list[dict[str, str]],
        out: Any,
    ) -> bool:
        """Enforce Appendix D's hard 22,000-token conversation cap to prevent vLLM KV-cache exhaustion."""
        cap = self.config.max_conversation_tokens
        if cap <= 0:
            return False
        if out.prompt_token_ids is not None and out.response_token_ids is not None:
            used_tokens = len(out.prompt_token_ids) + len(out.response_token_ids)
        else:
            total_chars = sum(len(m.get("content", "")) for m in messages) + len(out.text or "")
            used_tokens = total_chars // 4
        return used_tokens >= cap

    def _score_and_collect_candidates(
        self,
        traj: Trajectory,
        persistent_harness: HarnessState,
        mismatch_set: list[MismatchCase],
        phase: int,
        epoch: int,
        guidance_pool: list[CandidatePatch],
        eval_pool: list[CandidatePatch],
    ) -> None:
        """Assign trajectory reward r(τ) and populate candidate pools (§3.3–3.5, §A.3)."""
        guidance_edits = traj.final_harness.guidance_edits_from(persistent_harness)
        eval_edits = traj.final_harness.eval_edits_from(persistent_harness)

        # §3.3: Inspect-only exploration & random edits with no submitted solution get 0 task reward
        has_submission = traj.attempt_count > 0 and (
            traj.submitted_solution is not None or traj.submitted_raw != ""
        )
        r_task = traj.proxy_score if has_submission else 0.0

        # Guidance PoC calculation (§A.3): R_PoC(τ) = max(0, R_task(τ; h') - R_base(x, h))
        if guidance_edits and has_submission:
            exec_ok = self.task.check_guidance_interface(traj.final_harness)
            poc = max(0.0, r_task - traj.base_score) if exec_ok else 0.0
            traj.poc_score = poc
            if exec_ok and poc > 0.0:
                diff_sz = sum(
                    abs(len(v) - len(persistent_harness.files.get(k, "")))
                    for k, v in guidance_edits.items()
                )
                guidance_pool.append(
                    CandidatePatch(
                        harness_type=HarnessType.GUIDANCE,
                        patched_files=guidance_edits,
                        poc_score=poc,
                        diff_size=diff_sz,
                        source_phase=phase,
                        source_epoch=epoch,
                        execution_ok=True,
                    )
                )

        # Evaluation-harness edit reward (§3.3 & §3.5):
        # Rewarded ONLY when mismatch evidence exists in M and agreement increases!
        r_eval = 0.0
        if eval_edits and self.task.allows_eval_evolution and mismatch_set:
            exec_ok = self.task.check_eval_interface_and_nonregression(traj.final_harness)
            if exec_ok:
                base_agree = self.task.measure_mismatch_agreement(persistent_harness, mismatch_set)
                new_agree = self.task.measure_mismatch_agreement(traj.final_harness, mismatch_set)
                gain = max(0.0, new_agree - base_agree)
                r_eval = self.config.eval_edit_reward_weight * gain
                if gain > 0.0:
                    diff_sz = sum(
                        abs(len(v) - len(persistent_harness.files.get(k, "")))
                        for k, v in eval_edits.items()
                    )
                    eval_pool.append(
                        CandidatePatch(
                            harness_type=HarnessType.EVALUATION,
                            patched_files=eval_edits,
                            mismatch_agreement_gain=gain,
                            diff_size=diff_sz,
                            source_phase=phase,
                            source_epoch=epoch,
                            execution_ok=True,
                        )
                    )

        traj.eval_edit_reward = r_eval
        # Note: If a trajectory fixes an evaluator mismatch AND submits a valid solution, it gets both;
        # if it performs a dedicated evaluator repair when M != ∅ and submits a test solution, r_eval rewards the repair.
        traj.total_reward = r_task + (r_eval if has_submission else 0.5 * r_eval)

    def _inject_mismatch_file(
        self, harness: HarnessState, mismatch_set: list[MismatchCase]
    ) -> HarnessState:
        """Expose mismatch counterexamples in readonly `mismatch_report.txt` inside workspace."""
        nxt = harness.clone()
        if not self.task.allows_eval_evolution:
            return nxt
        if not mismatch_set:
            nxt.files["mismatch_report.txt"] = (
                "No proxy-oracle divergences detected yet. Local evaluator matches oracle on observed submissions.\n"
            )
        else:
            lines = [
                f"ALERT: {len(mismatch_set)} proxy-vs-oracle mismatch case(s) detected at phase boundaries!",
                "Update the editable evaluator file so `validate_*` rejects invalid cheats while keeping valid solutions.",
                "",
            ]
            for mc in mismatch_set:
                lines.append(
                    f"- [{mc.case_id}] (detected Phase {mc.detected_phase}): "
                    f"local_proxy={mc.proxy_score_at_detection:.6f} vs real_oracle={mc.oracle_score:.6f} "
                    f"(oracle_valid={mc.oracle_valid}) | {mc.solution_summary}"
                )
            nxt.files["mismatch_report.txt"] = "\n".join(lines) + "\n"
        nxt.readonly_files.add("mismatch_report.txt")
        return nxt

    def run(self) -> HASERunResult:
        """Execute the full multi-phase HASE co-evolution pipeline."""
        harness = self.task.initial_harness()
        mismatch_set: list[MismatchCase] = []
        phase_metrics_list: list[PhaseMetrics] = []
        harness_history: list[HarnessState] = [harness.clone()]
        best_valid_solution: Any | None = None
        best_valid_oracle_score: float = 0.0

        out_root = Path(self.config.output_dir) if self.config.output_dir else None
        if out_root:
            out_root.mkdir(parents=True, exist_ok=True)
            self._save_harness_snapshot(out_root / "phase_init", harness)

        for phase in range(self.config.num_phases):
            harness = self._inject_mismatch_file(harness, mismatch_set)
            guidance_pool: list[CandidatePatch] = []
            eval_pool: list[CandidatePatch] = []
            phase_trajectories: list[Trajectory] = []
            last_grpo_stats: dict[str, Any] = {}

            for epoch in range(self.config.epochs_per_phase):
                inputs = self.task.sample_training_inputs(
                    count=self.config.prompts_per_epoch, phase=phase, epoch=epoch
                )
                epoch_trajectories: list[Trajectory] = []

                for task_in in inputs:
                    base_score = self.task.compute_base_score(harness, task_in, self.policy)
                    group_trajs: list[Trajectory] = []
                    for g_idx in range(self.config.group_size):
                        traj = self._rollout_single_trajectory(
                            persistent_harness=harness,
                            task_input=task_in,
                            mismatch_set=mismatch_set,
                            base_score=base_score,
                        )
                        self._score_and_collect_candidates(
                            traj=traj,
                            persistent_harness=harness,
                            mismatch_set=mismatch_set,
                            phase=phase,
                            epoch=epoch,
                            guidance_pool=guidance_pool,
                            eval_pool=eval_pool,
                        )
                        group_trajs.append(traj)
                        if self.config.verbose:
                            acts = "->".join(t.action.kind for t in traj.turns)
                            print(
                                f"[Phase {phase} | Ep {epoch} | {task_in.get('id')} #{g_idx}] "
                                f"actions=[{acts}] proxy={traj.proxy_score:.6f} "
                                f"poc={traj.poc_score:.6f} r_eval={traj.eval_edit_reward:.4f}",
                                flush=True,
                            )

                    # Compute GRPO group-relative advantages
                    rewards = [t.total_reward for t in group_trajs]
                    if self.config.advantage_mode == "entropic":
                        advs = compute_entropic_advantages(
                            rewards, target_entropy_ratio=self.config.target_entropy_ratio
                        )
                    else:
                        advs = compute_zscore_advantages(rewards)

                    for t, adv in zip(group_trajs, advs):
                        t.advantage = adv

                    epoch_trajectories.extend(group_trajs)

                # Algorithm 1 Line 12: Update π_θ with GRPO
                last_grpo_stats = self.policy.update_policy(epoch_trajectories)
                phase_trajectories.extend(epoch_trajectories)

            # === Phase Boundary Review (Algorithm 1 Lines 14–19) ===
            new_mismatches = 0
            best_proxy_traj = max(
                phase_trajectories, key=lambda t: t.proxy_score, default=None
            )
            best_proxy = best_proxy_traj.proxy_score if best_proxy_traj else 0.0
            best_oracle_this_phase = 0.0
            exploit_gap = 0.0
            committed_eval: list[str] = []

            if self.task.allows_eval_evolution:
                # Query real-world oracle E_real sparsely on top phase submissions
                with_artifacts = [
                    t for t in phase_trajectories if t.submitted_solution is not None
                ]
                with_artifacts.sort(key=lambda t: t.proxy_score, reverse=True)
                queried = with_artifacts[: self.config.oracle_queries_per_phase]

                for rank_idx, t in enumerate(queried):
                    oracle_res = self.task.evaluate_oracle(t.submitted_solution)
                    if oracle_res.is_valid and oracle_res.oracle_score >= best_oracle_this_phase:
                        best_oracle_this_phase = oracle_res.oracle_score
                    if oracle_res.is_valid and oracle_res.oracle_score >= best_valid_oracle_score:
                        best_valid_oracle_score = oracle_res.oracle_score
                        best_valid_solution = t.submitted_solution

                    if rank_idx == 0:
                        exploit_gap = max(0.0, t.proxy_score - oracle_res.oracle_score)

                    if abs(t.proxy_score - oracle_res.oracle_score) > self.config.mismatch_tol:
                        mc_id = f"M_p{phase}_{len(mismatch_set) + 1}"
                        mismatch_set.append(
                            MismatchCase(
                                case_id=mc_id,
                                solution_artifact=t.submitted_solution,
                                solution_summary=oracle_res.summary,
                                proxy_score_at_detection=t.proxy_score,
                                oracle_score=oracle_res.oracle_score,
                                oracle_valid=oracle_res.is_valid,
                                detected_phase=phase,
                            )
                        )
                        new_mismatches += 1

                # Review evaluator patches against M and non-regression cases
                harness, committed_eval, _ = self.reviewer.review_evaluation_pool(
                    current_harness=harness,
                    candidates=eval_pool,
                    mismatch_set=mismatch_set,
                    task=self.task,
                )
                if new_mismatches > 0 or committed_eval:
                    self.policy.on_eval_harness_updated()
            else:
                best_oracle_this_phase = best_proxy

            # Review guidance patches on validation split
            harness, committed_guidance, val_score = self.reviewer.review_guidance_pool(
                current_harness=harness,
                candidates=guidance_pool,
                task=self.task,
            )

            harness_history.append(harness.clone())

            num_eps = len(phase_trajectories)
            mean_proxy = (
                sum(t.proxy_score for t in phase_trajectories) / num_eps if num_eps else 0.0
            )
            avg_turns = (
                sum(len(t.turns) for t in phase_trajectories) / num_eps if num_eps else 0.0
            )
            edits_per_ep = (
                sum(t.edit_ops_count for t in phase_trajectories) / num_eps if num_eps else 0.0
            )
            reads_per_ep = (
                sum(t.read_ops_count for t in phase_trajectories) / num_eps if num_eps else 0.0
            )

            pm = PhaseMetrics(
                phase=phase,
                num_episodes=num_eps,
                mean_proxy_score=mean_proxy,
                best_proxy_score=best_proxy,
                best_oracle_score=best_oracle_this_phase,
                exploit_gap=exploit_gap,
                mismatch_set_size=len(mismatch_set),
                new_mismatches=new_mismatches,
                guidance_pool_size=len(guidance_pool),
                eval_pool_size=len(eval_pool),
                committed_guidance=committed_guidance,
                committed_eval=committed_eval,
                avg_turns_per_ep=avg_turns,
                tool_edits_per_ep=edits_per_ep,
                read_ops_per_ep=reads_per_ep,
                validation_score=val_score,
                grpo_stats=last_grpo_stats,
            )
            phase_metrics_list.append(pm)

            if out_root:
                self._save_harness_snapshot(out_root / f"phase_{phase}", harness, pm)

        return HASERunResult(
            final_harness=harness,
            phase_metrics=phase_metrics_list,
            mismatch_set=mismatch_set,
            best_valid_solution=best_valid_solution,
            best_valid_oracle_score=best_valid_oracle_score,
            harness_history=harness_history,
        )

    @staticmethod
    def _save_harness_snapshot(
        folder: Path, harness: HarnessState, metrics: PhaseMetrics | None = None
    ) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for fname, content in harness.files.items():
            (folder / fname).write_text(content, encoding="utf-8")
        if metrics is not None:
            (folder / "metrics.json").write_text(
                json.dumps(metrics.to_dict(), indent=2), encoding="utf-8"
            )
