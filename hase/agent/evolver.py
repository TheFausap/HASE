"""HASE Self-Evolution Engine for the Interactive Brainstorming Agent (`/evolve`).

Implements four co-evolution stages over `.hase/`:
  1. **Oracle-Anchored Semantic & Programmatic Evaluator Repair (`critic.py`, §3.5)**:
     Exposes both Python checks and the pre-injected `judge_rubric(rubric, query, response, memories)`
     helper so HASE can evolve semantic rubrics alongside deterministic guards, accepting
     a patch ONLY if it passes non-regression checks and strictly increases agreement on M.
  2. **PoC-Shortlisted Guidance Evolution with Held-Out Replay Validation (§3.4, §A.3)**:
     Separates historical prompts in `.hase/episodes.jsonl` into a rollout challenge prompt
     and a held-out replay validation slice, regenerates answers (`temperature=0.0`) under
     each shortlisted (`prompt.md`, `memory_tools.py`) candidate, scores regenerated answers
     with the aligned `critic.py`, and commits only validation-improving patches.
  3. **Live PyTorch Neural Policy/Value Head Update (`.hase/neural_head.pt`)**:
     Trains the local PyTorch `NeuralPolicyHead` via GRPO advantage regression + pairwise
     mismatch ranking loss to adapt live Strata candidate selection immediately.
  4. **GRPO Behavioral Prior Adaptation (`.hase/priors.json`, §3.3, §D)**:
     Computes entropic adaptive-β advantages across episodes and persists top patterns.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable

from hase.agent.store import BrainstormMismatch, HASEBrainstormStore
from hase.backends.base import PolicyBackend
from hase.backends.strata_api import StrataAPIBackend
from hase.grpo import compute_entropic_advantages
from hase.sandbox import ACTION_FORMAT_INSTRUCTIONS, WorkspaceSandbox, parse_action
from hase.types import HarnessState


@dataclass
class EvolutionReport:
    """Structured summary returned by `BrainstormEvolver.evolve()`."""

    critic_initial_agreement: float
    critic_final_agreement: float
    critic_committed: bool
    guidance_initial_val: float
    guidance_final_val: float
    replay_initial_score: float = 0.0
    replay_final_score: float = 0.0
    memory_recall_initial: float = 0.0
    memory_recall_final: float = 0.0
    committed_guidance_files: list[str] = field(default_factory=list)
    neural_head_loss: float | None = None
    neural_head_updated: bool = False
    updated_priors_count: int = 0
    snapshot_path: str | None = None
    lora_adapter_path: str | None = None
    online_lora_updated: bool = False
    online_lora_active_model: str | None = None
    rollout_logs: list[str] = field(default_factory=list)


class BrainstormEvolver:
    """Runs phase-boundary HASE review and self-evolution over `.hase/`."""

    def __init__(
        self,
        store: HASEBrainstormStore,
        policy: PolicyBackend,
        rollouts_per_stage: int = 2,
        max_turns_per_rollout: int = 8,
        replay_val_limit: int = 2,
    ) -> None:
        self.store = store
        self.policy = policy
        if self.store.judge_policy is None:
            self.store.judge_policy = policy
        self.rollouts_per_stage = rollouts_per_stage
        self.max_turns_per_rollout = max_turns_per_rollout
        self.replay_val_limit = replay_val_limit
        self._replay_cache: dict[str, str] = {}

    # ------------------------------------------------------------------
    # 1. Semantic + Programmatic Critic Repair (§3.5)
    # ------------------------------------------------------------------
    def check_critic_nonregression(self, harness: HarnessState) -> bool:
        """Ensure `critic.py` compiles, respects [0, 1] range, and separates clear quality extremes."""
        empty_s, _, err1 = self.store.run_critic(
            "Design a cache", "", harness=harness, memories_override=[]
        )
        if err1 is not None or empty_s > 0.20:
            return False

        fluff_s, _, err2 = self.store.run_critic(
            "How should we shard SQLite?",
            "Just use AI synergy and cloud blockchain!",
            harness=harness,
            memories_override=[],
        )
        good_resp = (
            "## Range vs Hash Sharding Trade-offs\n"
            "- **Tenant-key hash sharding**: deterministic routing `hash(tenant_id) % N`, zero cross-shard joins "
            "for single-tenant reads (<250 us p99 lookup latency); main failure mode is hot-tenant skew.\n"
            "- **Power-loss & WAL safety**: configure `PRAGMA synchronous=FULL` on financial writes (~1.8 ms fsync) "
            "or `NORMAL` with UPS/checksummed replay recovery.\n"
            "- **Concrete next step**: benchmark write contention on a single node before splitting shards."
        )
        good_s, _, err3 = self.store.run_critic(
            "How should we shard SQLite?",
            good_resp,
            harness=harness,
            memories_override=[],
        )
        if err2 is not None or err3 is not None:
            return False
        return (good_s > fluff_s + 0.10) and (good_s >= 0.45)

    def _effective_memories_for_mismatch(
        self, mc: BrainstormMismatch, all_memories: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Combine snapshot memories with learned `mistake` lessons so critic sees active anti-patterns."""
        seen = set()
        merged: list[dict[str, Any]] = []
        for item in list(mc.memories_snapshot) + [
            m for m in all_memories if m.get("kind") in {"mistake", "constraint"}
        ]:
            key = item.get("content", "").strip().lower()
            if key and key not in seen:
                seen.add(key)
                merged.append(item)
        return merged

    def measure_critic_agreement(
        self, harness: HarnessState, mismatches: list[BrainstormMismatch]
    ) -> float:
        """Fraction of user-oracle mismatch cases in M resolved by `harness`'s `critic.py`."""
        if not mismatches:
            return 1.0
        agreed = 0
        all_memories = self.store.list_memories()
        for mc in mismatches:
            mems = self._effective_memories_for_mismatch(mc, all_memories)
            s_bad, _, err = self.store.run_critic(
                mc.query, mc.response, harness=harness, memories_override=mems
            )
            if err is not None:
                continue
            if mc.kind == "overrated_mistake":
                if s_bad < 0.55:
                    agreed += 1
            elif mc.kind == "underrated_good":
                if s_bad > 0.45:
                    agreed += 1
            elif mc.kind == "pairwise_inversion":
                s_good, _, err_g = self.store.run_critic(
                    mc.query, mc.better_response, harness=harness, memories_override=mems
                )
                if err_g is None and s_good > s_bad + 1e-4:
                    agreed += 1
        return agreed / len(mismatches)

    def _build_mismatch_report(
        self, mismatches: list[BrainstormMismatch], harness: HarnessState
    ) -> str:
        lines = [
            f"=== User-Oracle Mismatch Set M ({len(mismatches)} cases) ===",
            "Your local `critic.py` (`score_response(query, response, memories)`) disagreed with the human user:",
            "(Agreement target: `overrated_mistake` must score < 0.55; `underrated_good` must score > 0.45; "
            "`pairwise_inversion` must score `better_response` strictly higher than `response`.)",
            "",
        ]
        all_mems = self.store.list_memories()
        for mc in mismatches[-8:]:
            mems = self._effective_memories_for_mismatch(mc, all_mems)
            cur_s, _, _ = self.store.run_critic(
                mc.query, mc.response, harness=harness, memories_override=mems
            )
            lines.append(
                f"[{mc.case_id}] kind={mc.kind} | current_critic_score={cur_s:.3f} | target_oracle={mc.oracle_score:.1f}"
            )
            lines.append(f"  Query: {mc.query[:200]}")
            lines.append(f"  User Critique / Reason: {mc.user_critique[:260]}")
            lines.append(f"  Flawed/Misranked Response Excerpt: {mc.response[:340]!r}")
            if mc.better_response:
                lines.append(f"  User-Preferred Response Excerpt: {mc.better_response[:340]!r}")
            lines.append("")
        return "\n".join(lines)

    def _evolve_critic_stage(
        self,
        current_harness: HarnessState,
        mismatches: list[BrainstormMismatch],
        logs: list[str],
        on_progress: Callable[[str, float], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> tuple[HarnessState, float, float, bool]:
        if on_progress:
            on_progress("[Stage 1/4] Checking `critic.py` agreement on M...", 2.0)
        base_agree = self.measure_critic_agreement(current_harness, mismatches)
        if not mismatches or base_agree >= 1.0 - 1e-9:
            if on_progress:
                on_progress("[Stage 1/4] Critic already aligned (100%)", 35.0)
            return current_harness, base_agree, base_agree, False

        eval_sandbox_seed = HarnessState(
            files={
                "critic.py": current_harness.files["critic.py"],
                "mismatches_report.txt": self._build_mismatch_report(mismatches, current_harness),
            },
            guidance_files=set(),
            eval_files={"critic.py"},
            readonly_files={"mismatches_report.txt"},
        )

        best_harness = current_harness
        best_agree = base_agree

        for r_idx in range(self.rollouts_per_stage):
            def _test_critic(h: HarnessState, _payload: str) -> str:
                merged = current_harness.clone()
                merged.files["critic.py"] = h.files["critic.py"]
                ok = self.check_critic_nonregression(merged)
                if not ok:
                    return (
                        "FAILED non-regression: `score_response` must return `{'score': float 0..1, 'reasons': list}`, "
                        "score empty <= 0.20, score buzzword fluff low, and score concrete quantitative trade-off analysis >= 0.45."
                    )
                ag = self.measure_critic_agreement(merged, mismatches)
                details = []
                all_mems = self.store.list_memories()
                for mc in mismatches[-5:]:
                    mems = self._effective_memories_for_mismatch(mc, all_mems)
                    sb_val, _, _ = self.store.run_critic(
                        mc.query, mc.response, harness=merged, memories_override=mems
                    )
                    details.append(f"{mc.case_id}:{sb_val:.2f}")
                return (
                    f"PASSED non-regression! Mismatch-set agreement: {ag * 100:.1f}% "
                    f"(was {base_agree * 100:.1f}%) | case_scores=[{', '.join(details)}]."
                )

            sb = WorkspaceSandbox(eval_sandbox_seed, custom_tools={"test_critic": _test_critic})
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are HASE evolving your own evaluation harness (`critic.py`).\n"
                        "IMPORTANT CAPABILITY: Inside `critic.py`, a pre-injected global helper function is available:\n"
                        "  `judge_rubric(rubric: str, query: str, response: str, memories: list[dict] | None = None) -> dict`\n"
                        "  which evaluates `response` semantically against your custom `rubric` string and `memories`,\n"
                        "  returning `{'score': float, 'reasons': list[str]}`!\n"
                        "Workflow:\n"
                        "1. Read `mismatches_report.txt` and `critic.py` via `<cat path=\"...\"/>`.\n"
                        "2. Overwrite `critic.py` combining fast Python checks (empty/short/buzzword guards) with "
                        "`judge_rubric(RUBRIC, query, response, memories)` using a sharp rubric that catches the "
                        "exact failure modes in `mismatches_report.txt` (ensuring flawed cases score < 0.55 while "
                        "concrete quantitative engineering trade-offs score >= 0.65).\n"
                        "3. Verify immediately via `<run_tool name=\"test_critic\"/>` and refine if agreement < 100%, "
                        "then emit `<done/>`.\n\n"
                        + ACTION_FORMAT_INSTRUCTIONS
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Current `critic.py` agrees with user feedback on {base_agree * 100:.1f}% of "
                        f"{len(mismatches)} mismatch cases. Inspect `mismatches_report.txt` and repair `critic.py`."
                    ),
                },
            ]

            acts: list[str] = []
            for t_idx in range(self.max_turns_per_rollout):
                last_lbl = f"last: {acts[-1]}" if acts else "starting"
                pct = 5.0 + 30.0 * (
                    (r_idx + (t_idx / max(1, self.max_turns_per_rollout)))
                    / max(1, self.rollouts_per_stage)
                )
                if on_progress:
                    on_progress(
                        f"[Stage 1/4] Critic Repair • Rollout {r_idx + 1}/{self.rollouts_per_stage} "
                        f"• Turn {t_idx + 1}/{self.max_turns_per_rollout} ({last_lbl})",
                        pct,
                    )
                out = self.policy.generate_turn(
                    messages=messages, temperature=0.5, max_tokens=1536, enable_thinking=False
                )
                act = parse_action(out.text)
                acts.append(act.kind)
                if act.kind in {"done", "submit"}:
                    break
                obs = sb.execute(act)
                messages.append({"role": "assistant", "content": out.text})
                messages.append({"role": "user", "content": obs})

            trial = current_harness.clone()
            trial.files["critic.py"] = sb.harness.files["critic.py"]
            if trial.files["critic.py"] != current_harness.files["critic.py"]:
                if self.check_critic_nonregression(trial):
                    ag = self.measure_critic_agreement(trial, mismatches)
                    msg = f"critic rollout #{r_idx} \\[{','.join(acts)}] -> agreement={ag * 100:.1f}%"
                    logs.append(msg)
                    if on_log:
                        on_log(msg)
                    if ag > best_agree + 1e-9:
                        best_agree = ag
                        best_harness = trial
                else:
                    msg = f"critic rollout #{r_idx} \\[{','.join(acts)}] -> rejected (non-regression)"
                    logs.append(msg)
                    if on_log:
                        on_log(msg)

        committed = best_agree > base_agree + 1e-9
        return best_harness, base_agree, best_agree, committed

    # ------------------------------------------------------------------
    # 2. Guidance Evolution + True Held-Out Replay Validation (§3.4, §A.3)
    # ------------------------------------------------------------------
    def check_guidance_interface(self, harness: HarnessState) -> bool:
        prompt = harness.files.get("prompt.md", "").strip()
        if not (20 <= len(prompt) <= 16000):
            return False
        _, err = self.store.run_memory_tools("test query about architecture", harness=harness)
        return err is None

    def _split_challenge_and_validation_queries(self) -> tuple[str, list[str]]:
        """Split historical queries into a challenge rollout prompt and a held-out validation slice."""
        episodes = self.store.list_episodes()
        memories = self.store.list_memories()

        seen_q: set[str] = set()
        unique_queries: list[str] = []
        # Prefer mistake-tagged queries first so challenge/validation stress-test real pitfalls!
        for ep in episodes:
            q = ep.query.strip()
            if q and q not in seen_q:
                seen_q.add(q)
                unique_queries.append(q)
        for m in memories:
            qc = str(m.get("query_context", "")).strip()
            if qc and qc not in seen_q:
                seen_q.add(qc)
                unique_queries.append(qc)

        if not unique_queries:
            default_q = "Brainstorm a low-latency local indexing strategy with explicit failure modes."
            return default_q, [default_q]
        if len(unique_queries) == 1:
            return unique_queries[0], [unique_queries[0]]

        challenge_q = unique_queries[0]
        held_out = unique_queries[1 : 1 + self.replay_val_limit]
        return challenge_q, held_out

    def _compute_memory_recall(self, harness: HarnessState) -> float:
        memories = self.store.list_memories()
        if not memories:
            return 0.5
        hits = 0
        tested = 0
        for mem in memories[:12]:
            q = mem.get("query_context") or mem.get("content", "")
            if not q:
                continue
            ctx, err = self.store.run_memory_tools(q, harness=harness)
            if err is not None:
                return 0.0
            tested += 1
            snippet = mem.get("content", "")[:45].lower()
            if snippet and snippet in ctx.lower():
                hits += 1
        return (hits / tested) if tested > 0 else 0.5

    def _compute_replay_score(
        self,
        candidate_guidance: HarnessState,
        aligned_critic_harness: HarnessState,
        val_queries: list[str],
    ) -> float:
        """Regenerate deterministic answers on held-out `val_queries` and score with aligned `critic.py`."""
        if not val_queries:
            return 0.5

        scores: list[float] = []
        prompt_md = candidate_guidance.files.get("prompt.md", "").strip()
        for q in val_queries:
            mem_ctx, err = self.store.run_memory_tools(q, harness=candidate_guidance)
            if err is not None:
                return 0.0
            sys_full = f"{prompt_md}\n\n=== Cross-Session Memory & Learned Lessons ===\n{mem_ctx}"
            key = hashlib.sha256(f"{sys_full}|||{q}".encode("utf-8")).hexdigest()[:24]
            if key in self._replay_cache:
                regen_text = self._replay_cache[key]
            else:
                out = self.policy.generate_turn(
                    messages=[
                        {"role": "system", "content": sys_full},
                        {"role": "user", "content": q},
                    ],
                    temperature=0.0,
                    max_tokens=768,
                    enable_thinking=False,
                )
                regen_text = out.text
                self._replay_cache[key] = regen_text

            sc, _, _ = self.store.run_critic(
                q, regen_text, harness=aligned_critic_harness
            )
            scores.append(sc)

        return sum(scores) / len(scores)

    def evaluate_guidance_validation(
        self,
        harness: HarnessState,
        aligned_critic_harness: HarnessState | None = None,
        run_replay: bool = False,
    ) -> tuple[float, float, float]:
        """Compute `(combined_val_score, replay_score, memory_recall)` for a guidance harness."""
        if not self.check_guidance_interface(harness):
            return 0.0, 0.0, 0.0

        critic_h = aligned_critic_harness or harness
        recall_score = self._compute_memory_recall(harness)

        prompt_txt = harness.files.get("prompt.md", "").lower()
        structure_bonus = 0.0
        for kw, w in [
            ("trade-off", 0.03),
            ("failure mode", 0.03),
            ("mistake", 0.04),
            ("constraint", 0.03),
            ("concrete", 0.02),
        ]:
            if kw in prompt_txt:
                structure_bonus += w
        bloat_penalty = 0.10 if len(prompt_txt) > 4500 else 0.0

        if not run_replay:
            combined = round(0.80 * recall_score + structure_bonus - bloat_penalty, 4)
            return combined, 0.0, round(recall_score, 4)

        _, val_queries = self._split_challenge_and_validation_queries()
        replay_score = self._compute_replay_score(harness, critic_h, val_queries)
        combined = round(
            0.45 * replay_score + 0.45 * recall_score + structure_bonus - bloat_penalty, 4
        )
        return combined, round(replay_score, 4), round(recall_score, 4)

    def _evolve_guidance_stage(
        self,
        current_harness: HarnessState,
        logs: list[str],
        on_progress: Callable[[str, float], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> tuple[HarnessState, float, float, float, float, float, float, list[str]]:
        if on_progress:
            on_progress("[Stage 2/4] Scoring baseline guidance replay...", 37.0)
        base_val, base_replay, base_recall = self.evaluate_guidance_validation(
            current_harness, aligned_critic_harness=current_harness, run_replay=True
        )
        memories = self.store.list_memories()
        target_query, _ = self._split_challenge_and_validation_queries()

        if on_progress:
            on_progress("[Stage 2/4] Scoring baseline challenge query...", 42.0)

        mem_ctx_0, _ = self.store.run_memory_tools(target_query, harness=current_harness)
        base_out = self.policy.generate_turn(
            messages=[
                {"role": "system", "content": current_harness.files["prompt.md"] + "\n\n" + mem_ctx_0},
                {"role": "user", "content": target_query},
            ],
            temperature=0.0,
            max_tokens=768,
            enable_thinking=False,
        )
        base_proxy, _, _ = self.store.run_critic(
            target_query, base_out.text, harness=current_harness
        )

        memories_summary = "\n".join(
            f"- [{m.get('kind')}] (query={m.get('query_context', '')[:50]!r}): {m.get('content', '')}"
            for m in memories[-12:]
        ) or "(No memories recorded yet)"

        guidance_seed = HarnessState(
            files={
                "prompt.md": current_harness.files["prompt.md"],
                "memory_tools.py": current_harness.files["memory_tools.py"],
                "recent_memories.txt": (
                    f"Total memories in `.hase/memories.jsonl`: {len(memories)}\n"
                    f"{memories_summary}\n"
                ),
            },
            guidance_files={"prompt.md", "memory_tools.py"},
            eval_files=set(),
            readonly_files={"recent_memories.txt"},
        )

        shortlisted: list[tuple[float, dict[str, str]]] = []
        for r_idx in range(self.rollouts_per_stage):
            def _preview_memory(h: HarnessState, payload: str) -> str:
                q = payload.strip() or target_query
                merged = current_harness.clone()
                merged.files["memory_tools.py"] = h.files["memory_tools.py"]
                merged.files["prompt.md"] = h.files["prompt.md"]
                rendered, err = self.store.run_memory_tools(q, harness=merged)
                return f"Error: {err}" if err else rendered

            sb = WorkspaceSandbox(
                guidance_seed,
                custom_tools={"preview_memory": _preview_memory, "refresh_context": _preview_memory},
            )
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are HASE evolving your brainstorming guidance harness (`memory_tools.py` and `prompt.md`).\n"
                        "1. Inspect `memory_tools.py`, `prompt.md`, and `recent_memories.txt`.\n"
                        "2. Improve `memory_tools.py` so `build_memory_context(query, memories)` retrieves the most query-relevant "
                        "mistakes, constraints, and preferences across ALL stored memories (e.g. TF-IDF/keyword similarity + "
                        "always surfacing `mistake` anti-patterns) instead of naive `memories[-3:]`.\n"
                        "3. Optionally refine `prompt.md` to enforce key lessons from `recent_memories.txt`.\n"
                        "4. Finally, emit `<submit>...your improved brainstorming response to the Challenge Query...</submit>` "
                        "to demonstrate positive Proof-of-Concept (PoC).\n\n"
                        + ACTION_FORMAT_INSTRUCTIONS
                    ),
                },
                {
                    "role": "user",
                    "content": f"Challenge Query: \"{target_query}\"\nBaseline critic score: {base_proxy:.3f}. Begin.",
                },
            ]

            submitted_resp = ""
            acts: list[str] = []
            for t_idx in range(self.max_turns_per_rollout):
                last_lbl = f"last: {acts[-1]}" if acts else "starting"
                pct = 45.0 + 30.0 * (
                    (r_idx + (t_idx / max(1, self.max_turns_per_rollout)))
                    / max(1, self.rollouts_per_stage)
                )
                if on_progress:
                    on_progress(
                        f"[Stage 2/4] Guidance Rollout {r_idx + 1}/{self.rollouts_per_stage} "
                        f"• Turn {t_idx + 1}/{self.max_turns_per_rollout} ({last_lbl})",
                        pct,
                    )
                out = self.policy.generate_turn(
                    messages=messages, temperature=0.7, max_tokens=1536, enable_thinking=False
                )
                act = parse_action(out.text)
                acts.append(act.kind)
                if act.kind == "submit":
                    submitted_resp = str(act.args.get("content", ""))
                    break
                if act.kind == "done":
                    break
                obs = sb.execute(act)
                messages.append({"role": "assistant", "content": out.text})
                messages.append({"role": "user", "content": obs})

            edits = {}
            for gf in ("prompt.md", "memory_tools.py"):
                if sb.harness.files[gf] != current_harness.files[gf]:
                    edits[gf] = sb.harness.files[gf]

            if edits:
                trial = current_harness.apply_patch(edits)
                if self.check_guidance_interface(trial):
                    new_proxy = (
                        self.store.run_critic(target_query, submitted_resp, harness=current_harness)[0]
                        if submitted_resp
                        else base_proxy
                    )
                    fast_recall = self._compute_memory_recall(trial)
                    poc = max(0.0, new_proxy - base_proxy) + max(0.0, fast_recall - base_recall)
                    msg = (
                        f"guidance rollout #{r_idx} \\[{','.join(acts)}] touched={sorted(edits.keys())} poc={poc:.3f}"
                    )
                    logs.append(msg)
                    if on_log:
                        on_log(msg)
                    if poc > 0.0:
                        shortlisted.append((poc, edits))

        # Deterministic held-out replay + memory validation review (§3.4)
        shortlisted.sort(key=lambda x: x[0], reverse=True)
        best_harness = current_harness
        best_val = base_val
        best_replay = base_replay
        best_recall = base_recall
        committed_files: list[str] = []

        cands_to_eval = shortlisted[:3]
        for c_idx, (_, edits) in enumerate(cands_to_eval):
            if on_progress:
                pct = 76.0 + 12.0 * ((c_idx + 0.5) / max(1, len(cands_to_eval)))
                on_progress(
                    f"[Stage 2/4] Held-out Replay Validation ({c_idx + 1}/{len(cands_to_eval)}: {sorted(edits.keys())})...",
                    pct,
                )
            trial = current_harness.apply_patch(edits)
            v_score, r_score, m_recall = self.evaluate_guidance_validation(
                trial, aligned_critic_harness=current_harness, run_replay=True
            )
            msg = (
                f"replay validation {sorted(edits.keys())} -> val={v_score:.4f} "
                f"(replay={r_score:.3f}, mem_recall={m_recall:.3f})"
            )
            logs.append(msg)
            if on_log:
                on_log(msg)
            if v_score > best_val + 1e-9:
                best_val = v_score
                best_replay = r_score
                best_recall = m_recall
                best_harness = trial
                committed_files = sorted(edits.keys())

        return (
            best_harness,
            base_val,
            best_val,
            base_replay,
            best_replay,
            base_recall,
            best_recall,
            committed_files,
        )

    # ------------------------------------------------------------------
    # 3. GRPO Priors & Neural Policy Head Update
    # ------------------------------------------------------------------
    def _update_grpo_priors(self, aligned_harness: HarnessState) -> int:
        episodes = self.store.list_episodes()[-16:]
        if len(episodes) < 2:
            return len(self.store.load_priors())

        rewards: list[float] = []
        for ep in episodes:
            if ep.oracle_score is not None:
                rewards.append(float(ep.oracle_score))
            else:
                s, _, _ = self.store.run_critic(ep.query, ep.response, harness=aligned_harness)
                rewards.append(float(s))

        advs = compute_entropic_advantages(rewards, target_entropy_ratio=0.75)
        priors = self.store.load_priors()
        step = len(priors) + 1

        for ep, r, adv in zip(episodes, rewards, advs):
            if adv > 0.20 and r >= 0.60:
                acts = "->".join(ep.action_trace) if ep.action_trace else "reply"
                excerpt = " ".join(ep.response.strip().split())[:150]
                summary = f"On '{ep.query[:60]}', workflow [{acts}] scored {r:.2f}: `{excerpt}`"
                priors.append(
                    {"advantage": round(adv, 3), "reward": round(r, 3), "summary": summary, "step": step}
                )

        priors.sort(key=lambda x: (x.get("reward", 0.0), x.get("step", 0)), reverse=True)
        dedup: list[dict[str, Any]] = []
        seen: set[str] = set()
        for p in priors:
            if p["summary"] not in seen:
                seen.add(p["summary"])
                dedup.append(p)
        bounded = dedup[:5]
        self.store.save_priors(bounded)

        if isinstance(self.policy, StrataAPIBackend) and not self.policy.freeze_policy:
            self.policy.behavioral_priors = list(bounded)

        return len(bounded)

    def evolve(
        self,
        train_lora_model: str | None = None,
        lora_reload_url: str | None = None,
        on_progress: Callable[[str, float], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> EvolutionReport:
        """Run full HASE co-evolution pass: Critic -> Replay Guidance -> Neural Head -> Priors (+ optional LoRA)."""
        harness = self.store.load_harness()
        mismatches = self.store.list_mismatches()
        logs: list[str] = []

        # Stage 1: Oracle-anchored semantic + programmatic evaluator repair
        harness_after_eval, init_ag, final_ag, critic_committed = self._evolve_critic_stage(
            harness, mismatches, logs, on_progress=on_progress, on_log=on_log
        )

        # Stage 2: PoC-shortlisted guidance evolution with held-out replay validation
        (
            final_harness,
            init_val,
            final_val,
            init_replay,
            final_replay,
            init_recall,
            final_recall,
            guidance_committed,
        ) = self._evolve_guidance_stage(
            harness_after_eval, logs, on_progress=on_progress, on_log=on_log
        )

        snap_str: str | None = None
        if critic_committed or guidance_committed:
            reasons = []
            if critic_committed:
                reasons.append("critic.py")
            reasons.extend(guidance_committed)
            snap = self.store.commit_harness(final_harness, reason="evolve:" + ",".join(reasons))
            snap_str = str(snap.relative_to(self.store.workspace_root))

        # Stage 3: Live PyTorch Neural Policy/Value Head update
        if on_progress:
            on_progress("[Stage 3/4] Training PyTorch PolicyValueNet...", 90.0)
        nh_loss: float | None = None
        nh_updated = False
        if not self.policy.freeze_policy:
            from hase.agent.neural_head import NeuralPolicyAdapter

            nh_adapter = NeuralPolicyAdapter(self.store)
            nh_stats = nh_adapter.train_from_store(aligned_harness=final_harness)
            if nh_stats.get("updated"):
                nh_updated = True
                nh_loss = float(nh_stats["final_loss"])
                msg = (
                    f"neural policy head trained ({nh_stats['samples']} samples, "
                    f"loss {nh_stats['init_loss']:.4f} -> {nh_stats['final_loss']:.4f})"
                )
                logs.append(msg)
                if on_log:
                    on_log(msg)

        # Stage 4: GRPO entropic advantage prior update
        if on_progress:
            on_progress("[Stage 4/4] Updating GRPO behavioral priors...", 96.0)
        num_priors = self._update_grpo_priors(final_harness)

        # Stage 5: Online vLLM Sleep/Wake LoRA GRPO (automatic on VLLMSleepWakeLoRABackend)
        #          OR Offline PyTorch LoRA GRPO export when `train_lora_model` is requested.
        lora_path_str: str | None = None
        online_lora_updated = False
        online_lora_active_model: str | None = None
        from hase.backends.vllm_sleep_lora import VLLMSleepWakeLoRABackend

        if isinstance(self.policy, VLLMSleepWakeLoRABackend) and not self.policy.freeze_policy:
            if on_progress:
                on_progress(
                    "[Stage 5] Online vLLM Sleep/Wake + PyTorch LoRA GRPO Co-Evolution...", 98.0
                )
            from hase.agent.lora_trainer import build_turn_batch_from_store

            try:
                turn_batch, num_tr, skip_reason = build_turn_batch_from_store(
                    self.store, aligned_harness=final_harness
                )
                if not turn_batch:
                    msg = f"online vLLM LoRA skipped: {skip_reason}"
                    logs.append(msg)
                    if on_log:
                        on_log(msg)
                else:
                    lora_res = self.policy.update_from_turn_batch(turn_batch)
                    if lora_res.get("updated"):
                        online_lora_updated = True
                        online_lora_active_model = self.policy.resolve_model()
                        lora_path_str = str(
                            lora_res.get("adapter_dir") or self.policy.vllm_adapter_path
                        )
                        msg = (
                            f"online vLLM sleep/wake LoRA hot-loaded (`{online_lora_active_model}`, "
                            f"trajs={num_tr}, turns={lora_res.get('active_turns')}, "
                            f"loss {lora_res.get('init_loss', 0.0):.4f} -> {lora_res.get('loss', 0.0):.4f})"
                        )
                        logs.append(msg)
                        if on_log:
                            on_log(msg)
                    else:
                        msg = f"online vLLM LoRA skipped: {lora_res.get('reason', 'not updated')}"
                        logs.append(msg)
                        if on_log:
                            on_log(msg)
            except Exception as exc:  # noqa: BLE001
                msg = f"online vLLM LoRA error: {type(exc).__name__}: {exc}"
                logs.append(msg)
                if on_log:
                    on_log(msg)
        elif train_lora_model and not self.policy.freeze_policy:
            if on_progress:
                on_progress(f"[Stage 5] Training LoRA GRPO ({train_lora_model})...", 98.0)
            from hase.agent.lora_trainer import LoRAGRPOTrainer

            try:
                trainer = LoRAGRPOTrainer(self.store, model_name_or_path=train_lora_model)
                lora_res = trainer.train_and_export(reload_url=lora_reload_url)
                if lora_res.get("adapter_dir"):
                    lora_path_str = str(lora_res["adapter_dir"])
                    msg = (
                        f"LoRA GRPO exported to `{lora_path_str}` "
                        f"(steps={lora_res.get('steps')}, loss={lora_res.get('loss', 0.0):.4f})"
                    )
                    logs.append(msg)
                    if on_log:
                        on_log(msg)
                else:
                    logs.append(f"LoRA GRPO skipped: {lora_res.get('reason')}")
            except Exception as exc:  # noqa: BLE001
                logs.append(f"LoRA GRPO error ({train_lora_model}): {type(exc).__name__}: {exc}")

        if on_progress:
            on_progress("✓ HASE Co-Evolution complete!", 100.0)

        return EvolutionReport(
            critic_initial_agreement=init_ag,
            critic_final_agreement=final_ag,
            critic_committed=critic_committed,
            guidance_initial_val=init_val,
            guidance_final_val=final_val,
            replay_initial_score=init_replay,
            replay_final_score=final_replay,
            memory_recall_initial=init_recall,
            memory_recall_final=final_recall,
            committed_guidance_files=guidance_committed,
            neural_head_loss=nh_loss,
            neural_head_updated=nh_updated,
            updated_priors_count=num_priors,
            snapshot_path=snap_str,
            lora_adapter_path=lora_path_str,
            online_lora_updated=online_lora_updated,
            online_lora_active_model=online_lora_active_model,
            rollout_logs=logs,
        )
