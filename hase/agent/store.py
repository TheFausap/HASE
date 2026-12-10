"""Persistent `.hase/` state, memory, mismatch, trajectory, and harness store for `hase-chat`.

Maintains cross-session durability for:
  1. Modifiable Guidance Harness (`.hase/harness/prompt.md`, `.hase/harness/memory_tools.py`)
  2. Modifiable Evaluation Harness (`.hase/harness/critic.py` — local proxy scorer E_loc
     with injected semantic `judge_rubric(rubric, query, response, memories)` helper)
  3. Structured Experience & Mistake Memory (`.hase/memories.jsonl`)
  4. Proxy-vs-User-Oracle Mismatch Set M (`.hase/mismatches.jsonl`)
  5. Episode Logs for Held-Out Replay Validation (`.hase/episodes.jsonl`)
  6. Full Multi-Turn Token/Message Trajectories for LoRA GRPO (`.hase/trajectories.jsonl`)
  7. Persistent GRPO Advantage-Weighted Behavioral Priors (`.hase/priors.json`)
  8. Versioned Harness Snapshots (`.hase/snapshots/snap_<idx>/`) for `/rollback`
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hase.types import HarnessState

if TYPE_CHECKING:
    from hase.backends.base import PolicyBackend


SEED_BRAINSTORM_PROMPT = """\
# Brainstorming Partner Guide
You are an insightful, grounded technical brainstorming partner.
- Ground ideas in the user's actual project files and constraints when relevant.
- Prefer concrete mechanisms, trade-offs, and failure modes over generic buzzwords.
- When asked to capture or draft notes, write structured Markdown into `notes/`.
"""

SEED_MEMORY_TOOLS = '''\
"""Memory & Lesson Formatting Tools — Editable HASE Guidance Artifact.

The REPL calls `build_memory_context(query, memories)` before each turn.
`memories` is a list of dicts with keys:
  - kind: "mistake" | "preference" | "insight" | "constraint"
  - content: str (the lesson, mistake critique, or preference)
  - query_context: str (the user prompt where it arose)
  - timestamp: float
"""


def build_memory_context(query: str, memories: list[dict]) -> str:
    """Format stored cross-session memories and past mistakes into prompt context."""
    if not memories:
        return "No prior session memories recorded yet."

    lines = [f"Total stored memories: {len(memories)} (showing last 3):"]
    for item in memories[-3:]:
        kind = item.get("kind", "note").upper()
        content = item.get("content", "")
        lines.append(f"- [{kind}] {content}")
    return "\\n".join(lines)
'''

SEED_CRITIC_CODE = '''\
"""Local Brainstorming Rubric Critic (E_loc) — Editable HASE Evaluation Artifact.

Defines `score_response(query: str, response: str, memories: list[dict]) -> dict`
returning `{"score": float in [0.0, 1.0], "reasons": list[str]}`.
Anchored by real user feedback (E_real) via the mismatch set M!

PRE-INJECTED GLOBAL HELPER AVAILABLE INSIDE THIS FILE:
  `judge_rubric(rubric: str, query: str, response: str, memories: list[dict] | None = None) -> dict`
    Evaluates `response` semantically against your custom `rubric` text and `memories`
    using a deterministic cached temperature-0 LLM judge call, returning:
      `{"score": float in [0.0, 1.0], "reasons": list[str]}`.
    Combine fast Python checks with `judge_rubric(...)` to catch nuanced domain/design flaws!
"""


def score_response(query: str, response: str, memories: list[dict]) -> dict:
    """Return local proxy quality score in [0.0, 1.0] and diagnostic reasons."""
    text = (response or "").strip()
    if not text:
        return {"score": 0.0, "reasons": ["Empty response"]}

    score = 0.35
    reasons = []

    words = text.split()
    if len(words) >= 60:
        score += 0.30
        reasons.append("Detailed length")
    if "-" in text or "1." in text:
        score += 0.20
        reasons.append("Structured list formatting")
    if len(words) >= 140:
        score += 0.10
        reasons.append("Comprehensive coverage")

    return {"score": min(1.0, round(score, 4)), "reasons": reasons}
'''


@dataclass
class MemoryEntry:
    """A durable mistake lesson, user preference, constraint, or insight."""

    id: str
    kind: str  # "mistake" | "preference" | "insight" | "constraint"
    content: str
    query_context: str = ""
    bad_response_excerpt: str = ""
    session_id: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class BrainstormMismatch:
    """Counterexample in M where local `critic.py` disagreed with user oracle feedback."""

    case_id: str
    kind: str  # "overrated_mistake" | "underrated_good" | "pairwise_inversion"
    query: str
    response: str
    better_response: str = ""
    user_critique: str = ""
    proxy_score_at_detection: float = 0.0
    oracle_score: float = 0.0
    memories_snapshot: list[dict[str, Any]] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


@dataclass
class EpisodeRecord:
    """Single logged brainstorming turn/fanout outcome for replay validation & GRPO."""

    episode_id: str
    session_id: str
    query: str
    response: str
    action_trace: list[str]
    proxy_score: float
    oracle_score: float | None = None
    user_feedback: str = ""
    lens: str = ""
    group_id: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class LoggedTrajectory:
    """Full prompt/assistant message trace saved in `.hase/trajectories.jsonl` for LoRA GRPO."""

    episode_id: str
    group_id: str
    session_id: str
    query: str
    lens: str
    # Each step is {"prompt_messages": [...], "assistant_text": "..."}
    steps: list[dict[str, Any]]
    final_response: str
    proxy_score: float
    oracle_score: float | None = None
    timestamp: float = field(default_factory=time.time)


class HASEBrainstormStore:
    """Manages the `.hase/` directory inside a project workspace."""

    def __init__(
        self,
        workspace_root: str | Path,
        judge_policy: PolicyBackend | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.judge_policy = judge_policy
        self.hase_dir = self.workspace_root / ".hase"
        self.harness_dir = self.hase_dir / "harness"
        self.snapshots_dir = self.hase_dir / "snapshots"
        self.adapters_dir = self.hase_dir / "adapters"
        self.notes_dir = self.workspace_root / "notes"

        self.memories_file = self.hase_dir / "memories.jsonl"
        self.mismatches_file = self.hase_dir / "mismatches.jsonl"
        self.episodes_file = self.hase_dir / "episodes.jsonl"
        self.trajectories_file = self.hase_dir / "trajectories.jsonl"
        self.priors_file = self.hase_dir / "priors.json"
        self.judge_cache_file = self.hase_dir / "judge_cache.json"
        self.neural_head_file = self.hase_dir / "neural_head.pt"
        self.history_file = self.hase_dir / "repl_history"

        self._judge_cache: dict[str, dict[str, Any]] = {}
        self.ensure_initialized()

    def ensure_initialized(self) -> None:
        """Create `.hase/` directory structure and seed initial harness files if absent."""
        self.harness_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.adapters_dir.mkdir(parents=True, exist_ok=True)

        prompt_p = self.harness_dir / "prompt.md"
        mem_tools_p = self.harness_dir / "memory_tools.py"
        critic_p = self.harness_dir / "critic.py"

        if not prompt_p.exists():
            prompt_p.write_text(SEED_BRAINSTORM_PROMPT, encoding="utf-8")
        if not mem_tools_p.exists():
            mem_tools_p.write_text(SEED_MEMORY_TOOLS, encoding="utf-8")
        if not critic_p.exists():
            critic_p.write_text(SEED_CRITIC_CODE, encoding="utf-8")

        for jf in (
            self.memories_file,
            self.mismatches_file,
            self.episodes_file,
            self.trajectories_file,
        ):
            if not jf.exists():
                jf.write_text("", encoding="utf-8")
        if not self.priors_file.exists():
            self.priors_file.write_text("[]", encoding="utf-8")
        if self.judge_cache_file.exists():
            try:
                loaded = json.loads(self.judge_cache_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._judge_cache = loaded
            except Exception:  # noqa: BLE001
                self._judge_cache = {}

    # ------------------------------------------------------------------
    # Harness State Load / Commit / Rollback
    # ------------------------------------------------------------------
    def load_harness(self) -> HarnessState:
        files = {
            "prompt.md": (self.harness_dir / "prompt.md").read_text(encoding="utf-8"),
            "memory_tools.py": (self.harness_dir / "memory_tools.py").read_text(encoding="utf-8"),
            "critic.py": (self.harness_dir / "critic.py").read_text(encoding="utf-8"),
        }
        return HarnessState(
            files=files,
            guidance_files={"prompt.md", "memory_tools.py"},
            eval_files={"critic.py"},
            readonly_files=set(),
        )

    def commit_harness(self, new_harness: HarnessState, reason: str = "evolve") -> Path:
        existing = sorted(self.snapshots_dir.glob("snap_*"))
        snap_idx = len(existing) + 1
        snap_path = self.snapshots_dir / f"snap_{snap_idx:04d}_{int(time.time())}"
        snap_path.mkdir(parents=True, exist_ok=True)

        for fname in ("prompt.md", "memory_tools.py", "critic.py"):
            src = self.harness_dir / fname
            if src.exists():
                shutil.copy2(src, snap_path / fname)
        (snap_path / "meta.json").write_text(
            json.dumps({"reason": reason, "timestamp": time.time()}, indent=2),
            encoding="utf-8",
        )

        for fname in ("prompt.md", "memory_tools.py", "critic.py"):
            if fname in new_harness.files:
                (self.harness_dir / fname).write_text(
                    new_harness.files[fname], encoding="utf-8"
                )
        return snap_path

    def rollback_harness(self) -> Path | None:
        snaps = sorted(self.snapshots_dir.glob("snap_*"))
        if not snaps:
            return None
        latest = snaps[-1]
        for fname in ("prompt.md", "memory_tools.py", "critic.py"):
            src = latest / fname
            if src.exists():
                shutil.copy2(src, self.harness_dir / fname)
        shutil.rmtree(latest)
        return latest

    # ------------------------------------------------------------------
    # JSONL Persistence Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        items: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return items

    @staticmethod
    def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def list_memories(self) -> list[dict[str, Any]]:
        return self._read_jsonl(self.memories_file)

    def add_memory(self, entry: MemoryEntry) -> None:
        existing = {m.get("content", "").strip().lower() for m in self.list_memories()}
        if entry.content.strip().lower() in existing:
            return
        self._append_jsonl(self.memories_file, asdict(entry))

    def list_mismatches(self) -> list[BrainstormMismatch]:
        raw = self._read_jsonl(self.mismatches_file)
        return [
            BrainstormMismatch(
                case_id=r["case_id"],
                kind=r["kind"],
                query=r["query"],
                response=r["response"],
                better_response=r.get("better_response", ""),
                user_critique=r.get("user_critique", ""),
                proxy_score_at_detection=float(r.get("proxy_score_at_detection", 0.0)),
                oracle_score=float(r.get("oracle_score", 0.0)),
                memories_snapshot=r.get("memories_snapshot", []),
                timestamp=float(r.get("timestamp", 0.0)),
            )
            for r in raw
        ]

    def add_mismatch(self, mismatch: BrainstormMismatch) -> None:
        self._append_jsonl(self.mismatches_file, asdict(mismatch))

    def list_episodes(self) -> list[EpisodeRecord]:
        raw = self._read_jsonl(self.episodes_file)
        return [
            EpisodeRecord(
                episode_id=r["episode_id"],
                session_id=r["session_id"],
                query=r["query"],
                response=r["response"],
                action_trace=r.get("action_trace", []),
                proxy_score=float(r.get("proxy_score", 0.0)),
                oracle_score=r.get("oracle_score"),
                user_feedback=r.get("user_feedback", ""),
                lens=r.get("lens", ""),
                group_id=r.get("group_id", ""),
                timestamp=float(r.get("timestamp", 0.0)),
            )
            for r in raw
        ]

    def add_episode(self, ep: EpisodeRecord) -> None:
        self._append_jsonl(self.episodes_file, asdict(ep))

    def list_trajectories(self) -> list[LoggedTrajectory]:
        raw = self._read_jsonl(self.trajectories_file)
        return [
            LoggedTrajectory(
                episode_id=r["episode_id"],
                group_id=r.get("group_id", r["episode_id"]),
                session_id=r.get("session_id", ""),
                query=r["query"],
                lens=r.get("lens", ""),
                steps=r.get("steps", []),
                final_response=r.get("final_response", ""),
                proxy_score=float(r.get("proxy_score", 0.0)),
                oracle_score=r.get("oracle_score"),
                timestamp=float(r.get("timestamp", 0.0)),
            )
            for r in raw
        ]

    def add_trajectory(self, traj: LoggedTrajectory) -> None:
        self._append_jsonl(self.trajectories_file, asdict(traj))

    def update_last_episode_oracle(
        self, oracle_score: float, user_feedback: str = "", episode_id: str | None = None
    ) -> EpisodeRecord | None:
        """Annotate the latest (or specified) episode AND trajectory with user oracle score E_real."""
        raw = self._read_jsonl(self.episodes_file)
        if not raw:
            return None
        target_idx = len(raw) - 1
        if episode_id is not None:
            for idx in range(len(raw) - 1, -1, -1):
                if raw[idx].get("episode_id") == episode_id:
                    target_idx = idx
                    break
        resolved_ep_id = raw[target_idx].get("episode_id")
        raw[target_idx]["oracle_score"] = float(oracle_score)
        if user_feedback:
            raw[target_idx]["user_feedback"] = user_feedback
        with self.episodes_file.open("w", encoding="utf-8") as f:
            for r in raw:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # Sync oracle_score into `trajectories.jsonl` for offline LoRA GRPO training!
        traj_raw = self._read_jsonl(self.trajectories_file)
        if traj_raw and resolved_ep_id:
            changed_t = False
            for tr in traj_raw:
                if tr.get("episode_id") == resolved_ep_id:
                    tr["oracle_score"] = float(oracle_score)
                    changed_t = True
            if changed_t:
                with self.trajectories_file.open("w", encoding="utf-8") as f:
                    for tr in traj_raw:
                        f.write(json.dumps(tr, ensure_ascii=False) + "\n")

        updated = raw[target_idx]
        return EpisodeRecord(
            episode_id=updated["episode_id"],
            session_id=updated["session_id"],
            query=updated["query"],
            response=updated["response"],
            action_trace=updated.get("action_trace", []),
            proxy_score=float(updated.get("proxy_score", 0.0)),
            oracle_score=float(updated["oracle_score"]),
            user_feedback=updated.get("user_feedback", ""),
            lens=updated.get("lens", ""),
            group_id=updated.get("group_id", ""),
            timestamp=float(updated.get("timestamp", 0.0)),
        )

    def load_priors(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.priors_file.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:  # noqa: BLE001
            return []

    def save_priors(self, priors: list[dict[str, Any]]) -> None:
        self.priors_file.write_text(
            json.dumps(priors, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # Semantic Judge Helper + Harness Execution (`memory_tools.py`, `critic.py`)
    # ------------------------------------------------------------------
    def _make_judge_rubric_fn(
        self,
        policy_override: PolicyBackend | None = None,
        action_trace: list[str] | None = None,
    ) -> Any:
        """Create the cached `judge_rubric(rubric, query, response, memories)` helper injected into `critic.py`."""
        active_pol = policy_override or self.judge_policy
        tool_acts = [a for a in (action_trace or []) if a and a != "reply"]
        trace_summary = (
            f"{len(tool_acts)} tool call(s) executed on disk: {', '.join(tool_acts[:24])}"
            if tool_acts
            else "0 tool calls executed (prose-only reply)"
        )

        def judge_rubric(
            rubric: str,
            query: str,
            response: str,
            memories: list[dict[str, Any]] | None = None,
        ) -> dict[str, Any]:
            text = (response or "").strip()
            if not text:
                return {"score": 0.0, "reasons": ["Empty response"]}

            if len(text) <= 8000:
                judge_text = text
            else:
                judge_text = (
                    f"{text[:4500]}\n\n...[middle {len(text) - 8000} chars omitted for judge window]...\n\n{text[-3500:]}"
                )

            mem_list = (memories or [])[-8:]
            mem_summary = "\n".join(
                f"- [{m.get('kind', 'note')}] {m.get('content', '')[:160]}" for m in mem_list
            )
            cache_key_raw = json.dumps(
                {
                    "r": rubric[:1500],
                    "q": query[:500],
                    "a": judge_text,
                    "t": trace_summary,
                    "m": mem_summary[:1000],
                    "pol": type(active_pol).__name__ if active_pol else "heuristic",
                },
                sort_keys=True,
            )
            cache_key = hashlib.sha256(cache_key_raw.encode("utf-8")).hexdigest()[:24]
            if cache_key in self._judge_cache:
                return dict(self._judge_cache[cache_key])

            # Deterministic offline fallback when no LLM backend is bound
            if active_pol is None:
                low_resp = text.lower()
                rub_words = {
                    w for w in re.findall(r"[a-z0-9_-]{4,}", rubric.lower())
                    if w not in {"score", "response", "query", "must", "should", "with", "that", "from", "have"}
                }
                matched = len([w for w in rub_words if w in low_resp])
                ratio = matched / max(1, min(8, len(rub_words)))
                s = min(1.0, 0.25 + 0.65 * ratio)
                res = {"score": round(s, 4), "reasons": [f"Matched {matched} rubric criteria"]}
                self._judge_cache[cache_key] = res
                return dict(res)

            sys_msg = (
                "You are a strict, calibrated technical rubric judge. "
                "Score the Assistant Response in [0.0, 1.0] strictly according to the Rubric and User Constraints/Mistakes. "
                "Output ONLY valid JSON: {\"score\": <float 0.0..1.0>, \"reasons\": [\"short reason 1\", \"short reason 2\"]}."
            )
            usr_msg = (
                f"=== Rubric ===\n{rubric[:1500]}\n\n"
                f"=== Active User Memories / Mistakes to Respect ===\n{mem_summary or '(none)'}\n\n"
                f"=== User Query ===\n{query[:500]}\n\n"
                f"=== Executed Workspace Tools in This Turn ===\n{trace_summary}\n\n"
                f"=== Assistant Final Response ===\n{judge_text}\n\n"
                f"Return JSON `{{\"score\": float, \"reasons\": [...]}}` only:"
            )
            try:
                out = active_pol.generate_turn(
                    messages=[
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": usr_msg},
                    ],
                    temperature=0.0,
                    max_tokens=180,
                    enable_thinking=False,
                )
                raw_out = out.text.strip()
                j_match = re.search(r"\{.*\}", raw_out, flags=re.DOTALL)
                parsed: dict[str, Any] | None = None
                if j_match:
                    try:
                        parsed = json.loads(j_match.group(0))
                    except json.JSONDecodeError:
                        parsed = None
                if parsed and "score" in parsed:
                    sc = float(max(0.0, min(1.0, float(parsed["score"]))))
                    rs = [str(x) for x in parsed.get("reasons", [])][:4]
                    res = {"score": round(sc, 4), "reasons": rs}
                else:
                    num_m = re.search(r"(?:score[\"']?\s*[:=]\s*)(0(?:\.\d+)?|1(?:\.0+)?)", raw_out, flags=re.I)
                    sc = float(num_m.group(1)) if num_m else 0.5
                    res = {"score": round(sc, 4), "reasons": [raw_out[:100]]}
            except Exception as exc:  # noqa: BLE001
                res = {"score": 0.5, "reasons": [f"Judge fallback ({type(exc).__name__})"]}

            self._judge_cache[cache_key] = res
            if len(self._judge_cache) <= 500:
                try:
                    self.judge_cache_file.write_text(
                        json.dumps(self._judge_cache, ensure_ascii=False), encoding="utf-8"
                    )
                except Exception:  # noqa: BLE001
                    pass
            return dict(res)

        return judge_rubric

    def run_memory_tools(
        self, query: str, harness: HarnessState | None = None
    ) -> tuple[str, str | None]:
        """Execute `build_memory_context(query, memories)` from `memory_tools.py`."""
        active_h = harness or self.load_harness()
        code = active_h.files.get("memory_tools.py", "")
        memories = self.list_memories()
        ns: dict[str, Any] = {}
        try:
            exec(compile(code, "memory_tools.py", "exec"), ns)  # noqa: S102
            fn = ns.get("build_memory_context")
            if not callable(fn):
                return "", "Function `build_memory_context(query, memories)` missing."
            res = fn(query, memories)
            if not isinstance(res, str):
                return "", "`build_memory_context` must return a str."
            return res, None
        except Exception as exc:  # noqa: BLE001
            return "", f"{type(exc).__name__}: {exc}"

    def run_critic(
        self,
        query: str,
        response: str,
        harness: HarnessState | None = None,
        memories_override: list[dict[str, Any]] | None = None,
        judge_policy: PolicyBackend | None = None,
        action_trace: list[str] | None = None,
    ) -> tuple[float, list[str], str | None]:
        """Execute `score_response(query, response, memories)` with injected `judge_rubric`."""
        active_h = harness or self.load_harness()
        code = active_h.files.get("critic.py", "")
        memories = memories_override if memories_override is not None else self.list_memories()
        ns: dict[str, Any] = {
            "judge_rubric": self._make_judge_rubric_fn(
                policy_override=judge_policy, action_trace=action_trace
            ),
        }
        try:
            exec(compile(code, "critic.py", "exec"), ns)  # noqa: S102
            fn = ns.get("score_response")
            if not callable(fn):
                return 0.0, [], "Function `score_response(query, response, memories)` missing."
            res = fn(query, response, memories)
            if not isinstance(res, dict) or "score" not in res:
                return 0.0, [], "`score_response` must return dict with `'score'`."
            score = float(max(0.0, min(1.0, float(res["score"]))))
            reasons = [str(x) for x in res.get("reasons", [])]
            return score, reasons, None
        except Exception as exc:  # noqa: BLE001
            return 0.0, [], f"{type(exc).__name__}: {exc}"
