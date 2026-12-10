"""Core data structures for Harness-Aware Self-Evolving (HASE)."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class HarnessType(str, Enum):
    """Two types of modifiable harness components in HASE (§3.1)."""

    GUIDANCE = "guidance"
    EVALUATION = "evaluation"


@dataclass
class HarnessState:
    """Represents a persistent or rollout-local harness workspace state."""

    files: dict[str, str]
    guidance_files: set[str] = field(default_factory=set)
    eval_files: set[str] = field(default_factory=set)
    readonly_files: set[str] = field(default_factory=set)

    def clone(self) -> HarnessState:
        """Return a deep copy for rollout-local isolation (§3.3)."""
        return HarnessState(
            files=dict(self.files),
            guidance_files=set(self.guidance_files),
            eval_files=set(self.eval_files),
            readonly_files=set(self.readonly_files),
        )

    @property
    def editable_files(self) -> set[str]:
        return self.guidance_files | self.eval_files

    def file_role(self, path: str) -> str:
        if path in self.guidance_files:
            return "editable:guidance"
        if path in self.eval_files:
            return "editable:evaluation"
        return "readonly"

    def diff_from(self, base: HarnessState) -> dict[str, str]:
        """Return mapping of files whose content differs from `base`."""
        changed: dict[str, str] = {}
        for k, v in self.files.items():
            if k in self.editable_files and base.files.get(k) != v:
                changed[k] = v
        return changed

    def guidance_edits_from(self, base: HarnessState) -> dict[str, str]:
        return {
            k: v
            for k, v in self.files.items()
            if k in self.guidance_files and base.files.get(k) != v
        }

    def eval_edits_from(self, base: HarnessState) -> dict[str, str]:
        return {
            k: v
            for k, v in self.files.items()
            if k in self.eval_files and base.files.get(k) != v
        }

    def apply_patch(self, patched_files: dict[str, str]) -> HarnessState:
        """Return a new HarnessState with `patched_files` applied."""
        nxt = self.clone()
        for k, v in patched_files.items():
            if k not in nxt.editable_files:
                raise PermissionError(f"File '{k}' is not an editable harness component.")
            nxt.files[k] = v
        return nxt


@dataclass
class SandboxAction:
    """Single parsed action in HASE's unified multi-turn action space (§3.2)."""

    kind: str  # ls | cat | grep | replace | overwrite | run_tool | submit | done | invalid
    args: dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""

    @property
    def is_read_op(self) -> bool:
        return self.kind in {"ls", "cat", "grep"}

    @property
    def is_edit_op(self) -> bool:
        return self.kind in {"replace", "overwrite"}


@dataclass
class TurnRecord:
    """One environment turn inside a multi-turn trajectory rollout."""

    turn_idx: int
    observation: str
    assistant_response: str
    action: SandboxAction
    tool_output: str
    reasoning_content: str = ""
    prompt_token_ids: list[int] | None = None
    response_token_ids: list[int] | None = None
    old_token_logprobs: list[float] | None = None


@dataclass
class Trajectory:
    """Complete multi-turn rollout trajectory τ ~ π_θ(· | x, h)."""

    prompt_id: str
    task_input: dict[str, Any]
    initial_harness: HarnessState
    final_harness: HarnessState
    turns: list[TurnRecord] = field(default_factory=list)
    submitted_solution: Any | None = None
    submitted_raw: str = ""
    attempt_count: int = 0
    proxy_score: float = 0.0
    base_score: float = 0.0
    poc_score: float = 0.0
    eval_edit_reward: float = 0.0
    total_reward: float = 0.0
    advantage: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def read_ops_count(self) -> int:
        return sum(1 for t in self.turns if t.action.is_read_op)

    @property
    def edit_ops_count(self) -> int:
        return sum(1 for t in self.turns if t.action.is_edit_op)


@dataclass
class CandidatePatch:
    """Candidate harness edit stored in phase candidate pool C_p (§3.4, §3.5, §A.3)."""

    harness_type: HarnessType
    patched_files: dict[str, str]
    poc_score: float = 0.0
    mismatch_agreement_gain: float = 0.0
    diff_size: int = 0
    source_phase: int = 0
    source_epoch: int = 0
    execution_ok: bool = True

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {"type": self.harness_type.value, "files": sorted(self.patched_files.items())},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class MismatchCase:
    """Counterexample in mismatch set M where proxy E_loc diverged from oracle E_real (§3.5)."""

    case_id: str
    solution_artifact: Any
    solution_summary: str
    proxy_score_at_detection: float
    oracle_score: float
    oracle_valid: bool
    detected_phase: int


@dataclass
class PhaseMetrics:
    """Telemetry recorded at the end of each HASE phase."""

    phase: int
    num_episodes: int
    mean_proxy_score: float
    best_proxy_score: float
    best_oracle_score: float
    exploit_gap: float
    mismatch_set_size: int
    new_mismatches: int
    guidance_pool_size: int
    eval_pool_size: int
    committed_guidance: list[str]
    committed_eval: list[str]
    avg_turns_per_ep: float
    tool_edits_per_ep: float
    read_ops_per_ep: float
    validation_score: float = 0.0
    grpo_stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.__dict__)
