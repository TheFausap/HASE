"""Abstract TaskEnvironment contract for HASE domains."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from hase.types import HarnessState, MismatchCase

if TYPE_CHECKING:
    from hase.backends.base import PolicyBackend


@dataclass
class LocalEvalResult:
    """Result of scoring a candidate solution with the persistent local evaluator E_loc."""

    is_terminal: bool
    proxy_score: float
    artifact: Any | None
    feedback: str


@dataclass
class OracleEvalResult:
    """Result of scoring a candidate solution with the immutable real-world oracle E_real."""

    oracle_score: float
    is_valid: bool
    summary: str


class TaskEnvironment(ABC):
    """Defines a benchmark task, its initial harness h_0, local evaluator, and optional oracle."""

    name: str = "base"
    allows_eval_evolution: bool = False

    @abstractmethod
    def initial_harness(self) -> HarnessState:
        """Return initial persistent harness h_0."""

    @abstractmethod
    def sample_training_inputs(self, count: int, phase: int, epoch: int) -> list[dict[str, Any]]:
        """Return `count` task input dicts for trajectory rollouts."""

    @abstractmethod
    def system_prompt(self, harness: HarnessState) -> str:
        """Build system prompt incorporating action format instructions and task context."""

    @abstractmethod
    def build_initial_observation(
        self,
        harness: HarnessState,
        task_input: dict[str, Any],
        mismatch_set: list[MismatchCase],
    ) -> str:
        """Render initial user turn observation given persistent harness and task input."""

    def get_custom_sandbox_tools(
        self, task_input: dict[str, Any]
    ) -> dict[str, Callable[[HarnessState, str], str]]:
        """Optional task-specific read/test sandbox helpers (e.g. `test_tools`, `check_validator`)."""
        return {}

    @abstractmethod
    def compute_base_score(
        self,
        harness: HarnessState,
        task_input: dict[str, Any],
        policy: PolicyBackend,
    ) -> float:
        """Compute baseline R_base(x, h) for PoC shortlisting (§A.3)."""

    @abstractmethod
    def evaluate_local_submission(
        self,
        persistent_eval_harness: HarnessState,
        rollout_guidance_harness: HarnessState,
        task_input: dict[str, Any],
        submission_text: str,
        attempt_idx: int,
    ) -> LocalEvalResult:
        """Score a submitted solution using persistent E_loc (preventing self-rollout eval hacking)."""

    def evaluate_oracle(self, artifact: Any) -> OracleEvalResult:
        """Evaluate solution artifact with immutable real-world oracle E_real (§3.1, §3.5)."""
        raise NotImplementedError("Task does not define a separate real-world oracle.")

    @abstractmethod
    def check_guidance_interface(self, harness: HarnessState) -> bool:
        """Verify required functions/files still exist and execute cleanly in guidance harness."""

    @abstractmethod
    def evaluate_validation(
        self,
        harness: HarnessState,
        policy: PolicyBackend | None = None,
    ) -> float:
        """Deterministic validation score used during phase-boundary guidance review (§3.4)."""

    def check_eval_interface_and_nonregression(self, harness: HarnessState) -> bool:
        """Verify modified local evaluator preserves signature and passes seed non-regression cases."""
        return True

    def measure_mismatch_agreement(
        self,
        harness: HarnessState,
        mismatch_set: list[MismatchCase],
    ) -> float:
        """Fraction of cases in M where modified local evaluator agrees with oracle E_real (§3.5)."""
        return 1.0
