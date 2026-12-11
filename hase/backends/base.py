"""Abstract policy interface for HASE trajectory generation and GRPO updates."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from hase.types import Trajectory


@dataclass
class PolicyTurnOutput:
    """Output of a single policy turn generation."""

    text: str
    reasoning_content: str = ""
    prompt_token_ids: list[int] | None = None
    response_token_ids: list[int] | None = None
    token_logprobs: list[float] | None = None
    tool_calls: list[dict[str, Any]] | None = None
    raw_content: str | None = None
    finish_reason: str = ""


class PolicyBackend(ABC):
    """Unified policy π_θ interface supporting multi-turn rollouts and GRPO updates."""

    def __init__(self, freeze_policy: bool = False) -> None:
        self.freeze_policy = freeze_policy

    @abstractmethod
    def generate_turn(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        enable_thinking: bool = True,
        tools: list[dict[str, Any]] | None = None,
    ) -> PolicyTurnOutput:
        """Sample or greedily decode the next assistant turn given chat messages."""

    @abstractmethod
    def update_policy(self, trajectories: list[Trajectory]) -> dict[str, Any]:
        """Update policy parameters/priors from advantage-labeled rollout trajectories."""

    def on_eval_harness_updated(self) -> None:
        """Optional hook called when evaluator mismatches or evaluator commits invalidate old proxy scores."""
