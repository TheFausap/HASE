"""Deterministic / callable scripted policy backend for reproducible HASE testing."""

from __future__ import annotations

from typing import Any, Callable

from hase.backends.base import PolicyBackend, PolicyTurnOutput
from hase.types import Trajectory


class ScriptedPolicyBackend(PolicyBackend):
    """Policy backend driven by a stateful callback `fn(messages, step_state) -> str`."""

    def __init__(
        self,
        responder: Callable[[list[dict[str, str]], dict[str, Any]], str],
        freeze_policy: bool = False,
    ) -> None:
        super().__init__(freeze_policy=freeze_policy)
        self.responder = responder
        self.state: dict[str, Any] = {
            "turn_calls": 0,
            "policy_updates": 0,
            "best_advantage_summary": None,
        }

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        enable_thinking: bool = True,
        tools: list[dict[str, Any]] | None = None,
    ) -> PolicyTurnOutput:
        text = self.responder(messages, self.state)
        self.state["turn_calls"] += 1
        return PolicyTurnOutput(text=text)

    def update_policy(self, trajectories: list[Trajectory]) -> dict[str, Any]:
        if self.freeze_policy:
            return {"updated": False, "mode": "frozen"}
        self.state["policy_updates"] += 1
        if trajectories:
            best = max(trajectories, key=lambda t: t.advantage)
            self.state["best_advantage_summary"] = best.submitted_raw[:120]
        return {
            "updated": True,
            "mode": "scripted",
            "policy_updates": self.state["policy_updates"],
        }
