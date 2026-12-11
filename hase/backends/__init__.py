"""Pluggable policy backends for HASE."""

from typing import Any

from hase.backends.base import PolicyBackend, PolicyTurnOutput
from hase.backends.scripted import ScriptedPolicyBackend
from hase.backends.strata_api import StrataAPIBackend

__all__ = [
    "LoRAWorkerHTTPServer",
    "OnlineLoRAGRPOUpdater",
    "PolicyBackend",
    "PolicyTurnOutput",
    "ScriptedPolicyBackend",
    "StrataAPIBackend",
    "TorchGRPOBackend",
    "VLLMSleepWakeController",
    "VLLMSleepWakeLoRABackend",
]


def __getattr__(name: str) -> Any:
    if name == "TorchGRPOBackend":
        from hase.backends.torch_grpo import TorchGRPOBackend

        return TorchGRPOBackend
    if name in {
        "LoRAWorkerHTTPServer",
        "OnlineLoRAGRPOUpdater",
        "VLLMSleepWakeController",
        "VLLMSleepWakeLoRABackend",
    }:
        from hase.backends import vllm_sleep_lora

        return getattr(vllm_sleep_lora, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
