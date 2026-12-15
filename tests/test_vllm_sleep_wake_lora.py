"""End-to-end tests for Online In-Loop vLLM Sleep/Wake + PyTorch LoRA GRPO Co-Evolution (§4.1.2, App. D)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
import torch
from safetensors.torch import load_file as load_safetensors

from hase.backends.base import PolicyBackend, PolicyTurnOutput
from hase.backends.vllm_sleep_lora import (
    LoRAWorkerHTTPServer,
    OnlineLoRAGRPOUpdater,
    VLLMSleepWakeController,
    VLLMSleepWakeLoRABackend,
)
from hase.orchestrator import HASEConfig, HASEOrchestrator
from hase.tasks.heilbronn import HeilbronnTrianglesTask


class _MockDevModeVLLMServer:
    """Local HTTP server emulating vLLM Dev-Mode (`/sleep`, `/wake_up`, `/is_sleeping`, `/v1/load_lora_adapter`)."""

    def __init__(self, reject_load_inplace: bool = False) -> None:
        self.is_sleeping = False
        self.reject_load_inplace = reject_load_inplace
        self.loaded_adapters: dict[str, str] = {}
        self.events: list[tuple[str, Any]] = []
        self.chat_models_requested: list[str] = []
        self.call_idx = 0
        self._server = self._build()
        self.port = int(self._server.server_address[1])
        self.base_v1_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _build(self) -> ThreadingHTTPServer:
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path == "/is_sleeping":
                    self._send(200, {"is_sleeping": outer.is_sleeping})
                    return
                if parsed.path == "/v1/models":
                    data = [{"id": "Qwen/Qwen4-35B-A3B-FP8", "max_model_len": 65536}]
                    for a_name in outer.loaded_adapters:
                        data.append({"id": a_name, "max_model_len": 65536})
                    self._send(200, {"object": "list", "data": data})
                    return
                self._send(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                length = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                body = json.loads(raw_body or "{}")

                if parsed.path == "/sleep":
                    lvl = int(qs.get("level", ["1"])[0])
                    mode = qs.get("mode", ["abort"])[0]
                    outer.is_sleeping = True
                    outer.events.append(("sleep", {"level": lvl, "mode": mode}))
                    self._send(200, {"ok": True})
                    return

                if parsed.path == "/wake_up":
                    outer.is_sleeping = False
                    outer.events.append(("wake_up", {}))
                    self._send(200, {"ok": True})
                    return

                if parsed.path == "/reset_prefix_cache":
                    outer.events.append(("reset_prefix_cache", {}))
                    self._send(200, {"success": True})
                    return

                if parsed.path == "/v1/load_lora_adapter":
                    if outer.is_sleeping:
                        self._send(503, {"error": {"message": "Cannot load LoRA while sleeping"}})
                        return
                    lora_name = body["lora_name"]
                    lora_path = Path(body["lora_path"])
                    inplace = bool(body.get("load_inplace", False))
                    if outer.reject_load_inplace and inplace:
                        outer.events.append(("reject_inplace", {"lora_name": lora_name}))
                        self._send(422, {"detail": "load_inplace unsupported"})
                        return
                    if not (lora_path / "adapter_model.safetensors").is_file():
                        self._send(400, {"detail": "missing adapter_model.safetensors"})
                        return
                    outer.loaded_adapters[lora_name] = str(lora_path)
                    outer.events.append(
                        ("load_lora", {"lora_name": lora_name, "inplace": inplace})
                    )
                    self._send(200, {"message": f"Loaded {lora_name}"})
                    return

                if parsed.path == "/v1/unload_lora_adapter":
                    lora_name = body["lora_name"]
                    outer.loaded_adapters.pop(lora_name, None)
                    outer.events.append(("unload_lora", {"lora_name": lora_name}))
                    self._send(200, {"message": f"Unloaded {lora_name}"})
                    return

                if parsed.path == "/v1/chat/completions":
                    if outer.is_sleeping:
                        self._send(503, {"error": {"message": "Engine is sleeping"}})
                        return
                    req_model = body["model"]
                    outer.chat_models_requested.append(req_model)
                    outer.call_idx += 1
                    # Emit distinct valid vs weaker Heilbronn placements to guarantee non-zero GRPO advantage variance
                    if outer.call_idx % 2 == 1:
                        code = (
                            "import math, numpy as np\n"
                            "def solve_heilbronn(n=5):\n"
                            "    s3 = math.sqrt(3.0)\n"
                            "    return np.array([[0.05, 0.03], [0.95, 0.03], [0.5, 0.5*s3-0.04], [0.33, 0.24], [0.68, 0.27]])[:n]\n"
                        )
                    else:
                        code = (
                            "import math, numpy as np\n"
                            "def solve_heilbronn(n=5):\n"
                            "    return np.array([[0.40, 0.15], [0.60, 0.15], [0.50, 0.35], [0.46, 0.21], [0.55, 0.24]])[:n]\n"
                        )
                    reply = f"<submit>\n{code}</submit>"
                    self._send(
                        200,
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "finish_reason": "stop",
                                    "message": {"role": "assistant", "content": reply},
                                    "logprobs": {
                                        "content": [
                                            {"token": "t", "logprob": -0.35},
                                            {"token": "ok", "logprob": -0.22},
                                        ]
                                    },
                                }
                            ],
                            "usage": {"prompt_tokens": 320, "completion_tokens": 64},
                        },
                    )
                    return

                self._send(404, {"error": "not_found"})

        return ThreadingHTTPServer(("127.0.0.1", 0), _Handler)

    def start(self) -> _MockDevModeVLLMServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def test_colocated_vllm_sleep_wake_lora_grpo_inloop_coevolution(tmp_path: Path) -> None:
    """Verify full in-loop `/sleep` -> PyTorch LoRA GRPO (with CUDA->CPU offload) -> `/wake_up` -> `load_inplace`."""
    mock_vllm = _MockDevModeVLLMServer().start()
    try:
        adapter_dir = tmp_path / "online_adapter"
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        backend = VLLMSleepWakeLoRABackend(
            base_url=mock_vllm.base_v1_url,
            api_key="test-key",
            model="Qwen/Qwen4-35B-A3B-FP8",
            lora_model_name_or_path="tiny",
            adapter_dir=adapter_dir,
            adapter_name="hase-online-lora",
            sleep_level=1,
            lora_r=4,
            lora_alpha=8,
            lora_lr=5e-3,
            train_device=dev,
            offload_to_cpu_after_step=True,
        )
        task = HeilbronnTrianglesTask(n_points=5)
        orch = HASEOrchestrator(
            task=task,
            policy=backend,
            config=HASEConfig(
                num_phases=2,
                epochs_per_phase=1,
                prompts_per_epoch=1,
                group_size=2,
                max_turns=2,
            ),
        )
        result = orch.run()

        # 1. Verify vLLM is awake after run and exact Sleep -> Wake -> Reset -> Load sequence fired per phase!
        assert not mock_vllm.is_sleeping
        ev_names = [e[0] for e in mock_vllm.events]
        assert ev_names == [
            "sleep",
            "wake_up",
            "reset_prefix_cache",
            "load_lora",
            "sleep",
            "wake_up",
            "reset_prefix_cache",
            "load_lora",
        ]
        # Epoch 0 loaded fresh (`inplace=False`), Epoch 1 updated in-place (`inplace=True`)!
        load_events = [e[1] for e in mock_vllm.events if e[0] == "load_lora"]
        assert load_events[0] == {"lora_name": "hase-online-lora", "inplace": False}
        assert load_events[1] == {"lora_name": "hase-online-lora", "inplace": True}

        # 2. Phase 0 rollouts used base model; Phase 1 rollouts automatically switched to `hase-online-lora`!
        assert mock_vllm.chat_models_requested[:2] == [
            "Qwen/Qwen4-35B-A3B-FP8",
            "Qwen/Qwen4-35B-A3B-FP8",
        ]
        assert mock_vllm.chat_models_requested[2:4] == [
            "hase-online-lora",
            "hase-online-lora",
        ]

        # 3. Verify exported PEFT `.safetensors` has non-zero trained `lora_B` weights
        st_path = adapter_dir / "adapter_model.safetensors"
        assert st_path.is_file()
        tensors = load_safetensors(str(st_path))
        b_norms = [float(v.norm().item()) for k, v in tensors.items() if "lora_B" in k]
        assert any(n > 1e-6 for n in b_norms)

        # 4. If CUDA was used, verify PyTorch model was offloaded back to CPU before waking vLLM!
        assert backend.updater is not None and backend.updater.model is not None
        if dev == "cuda":
            assert next(backend.updater.model.parameters()).device.type == "cpu"

        assert result.phase_metrics[0].grpo_stats["updated"] is True
        assert result.phase_metrics[1].grpo_stats["updated"] is True
    finally:
        mock_vllm.stop()


def test_vllm_guaranteed_wakeup_if_training_raises_and_legacy_unload_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify:
    1. Legacy vLLM rejecting `load_inplace=True` falls back cleanly to `unload_lora_adapter` + `load_lora_adapter`.
    2. If an exception happens mid-training while vLLM is asleep, `finally:` ALWAYS wakes vLLM back up!
    """
    mock_vllm = _MockDevModeVLLMServer(reject_load_inplace=True).start()
    try:
        ctrl = VLLMSleepWakeController(base_url=mock_vllm.base_v1_url)
        adapter_dir = tmp_path / "fallback_adapter"
        updater = OnlineLoRAGRPOUpdater(
            model_name_or_path="tiny",
            adapter_output_dir=adapter_dir,
            train_device="cpu",
        )
        updater.step_on_turn_batch(
            [
                {
                    "prompt_messages": [{"role": "user", "content": "solve"}],
                    "assistant_text": "<ls/>",
                    "advantage": 1.0,
                }
            ]
        )
        # Test fallback when `load_inplace=True` returns HTTP 422
        res = ctrl.load_lora_adapter("hase-online-lora", str(adapter_dir), load_inplace=True)
        assert res["ok"] is True
        ev_names = [e[0] for e in mock_vllm.events]
        assert "reject_inplace" in ev_names
        assert "unload_lora" in ev_names
        assert "load_lora" in ev_names

        # Now simulate crash inside `updater.step_on_turn_batch` during `backend.update_policy`
        backend = VLLMSleepWakeLoRABackend(
            base_url=mock_vllm.base_v1_url,
            lora_model_name_or_path="tiny",
            adapter_dir=adapter_dir,
            train_device="cpu",
        )
        assert backend.updater is not None

        def _boom(_batch: Any) -> dict[str, Any]:
            assert ctrl.is_sleeping() is True  # vLLM is asleep during training
            raise RuntimeError("Simulated OOM during backward pass")

        monkeypatch.setattr(backend.updater, "step_on_turn_batch", _boom)

        task = HeilbronnTrianglesTask(n_points=5)
        orch = HASEOrchestrator(
            task=task,
            policy=backend,
            config=HASEConfig(num_phases=1, epochs_per_phase=1, prompts_per_epoch=1, group_size=2, max_turns=1),
        )
        with pytest.raises(RuntimeError, match="Simulated OOM"):
            orch.run()

        # CRITICAL SAFETY INVARIANT: vLLM must be woken back up despite the training crash!
        assert ctrl.is_sleeping() is False
        assert mock_vllm.is_sleeping is False
    finally:
        mock_vllm.stop()


def test_zero_ssh_http_lora_worker_split_mode(tmp_path: Path) -> None:
    """Verify split client/server mode (`--lora-worker-url`) trains & hot-loads on the vLLM host with ZERO SSH."""
    mock_vllm = _MockDevModeVLLMServer().start()
    adapter_dir = tmp_path / "worker_adapter"
    ctrl = VLLMSleepWakeController(base_url=mock_vllm.base_v1_url, api_key="secret-token")
    updater = OnlineLoRAGRPOUpdater(
        model_name_or_path="tiny",
        adapter_output_dir=adapter_dir,
        train_device="cpu",
        r=4,
    )
    worker = LoRAWorkerHTTPServer(
        controller=ctrl,
        updater=updater,
        host="127.0.0.1",
        port=0,
        api_key="secret-token",
    )
    srv = worker.build_server()
    worker_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    worker_thread.start()
    try:
        worker_url = f"http://127.0.0.1:{worker.port}"
        backend = VLLMSleepWakeLoRABackend(
            base_url=mock_vllm.base_v1_url,
            api_key="secret-token",
            model="Qwen/Qwen4-35B-A3B-FP8",
            adapter_dir=adapter_dir,
            lora_worker_url=worker_url,
        )
        # Client has NO local PyTorch model loaded (`backend.updater is None`)!
        assert backend.updater is None

        task = HeilbronnTrianglesTask(n_points=5)
        orch = HASEOrchestrator(
            task=task,
            policy=backend,
            config=HASEConfig(
                num_phases=2,
                epochs_per_phase=1,
                prompts_per_epoch=1,
                group_size=2,
                max_turns=2,
            ),
        )
        res = orch.run()
        assert res.phase_metrics[0].grpo_stats["updated"] is True
        assert backend.adapter_loaded_on_vllm is True
        assert "hase-online-lora" in mock_vllm.loaded_adapters
        assert mock_vllm.chat_models_requested[-1] == "hase-online-lora"
    finally:
        worker.shutdown()
        mock_vllm.stop()


def test_appendix_d_hard_22000_token_conversation_cap() -> None:
    """Verify Appendix D's hard 22,000-token rollout cap terminates episodes before KV-cache exhaustion."""

    class _ChattyTokenPolicy(PolicyBackend):
        def __init__(self) -> None:
            super().__init__(freeze_policy=True)
            self.calls = 0

        def generate_turn(
            self,
            messages: list[dict[str, str]],
            temperature: float = 0.7,
            max_tokens: int = 4096,
            enable_thinking: bool = True,
            tools: list[dict[str, Any]] | None = None,
        ) -> PolicyTurnOutput:
            self.calls += 1
            # Simulate conversation crossing 22,000 tokens on turn 3 (out of max_turns=15)
            p_toks = 8000 * self.calls
            return PolicyTurnOutput(
                text="<ls/>",
                prompt_token_ids=[0] * p_toks,
                response_token_ids=[0] * 500,
            )

        def update_policy(self, trajectories: list[Any]) -> dict[str, Any]:
            return {"updated": False}

    pol = _ChattyTokenPolicy()
    task = HeilbronnTrianglesTask(n_points=5)
    orch = HASEOrchestrator(
        task=task,
        policy=pol,
        config=HASEConfig(
            num_phases=1,
            epochs_per_phase=1,
            prompts_per_epoch=1,
            group_size=1,
            max_turns=15,
            max_conversation_tokens=22000,
        ),
    )
    orch.run()
    # Turn 1: 8.5k (<22k), Turn 2: 16.5k (<22k), Turn 3: 24.5k (>=22k -> capped at 3 turns, NOT 15!)
    assert pol.calls == 3


def test_hase_chat_repl_evolve_and_rollback_with_online_vllm_lora(tmp_path: Path) -> None:
    """Verify `hase-chat` (`BrainstormREPL`) runs online vLLM sleep/wake LoRA automatically on `/evolve`."""
    from rich.console import Console

    from hase.agent.repl import BrainstormREPL

    mock_vllm = _MockDevModeVLLMServer().start()
    adapter_dir = tmp_path / "chat_worker_adapter"
    ctrl = VLLMSleepWakeController(base_url=mock_vllm.base_v1_url, api_key="chat-token")
    updater = OnlineLoRAGRPOUpdater(
        model_name_or_path="tiny",
        adapter_output_dir=adapter_dir,
        train_device="cpu",
        r=4,
    )
    worker = LoRAWorkerHTTPServer(
        controller=ctrl,
        updater=updater,
        host="127.0.0.1",
        port=0,
        api_key="chat-token",
    )
    srv = worker.build_server()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ws = tmp_path / "project_ws"
        ws.mkdir()
        policy = VLLMSleepWakeLoRABackend(
            base_url=mock_vllm.base_v1_url,
            api_key="chat-token",
            model="Qwen/Qwen4-35B-A3B-FP8",
            adapter_dir=adapter_dir,
            vllm_adapter_path=str(adapter_dir),
            lora_worker_url=f"http://127.0.0.1:{worker.port}",
        )
        console = Console(record=True, width=120)
        repl = BrainstormREPL(
            workspace_root=ws,
            policy=policy,
            console=console,
            resume_turns=0,
        )
        # Speed up Stage 1/2 rollouts in unit test
        repl.evolver.rollouts_per_stage = 1
        repl.evolver.max_turns_per_rollout = 1

        # 1. Two initial chat turns on base model + feedback creating reward variance
        repl.handle_user_turn("Design a cache eviction strategy with latency budgets.")
        repl.handle_command("/good")
        repl.handle_user_turn("Give me an architecture overview.")
        repl.handle_command("/mistake missed memory overhead numbers")
        assert mock_vllm.chat_models_requested[0] == "Qwen/Qwen4-35B-A3B-FP8"

        # 2. Plain `/evolve` (no model arg!) triggers sleep -> LoRA GRPO -> wake -> hot-load via `:9101` worker
        repl.handle_command("/evolve")
        assert policy.adapter_loaded_on_vllm is True
        assert policy.resolve_model() == "hase-online-lora"
        assert "HOT-LOADED" in console.export_text()

        # 3. Subsequent `hase-chat` turn automatically routes to `hase-online-lora` on vLLM!
        repl.handle_user_turn("Now refine the cache design.")
        assert mock_vllm.chat_models_requested[-1] == "hase-online-lora"

        # 4. `/rollback` reverts active model routing back to the base model
        repl.handle_command("/rollback")
        assert policy.resolve_model() == "Qwen/Qwen4-35B-A3B-FP8"
    finally:
        worker.shutdown()
        mock_vllm.stop()
