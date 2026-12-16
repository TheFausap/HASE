"""Tests for LatentMAS continuous multi-agent collaboration (`hase.latent_mas`, `:9101` worker, and `hase-chat`)."""

from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import requests
import torch
from rich.console import Console

from hase.agent.repl import BrainstormREPL
from hase.backends.scripted import ScriptedPolicyBackend
from hase.backends.vllm_sleep_lora import (
    LoRAWorkerHTTPServer,
    OnlineLoRAGRPOUpdater,
    VLLMSleepWakeController,
    VLLMSleepWakeLoRABackend,
)
from hase.latent_mas import (
    LatentMASCollaborator,
    RemoteLatentMASClient,
    split_thinking_and_answer,
)


class _MockVLLMState:
    def __init__(self) -> None:
        self.is_sleeping = False
        self.sleep_calls = 0
        self.wake_calls = 0


def _start_mock_vllm_server() -> tuple[ThreadingHTTPServer, _MockVLLMState, str]:
    state = _MockVLLMState()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/is_sleeping"):
                self._send(200, {"is_sleeping": state.is_sleeping})
                return
            if self.path.startswith("/v1/models"):
                self._send(200, {"data": [{"id": "Qwen/Qwen4-35B-A3B-FP8"}]})
                return
            self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.startswith("/sleep"):
                state.is_sleeping = True
                state.sleep_calls += 1
                self._send(200, {"ok": True})
                return
            if self.path.startswith("/wake_up"):
                state.is_sleeping = False
                state.wake_calls += 1
                self._send(200, {"ok": True})
                return
            if self.path.startswith("/v1/chat/completions"):
                self._send(
                    200,
                    {
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop",
                            }
                        ]
                    },
                )
                return
            self._send(200, {"ok": True})

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    host, port = httpd.server_address
    return httpd, state, f"http://{host}:{port}"


def test_latent_mas_ridge_alignment_and_sequential_vs_hierarchical_tiny() -> None:
    """Verify closed-form ridge alignment W_a norm stabilization + Sequential & Hierarchical modes on TinyCausalLM."""
    collab = LatentMASCollaborator(
        model_name_or_path="tiny",
        device="cpu",
        default_latent_steps=4,
        lazy_load=False,
    )
    assert collab.is_loaded
    assert collab._realign_matrix is not None
    assert collab._realign_matrix.shape == (64, 64)
    assert torch.isfinite(collab._realign_matrix).all()

    # Check exact L2 norm stabilization onto target_norm hypersphere
    rand_h = torch.randn(3, 64) * 17.5
    aligned = collab.apply_latent_realignment(rand_h)
    norms = aligned.float().norm(dim=-1)
    assert torch.allclose(
        norms,
        torch.full_like(norms, collab._target_norm),
        atol=1e-4,
    )

    seq_res = collab.collaborate(
        query="Analyze optimal barycentric validation for Heilbronn triangles.",
        mode="sequential",
        latent_steps=3,
        max_new_tokens=24,
        temperature=0.0,
    )
    assert seq_res.ok
    assert seq_res.mode == "sequential"
    assert seq_res.agents == ["Planner", "Critic", "Refiner", "Judger"]
    assert seq_res.per_agent_latent_steps == {
        "Planner": 3,
        "Critic": 3,
        "Refiner": 3,
        "Judger": 0,
    }
    assert seq_res.total_latent_steps == 9
    assert seq_res.completion_tokens >= 1

    hier_res = collab.collaborate(
        query="Audit online LoRA sleep/wake failure modes on unified memory.",
        mode="hierarchical",
        latent_steps=4,
        max_new_tokens=20,
        temperature=0.0,
    )
    assert hier_res.ok
    assert hier_res.mode == "hierarchical"
    assert hier_res.agents == [
        "FirstPrinciples",
        "AdversarialAuditor",
        "SystemsPragmatist",
        "Judger",
    ]
    assert hier_res.total_latent_steps == 12
    assert hier_res.per_agent_latent_steps["Judger"] == 0
    for sp_name in ("FirstPrinciples", "AdversarialAuditor", "SystemsPragmatist"):
        assert abs(hier_res.mean_latent_norms[sp_name] - hier_res.alignment_target_norm) < 1e-2


def test_latent_mas_huggingface_dynamic_cache_offline(tmp_path: Path) -> None:
    """Verify real HuggingFace CausalLM `past_key_values` (`DynamicCache`) + `inputs_embeds` splicing offline."""
    from transformers import GPT2Config, GPT2LMHeadModel

    cfg = GPT2Config(
        vocab_size=256,
        n_positions=2048,
        n_embd=32,
        n_layer=2,
        n_head=4,
        bos_token_id=1,
        eos_token_id=2,
    )
    hf_model = GPT2LMHeadModel(cfg).eval()
    # Untie lm_head from wte so the full ridge solve `(W_out^T W_out + λI)^{-1} W_out^T W_in` is exercised!
    hf_model.lm_head = torch.nn.Linear(32, 256, bias=False)
    torch.nn.init.normal_(hf_model.lm_head.weight, std=0.04)

    class _SimpleCharTok:
        pad_token_id = 0
        eos_token_id = 2

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            max_len = int(kwargs.get("max_length") or 128)
            raw = [3 + (b % 250) for b in text.encode("utf-8")[:max_len]]
            return raw or [3]

        def decode(self, ids: list[int], **kwargs: Any) -> str:
            chars = [chr(32 + (i % 90)) for i in ids if i > 2]
            return "".join(chars) or "synthesized"

    collab = LatentMASCollaborator(
        model_name_or_path="in-memory-hf-gpt2",
        device="cpu",
        default_latent_steps=3,
        lazy_load=True,
    )
    collab.tokenizer = _SimpleCharTok()
    collab.model = hf_model
    collab.eos_id = 2
    collab._realign_matrix, collab._target_norm = collab._build_latent_realign_matrix(hf_model)
    collab._loaded = True

    seq_out = collab.collaborate(
        query="Test HF DynamicCache sequential KV transfer across Planner->Critic->Refiner->Judger",
        mode="sequential",
        latent_steps=3,
        max_new_tokens=10,
        temperature=0.0,
    )
    assert seq_out.ok
    assert seq_out.total_latent_steps == 9
    assert len(seq_out.final_text) >= 1

    hier_out = collab.collaborate(
        query="Test HF inputs_embeds specialist splicing into Judger",
        mode="hierarchical",
        latent_steps=3,
        max_new_tokens=10,
        temperature=0.0,
    )
    assert hier_out.ok
    assert hier_out.total_latent_steps == 9
    assert len(hier_out.final_text) >= 1


def test_lora_worker_9101_serves_latent_mas_without_sleeping_vllm_by_default(tmp_path: Path) -> None:
    """Verify `:9101` worker runs LatentMAS concurrently with awake `:9100` vLLM by default, or sleeps when requested."""
    vllm_httpd, vllm_state, vllm_root = _start_mock_vllm_server()
    worker_httpd: ThreadingHTTPServer | None = None
    try:
        ctrl = VLLMSleepWakeController(base_url=f"{vllm_root}/v1", api_key="test-token")
        updater = OnlineLoRAGRPOUpdater(
            model_name_or_path="tiny",
            adapter_output_dir=tmp_path / "adapter",
            train_device="cpu",
        )
        latent_collab = LatentMASCollaborator(
            model_name_or_path="tiny",
            device="cpu",
            default_latent_steps=3,
        )
        worker = LoRAWorkerHTTPServer(
            controller=ctrl,
            updater=updater,
            latent_collaborator=latent_collab,
            sleep_vllm_for_latent=False,
            host="127.0.0.1",
            port=0,
            api_key="test-token",
        )
        worker_httpd = worker.build_server()
        th = threading.Thread(target=worker_httpd.serve_forever, daemon=True)
        th.start()
        whost, wport = worker_httpd.server_address
        worker_url = f"http://{whost}:{wport}"

        health = requests.get(f"{worker_url}/health", timeout=5.0).json()
        assert health["ok"] is True
        assert health["latent_mas"]["enabled"] is True
        assert health["latent_mas"]["model"] == "tiny"
        assert health["latent_mas"]["sleep_vllm_for_latent"] is False

        # 1. Default GB10 128GB unified-memory path: `:9100` vLLM stays AWAKE (0 sleep calls)
        client = RemoteLatentMASClient(worker_url=worker_url, api_key="test-token")
        res_concurrent = client.collaborate(
            query="Design zero-SSH LatentMAS collaboration alongside vLLM",
            mode="sequential",
            latent_steps=2,
            max_new_tokens=16,
            temperature=0.0,
        )
        assert res_concurrent.ok
        assert res_concurrent.total_latent_steps == 6
        assert vllm_state.sleep_calls == 0
        assert vllm_state.is_sleeping is False

        # 2. Optional `sleep_vllm=True` path (for huge 35B+ latent models): sleeps `:9100`, runs, and wakes `:9100`
        res_slept = client.collaborate(
            query="Run large latent collaborator with temporary vLLM sleep/wake",
            mode="hierarchical",
            latent_steps=2,
            max_new_tokens=12,
            temperature=0.0,
            sleep_vllm=True,
        )
        assert res_slept.ok
        assert res_slept.mode == "hierarchical"
        assert vllm_state.sleep_calls == 1
        assert vllm_state.wake_calls == 1
        assert vllm_state.is_sleeping is False

        # 3. Also verify `VLLMSleepWakeLoRABackend.latent_collaborate(...)` delegates to `:9101`
        backend = VLLMSleepWakeLoRABackend(
            base_url=f"{vllm_root}/v1",
            api_key="test-token",
            model="Qwen/Qwen4-35B-A3B-FP8",
            lora_worker_url=worker_url,
        )
        b_res = backend.latent_collaborate(
            query="Backend wrapper test",
            mode="sequential",
            latent_steps=2,
            max_new_tokens=12,
        )
        assert b_res.ok
        assert b_res.total_latent_steps == 6
    finally:
        if worker_httpd is not None:
            worker_httpd.shutdown()
            worker_httpd.server_close()
        vllm_httpd.shutdown()
        vllm_httpd.server_close()


def test_hase_chat_slash_latent_and_latent_collaborate_tool(tmp_path: Path) -> None:
    """Verify `/latent` slash command AND `<latent_collaborate>` workspace tool in `hase-chat` via `:9101`."""
    vllm_httpd, _, vllm_root = _start_mock_vllm_server()
    worker_httpd: ThreadingHTTPServer | None = None
    try:
        ctrl = VLLMSleepWakeController(base_url=f"{vllm_root}/v1", api_key="EMPTY")
        updater = OnlineLoRAGRPOUpdater(
            model_name_or_path="tiny",
            adapter_output_dir=tmp_path / "adapter",
            train_device="cpu",
        )
        latent_collab = LatentMASCollaborator(
            model_name_or_path="tiny",
            device="cpu",
            default_latent_steps=2,
        )
        worker = LoRAWorkerHTTPServer(
            controller=ctrl,
            updater=updater,
            latent_collaborator=latent_collab,
            host="127.0.0.1",
            port=0,
        )
        worker_httpd = worker.build_server()
        threading.Thread(target=worker_httpd.serve_forever, daemon=True).start()
        whost, wport = worker_httpd.server_address
        worker_url = f"http://{whost}:{wport}"

        call_idx = {"n": 0}

        def _scripted_turn(messages: list[dict[str, Any]], _state: dict[str, Any]) -> str:
            call_idx["n"] += 1
            last_content = str(messages[-1].get("content") or "")
            if "LatentMAS Continuous Collaboration" in last_content:
                return "Synthesized final architecture incorporating the `:9101` LatentMAS findings."
            return (
                '<latent_collaborate mode="hierarchical" latent_steps="2">'
                "Compare sequential KV transfer vs hierarchical embedding splicing"
                "</latent_collaborate>"
            )

        policy = ScriptedPolicyBackend(responder=_scripted_turn)
        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, width=120)
        ws = tmp_path / "ws"
        ws.mkdir()

        repl = BrainstormREPL(
            workspace_root=ws,
            policy=policy,
            lora_worker_url=worker_url,
            default_latent_steps=2,
            resume_turns=0,
            include_global_plugins=False,
            console=console,
        )

        # 1. `/latent hier --steps 3 <prompt>` slash command
        keep = repl.handle_command("/latent hier --steps 3 Design a leakage-free alpha factor pipeline")
        assert keep is True
        eps = repl.store.list_episodes()
        assert len(eps) == 1
        assert eps[0].lens == "LatentMAS-hierarchical"
        assert "latent_collaborate" in eps[0].action_trace

        # 2. Normal user turn where Elephant invokes `<latent_collaborate>` tool
        reply = repl.handle_user_turn("Use latent collaboration to compare KV transfer vs splicing")
        assert "Synthesized final architecture" in reply
        eps_after = repl.store.list_episodes()
        assert len(eps_after) == 2
        assert "latent_collaborate" in eps_after[-1].action_trace

        # 3. `/status` displays the configured `:9101` LatentMAS worker endpoint
        repl.handle_command("/status")
        rendered = buf.getvalue()
        assert "/latent_collaborate" in rendered
    finally:
        if worker_httpd is not None:
            worker_httpd.shutdown()
            worker_httpd.server_close()
        vllm_httpd.shutdown()
        vllm_httpd.server_close()


def test_qwen3_chat_template_enable_thinking_and_turn_boundaries() -> None:
    """Verify Qwen3 `enable_thinking=False`, sequential `<|im_end|>` closure, and hierarchical user-turn splicing."""
    captured_calls: list[dict[str, Any]] = []

    class _Qwen3MockTokenizer:
        eos_token_id = 151645
        pad_token_id = 151643
        _vocab: dict[str, int] = {
            "<|im_start|>": 10,
            "<|im_end|>": 11,
            "<think>": 12,
            "</think>": 13,
        }

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = True,
        ) -> str:
            captured_calls.append({"messages": messages, "enable_thinking": enable_thinking})
            out = ""
            for m in messages:
                out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
            if add_generation_prompt:
                out += "<|im_start|>assistant\n"
                if not enable_thinking:
                    out += "<think>\n\n</think>\n\n"
            return out

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            return [ord(c) % 200 + 20 for c in text] or [20]

        def decode(self, ids: list[int], **kwargs: Any) -> str:
            return "".join(chr(32 + (i % 90)) for i in ids)

    collab = LatentMASCollaborator(model_name_or_path="Qwen/Qwen3-4B", device="cpu", lazy_load=True)
    collab.tokenizer = _Qwen3MockTokenizer()
    collab.eos_id = 151645
    collab.eos_ids = {151645, 151643}

    # 1. Continuation turn closes prior assistant turn with `<|im_end|>` and ends with empty `<think>\n\n</think>\n\n`
    rendered_cont = collab._apply_chat_template(
        [
            {"role": "user", "content": "__HASE_CONT_U__"},
            {"role": "assistant", "content": "__HASE_CONT_A__"},
            {"role": "user", "content": "[Judger Handoff]: Deliver final answer."},
        ],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert rendered_cont is not None
    delta = rendered_cont.split("__HASE_CONT_A__", 1)[1]
    assert delta.startswith("<|im_end|>\n<|im_start|>user\n[Judger Handoff]:")
    assert delta.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "<|im_start|>system" not in delta

    cont_ids, in_think = collab._encode_continuation_prompt(
        "[Judger Handoff]: Deliver final answer.", enable_thinking=False
    )
    assert cont_ids.shape[1] > 0
    assert in_think is False
    assert all(c["enable_thinking"] is False for c in captured_calls)

    # 2. Hierarchical Judger frame splits inside the user message BEFORE `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
    from hase.latent_mas import LatentAgentSpec

    prefix_t, suffix_t, h_in_think = collab._encode_hierarchical_judger_frame(
        judger=LatentAgentSpec(name="Judger", role_prompt="Synthesize cleanly.", latent_steps=0),
        task_block="Compare A vs B",
        enable_thinking=False,
    )
    assert prefix_t.shape[1] > 0
    assert suffix_t.shape[1] > 0
    assert h_in_think is False
    # Verify the last call rendered sentinel inside user content and closed `<think>\n\n</think>\n\n` in suffix
    last_rendered = collab._apply_chat_template(
        captured_calls[-1]["messages"], add_generation_prompt=True, enable_thinking=False
    )
    assert last_rendered is not None
    pre, suf = last_rendered.split("__HASE_LATENT_STREAMS__", 1)
    assert "<|im_start|>assistant" not in pre
    assert "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" in suf


def test_thinking_budget_forcing_closes_unclosed_think_and_decodes_final_answer() -> None:
    """Verify `_decode_from_state` injects `\n</think>\n\n` when a reasoning model exceeds its thinking budget."""
    # Token IDs: 1=EOS, 2=<think>, 3=</think>, 4='thought ', 5='FINAL ', 6='ANSWER', 7='\n'
    tok_map = {1: "", 2: "<think>", 3: "</think>", 4: "thought ", 5: "FINAL ", 6: "ANSWER", 7: "\n"}

    class _ThinkOnlyTokenizer:
        eos_token_id = 1
        pad_token_id = 0

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            if text == "<think>":
                return [2]
            if text == "</think>":
                return [3]
            if "</think>" in text:
                return [7, 3, 7]
            return [4]

        def convert_tokens_to_ids(self, tok: str) -> int:
            return {"<think>": 2, "</think>": 3}.get(tok, -1)

        def decode(self, ids: list[int], **kwargs: Any) -> str:
            return "".join(tok_map.get(i, "") for i in ids)

    class _DummyOut:
        def __init__(self, logits: torch.Tensor, past: Any) -> None:
            self.logits = logits
            self.past_key_values = past

    class _StubbornThinkingModel(torch.nn.Module):
        """Emits `<think>` then repeats token 4 forever until `</think>` (token 3) is injected, then emits `FINAL ANSWER` + EOS."""

        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.saw_close = False
            self.after_close_step = 0

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            past_key_values: Any = None,
            use_cache: bool = True,
            return_dict: bool = True,
        ) -> _DummyOut:
            seq_in = input_ids[0].tolist()
            if 3 in seq_in:
                self.saw_close = True
            prev_len = int(past_key_values[0][0].shape[-2]) if past_key_values is not None else 0
            new_len = prev_len + len(seq_in)
            new_past = ((torch.zeros(1, 1, new_len, 1), torch.zeros(1, 1, new_len, 1)),)
            logits = torch.full((1, len(seq_in), 10), -10.0)
            if not self.saw_close:
                logits[:, -1, 4] = 10.0  # keep thinking forever
            else:
                seq_ans = [5, 6, 1]  # FINAL -> ANSWER -> EOS
                nxt = seq_ans[min(self.after_close_step, len(seq_ans) - 1)]
                self.after_close_step += 1
                logits[:, -1, nxt] = 10.0
            return _DummyOut(logits=logits, past=new_past)

    collab = LatentMASCollaborator(model_name_or_path="mock-thinking", device="cpu", lazy_load=True)
    collab.tokenizer = _ThinkOnlyTokenizer()
    collab.model = _StubbornThinkingModel()
    collab.eos_id = 1
    collab.eos_ids = {1}
    collab._loaded = True

    # First logit predicts `<think>` (token 2)
    init_logits = torch.full((1, 10), -10.0)
    init_logits[0, 2] = 10.0
    init_past = ((torch.zeros(1, 1, 5, 1), torch.zeros(1, 1, 5, 1)),)

    final_text, thinking_text, comp_toks = collab._decode_from_state(
        last_logits=init_logits,
        past_key_values=init_past,
        tiny_embeds_seq=None,
        max_new_tokens=16,
        temperature=0.0,
        started_in_thinking=False,
        enable_thinking=False,
    )
    assert collab.model.saw_close is True
    assert final_text == "FINAL ANSWER"
    assert "thought" in thinking_text
    assert "<think>" not in final_text
    assert "</think>" not in final_text
    assert comp_toks >= 5

    # Also verify `split_thinking_and_answer` across all edge cases
    assert split_thinking_and_answer("<think>abc</think>\nFinal.") == ("Final.", "abc", False)
    assert split_thinking_and_answer("abc</think>\nFinal.", started_in_thinking=True) == ("Final.", "abc", False)
    assert split_thinking_and_answer("<think>incomplete reasoning...") == ("", "incomplete reasoning...", True)
    assert split_thinking_and_answer("plain direct output") == ("plain direct output", "", False)


def test_soft_manifold_blocks_rmsnorm_outliers_and_qwen3_monotonic_positions() -> None:
    """Verify soft-manifold latent projection eliminates RMSNorm outlier channels and Qwen3 passes monotonic RoPE positions."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from hase.latent_mas import _sample_next_token

    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        eos_token_id=2,
    )
    qwen_model = Qwen3ForCausalLM(cfg).eval()
    # Zero out channel 0 across all token embeddings so any channel-0 energy is strictly OOD (RMSNorm outlier)
    with torch.no_grad():
        qwen_model.get_input_embeddings().weight[:, 0] = 0.0

    class _MinTok:
        eos_token_id = 2
        pad_token_id = 0
        all_special_ids = [0, 1, 2]

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            return [3 + (b % 120) for b in text.encode("utf-8")[:64]] or [3]

        def decode(self, ids: list[int], **kwargs: Any) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids if i > 2) or "ok"

    collab = LatentMASCollaborator(model_name_or_path="Qwen/Qwen3-4B", device="cpu", lazy_load=True)
    collab.tokenizer = _MinTok()
    collab.model = qwen_model
    collab.eos_id = 2
    collab.eos_ids = {2}
    collab._realign_matrix, collab._target_norm = collab._build_latent_realign_matrix(qwen_model)
    collab._loaded = True

    # Inject a massive RMSNorm outlier on channel 0 (magnitude 500.0) and a huge logit on EOS (id=2)
    outlier_hidden = torch.zeros(1, 32)
    outlier_hidden[0, 0] = 500.0
    outlier_hidden[0, 1] = 1.0
    logits = torch.zeros(1, 128)
    logits[0, 2] = 100.0  # EOS must be excluded from soft-manifold latent pool
    logits[0, 5] = 8.0
    logits[0, 6] = 7.5

    soft_vec = collab.compute_latent_embedding(outlier_hidden, logits)
    # Channel 0 MUST stay exactly 0.0 (zero OOD RMSNorm outlier leakage!)
    assert abs(float(soft_vec[0, 0].item())) < 1e-6
    assert abs(float(soft_vec.float().norm().item()) - collab._target_norm) < 1e-3

    # Verify full Sequential + Hierarchical Qwen3 forward with explicit position_ids & cache_position
    seq_res = collab.collaborate(
        query="Check Qwen3 soft-manifold sequential KV transfer",
        mode="sequential",
        latent_steps=3,
        max_new_tokens=10,
        temperature=0.0,
    )
    assert seq_res.ok and seq_res.total_latent_steps == 9

    hier_res = collab.collaborate(
        query="Check Qwen3 soft-manifold hierarchical splicing",
        mode="hierarchical",
        latent_steps=3,
        max_new_tokens=10,
        temperature=0.0,
    )
    assert hier_res.ok and hier_res.total_latent_steps == 9

    # Verify consecutive-repeat guard breaks out of repeated-dot loops (`.` token id=4)
    dot_logits = torch.tensor([-5.0, -5.0, -5.0, -5.0, 5.0, 3.5])
    # After 3 consecutive dots (`[4, 4, 4]`), penalty `2.0 * 3 = 6.0` drops token 4 below token 5
    nxt = _sample_next_token(
        dot_logits,
        temperature=0.0,
        generated_ids=[4, 4, 4],
        repetition_penalty=1.0,
        consecutive_repeat_penalty=2.0,
    )
    assert nxt == 5
