"""Unit tests for resilient server outage waiting, retry, and live model-swap recovery."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import requests

from hase.backends.strata_api import StrataAPIBackend


def _mock_response(status_code: int, json_data: dict[str, Any] | None = None, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.json.return_value = json_data or {}
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status_code}: {text}")
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_strata_waits_across_read_timeout_and_connection_error_then_recovers() -> None:
    status_logs: list[str] = []
    backend = StrataAPIBackend(
        base_url="http://127.0.0.1:9931/v1",
        model="old-model",
        retry_interval=0.01,
        on_status=status_logs.append,
    )
    backend.resolved_model = "old-model"

    # Sequence on GET /models during outage recovery:
    #   1st poll: ConnectionError (server still down)
    #   2nd poll: HTTP 200 with newly swapped model "new-vllm-model"!
    #   3rd call (inside resolve_model(force_refresh=True)): HTTP 200
    get_side_effects = [
        requests.exceptions.ConnectionError("Connection refused"),
        _mock_response(200, {"data": [{"id": "new-vllm-model"}]}),
        _mock_response(200, {"data": [{"id": "new-vllm-model"}]}),
    ]

    # Sequence on POST /chat/completions:
    #   1st call: ReadTimeout (exact crash from user traceback!)
    #   2nd call (after server comes back): HTTP 200 OK!
    post_side_effects = [
        requests.exceptions.ReadTimeout("Read timed out"),
        _mock_response(
            200,
            {"choices": [{"message": {"content": "Recovered cleanly on new model!"}}]},
        ),
    ]

    with patch("hase.backends.strata_api.requests.get", side_effect=get_side_effects), patch(
        "hase.backends.strata_api.requests.post", side_effect=post_side_effects
    ) as mock_post:
        out = backend.generate_turn(messages=[{"role": "user", "content": "Hello"}])

    assert out.text == "Recovered cleanly on new model!"
    assert backend.resolved_model == "new-vllm-model"
    # Second POST used the newly discovered model ID automatically
    second_payload = mock_post.call_args_list[1].kwargs["json"]
    assert second_payload["model"] == "new-vllm-model"
    assert any("unavailable (ReadTimeout)" in s for s in status_logs)
    assert any("back online" in s for s in status_logs)


def test_strata_handles_503_loading_and_404_model_swap() -> None:
    logs: list[str] = []
    backend = StrataAPIBackend(
        base_url="http://127.0.0.1:9931/v1",
        model="stale-gguf",
        retry_interval=0.01,
        on_status=logs.append,
    )
    backend.resolved_model = "stale-gguf"

    # 1st POST -> 404 model not found -> refreshes `/models` -> 2nd POST -> 503 Loading -> waits -> 3rd POST -> 200 OK
    get_effects = [
        _mock_response(200, {"data": [{"id": "qwen3-vllm"}]}),
        _mock_response(200, {"data": [{"id": "qwen3-vllm"}]}),
        _mock_response(200, {"data": [{"id": "qwen3-vllm"}]}),
    ]
    post_effects = [
        _mock_response(404, text='{"error": "The model `stale-gguf` does not exist"}'),
        _mock_response(503, text="Loading model"),
        _mock_response(200, {"choices": [{"message": {"content": "Ready after 503!"}}]}),
    ]

    with patch("hase.backends.strata_api.requests.get", side_effect=get_effects), patch(
        "hase.backends.strata_api.requests.post", side_effect=post_effects
    ):
        out = backend.generate_turn(messages=[{"role": "user", "content": "Ping"}])

    assert out.text == "Ready after 503!"
    assert any("Detected model change" in s for s in logs)
    assert any("HTTP 503" in s for s in logs)


def test_strata_rehydrates_vllm_parsed_tool_calls() -> None:
    """When vLLM `--tool-call-parser qwen4` moves `<tool_call>` into `message.tool_calls` with `content=None`."""
    from hase.agent.workspace_tools import parse_brainstorm_turns

    backend = StrataAPIBackend(base_url="http://127.0.0.1:9100/v1")
    backend.resolved_model = "Qwen/Qwen4-35B-A3B-FP8"

    vllm_msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "write_file",
                    "arguments": '{"path": "scripts/probe.py", "content": "print(391)"}',
                },
            }
        ],
    }
    with patch(
        "hase.backends.strata_api.requests.post",
        return_value=_mock_response(200, {"choices": [{"message": vllm_msg}]}),
    ):
        out = backend.generate_turn(messages=[{"role": "user", "content": "write script"}])

    acts = parse_brainstorm_turns(out.text)
    assert len(acts) == 1
    assert acts[0].kind == "write_file"
    assert acts[0].args["path"] == "scripts/probe.py"
    assert acts[0].content == "print(391)"
    assert out.tool_calls is not None
    assert out.tool_calls[0]["name"] == "write_file"


def test_strata_sends_openai_tools_and_falls_back_on_legacy_400() -> None:
    """Verify `tools` + `tool_choice='auto'` are sent to vLLM, with automatic fallback if a legacy server rejects `tools`."""
    from hase.agent.workspace_tools import OPENAI_ELEPHANT_TOOLS

    backend = StrataAPIBackend(base_url="http://127.0.0.1:9100/v1")
    backend.resolved_model = "Qwen/Qwen4-35B-A3B-FP8"

    post_effects = [
        _mock_response(400, text='{"error": "This server chat_template does not support tools"}'),
        _mock_response(200, {"choices": [{"message": {"content": "<ws_ls path=\".\"/>"}}]}),
    ]
    with patch("hase.backends.strata_api.requests.post", side_effect=post_effects) as mock_post:
        out = backend.generate_turn(
            messages=[{"role": "user", "content": "ls"}],
            tools=OPENAI_ELEPHANT_TOOLS,
        )

    assert out.text == '<ws_ls path="."/>'
    first_payload = mock_post.call_args_list[0].kwargs["json"]
    second_payload = mock_post.call_args_list[1].kwargs["json"]
    assert "tools" in first_payload and first_payload["tool_choice"] == "auto"
    assert "tools" not in second_payload


def test_strata_auto_compacts_and_recovers_on_400_context_length_exceeded() -> None:
    """Reproduce exact vLLM 65536-token HTTP 400 error and verify automatic compaction + retry."""
    status_logs: list[str] = []
    backend = StrataAPIBackend(
        base_url="http://127.0.0.1:9100/v1",
        on_status=status_logs.append,
    )
    backend.resolved_model = "Qwen/Qwen4-35B-A3B-FP8"
    backend.server_max_model_len = 65536

    huge_write_args = '{"path": "zoom_out_report.md", "content": "' + ("A" * 12000) + '"}'
    huge_tool_obs = "B" * 12000
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Old turn question"},
        {"role": "assistant", "content": "Old turn answer"},
        {"role": "user", "content": "Run full 5-stage review"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc_big",
                    "type": "function",
                    "function": {"name": "write_file", "arguments": huge_write_args},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tc_big", "name": "write_file", "content": huge_tool_obs},
        {"role": "user", "content": "Finalize stage 9"},
    ]

    vllm_400_body = (
        '{"error":{"message":"This model\'s maximum context length is 65536 tokens. '
        'However, your prompt contains 67023 input tokens, which exceeds this limit.",'
        '"type":"BadRequestError","param":"input_tokens","code":400}}'
    )
    post_effects = [
        _mock_response(400, text=vllm_400_body),
        _mock_response(200, {"choices": [{"finish_reason": "stop", "message": {"content": "Stage 9 complete!"}}]}),
    ]
    with patch("hase.backends.strata_api.requests.post", side_effect=post_effects) as mock_post:
        out = backend.generate_turn(messages=messages, max_tokens=16384)

    assert out.text == "Stage 9 complete!"
    assert any("compacting earlier tool history" in s for s in status_logs)
    retried_msgs = mock_post.call_args_list[1].kwargs["json"]["messages"]
    # Verify `tc_big` tool_call_id pairing survived compaction AND huge payload shrank dramatically
    asst_tc_msgs = [m for m in retried_msgs if m.get("tool_calls")]
    tool_msgs = [m for m in retried_msgs if m.get("role") == "tool"]
    assert len(asst_tc_msgs) == 1 and len(tool_msgs) == 1
    assert asst_tc_msgs[0]["tool_calls"][0]["id"] == "tc_big"
    assert tool_msgs[0]["tool_call_id"] == "tc_big"
    assert len(asst_tc_msgs[0]["tool_calls"][0]["function"]["arguments"]) < 400
    assert len(tool_msgs[0]["content"]) < 2000
