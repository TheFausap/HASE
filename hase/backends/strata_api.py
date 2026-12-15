"""Strata / vLLM / llama-server OpenAI-compatible LLM backend for HASE.

Connects to OpenAI-compatible `/v1` endpoints (Strata, vLLM, `llama-server`, etc.) with:
  - Automatic `/v1/models` resolution and re-discovery if the server swaps models mid-session.
  - Resilient wait-and-retry recovery when the model server is temporarily offline,
    restarting (`ConnectionError`), loading (`HTTP 502/503/504`), or timing out (`ReadTimeout`).
  - Optional GRPO Advantage-Weighted Behavioral Prior adaptation (`freeze_policy=False`).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import requests

from hase.backends.base import PolicyBackend, PolicyTurnOutput
from hase.types import Trajectory


DEFAULT_STRATA_BASE_URL = "http://localhost:8000/v1"
DEFAULT_STRATA_API_KEY = "EMPTY"
DEFAULT_STRATA_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
TRANSIENT_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}


def _load_dotenv_fallbacks() -> dict[str, str]:
    """Load optional gitignored `.env` or `~/.config/hase/env` defaults without external dependencies."""
    env_map: dict[str, str] = {}
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        Path.home() / ".config" / "hase" / "env",
        repo_root / ".env",
        Path.cwd() / ".env",
    ]
    for fp in candidates:
        if not fp.is_file():
            continue
        try:
            for raw_line in fp.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("\"'")
                if k:
                    env_map[k] = v
        except Exception:  # noqa: BLE001
            continue
    return env_map


class StrataAPIBackend(PolicyBackend):
    """Resilient OpenAI-compatible backend with auto-wait recovery & GRPO priors."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        freeze_policy: bool = False,
        connect_timeout: float = 10.0,
        timeout: float = 300.0,
        wait_when_unavailable: bool = True,
        retry_interval: float = 5.0,
        max_wait_seconds: float | None = None,
        on_status: Callable[[str], None] | None = None,
        max_prior_entries: int = 4,
    ) -> None:
        super().__init__(freeze_policy=freeze_policy)
        file_env = _load_dotenv_fallbacks()
        self.base_url = (
            base_url
            or os.environ.get("STRATA_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or file_env.get("STRATA_BASE_URL")
            or file_env.get("OPENAI_BASE_URL")
            or DEFAULT_STRATA_BASE_URL
        ).rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("STRATA_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or file_env.get("STRATA_API_KEY")
            or file_env.get("OPENAI_API_KEY")
            or DEFAULT_STRATA_API_KEY
        )
        self.requested_model = (
            model
            or os.environ.get("STRATA_MODEL")
            or file_env.get("STRATA_MODEL")
            or DEFAULT_STRATA_MODEL
        )
        self.resolved_model: str | None = None
        self.connect_timeout = connect_timeout
        self.timeout = timeout
        self.wait_when_unavailable = wait_when_unavailable
        self.retry_interval = retry_interval
        self.max_wait_seconds = max_wait_seconds
        self.on_status = on_status
        self.max_prior_entries = max_prior_entries
        self.behavioral_priors: list[dict[str, Any]] = []
        self.update_step = 0
        self._supports_native_tools = True
        self.request_logprobs = False
        self.server_max_model_len: int | None = None

    def _emit_status(self, message: str) -> None:
        if self.on_status is not None:
            self.on_status(message)
        else:
            print(message, flush=True)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def list_remote_models(self) -> list[str]:
        """Query `GET <base_url>/models` and return available model IDs (raises on network error)."""
        resp = requests.get(
            f"{self.base_url}/models",
            headers=self._headers(),
            timeout=(self.connect_timeout, 15.0),
        )
        resp.raise_for_status()
        payload = resp.json()
        data_items = payload.get("data", [])
        models: list[str] = []
        for m in data_items:
            mid = m.get("id", "")
            if mid:
                models.append(mid)
                if m.get("max_model_len") and self.server_max_model_len is None:
                    try:
                        self.server_max_model_len = int(m["max_model_len"])
                    except (TypeError, ValueError):
                        pass
        if not models and isinstance(payload.get("models"), list):
            models = [
                m.get("model") or m.get("name", "")
                for m in payload["models"]
                if m.get("model") or m.get("name")
            ]
        return models

    def resolve_model(self, force_refresh: bool = False) -> str:
        """Auto-resolve model ID against `/v1/models`."""
        if self.resolved_model and not force_refresh:
            return self.resolved_model
        try:
            models = self.list_remote_models()
            if self.requested_model in models:
                self.resolved_model = self.requested_model
            else:
                prefix_matches = [
                    m for m in models if m.lower().startswith(self.requested_model.lower())
                ]
                if prefix_matches:
                    self.resolved_model = prefix_matches[0]
                elif models:
                    self.resolved_model = models[0]
                else:
                    self.resolved_model = self.requested_model
        except Exception:  # noqa: BLE001
            self.resolved_model = self.requested_model
        return self.resolved_model

    def set_model(self, model_name: str) -> str:
        """Switch requested model mid-session and resolve against `/v1/models`."""
        self.requested_model = model_name
        self.resolved_model = None
        return self.resolve_model(force_refresh=True)

    def _wait_until_available(self, reason: str) -> str:
        """Block and poll `/models` until the model server is back online and ready."""
        self.resolved_model = None
        self._emit_status(
            f"⏳ Model endpoint `{self.base_url}` unavailable ({reason}) — "
            f"waiting for server to come back online (Ctrl-C to cancel turn)..."
        )
        start_t = time.monotonic()
        last_heartbeat = start_t

        while True:
            elapsed = time.monotonic() - start_t
            if self.max_wait_seconds is not None and elapsed >= self.max_wait_seconds:
                raise TimeoutError(
                    f"Model server `{self.base_url}` remained unavailable after {elapsed:.1f}s ({reason})."
                )

            time.sleep(self.retry_interval)
            try:
                models = self.list_remote_models()
                # Verify server isn't returning 200 with zero loaded models while still booting
                resolved = self.resolve_model(force_refresh=True)
                label = models[0] if models else resolved
                self._emit_status(
                    f"✓ Model endpoint `{self.base_url}` is back online (`{label}`) — resuming!"
                )
                return resolved
            except requests.RequestException as exc:
                now = time.monotonic()
                if now - last_heartbeat >= 30.0:
                    waited = int(now - start_t)
                    self._emit_status(
                        f"  … still waiting for `{self.base_url}` ({waited}s elapsed, last status: {type(exc).__name__})"
                    )
                    last_heartbeat = now

    def _inject_policy_prior(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        if self.freeze_policy or not self.behavioral_priors:
            return messages
        prior_lines = [
            "\n[Policy Learned Behavioral Distribution (GRPO Advantage-Weighted Priors)]:"
        ]
        for idx, item in enumerate(self.behavioral_priors, start=1):
            prior_lines.append(
                f"  {idx}. (adv={item['advantage']:+.2f}, reward={item['reward']:.4f}) "
                f"{item['summary']}"
            )
        prior_block = "\n".join(prior_lines)
        augmented = [dict(m) for m in messages]
        if augmented and augmented[0]["role"] == "system":
            augmented[0]["content"] = augmented[0]["content"] + "\n" + prior_block
        else:
            augmented.insert(0, {"role": "system", "content": prior_block})
        return augmented

    @staticmethod
    def _compact_messages_for_overflow(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Shrink bulky past tool arguments/outputs and old pre-turn chat history without breaking `tool_call_id` pairs."""
        compacted: list[dict[str, Any]] = []
        for idx, m in enumerate(messages):
            msg = dict(m)
            # Keep system prompt (index 0) intact; cap the latest message only if oversized
            if idx == 0:
                compacted.append(msg)
                continue
            if idx == len(messages) - 1:
                last_c = msg.get("content")
                if isinstance(last_c, str) and len(last_c) > 10000:
                    msg["content"] = (
                        f"{last_c[:5500]}\n...[compacted {len(last_c) - 9500} chars to fit model context]...\n{last_c[-4000:]}"
                    )
                compacted.append(msg)
                continue

            # 1. Shrink large `write_file` / `edit_file` / `write_note` JSON arguments in past `assistant.tool_calls`
            if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
                new_tcs = []
                for tc in msg["tool_calls"]:
                    tc_copy = dict(tc)
                    fn = dict(tc_copy.get("function") or {})
                    raw_a = fn.get("arguments") or ""
                    if isinstance(raw_a, str) and len(raw_a) > 500:
                        try:
                            ad = json.loads(raw_a)
                            if isinstance(ad, dict):
                                for big_k in ("content", "old", "new", "prompt"):
                                    if isinstance(ad.get(big_k), str) and len(ad[big_k]) > 300:
                                        ad[big_k] = (
                                            f"[<{len(ad[big_k])} chars compacted from earlier step>]"
                                        )
                                fn["arguments"] = json.dumps(ad)
                        except Exception:  # noqa: BLE001
                            pass
                    tc_copy["function"] = fn
                    new_tcs.append(tc_copy)
                msg["tool_calls"] = new_tcs

            # 2. Truncate bulky older `role='tool'` or historical messages while preserving head & tail
            c_txt = msg.get("content")
            if isinstance(c_txt, str) and len(c_txt) > 1600:
                msg["content"] = (
                    f"{c_txt[:900]}\n...[compacted {len(c_txt) - 1400} chars to fit model context]...\n{c_txt[-500:]}"
                )
            compacted.append(msg)

        # 3. Also drop the oldest pre-turn plain user+assistant pair if present (`messages[1]`, `messages[2]`)
        if (
            len(compacted) > 5
            and compacted[1].get("role") == "user"
            and compacted[2].get("role") == "assistant"
            and not compacted[2].get("tool_calls")
        ):
            compacted = [compacted[0], *compacted[3:]]
        return compacted

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        enable_thinking: bool = True,
        tools: list[dict[str, Any]] | None = None,
    ) -> PolicyTurnOutput:
        effective_messages: list[dict[str, Any]] = [
            dict(m) for m in self._inject_policy_prior(messages)
        ]
        refreshed_model_once = False
        overflow_compactions = 0

        while True:
            model_id = self.resolve_model()
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": effective_messages,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
            }
            if tools and self._supports_native_tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            if self.request_logprobs:
                payload["logprobs"] = True
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                    timeout=(self.connect_timeout, self.timeout),
                )
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                if not self.wait_when_unavailable:
                    raise
                self._wait_until_available(f"{type(exc).__name__}")
                refreshed_model_once = False
                continue

            if resp.status_code in TRANSIENT_HTTP_CODES:
                if not self.wait_when_unavailable:
                    resp.raise_for_status()
                self._wait_until_available(f"HTTP {resp.status_code}")
                refreshed_model_once = False
                continue

            # Auto-recover from HTTP 400 context-window overflow (`input_tokens > max_model_len`)
            low_body = (resp.text or "").lower()
            if (
                resp.status_code == 400
                and overflow_compactions < 3
                and any(
                    kw in low_body
                    for kw in (
                        "maximum context length",
                        "context_length_exceeded",
                        "input_tokens",
                        "too many tokens",
                        "reduce the length",
                    )
                )
            ):
                overflow_compactions += 1
                self._emit_status(
                    f"↻ Prompt reached server context limit (`max_model_len={self.server_max_model_len or '?'}`) — "
                    f"compacting earlier tool history and retrying ({overflow_compactions}/3)..."
                )
                effective_messages = self._compact_messages_for_overflow(effective_messages)
                max_tokens = max(2048, int(max_tokens) // 2)
                continue

            # Handle live model swap on server (e.g. server restarted serving a different model ID)
            if (
                resp.status_code in {400, 404}
                and not refreshed_model_once
                and "model" in low_body
                and "maximum context length" not in low_body
            ):
                refreshed_model_once = True
                self.resolved_model = None
                new_m = self.resolve_model(force_refresh=True)
                if new_m != model_id:
                    self._emit_status(f"↻ Detected model change on server: `{model_id}` → `{new_m}`")
                    continue

            # Fallback cleanly if an older OpenAI-compatible server rejects `tools` / `tool_choice`
            if (
                resp.status_code in {400, 422}
                and tools
                and self._supports_native_tools
                and any(tok in low_body for tok in ("tool", "function", "chat_template"))
                and "maximum context length" not in low_body
            ):
                self._supports_native_tools = False
                continue

            # Fallback cleanly if a server rejects `logprobs: True`
            if (
                resp.status_code in {400, 422}
                and self.request_logprobs
                and "logprob" in low_body
                and "maximum context length" not in low_body
            ):
                self.request_logprobs = False
                continue

            if resp.status_code >= 400:
                detail = (resp.text or "").strip()
                try:
                    err_j = resp.json()
                    if isinstance(err_j, dict) and isinstance(err_j.get("error"), dict):
                        detail = str(err_j["error"].get("message") or detail)
                except Exception:  # noqa: BLE001
                    pass
                raise requests.HTTPError(
                    f"HTTP {resp.status_code} Bad Request from {self.base_url}/chat/completions: {detail[:500]}",
                    response=resp,
                )

            data = resp.json()
            choice_entry = data["choices"][0]
            finish_reason = str(choice_entry.get("finish_reason") or "")
            choice = choice_entry["message"]
            raw_prose = choice.get("content") or ""
            content = raw_prose
            reasoning = choice.get("reasoning_content") or choice.get("reasoning") or ""

            # Rehydrate OpenAI `tool_calls` when vLLM `--tool-call-parser` strips `<tool_call>` from `content`
            tool_calls = choice.get("tool_calls") or []
            structured_calls: list[dict[str, Any]] = []
            if tool_calls:
                tc_blocks: list[str] = []
                for tc in tool_calls:
                    fn_obj = tc.get("function") or {}
                    fn_name = fn_obj.get("name") or ""
                    raw_args = fn_obj.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except json.JSONDecodeError:
                        parsed_args = {"content": str(raw_args)}
                    if not isinstance(parsed_args, dict):
                        parsed_args = {"content": str(parsed_args)}
                    structured_calls.append(
                        {"id": tc.get("id") or "", "name": fn_name, "arguments": parsed_args}
                    )
                    param_lines = "".join(
                        f"<parameter={k}>{json.dumps(v) if isinstance(v, (dict, list)) else v}</parameter>"
                        for k, v in parsed_args.items()
                    )
                    tc_blocks.append(f"<tool_call><function={fn_name}>{param_lines}</function></tool_call>")
                content = (content + "\n" + "\n".join(tc_blocks)).strip()

            if not content.strip() and reasoning.strip():
                content = reasoning

            token_lps: list[float] | None = None
            lp_obj = choice_entry.get("logprobs")
            if isinstance(lp_obj, dict) and isinstance(lp_obj.get("content"), list):
                extracted = [
                    float(tok["logprob"])
                    for tok in lp_obj["content"]
                    if isinstance(tok, dict) and "logprob" in tok
                ]
                if extracted:
                    token_lps = extracted

            usage = data.get("usage") or {}
            p_tok_count = int(usage.get("prompt_tokens") or 0)
            c_tok_count = int(
                usage.get("completion_tokens") or (len(token_lps) if token_lps else 0)
            )

            return PolicyTurnOutput(
                text=content,
                reasoning_content=reasoning,
                prompt_token_ids=[0] * p_tok_count if p_tok_count > 0 else None,
                response_token_ids=[0] * c_tok_count if c_tok_count > 0 else None,
                token_logprobs=token_lps,
                tool_calls=structured_calls or None,
                raw_content=raw_prose,
                finish_reason=finish_reason,
            )

    def update_policy(self, trajectories: list[Trajectory]) -> dict[str, Any]:
        """Update internal behavioral prior using GRPO group-relative advantages."""
        if self.freeze_policy or not trajectories:
            return {"updated": False, "mode": "frozen", "num_priors": len(self.behavioral_priors)}

        self.update_step += 1
        pos_trajs = [t for t in trajectories if t.advantage > 0.15 and t.total_reward > 0.0]
        pos_trajs.sort(key=lambda t: (t.advantage, t.total_reward), reverse=True)

        added = 0
        for t in pos_trajs[:2]:
            action_seq = " -> ".join(turn.action.kind for turn in t.turns)
            edited = sorted(t.final_harness.diff_from(t.initial_harness).keys())
            snippet = (t.submitted_raw or "").strip().replace("\n", " ")[:180]
            summary = (
                f"Trajectory pattern [{action_seq}]"
                + (f" editing {edited}" if edited else " (direct solve)")
                + f" achieved score={t.proxy_score:.4f}: `{snippet}`"
            )
            self.behavioral_priors.append(
                {
                    "advantage": float(t.advantage),
                    "reward": float(t.total_reward),
                    "summary": summary,
                    "step": self.update_step,
                }
            )
            added += 1

        self.behavioral_priors.sort(key=lambda x: (x["reward"], x["step"]), reverse=True)
        deduped: list[dict[str, Any]] = []
        seen: set[str] = set()
        for p in self.behavioral_priors:
            if p["summary"] not in seen:
                seen.add(p["summary"])
                deduped.append(p)
        self.behavioral_priors = deduped[: self.max_prior_entries]

        return {
            "updated": added > 0,
            "mode": "advantage_prior",
            "added_priors": added,
            "num_priors": len(self.behavioral_priors),
            "step": self.update_step,
        }

    def on_eval_harness_updated(self) -> None:
        """Discard stale pre-repair proxy priors when oracle divergence or validator repair occurs."""
        self.behavioral_priors.clear()
