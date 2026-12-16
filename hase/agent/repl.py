"""Interactive Rich REPL & Multi-Angle `/fanout` Brainstorming Agent (`hase-chat`)."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import select
import sys
import time
from pathlib import Path
from typing import Any, Callable

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.syntax import Syntax
from rich.table import Table

from hase.agent.evolver import BrainstormEvolver, EvolutionReport
from hase.agent.feedback import (
    FeedbackProcessor,
    FeedbackSignal,
    distill_explicit_memory,
    is_explicit_remember_request,
)
from hase.agent.lora_trainer import LoRAGRPOTrainer
from hase.agent.neural_head import NeuralPolicyAdapter
from hase.agent.plugins import AgentPluginRegistry, PluginSkill
from hase.agent.store import EpisodeRecord, HASEBrainstormStore, LoggedTrajectory, MemoryEntry
from hase.agent.workspace_tools import (
    AgentTurnAction,
    BRAINSTORM_TOOL_INSTRUCTIONS,
    GOLDFISH_READONLY_TOOL_INSTRUCTIONS,
    NATIVE_ELEPHANT_TOOL_INSTRUCTIONS,
    NATIVE_GOLDFISH_TOOL_INSTRUCTIONS,
    OPENAI_ELEPHANT_TOOLS,
    OPENAI_GOLDFISH_READONLY_TOOLS,
    ProjectWorkspaceTools,
    format_tool_label,
    parse_brainstorm_turns,
    parse_structured_tool_calls,
    read_cache_key,
    strip_tool_tags,
)
from hase.backends.base import PolicyBackend
from hase.backends.strata_api import StrataAPIBackend, _load_dotenv_fallbacks

SLASH_COMMANDS = [
    "/help",
    "/paste",
    "/plugins",
    "/skill",
    "/latent",
    "/fanout",
    "/ideas",
    "/pick",
    "/mistake",
    "/good",
    "/evolve",
    "/train-lora",
    "/history",
    "/shell",
    "/models",
    "/model",
    "/status",
    "/harness",
    "/remember",
    "/memories",
    "/mismatches",
    "/save",
    "/notes",
    "/rollback",
    "/clear",
    "/quit",
    "/exit",
]

FANOUT_LENSES = [
    ("Pragmatic & Minimalist", "Focus on the simplest high-leverage architecture, concrete implementation steps, and immediate bottlenecks."),
    ("First-Principles Rethink", "Challenge default assumptions; propose a structurally cleaner or unconventional mechanism with clear trade-offs."),
    ("Failure-Mode & Stress-Test", "Design backwards from edge cases, scaling bottlenecks, and failure modes; propose resilient safeguards."),
    ("Composable & Modular", "Decompose the problem into clean, orthogonal primitives and interfaces that can evolve independently."),
]


class _SlashCommandCompleter(Completer):
    """Pop up completions ONLY when typing a leading `/command` or `/plugin:skill` token."""

    def __init__(self, extra_commands: list[str] | None = None) -> None:
        merged = list(SLASH_COMMANDS)
        for cmd in extra_commands or []:
            if cmd not in merged:
                merged.append(cmd)
        self.commands = merged

    def get_completions(self, document: Any, complete_event: Any):
        text = document.text_before_cursor
        if not text.startswith("/") or " " in text or "\n" in text or "/" in text[1:]:
            return
        low = text.lower()
        for cmd in self.commands:
            if cmd.lower().startswith(low):
                yield Completion(cmd, start_position=-len(text))


def _has_unclosed_triple_quote(text: str) -> bool:
    """Return True when `text` has an odd number of `\"\"\"` or `'''` fences."""
    return (text.count('"""') % 2 == 1) or (text.count("'''") % 2 == 1)


def _has_unread_input_bytes(app_input: Any) -> bool:
    """Check if raw bytes are already buffered on the underlying input fd (non-bracketed paste burst)."""
    try:
        fd = app_input.fileno()
        ready, _, _ = select.select([fd], [], [], 0.0)
        return bool(ready)
    except Exception:  # noqa: BLE001
        return False


def is_slash_command_input(raw: str) -> bool:
    """Distinguish real `/command` or `/plugin:skill` invocations from pasted Unix paths (`/opt/...`) or comments."""
    stripped = raw.strip()
    if not stripped.startswith("/"):
        return False
    first_token = stripped.split(maxsplit=1)[0]
    if "/" in first_token[1:]:
        return False
    return bool(re.match(r"^/[a-zA-Z][a-zA-Z0-9_-]*(?::[a-zA-Z0-9_-]+)?$", first_token))


def build_multiline_prompt_session(
    history_path: Path,
    input_obj: Any = None,
    output_obj: Any = None,
    extra_commands: list[str] | None = None,
) -> PromptSession[str]:
    """Create a multi-line-paste-safe `PromptSession`.

    Key behaviors:
      - Bracketed paste (`Ctrl+Shift+V`, middle-click, terminal paste) inserts all
        lines into the buffer WITHOUT premature submission, even with embedded newlines.
      - Non-bracketed paste bursts (when queued keys or unread fd bytes remain) also
        coalesce into newlines instead of splitting across multiple turns.
      - `Enter` submits the entire buffer, EXCEPT when:
          * the current line ends with `\\` (strips `\\` and adds a newline), or
          * a `\"\"\"` / `'''` fence is still unclosed (adds a newline until closed).
      - `Alt+Enter` or `Ctrl+J` inserts a literal newline manually anywhere.
    """
    kb = KeyBindings()

    @kb.add(Keys.BracketedPaste)
    def _on_paste(event: Any) -> None:
        data = event.data.replace("\r\n", "\n").replace("\r", "\n")
        event.current_buffer.insert_text(data)

    @kb.add("enter")
    def _on_enter(event: Any) -> None:
        buf = event.current_buffer
        line_before = buf.document.current_line_before_cursor

        # 1. Explicit trailing backslash continuation
        if line_before.endswith("\\"):
            buf.delete_before_cursor(count=1)
            buf.insert_text("\n")
            return

        # 2. Unclosed triple-quoted block (`"""` or `'''`)
        if _has_unclosed_triple_quote(buf.text):
            buf.insert_text("\n")
            return

        # 3. Non-bracketed paste burst: more characters are already queued right behind this CR
        if bool(getattr(event.key_processor, "input_queue", None)) or _has_unread_input_bytes(
            event.app.input
        ):
            buf.insert_text("\n")
            return

        buf.validate_and_handle()

    @kb.add("escape", "enter")
    @kb.add("c-j")
    def _on_newline(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    history_path.parent.mkdir(parents=True, exist_ok=True)
    return PromptSession(
        history=FileHistory(str(history_path)),
        completer=_SlashCommandCompleter(extra_commands=extra_commands),
        complete_while_typing=True,
        multiline=True,
        key_bindings=kb,
        prompt_continuation=ANSI("\x1b[2m   ... \x1b[0m"),
        input=input_obj,
        output=output_obj,
    )


class BrainstormREPL:
    """Self-evolving interactive brainstorming CLI agent."""

    def __init__(
        self,
        workspace_root: str | Path,
        policy: PolicyBackend,
        max_tool_steps: int = 32,
        max_tokens_per_turn: int = 16384,
        default_fanout: int = 3,
        enable_thinking: bool = False,
        auto_evolve_on_exit: bool = False,
        shell_policy: str = "ask",
        resume_turns: int = 6,
        lora_reload_url: str | None = None,
        lora_worker_url: str | None = None,
        lora_worker_key: str | None = None,
        latent_model: str | None = None,
        default_latent_steps: int = 16,
        extra_plugin_dirs: list[Path] | None = None,
        include_global_plugins: bool = True,
        ask_question_fn: Callable[[str, list[str]], str] | None = None,
        console: Console | None = None,
    ) -> None:
        self.policy = policy
        self.store = HASEBrainstormStore(workspace_root, judge_policy=policy)
        self.session_id = f"sess_{int(time.time())}"
        self.console = console or Console()
        self.plugin_registry = AgentPluginRegistry(
            workspace_root=self.store.workspace_root,
            extra_plugin_dirs=extra_plugin_dirs,
            include_global_plugins=include_global_plugins,
        )
        self.active_skill: PluginSkill | None = None
        file_env = _load_dotenv_fallbacks()
        policy_worker_url = getattr(self.policy, "lora_worker_url", None)
        self.lora_worker_url = (
            (
                lora_worker_url
                or policy_worker_url
                or os.environ.get("HASE_LORA_WORKER_URL")
                or file_env.get("HASE_LORA_WORKER_URL")
                or ""
            )
            .strip()
            .rstrip("/")
            or None
        )
        self.lora_worker_key = (
            (
                lora_worker_key
                or os.environ.get("HASE_LORA_WORKER_KEY")
                or file_env.get("HASE_LORA_WORKER_KEY")
                or ""
            ).strip()
            or None
        )
        self.latent_model = (
            (
                latent_model
                or os.environ.get("HASE_LATENT_MODEL")
                or file_env.get("HASE_LATENT_MODEL")
                or ""
            ).strip()
            or None
        )
        self.default_latent_steps = max(1, int(default_latent_steps))
        self._local_latent_collaborator: Any = None
        self.ws_tools = ProjectWorkspaceTools(
            self.store,
            session_id=self.session_id,
            shell_policy=shell_policy,
            extra_read_roots=self.plugin_registry.allowed_read_roots,
            subagent_runner=self._run_goldfish_subagent,
            ask_question_fn=ask_question_fn or self._interactive_ask_question,
            latent_collaborate_fn=self._run_latent_tool_bridge,
        )
        self.feedback = FeedbackProcessor(self.store, session_id=self.session_id)
        self.evolver = BrainstormEvolver(self.store, policy=self.policy)
        self.neural_head = NeuralPolicyAdapter(self.store)
        self.max_tool_steps = max_tool_steps
        self.max_tokens_per_turn = max_tokens_per_turn
        self.default_fanout = default_fanout
        self.enable_thinking = enable_thinking
        self.auto_evolve_on_exit = auto_evolve_on_exit
        self.lora_reload_url = (
            lora_reload_url
            or os.environ.get("STRATA_LORA_RELOAD_URL")
            or file_env.get("STRATA_LORA_RELOAD_URL")
        )

        if isinstance(self.policy, StrataAPIBackend):
            self.policy.on_status = lambda msg: self.console.print(f"[yellow]{msg}[/yellow]")
            if not self.policy.freeze_policy:
                self.policy.behavioral_priors = self.store.load_priors()

        self.chat_history: list[dict[str, Any]] = []
        self.last_episode: EpisodeRecord | None = None
        self.pending_fanout: dict[str, Any] | None = None
        self.session_new_feedback_events: int = 0
        self.resumed_episode_count: int = 0

        if resume_turns > 0:
            past_eps = self.store.list_episodes()
            # Filter out unpicked `/fanout` losing candidates (`oracle_score == 0.2`) and unexecuted hallucinated replies
            convo_eps = [
                ep
                for ep in past_eps
                if ep.oracle_score != 0.2
                and not (
                    [a for a in ep.action_trace if a and a != "reply"] == []
                    and self._detect_hallucinated_execution_claim(ep.response, []) is not None
                )
            ]
            recent = convo_eps[-resume_turns:]
            for ep in recent:
                self._append_turn_to_chat_history(
                    query=ep.query,
                    reply_md=ep.response,
                    action_trace=ep.action_trace,
                    turn_id=ep.episode_id,
                )
            if recent:
                self.last_episode = recent[-1]
                self.resumed_episode_count = len(recent)

    # ------------------------------------------------------------------
    # Core Prompt Construction & Trajectory Execution
    # ------------------------------------------------------------------
    def _uses_native_openai_tools(self) -> bool:
        """Return True when the active policy backend supports native OpenAI `tools` + `role='tool'` turns."""
        if isinstance(self.policy, StrataAPIBackend):
            return bool(self.policy._supports_native_tools)
        return bool(getattr(self.policy, "supports_native_tools", False))

    def _append_turn_to_chat_history(
        self, query: str, reply_md: str, action_trace: list[str], turn_id: str
    ) -> None:
        """Record a completed turn in `chat_history`, preserving a compact `tool_calls` marker so the LLM never learns few-shot tool amnesia."""
        self.chat_history.append({"role": "user", "content": query})
        tool_acts = [a for a in action_trace if a and a != "reply"]
        if self._uses_native_openai_tools() and tool_acts:
            priority_order = (
                "write_file",
                "edit_file",
                "bash",
                "latent_collaborate",
                "invoke_subagent",
                "ws_read",
                "ws_ls",
                "ws_grep",
            )
            rep_tool = next((t for t in priority_order if t in tool_acts), tool_acts[0])
            stub_map: dict[str, dict[str, Any]] = {
                "write_file": {"path": "[prior-turn]", "content": "[<written>]"},
                "edit_file": {"path": "[prior-turn]", "old": "[<old>]", "new": "[<new>]"},
                "bash": {"command": "[prior-turn]"},
                "latent_collaborate": {"query": "[prior-turn]", "mode": "sequential"},
                "invoke_subagent": {"name": "research", "prompt": "[prior-turn]"},
                "ws_read": {"path": "[prior-turn]"},
                "ws_ls": {"path": "."},
                "ws_grep": {"pattern": "[prior-turn]"},
            }
            tc_id = f"hist_{turn_id}"
            self.chat_history.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": rep_tool,
                                "arguments": json.dumps(stub_map.get(rep_tool, {})),
                            },
                        }
                    ],
                }
            )
            self.chat_history.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": rep_tool,
                    "content": f"[Executed {len(tool_acts)} tool call(s) in prior turn: {', '.join(tool_acts[:10])}]",
                }
            )
        self.chat_history.append({"role": "assistant", "content": reply_md})

    @staticmethod
    def _slice_recent_history(
        history: list[dict[str, Any]], max_user_turns: int = 6
    ) -> list[dict[str, Any]]:
        """Slice the most recent `max_user_turns` complete turns starting cleanly at a `role='user'` boundary."""
        if not history:
            return []
        user_positions = [i for i, m in enumerate(history) if m.get("role") == "user"]
        if not user_positions:
            return list(history[-12:])
        start_idx = user_positions[-min(max_user_turns, len(user_positions))]
        return list(history[start_idx:])

    @staticmethod
    def _compact_turn_messages_in_place(messages: list[dict[str, Any]]) -> None:
        """Proactively compact completed large file-write arguments & stale read dumps across long multi-stage turns."""
        if len(messages) <= 4:
            return

        # 1. Compact already-executed `write_file` / `edit_file` / `write_note` arguments older than the last 2 messages
        cutoff = len(messages) - 2
        for idx in range(1, cutoff):
            msg = messages[idx]
            if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function") or {}
                    fname = fn.get("name") or ""
                    raw_args = fn.get("arguments") or ""
                    if fname in {"write_file", "write_note", "edit_file"} and isinstance(raw_args, str) and len(raw_args) > 700:
                        try:
                            ad = json.loads(raw_args)
                            if isinstance(ad, dict):
                                target_lbl = ad.get("path") or "disk"
                                changed = False
                                for k in ("content", "old", "new"):
                                    v = ad.get(k)
                                    if isinstance(v, str) and len(v) > 400 and not v.startswith("[<"):
                                        ad[k] = (
                                            f"[<{len(v)} chars already written to {target_lbl} — use ws_read if needed>]"
                                        )
                                        changed = True
                                if changed:
                                    fn["arguments"] = json.dumps(ad)
                        except Exception:  # noqa: BLE001
                            pass

        # 2. If total accumulated chars exceed ~110,000 (~30k tokens), compact older `role='tool'` dumps (>4 tool msgs ago)
        total_chars = sum(
            len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or []))
            for m in messages
        )
        if total_chars > 110_000:
            tool_indices = [i for i in range(1, len(messages)) if messages[i].get("role") == "tool"]
            for ti in tool_indices[:-4]:
                c_str = messages[ti].get("content")
                if isinstance(c_str, str) and len(c_str) > 2200 and "...[older tool output compacted" not in c_str:
                    messages[ti]["content"] = (
                        f"{c_str[:1200]}\n...[older tool output compacted ({len(c_str) - 1900} chars omitted)]...\n{c_str[-700:]}"
                    )

    @staticmethod
    def _append_tool_turn_messages(
        messages: list[dict[str, Any]],
        out: Any,
        per_call_observations: list[str],
        step_idx: int,
    ) -> None:
        """Append assistant tool call(s) + tool results using native OpenAI `role='tool'` when `out.tool_calls` exists."""
        if out.tool_calls and len(out.tool_calls) == len(per_call_observations):
            openai_tcs: list[dict[str, Any]] = []
            for tc_i, tc in enumerate(out.tool_calls):
                tc_id = str(tc.get("id") or f"call_{step_idx}_{tc_i}")
                tc_name = str(tc.get("name") or "")
                tc_args = tc.get("arguments") or {}
                arg_json = json.dumps(tc_args) if isinstance(tc_args, dict) else str(tc_args)
                openai_tcs.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": tc_name, "arguments": arg_json},
                    }
                )
            messages.append(
                {
                    "role": "assistant",
                    "content": out.raw_content if out.raw_content is not None else "",
                    "tool_calls": openai_tcs,
                }
            )
            for tc_obj, obs_text in zip(openai_tcs, per_call_observations):
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_obj["id"],
                        "name": tc_obj["function"]["name"],
                        "content": obs_text,
                    }
                )
        else:
            messages.append({"role": "assistant", "content": out.text})
            messages.append(
                {
                    "role": "user",
                    "content": "\n\n".join(per_call_observations)
                    + "\n\nContinue (call more tools if needed, or provide your final Markdown reply).",
                }
            )

    def _build_system_prompt(
        self, query: str, extra_lens: str = "", allow_tools: bool = True
    ) -> str:
        harness = self.store.load_harness()
        guide = harness.files.get("prompt.md", "").strip()
        mem_ctx, mem_err = self.store.run_memory_tools(query, harness=harness)
        if mem_err:
            mem_ctx = f"[Memory Tool Warning: {mem_err}]"

        parts = [
            guide,
            f"\n=== Cross-Session Memory & Learned Lessons ===\n{mem_ctx}",
            f"\n=== Workspace Root ===\n`{self.store.workspace_root}`",
        ]
        # Inject active plugin rules (`plugins/<name>/rules/*.md`) if present
        for plg in self.plugin_registry.plugins.values():
            for rule_body in plg.rules:
                parts.append(f"\n=== Plugin Rule (`{plg.name}`) ===\n{rule_body}")

        if allow_tools:
            if self._uses_native_openai_tools():
                parts.append(f"\n{NATIVE_ELEPHANT_TOOL_INSTRUCTIONS}")
            else:
                parts.append(f"\n{BRAINSTORM_TOOL_INSTRUCTIONS}")
        else:
            parts.append(
                "\n=== Synthesis Mode (Tools Closed) ===\n"
                "Tools are now closed. Do NOT emit any tool tags or function calls. "
                "Write your complete, thorough Markdown analysis directly using the context gathered so far."
            )

        if self.active_skill is not None:
            parts.append(f"\n{self.plugin_registry.build_active_skill_prompt_block(self.active_skill)}")
        else:
            catalog = self.plugin_registry.format_progressive_disclosure_catalog()
            if catalog:
                parts.append(f"\n=== Installed Plugins, Skills & Subagents ===\n{catalog}")

        if extra_lens and self.active_skill is None:
            parts.append(f"\n=== Assigned Brainstorming Lens ===\n{extra_lens}")
        return "\n".join(parts)

    def _activate_skill(self, skill: PluginSkill | None) -> None:
        self.active_skill = skill
        if skill is None:
            self.ws_tools.active_skill_dir = None
            self.ws_tools.active_plugin_root = None
        else:
            self.ws_tools.active_skill_dir = skill.skill_path.parent
            self.ws_tools.active_plugin_root = skill.plugin_root

    def _interactive_ask_question(self, question: str, options: list[str]) -> str:
        """Render an interactive single-select gate (used by EGM review/draft checkpoints)."""
        lines = [f"[bold]{question}[/bold]"]
        for idx, opt in enumerate(options, start=1):
            lines.append(f"  [cyan]\\[{idx}][/cyan] {opt}")
        if options:
            lines.append("  [dim]\\[Or type custom feedback / write-in text directly][/dim]")
        self.console.print(
            Panel("\n".join(lines), title="[bold yellow]Decision Gate[/bold yellow]", border_style="yellow")
        )
        try:
            ans = input("  Select [1.." + str(max(1, len(options))) + "] or write-in> ").strip()
        except EOFError:
            ans = "1" if options else ""
        if ans.isdigit() and 1 <= int(ans) <= len(options):
            zero_idx = int(ans) - 1
            picked = options[zero_idx]
            return f"User selected Option {zero_idx} ([{ans}]): {picked}"
        if not ans and options:
            return f"User selected Option 0 ([1]): {options[0]}"
        return f"User write-in response: {ans}"

    def _run_goldfish_subagent(
        self, sub_name: str, sub_role: str, sub_prompt: str, quiet: bool = False
    ) -> str:
        """Execute a stateless, fresh-context, strictly read-only Goldfish subagent (`history=[]`)."""
        persona = self.plugin_registry.resolve_persona(sub_name)
        canonical_name = persona.name if persona is not None else sub_name
        p_root = (
            persona.plugin_root
            if persona is not None
            else (self.active_skill.plugin_root if self.active_skill is not None else None)
        )

        persona_instructions = (
            persona.system_prompt
            if persona is not None
            else (
                f"You are `{sub_name}` ({sub_role}), a stateless, fresh-context Goldfish auditor. "
                "You have zero prior conversation history and strictly read-only access to the workspace."
            )
        )

        goldfish_tools = ProjectWorkspaceTools(
            self.store,
            session_id=f"{self.session_id}_goldfish_{canonical_name}",
            shell_policy="deny",
            extra_read_roots=self.plugin_registry.allowed_read_roots,
            active_plugin_root=p_root,
            read_only=True,
        )

        def _build_goldfish_sys(allow_tools: bool) -> str:
            blocks = [
                persona_instructions,
                f"\n=== Isolated Goldfish Environment ===\n"
                f"- Assigned Role: {sub_role}\n"
                f"- Workspace Root: `{self.store.workspace_root}`\n"
                + (f"- Plugin Root (`<plugin-root>`): `{p_root}`\n" if p_root else "")
                + "- Context Isolation: FRESH (0 parent chat messages, 0 Elephant memories).",
            ]
            if allow_tools:
                if self._uses_native_openai_tools():
                    blocks.append(f"\n{NATIVE_GOLDFISH_TOOL_INSTRUCTIONS}")
                else:
                    blocks.append(f"\n{GOLDFISH_READONLY_TOOL_INSTRUCTIONS}")
            else:
                blocks.append(
                    "\n=== Audit Synthesis Mode (Tools Closed) ===\n"
                    "Tools are closed. Output your complete, structured Markdown findings report now."
                )
            return "\n".join(blocks)

        sub_max_steps = max(4, min(10, self.max_tool_steps))
        last_err: Exception | None = None

        # EGM contract: retry a failed reviewer once before reporting `Status: not run`
        for attempt in range(2):
            try:
                messages: list[dict[str, Any]] = [
                    {"role": "system", "content": _build_goldfish_sys(allow_tools=True)},
                    {"role": "user", "content": sub_prompt},
                ]
                seen_reads: set[str] = set()
                for sub_step in range(sub_max_steps):
                    out = self.policy.generate_turn(
                        messages=messages,
                        temperature=0.3,
                        max_tokens=self.max_tokens_per_turn,
                        enable_thinking=self.enable_thinking,
                        tools=OPENAI_GOLDFISH_READONLY_TOOLS,
                    )
                    parsed_calls = (
                        parse_structured_tool_calls(out.tool_calls)
                        if out.tool_calls
                        else parse_brainstorm_turns(out.text)
                    )
                    if len(parsed_calls) == 1 and parsed_calls[0].kind == "reply":
                        report_md = parsed_calls[0].content.strip()
                        if not report_md:
                            raise RuntimeError("Empty subagent reply")
                        return (
                            f"=== Goldfish Subagent Report: `{canonical_name}` "
                            f"(Role: {sub_role} | Status: completed | Fresh Isolated Context) ===\n"
                            f"{report_md}"
                        )

                    obs_parts: list[str] = []
                    ran_any = False
                    non_rep_sub = [c for c in parsed_calls if c.kind != "reply"]
                    for call in non_rep_sub:
                        lbl = format_tool_label(call)
                        rk = read_cache_key(call)
                        if rk is not None and rk in seen_reads:
                            obs_parts.append(
                                f"[Duplicate `{call.kind}` ({lbl}) skipped — already read above.]"
                            )
                            continue
                        ran_any = True
                        if not quiet:
                            self.console.print(
                                f"    [dim]🐟 \\[{canonical_name}:{call.kind}] {lbl}[/dim]"
                            )
                        res = goldfish_tools.execute(call)
                        if rk is not None:
                            seen_reads.add(rk)
                        obs_parts.append(f"[Tool Output `{call.kind}` ({lbl})]:\n{res}")

                    if not ran_any:
                        break
                    self._append_tool_turn_messages(messages, out, obs_parts, sub_step)

                # Step cap reached -> force final report synthesis
                messages[0] = {"role": "system", "content": _build_goldfish_sys(allow_tools=False)}
                messages.append(
                    {
                        "role": "user",
                        "content": "Read step limit reached. Output your complete Markdown audit report now (zero tool tags).",
                    }
                )
                final_sub = self.policy.generate_turn(
                    messages=messages,
                    temperature=0.2,
                    max_tokens=self.max_tokens_per_turn,
                    enable_thinking=self.enable_thinking,
                )
                report_md = strip_tool_tags(final_sub.text).strip()
                if not report_md:
                    raise RuntimeError("Subagent produced no report text after tool synthesis")
                return (
                    f"=== Goldfish Subagent Report: `{canonical_name}` "
                    f"(Role: {sub_role} | Status: completed | Fresh Isolated Context) ===\n"
                    f"{report_md}"
                )
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt == 0 and not quiet:
                    self.console.print(
                        f"    [yellow]🐟 Subagent `{canonical_name}` failed ({exc}); retrying once...[/yellow]"
                    )

        return (
            f"=== Goldfish Subagent Report: `{canonical_name}` "
            f"(Role: {sub_role} | Status: not run) ===\n"
            f"Reviewer failed after 1 retry: {type(last_err).__name__}: {last_err}"
        )

    def run_latent_collaboration(
        self,
        query: str,
        mode: str = "sequential",
        latent_steps: int | None = None,
        context: str = "",
        max_new_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> Any:
        """Execute LatentMAS multi-agent continuous hidden-state + KV-cache collaboration via `:9101` or local PyTorch."""
        from hase.latent_mas import LatentMASCollaborator, RemoteLatentMASClient

        steps_val = max(1, int(latent_steps if latent_steps is not None else self.default_latent_steps))
        use_thinking = self.enable_thinking if enable_thinking is None else bool(enable_thinking)
        tok_budget = int(
            max_new_tokens
            if max_new_tokens is not None
            else (4096 if use_thinking else 2048)
        )
        temp_val = 0.6 if use_thinking else 0.4
        if self.lora_worker_url:
            worker_key = str(
                self.lora_worker_key
                or getattr(self.policy, "api_key", None)
                or os.environ.get("STRATA_API_KEY")
                or _load_dotenv_fallbacks().get("STRATA_API_KEY")
                or "EMPTY"
            )
            client = RemoteLatentMASClient(
                worker_url=self.lora_worker_url,
                api_key=worker_key,
                timeout=600.0,
            )
            return client.collaborate(
                query=query,
                mode=mode,
                latent_steps=steps_val,
                max_new_tokens=tok_budget,
                temperature=temp_val,
                model_name_or_path=self.latent_model,
                context=context,
                enable_thinking=use_thinking,
            )
        if self.latent_model:
            if (
                self._local_latent_collaborator is None
                or self._local_latent_collaborator.model_name_or_path != self.latent_model
            ):
                self._local_latent_collaborator = LatentMASCollaborator(
                    model_name_or_path=self.latent_model
                )
            return self._local_latent_collaborator.collaborate(
                query=query,
                mode=mode,
                latent_steps=steps_val,
                max_new_tokens=tok_budget,
                temperature=temp_val,
                context=context,
                enable_thinking=use_thinking,
            )
        raise RuntimeError(
            "LatentMAS requires either `--lora-worker-url http://<gb10-ip>:9101` (with `hase-lora-worker "
            "--latent-model <hf_model>`) or a local `--latent-model <hf_model>` (or `HASE_LATENT_MODEL` in `.env`)."
        )

    def _run_latent_tool_bridge(
        self, query: str, mode: str, latent_steps: int, context: str
    ) -> str:
        """Workspace tool bridge for `<latent_collaborate>` / `latent_collaborate(...)`."""
        from hase.latent_mas import split_thinking_and_answer

        try:
            res = self.run_latent_collaboration(
                query=query,
                mode=mode,
                latent_steps=latent_steps,
                context=context,
                enable_thinking=False,
            )
        except Exception as exc:  # noqa: BLE001
            return f"LatentMASError: {type(exc).__name__}: {exc}"
        clean_final, _, _ = split_thinking_and_answer(res.final_text)
        body_text = clean_final or res.final_text
        chain = " -> ".join(res.agent_names) if res.mode == "sequential" else (
            "[" + " + ".join(res.agent_names[:-1]) + f"] -> {res.agent_names[-1]}"
        )
        return (
            f"=== LatentMAS Continuous Collaboration (`{res.model}` | mode=`{res.mode}`: {chain} | "
            f"{res.total_latent_steps} latent thought steps | ~{res.estimated_text_tokens_saved} text tokens saved | "
            f"{res.elapsed_sec:.2f}s) ===\n"
            f"{body_text}"
        )

    def _detect_hallucinated_execution_claim(
        self, reply_text: str, executed_actions: list[str]
    ) -> str | None:
        """Detect when an LLM narrates having written files, run tests/commands, or run Goldfish subagents without calling tools."""
        if not reply_text.strip():
            return None

        # 1. Claimed Goldfish subagents ran & completed when `invoke_subagent` was never called
        if "invoke_subagent" not in executed_actions and re.search(
            r"\b(?:all\s+\w+\s+goldfish\s+reviews?\s+are\s+complete|goldfish\s+reviews?\s+are\s+complete|"
            r"dispatched?\s+all\s+relevant\s+lenses\b.*\bcomplete)\b",
            reply_text,
            flags=re.IGNORECASE | re.DOTALL,
        ):
            return (
                "You claimed that Goldfish subagent reviews were executed and completed, but ZERO "
                "`invoke_subagent` tool calls were executed in this turn. Do NOT roleplay or fabricate "
                "Goldfish review results — invoke `invoke_subagent` now."
            )

        # 2. Claimed test suite / shell command execution results (`All 34 tests pass in 0.19s`, `11 tests ✅`) without `bash`
        if "bash" not in executed_actions and re.search(
            r"(?:\b(?:all\s+)?\d+\s+tests?\s+pass(?:ed|ing)?\b|\b\d+\s+tests?\s*[✅✓]|"
            r"\bpass(?:ed)?\s+in\s+\d+\.\d+\s*s\b|\b=+\s*\d+\s+passed\b|"
            r"\bcomplete\s+and\s+verified\b.*\b\d+\s+tests?\b)",
            reply_text,
            flags=re.IGNORECASE | re.DOTALL,
        ):
            return (
                "You reported test execution results / timings (e.g. 'tests pass'), but ZERO `bash` "
                "(or `write_file`) tool calls were executed in this turn! Do NOT fabricate test runs — "
                "write the files with `write_file` and execute `pytest` via `bash` for real."
            )

        # 3. Self-interrupted action narration ("Let me fix/write/create that now...") with ZERO tool calls at all
        non_reply_acts = [a for a in executed_actions if a and a != "reply"]
        if not non_reply_acts and re.search(
            r"\blet\s+me\s+(?:fix|create|write|update|implement|build|run|do)\s+"
            r"(?:that|them|it|this|the\s+\w+(?:\s+\w+)?)\s+now\b",
            reply_text,
            flags=re.IGNORECASE,
        ):
            return (
                "You wrote 'Let me fix/create/write that now' and then immediately narrated completion "
                "in the same message without invoking ANY tool! Stop narrating and invoke `write_file`, "
                "`edit_file`, or `bash` right now."
            )

        # 4. Claimed a file/directory was written, created, or confirmed on disk when NO mutating tool ran
        ran_mutating = any(
            a in {"write_file", "edit_file", "write_note", "bash"} for a in executed_actions
        )
        if not ran_mutating:
            strong_write_claim = re.search(
                r"(?:\b(?:has\s+been\s+written\s+to(?:\s+disk)?|is\s+now\s+on\s+disk|confirmed\s+on\s+disk|"
                r"file\s+now\s+exists\s+on\s+disk|directory\s+has\s+been\s+created|files?\s+created|"
                r"saved\s+in\s+the\s+working\s+directory|"
                r"(?:written|saved)\s+to\s+`[^`\n]+\.(?:md|py|sh|json|yaml|yml|toml|txt)`)|"
                r"[✅✓]\s*created\b)",
                reply_text,
                flags=re.IGNORECASE,
            )
            if strong_write_claim:
                return (
                    "You claimed in prose that a file or directory was written/created/confirmed on disk, "
                    "but ZERO `write_file` or `edit_file` tool calls were executed in this turn! "
                    "Do NOT narrate or pretend to write files — call the `write_file` tool now with "
                    "the full `path` and `content`."
                )

            # Check backticked OR code-block relative workspace paths (`tests/test_*.py`, `src/*.py`, `docs/*.md`, etc.)
            # claimed to exist / pass / be created when the file does NOT actually exist on disk!
            has_completion_tone = bool(
                re.search(
                    r"(?:\b(?:is\s+at|full\s+path\s+is|saved\s+at|located\s+at|updated\s+brief\s+is\s+at|"
                    r"drafted\s+.*\s+in|complete\s+and\s+verified|phase\s+\d+.*is\s+done|created|implemented)\b|[✅✓])",
                    reply_text,
                    flags=re.IGNORECASE,
                )
            )
            if has_completion_tone:
                path_candidates: list[tuple[str, str]] = []
                for m_bt in re.finditer(
                    r"`([^`\n]+\.(?:md|py|sh|json|yaml|yml|toml|txt))`", reply_text
                ):
                    line_start = reply_text.rfind("\n", 0, m_bt.start()) + 1
                    line_end = reply_text.find("\n", m_bt.end())
                    line_txt = reply_text[line_start : (len(reply_text) if line_end == -1 else line_end)]
                    path_candidates.append((m_bt.group(1).strip(), line_txt))
                for m_rel in re.finditer(
                    r"(?<![a-zA-Z0-9_/-])((?:src|tests|docs|config|scripts|notes)/[a-zA-Z0-9_./-]+\.(?:py|md|sh|json|yaml|yml|toml|txt))\b",
                    reply_text,
                ):
                    line_start = reply_text.rfind("\n", 0, m_rel.start()) + 1
                    line_end = reply_text.find("\n", m_rel.end())
                    line_txt = reply_text[line_start : (len(reply_text) if line_end == -1 else line_end)]
                    path_candidates.append((m_rel.group(1).strip(), line_txt))

                for cand_str, line_txt in path_candidates:
                    if any(tok in cand_str for tok in ("<", ">", "*", "...", " ")):
                        continue
                    # Ignore lines explicitly discussing missing/remaining/unwritten files
                    if re.search(
                        r"\b(?:missing|not\s+found|doesn't\s+exist|does\s+not\s+exist|no\s+|never\s+|remaining|todo|next\s+step)\b",
                        line_txt,
                        flags=re.IGNORECASE,
                    ):
                        continue
                    resolved = self.ws_tools._resolve_safe(cand_str)
                    if resolved is not None and not resolved.exists():
                        return (
                            f"You referenced `{cand_str}` as created/verified, but `{resolved}` does NOT exist on disk "
                            f"and `write_file` was never called! Invoke `write_file` now to actually create `{cand_str}`."
                        )

        return None

    def _run_agent_trajectory(
        self,
        user_query: str,
        history: list[dict[str, Any]],
        temperature: float = 0.65,
        extra_lens: str = "",
        quiet_tools: bool = False,
    ) -> tuple[str, list[str], list[dict[str, Any]]]:
        """Execute up to `max_tool_steps` workspace/note tool rounds and return `(reply_md, actions, logged_steps)`."""
        sys_prompt = self._build_system_prompt(user_query, extra_lens=extra_lens, allow_tools=True)
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        messages.extend(self._slice_recent_history(history, max_user_turns=6))
        messages.append({"role": "user", "content": user_query})

        actions: list[str] = []
        logged_steps: list[dict[str, Any]] = []
        seen_reads: set[str] = set()
        consecutive_all_duplicate_rounds = 0
        consecutive_truncated_rounds = 0
        hallucination_Corrections = 0
        step_idx = 0
        step_budget = self.max_tool_steps
        max_total_steps = max(self.max_tool_steps * 4, 96)
        granted_active_edit_grace = False

        while step_idx < step_budget:
            self._compact_turn_messages_in_place(messages)
            prompt_snapshot = [dict(m) for m in messages]
            if not quiet_tools and self.console.is_terminal:
                with self.console.status(
                    f"[cyan]Thinking (step {step_idx + 1}/{step_budget})...[/cyan]",
                    spinner="dots",
                ):
                    out = self.policy.generate_turn(
                        messages=messages,
                        temperature=temperature,
                        max_tokens=self.max_tokens_per_turn,
                        enable_thinking=self.enable_thinking,
                        tools=OPENAI_ELEPHANT_TOOLS,
                    )
            else:
                out = self.policy.generate_turn(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=self.max_tokens_per_turn,
                    enable_thinking=self.enable_thinking,
                    tools=OPENAI_ELEPHANT_TOOLS,
                )
            logged_steps.append(
                {"prompt_messages": prompt_snapshot, "assistant_text": out.text}
            )

            # Guard against truncated tool calls (`finish_reason == "length"` mid-JSON -> 0-char phantom writes!)
            if out.finish_reason == "length" and out.tool_calls:
                consecutive_truncated_rounds += 1
                if not quiet_tools:
                    self.console.print(
                        "  [yellow]⚠ Generation hit output token limit mid-tool-call — skipping truncated write & asking model to split...[/yellow]"
                    )
                trunc_obs = [
                    (
                        "Error: Tool call hit the output token limit (`finish_reason='length'`) and was "
                        "cut off before completing its JSON arguments, so it was NOT executed. "
                        "Emit ONE file write per step, or split very large files into an initial "
                        "`write_file(..., mode='overwrite')` followed by `write_file(..., mode='append')`."
                    )
                    for _ in out.tool_calls
                ]
                self._append_tool_turn_messages(messages, out, trunc_obs, step_idx)
                step_idx += 1
                if consecutive_truncated_rounds >= 2:
                    break
                continue
            consecutive_truncated_rounds = 0

            parsed_list = (
                parse_structured_tool_calls(out.tool_calls)
                if out.tool_calls
                else parse_brainstorm_turns(out.text)
            )

            if len(parsed_list) == 1 and parsed_list[0].kind == "reply":
                clean_reply = strip_tool_tags(parsed_list[0].content)
                violation = (
                    self._detect_hallucinated_execution_claim(clean_reply, actions)
                    if hallucination_Corrections < 2 and step_idx + 1 < step_budget
                    else None
                )
                if violation is not None:
                    hallucination_Corrections += 1
                    if not quiet_tools:
                        self.console.print(
                            "  [yellow]⚠ Intercepted unexecuted file-write/subagent claim — forcing real tool call...[/yellow]"
                        )
                    messages.append({"role": "assistant", "content": clean_reply})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"[System Reality-Check Error]: {violation}",
                        }
                    )
                    step_idx += 1
                    continue

                actions.append("reply")
                return clean_reply, actions, logged_steps

            tool_outputs: list[str] = []
            executed_fresh_call = False
            saw_interactive_gate = False
            non_reply_calls = [p for p in parsed_list if p.kind != "reply"]
            subagent_indices = [
                idx for idx, p in enumerate(non_reply_calls) if p.kind == "invoke_subagent"
            ]

            # Pre-execute parallel Goldfish subagents concurrently when >1 are requested in the same turn!
            precomputed_subagents: dict[int, str] = {}
            if len(subagent_indices) > 1:
                if not quiet_tools:
                    names_str = ", ".join(
                        non_reply_calls[i].args.get("name", "research") for i in subagent_indices
                    )
                    self.console.print(
                        f"  [cyan]🐟 Spawning {len(subagent_indices)} parallel fresh-context Goldfish subagents ({names_str})...[/cyan]"
                    )
                max_w = min(4, len(subagent_indices))
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
                    fut_map = {
                        pool.submit(
                            self._run_goldfish_subagent,
                            non_reply_calls[i].args.get("name", "research"),
                            non_reply_calls[i].args.get("role", ""),
                            non_reply_calls[i].content,
                            quiet_tools,
                        ): i
                        for i in subagent_indices
                    }
                    for fut in concurrent.futures.as_completed(fut_map):
                        idx_done = fut_map[fut]
                        precomputed_subagents[idx_done] = fut.result()

            printed_pre_gate_prose = False
            for idx_call, parsed in enumerate(non_reply_calls):
                label = format_tool_label(parsed)
                r_key = read_cache_key(parsed)
                if r_key is not None and r_key in seen_reads:
                    tool_outputs.append(
                        f"[Duplicate `{parsed.kind}` ({label}) skipped — identical read already executed above in this turn. "
                        f"Use a different tool/command or write your final response.]"
                    )
                    continue

                # Honour EGM "No Empty Chat Bubbles": display visible prose before an interactive question gate
                if parsed.kind == "ask_question" and not quiet_tools and not printed_pre_gate_prose:
                    pre_prose = (
                        out.raw_content.strip()
                        if (out.tool_calls and out.raw_content)
                        else strip_tool_tags(out.text)
                    )
                    if pre_prose:
                        self.console.print(
                            Panel(
                                Markdown(pre_prose),
                                title="[bold cyan]HASE Elephant[/bold cyan]",
                                border_style="cyan",
                            )
                        )
                    printed_pre_gate_prose = True

                executed_fresh_call = True
                actions.append(parsed.kind)
                if idx_call in precomputed_subagents:
                    obs = precomputed_subagents[idx_call]
                else:
                    if not quiet_tools:
                        icon = (
                            "🐟"
                            if parsed.kind == "invoke_subagent"
                            else ("🧬" if parsed.kind == "latent_collaborate" else "↳")
                        )
                        self.console.print(f"  [dim]{icon} \\[{parsed.kind}] {label}[/dim]")
                    obs = self.ws_tools.execute(parsed, query_context=user_query)

                if parsed.kind == "ask_question":
                    saw_interactive_gate = True
                if parsed.is_mutating or parsed.kind == "ask_question":
                    seen_reads.clear()
                elif r_key is not None:
                    seen_reads.add(r_key)
                tool_outputs.append(f"[Tool Output `{parsed.kind}` ({label})]:\n{obs}")

            if not executed_fresh_call:
                consecutive_all_duplicate_rounds += 1
                if consecutive_all_duplicate_rounds >= 2:
                    break
            else:
                consecutive_all_duplicate_rounds = 0

            self._append_tool_turn_messages(messages, out, tool_outputs, step_idx)
            step_idx += 1
            if saw_interactive_gate:
                # Each interactive user checkpoint refreshes step budget for multi-stage EGM reviews/drafts
                step_budget = min(max_total_steps, max(step_budget, step_idx + self.max_tool_steps))
            elif (
                step_idx == step_budget
                and not granted_active_edit_grace
                and any(a in {"edit_file", "write_file", "bash"} for a in actions[-4:])
            ):
                # Agent is actively debugging/editing code at the step ceiling: grant +6 grace steps to finish applying fixes!
                granted_active_edit_grace = True
                step_budget = min(max_total_steps, step_budget + 6)
                if not quiet_tools:
                    self.console.print(
                        f"  [dim]↳ Active edit/test cycle in progress — extending tool budget to {step_budget} steps to finish fix...[/dim]"
                    )

        # Tool budget exhausted: switch system prompt to tool-free synthesis mode so raw tool tags are never returned!
        synth_messages = list(messages)
        synth_messages[0] = {
            "role": "system",
            "content": self._build_system_prompt(
                user_query, extra_lens=extra_lens, allow_tools=False
            ),
        }
        synth_messages.append(
            {
                "role": "user",
                "content": (
                    "Tool step limit reached — tools are now disabled. "
                    "Do NOT output any `<ws_...>` or `<tool_call>` tags. "
                    "Provide your complete, detailed Markdown analysis now based on everything read above."
                ),
            }
        )
        prompt_snapshot = [dict(m) for m in synth_messages]
        final_out = self.policy.generate_turn(
            messages=synth_messages,
            temperature=temperature,
            max_tokens=self.max_tokens_per_turn,
            enable_thinking=self.enable_thinking,
        )
        logged_steps.append(
            {"prompt_messages": prompt_snapshot, "assistant_text": final_out.text}
        )
        cleaned_prose = strip_tool_tags(final_out.text)

        # If model still emitted ONLY a tool tag with zero prose, execute any unseen call once and force prose
        if not cleaned_prose:
            stray_calls = parse_brainstorm_turns(final_out.text)
            extra_obs = []
            for sc in stray_calls:
                if sc.kind == "reply":
                    continue
                rk = read_cache_key(sc)
                if rk is not None and rk in seen_reads:
                    continue
                lbl = format_tool_label(sc)
                if not quiet_tools:
                    self.console.print(f"  [dim]↳ \\[{sc.kind}] {lbl}[/dim]")
                extra_obs.append(self.ws_tools.execute(sc, query_context=user_query))
            synth_messages.append({"role": "assistant", "content": final_out.text})
            synth_messages.append(
                {
                    "role": "user",
                    "content": (("\n\n".join(extra_obs) + "\n\n") if extra_obs else "")
                    + "Now write ONLY plain Markdown prose answering the user (zero XML tool tags).",
                }
            )
            retry_out = self.policy.generate_turn(
                messages=synth_messages,
                temperature=temperature,
                max_tokens=self.max_tokens_per_turn,
                enable_thinking=self.enable_thinking,
            )
            cleaned_prose = strip_tool_tags(retry_out.text) or "(Completed workspace actions; see tool outputs above.)"

        actions.append("reply")
        return cleaned_prose, actions, logged_steps

    # ------------------------------------------------------------------
    # Conversational Turn & Multi-Angle `/fanout`
    # ------------------------------------------------------------------
    def _announce_feedback_signal(self, sig: FeedbackSignal) -> None:
        if sig.polarity == "neutral":
            return
        self.session_new_feedback_events += 1
        if sig.polarity == "negative":
            msg = f"[yellow]↺ Learned from critique:[/yellow] {sig.lesson}"
            if sig.mismatch_logged:
                msg += f" [magenta](logged critic mismatch {sig.mismatch_id} for `/evolve`)[/magenta]"
            self.console.print(msg)
        elif sig.polarity == "positive":
            msg = "[green]✓ Marked prior angle as strong (E_real = 1.0)[/green]"
            if sig.mismatch_logged:
                msg += f" [magenta](logged underrated mismatch {sig.mismatch_id})[/magenta]"
            self.console.print(msg)

    def handle_user_turn(self, user_input: str) -> str:
        """Process one normal conversational turn with live neural lens routing & trajectory logging."""
        prior_ep = self.last_episode
        mems_before = len(self.store.list_memories())

        sig = self.feedback.inspect_incoming_message(
            user_message=user_input,
            prior_episode=prior_ep,
            policy=self.policy,
        )
        self._announce_feedback_signal(sig)

        # Refresh neural policy head if updated on disk
        self.neural_head._load_if_exists()
        chosen_lens_name = ""
        extra_lens_str = ""
        if self.neural_head.is_trained and not self.policy.freeze_policy:
            chosen_lens_name, lens_desc, _ = self.neural_head.select_best_lens(
                user_input, FANOUT_LENSES
            )
            extra_lens_str = f"{chosen_lens_name}: {lens_desc}"

        reply_md, actions, steps = self._run_agent_trajectory(
            user_query=user_input,
            history=self.chat_history,
            temperature=0.65,
            extra_lens=extra_lens_str,
        )

        # Deterministic guard: if user explicitly asked to "remember ..." and the LLM replied
        # in prose ("Done — saved!") without calling `<remember>`, persist it automatically!
        if is_explicit_remember_request(user_input) and len(self.store.list_memories()) == mems_before:
            extracted = distill_explicit_memory(
                user_message=user_input,
                assistant_reply=reply_md,
                prior_episode=prior_ep,
                policy=self.policy,
            )
            self.store.add_memory(
                MemoryEntry(
                    id=f"mem_{int(time.time() * 1000)}",
                    kind="insight",
                    content=extracted,
                    query_context=(prior_ep.query if prior_ep else user_input)[:200],
                    session_id=self.session_id,
                )
            )
            self.console.print(f"  [green]✓ Auto-saved to `.hase/memories.jsonl`:[/green] {extracted}")

        proxy_score, reasons, _ = self.store.run_critic(
            user_input, reply_md, action_trace=actions
        )
        v_phi = self.neural_head.score_candidate(user_input, reply_md, chosen_lens_name)
        ep_id = f"ep_{int(time.time() * 1000)}"

        ep = EpisodeRecord(
            episode_id=ep_id,
            session_id=self.session_id,
            query=user_input,
            response=reply_md,
            action_trace=actions,
            proxy_score=proxy_score,
            lens=chosen_lens_name,
            group_id=ep_id,
        )
        self.store.add_episode(ep)
        self.store.add_trajectory(
            LoggedTrajectory(
                episode_id=ep_id,
                group_id=ep_id,
                session_id=self.session_id,
                query=user_input,
                lens=chosen_lens_name,
                steps=steps,
                final_response=reply_md,
                proxy_score=proxy_score,
            )
        )
        self.last_episode = ep

        self._append_turn_to_chat_history(
            query=user_input,
            reply_md=reply_md,
            action_trace=actions,
            turn_id=ep_id,
        )

        nh_tag = f" | Policy V_φ: {v_phi:.2f}" if self.neural_head.is_trained else ""
        subtitle = f"[dim]Critic E_loc: {proxy_score:.2f}{nh_tag}[/dim]"
        self.console.print(
            Panel(
                Markdown(reply_md),
                title="[bold cyan]HASE Brainstorm[/bold cyan]",
                subtitle=subtitle,
                border_style="cyan",
            )
        )
        if reasons:
            self._print_full_critic_reasons(proxy_score, v_phi if self.neural_head.is_trained else None, reasons)
        return reply_md

    def _print_full_critic_reasons(
        self, proxy_score: float, v_phi: float | None, reasons: list[str]
    ) -> None:
        """Render all local critic notes word-wrapped across full terminal width without border truncation."""
        clean_items = [str(r).strip() for r in reasons if str(r).strip()]
        if not clean_items:
            return
        header = f"Critic E_loc={proxy_score:.2f}" + (
            f" | Policy V_φ={v_phi:.2f}" if v_phi is not None else ""
        )
        if len(clean_items) == 1:
            self.console.print(f"  [dim]🔎 {header}: {escape(clean_items[0])}[/dim]", soft_wrap=False)
        else:
            self.console.print(f"  [dim]🔎 {header}:[/dim]")
            for item in clean_items:
                self.console.print(f"    [dim]• {escape(item)}[/dim]", soft_wrap=False)

    def handle_fanout(self, arg_text: str) -> list[dict[str, Any]]:
        """Roll out `G` distinct brainstorming angles, score with `critic.py` + `PolicyValueNet`, and rank."""
        m = re.match(r"^(\d+)\s+(.+)$", arg_text.strip(), flags=re.DOTALL)
        if m:
            g_count = max(2, min(4, int(m.group(1))))
            prompt = m.group(2).strip()
        else:
            g_count = self.default_fanout
            prompt = arg_text.strip()

        if not prompt:
            self.console.print("[red]Usage: `/fanout [2..4] <brainstorming question>`[/red]")
            return []

        self.neural_head._load_if_exists()
        use_nh = self.neural_head.is_trained and not self.policy.freeze_policy
        group_id = f"grp_{int(time.time() * 1000)}"

        self.console.print(
            f"[cyan]Rolling out {g_count} distinct brainstorming trajectories "
            f"({'Critic E_loc + Neural Policy V_φ' if use_nh else 'Critic E_loc'})...[/cyan]"
        )
        candidates: list[dict[str, Any]] = []
        for idx in range(g_count):
            lens_name, lens_desc = FANOUT_LENSES[idx % len(FANOUT_LENSES)]
            temp = 0.55 + 0.15 * idx
            if self.console.is_terminal:
                with self.console.status(
                    f"[magenta]Generating Option {idx + 1}/{g_count} ({lens_name})...[/magenta]",
                    spinner="dots",
                ):
                    resp_md, acts, steps = self._run_agent_trajectory(
                        user_query=prompt,
                        history=self.chat_history,
                        temperature=temp,
                        extra_lens=f"{lens_name}: {lens_desc}",
                        quiet_tools=True,
                    )
            else:
                resp_md, acts, steps = self._run_agent_trajectory(
                    user_query=prompt,
                    history=self.chat_history,
                    temperature=temp,
                    extra_lens=f"{lens_name}: {lens_desc}",
                    quiet_tools=True,
                )
            score, reasons, _ = self.store.run_critic(prompt, resp_md, action_trace=acts)
            v_phi = self.neural_head.score_candidate(prompt, resp_md, lens_name)
            rank_score = (0.65 * score + 0.35 * v_phi) if use_nh else score
            ep_id = f"{group_id}_{idx}"

            self.store.add_trajectory(
                LoggedTrajectory(
                    episode_id=ep_id,
                    group_id=group_id,
                    session_id=self.session_id,
                    query=prompt,
                    lens=lens_name,
                    steps=steps,
                    final_response=resp_md,
                    proxy_score=score,
                )
            )

            candidates.append(
                {
                    "episode_id": ep_id,
                    "group_id": group_id,
                    "lens": lens_name,
                    "response": resp_md,
                    "actions": acts,
                    "proxy_score": score,
                    "neural_value": v_phi,
                    "rank_score": rank_score,
                    "reasons": reasons,
                }
            )

        candidates.sort(key=lambda c: c["rank_score"], reverse=True)
        self.pending_fanout = {"query": prompt, "candidates": candidates}

        for disp_idx, cand in enumerate(candidates, start=1):
            nh_part = f" | Policy V_φ: {cand['neural_value']:.2f}" if use_nh else ""
            sub = (
                f"[dim]Critic E_loc: {cand['proxy_score']:.2f}{nh_part} "
                f"| Actions: {'->'.join(cand['actions'])}[/dim]"
            )
            self.console.print(
                Panel(
                    Markdown(cand["response"]),
                    title=f"[bold magenta]Option {disp_idx}: {cand['lens']}[/bold magenta]",
                    subtitle=sub,
                    border_style="magenta",
                )
            )
            if cand.get("reasons"):
                self._print_full_critic_reasons(
                    cand["proxy_score"],
                    cand["neural_value"] if use_nh else None,
                    cand["reasons"],
                )
        self.console.print(
            f"[bold]Use `/pick <1..{len(candidates)}> [why you prefer it]` to adopt an angle "
            f"(and train HASE if you disagree with the top rank!).[/bold]"
        )
        return candidates

    def handle_latent(self, arg_text: str) -> Any:
        """Parse `/latent [seq|hier] [--steps N] [--max-tokens N] [--think|--no-think] <prompt>` and run LatentMAS."""
        from hase.latent_mas import split_thinking_and_answer

        tokens = arg_text.strip().split()
        mode = "sequential"
        steps = self.default_latent_steps
        max_new_tokens: int | None = None
        think_override: bool | None = None

        idx = 0
        while idx < len(tokens):
            tok_low = tokens[idx].lower()
            if idx == 0 and tok_low in {"seq", "sequential", "hier", "hierarchical"}:
                mode = "hierarchical" if tok_low.startswith("hier") else "sequential"
                idx += 1
                continue
            if tok_low in {"--steps", "-m"} and idx + 1 < len(tokens) and tokens[idx + 1].isdigit():
                steps = max(1, min(256, int(tokens[idx + 1])))
                idx += 2
                continue
            if tok_low.startswith("--steps=") and tok_low.split("=", 1)[1].isdigit():
                steps = max(1, min(256, int(tok_low.split("=", 1)[1])))
                idx += 1
                continue
            if tok_low in {"--max-tokens", "--tokens"} and idx + 1 < len(tokens) and tokens[idx + 1].isdigit():
                max_new_tokens = max(64, min(16384, int(tokens[idx + 1])))
                idx += 2
                continue
            if tok_low.startswith("--max-tokens=") and tok_low.split("=", 1)[1].isdigit():
                max_new_tokens = max(64, min(16384, int(tok_low.split("=", 1)[1])))
                idx += 1
                continue
            if tok_low in {"--think", "--thinking"}:
                think_override = True
                idx += 1
                continue
            if tok_low in {"--no-think", "--no-thinking"}:
                think_override = False
                idx += 1
                continue
            break

        prompt = " ".join(tokens[idx:]).strip()
        if not prompt:
            self.console.print(
                "[red]Usage: `/latent [seq|hier] [--steps N] [--max-tokens N] [--think|--no-think] <question or design problem>`[/red]"
            )
            return None

        # Provide recent conversation summary as optional context when available
        recent_ctx = ""
        if self.last_episode is not None:
            recent_ctx = (
                f"Prior user turn: {self.last_episode.query[:400]}\n"
                f"Prior assistant summary: {self.last_episode.response[:800]}"
            )

        target_desc = (
            f"worker `{self.lora_worker_url}`"
            if self.lora_worker_url
            else f"local PyTorch `{self.latent_model or 'unconfigured'}`"
        )
        self.console.print(
            f"[cyan]🧬 Running LatentMAS `{mode}` collaboration ({steps} continuous latent steps/agent on {target_desc})...[/cyan]"
        )
        try:
            if self.console.is_terminal:
                with self.console.status(
                    f"[magenta]Stepping continuous hidden states & KV-cache ({mode})...[/magenta]",
                    spinner="dots",
                ):
                    res = self.run_latent_collaboration(
                        query=prompt,
                        mode=mode,
                        latent_steps=steps,
                        context=recent_ctx,
                        max_new_tokens=max_new_tokens,
                        enable_thinking=think_override,
                    )
            else:
                res = self.run_latent_collaboration(
                    query=prompt,
                    mode=mode,
                    latent_steps=steps,
                    context=recent_ctx,
                    max_new_tokens=max_new_tokens,
                    enable_thinking=think_override,
                )
        except Exception as exc:  # noqa: BLE001
            self.console.print(f"[red]LatentMAS error: {exc}[/red]")
            return None

        # Client-side safeguard: cleanly separate any `<think>...</think>` if talking to an older worker
        parsed_final, parsed_think, unclosed_think = split_thinking_and_answer(res.final_text)
        if unclosed_think and not parsed_final:
            self.console.print(
                "[yellow]⚠ LatentMAS worker returned an unclosed `<think>` trace without a final answer. "
                "Update & restart `hase-lora-worker` on the GPU server (`git pull` + restart) so `enable_thinking=False` "
                "and KV thinking-budget closing are active.[/yellow]"
            )
            reply_md = parsed_think or res.final_text.strip() or "(Empty Judger output)"
        else:
            reply_md = parsed_final or res.final_text.strip() or "(Empty Judger output)"
        thinking_trace = (getattr(res, "thinking_text", "") or parsed_think).strip()
        effective_think = self.enable_thinking if think_override is None else think_override
        if thinking_trace and effective_think and not unclosed_think:
            self.console.print(
                f"[dim]💭 Judger thinking trace ({len(thinking_trace)} chars) collapsed; final synthesis below.[/dim]"
            )
        actions = ["latent_collaborate", "reply"]
        proxy_score, reasons, _ = self.store.run_critic(prompt, reply_md, action_trace=actions)
        lens_label = f"LatentMAS-{res.mode}"
        self.neural_head._load_if_exists()
        v_phi = self.neural_head.score_candidate(prompt, reply_md, lens_label)
        ep_id = f"ep_{int(time.time() * 1000)}"

        ep = EpisodeRecord(
            episode_id=ep_id,
            session_id=self.session_id,
            query=prompt,
            response=reply_md,
            action_trace=actions,
            proxy_score=proxy_score,
            lens=lens_label,
            group_id=ep_id,
        )
        self.store.add_episode(ep)
        self.store.add_trajectory(
            LoggedTrajectory(
                episode_id=ep_id,
                group_id=ep_id,
                session_id=self.session_id,
                query=prompt,
                lens=lens_label,
                steps=[
                    {
                        "prompt_messages": [{"role": "user", "content": prompt}],
                        "assistant_text": reply_md,
                    }
                ],
                final_response=reply_md,
                proxy_score=proxy_score,
            )
        )
        self.last_episode = ep
        self._append_turn_to_chat_history(
            query=prompt,
            reply_md=reply_md,
            action_trace=actions,
            turn_id=ep_id,
        )

        topo = (
            " → ".join(res.agent_names)
            if res.mode == "sequential"
            else ("[" + " + ".join(res.agent_names[:-1]) + f"] → {res.agent_names[-1]}")
        )
        nh_tag = f" | Policy V_φ: {v_phi:.2f}" if self.neural_head.is_trained else ""
        subtitle = (
            f"[dim]{res.total_latent_steps} latent steps (~{res.estimated_text_tokens_saved} tok saved, "
            f"{res.elapsed_sec:.2f}s) | Critic E_loc: {proxy_score:.2f}{nh_tag}[/dim]"
        )
        self.console.print(
            Panel(
                Markdown(reply_md),
                title=f"[bold magenta]🧬 LatentMAS ({res.mode}: {topo} • `{res.model}`)[/bold magenta]",
                subtitle=subtitle,
                border_style="magenta",
            )
        )
        if reasons:
            self._print_full_critic_reasons(
                proxy_score, v_phi if self.neural_head.is_trained else None, reasons
            )
        return res

    def _run_evolve_with_progress(self, lora_model: str | None = None) -> EvolutionReport:
        """Run `evolver.evolve()` with a live Rich progress bar, elapsed timer, and streaming logs."""
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}[/bold cyan]"),
            BarColumn(bar_width=28),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=self.console,
            transient=False,
        )
        prev_status_cb = (
            self.policy.on_status if isinstance(self.policy, StrataAPIBackend) else None
        )
        with progress:
            task_id = progress.add_task("[Stage 1/4] Initializing HASE Co-Evolution...", total=100.0)
            if isinstance(self.policy, StrataAPIBackend):
                self.policy.on_status = lambda m: progress.console.print(f"[yellow]{m}[/yellow]")

            def _on_prog(desc: str, pct: float) -> None:
                progress.update(task_id, description=desc, completed=min(100.0, max(0.0, pct)))

            def _on_log(msg: str) -> None:
                progress.console.print(f"  [dim]• {msg}[/dim]")

            try:
                rep = self.evolver.evolve(
                    train_lora_model=lora_model,
                    lora_reload_url=self.lora_reload_url,
                    on_progress=_on_prog,
                    on_log=_on_log,
                )
            finally:
                if isinstance(self.policy, StrataAPIBackend):
                    self.policy.on_status = prev_status_cb
        return rep
    # ------------------------------------------------------------------
    # Slash Command Dispatcher
    # ------------------------------------------------------------------
    def handle_command(self, raw_cmd: str) -> bool:
        parts = raw_cmd.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"/quit", "/exit"}:
            if self.auto_evolve_on_exit and self.session_new_feedback_events > 0:
                self.console.print("[cyan]Running session-end HASE self-evolution pass...[/cyan]")
                rep = self._run_evolve_with_progress()
                self._print_evolution_report(rep, logs_already_streamed=True)
            self.console.print("[dim]Session saved in `.hase/`. Goodbye![/dim]")
            return False

        if cmd == "/help":
            self._print_help()
            return True

        if cmd == "/plugins":
            self._print_plugins()
            return True

        if cmd == "/skill":
            sub = arg.strip()
            if not sub or sub.lower() == "status":
                if self.active_skill is None:
                    self.console.print(
                        "[dim]No plugin skill currently active. Run `/plugins` to list workflows (e.g. `/egm-brainstorm`, `/egm-review`).[/dim]"
                    )
                else:
                    self.console.print(
                        f"🐘 Active plugin workflow: [bold cyan]{self.active_skill.qualified_name}[/bold cyan] "
                        f"(`{self.active_skill.skill_path}`) — run `/skill off` to exit."
                    )
                return True
            if sub.lower() in {"off", "none", "clear", "stop", "exit"}:
                prev = self.active_skill
                self._activate_skill(None)
                if prev is not None:
                    self.console.print(
                        f"[green]✓ Exited `{prev.qualified_name}` workflow (back to standard HASE mode).[/green]"
                    )
                else:
                    self.console.print("[dim]No active plugin workflow.[/dim]")
                return True
            matched = self.plugin_registry.resolve_skill_command(sub)
            if matched is None:
                self.console.print(
                    f"[red]Unknown skill `{sub}`. Run `/plugins` to view installed plugin workflows.[/red]"
                )
                return True
            self._activate_skill(matched)
            self.console.print(
                f"[green]🐘 Activated workflow `{matched.qualified_name}` (`{matched.skill_path}`). Type `/skill off` anytime to exit.[/green]"
            )
            return True

        if cmd == "/paste":
            if arg:
                self.handle_user_turn(arg)
                return True
            block = self._read_explicit_paste_block()
            if block:
                line_cnt = block.count("\n") + 1
                self.console.print(
                    f"[dim]↳ Submitted multi-line block ({line_cnt} lines, {len(block)} chars)[/dim]"
                )
                self.handle_user_turn(block)
            else:
                self.console.print("[dim](Empty paste block — cancelled)[/dim]")
            return True

        if cmd in {"/fanout", "/ideas"}:
            self.handle_fanout(arg)
            return True

        if cmd == "/latent":
            self.handle_latent(arg)
            return True

        if cmd == "/pick":
            if not self.pending_fanout:
                self.console.print("[yellow]No active `/fanout` options to pick from.[/yellow]")
                return True
            m = re.match(r"^(\d+)(?:\s+(.*))?$", arg)
            cands = self.pending_fanout["candidates"]
            if not m or not (1 <= int(m.group(1)) <= len(cands)):
                self.console.print(f"[red]Usage: `/pick <1..{len(cands)}> [optional reason]`[/red]")
                return True
            idx = int(m.group(1)) - 1
            reason = (m.group(2) or "").strip()
            q = self.pending_fanout["query"]
            sig = self.feedback.record_fanout_choice(q, cands, idx, reason=reason)
            chosen = cands[idx]
            self.chat_history.append({"role": "user", "content": q})
            self.chat_history.append({"role": "assistant", "content": chosen["response"]})
            self.pending_fanout = None
            self.session_new_feedback_events += 1
            msg = f"[green]✓ Selected Option {idx + 1} ({chosen['lens']}) into active context.[/green]"
            if sig.mismatch_logged:
                msg += f" [magenta](Critic ranked another option higher -> logged pairwise mismatch {sig.mismatch_id}!)[/magenta]"
            self.console.print(msg)
            return True

        if cmd == "/mistake":
            if self.last_episode is None:
                self.console.print("[yellow]No prior assistant turn in this session to mark.[/yellow]")
                return True
            reason = arg or "Response was unhelpful, generic, or missed key constraints."
            sig = self.feedback.record_mistake(self.last_episode, reason, policy=self.policy)
            self._announce_feedback_signal(sig)
            return True

        if cmd == "/good":
            if self.last_episode is None:
                self.console.print("[yellow]No prior assistant turn in this session to mark.[/yellow]")
                return True
            sig = self.feedback.record_good(self.last_episode, note=arg)
            self._announce_feedback_signal(sig)
            return True

        if cmd == "/evolve":
            lora_model = arg if arg else None
            rep = self._run_evolve_with_progress(lora_model=lora_model)
            self.neural_head._load_if_exists()
            self._print_evolution_report(rep, logs_already_streamed=True)
            self.session_new_feedback_events = 0
            return True

        if cmd == "/train-lora":
            from hase.backends.vllm_sleep_lora import VLLMSleepWakeLoRABackend

            if isinstance(self.policy, VLLMSleepWakeLoRABackend) and not arg:
                from hase.agent.lora_trainer import build_turn_batch_from_store

                mode_desc = (
                    f"worker `{self.policy.lora_worker_url}`"
                    if self.policy.lora_worker_url
                    else "in-process GPU sleep/wake"
                )
                self.console.print(
                    f"[bold cyan]Running Online vLLM Sleep/Wake + PyTorch LoRA GRPO ({mode_desc})...[/bold cyan]"
                )
                try:
                    turn_batch, num_tr, skip_reason = build_turn_batch_from_store(self.store)
                    if not turn_batch:
                        self.console.print(f"[yellow]{skip_reason}[/yellow]")
                        return True
                    res = self.policy.update_from_turn_batch(turn_batch)
                except Exception as exc:  # noqa: BLE001
                    self.console.print(f"[red]Online vLLM LoRA error: {exc}[/red]")
                    return True
                if not res.get("updated"):
                    self.console.print(
                        f"[yellow]{res.get('reason', 'Online LoRA not updated.')}[/yellow]"
                    )
                else:
                    active_m = self.policy.resolve_model()
                    self.console.print(
                        f"[green]✓ Online vLLM Sleep/Wake LoRA hot-loaded -> active model `{active_m}`![/green]\n"
                        f"  • Trajectories: {num_tr} | Active turns: {res.get('active_turns')} | "
                        f"Loss: {res.get('init_loss', 0.0):.4f} → {res.get('loss', 0.0):.4f} | "
                        f"KL: {res.get('kl', 0.0):.5f}\n"
                        f"  • Reload status: {res.get('lora_reload')}"
                    )
                return True

            model_target = arg or "tiny"
            self.console.print(
                f"[bold cyan]Training zero-copy PyTorch LoRA GRPO adapter (`model={model_target}`) "
                f"from `.hase/trajectories.jsonl`...[/bold cyan]"
            )
            try:
                trainer = LoRAGRPOTrainer(self.store, model_name_or_path=model_target)
                res = trainer.train_and_export(reload_url=self.lora_reload_url)
            except Exception as exc:  # noqa: BLE001
                self.console.print(f"[red]LoRA training error: {exc}[/red]")
                return True
            if not res.get("updated"):
                self.console.print(f"[yellow]{res.get('reason', 'LoRA not updated.')}[/yellow]")
            else:
                self.console.print(
                    f"[green]✓ Exported PEFT LoRA `.safetensors` to `{res['adapter_dir']}`![/green]\n"
                    f"  • Trainable params: {res['trainable_params']:,} | Trajectories: {res['num_trajectories']} | "
                    f"Loss: {res['init_loss']:.4f} → {res['loss']:.4f} | KL: {res['kl']:.5f}\n"
                    f"  • [dim]GGUF conversion hint: `{res['gguf_export_hint']}`[/dim]"
                )
                if res.get("reload_status"):
                    self.console.print(f"  • Server reload status: {res['reload_status']}")
            return True

        if cmd == "/history":
            out_hist = self.ws_tools._search_episode_history(query=arg, limit=5)
            self.console.print(
                Panel(Markdown(out_hist), title="Conversation History (`.hase/episodes.jsonl`)", border_style="blue")
            )
            return True

        if cmd == "/shell":
            mode = arg.strip().lower()
            if not mode:
                self.console.print(
                    f"Current shell execution policy: [bold cyan]{self.ws_tools.shell_policy}[/bold cyan] "
                    f"(usage: `/shell [ask|allow|deny]`)"
                )
                return True
            if mode not in {"ask", "allow", "deny"}:
                self.console.print("[red]Usage: `/shell [ask|allow|deny]`[/red]")
                return True
            self.ws_tools.shell_policy = mode
            self.console.print(f"[green]✓ Shell execution policy set to `{mode}`.[/green]")
            return True

        if cmd == "/models":
            if not isinstance(self.policy, StrataAPIBackend):
                self.console.print(f"[dim]Active local backend: {type(self.policy).__name__}[/dim]")
                return True
            try:
                avail = self.policy.list_remote_models()
                cur = self.policy.resolve_model(force_refresh=True)
                self.console.print(f"[cyan]Models on `{self.policy.base_url}` (active=`{cur}`):[/cyan]")
                for mid in avail:
                    marker = " [bold green](active)[/bold green]" if mid == cur else ""
                    self.console.print(f"  - `{mid}`{marker}")
            except Exception as exc:  # noqa: BLE001
                self.console.print(f"[yellow]Could not query `/models`: {exc}[/yellow]")
            return True

        if cmd == "/model":
            if not isinstance(self.policy, StrataAPIBackend):
                self.console.print("[yellow]`/model` switching requires the Strata/OpenAI backend.[/yellow]")
                return True
            if not arg:
                cur = self.policy.resolve_model(force_refresh=True)
                self.console.print(f"Current resolved model: [bold cyan]{cur}[/bold cyan] (usage: `/model <model_id>`)")
                return True
            resolved = self.policy.set_model(arg)
            self.console.print(f"[green]✓ Switched active model to `{resolved}`[/green]")
            return True

        if cmd == "/status":
            self._print_status()
            return True

        if cmd == "/harness":
            self._print_harness(arg)
            return True

        if cmd == "/remember":
            if not arg:
                self.console.print(
                    "[red]Usage: `/remember [insight|preference|constraint|mistake] <lesson text>`[/red]"
                )
                return True
            first_word = arg.split(maxsplit=1)[0].lower()
            if first_word in {"insight", "preference", "constraint", "mistake"} and len(arg.split()) > 1:
                m_kind = first_word
                m_body = arg.split(maxsplit=1)[1].strip()
            else:
                m_kind = "insight"
                m_body = arg
            self.store.add_memory(
                MemoryEntry(
                    id=f"mem_{int(time.time() * 1000)}",
                    kind=m_kind,
                    content=m_body,
                    query_context=(self.last_episode.query if self.last_episode else "")[:200],
                    session_id=self.session_id,
                )
            )
            self.console.print(f"[green]✓ Saved `{m_kind}` to `.hase/memories.jsonl`:[/green] {m_body}")
            return True

        if cmd == "/memories":
            mems = self.store.list_memories()
            if not mems:
                self.console.print("[dim]No memories recorded yet.[/dim]")
            else:
                tbl = Table(title=f"Stored Cross-Session Memories ({len(mems)})")
                tbl.add_column("#", style="dim", width=4)
                tbl.add_column("Kind", style="cyan", width=12)
                tbl.add_column("Lesson / Preference")
                for i, m_item in enumerate(mems[-20:], start=max(1, len(mems) - 19)):
                    tbl.add_row(str(i), str(m_item.get("kind", "")), str(m_item.get("content", "")))
                self.console.print(tbl)
            return True

        if cmd == "/mismatches":
            mms = self.store.list_mismatches()
            harness = self.store.load_harness()
            ag = self.evolver.measure_critic_agreement(harness, mms)
            if not mms:
                self.console.print("[dim]Mismatch set M is empty (local critic aligned with user).[/dim]")
            else:
                tbl = Table(
                    title=f"Proxy-vs-User Mismatch Set M ({len(mms)} cases | Current Critic Agreement: {ag * 100:.1f}%)"
                )
                tbl.add_column("ID", style="magenta", width=7)
                tbl.add_column("Kind", width=19)
                tbl.add_column("DetectProxy", width=11)
                tbl.add_column("Critique / Summary")
                for mc in mms[-15:]:
                    tbl.add_row(
                        mc.case_id,
                        mc.kind,
                        f"{mc.proxy_score_at_detection:.2f}",
                        mc.user_critique,
                    )
                self.console.print(tbl)
            return True

        if cmd == "/save":
            if self.last_episode is None:
                self.console.print("[yellow]No assistant response to save yet.[/yellow]")
                return True
            fname = arg or f"notes/brainstorm_{int(time.time())}.md"
            from hase.agent.workspace_tools import AgentTurnAction

            msg = self.ws_tools.execute(
                AgentTurnAction(
                    kind="write_note",
                    args={"path": fname, "mode": "overwrite"},
                    content=f"# Brainstorm: {self.last_episode.query}\n\n{self.last_episode.response}",
                )
            )
            self.console.print(f"[green]{msg}[/green]")
            return True

        if cmd == "/notes":
            notes_dir = self.store.notes_dir
            files = sorted(notes_dir.glob("*.md")) if notes_dir.exists() else []
            if not files:
                self.console.print(
                    "[dim]No Markdown notes in `notes/` yet. Ask the agent to draft one or run `/save <name.md>`.[/dim]"
                )
            else:
                for fp in files:
                    self.console.print(f"  - `notes/{fp.name}` ({fp.stat().st_size} bytes)")
            return True

        if cmd == "/rollback":
            from hase.backends.vllm_sleep_lora import VLLMSleepWakeLoRABackend

            restored = self.store.rollback_harness()
            reverted_lora = False
            if (
                isinstance(self.policy, VLLMSleepWakeLoRABackend)
                and self.policy.adapter_loaded_on_vllm
                and self.policy.use_online_adapter
            ):
                base_m = self.policy.deactivate_online_adapter()
                reverted_lora = True
                self.console.print(
                    f"[green]Reverted active vLLM model routing back to base model `{base_m}`.[/green]"
                )
            if restored is None and not reverted_lora:
                self.console.print("[yellow]No snapshots available in `.hase/snapshots/` to roll back.[/yellow]")
            elif restored is not None:
                self.console.print(f"[green]Rolled back `.hase/harness/` from `{restored.name}`.[/green]")
            return True

        if cmd == "/clear":
            self.chat_history.clear()
            self.pending_fanout = None
            self._activate_skill(None)
            self.console.print(
                "[dim]Cleared in-memory conversation window & active skill (persistent `.hase/` memories preserved).[/dim]"
            )
            return True

        # Dispatch discovered plugin skill slash commands (e.g. `/egm-brainstorm`, `/egm:egm-review`)
        matched_skill = self.plugin_registry.resolve_skill_command(cmd)
        if matched_skill is not None:
            self._activate_skill(matched_skill)
            self.console.print(
                f"[bold cyan]🐘 Activated `{matched_skill.qualified_name}`[/bold cyan] "
                f"[dim](plugin root: `{matched_skill.plugin_root}` • `/skill off` to exit workflow)[/dim]"
            )
            initial_prompt = (
                f"[Invoked `/{matched_skill.name}`]: {arg}"
                if arg
                else f"Start the `/{matched_skill.name}` workflow now."
            )
            self.handle_user_turn(initial_prompt)
            return True

        self.console.print(f"[red]Unknown command `{cmd}`. Type `/help` or `/plugins` for available commands.[/red]")
        return True

    # ------------------------------------------------------------------
    # Rich Formatting Helpers & Interactive Loop
    # ------------------------------------------------------------------
    def _print_evolution_report(
        self, rep: EvolutionReport, logs_already_streamed: bool = False
    ) -> None:
        tbl = Table(title="HASE Self-Evolution Summary")
        tbl.add_column("Component", style="cyan")
        tbl.add_column("Before")
        tbl.add_column("After")
        tbl.add_column("Status", style="bold")

        tbl.add_row(
            "Evaluation Harness (`critic.py` Agreement on M)",
            f"{rep.critic_initial_agreement * 100:.1f}%",
            f"{rep.critic_final_agreement * 100:.1f}%",
            "[green]COMMITTED[/green]" if rep.critic_committed else "[dim]Unchanged[/dim]",
        )
        tbl.add_row(
            "Guidance Combined Validation (`prompt.md`, `memory_tools.py`)",
            f"{rep.guidance_initial_val:.4f}",
            f"{rep.guidance_final_val:.4f}",
            f"[green]COMMITTED ({', '.join(rep.committed_guidance_files)})[/green]"
            if rep.committed_guidance_files
            else "[dim]Unchanged[/dim]",
        )
        tbl.add_row(
            "  ↳ Held-Out Replay Score / Memory Recall",
            f"{rep.replay_initial_score:.2f} / {rep.memory_recall_initial:.2f}",
            f"{rep.replay_final_score:.2f} / {rep.memory_recall_final:.2f}",
            "[dim]Replay verified[/dim]",
        )
        tbl.add_row(
            "Live PyTorch Policy Head (`neural_head.pt`)",
            "-",
            f"loss={rep.neural_head_loss:.4f}" if rep.neural_head_loss is not None else "n/a",
            "[green]TRAINED[/green]" if rep.neural_head_updated else "[dim]Waiting for episodes[/dim]",
        )
        tbl.add_row(
            "GRPO Behavioral Priors (`priors.json`)",
            "-",
            f"{rep.updated_priors_count} active",
            "[green]UPDATED[/green]" if rep.updated_priors_count else "[dim]Waiting for episodes[/dim]",
        )
        if rep.online_lora_updated:
            tbl.add_row(
                "Online vLLM Sleep/Wake LoRA Adapter",
                "-",
                f"`{rep.online_lora_active_model}` ({rep.lora_adapter_path})",
                "[green]HOT-LOADED[/green]",
            )
        elif rep.lora_adapter_path:
            tbl.add_row(
                "Offline PEFT LoRA Adapter (`.safetensors`)",
                "-",
                rep.lora_adapter_path,
                "[green]EXPORTED[/green]",
            )
        self.console.print(tbl)
        if not logs_already_streamed:
            for line in rep.rollout_logs:
                self.console.print(f"  [dim]• {line}[/dim]")
        if rep.snapshot_path:
            self.console.print(
                f"  [dim]Backup snapshot saved at `{rep.snapshot_path}` (revert anytime with `/rollback`).[/dim]"
            )

    def _print_status(self) -> None:
        mems = self.store.list_memories()
        mms = self.store.list_mismatches()
        eps = self.store.list_episodes()
        trajs = self.store.list_trajectories()
        priors = self.store.load_priors()
        harness = self.store.load_harness()
        ag = self.evolver.measure_critic_agreement(harness, mms)
        val, _, recall = self.evolver.evaluate_guidance_validation(harness, run_replay=False)
        self.neural_head._load_if_exists()
        has_lora = (self.store.adapters_dir / "latest" / "adapter_model.safetensors").exists()

        tbl = Table(title="HASE Brainstorming Agent Status")
        tbl.add_column("Metric", style="cyan")
        tbl.add_column("Value")
        model_lbl = (
            self.policy.resolve_model()
            if isinstance(self.policy, StrataAPIBackend)
            else type(self.policy).__name__
        )
        tbl.add_row("Policy Backend", model_lbl)
        tbl.add_row("Workspace Root", str(self.store.workspace_root))
        tbl.add_row("Stored Memories (`.hase/memories.jsonl`)", str(len(mems)))
        tbl.add_row("Episodes / Full Trajectories", f"{len(eps)} / {len(trajs)}")
        tbl.add_row(
            "Mismatch Set |M| (`.hase/mismatches.jsonl`)",
            f"{len(mms)} (Critic agreement: {ag * 100:.1f}%)",
        )
        tbl.add_row("Guidance Recall / Fast Val", f"{recall:.2f} / {val:.4f}")
        tbl.add_row(
            "PyTorch Neural Policy Head (`neural_head.pt`)",
            f"Active ({self.neural_head.train_steps} grad steps)"
            if self.neural_head.is_trained
            else "Untrained",
        )
        from hase.backends.vllm_sleep_lora import VLLMSleepWakeLoRABackend

        if isinstance(self.policy, VLLMSleepWakeLoRABackend):
            w_tag = (
                f"via `{self.policy.lora_worker_url}`"
                if self.policy.lora_worker_url
                else "in-process sleep/wake"
            )
            lora_state = (
                f"Active (`{self.policy.adapter_name}`, {w_tag})"
                if (self.policy.adapter_loaded_on_vllm and self.policy.use_online_adapter)
                else f"Standby — base model ({w_tag}; updates on `/evolve` or `/train-lora`)"
            )
            tbl.add_row("Online vLLM Sleep/Wake LoRA", lora_state)
        else:
            tbl.add_row(
                "PEFT LoRA Adapter (`.hase/adapters/latest/`)",
                "Exported (`adapter_model.safetensors`)" if has_lora else "None yet (`/train-lora`)",
            )
        tbl.add_row("Active GRPO Priors (`.hase/priors.json`)", str(len(priors)))
        if self.lora_worker_url:
            lat_lbl = f"Worker `{self.lora_worker_url}/latent_collaborate`" + (
                f" (model override `{self.latent_model}`)" if self.latent_model else ""
            )
        elif self.latent_model:
            lat_lbl = f"Local PyTorch `{self.latent_model}` ({self.default_latent_steps} steps/agent)"
        else:
            lat_lbl = "Standby (pass `--lora-worker-url http://<host>:9101` or `--latent-model <hf_id>`)"
        tbl.add_row("LatentMAS Collaborator (`/latent`)", lat_lbl)
        tbl.add_row(
            "Loaded Plugins / Skills / Subagents",
            f"{len(self.plugin_registry.plugins)} plugins, "
            f"{len(self.plugin_registry.skills)} skills, "
            f"{len(self.plugin_registry.personas)} Goldfish personas",
        )
        tbl.add_row(
            "Active Skill Workflow",
            f"`{self.active_skill.qualified_name}` (`/skill off` to exit)"
            if self.active_skill is not None
            else "None (standard HASE mode)",
        )
        self.console.print(tbl)

    def _print_plugins(self) -> None:
        self.plugin_registry.reload()
        self.ws_tools.extra_read_roots = list(self.plugin_registry.allowed_read_roots)
        if not self.plugin_registry.plugins and not self.plugin_registry.skills:
            self.console.print(
                "[dim]No plugins found in `~/.gemini/config/plugins/` or `.agents/plugins/`.[/dim]"
            )
            return

        for plg in self.plugin_registry.plugins.values():
            tbl = Table(
                title=f"Plugin: {plg.display_name} (`{plg.name}` v{plg.version}) — {plg.root_dir}"
            )
            tbl.add_column("Type", style="cyan", width=11)
            tbl.add_column("Command / Persona", style="bold", width=30)
            tbl.add_column("Description")
            for sk in plg.skills:
                cmds = ", ".join(sk.slash_commands)
                tbl.add_row("Skill", cmds, sk.description[:130])
            for pe in plg.personas:
                tbl.add_row("Subagent", pe.name, pe.description[:130])
            self.console.print(tbl)

    def _print_harness(self, target: str) -> None:
        harness = self.store.load_harness()
        mapping = {
            "prompt": ("prompt.md", "markdown"),
            "memory": ("memory_tools.py", "python"),
            "critic": ("critic.py", "python"),
        }
        keys = [target.lower()] if target.lower() in mapping else ["prompt", "memory", "critic"]
        for k in keys:
            fname, lexer = mapping[k]
            self.console.print(
                Panel(
                    Syntax(harness.files[fname], lexer, line_numbers=True),
                    title=f"[bold].hase/harness/{fname}[/bold] [{harness.file_role(fname)}]",
                )
            )

    def _print_help(self) -> None:
        help_md = """\
### Interactive Commands, Plugins & Multi-Line Input
- **Direct Copy/Paste**: Paste multi-line code, logs, or tracebacks straight into `🧠 you>` — bracketed & burst pastes stay in one turn (`Enter` sends; `Alt+Enter`, `Ctrl+J`, trailing `\\`, or `\"\"\" ... \"\"\"` adds manual newlines).
- `/paste`: Dedicated multi-line block mode where `Enter` adds newlines until a line with `END` / `EOF` (or `Ctrl-D`).
- `/plugins` | `/skill [off|<name>]`: List installed plugins (such as **EGM** `/egm-brainstorm`, `/egm-draft`, `/egm-review`, `/egm-drift-report`, `/egm-lite`) and fresh-context Goldfish subagents, or inspect/exit the active skill workflow.
- `/fanout [2..4] <prompt>` (or `/ideas`): Generate multiple angles ranked by `critic.py` + `PolicyValueNet V_φ`.
- `/latent [seq|hier] [--steps N] [--max-tokens N] [--think|--no-think] <prompt>`: Run LatentMAS continuous hidden-state + KV-cache multi-agent deliberation on the `:9101` PyTorch worker (`seq`: `Planner→Critic→Refiner→Judger`; `hier`: isolated specialists spliced into `Judger`).
- `/pick <idx> [why]`: Adopt a `/fanout` option; logs a pairwise mismatch if your pick beats the top rank.
- `/mistake [why]` | `/good [note]`: Explicitly score the previous turn ($E_{\\text{real}} \\in \\{0, 1\\}$).
- `/evolve [optional_hf_model_for_lora]`: Run HASE co-evolution (`critic.py` semantic repair -> held-out replay validation on `memory_tools.py`/`prompt.md` -> PyTorch `neural_head.pt` -> GRPO priors).
- `/train-lora [model_id]`: Run zero-copy PyTorch LoRA GRPO on `.hase/trajectories.jsonl` and export PEFT `adapter_model.safetensors` (default `gpt2`, or `tiny`).
- `/harness [prompt|memory|critic]` | `/memories` | `/mismatches` | `/status` | `/history`: Inspect state & source code.
- `/save <file.md>` | `/notes` | `/rollback` | `/clear` | `/quit`.
"""
        self.console.print(Panel(Markdown(help_md), title="HASE Brainstorming REPL Help", border_style="blue"))

    def _setup_readline(self) -> None:
        try:
            import readline

            if self.store.history_file.exists():
                readline.read_history_file(str(self.store.history_file))

            all_cmds = list(SLASH_COMMANDS) + self.plugin_registry.all_slash_commands()

            def _completer(text: str, state: int) -> str | None:
                if not text.startswith("/"):
                    return None
                matches = [c for c in all_cmds if c.startswith(text)]
                return matches[state] if state < len(matches) else None

            readline.set_completer_delims(" \t\n")
            readline.set_completer(_completer)
            readline.parse_and_bind("tab: complete")
        except Exception:  # noqa: BLE001
            pass

    def _save_readline(self) -> None:
        try:
            import readline

            readline.set_history_length(500)
            readline.write_history_file(str(self.store.history_file))
        except Exception:  # noqa: BLE001
            pass

    def _read_explicit_paste_block(self, input_stream: Any = None) -> str:
        """Read free-form multi-line text for `/paste` until `END`/`EOF` on its own line or `Ctrl-D`."""
        stream = input_stream or sys.stdin
        self.console.print(
            "[cyan]Paste or type multi-line input below. Finish with a line containing `END` (or press `Ctrl-D`):[/cyan]"
        )
        collected: list[str] = []
        while True:
            try:
                if stream is sys.stdin and sys.stdin.isatty():
                    sys.stdout.write("   ... ")
                    sys.stdout.flush()
                line = stream.readline()
            except KeyboardInterrupt:
                print()
                return ""
            if not line:
                break
            clean = line.rstrip("\r\n")
            if clean.strip() in {"END", "EOF"}:
                break
            collected.append(clean)
        return "\n".join(collected).strip()

    def _read_interactive_input(self, session: PromptSession[str] | None) -> str:
        """Read single-line or pasted multi-line user input without splitting across turns."""
        if self.active_skill is not None:
            ansi_prompt = f"\n\x1b[1;36m🐘 [{self.active_skill.name}] you>\x1b[0m "
            plain_prompt = f"\n🐘 [{self.active_skill.name}] you> "
        else:
            ansi_prompt = "\n\x1b[1;36m🧠 you>\x1b[0m "
            plain_prompt = "\n🧠 you> "

        if session is not None:
            text = session.prompt(ANSI(ansi_prompt)).strip()
            # Strip outer `"""` / `'''` delimiters if user wrapped the whole prompt in triple quotes
            if (
                len(text) >= 6
                and ((text.startswith('"""') and text.endswith('"""')) or (text.startswith("'''") and text.endswith("'''")))
                and text[3:-3].count(text[:3]) == 0
            ):
                text = text[3:-3].strip()
            return text

        # Fallback for non-TTY stdin pipes: coalesce buffered bursts + `\` + `"""` fences
        first = input(plain_prompt)
        if first.endswith("\\"):
            lines = [first[:-1]]
            force_more = True
        else:
            lines = [first]
            force_more = False

        while (
            force_more
            or _has_unclosed_triple_quote("\n".join(lines))
            or (sys.stdin in select.select([sys.stdin], [], [], 0.02)[0])
        ):
            nxt = sys.stdin.readline()
            if not nxt:
                break
            clean = nxt.rstrip("\r\n")
            if clean.endswith("\\"):
                lines.append(clean[:-1])
                force_more = True
            else:
                lines.append(clean)
                force_more = False

        text = "\n".join(lines).strip()
        if (
            len(text) >= 6
            and ((text.startswith('"""') and text.endswith('"""')) or (text.startswith("'''") and text.endswith("'''")))
            and text[3:-3].count(text[:3]) == 0
        ):
            text = text[3:-3].strip()
        return text

    def run_interactive(self) -> int:
        self._setup_readline()
        prompt_hist_path = self.store.hase_dir / "prompt_history"
        prompt_session: PromptSession[str] | None = None
        if sys.stdin.isatty() and sys.stdout.isatty():
            try:
                prompt_session = build_multiline_prompt_session(
                    prompt_hist_path,
                    extra_commands=self.plugin_registry.all_slash_commands(),
                )
            except Exception:  # noqa: BLE001
                prompt_session = None

        model_lbl = (
            self.policy.resolve_model()
            if isinstance(self.policy, StrataAPIBackend)
            else type(self.policy).__name__
        )
        mems = len(self.store.list_memories())
        mms = len(self.store.list_mismatches())
        priors = len(self.store.load_priors())
        nh_lbl = f"trained ({self.neural_head.train_steps} steps)" if self.neural_head.is_trained else "init"
        plg_names = ", ".join(
            f"{p.name} ({len(p.skills)} skills, {len(p.personas)} subagents)"
            for p in self.plugin_registry.plugins.values()
        )
        plg_line = f"\nPlugins: [bold green]{plg_names}[/bold green] (`/plugins`)" if plg_names else ""

        self.console.print(
            Panel(
                f"[bold cyan]HASE Self-Evolving Brainstorming Agent[/bold cyan]\n"
                f"Model: `{model_lbl}` | Workspace: `{self.store.workspace_root}`\n"
                f"Loaded: [green]{mems}[/green] memories, [magenta]{mms}[/magenta] mismatches, "
                f"[cyan]{priors}[/cyan] GRPO priors, Policy Head `{nh_lbl}`"
                + (
                    f", Resumed [bold green]{self.resumed_episode_count}[/bold green] recent turns"
                    if self.resumed_episode_count
                    else ""
                )
                + f".{plg_line}\n"
                f"[dim]Multi-line paste supported (`Enter` sends, `Alt+Enter` / trailing `\\` adds newline) • `/plugins`, `/fanout`, `/evolve`, `/help`.[/dim]",
                border_style="cyan",
            )
        )

        try:
            while True:
                try:
                    raw = self._read_interactive_input(prompt_session)
                except EOFError:
                    print()
                    self.handle_command("/quit")
                    break
                except KeyboardInterrupt:
                    print()
                    self.console.print("[dim](Interrupted — type `/quit` or Ctrl-D to exit)[/dim]")
                    continue

                if not raw:
                    continue
                try:
                    if is_slash_command_input(raw):
                        keep_going = self.handle_command(raw)
                        if not keep_going:
                            break
                    else:
                        if "\n" in raw:
                            n_lines = raw.count("\n") + 1
                            self.console.print(
                                f"[dim]  ↳ Received multi-line input ({n_lines} lines, {len(raw)} chars)[/dim]"
                            )
                        self.handle_user_turn(raw)
                except KeyboardInterrupt:
                    print()
                    self.console.print(
                        "[yellow]Turn cancelled via Ctrl-C (session & `.hase/` state preserved).[/yellow]"
                    )
                except Exception as exc:  # noqa: BLE001
                    self.console.print(
                        Panel(
                            f"[red]{type(exc).__name__}: {exc}[/red]\n"
                            f"[dim]Session preserved — check server status with `/models` or retry your prompt.[/dim]",
                            title="[bold red]Turn Error (Recovered)[/bold red]",
                            border_style="red",
                        )
                    )
        finally:
            self._save_readline()
        return 0
