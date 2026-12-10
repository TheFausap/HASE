"""Tests for Agent Plugin discovery, EGM workflow commands, and fresh-context read-only Goldfish subagents."""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path

import pytest
from prompt_toolkit.document import Document
from rich.console import Console

from hase.agent.plugins import AgentPluginRegistry
from hase.agent.repl import BrainstormREPL, _SlashCommandCompleter, is_slash_command_input
from hase.agent.store import MemoryEntry
from hase.backends.base import PolicyBackend, PolicyTurnOutput


def _create_mock_egm_plugin(base_dir: Path) -> Path:
    p_root = base_dir / "egm"
    (p_root / "skills" / "egm-brainstorm").mkdir(parents=True)
    (p_root / "skills" / "egm-review").mkdir(parents=True)
    (p_root / "agents").mkdir(parents=True)
    (p_root / "resources" / "document_standards").mkdir(parents=True)

    (p_root / "plugin.json").write_text(
        json.dumps(
            {
                "name": "egm",
                "displayName": "Elephant-Goldfish Model",
                "version": "0.2.0",
                "description": "Develop ideas with context and review documents with fresh eyes.",
            }
        ),
        encoding="utf-8",
    )
    (p_root / "resources" / "execution_instructions.md").write_text(
        "# Execution Instructions\nAlways enforce Goldfish isolation.\n",
        encoding="utf-8",
    )
    (p_root / "resources" / "document_standards" / "zoom-out-standard.md").write_text(
        "# Zoom-Out Standard\nCheck YAGNI and codebase reuse.\n",
        encoding="utf-8",
    )
    (p_root / "skills" / "egm-brainstorm" / "SKILL.md").write_text(
        "---\n"
        "name: egm-brainstorm\n"
        "disable-model-invocation: true\n"
        "description: >-\n"
        "  Interactive ideation and brainstorming skill for EGM.\n"
        "---\n\n"
        "# EGM Brainstorm\nDrill into requirements, then run parallel Goldfish lenses.\n",
        encoding="utf-8",
    )
    (p_root / "skills" / "egm-review" / "SKILL.md").write_text(
        "---\n"
        "name: egm-review\n"
        "disable-model-invocation: true\n"
        "description: Orchestrates the 5-stage EGM Goldfish Review Protocol.\n"
        "---\n\n"
        "# EGM Review\nRead `../../resources/execution_instructions.md` and spawn Goldfish reviewers.\n",
        encoding="utf-8",
    )
    (p_root / "agents" / "zoom_out.md").write_text(
        "---\n"
        "name: egm-zoom-out\n"
        "description: Skeptical Architect persona focused on YAGNI and simplicity.\n"
        "---\n\n"
        "You are Skeptical Architect (Zoom Out Goldfish).\n",
        encoding="utf-8",
    )
    (p_root / "agents" / "design_critic.md").write_text(
        "---\n"
        "name: egm-design\n"
        "description: Hostile Design Critic persona focused on system architecture.\n"
        "---\n\n"
        "You are Hostile Design Critic Goldfish.\n",
        encoding="utf-8",
    )
    return p_root


class _RecordingEgmBackend(PolicyBackend):
    """Thread-safe test policy inspecting Elephant vs Goldfish context isolation."""

    def __init__(self) -> None:
        super().__init__(freeze_policy=True)
        self._lock = threading.Lock()
        self.goldfish_captured_histories: list[list[dict[str, str]]] = []
        self.elephant_step = 0

    def update_policy(self, trajectories):
        return {"updated": False}

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        enable_thinking: bool = False,
        tools: list[dict] | None = None,
    ) -> PolicyTurnOutput:
        sys_msg = messages[0]["content"]
        tool_names = {t["function"]["name"] for t in (tools or [])}

        # Branch A: Running inside an isolated Goldfish subagent!
        if "=== Isolated Goldfish Environment ===" in sys_msg:
            if tools is not None:
                assert tool_names == {"ws_ls", "ws_read", "ws_grep"}
            with self._lock:
                self.goldfish_captured_histories.append([dict(m) for m in messages])

            last_user = messages[-1]["content"]
            # Step 1 of Goldfish: read target file + bundled standard, AND try a forbidden write!
            if "[Tool Output" not in last_user:
                return PolicyTurnOutput(
                    text=(
                        '<ws_read path="design_draft.md" start="1" end="50"/>\n'
                        '<ws_read path="resources/document_standards/zoom-out-standard.md"/>\n'
                        '<write_file path="forbidden_goldfish_write.md">should fail</write_file>'
                    )
                )
            # Step 2 of Goldfish: verify read succeeded & write was blocked, return audit report
            assert "PermissionError: Read-only Goldfish subagent" in last_user
            assert "Zoom-Out Standard" in last_user
            assert "Webhook Delivery Draft" in last_user
            persona_tag = "egm-zoom-out" if "Skeptical Architect" in sys_msg else "egm-design"
            return PolicyTurnOutput(
                text=f"### Finding from {persona_tag} - Severity: Major\n- Unbounded retry queue risk."
            )

        # Branch B: Running inside the root Elephant agent!
        with self._lock:
            self.elephant_step += 1
            step_no = self.elephant_step

        if step_no == 1:
            # Read skill-relative plugin instructions + dispatch TWO Goldfish reviewers in PARALLEL
            return PolicyTurnOutput(
                text=(
                    '<ws_read path="../../resources/execution_instructions.md"/>\n'
                    '<invoke_subagent name="egm-zoom-out" role="Skeptical Architect">'
                    "Mode: REVIEW\nTargetFile: design_draft.md"
                    "</invoke_subagent>\n"
                    '<invoke_subagent name="design_critic" role="Hostile Design Critic">'
                    "Mode: REVIEW\nTargetFile: design_draft.md"
                    "</invoke_subagent>"
                )
            )
        if step_no == 2:
            # Write consolidated report to workspace & present interactive single-select gate
            last_obs = messages[-1]["content"]
            assert "Always enforce Goldfish isolation" in last_obs
            assert "Finding from egm-zoom-out" in last_obs
            assert "Finding from egm-design" in last_obs
            return PolicyTurnOutput(
                text=(
                    '<write_file path="zoom_out_report.md">'
                    "# Goldfish Review Report\n\n- Consolidated findings from egm-zoom-out & egm-design."
                    "</write_file>"
                )
            )
        if step_no == 3:
            return PolicyTurnOutput(
                text=(
                    "Stage 5 completed. Report saved to `zoom_out_report.md`.\n\n"
                    '<ask_question question="Stage 5 completed. How would you like to proceed?">'
                    "<option>Proceed to Stage 6 (Comprehension Test)</option>"
                    "<option>Pause Review (save progress and exit)</option>"
                    "</ask_question>"
                )
            )
        return PolicyTurnOutput(
            text="Review paused cleanly after Stage 5 per your selection (`zoom_out_report.md` preserved)."
        )


def test_plugin_registry_loads_egm_skills_personas_and_slash_aliases(tmp_path: Path) -> None:
    plugin_holder = tmp_path / "plugins_root"
    _create_mock_egm_plugin(plugin_holder)
    ws = tmp_path / "workspace"
    ws.mkdir()

    reg = AgentPluginRegistry(
        workspace_root=ws,
        extra_plugin_dirs=[plugin_holder],
        include_global_plugins=False,
    )

    assert "egm" in reg.plugins
    assert reg.resolve_skill_command("/egm-brainstorm") is not None
    assert reg.resolve_skill_command("/egm:egm-brainstorm") is not None
    assert reg.resolve_skill_command("/egm-review") is not None
    assert reg.resolve_skill_command("/egm:egm-review") is not None

    # All persona alias forms resolve cleanly
    for alias in ("egm-zoom-out", "zoom_out", "zoom-out", "agents/zoom_out.md"):
        p = reg.resolve_persona(alias)
        assert p is not None and p.name == "egm-zoom-out"
    for alias in ("egm-design", "design_critic", "design-critic", "agents/design_critic.md"):
        p = reg.resolve_persona(alias)
        assert p is not None and p.name == "egm-design"

    # Namespaced `/egm:egm-review` recognized as a slash command & completed
    assert is_slash_command_input("/egm:egm-review design_draft.md") is True
    assert is_slash_command_input("/egm-brainstorm Add caching") is True
    comp = _SlashCommandCompleter(extra_commands=reg.all_slash_commands())
    hits = [c.text for c in comp.get_completions(Document("/egm:", 5), None)]
    assert "/egm:egm-brainstorm" in hits
    assert "/egm:egm-review" in hits


def test_goldfish_subagent_strict_context_isolation_and_readonly_enforcement(
    tmp_path: Path,
) -> None:
    plugin_holder = tmp_path / "plugins_root"
    _create_mock_egm_plugin(plugin_holder)
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "design_draft.md").write_text(
        "# Webhook Delivery Draft\n\nProposes synchronous HTTP webhook retries.\n",
        encoding="utf-8",
    )

    backend = _RecordingEgmBackend()
    gate_questions: list[tuple[str, list[str]]] = []

    def _fake_gate(q: str, opts: list[str]) -> str:
        gate_questions.append((q, opts))
        return f"User selected Option 1 ([2]): {opts[1]}"

    repl = BrainstormREPL(
        workspace_root=ws,
        policy=backend,
        extra_plugin_dirs=[plugin_holder],
        include_global_plugins=False,
        ask_question_fn=_fake_gate,
        console=Console(file=io.StringIO()),
    )

    # Seed confidential Elephant history & persistent memory that Goldfish MUST NEVER see
    repl.chat_history.append(
        {"role": "user", "content": "SECRET_ELEPHANT_CONVERSATION_TOKEN_991"}
    )
    repl.chat_history.append(
        {"role": "assistant", "content": "Acknowledged prior Elephant context."}
    )
    repl.store.add_memory(
        MemoryEntry(
            id="mem_secret",
            kind="preference",
            content="SECRET_ELEPHANT_PERSISTENT_MEMORY_772",
            query_context="init",
            session_id="s0",
        )
    )

    # Invoke `/egm:egm-review design_draft.md`
    keep_going = repl.handle_command("/egm:egm-review design_draft.md")
    assert keep_going is True
    assert repl.active_skill is not None and repl.active_skill.name == "egm-review"

    # Verify both parallel Goldfish ran with ZERO leaked parent conversation or Elephant memory
    assert len(backend.goldfish_captured_histories) >= 2
    for gf_msgs in backend.goldfish_captured_histories:
        serialized = json.dumps(gf_msgs)
        assert "SECRET_ELEPHANT_CONVERSATION_TOKEN_991" not in serialized
        assert "SECRET_ELEPHANT_PERSISTENT_MEMORY_772" not in serialized

    # Verify Goldfish write attempt was blocked while Elephant's deliverable report succeeded
    assert not (ws / "forbidden_goldfish_write.md").exists()
    assert (ws / "zoom_out_report.md").is_file()
    assert "Consolidated findings" in (ws / "zoom_out_report.md").read_text(encoding="utf-8")

    # Verify interactive checkpoint gate fired cleanly
    assert len(gate_questions) == 1
    assert "Stage 5 completed" in gate_questions[0][0]

    # Verify `/skill off` exits active EGM skill
    repl.handle_command("/skill off")
    assert repl.active_skill is None


@pytest.mark.skipif(
    not (Path.home() / ".gemini" / "config" / "plugins" / "egm" / "plugin.json").is_file(),
    reason="Global Google EGM plugin not installed on this host",
)
def test_real_installed_google_egm_plugin_discovery(tmp_path: Path) -> None:
    out_buf = io.StringIO()
    repl = BrainstormREPL(
        workspace_root=tmp_path,
        policy=_RecordingEgmBackend(),
        include_global_plugins=True,
        console=Console(file=out_buf, width=120),
    )

    assert "egm" in repl.plugin_registry.plugins
    expected_skills = {
        "egm-brainstorm",
        "egm-draft",
        "egm-review",
        "egm-review-loop",
        "egm-resolve",
        "egm-lite",
        "egm-drift-report",
        "egm-bootstrap",
    }
    assert expected_skills.issubset(set(repl.plugin_registry.skills.keys()))

    expected_personas = {
        "egm-zoom-out",
        "egm-design",
        "egm-comprehension",
        "egm-codebase-details",
        "egm-implementation-readiness",
        "egm-inventive-catalyst",
        "egm-structural",
        "egm-style",
    }
    assert expected_personas.issubset(set(repl.plugin_registry.personas.keys()))

    # Activate `egm-review` and verify skill-relative `../../resources/execution_instructions.md` reads cleanly!
    skill = repl.plugin_registry.resolve_skill_command("/egm:egm-review")
    assert skill is not None
    repl._activate_skill(skill)
    from hase.agent.workspace_tools import AgentTurnAction

    read_res = repl.ws_tools.execute(
        AgentTurnAction(
            kind="ws_read",
            args={"path": "../../resources/execution_instructions.md", "start": "1", "end": "40"},
        )
    )
    assert "Execution Instructions" in read_res
    assert "Goldfish Isolation" in read_res

    repl.handle_command("/plugins")
    rendered = out_buf.getvalue()
    assert "Elephant-Goldfish Model" in rendered
    assert "/egm-brainstorm" in rendered


def test_structured_tool_calls_preserve_large_markdown_with_embedded_xml_tags(
    tmp_path: Path,
) -> None:
    """Ensure native OpenAI `tool_calls` bypass XML regex parsing so embedded `</parameter>`/`</tool_call>` never corrupt writes."""
    tricky_markdown = (
        "# Roleplay Memory Spec\n\n"
        "Example Qwen raw tags discussed in doc:\n"
        "```xml\n"
        "<tool_call><function=write_file><parameter=content>inner</parameter></function></tool_call>\n"
        "```\n"
        "Trailing section intact!\n"
    )
    calls = {"n": 0}

    class _StructuredWriteBackend(PolicyBackend):
        def update_policy(self, trajectories):
            return {"updated": False}

        def generate_turn(
            self,
            messages,
            temperature=0.7,
            max_tokens=2048,
            enable_thinking=False,
            tools=None,
        ) -> PolicyTurnOutput:
            calls["n"] += 1
            if calls["n"] == 1:
                assert tools is not None
                fn_names = {t["function"]["name"] for t in tools}
                assert {"write_file", "invoke_subagent", "ask_question"}.issubset(fn_names)
                return PolicyTurnOutput(
                    text="",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "name": "write_file",
                            "arguments": {
                                "path": "docs/designs/roleplay_memory_consistency_system.md",
                                "content": tricky_markdown,
                            },
                        }
                    ],
                )
            return PolicyTurnOutput(
                text="Saved `docs/designs/roleplay_memory_consistency_system.md` cleanly."
            )

    repl = BrainstormREPL(
        workspace_root=tmp_path,
        policy=_StructuredWriteBackend(freeze_policy=True),
        include_global_plugins=False,
        console=Console(file=io.StringIO()),
    )
    repl.handle_user_turn("Write the roleplay memory design doc.")

    target = tmp_path / "docs" / "designs" / "roleplay_memory_consistency_system.md"
    assert target.is_file()
    assert target.read_text(encoding="utf-8") == tricky_markdown


def test_reality_check_intercepts_hallucinated_file_write_and_forces_real_disk_write(
    tmp_path: Path,
) -> None:
    """Reproduce screenshot bug: LLM claims file is on disk without calling `write_file`, gets intercepted, and writes for real."""
    step = {"n": 0}

    class _HallucinatingThenRealBackend(PolicyBackend):
        def update_policy(self, trajectories):
            return {"updated": False}

        def generate_turn(
            self,
            messages,
            temperature=0.7,
            max_tokens=2048,
            enable_thinking=False,
            tools=None,
        ) -> PolicyTurnOutput:
            step["n"] += 1
            if step["n"] == 1:
                # Exact hallucination pattern from user screenshot: prose claim with ZERO tool calls!
                return PolicyTurnOutput(
                    text=(
                        "The design document is now on disk at:\n\n"
                        f"`{tmp_path}/docs/designs/roleplay_memory_consistency_system.md`\n\n"
                        "It's 12,802 bytes. The `docs/designs/` directory has been created."
                    )
                )
            if step["n"] == 2:
                # Verify reality-check error was injected!
                assert "[System Reality-Check Error]" in messages[-1]["content"]
                return PolicyTurnOutput(
                    text="",
                    tool_calls=[
                        {
                            "id": "call_fix",
                            "name": "write_file",
                            "arguments": {
                                "path": "docs/designs/roleplay_memory_consistency_system.md",
                                "content": "# Roleplay Memory & Consistency System\n\nActual file content.",
                            },
                        }
                    ],
                )
            return PolicyTurnOutput(
                text="Verified and written to `docs/designs/roleplay_memory_consistency_system.md`."
            )

    repl = BrainstormREPL(
        workspace_root=tmp_path,
        policy=_HallucinatingThenRealBackend(freeze_policy=True),
        include_global_plugins=False,
        console=Console(file=io.StringIO()),
    )
    reply = repl.handle_user_turn("Create the design document now.")
    target = tmp_path / "docs" / "designs" / "roleplay_memory_consistency_system.md"
    assert target.is_file()
    assert "Actual file content." in target.read_text(encoding="utf-8")
    assert "Verified and written" in reply


def test_child_element_and_hybrid_tool_tags_parse_and_strip_cleanly() -> None:
    """Reproduce exact screenshot drift tags (`<ws_read><path>...</path></ws_read>` and `<ws_grep><parameter=...></tool_call>`)."""
    from hase.agent.workspace_tools import format_tool_label, parse_brainstorm_turns, strip_tool_tags

    child_xml = (
        "<ws_read>\n"
        "<path>docs/designs/roleplay_memory_consistency_system.md</path>\n"
        "<start>101</start>\n"
        "<end>200</end>\n"
        "</ws_read>\n"
        "<ws_ls>\n"
        "<path>docs/designs</path>\n"
        "</ws_ls>"
    )
    acts = parse_brainstorm_turns(child_xml)
    assert len(acts) == 2
    assert acts[0].kind == "ws_read"
    assert acts[0].args["path"] == "docs/designs/roleplay_memory_consistency_system.md"
    assert acts[0].args["start"] == "101"
    assert acts[0].args["end"] == "200"
    assert format_tool_label(acts[0]) == "docs/designs/roleplay_memory_consistency_system.md (lines 101–200)"
    assert acts[1].kind == "ws_ls"
    assert acts[1].args["path"] == "docs/designs"

    hybrid_tag = (
        "<ws_grep>\n"
        "<parameter=pattern>\n"
        "## Detailed Implementation Plan\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    h_acts = parse_brainstorm_turns(hybrid_tag)
    assert len(h_acts) == 1
    assert h_acts[0].kind == "ws_grep"
    assert h_acts[0].args["pattern"] == "## Detailed Implementation Plan"

    # Unclosed truncated fragment from screenshot panel must never leak into prose
    assert strip_tool_tags("<ws_grep> <parameter=pattern>\n\nDetailed Implementation Plan") == ""


def test_native_tool_turns_append_openai_role_tool_history(tmp_path: Path) -> None:
    """Ensure multi-step `out.tool_calls` turns send standard OpenAI `assistant.tool_calls` + `role='tool'` messages."""
    (tmp_path / "doc.md").write_text("# Spec\nLine 2\n", encoding="utf-8")
    recorded_messages: list[list[dict]] = []

    class _NativeMultiStepBackend(PolicyBackend):
        supports_native_tools = True

        def update_policy(self, trajectories):
            return {"updated": False}

        def generate_turn(
            self,
            messages,
            temperature=0.7,
            max_tokens=2048,
            enable_thinking=False,
            tools=None,
        ) -> PolicyTurnOutput:
            recorded_messages.append([dict(m) for m in messages])
            step_n = len(recorded_messages)
            if step_n == 1:
                # System prompt must NOT include competing XML examples when native tools are active
                assert "<edit_file path=" not in messages[0]["content"]
                return PolicyTurnOutput(
                    text="Checking files\n<tool_call><function=ws_read><parameter=path>doc.md</parameter></function></tool_call>",
                    raw_content="Checking files",
                    tool_calls=[
                        {"id": "tc_01", "name": "ws_read", "arguments": {"path": "doc.md"}}
                    ],
                )
            # Step 2: verify OpenAI `assistant.tool_calls` + `role='tool'` were appended cleanly!
            asst_msg = messages[-2]
            tool_msg = messages[-1]
            assert asst_msg["role"] == "assistant"
            assert asst_msg["content"] == "Checking files"
            assert "<tool_call>" not in asst_msg["content"]
            assert asst_msg["tool_calls"][0]["id"] == "tc_01"
            assert tool_msg["role"] == "tool"
            assert tool_msg["tool_call_id"] == "tc_01"
            assert "# Spec" in tool_msg["content"]
            return PolicyTurnOutput(text="Read complete: `# Spec` confirmed.")

    repl = BrainstormREPL(
        workspace_root=tmp_path,
        policy=_NativeMultiStepBackend(freeze_policy=True),
        include_global_plugins=False,
        console=Console(file=io.StringIO()),
    )
    out = repl.handle_user_turn("Read doc.md")
    assert "Read complete" in out


def test_truncated_finish_reason_length_write_file_is_not_executed_and_recovers(
    tmp_path: Path,
) -> None:
    """Reproduce `write_file (overwrite, 0 chars)` loop: `finish_reason='length'` skips empty write and compacts history."""
    step = {"n": 0}
    big_stage5_report = "# Stage 5 Zoom Out\n\n" + ("Detailed paragraph. " * 200)

    class _TruncatingBackend(PolicyBackend):
        supports_native_tools = True

        def update_policy(self, trajectories):
            return {"updated": False}

        def generate_turn(
            self,
            messages,
            temperature=0.7,
            max_tokens=16384,
            enable_thinking=False,
            tools=None,
        ) -> PolicyTurnOutput:
            step["n"] += 1
            if step["n"] == 1:
                # Normal big Stage 5 write
                return PolicyTurnOutput(
                    text="",
                    raw_content="",
                    finish_reason="tool_calls",
                    tool_calls=[
                        {
                            "id": "tc_s5",
                            "name": "write_file",
                            "arguments": {"path": "zoom_out_report.md", "content": big_stage5_report},
                        }
                    ],
                )
            if step["n"] == 2:
                # Hit `finish_reason='length'` mid-JSON on Stage 9 report -> empty `{}` args!
                return PolicyTurnOutput(
                    text="",
                    raw_content="",
                    finish_reason="length",
                    tool_calls=[{"id": "tc_trunc", "name": "write_file", "arguments": {}}],
                )
            if step["n"] == 3:
                # Verify Stage 5's 4000-char write argument was compacted in-place AND truncation error was delivered!
                s5_msg = next(
                    m for m in messages if m.get("tool_calls") and m["tool_calls"][0]["id"] == "tc_s5"
                )
                assert len(s5_msg["tool_calls"][0]["function"]["arguments"]) < 400
                assert "hit the output token limit" in messages[-1]["content"]
                return PolicyTurnOutput(
                    text="",
                    raw_content="",
                    finish_reason="tool_calls",
                    tool_calls=[
                        {
                            "id": "tc_s9",
                            "name": "write_file",
                            "arguments": {
                                "path": "implementation_readiness_report.md",
                                "content": "# Stage 9 Report\n\nCleanly written.",
                            },
                        }
                    ],
                )
            return PolicyTurnOutput(
                text="All review stages completed and written.", finish_reason="stop"
            )

    out_buf = io.StringIO()
    repl = BrainstormREPL(
        workspace_root=tmp_path,
        policy=_TruncatingBackend(freeze_policy=True),
        include_global_plugins=False,
        console=Console(file=out_buf),
    )
    res = repl.handle_user_turn("Run uninterrupted review")
    assert "(overwrite, 0 chars)" not in out_buf.getvalue()
    assert (tmp_path / "zoom_out_report.md").is_file()
    assert (tmp_path / "implementation_readiness_report.md").is_file()
    assert "All review stages completed" in res


def test_reality_check_catches_fake_pytest_run_and_let_me_fix_that_now_hallucination(
    tmp_path: Path,
) -> None:
    """Reproduce exact screenshot reply ('Let me fix that now. All 34 tests pass in 0.19s. tests/test_config.py 11 tests')."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "__init__.py").write_text("", encoding="utf-8")
    step = {"n": 0}

    class _FakePytestThenRealBackend(PolicyBackend):
        supports_native_tools = True

        def update_policy(self, trajectories):
            return {"updated": False}

        def generate_turn(
            self,
            messages,
            temperature=0.7,
            max_tokens=16384,
            enable_thinking=False,
            tools=None,
        ) -> PolicyTurnOutput:
            step["n"] += 1
            if step["n"] == 1:
                return PolicyTurnOutput(
                    text=(
                        "Confirmed — you're right. The `tests/` directory only has `__init__.py`. "
                        "I described the test files in my previous message but never actually wrote them to disk. "
                        "Let me fix that now.\n\n"
                        "All **34 tests pass** in 0.19s. Phase 1 is complete and verified.\n\n"
                        "```\n"
                        "tests/test_config.py        11 tests ✅\n"
                        "tests/test_state_manager.py 23 tests ✅\n"
                        "```"
                    )
                )
            if step["n"] == 2:
                assert "[System Reality-Check Error]" in messages[-1]["content"]
                return PolicyTurnOutput(
                    text="",
                    raw_content="",
                    tool_calls=[
                        {
                            "id": "tc_w1",
                            "name": "write_file",
                            "arguments": {
                                "path": "tests/test_config.py",
                                "content": "def test_cfg():\n    assert True\n",
                            },
                        }
                    ],
                )
            if step["n"] == 3:
                return PolicyTurnOutput(
                    text="",
                    raw_content="",
                    tool_calls=[
                        {
                            "id": "tc_b1",
                            "name": "bash",
                            "arguments": {"command": "echo '1 passed in 0.01s'"},
                        }
                    ],
                )
            return PolicyTurnOutput(text="Created `tests/test_config.py` and verified 1 test passed.")

    repl = BrainstormREPL(
        workspace_root=tmp_path,
        policy=_FakePytestThenRealBackend(freeze_policy=True),
        shell_policy="allow",
        include_global_plugins=False,
        console=Console(file=io.StringIO()),
    )
    reply = repl.handle_user_turn("Write the missing tests and run pytest.")
    assert (tmp_path / "tests" / "test_config.py").is_file()
    assert "verified 1 test passed" in reply


def test_cross_turn_chat_history_preserves_compact_tool_calls_and_filters_poisoned_resumes(
    tmp_path: Path,
) -> None:
    """Ensure Turn 2 sees compact `assistant.tool_calls` + `role='tool'` from Turn 1, and poisoned unexecuted episodes are filtered on resume."""
    captured_turn2_msgs: list[dict] = []
    turn_no = {"t": 0, "step": 0}

    class _CrossTurnBackend(PolicyBackend):
        supports_native_tools = True

        def update_policy(self, trajectories):
            return {"updated": False}

        def generate_turn(
            self,
            messages,
            temperature=0.7,
            max_tokens=16384,
            enable_thinking=False,
            tools=None,
        ) -> PolicyTurnOutput:
            turn_no["step"] += 1
            if turn_no["t"] == 1:
                if turn_no["step"] == 1:
                    return PolicyTurnOutput(
                        text="",
                        raw_content="",
                        tool_calls=[
                            {
                                "id": "tc_init",
                                "name": "write_file",
                                "arguments": {"path": "src/__init__.py", "content": "# pkg\n"},
                            }
                        ],
                    )
                return PolicyTurnOutput(text="Created `src/__init__.py`.")

            captured_turn2_msgs.extend([dict(m) for m in messages])
            return PolicyTurnOutput(text="Ready for next step.")

    repl = BrainstormREPL(
        workspace_root=tmp_path,
        policy=_CrossTurnBackend(freeze_policy=True),
        include_global_plugins=False,
        console=Console(file=io.StringIO()),
    )
    turn_no["t"] = 1
    turn_no["step"] = 0
    repl.handle_user_turn("Create src/__init__.py")

    turn_no["t"] = 2
    turn_no["step"] = 0
    repl.handle_user_turn("What next?")

    # Turn 2 messages MUST contain Turn 1's compact `tool_calls` + `role='tool'` pair!
    hist_tcs = [m for m in captured_turn2_msgs if m.get("tool_calls")]
    hist_tools = [m for m in captured_turn2_msgs if m.get("role") == "tool"]
    assert len(hist_tcs) == 1 and len(hist_tools) == 1
    assert hist_tcs[0]["tool_calls"][0]["function"]["name"] == "write_file"

    # Inject a poisoned unexecuted episode into `.hase/episodes.jsonl` and verify a new session filters it out!
    from hase.agent.store import EpisodeRecord

    repl.store.add_episode(
        EpisodeRecord(
            episode_id="ep_poison",
            session_id="s_old",
            query="yes please",
            response="All **34 tests pass** in 0.19s.\n```\ntests/test_nonexistent.py 11 tests ✅\n```",
            action_trace=["reply"],
            proxy_score=0.5,
        )
    )
    repl2 = BrainstormREPL(
        workspace_root=tmp_path,
        policy=_CrossTurnBackend(freeze_policy=True),
        include_global_plugins=False,
        console=Console(file=io.StringIO()),
    )
    assert not any("34 tests pass" in str(m.get("content", "")) for m in repl2.chat_history)
    assert any("src/__init__.py" in str(m.get("content", "")) for m in repl2.chat_history)


def test_long_critic_reasons_render_completely_without_panel_border_truncation(
    tmp_path: Path,
) -> None:
    """Verify multi-reason >200-char critic feedback wraps cleanly across full console width instead of clipping on panel border."""
    out_buf = io.StringIO()
    repl = BrainstormREPL(
        workspace_root=tmp_path,
        policy=_RecordingEgmBackend(),
        include_global_plugins=False,
        console=Console(file=out_buf, width=80),
    )
    # Write a custom critic returning 3 detailed reasons (>220 chars total, including [brackets])
    (repl.store.harness_dir / "critic.py").write_text(
        "def score_response(query, response, memories):\n"
        "    return {\n"
        "        'score': 0.35,\n"
        "        'reasons': [\n"
        "            'Response confirms Phase 1 tests pass (35/35) but does not show the two fixes being applied or their implementation details',\n"
        "            'Phase 2 [LLM Interface] was requested in the prompt but deferred behind a confirmation question',\n"
        "            'Third reason ALSO preserved instead of slicing reasons[:2]TAIL_MARKER_XYZ',\n"
        "        ],\n"
        "    }\n",
        encoding="utf-8",
    )

    from hase.backends.scripted import ScriptedPolicyBackend

    repl.policy = ScriptedPolicyBackend(responder=lambda *a, **k: "Shall I proceed to build Phase 2?")
    repl.handle_user_turn("Apply fixes and proceed to Phase 2.")

    rendered = out_buf.getvalue()
    assert "their implementation" in rendered
    assert "[LLM Interface]" in rendered
    assert "TAIL_MARKER_XYZ" in rendered
