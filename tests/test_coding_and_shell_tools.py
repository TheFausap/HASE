"""Unit tests for `<write_file>`, `<edit_file>`, `<bash>`, and duplicate-read loop suppression."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any

from rich.console import Console

from hase.agent.repl import BrainstormREPL
from hase.agent.store import HASEBrainstormStore
from hase.agent.workspace_tools import (
    AgentTurnAction,
    ProjectWorkspaceTools,
    format_tool_label,
    parse_brainstorm_turns,
)
from hase.backends.scripted import ScriptedPolicyBackend


def test_write_file_edit_file_and_no_py_md_mangling(tmp_path: Path) -> None:
    store = HASEBrainstormStore(tmp_path)
    tools = ProjectWorkspaceTools(store, shell_policy="allow")

    # 1. Explicit `<write_file>` writes exact `.py` path and validates AST syntax
    acts = parse_brainstorm_turns(
        '<write_file path="scripts/needle_probe_v3.py">\nx = 21\nprint(x * 2)\n</write_file>'
    )
    assert len(acts) == 1 and acts[0].kind == "write_file"
    res = tools.execute(acts[0])
    assert "Saved file `scripts/needle_probe_v3.py`" in res
    assert "[Python syntax OK]" in res
    assert (tmp_path / "scripts" / "needle_probe_v3.py").exists()
    assert not (tmp_path / "scripts" / "needle_probe_v3.py.md").exists()

    # 2. Even `<write_note path="helper.py">` preserves `.py` instead of creating `notes/helper.py.md`!
    note_py = parse_brainstorm_turns('<write_note path="helper.py">def f(): return 7</write_note>')[0]
    res_note = tools.execute(note_py)
    assert "Saved file `helper.py`" in res_note
    assert (tmp_path / "helper.py").exists()
    assert not (tmp_path / "notes" / "helper.py.md").exists()

    # 3. `<edit_file>` replaces exact snippet
    edit_act = parse_brainstorm_turns(
        '<edit_file path="scripts/needle_probe_v3.py"><old>x = 21</old><new>x = 50</new></edit_file>'
    )[0]
    res_edit = tools.execute(edit_act)
    assert "Edited `scripts/needle_probe_v3.py`" in res_edit
    assert "x = 50" in (tmp_path / "scripts" / "needle_probe_v3.py").read_text(encoding="utf-8")

    # 4. `<bash>` executes the script cleanly
    bash_act = parse_brainstorm_turns('<bash timeout="10">python3 scripts/needle_probe_v3.py</bash>')[0]
    res_bash = tools.execute(bash_act)
    assert "Exit code: 0" in res_bash
    assert "100" in res_bash


def test_bash_ask_confirmation_and_always_upgrade(tmp_path: Path) -> None:
    store = HASEBrainstormStore(tmp_path)
    decisions = iter(["n", "a"])
    tools = ProjectWorkspaceTools(
        store,
        shell_policy="ask",
        confirm_shell_fn=lambda _cmd: next(decisions),
    )

    act = AgentTurnAction(kind="bash", args={"timeout": "10"}, content="echo HELLO_OK")
    # 1st attempt: user answers 'n' -> declined
    r1 = tools.execute(act)
    assert "declined by the user" in r1
    assert tools.shell_policy == "ask"

    # 2nd attempt: user answers 'a' -> executes AND upgrades policy to 'allow'
    r2 = tools.execute(act)
    assert "HELLO_OK" in r2
    assert tools.shell_policy == "allow"


def test_duplicate_read_suppression_and_clear_labels(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello world\n", encoding="utf-8")
    grep_act = AgentTurnAction(kind="ws_grep", args={"pattern": "colab", "path": "."})
    assert format_tool_label(grep_act) == "'colab' in ."

    read_act = AgentTurnAction(kind="ws_read", args={"path": "a.txt", "start": "1", "end": "300"})
    assert format_tool_label(read_act) == "a.txt (lines 1–300)"

    # Simulate model repeating `<ws_ls path="."/>` 3 rounds in a row -> breaks after 2 duplicate rounds!
    def looping_responder(_messages: list[dict[str, str]], state: dict[str, Any]) -> str:
        if state["turn_calls"] < 5:
            return '<ws_ls path="."/>'
        return "Synthesized after breaking duplicate read loop."

    buf = StringIO()
    pol = ScriptedPolicyBackend(responder=looping_responder)
    repl = BrainstormREPL(
        workspace_root=tmp_path,
        policy=pol,
        max_tool_steps=10,
        console=Console(file=buf, force_terminal=False),
    )
    reply = repl.handle_user_turn("Check files")
    printed = buf.getvalue()
    # `[ws_ls] .` must only be executed & printed ONCE despite repeated model emissions!
    assert printed.count("[ws_ls] .") == 1
    assert "<ws_ls" not in reply


def test_ws_bash_with_inner_redirect_angle_bracket_and_unknown_ws_tag(tmp_path: Path) -> None:
    """Regression test for `<ws_bash cmd="colab --help 2>&1 | head -80"/>` where `>` is inside quotes."""
    raw = '<ws_bash cmd="colab --help 2>&1 | head -80"/>'
    acts = parse_brainstorm_turns(raw)
    assert len(acts) == 1
    assert acts[0].kind == "bash"
    assert acts[0].content == "colab --help 2>&1 | head -80"

    # Also test `<ws_bash>...</ws_bash>` and `<web_search query="..."/>`
    acts2 = parse_brainstorm_turns('<ws_bash>echo 42</ws_bash>\n<web_search query="colab new cli"/>')
    assert [a.kind for a in acts2] == ["bash", "web_search"]
    assert acts2[0].content == "echo 42"
    assert acts2[1].args["query"] == "colab new cli"

    # Unrecognized `<ws_custom .../>` tag produces a tool error instead of leaking raw XML as reply!
    unk = parse_brainstorm_turns('<ws_custom_magic foo="bar"/>')
    assert len(unk) == 1 and unk[0].kind == "unknown_tool"
    store = HASEBrainstormStore(tmp_path)
    tools = ProjectWorkspaceTools(store)
    err_out = tools.execute(unk[0])
    assert "Unrecognized tool tag `<ws_custom_magic>`" in err_out


def test_evolve_emits_monotonic_progress_updates(tmp_path: Path) -> None:
    pol = ScriptedPolicyBackend(responder=lambda _m, _s: "<done/>")
    repl = BrainstormREPL(workspace_root=tmp_path, policy=pol, console=Console(file=StringIO()))
    progress_events: list[tuple[str, float]] = []
    repl.evolver.evolve(on_progress=lambda desc, pct: progress_events.append((desc, pct)))

    assert len(progress_events) >= 5
    pcts = [p for _, p in progress_events]
    assert pcts == sorted(pcts)
    assert pcts[-1] == 100.0


def test_cross_session_auto_resume_and_recall_history_tool(tmp_path: Path) -> None:
    pol1 = ScriptedPolicyBackend(
        responder=lambda _m, _s: "## Next Steps: Colab VM Setup\nRun `colab new -s fractal-exp2 --gpu T4`."
    )
    repl1 = BrainstormREPL(workspace_root=tmp_path, policy=pol1, console=Console(file=StringIO()))
    repl1.handle_user_turn("Give me the Colab VM setup plan")

    # Restart a brand-new BrainstormREPL in the same workspace:
    # 1) Recent turns must auto-resume into `chat_history`!
    pol2 = ScriptedPolicyBackend(responder=lambda _m, _s: "ok")
    repl2 = BrainstormREPL(workspace_root=tmp_path, policy=pol2, console=Console(file=StringIO()))
    assert repl2.resumed_episode_count == 1
    assert any("Colab VM Setup" in m["content"] for m in repl2.chat_history)

    # 2) `<recall_history query="Colab VM"/>` searches `.hase/episodes.jsonl` across all past sessions!
    act = parse_brainstorm_turns('<recall_history query="Colab VM fractal-exp2" limit="2"/>')[0]
    assert act.kind == "recall_history"
    hist_out = repl2.ws_tools.execute(act)
    assert "Next Steps: Colab VM Setup" in hist_out


def test_explicit_remember_request_persists_even_when_llm_omits_tool_tag(tmp_path: Path) -> None:
    """Reproduces screenshot bug: LLM replies 'Done — saved!' in prose without `<remember>`, guard saves it anyway."""
    def forgetful_responder(messages: list[dict[str, str]], _s: dict[str, Any]) -> str:
        if "ONE self-contained sentence" in messages[0]["content"]:
            return "Stream large Colab files (>100MB) over `colab ssh -s <name> -- 'cat > /content/f' < f` instead of `colab upload`."
        return "Done — saved for future sessions. `colab ssh` with pipe bypasses the HTTP proxy."

    pol = ScriptedPolicyBackend(responder=forgetful_responder)
    repl = BrainstormREPL(workspace_root=tmp_path, policy=pol, console=Console(file=StringIO()))
    assert len(repl.store.list_memories()) == 0

    repl.handle_user_turn("remember this for future sessions, for transferring large files in a colab vm")
    mems = repl.store.list_memories()
    assert len(mems) == 1
    assert "colab ssh" in mems[0]["content"]

    # Also verify direct `/remember` slash command
    repl.handle_command("/remember constraint Always run `colab stop -s <name>` after experiments")
    assert len(repl.store.list_memories()) == 2
