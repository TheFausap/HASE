"""Unit tests for multi-line copy/paste (bracketed & burst), manual newlines, `/paste`, and slash disambiguation."""

from __future__ import annotations

import io
from pathlib import Path

from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from hase.agent.repl import (
    BrainstormREPL,
    _SlashCommandCompleter,
    build_multiline_prompt_session,
    is_slash_command_input,
)
from hase.backends.scripted import ScriptedPolicyBackend


def test_bracketed_multiline_paste_submits_as_single_message(tmp_path: Path) -> None:
    hist = tmp_path / "prompt_history"
    with create_pipe_input() as pipe_in:
        session = build_multiline_prompt_session(
            history_path=hist, input_obj=pipe_in, output_obj=DummyOutput()
        )
        # Simulate pasting a multi-line traceback via terminal Bracketed Paste (\x1b[200~ ... \x1b[201~),
        # appending a question on the last line, and pressing Enter (\r) ONCE.
        pasted = (
            "\x1b[200~"
            "Traceback (most recent call last):\r\n"
            '  File "/opt/home/probe.py", line 12\r\n'
            "    SSLEOFError: EOF occurred in violation of protocol\r\n"
            "\x1b[201~"
            "Why did this upload fail?\r"
        )
        pipe_in.send_text(pasted)
        result = session.prompt("you> ")

    assert "Traceback (most recent call last):" in result
    assert "SSLEOFError: EOF occurred in violation of protocol" in result
    assert result.endswith("Why did this upload fail?")
    assert result.count("\n") == 3


def test_non_bracketed_burst_paste_coalesces_into_single_turn(tmp_path: Path) -> None:
    hist = tmp_path / "prompt_history"
    with create_pipe_input() as pipe_in:
        session = build_multiline_prompt_session(
            history_path=hist, input_obj=pipe_in, output_obj=DummyOutput()
        )
        # Simulate a terminal/SSH multiplexer WITHOUT bracketed paste blasting raw CR-separated lines at once
        pipe_in.send_text("def add(a, b):\r    return a + b\rprint(add(2, 3))\r")
        result = session.prompt("you> ")

    assert result == "def add(a, b):\n    return a + b\nprint(add(2, 3))"


def test_backslash_ctrl_j_alt_enter_and_triple_quotes(tmp_path: Path) -> None:
    hist = tmp_path / "prompt_history"
    with create_pipe_input() as pipe_in:
        session = build_multiline_prompt_session(
            history_path=hist, input_obj=pipe_in, output_obj=DummyOutput()
        )
        # Trailing `\` + Enter (\r), Ctrl+J (\n), and Alt+Enter (\x1b\r) all insert newlines; final \r submits
        pipe_in.send_text("first line\\\rsecond line\nthird line\x1b\rfourth line\r")
        res1 = session.prompt("you> ")

        # Triple-quoted block allows normal Enter (\r) newlines until closing `"""` + Enter (\r)
        pipe_in.send_text('"""\rstep 1: colab new\rstep 2: colab ssh\r"""\r')
        repl = BrainstormREPL(
            workspace_root=tmp_path,
            policy=ScriptedPolicyBackend(responder=lambda *a, **k: "ok"),
            console=Console(file=io.StringIO()),
        )
        res2 = repl._read_interactive_input(session)

    assert res1 == "first line\nsecond line\nthird line\nfourth line"
    assert res2 == "step 1: colab new\nstep 2: colab ssh"


def test_slash_command_disambiguation_and_completer() -> None:
    assert is_slash_command_input("/evolve") is True
    assert is_slash_command_input("/paste") is True
    assert is_slash_command_input("/fanout 3 test idea") is True

    # Pasted Unix paths, API routes, and code comments must NOT be hijacked as unknown slash commands
    assert is_slash_command_input("/opt/workspace/project/needle_probe_v3.py:12") is False
    assert is_slash_command_input("/api/contents/content/A_fractal.eqx?authuser=0") is False
    assert is_slash_command_input("// C-style comment pasted from file") is False
    assert is_slash_command_input("/* block comment */") is False

    comp = _SlashCommandCompleter()
    slash_hits = [c.text for c in comp.get_completions(Document("/pa", 3), None)]
    assert "/paste" in slash_hits
    assert list(comp.get_completions(Document("/opt/home/file", 14), None)) == []
    assert list(comp.get_completions(Document("check /evolve", 13), None)) == []


def test_explicit_paste_command_block_reader(tmp_path: Path) -> None:
    buf = io.StringIO()
    repl = BrainstormREPL(
        workspace_root=tmp_path,
        policy=ScriptedPolicyBackend(responder=lambda *a, **k: "ok"),
        console=Console(file=buf),
    )
    fake_stdin = io.StringIO("line alpha\n\nline beta\nEND\ntrailing ignored\n")
    captured = repl._read_explicit_paste_block(input_stream=fake_stdin)
    assert captured == "line alpha\n\nline beta"
