"""Unit tests for the interactive Self-Evolving HASE Brainstorming REPL (`hase-chat`)."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any

from rich.console import Console

from hase.agent.repl import BrainstormREPL
from hase.agent.store import MemoryEntry
from hase.agent.workspace_tools import AgentTurnAction, ProjectWorkspaceTools
from hase.backends.scripted import ScriptedPolicyBackend


def test_workspace_tools_path_jail_and_note_drafting(tmp_path: Path) -> None:
    (tmp_path / "arch.md").write_text("Line 1: Event bus\nLine 2: SQLite WAL\n", encoding="utf-8")
    dummy_policy = ScriptedPolicyBackend(responder=lambda _m, _s: "ok")
    repl = BrainstormREPL(
        workspace_root=tmp_path,
        policy=dummy_policy,
        console=Console(file=StringIO()),
    )
    tools = ProjectWorkspaceTools(repl.store)

    # Path traversal outside workspace is blocked
    escape = tools.execute(AgentTurnAction(kind="ws_read", args={"path": "../../etc/passwd"}))
    assert "not found" in escape.lower()

    # Writing notes into `.hase/` is blocked
    hase_write = tools.execute(
        AgentTurnAction(kind="write_note", args={"path": ".hase/hack.md"}, content="nope")
    )
    assert "PermissionError" in hase_write

    # Reading project file & writing Markdown note succeeds
    read_out = tools.execute(AgentTurnAction(kind="ws_read", args={"path": "arch.md"}))
    assert "SQLite WAL" in read_out

    save_out = tools.execute(
        AgentTurnAction(kind="write_note", args={"path": "roadmap.md"}, content="# v1 Plan")
    )
    assert "Saved note `notes/roadmap.md`" in save_out
    assert (tmp_path / "notes" / "roadmap.md").read_text(encoding="utf-8").strip() == "# v1 Plan"


def test_repl_natural_critique_fanout_evolve_and_rollback(tmp_path: Path) -> None:
    (tmp_path / "SPEC.md").write_text("Constraint: Must run offline in <50MB RAM.\n", encoding="utf-8")

    # Pre-seed 5 older memories so naive `memories[-3:]` misses memory #0!
    improved_critic = '''\
def score_response(query: str, response: str, memories: list[dict]) -> dict:
    text = (response or "").strip()
    if not text:
        return {"score": 0.0, "reasons": ["Empty"]}
    low = text.lower()
    if "synergy" in low or "blockchain" in low:
        return {"score": 0.15, "reasons": ["Generic buzzwords"]}
    score = 0.45
    if "trade-off" in low or "latency" in low or "wal" in low or "50mb" in low:
        score += 0.40
    if "-" in text:
        score += 0.10
    return {"score": min(1.0, round(score, 4)), "reasons": ["Concrete trade-offs"]}
'''

    improved_mem_tools = '''\
def build_memory_context(query: str, memories: list[dict]) -> str:
    if not memories:
        return "No memories."
    q_words = set(query.lower().split())
    scored = []
    for m in memories:
        c = m.get("content", "")
        overlap = len(q_words & set(c.lower().split()))
        bonus = 2 if m.get("kind") == "mistake" else 0
        scored.append((overlap + bonus, m))
    scored.sort(key=lambda x: x[0], reverse=True)
    return "\\n".join(f"- [{m['kind'].upper()}] {m['content']}" for _, m in scored[:8])
'''

    def scripted_responder(messages: list[dict[str, str]], _state: dict[str, Any]) -> str:
        sys_txt = messages[0]["content"]
        last_u = messages[-1]["content"]

        # 1. Critic repair stage inside BrainstormEvolver
        if "evolving your own evaluation harness (`critic.py`)" in sys_txt:
            if "Updated 'critic.py'" not in last_u:
                return f'<overwrite path="critic.py">\n{improved_critic}</overwrite>'
            return "<done/>"

        # 2. Guidance evolution stage inside BrainstormEvolver
        if "evolving your brainstorming guidance harness" in sys_txt:
            if "Updated 'memory_tools.py'" not in last_u:
                return f'<overwrite path="memory_tools.py">\n{improved_mem_tools}</overwrite>'
            return "<submit>- Concrete WAL trade-off under 50MB RAM budget with low latency.</submit>"

        # 3. Mistake distillation helper
        if "1-sentence brainstorming rule" in sys_txt:
            return "Avoid generic synergy buzzwords; ground designs in the 50MB RAM budget."

        # 4. Fanout candidate generation
        if "First-Principles Rethink" in sys_txt:
            return "- Memory-mapped ring buffer keeping RSS strictly under 50MB with clear latency trade-offs."
        if "Pragmatic & Minimalist" in sys_txt:
            # Verbose generic fluff (>60 words + bullets -> scores HIGH under naive seed critic!)
            fluff = " ".join(["synergy cloud blockchain pipeline"] * 20)
            return f"- {fluff}\n- More generic bullets."

        # 5. Normal turn: inspect SPEC.md first if asked about project constraints, else reply
        if "inspect spec" in last_u.lower() and "[Tool Output" not in last_u:
            return '<ws_read path="SPEC.md"/>'
        if "[Tool Output" in last_u:
            return "- Read `SPEC.md`: targeting <50MB RAM via SQLite WAL trade-off."

        # Initial flawed verbose turn to trigger natural critique
        fluff = " ".join(["generic synergy cloud platform"] * 22)
        return f"- {fluff}\n- Generic bullet list."

    buf = StringIO()
    policy = ScriptedPolicyBackend(responder=scripted_responder)
    repl = BrainstormREPL(
        workspace_root=tmp_path,
        policy=policy,
        default_fanout=2,
        console=Console(file=buf, force_terminal=False),
    )

    # Seed early memory #0 that naive `[-3:]` will drop once 4+ memories exist
    for idx in range(4):
        repl.store.add_memory(
            MemoryEntry(
                id=f"m_{idx}",
                kind="constraint" if idx > 0 else "mistake",
                content=f"Critical storage latency lesson_{idx} for SQLite indexing",
                query_context=f"SQLite indexing latency_{idx}",
            )
        )

    # Turn 1: Agent emits verbose generic fluff (seed critic overrates it >= 0.85!)
    repl.handle_user_turn("How should we design the local cache?")
    assert repl.last_episode is not None
    assert repl.last_episode.proxy_score >= 0.80

    # Turn 2: User naturally critiques the previous turn AND asks to inspect SPEC.md!
    repl.handle_user_turn("No, that's too generic and full of buzzwords! Please inspect spec first.")
    # Verify natural critique logged a mistake memory AND an overrated_mistake in M!
    mismatches = repl.store.list_mismatches()
    assert len(mismatches) == 1
    assert mismatches[0].kind == "overrated_mistake"

    # Turn 3: Run `/fanout 2` where Option 1 is verbose fluff (high seed critic) and Option 2 is concise 50MB ring buffer
    cands = repl.handle_fanout("2 Propose an event buffer")
    assert len(cands) == 2
    # Pick Option 2 -> triggers a pairwise_inversion mismatch!
    repl.handle_command("/pick 2 Much more concrete and respects 50MB RAM")
    assert len(repl.store.list_mismatches()) == 2

    # Turn 4: Run `/evolve`!
    repl.handle_command("/evolve")
    evolved_h = repl.store.load_harness()
    assert "synergy" in evolved_h.files["critic.py"]
    assert repl.evolver.measure_critic_agreement(evolved_h, repl.store.list_mismatches()) == 1.0
    assert "scored.sort" in evolved_h.files["memory_tools.py"]
    assert len(repl.store.load_priors()) >= 1

    # Turn 5: Verify `/rollback` cleanly restores previous harness snapshot
    repl.handle_command("/rollback")
    rolled_h = repl.store.load_harness()
    assert "showing last 3" in rolled_h.files["memory_tools.py"]


def test_multi_file_reads_never_leak_raw_ws_read_tag_on_budget_cap(tmp_path: Path) -> None:
    """Regression test for screenshot bug: hitting `max_tool_steps` must synthesize prose, never print `<ws_read .../>`."""
    for name in ("IDEA.md", "RESULTS.md", "SPEC.md"):
        (tmp_path / name).write_text(f"# {name}\nKey metric = 42\n", encoding="utf-8")
    (tmp_path / "fractal_gpt2.py").write_text(
        "\n".join(f"line_{i} = {i}" for i in range(1, 260)) + "\n", encoding="utf-8"
    )

    def stubborn_reader(messages: list[dict[str, str]], state: dict[str, Any]) -> str:
        c = state["turn_calls"]
        if c == 0:
            # Batched multi-read in one turn!
            return '<ws_read path="IDEA.md"/>\n<ws_read path="RESULTS.md"/>'
        if c == 1:
            return '<ws_read path="fractal_gpt2.py" start="1" end="150"/>'
        if c == 2:
            # Even when told budget is reached, stubbornly tries one more <ws_read>!
            return '<ws_read path="fractal_gpt2.py" start="151" end="260"/>'
        return "## Complete Project Analysis\nRead all 259 lines of `fractal_gpt2.py` plus `IDEA.md` and `RESULTS.md`."

    pol = ScriptedPolicyBackend(responder=stubborn_reader)
    repl = BrainstormREPL(
        workspace_root=tmp_path,
        policy=pol,
        max_tool_steps=2,
        console=Console(file=StringIO()),
    )
    reply = repl.handle_user_turn("can you analyse again the content of this project?")
    assert "<ws_read" not in reply
    assert "Complete Project Analysis" in reply
