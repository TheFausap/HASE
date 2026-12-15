"""Project-aware workspace read/write, editing, web-reference, note-drafting, and shell tools."""

from __future__ import annotations

import ast
import html
import json
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote_plus, unquote

import requests

from hase.agent.store import HASEBrainstormStore, MemoryEntry

IGNORED_DIRS = {".git", ".venv", ".hase", "__pycache__", ".pytest_cache", "node_modules", ".mypy_cache"}
PROTECTED_WRITE_DIRS = {".git", ".hase", ".venv"}
CODE_EXTENSIONS = {
    ".py", ".sh", ".bash", ".json", ".jsonl", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".sql", ".js", ".ts", ".c", ".cpp", ".h", ".hpp", ".rs", ".go",
}
MAX_READ_LINES = 600
MAX_FILE_BYTES = 1_000_000
MAX_BASH_TIMEOUT = 600

# Matches XML attribute region safely even when `>` appears inside quotes (e.g. `cmd="foo 2>&1"`)
_ATTR_BLOB = r'(?:[^>"\']|"[^"]*"|\'[^\']*\')*'

TOOL_ALIASES: dict[str, str] = {
    "ws_ls": "ws_ls",
    "ls": "ws_ls",
    "ws_read": "ws_read",
    "read_file": "ws_read",
    "ws_grep": "ws_grep",
    "grep": "ws_grep",
    "write_file": "write_file",
    "ws_write": "write_file",
    "ws_write_file": "write_file",
    "edit_file": "edit_file",
    "ws_edit": "edit_file",
    "ws_edit_file": "edit_file",
    "bash": "bash",
    "ws_bash": "bash",
    "shell": "bash",
    "ws_shell": "bash",
    "sh": "bash",
    "run_command": "bash",
    "ws_run": "bash",
    "ws_exec": "bash",
    "web_search": "web_search",
    "ws_web_search": "web_search",
    "search_web": "web_search",
    "web_fetch": "web_fetch",
    "ws_fetch": "web_fetch",
    "ws_web_fetch": "web_fetch",
    "fetch_url": "web_fetch",
    "write_note": "write_note",
    "ws_note": "write_note",
    "recall_history": "recall_history",
    "ws_history": "recall_history",
    "search_history": "recall_history",
    "remember": "remember",
    "ws_remember": "remember",
    "invoke_subagent": "invoke_subagent",
    "spawn_agent": "invoke_subagent",
    "subagent": "invoke_subagent",
    "ws_subagent": "invoke_subagent",
    "ask_question": "ask_question",
    "ws_ask": "ask_question",
    "ask_user": "ask_question",
    "latent_collaborate": "latent_collaborate",
    "latent_mas": "latent_collaborate",
    "ws_latent": "latent_collaborate",
}


BRAINSTORM_TOOL_INSTRUCTIONS = """\
Workspace, Shell & Web Reference Tools (emit tool tags to inspect/write files, run commands, or check online docs before answering; once done, write your Markdown response directly without tool tags):

1. List project directory contents:
   <ws_ls path="."/>

2. Read a project file (1-based line range, up to 400 lines per call):
   <ws_read path="README.md" start="1" end="300"/>

3. Search text across project files:
   <ws_grep pattern="REGEX_OR_TERM" path="OPTIONAL_SUBPATH"/>

4. Write or overwrite ANY workspace file (`.py`, `.sh`, `.json`, `.md`, etc.):
   <write_file path="scripts/probe.py" mode="overwrite">
   ...full file content...
   </write_file>

5. Edit an existing workspace file by exact snippet replacement:
   <edit_file path="scripts/probe.py">
   <old>...exact existing lines...</old>
   <new>...replacement lines...</new>
   </edit_file>

6. Run a shell / CLI command (supports both `<bash>cmd</bash>` and `<ws_bash cmd="..."/>`):
   <bash timeout="120">colab --help 2>&1 | head -n 80</bash>

7. Search online documentation / web references:
   <web_search query="google colab cli reference commands"/>

8. Fetch and read a specific documentation URL:
   <web_fetch url="https://..."/>

9. Draft or append to a Markdown note under `notes/`:
   <write_note path="notes/architecture_ideas.md" mode="overwrite">
   # Title
   ...markdown content...
   </write_note>

10. Search or retrieve past conversation turns/responses from `.hase/episodes.jsonl` across prior sessions:
    <recall_history query="Colab VM Setup needle_probe_v3" limit="3"/>

11. Record a durable user constraint, preference, or insight for future sessions:
    <remember kind="preference">User runs GPU jobs via `colab new -s <name> --gpu T4`.</remember>

12. Spawn a fresh-context, read-only subagent (e.g. an EGM Goldfish reviewer persona; emit multiple `<invoke_subagent>` tags in one response to run them in PARALLEL):
    <invoke_subagent name="egm-zoom-out" role="Skeptical Architect">
    Mode: REVIEW
    TargetFile: design_draft.md
    Evaluate the target document against the Zoom-Out Standard.
    </invoke_subagent>

13. Present a single-select interactive gate to the user (always write your visible chat summary/link BEFORE this tag):
    <ask_question question="How would you like to proceed?">
    <option>Approve section and proceed to next section</option>
    <option>Request revisions</option>
    </ask_question>

14. Run LatentMAS continuous hidden-state + KV-cache multi-agent collaboration on the `:9101` PyTorch worker (`mode="sequential"` for `Planner->Critic->Refiner->Judger` or `mode="hierarchical"` for isolated specialist latent thoughts spliced into `Judger`):
    <latent_collaborate mode="sequential" latent_steps="16">
    Derive the optimal design trade-offs and edge-case invariants for...
    </latent_collaborate>

IMPORTANT: Do NOT repeat identical `<ws_ls>`, `<ws_read>`, or `<ws_grep>` calls you already ran in this turn.
"""

GOLDFISH_READONLY_TOOL_INSTRUCTIONS = """\
Read-Only Goldfish Subagent Tools (you operate in a fresh, isolated read-only context with NO file-writing, editing, shell, or subagent-spawning tools):

1. List directory contents:
   <ws_ls path="."/>

2. Read a workspace or plugin-standard file (1-based line range, up to 400 lines per call):
   <ws_read path="design_draft.md" start="1" end="300"/>

3. Search text across project files:
   <ws_grep pattern="REGEX_OR_TERM" path="OPTIONAL_SUBPATH"/>

Once you finish reading the target document, standards, and relevant source code, output your complete Markdown audit report directly with zero XML tool tags.
"""

NATIVE_ELEPHANT_TOOL_INSTRUCTIONS = """\
=== Registered Workspace, Shell & Subagent Tools ===
Invoke tools using your native function/tool-calling mechanism (NEVER invent custom `<ws_...>` or `<path>` XML tags inside normal prose):
- `ws_ls(path=".")`: List directory contents.
- `ws_read(path, start=1, end=500)`: Read up to 600 lines per call from workspace or active plugin files.
- `ws_grep(pattern, path="")`: Search text/regex across workspace or plugin files.
- `write_file(path, content, mode="overwrite")`: Create, overwrite, or append to a file on disk inside the workspace.
- `edit_file(path, old, new)`: Replace exact snippet `old` with `new` in an existing workspace file.
- `bash(command, timeout=120)`: Execute a shell command in the workspace root.
- `web_search(query)` / `web_fetch(url)`: Search or fetch online documentation.
- `write_note(path, content, mode="overwrite")`: Save a Markdown note under `notes/`.
- `recall_history(query, limit=3)` / `remember(kind, content)`: Search prior episodes or store durable cross-session memories.
- `invoke_subagent(name, role, prompt)`: Spawn a fresh-context, strictly read-only Goldfish subagent (call multiple times in one turn to execute reviewers in parallel).
- `latent_collaborate(query, mode="sequential", latent_steps=16, context="")`: Run LatentMAS continuous hidden-state + KV-cache multi-agent deliberation on the `:9101` PyTorch worker (`sequential` or `hierarchical`).
- `ask_question(question, options)` (or `questions=[...]`): Present a single-select interactive gate to the user.

IMPORTANT: Do NOT repeat identical `ws_ls`, `ws_read`, or `ws_grep` calls already executed in this turn. Once tool calls are complete, write your plain Markdown response directly.
"""

NATIVE_GOLDFISH_TOOL_INSTRUCTIONS = """\
=== Registered Read-Only Goldfish Tools ===
You operate in a fresh, isolated read-only context. Invoke ONLY the provided native read tools (`ws_ls`, `ws_read`, `ws_grep`) via function calling — do NOT emit raw XML tool tags in prose, and do NOT attempt file writes, shell commands, or subagent delegation. Once you finish reading, output your complete Markdown audit report directly.
"""

# Native OpenAI function-calling tool schemas for vLLM / Qwen3 / Qwen4 (`--tool-call-parser`)
OPENAI_GOLDFISH_READONLY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "ws_ls",
            "description": "List directory contents in the workspace or active plugin directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative or absolute directory path to list (default '.').",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ws_read",
            "description": "Read lines from a workspace or plugin-bundled file (up to 600 lines per call).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read."},
                    "start": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end": {"type": "integer", "description": "1-based end line (default 500)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ws_grep",
            "description": "Search for a regex or text pattern across workspace or plugin files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or substring pattern."},
                    "path": {"type": "string", "description": "Optional subpath to narrow search."},
                },
                "required": ["pattern"],
            },
        },
    },
]

OPENAI_ELEPHANT_TOOLS: list[dict[str, Any]] = [
    *OPENAI_GOLDFISH_READONLY_TOOLS,
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create, overwrite, or append to a file on disk inside the workspace (creates parent directories automatically).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace file path (e.g. 'concepts_brief.md', 'design_draft.md', 'docs/designs/spec.md').",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full text content to write to the file.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["overwrite", "append"],
                        "description": "Write mode (default 'overwrite').",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit an existing workspace file on disk by replacing an exact snippet `old` with `new`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace file path to modify."},
                    "old": {"type": "string", "description": "Exact existing text to replace."},
                    "new": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command in the workspace root directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command line to run."},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 120)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search online documentation and web references.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query string."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch and read a specific HTTP/HTTPS URL.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "Full HTTP/HTTPS URL."}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_note",
            "description": "Save or append a Markdown note under `notes/` in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Note filename or relative path."},
                    "content": {"type": "string", "description": "Markdown content."},
                    "mode": {"type": "string", "enum": ["overwrite", "append"]},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_history",
            "description": "Search past conversation turns stored in `.hase/episodes.jsonl`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords to search."},
                    "limit": {"type": "integer", "description": "Max results (default 3)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": "Persist a durable user preference, constraint, mistake lesson, or insight across sessions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["preference", "constraint", "mistake", "insight"],
                    },
                    "content": {"type": "string", "description": "Lesson or preference text."},
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "invoke_subagent",
            "description": "Spawn a fresh-context, strictly read-only subagent (e.g. an EGM Goldfish reviewer persona). Emit multiple tool calls in one turn to run reviewers in parallel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Registered persona name (e.g. 'egm-zoom-out', 'egm-design', 'egm-comprehension', 'egm-codebase-details', 'egm-implementation-readiness', 'egm-inventive-catalyst', 'egm-structural', 'egm-style').",
                    },
                    "role": {
                        "type": "string",
                        "description": "Role title for this subagent invocation.",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Complete task prompt for the isolated Goldfish subagent.",
                    },
                },
                "required": ["name", "prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_question",
            "description": "Present an interactive single-select gate to the user (always emit visible chat text explaining context/file path alongside or before this gate).",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Single-select question prompt."},
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ordered choices to present to the user.",
                    },
                    "questions": {
                        "type": "array",
                        "description": "Optional EGM-compatible `[{question, options, is_multi_select}]` list.",
                        "items": {"type": "object"},
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "latent_collaborate",
            "description": "Run LatentMAS continuous hidden-state + layer-wise KV-cache multi-agent collaboration on the PyTorch worker (`sequential`: Planner->Critic->Refiner->Judger; `hierarchical`: isolated specialists spliced into Judger) and return the synthesized reasoning.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Problem, math/code question, or architecture decision for the latent multi-agent team.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["sequential", "hierarchical"],
                        "description": "Latent collaboration topology ('sequential' or 'hierarchical', default 'sequential').",
                    },
                    "latent_steps": {
                        "type": "integer",
                        "description": "Continuous auto-regressive latent thought steps m per upstream agent (default 16).",
                    },
                    "context": {
                        "type": "string",
                        "description": "Optional workspace snippet or constraints context.",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


@dataclass
class AgentTurnAction:
    """Parsed turn action during interactive brainstorming/coding."""

    kind: str
    args: dict[str, str]
    content: str = ""

    @property
    def is_pure_read(self) -> bool:
        return self.kind in {"ws_ls", "ws_read", "ws_grep", "web_search", "web_fetch", "recall_history"}

    @property
    def is_mutating(self) -> bool:
        return self.kind in {"write_file", "edit_file", "write_note", "bash"}


def format_tool_label(action: AgentTurnAction) -> str:
    """Format a clear, informative 1-line summary for REPL display."""
    k = action.kind
    a = action.args
    if k == "ws_ls":
        return a.get("path") or "."
    if k == "ws_read":
        p = a.get("path", "")
        s = a.get("start", "1")
        e = a.get("end", "300")
        return f"{p} (lines {s}–{e})"
    if k == "ws_grep":
        pat = a.get("pattern", "")
        sub = a.get("path") or "."
        return f"{pat!r} in {sub}"
    if k in {"write_file", "write_note"}:
        p = a.get("path", "")
        mode = a.get("mode", "overwrite")
        return f"{p} ({mode}, {len(action.content)} chars)"
    if k == "edit_file":
        return a.get("path", "")
    if k == "bash":
        cmd_one_line = " ".join(action.content.strip().split())
        return cmd_one_line[:90] + ("…" if len(cmd_one_line) > 90 else "")
    if k == "web_search":
        return repr(a.get("query", "") or action.content[:70])
    if k == "web_fetch":
        return a.get("url", "") or action.content[:80]
    if k == "recall_history":
        return f"query={a.get('query', '')!r} (limit={a.get('limit', '3')})"
    if k == "remember":
        return f"{a.get('kind', 'insight')}: {action.content[:70]}"
    if k == "invoke_subagent":
        name = a.get("name", "research")
        role = a.get("role", "")
        return f"{name}" + (f" ({role})" if role and role != name else "")
    if k == "ask_question":
        q = " ".join(a.get("question", "").split())
        return q[:85] + ("…" if len(q) > 85 else "")
    if k == "latent_collaborate":
        mode = a.get("mode", "sequential")
        steps = a.get("latent_steps", "16")
        q = " ".join((action.content or a.get("query", "")).split())
        q_short = q[:65] + ("…" if len(q) > 65 else "")
        return f"mode={mode}, steps={steps}: {q_short}"
    if k == "unknown_tool":
        return a.get("raw_tag", "?")
    return ""


def read_cache_key(action: AgentTurnAction) -> str | None:
    """Return canonical deduplication key for pure read actions, or None for mutating tools."""
    if not action.is_pure_read:
        return None
    if action.kind == "ws_ls":
        norm_p = (action.args.get("path") or ".").rstrip("/") or "."
        return f"ws_ls:{norm_p}"
    if action.kind == "ws_read":
        norm_p = (action.args.get("path") or "").strip()
        s = action.args.get("start") or "1"
        e = action.args.get("end") or "300"
        return f"ws_read:{norm_p}:{s}:{e}"
    if action.kind == "ws_grep":
        pat = action.args.get("pattern") or ""
        norm_p = (action.args.get("path") or ".").rstrip("/") or "."
        return f"ws_grep:{pat}:{norm_p}"
    if action.kind == "web_search":
        return f"web_search:{action.args.get('query', '')}"
    if action.kind == "web_fetch":
        return f"web_fetch:{action.args.get('url', '')}"
    if action.kind == "recall_history":
        return f"recall_history:{action.args.get('query', '')}:{action.args.get('limit', '3')}"
    return None


def _clean_think_blocks(raw_text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


def _strip_outer_newlines(text: str) -> str:
    if text.startswith("\n"):
        text = text[1:]
    if text.endswith("\n"):
        text = text[:-1]
    return text


def _parse_xml_attrs(attr_blob: str) -> dict[str, str]:
    """Extract `key="val"` or `key='val'` pairs safely with HTML entity unescaping."""
    attrs: dict[str, str] = {}
    for m in re.finditer(r'([a-zA-Z0-9_-]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')', attr_blob):
        k = m.group(1).strip().lower()
        v = m.group(2) if m.group(2) is not None else (m.group(3) or "")
        attrs[k] = html.unescape(v)
    return attrs


_CHILD_PARAM_NAMES = (
    "path",
    "file",
    "start",
    "start_line",
    "end",
    "end_line",
    "pattern",
    "query",
    "q",
    "url",
    "href",
    "mode",
    "timeout",
    "cmd",
    "command",
    "script",
    "limit",
    "n",
    "kind",
    "name",
    "typename",
    "type_name",
    "type",
    "persona",
    "agent",
    "role",
    "prompt",
    "task",
    "question",
    "questions",
    "options",
    "latent_steps",
    "steps",
    "context",
)


def _extract_nested_body_params(
    canonical: str, attrs: dict[str, str], body: str
) -> tuple[dict[str, str], str]:
    """Extract `<parameter=k>v</parameter>` or `<k>v</k>` child elements when an LLM emits nested XML tags."""
    if not body or "<" not in body:
        return attrs, body

    merged = dict(attrs)
    remaining = body

    # Guard `write_file` / `write_note`: when `path` is already set in `attrs`, `body` is literal file content!
    if canonical in {"write_file", "write_note"} and (merged.get("path") or merged.get("file")):
        return merged, remaining

    # 1. Extract `<parameter=KEY>VAL</parameter>` (hybrid Qwen + XML tag drift)
    if "<parameter=" in remaining.lower():
        for pm in re.finditer(
            r"<parameter=([a-zA-Z0-9_-]+)>\s*(.*?)\s*(?:</parameter>|(?=<parameter=|</function>|</tool_call>|$))",
            remaining,
            flags=re.DOTALL | re.IGNORECASE,
        ):
            k = pm.group(1).strip().lower()
            v = pm.group(2).strip()
            if k == "content":
                remaining = v
            elif k not in merged:
                merged[k] = v
        if "content" not in merged:
            remaining = re.sub(
                r"<parameter=[a-zA-Z0-9_-]+>.*?(?:</parameter>|(?=<parameter=|</function>|</tool_call>|$))",
                "",
                remaining,
                flags=re.DOTALL | re.IGNORECASE,
            )
        remaining = re.sub(r"</?(?:function|tool_call)\b[^>]*>", "", remaining, flags=re.IGNORECASE).strip()

    # 2. Extract `<key>val</key>` child elements (e.g. `<ws_read><path>foo.md</path><start>1</start></ws_read>`)
    # Guard `write_file` / `write_note` so legitimate HTML/XML inside file content is untouched unless `path` is missing!
    if canonical in {"write_file", "write_note"} and (merged.get("path") or merged.get("file")):
        return merged, remaining

    child_names = ("path", "file") if canonical == "edit_file" else _CHILD_PARAM_NAMES
    names_pat = "|".join(child_names)
    found_child = False
    for cm in re.finditer(
        rf"<(?P<ck>{names_pat})>(?P<cv>.*?)</(?P=ck)>",
        remaining,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        ck = cm.group("ck").strip().lower()
        cv = html.unescape(cm.group("cv").strip())
        if ck not in merged:
            merged[ck] = cv
        found_child = True

    if found_child:
        remaining = re.sub(
            rf"<(?P<ck>{names_pat})>.*?</(?P=ck)>",
            "",
            remaining,
            flags=re.DOTALL | re.IGNORECASE,
        )
        cm_content = re.search(r"<content>(.*?)</content>", remaining, flags=re.DOTALL | re.IGNORECASE)
        if cm_content:
            remaining = cm_content.group(1)
        else:
            remaining = remaining.strip()

    return merged, remaining


def _build_action_from_tag(
    raw_tag: str,
    attrs: dict[str, str],
    body: str = "",
    extract_nested_xml: bool = True,
) -> AgentTurnAction:
    tag_low = raw_tag.strip().lower()
    canonical = TOOL_ALIASES.get(tag_low)
    if canonical is None:
        return AgentTurnAction(kind="unknown_tool", args={"raw_tag": raw_tag}, content=body)

    if extract_nested_xml:
        attrs, body = _extract_nested_body_params(canonical, attrs, body)

    if canonical == "ws_ls":
        return AgentTurnAction(kind="ws_ls", args={"path": (attrs.get("path") or body or ".").strip()})

    if canonical == "ws_read":
        return AgentTurnAction(
            kind="ws_read",
            args={
                "path": (attrs.get("path") or attrs.get("file") or body).strip(),
                "start": attrs.get("start") or attrs.get("start_line") or "1",
                "end": attrs.get("end") or attrs.get("end_line") or "300",
            },
        )

    if canonical == "ws_grep":
        return AgentTurnAction(
            kind="ws_grep",
            args={
                "pattern": attrs.get("pattern") or attrs.get("query") or body.strip(),
                "path": (attrs.get("path") or "").strip(),
            },
        )

    if canonical in {"write_file", "write_note"}:
        content = body if body != "" else attrs.get("content", "")
        return AgentTurnAction(
            kind=canonical,
            args={
                "path": (attrs.get("path") or attrs.get("file") or "").strip(),
                "mode": (attrs.get("mode") or "overwrite").strip().lower(),
            },
            content=_strip_outer_newlines(content),
        )

    if canonical == "edit_file":
        old_m = re.search(r"<old>(.*?)</old>", body, flags=re.DOTALL | re.IGNORECASE)
        new_m = re.search(r"<new>(.*?)</new>", body, flags=re.DOTALL | re.IGNORECASE)
        old_txt = _strip_outer_newlines(old_m.group(1)) if old_m else attrs.get("old", attrs.get("old_str", ""))
        new_txt = _strip_outer_newlines(new_m.group(1)) if new_m else attrs.get("new", attrs.get("new_str", ""))
        return AgentTurnAction(
            kind="edit_file",
            args={
                "path": (attrs.get("path") or attrs.get("file") or "").strip(),
                "old": old_txt,
                "new": new_txt,
            },
        )

    if canonical == "bash":
        cmd = (
            body.strip()
            or attrs.get("cmd", "")
            or attrs.get("command", "")
            or attrs.get("script", "")
        ).strip()
        return AgentTurnAction(
            kind="bash",
            args={"timeout": (attrs.get("timeout") or "120").strip()},
            content=cmd,
        )

    if canonical == "web_search":
        q = (attrs.get("query") or attrs.get("q") or body).strip()
        return AgentTurnAction(kind="web_search", args={"query": q}, content=q)

    if canonical == "web_fetch":
        u = (attrs.get("url") or attrs.get("href") or body).strip()
        return AgentTurnAction(kind="web_fetch", args={"url": u}, content=u)

    if canonical == "recall_history":
        q = (attrs.get("query") or attrs.get("q") or body).strip()
        lim = (attrs.get("limit") or attrs.get("n") or "3").strip()
        return AgentTurnAction(kind="recall_history", args={"query": q, "limit": lim}, content=q)

    if canonical == "remember":
        c = body.strip() or attrs.get("content", "")
        return AgentTurnAction(
            kind="remember",
            args={"kind": (attrs.get("kind") or "insight").strip().lower()},
            content=c,
        )

    if canonical == "invoke_subagent":
        sub_name = (
            attrs.get("name")
            or attrs.get("typename")
            or attrs.get("type_name")
            or attrs.get("type")
            or attrs.get("persona")
            or attrs.get("agent")
            or "research"
        ).strip()
        sub_role = (attrs.get("role") or sub_name).strip()
        sub_prompt = (body.strip() or attrs.get("prompt") or attrs.get("task") or "").strip()
        return AgentTurnAction(
            kind="invoke_subagent",
            args={"name": sub_name, "role": sub_role},
            content=sub_prompt,
        )

    if canonical == "ask_question":
        q_text = (attrs.get("question") or "").strip()
        options: list[str] = []

        # Support JSON `questions` schema (`[{"question": "...", "options": [...]}]`)
        raw_q_json = attrs.get("questions") or ""
        if not raw_q_json and body.strip().startswith(("[", "{")):
            raw_q_json = body.strip()
        if raw_q_json:
            try:
                parsed_q = json.loads(raw_q_json)
                if isinstance(parsed_q, dict) and "questions" in parsed_q:
                    parsed_q = parsed_q["questions"]
                if isinstance(parsed_q, list) and parsed_q:
                    first_q = parsed_q[0]
                    if isinstance(first_q, dict):
                        q_text = str(first_q.get("question") or q_text).strip()
                        raw_opts = first_q.get("options") or []
                        if isinstance(raw_opts, list):
                            options = [str(o).strip() for o in raw_opts if str(o).strip()]
            except Exception:  # noqa: BLE001
                pass

        if not options and body:
            opt_tags = re.findall(r"<option\b[^>]*>(.*?)</option>", body, flags=re.DOTALL | re.I)
            if opt_tags:
                options = [" ".join(html.unescape(o).split()) for o in opt_tags if o.strip()]
            elif not raw_q_json:
                for line in body.splitlines():
                    s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
                    if s:
                        options.append(s)

        if not options and attrs.get("options"):
            raw_opt_attr = attrs["options"].strip()
            if raw_opt_attr.startswith("["):
                try:
                    arr = json.loads(raw_opt_attr)
                    if isinstance(arr, list):
                        options = [str(x).strip() for x in arr if str(x).strip()]
                except Exception:  # noqa: BLE001
                    pass
            if not options:
                options = [o.strip() for o in raw_opt_attr.split("|") if o.strip()]

        return AgentTurnAction(
            kind="ask_question",
            args={"question": q_text, "options_json": json.dumps(options)},
            content=q_text,
        )

    if canonical == "latent_collaborate":
        q_val = (body.strip() or attrs.get("query") or attrs.get("prompt") or attrs.get("task") or "").strip()
        mode_val = (attrs.get("mode") or "sequential").strip().lower()
        steps_val = (attrs.get("latent_steps") or attrs.get("steps") or "16").strip()
        ctx_val = (attrs.get("context") or "").strip()
        return AgentTurnAction(
            kind="latent_collaborate",
            args={
                "query": q_val,
                "mode": mode_val,
                "latent_steps": steps_val,
                "context": ctx_val,
            },
            content=q_val,
        )

    return AgentTurnAction(kind="unknown_tool", args={"raw_tag": raw_tag}, content=body)


def parse_structured_tool_calls(tool_calls: list[dict[str, Any]]) -> list[AgentTurnAction]:
    """Convert structured OpenAI/vLLM `tool_calls` JSON dicts directly into `AgentTurnAction`s without XML loss."""
    actions: list[AgentTurnAction] = []
    for tc in tool_calls:
        fn_name = str(tc.get("name") or "").strip()
        raw_args = tc.get("arguments") or {}
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except Exception:  # noqa: BLE001
                raw_args = {"content": raw_args}
        if not isinstance(raw_args, dict):
            raw_args = {"content": str(raw_args)}

        attrs: dict[str, str] = {}
        body_val = ""
        for k, v in raw_args.items():
            kl = str(k).strip().lower()
            if kl == "content" and isinstance(v, str):
                body_val = v
            elif isinstance(v, (dict, list)):
                attrs[kl] = json.dumps(v)
            elif v is not None:
                attrs[kl] = str(v)
        actions.append(_build_action_from_tag(fn_name, attrs, body=body_val, extract_nested_xml=False))
    return actions


def parse_brainstorm_turns(raw_text: str) -> list[AgentTurnAction]:
    """Parse one or more workspace/coding/shell/web tool calls in document order, or return `[reply]`."""
    cleaned = _clean_think_blocks(raw_text)
    if re.search(r"<reply>.*?</reply>", cleaned, flags=re.DOTALL | re.IGNORECASE):
        m_rep = re.search(r"<reply>(.*?)</reply>", cleaned, flags=re.DOTALL | re.IGNORECASE)
        return [AgentTurnAction(kind="reply", args={}, content=m_rep.group(1).strip() if m_rep else cleaned)]

    actions: list[AgentTurnAction] = []

    # 0. Native Qwen `<tool_call><function=NAME>...</tool_call>`
    for tc in re.finditer(
        r"<tool_call>\s*<function=([a-zA-Z0-9_]+)>(.*?)</tool_call>",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        fn_raw = tc.group(1).strip()
        params_blob = tc.group(2)
        params: dict[str, str] = {}
        for pm in re.finditer(
            r"<parameter=([a-zA-Z0-9_]+)>\s*(.*?)\s*(?:</parameter>|(?=<parameter=|</function>|$))",
            params_blob,
            flags=re.DOTALL | re.IGNORECASE,
        ):
            params[pm.group(1).strip().lower()] = pm.group(2).strip()
        body_val = params.pop("content", "")
        actions.append(_build_action_from_tag(fn_raw, params, body=body_val))

    if actions:
        return actions

    # Match BOTH paired `<tag ...>body</tag>` (including hybrid closing `</function></tool_call>`) AND self-closing `<tag .../>`
    known_names = "|".join(sorted(TOOL_ALIASES.keys(), key=len, reverse=True))
    tag_name_pat = rf"(?:{known_names}|ws_[a-zA-Z0-9_]+)"
    combined_pat = re.compile(
        rf"<(?P<pair_tag>{tag_name_pat})\b(?P<pair_attrs>{_ATTR_BLOB})>(?P<pair_body>.*?)(?:</(?P=pair_tag)>|</function>\s*</tool_call>|</tool_call>)"
        rf"|<(?P<self_tag>{tag_name_pat})\b(?P<self_attrs>{_ATTR_BLOB})\s*/?>",
        flags=re.DOTALL | re.IGNORECASE,
    )

    for m in combined_pat.finditer(cleaned):
        if m.group("pair_tag"):
            t_name = m.group("pair_tag")
            attrs = _parse_xml_attrs(m.group("pair_attrs") or "")
            body = m.group("pair_body") or ""
            actions.append(_build_action_from_tag(t_name, attrs, body=body))
        elif m.group("self_tag"):
            t_name = m.group("self_tag")
            attrs = _parse_xml_attrs(m.group("self_attrs") or "")
            # Guard against matching bare prose like `<bash>` mentioned inside backticks without attributes!
            # Require either `/>` closing OR at least one `k="v"` attribute when bodyless `<tag ...>` is used.
            raw_matched = m.group(0)
            if not raw_matched.rstrip().endswith("/>") and not attrs and t_name.lower() != "ws_ls":
                continue
            actions.append(_build_action_from_tag(t_name, attrs, body=""))

    if actions:
        return actions

    return [AgentTurnAction(kind="reply", args={}, content=cleaned)]


def strip_tool_tags(raw_text: str) -> str:
    """Remove all XML/Qwen/hybrid tool tags from text, returning remaining prose."""
    txt = _clean_think_blocks(raw_text)
    txt = re.sub(r"<tool_call>.*?</tool_call>", "", txt, flags=re.DOTALL | re.IGNORECASE)
    known_names = "|".join(sorted(TOOL_ALIASES.keys(), key=len, reverse=True))
    tag_name_pat = rf"(?:{known_names}|ws_[a-zA-Z0-9_]+)"
    txt = re.sub(
        rf"<(?P<t>{tag_name_pat})\b{_ATTR_BLOB}>.*?(?:</(?P=t)>|</function>\s*</tool_call>|</tool_call>)",
        "",
        txt,
        flags=re.DOTALL | re.IGNORECASE,
    )
    txt = re.sub(
        rf"<{tag_name_pat}\b{_ATTR_BLOB}\s*/>",
        "",
        txt,
        flags=re.IGNORECASE,
    )
    # Strip any truncated/unclosed trailing tool call at the end of a generation
    txt = re.sub(
        rf"<(?:{tag_name_pat}|tool_call)\b{_ATTR_BLOB}>.*$",
        "",
        txt,
        flags=re.DOTALL | re.IGNORECASE,
    )
    txt = re.sub(r"<parameter=[a-zA-Z0-9_-]+>.*?(?:</parameter>|$)", "", txt, flags=re.DOTALL | re.IGNORECASE)
    txt = re.sub(r"</?(?:reply|function|tool_call)>", "", txt, flags=re.IGNORECASE)
    return txt.strip()


def parse_brainstorm_turn(raw_text: str) -> AgentTurnAction:
    """Parse the primary action from an assistant turn (backward-compatible wrapper)."""
    return parse_brainstorm_turns(raw_text)[0]


def _truncate_head_tail(text: str, head_chars: int = 4000, tail_chars: int = 8000) -> str:
    if len(text) <= head_chars + tail_chars:
        return text
    omitted = len(text) - (head_chars + tail_chars)
    return f"{text[:head_chars]}\n\n... [{omitted} chars omitted] ...\n\n{text[-tail_chars:]}"


def _html_to_readable_text(raw_html: str, max_chars: int = 12000) -> str:
    txt = re.sub(r"<(script|style|noscript)\b[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.I)
    txt = re.sub(r"<(br|p|div|li|tr|h[1-6])\b[^>]*>", "\n", txt, flags=re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    lines = [" ".join(line.split()) for line in txt.splitlines()]
    compact = "\n".join(line for line in lines if line)
    return compact[:max_chars]


class ProjectWorkspaceTools:
    """Path-jailed workspace reader/writer, editor, web fetcher, subagent bridge, and gated shell executor."""

    def __init__(
        self,
        store: HASEBrainstormStore,
        session_id: str = "default",
        shell_policy: str = "ask",  # "ask" | "allow" | "deny"
        confirm_shell_fn: Callable[[str], str] | None = None,
        extra_read_roots: list[Path] | None = None,
        active_skill_dir: Path | None = None,
        active_plugin_root: Path | None = None,
        read_only: bool = False,
        subagent_runner: Callable[[str, str, str], str] | None = None,
        ask_question_fn: Callable[[str, list[str]], str] | None = None,
        latent_collaborate_fn: Callable[[str, str, int, str], str] | None = None,
    ) -> None:
        self.store = store
        self.root = store.workspace_root
        self.session_id = session_id
        self.shell_policy = shell_policy
        self.confirm_shell_fn = confirm_shell_fn
        self.extra_read_roots: list[Path] = [p.resolve() for p in (extra_read_roots or [])]
        self.active_skill_dir: Path | None = active_skill_dir.resolve() if active_skill_dir else None
        self.active_plugin_root: Path | None = active_plugin_root.resolve() if active_plugin_root else None
        self.read_only = read_only
        self.subagent_runner = subagent_runner
        self.ask_question_fn = ask_question_fn
        self.latent_collaborate_fn = latent_collaborate_fn

    def _resolve_safe(self, rel_path: str) -> Path | None:
        expanded = os.path.expanduser((rel_path or ".").strip())
        cand = (self.root / expanded).resolve()
        try:
            cand.relative_to(self.root)
            return cand
        except ValueError:
            return None

    def _is_allowed_read_path(self, resolved: Path) -> tuple[bool, str]:
        """Verify `resolved` is inside workspace (excluding `.hase`) or an installed plugin read root."""
        try:
            rel_ws = resolved.relative_to(self.root)
            if ".hase" in rel_ws.parts:
                return False, ""
            return True, str(rel_ws) if str(rel_ws) != "." else "."
        except ValueError:
            pass

        for p_root in self.extra_read_roots:
            try:
                rel_p = resolved.relative_to(p_root)
                label = f"[plugin:{p_root.name}]/{rel_p}" if str(rel_p) != "." else f"[plugin:{p_root.name}]"
                return True, label
            except ValueError:
                continue
        return False, ""

    def _resolve_read_target(self, raw_path: str) -> tuple[Path | None, str]:
        """Resolve workspace or plugin-bundled read paths (`../../resources/...`, `${CLAUDE_PLUGIN_ROOT}/...`, `~`)."""
        cleaned = (raw_path or ".").strip()
        if "#" in cleaned and not Path(cleaned).exists():
            cleaned = cleaned.split("#", 1)[0].strip() or "."

        p_root_for_vars = self.active_plugin_root or (self.extra_read_roots[0] if self.extra_read_roots else None)
        if p_root_for_vars is not None:
            cleaned = cleaned.replace("${CLAUDE_PLUGIN_ROOT}", str(p_root_for_vars))
            cleaned = cleaned.replace("$CLAUDE_PLUGIN_ROOT", str(p_root_for_vars))
            cleaned = cleaned.replace("<plugin-root>", str(p_root_for_vars))

        expanded = os.path.expanduser(cleaned)
        p_obj = Path(expanded)

        candidates: list[Path] = []
        if p_obj.is_absolute():
            candidates.append(p_obj)
        else:
            candidates.append(self.root / p_obj)
            if self.active_skill_dir is not None:
                candidates.append(self.active_skill_dir / p_obj)
            if self.active_plugin_root is not None:
                candidates.append(self.active_plugin_root / p_obj)
            for r in self.extra_read_roots:
                if r != self.active_plugin_root:
                    candidates.append(r / p_obj)

        for cand in candidates:
            try:
                resolved = cand.resolve()
            except Exception:  # noqa: BLE001
                continue
            ok, label = self._is_allowed_read_path(resolved)
            if ok and resolved.exists():
                return resolved, label
        return None, ""

    def _is_protected_write_path(self, target: Path) -> bool:
        rel_parts = target.relative_to(self.root).parts
        return any(part in PROTECTED_WRITE_DIRS for part in rel_parts)

    @staticmethod
    def _python_syntax_note(path: Path, content: str) -> str:
        if path.suffix.lower() != ".py":
            return ""
        try:
            ast.parse(content, filename=str(path))
            return " [Python syntax OK]"
        except SyntaxError as exc:
            return f" [WARNING SyntaxError line {exc.lineno}: {exc.msg}]"

    def _write_workspace_file(self, raw_rel: str, content: str, mode: str) -> str:
        if raw_rel.strip().startswith("[") and raw_rel.strip().endswith("]"):
            return f"Error: Placeholder path `{raw_rel}` is not a valid workspace file path."
        target = self._resolve_safe(raw_rel)
        if target is None:
            return "PermissionError: File path must remain inside the workspace."
        if self._is_protected_write_path(target):
            return f"PermissionError: Cannot write directly into protected directory (`{PROTECTED_WRITE_DIRS}`)."
        target.parent.mkdir(parents=True, exist_ok=True)
        if mode == "append" and target.exists():
            prev = target.read_text(encoding="utf-8")
            sep = "\n" if prev and not prev.endswith("\n") else ""
            full_text = prev + sep + content + ("\n" if not content.endswith("\n") else "")
            target.write_text(full_text, encoding="utf-8")
            verb = "Appended to"
        else:
            full_text = content + ("\n" if content and not content.endswith("\n") else "")
            target.write_text(full_text, encoding="utf-8")
            verb = "Saved"
        syn = self._python_syntax_note(target, full_text)
        return f"{verb} file `{target.relative_to(self.root)}` ({len(content)} chars).{syn}"

    def _run_bash_command(self, cmd: str, timeout_sec: int) -> str:
        if not cmd.strip():
            return "Error: Empty `<bash>` command."
        if self.shell_policy == "deny":
            return "Shell execution is currently disabled (`/shell allow` or `/shell ask` to enable)."

        if self.shell_policy == "ask":
            if self.confirm_shell_fn is not None:
                decision = self.confirm_shell_fn(cmd).strip().lower()
            else:
                try:
                    decision = input(
                        f"\n  ⚡ Allow shell command: `{cmd}` ? [y]es / [n]o / [a]lways: "
                    ).strip().lower()
                except EOFError:
                    decision = "n"
            if decision in {"a", "always"}:
                self.shell_policy = "allow"
            elif decision not in {"y", "yes"}:
                return f"Command `{cmd}` was declined by the user."

        bounded_timeout = max(5, min(MAX_BASH_TIMEOUT, timeout_sec))
        proc = subprocess.Popen(
            cmd,
            shell=True,  # noqa: S602
            cwd=str(self.root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=bounded_timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
            combined_t = _truncate_head_tail((stdout or "") + ("\n[STDERR]\n" + stderr if stderr else ""))
            return f"TimeoutError: Command exceeded {bounded_timeout}s budget.\nPartial output:\n{combined_t}"

        parts = [f"Exit code: {rc}"]
        if stdout and stdout.strip():
            parts.append(f"[STDOUT]:\n{_truncate_head_tail(stdout.strip())}")
        if stderr and stderr.strip():
            parts.append(f"[STDERR]:\n{_truncate_head_tail(stderr.strip(), 2000, 4000)}")
        if len(parts) == 1:
            parts.append("(no stdout/stderr output)")
        return "\n".join(parts)

    @staticmethod
    def _run_web_search(query: str) -> str:
        if not query.strip():
            return "Error: Empty `web_search` query."
        try:
            resp = requests.get(
                f"https://html.duckduckgo.com/html/?q={quote_plus(query)}",
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) HASE-Agent/0.1"},
                timeout=15.0,
            )
            resp.raise_for_status()
            body = resp.text
            results: list[str] = []
            for m in re.finditer(
                r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                body,
                flags=re.DOTALL | re.I,
            ):
                raw_href = html.unescape(m.group(1))
                uddg = re.search(r"[?&]uddg=([^&]+)", raw_href)
                clean_url = unquote(uddg.group(1)) if uddg else raw_href
                title = _html_to_readable_text(m.group(2), max_chars=200)
                # Look ahead briefly for snippet
                tail_slice = body[m.end() : m.end() + 1500]
                snip_m = re.search(
                    r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>',
                    tail_slice,
                    flags=re.DOTALL | re.I,
                )
                snippet = _html_to_readable_text(snip_m.group(1), max_chars=300) if snip_m else ""
                results.append(f"- **{title}**\n  URL: {clean_url}\n  {snippet}")
                if len(results) >= 8:
                    break
            if not results:
                return f"No web search hits parsed for '{query}'. Try `<web_fetch url=\"...\"/>` or `curl` via `<bash>`."
            return f"Web search results for '{query}':\n\n" + "\n\n".join(results)
        except Exception as exc:  # noqa: BLE001
            return f"WebSearchError: {type(exc).__name__}: {exc}"

    @staticmethod
    def _run_web_fetch(url: str) -> str:
        if not url.startswith(("http://", "https://")):
            return "Error: `web_fetch` requires an `http://` or `https://` URL."
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) HASE-Agent/0.1"},
                timeout=20.0,
            )
            resp.raise_for_status()
            ctype = resp.headers.get("Content-Type", "").lower()
            if "html" in ctype or "<html" in resp.text[:500].lower():
                rendered = _html_to_readable_text(resp.text, max_chars=14000)
            else:
                rendered = resp.text[:14000]
            return f"=== Content from {url} ===\n{rendered}"
        except Exception as exc:  # noqa: BLE001
            return f"WebFetchError: {type(exc).__name__}: {exc}"

    def execute(self, action: AgentTurnAction, query_context: str = "") -> str:
        """Execute a workspace/file/shell/web/subagent tool call and return observation text."""
        if self.read_only and action.kind in {
            "write_file",
            "edit_file",
            "write_note",
            "bash",
            "remember",
            "invoke_subagent",
            "latent_collaborate",
            "ask_question",
        }:
            return (
                f"PermissionError: Read-only Goldfish subagent cannot call `{action.kind}`. "
                f"Only `<ws_ls>`, `<ws_read>`, and `<ws_grep>` are permitted."
            )

        if action.kind == "unknown_tool":
            raw_t = action.args.get("raw_tag", "?")
            return (
                f"Error: Unrecognized tool tag `<{raw_t}>`. "
                f"Use one of: `<ws_ls>`, `<ws_read>`, `<ws_grep>`, `<write_file>`, "
                f"`<edit_file>`, `<bash>cmd</bash>`, `<web_search query=\"...\"/>`, `<web_fetch url=\"...\"/>`, "
                f"`<invoke_subagent name=\"...\">`, `<ask_question question=\"...\">`, `<write_note>`, or `<remember>`."
            )

        if action.kind == "ws_ls":
            target, disp = self._resolve_read_target(action.args.get("path", "."))
            if target is None:
                return f"Error: Path '{action.args.get('path')}' does not exist inside workspace or active plugins."
            if target.is_file():
                return f"File: {disp} ({target.stat().st_size} bytes)"
            entries = []
            for p in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
                if p.name in IGNORED_DIRS:
                    continue
                _, child_disp = self._is_allowed_read_path(p.resolve())
                child_lbl = child_disp or p.name
                if p.is_dir():
                    entries.append(f"  [DIR]  {child_lbl}/")
                else:
                    entries.append(f"  [FILE] {child_lbl} ({p.stat().st_size} bytes)")
            return f"Contents of `{disp}`: \n" + (
                "\n".join(entries[:80]) if entries else "  (empty)"
            )

        if action.kind == "ws_read":
            target, disp = self._resolve_read_target(action.args.get("path", ""))
            if target is None or not target.is_file():
                return f"Error: File '{action.args.get('path')}' not found in workspace or active plugins."
            if target.stat().st_size > MAX_FILE_BYTES:
                return f"Error: File '{target.name}' exceeds {MAX_FILE_BYTES} byte read limit."
            try:
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            except Exception as exc:  # noqa: BLE001
                return f"Error reading file: {exc}"
            if not lines:
                return f"=== {disp} (empty file, 0 lines) ==="
            start = max(1, int(action.args.get("start", "1")))
            end = min(len(lines), int(action.args.get("end", str(start + 299))))
            end = min(end, start + MAX_READ_LINES - 1)
            snippet = "\n".join(
                f"{idx:4d}: {lines[idx - 1]}" for idx in range(start, end + 1)
            )
            return (
                f"=== {disp} (lines {start}–{end} of {len(lines)}) ===\n"
                f"{snippet}"
            )

        if action.kind == "ws_grep":
            pattern = action.args.get("pattern", "")
            sub = action.args.get("path", "")
            if sub:
                base, _ = self._resolve_read_target(sub)
            else:
                base = self.root
            if base is None or not base.exists():
                return f"Error: Search path '{sub}' not found."
            try:
                regex = re.compile(pattern, re.IGNORECASE)
            except re.error:
                regex = re.compile(re.escape(pattern), re.IGNORECASE)

            hits: list[str] = []
            files = [base] if base.is_file() else sorted(base.rglob("*"))
            for fp in files:
                if not fp.is_file():
                    continue
                if any(part in IGNORED_DIRS or part == ".hase" for part in fp.parts):
                    continue
                if fp.stat().st_size > MAX_FILE_BYTES:
                    continue
                try:
                    txt = fp.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                _, f_disp = self._is_allowed_read_path(fp.resolve())
                rel_lbl = f_disp or fp.name
                for lno, line in enumerate(txt.splitlines(), start=1):
                    if regex.search(line):
                        hits.append(f"{rel_lbl}:{lno}: {line.strip()[:140]}")
                        if len(hits) >= 40:
                            break
                if len(hits) >= 40:
                    break
            return "\n".join(hits) if hits else f"No matches for '{pattern}'."

        if action.kind == "write_file":
            raw_rel = action.args.get("path", "").strip()
            if not raw_rel:
                return "Error: `write_file` requires a non-empty `path`."
            mode = action.args.get("mode", "overwrite")
            return self._write_workspace_file(raw_rel, action.content, mode)

        if action.kind == "edit_file":
            raw_rel = action.args.get("path", "").strip()
            old_str = action.args.get("old", "")
            new_str = action.args.get("new", "")
            target = self._resolve_safe(raw_rel)
            if target is None or not target.is_file():
                return f"Error: File '{raw_rel}' not found in workspace."
            if self._is_protected_write_path(target):
                return f"PermissionError: Cannot edit protected directory (`{PROTECTED_WRITE_DIRS}`)."
            current = target.read_text(encoding="utf-8")
            if not old_str or old_str not in current:
                return f"EditError: `<old>` snippet not found in `{raw_rel}`. Read exact lines via `<ws_read>` first."
            updated = current.replace(old_str, new_str, 1)
            target.write_text(updated, encoding="utf-8")
            syn = self._python_syntax_note(target, updated)
            return f"Edited `{target.relative_to(self.root)}` ({len(updated)} chars).{syn}"

        if action.kind == "bash":
            try:
                t_sec = int(action.args.get("timeout", "120"))
            except ValueError:
                t_sec = 120
            return self._run_bash_command(action.content, timeout_sec=t_sec)

        if action.kind == "web_search":
            return self._run_web_search(action.args.get("query", "") or action.content)

        if action.kind == "web_fetch":
            return self._run_web_fetch(action.args.get("url", "") or action.content)

        if action.kind == "recall_history":
            return self._search_episode_history(
                query=action.args.get("query", "") or action.content,
                limit=int(action.args.get("limit", "3") or "3"),
            )

        if action.kind == "write_note":
            raw_rel = action.args.get("path", "notes/brainstorm.md").strip()
            ext = Path(raw_rel).suffix.lower()
            if ext in CODE_EXTENSIONS:
                return self._write_workspace_file(raw_rel, action.content, action.args.get("mode", "overwrite"))
            if not (raw_rel.endswith(".md") or raw_rel.endswith(".txt")):
                raw_rel = raw_rel + ".md"
            if "/" not in raw_rel:
                raw_rel = f"notes/{raw_rel}"
            msg = self._write_workspace_file(raw_rel, action.content, action.args.get("mode", "overwrite"))
            return msg.replace("Saved file", "Saved note").replace("Appended to file", "Appended to note")

        if action.kind == "remember":
            kind = action.args.get("kind", "insight")
            if kind not in {"mistake", "preference", "insight", "constraint"}:
                kind = "insight"
            if action.content:
                self.store.add_memory(
                    MemoryEntry(
                        id=f"mem_{int(time.time() * 1000)}",
                        kind=kind,
                        content=action.content,
                        query_context=query_context[:200],
                        session_id=self.session_id,
                    )
                )
            return f"Stored `{kind}` in persistent `.hase/memories.jsonl`: {action.content}"

        if action.kind == "invoke_subagent":
            sub_name = action.args.get("name", "research")
            sub_role = action.args.get("role", sub_name)
            sub_prompt = action.content.strip()
            if not sub_prompt:
                return "Error: `<invoke_subagent>` requires a task prompt body."
            if self.subagent_runner is None:
                return "Error: Subagent execution is not configured on this workspace tools instance."
            return self.subagent_runner(sub_name, sub_role, sub_prompt)

        if action.kind == "ask_question":
            q_text = action.args.get("question", "") or action.content
            try:
                opts = json.loads(action.args.get("options_json") or "[]")
            except Exception:  # noqa: BLE001
                opts = []
            if self.ask_question_fn is not None:
                return self.ask_question_fn(q_text, opts)
            return self._default_terminal_ask_question(q_text, opts)

        if action.kind == "latent_collaborate":
            q_text = (action.content or action.args.get("query", "")).strip()
            if not q_text:
                return "Error: `latent_collaborate` requires a non-empty `query`."
            mode_val = (action.args.get("mode") or "sequential").strip().lower()
            try:
                steps_int = max(1, min(256, int(action.args.get("latent_steps") or "16")))
            except ValueError:
                steps_int = 16
            ctx_val = action.args.get("context") or ""
            if self.latent_collaborate_fn is None:
                return (
                    "Error: LatentMAS collaboration is not configured. Start `hase-lora-worker --latent-model <hf_model>` "
                    "on port 9101 and pass `--lora-worker-url http://<host>:9101` (or `--latent-model <hf_model>` locally)."
                )
            return self.latent_collaborate_fn(q_text, mode_val, steps_int, ctx_val)

        return f"Unsupported tool `{action.kind}`."

    @staticmethod
    def _default_terminal_ask_question(question: str, options: list[str]) -> str:
        print(f"\n❓ {question}")
        for idx, opt in enumerate(options, start=1):
            print(f"  [{idx}] {opt}")
        try:
            ans = input("Select option number (or type a custom answer): ").strip()
        except EOFError:
            ans = "1" if options else ""
        if ans.isdigit() and 1 <= int(ans) <= len(options):
            picked = options[int(ans) - 1]
            return f"User selected Option {int(ans) - 1} ([{ans}]): {picked}"
        return f"User response: {ans}"

    def _search_episode_history(self, query: str, limit: int = 3) -> str:
        """Search `.hase/episodes.jsonl` across all past sessions in this workspace."""
        episodes = self.store.list_episodes()
        if not episodes:
            return "No prior conversation episodes recorded in `.hase/episodes.jsonl`."

        cap = max(1, min(8, limit))
        q_toks = set(re.findall(r"[a-z0-9_-]{2,}", query.lower()))
        if not q_toks:
            selected = episodes[-cap:]
        else:
            scored = []
            for idx, ep in enumerate(episodes):
                hay = f"{ep.query} {ep.response}".lower()
                hits = sum(1 for tok in q_toks if tok in hay)
                if hits > 0:
                    scored.append((hits, idx, ep))
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            selected = [x[2] for x in scored[:cap]] if scored else episodes[-cap:]

        blocks: list[str] = [f"Found {len(selected)} past episode(s) in `.hase/episodes.jsonl`:"]
        for i, ep in enumerate(selected, start=1):
            blocks.append(
                f"\n--- Past Turn #{i} ({ep.episode_id}) ---\n"
                f"[User]: {ep.query}\n\n"
                f"[Assistant]:\n{ep.response[:5000]}"
            )
        return "\n".join(blocks)
