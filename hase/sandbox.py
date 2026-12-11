"""Rollout-isolated workspace and Unified Action Space for HASE (§3.2)."""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Callable

from hase.types import HarnessState, SandboxAction


ACTION_FORMAT_INSTRUCTIONS = """\
You interact with the HASE workspace in a multi-turn loop (one action per turn).
Available actions (emit exactly ONE XML action tag per turn):

1. List workspace files:
   <ls/>

2. Read a workspace file:
   <cat path="FILENAME"/>

3. Search lines across files:
   <grep pattern="REGEX_OR_SUBSTRING" path="OPTIONAL_FILENAME"/>

4. Overwrite an editable harness file (rollout-local until phase review):
   <overwrite path="FILENAME">
   ...full new file content...
   </overwrite>

5. Replace a snippet inside an editable harness file:
   <replace path="FILENAME">
   <old>...exact existing text...</old>
   <new>...replacement text...</new>
   </replace>

6. Run a task sandbox helper tool (if available):
   <run_tool name="TOOL_NAME">...optional JSON or text input...</run_tool>

7. Submit an object-level task solution:
   <submit>
   ...solution code or answer...
   </submit>
   (For text classification, you may also emit <classification>LABEL</classification> directly.)

8. Finish interaction early:
   <done/>
"""


def parse_action(response_text: str) -> SandboxAction:
    """Parse an assistant response into a structured SandboxAction.

    Supports XML tags (primary format) and fenced JSON objects (fallback).
    Strips <think>...</think> blocks if present in raw model text.
    """
    cleaned = re.sub(r"<think>.*?</think>", "", response_text, flags=re.DOTALL).strip()

    # 0. Support native Qwen3 `<tool_call><function=NAME><parameter=K>V</parameter>...</tool_call>`
    tc = re.search(
        r"<tool_call>\s*<function=([a-zA-Z0-9_]+)>(.*?)</tool_call>",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if tc:
        fn_name = tc.group(1).strip().lower()
        params_blob = tc.group(2)
        params: dict[str, str] = {}
        for pm in re.finditer(
            r"<parameter=([a-zA-Z0-9_]+)>\s*(.*?)\s*(?:</parameter>|(?=<parameter=|</function>|$))",
            params_blob,
            flags=re.DOTALL | re.IGNORECASE,
        ):
            params[pm.group(1).strip().lower()] = pm.group(2).strip()
        if fn_name in {"ls", "cat", "grep", "overwrite", "replace", "run_tool", "submit", "done"}:
            return SandboxAction(kind=fn_name, args=params, raw_text=response_text)

    # 1. Check <overwrite path="...">...</overwrite>
    m = re.search(
        r'<overwrite\s+path=["\']([^"\']+)["\']\s*>(.*?)</overwrite>',
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if m:
        content = m.group(2)
        if content.startswith("\n"):
            content = content[1:]
        if content.endswith("\n"):
            content = content[:-1]
        return SandboxAction(
            kind="overwrite",
            args={"path": m.group(1).strip(), "content": content},
            raw_text=response_text,
        )

    # 2. Check <replace path="..."><old>...</old><new>...</new></replace>
    m = re.search(
        r'<replace\s+path=["\']([^"\']+)["\']\s*>\s*<old>(.*?)</old>\s*<new>(.*?)</new>\s*</replace>',
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if m:
        old_txt = m.group(2)
        new_txt = m.group(3)
        if old_txt.startswith("\n") and old_txt.endswith("\n"):
            old_txt = old_txt[1:-1]
        if new_txt.startswith("\n") and new_txt.endswith("\n"):
            new_txt = new_txt[1:-1]
        return SandboxAction(
            kind="replace",
            args={"path": m.group(1).strip(), "old": old_txt, "new": new_txt},
            raw_text=response_text,
        )

    # 3. Check <submit>...</submit>
    m = re.search(r"<submit>(.*?)</submit>", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        content = m.group(1).strip()
        # Strip optional markdown code fences inside <submit>
        fence = re.match(r"^```(?:python|py)?\s*\n(.*?)\n```$", content, flags=re.DOTALL)
        if fence:
            content = fence.group(1).strip()
        return SandboxAction(
            kind="submit",
            args={"content": content},
            raw_text=response_text,
        )

    # 4. Check <classification>...</classification> (§A.4 S2D tag)
    m = re.search(
        r"<classification>(.*?)</classification>", cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    if m:
        return SandboxAction(
            kind="submit",
            args={"content": m.group(1).strip(), "tag": "classification"},
            raw_text=response_text,
        )

    # 5. Check <run_tool name="...">...</run_tool> or self-closing <run_tool name="..."/>
    m = re.search(
        r'<run_tool\s+name=["\']([^"\']+)["\']\s*>(.*?)</run_tool>',
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if m:
        return SandboxAction(
            kind="run_tool",
            args={"name": m.group(1).strip(), "payload": m.group(2).strip()},
            raw_text=response_text,
        )
    m = re.search(
        r'<run_tool\s+name=["\']([^"\']+)["\']\s*/>',
        cleaned,
        flags=re.IGNORECASE,
    )
    if m:
        return SandboxAction(
            kind="run_tool",
            args={"name": m.group(1).strip(), "payload": ""},
            raw_text=response_text,
        )

    # 6. Check <cat path="..."/> or <cat>path</cat>
    m = re.search(r'<cat\s+path=["\']([^"\']+)["\']\s*/?>', cleaned, flags=re.IGNORECASE)
    if m:
        return SandboxAction(
            kind="cat", args={"path": m.group(1).strip()}, raw_text=response_text
        )
    m = re.search(r"<cat>(.*?)</cat>", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return SandboxAction(
            kind="cat", args={"path": m.group(1).strip()}, raw_text=response_text
        )

    # 7. Check <grep pattern="..." path="..."/>
    m = re.search(
        r'<grep\s+pattern=["\']([^"\']+)["\'](?:\s+path=["\']([^"\']*)["\'])?\s*/?>',
        cleaned,
        flags=re.IGNORECASE,
    )
    if m:
        return SandboxAction(
            kind="grep",
            args={"pattern": m.group(1), "path": (m.group(2) or "").strip() or None},
            raw_text=response_text,
        )

    # 8. Check <query_pool/> convenience alias for Alpha Mining (Appendix F)
    if re.search(r"<query_pool\s*/?>", cleaned, flags=re.IGNORECASE):
        return SandboxAction(
            kind="run_tool",
            args={"name": "query_pool", "payload": ""},
            raw_text=response_text,
        )

    # 9. Check <ls/> or <ls></ls>
    if re.search(r"<ls\s*/?>", cleaned, flags=re.IGNORECASE):
        return SandboxAction(kind="ls", args={}, raw_text=response_text)

    # 9. Check <done/> or <done></done>
    if re.search(r"<done\s*/?>", cleaned, flags=re.IGNORECASE):
        return SandboxAction(kind="done", args={}, raw_text=response_text)

    # 10. Fallback: JSON block {"action": "...", ...}
    json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(1))
            if isinstance(obj, dict) and "action" in obj:
                kind = str(obj.pop("action")).lower()
                return SandboxAction(kind=kind, args=obj, raw_text=response_text)
        except json.JSONDecodeError:
            pass

    return SandboxAction(
        kind="invalid",
        args={"error": "No valid action tag found. Emit one of <ls/>, <cat/>, <grep/>, <overwrite>, <replace>, <run_tool>, <submit>, or <done/>."},
        raw_text=response_text,
    )


class WorkspaceSandbox:
    """Isolated per-rollout workspace mediating read/write harness actions."""

    def __init__(
        self,
        harness: HarnessState,
        custom_tools: dict[str, Callable[[HarnessState, str], str]] | None = None,
    ) -> None:
        self.harness = harness.clone()
        self.custom_tools = custom_tools or {}

    def execute(self, action: SandboxAction) -> str:
        """Execute a non-submission sandbox command and return observation string."""
        kind = action.kind
        args = action.args

        if kind == "ls":
            lines = ["Workspace files:"]
            for name in sorted(self.harness.files.keys()):
                size = len(self.harness.files[name])
                role = self.harness.file_role(name)
                lines.append(f"  - {name} ({size} bytes) [{role}]")
            return "\n".join(lines)

        if kind == "cat":
            path = args.get("path", "")
            if path not in self.harness.files:
                return (
                    f"Error: File '{path}' not found. "
                    f"Available files: {sorted(self.harness.files.keys())}"
                )
            content = self.harness.files[path]
            numbered = "\n".join(
                f"{idx + 1:3d}: {line}" for idx, line in enumerate(content.splitlines())
            )
            return f"=== {path} [{self.harness.file_role(path)}] ===\n{numbered}"

        if kind == "grep":
            pattern = args.get("pattern", "")
            target_path = args.get("path")
            if target_path and target_path not in self.harness.files:
                return f"Error: File '{target_path}' not found."
            targets = [target_path] if target_path else sorted(self.harness.files.keys())
            matches: list[str] = []
            try:
                regex = re.compile(pattern, re.IGNORECASE)
            except re.error:
                regex = re.compile(re.escape(pattern), re.IGNORECASE)
            for fname in targets:
                for line_no, line in enumerate(self.harness.files[fname].splitlines(), start=1):
                    if regex.search(line):
                        matches.append(f"{fname}:{line_no}: {line}")
            if not matches:
                return f"No matches found for pattern '{pattern}'."
            return "\n".join(matches[:50])

        if kind == "overwrite":
            path = args.get("path", "")
            content = args.get("content", "")
            if path not in self.harness.editable_files:
                return (
                    f"PermissionError: Cannot overwrite '{path}'. "
                    f"Editable files are: {sorted(self.harness.editable_files)}"
                )
            syntax_err = self._check_python_syntax(path, content)
            if syntax_err:
                return f"SyntaxError in '{path}' (file NOT updated):\n{syntax_err}"
            self.harness.files[path] = content
            return (
                f"Updated '{path}' ({len(content)} bytes) in rollout-local harness "
                f"[{self.harness.file_role(path)}]."
            )

        if kind == "replace":
            path = args.get("path", "")
            old = args.get("old", "")
            new = args.get("new", "")
            if path not in self.harness.editable_files:
                return (
                    f"PermissionError: Cannot modify '{path}'. "
                    f"Editable files are: {sorted(self.harness.editable_files)}"
                )
            current = self.harness.files.get(path, "")
            if old not in current:
                return f"ReplaceError: Target snippet not found in '{path}'. Use <cat path=\"{path}\"/> to inspect exact contents."
            updated = current.replace(old, new, 1)
            syntax_err = self._check_python_syntax(path, updated)
            if syntax_err:
                return f"SyntaxError in '{path}' after replace (file NOT updated):\n{syntax_err}"
            self.harness.files[path] = updated
            return (
                f"Replaced snippet in '{path}' ({len(updated)} bytes) in rollout-local harness "
                f"[{self.harness.file_role(path)}]."
            )

        if kind == "run_tool":
            name = args.get("name", "")
            payload = args.get("payload", "")
            if name not in self.custom_tools:
                return (
                    f"Error: Unknown sandbox tool '{name}'. "
                    f"Available tools: {sorted(self.custom_tools.keys())}"
                )
            try:
                return self.custom_tools[name](self.harness, payload)
            except Exception as exc:  # noqa: BLE001
                return f"ToolRuntimeError in '{name}': {type(exc).__name__}: {exc}"

        if kind == "done":
            return "Interaction terminated via <done/>."

        return str(args.get("error", f"Unsupported action '{kind}'."))

    @staticmethod
    def _check_python_syntax(path: str, content: str) -> str | None:
        if not path.endswith(".py"):
            return None
        try:
            ast.parse(content, filename=path)
            return None
        except SyntaxError as exc:
            return f"Line {exc.lineno}: {exc.msg} ({exc.text!r})"
