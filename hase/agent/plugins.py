"""Agent Plugins 1.0.0 & Antigravity (`~/.gemini/config/plugins/`, `.agents/plugins/`) loader for HASE.

Discovers installed plugins (such as Google's Elephant-Goldfish Model `egm`), parses
`SKILL.md` workflows, `agents/*.md` subagent personas, and `rules/*.md` rules, and
exposes plugin-root resource directories for read-only lookup during skill execution.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def parse_markdown_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Parse lightweight YAML frontmatter (`--- ... ---`) without requiring PyYAML."""
    if not raw_text.startswith("---"):
        return {}, raw_text.strip()

    lines = raw_text.splitlines()
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, raw_text.strip()

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :]).strip()
    meta: dict[str, Any] = {}

    i = 0
    while i < len(fm_lines):
        line = fm_lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in line:
            i += 1
            continue
        # Only parse top-level keys (unindented)
        if line[0].isspace():
            i += 1
            continue
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()

        if val in {">", ">-", "|", "|-"}:
            folded = val.startswith(">")
            block_parts: list[str] = []
            i += 1
            while i < len(fm_lines) and (not fm_lines[i].strip() or fm_lines[i][0].isspace()):
                block_parts.append(fm_lines[i].strip() if folded else fm_lines[i].lstrip())
                i += 1
            joiner = " " if folded else "\n"
            joined = joiner.join(p for p in block_parts if p) if folded else "\n".join(block_parts)
            meta[key] = joined.strip()
            continue

        if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
            val = val[1:-1]
        if val.lower() == "true":
            meta[key] = True
        elif val.lower() == "false":
            meta[key] = False
        else:
            meta[key] = val
        i += 1

    return meta, body


@dataclass
class PluginSkill:
    """A discovered `SKILL.md` workflow exposed as `/skill` and `/plugin:skill`."""

    name: str
    plugin_name: str
    description: str
    skill_path: Path
    plugin_root: Path
    body: str
    disable_model_invocation: bool = False

    @property
    def qualified_name(self) -> str:
        return f"{self.plugin_name}:{self.name}" if self.plugin_name else self.name

    @property
    def slash_commands(self) -> list[str]:
        cmds = [f"/{self.name}"]
        if self.plugin_name:
            prefixed = f"/{self.plugin_name}:{self.name}"
            if prefixed not in cmds:
                cmds.append(prefixed)
        return cmds


@dataclass
class PluginPersona:
    """A named subagent persona loaded from `agents/<file>.md` (e.g. EGM Goldfish reviewers)."""

    name: str
    plugin_name: str
    description: str
    persona_path: Path
    plugin_root: Path
    system_prompt: str
    aliases: list[str] = field(default_factory=list)


@dataclass
class DiscoveredPlugin:
    """Metadata and bundled assets for one installed plugin."""

    name: str
    display_name: str
    version: str
    description: str
    root_dir: Path
    skills: list[PluginSkill] = field(default_factory=list)
    personas: list[PluginPersona] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)


class AgentPluginRegistry:
    """Discovers and indexes plugins, skills, and subagent personas for `hase-chat`."""

    def __init__(
        self,
        workspace_root: Path,
        extra_plugin_dirs: list[Path] | None = None,
        include_global_plugins: bool = True,
        global_config_dir: Path | None = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.global_config_dir = (
            global_config_dir.resolve()
            if global_config_dir is not None
            else (Path.home() / ".gemini" / "config")
        )
        self.extra_plugin_dirs = [p.resolve() for p in (extra_plugin_dirs or [])]
        self.include_global_plugins = include_global_plugins

        self.plugins: dict[str, DiscoveredPlugin] = {}
        self.skills_by_command: dict[str, PluginSkill] = {}
        self.skills: dict[str, PluginSkill] = {}
        self.personas_by_alias: dict[str, PluginPersona] = {}
        self.personas: dict[str, PluginPersona] = {}
        self.allowed_read_roots: list[Path] = []

        self.reload()

    def _load_disabled_map(self) -> dict[str, bool]:
        """Read `config.json` plugin enable/disable overrides (`plugins.<dir>.enabled`)."""
        cfg_file = self.global_config_dir / "config.json"
        if not cfg_file.is_file():
            return {}
        try:
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
            pmap = data.get("plugins", {})
            out: dict[str, bool] = {}
            if isinstance(pmap, dict):
                for k, v in pmap.items():
                    if isinstance(v, dict) and "enabled" in v:
                        out[str(k)] = bool(v["enabled"])
            return out
        except Exception:  # noqa: BLE001
            return {}

    def reload(self) -> None:
        self.plugins.clear()
        self.skills_by_command.clear()
        self.skills.clear()
        self.personas_by_alias.clear()
        self.personas.clear()
        self.allowed_read_roots.clear()

        enabled_overrides = self._load_disabled_map()

        # Priority order: Workspace -> Extra explicit dirs -> Global (~/.gemini/config/plugins)
        candidate_plugin_roots: list[Path] = []
        for ws_rel in (".agents/plugins", ".agent/plugins"):
            ws_pdir = self.workspace_root / ws_rel
            if ws_pdir.is_dir():
                for child in sorted(ws_pdir.iterdir()):
                    if child.is_dir():
                        candidate_plugin_roots.append(child.resolve())

        for pdir in self.extra_plugin_dirs:
            if pdir.is_dir():
                if self._looks_like_plugin_dir(pdir):
                    candidate_plugin_roots.append(pdir)
                else:
                    for child in sorted(pdir.iterdir()):
                        if child.is_dir():
                            candidate_plugin_roots.append(child.resolve())

        if self.include_global_plugins:
            glob_pdir = self.global_config_dir / "plugins"
            if glob_pdir.is_dir():
                for child in sorted(glob_pdir.iterdir()):
                    if child.is_dir():
                        candidate_plugin_roots.append(child.resolve())

        seen_dirs: set[Path] = set()
        for p_root in candidate_plugin_roots:
            if p_root in seen_dirs or not self._looks_like_plugin_dir(p_root):
                continue
            seen_dirs.add(p_root)
            self._ingest_plugin_dir(p_root, enabled_overrides)

        # Also load standalone workspace skills/agents under `.agents/skills` & `.agents/agents`
        for ws_base in (self.workspace_root / ".agents", self.workspace_root / ".agent"):
            if (ws_base / "skills").is_dir():
                self._ingest_skills_dir(ws_base / "skills", plugin_name="", plugin_root=ws_base.resolve())
            if (ws_base / "agents").is_dir():
                self._ingest_personas_dir(ws_base / "agents", plugin_name="", plugin_root=ws_base.resolve())

    @staticmethod
    def _looks_like_plugin_dir(path: Path) -> bool:
        markers = (
            path / "plugin.json",
            path / ".antigravity-plugin" / "plugin.json",
            path / ".gemini-plugin" / "plugin.json",
            path / ".claude-plugin" / "plugin.json",
            path / ".codex-plugin" / "plugin.json",
        )
        return any(m.is_file() for m in markers) or (path / "skills").is_dir()

    @staticmethod
    def _read_manifest(path: Path) -> dict[str, Any]:
        for cand in (
            path / "plugin.json",
            path / ".antigravity-plugin" / "plugin.json",
            path / ".gemini-plugin" / "plugin.json",
            path / ".claude-plugin" / "plugin.json",
            path / ".codex-plugin" / "plugin.json",
        ):
            if cand.is_file():
                try:
                    data = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        return data
                except Exception:  # noqa: BLE001
                    pass
        return {}

    def _ingest_plugin_dir(self, p_root: Path, enabled_overrides: dict[str, bool]) -> None:
        manifest = self._read_manifest(p_root)
        dir_key = p_root.name
        default_enabled = not bool(manifest.get("disabled", False))
        is_enabled = enabled_overrides.get(dir_key, default_enabled)
        if not is_enabled:
            return

        p_name = str(manifest.get("name") or dir_key).strip()
        if p_name in self.plugins:
            # Higher-priority plugin already registered
            return

        plugin = DiscoveredPlugin(
            name=p_name,
            display_name=str(manifest.get("displayName") or p_name),
            version=str(manifest.get("version") or "0.0.0"),
            description=str(manifest.get("description") or ""),
            root_dir=p_root,
        )

        # Rules under `rules/*.md`
        rules_dir = p_root / "rules"
        if rules_dir.is_dir():
            for rf in sorted(rules_dir.glob("*.md")):
                try:
                    _, rbody = parse_markdown_frontmatter(rf.read_text(encoding="utf-8"))
                    if rbody:
                        plugin.rules.append(rbody)
                except Exception:  # noqa: BLE001
                    pass

        if p_root not in self.allowed_read_roots:
            self.allowed_read_roots.append(p_root)

        if (p_root / "skills").is_dir():
            plugin.skills = self._ingest_skills_dir(p_root / "skills", plugin_name=p_name, plugin_root=p_root)
        if (p_root / "agents").is_dir():
            plugin.personas = self._ingest_personas_dir(
                p_root / "agents", plugin_name=p_name, plugin_root=p_root
            )

        self.plugins[p_name] = plugin

    def _ingest_skills_dir(
        self, skills_dir: Path, plugin_name: str, plugin_root: Path
    ) -> list[PluginSkill]:
        loaded: list[PluginSkill] = []
        if plugin_root not in self.allowed_read_roots:
            self.allowed_read_roots.append(plugin_root)

        for skill_md in sorted(skills_dir.glob("*/SKILL.md")):
            try:
                raw = skill_md.read_text(encoding="utf-8")
            except Exception:  # noqa: BLE001
                continue
            meta, body = parse_markdown_frontmatter(raw)
            s_name = str(meta.get("name") or skill_md.parent.name).strip()
            desc = str(meta.get("description") or "").strip()
            disable_auto = bool(meta.get("disable-model-invocation", False))
            skill = PluginSkill(
                name=s_name,
                plugin_name=plugin_name,
                description=desc,
                skill_path=skill_md.resolve(),
                plugin_root=plugin_root,
                body=body,
                disable_model_invocation=disable_auto,
            )
            loaded.append(skill)
            if s_name not in self.skills:
                self.skills[s_name] = skill
            for cmd in skill.slash_commands:
                low_cmd = cmd.lower()
                if low_cmd not in self.skills_by_command:
                    self.skills_by_command[low_cmd] = skill
        return loaded

    def _ingest_personas_dir(
        self, agents_dir: Path, plugin_name: str, plugin_root: Path
    ) -> list[PluginPersona]:
        loaded: list[PluginPersona] = []
        if plugin_root not in self.allowed_read_roots:
            self.allowed_read_roots.append(plugin_root)

        for agent_md in sorted(agents_dir.glob("*.md")):
            try:
                raw = agent_md.read_text(encoding="utf-8")
            except Exception:  # noqa: BLE001
                continue
            meta, body = parse_markdown_frontmatter(raw)
            stem = agent_md.stem
            p_name = str(meta.get("name") or stem).strip()
            desc = str(meta.get("description") or "").strip()

            aliases = {
                p_name.lower(),
                stem.lower(),
                stem.lower().replace("_", "-"),
                p_name.lower().replace("-", "_"),
                f"agents/{agent_md.name}".lower(),
                agent_md.name.lower(),
            }
            if plugin_name:
                aliases.add(f"{plugin_name.lower()}:{p_name.lower()}")
                aliases.add(f"{plugin_name.lower()}-{stem.lower().replace('_', '-')}")
                aliases.add(f"{plugin_name.lower()}-{stem.lower()}")

            persona = PluginPersona(
                name=p_name,
                plugin_name=plugin_name,
                description=desc,
                persona_path=agent_md.resolve(),
                plugin_root=plugin_root,
                system_prompt=body,
                aliases=sorted(aliases),
            )
            loaded.append(persona)
            if p_name not in self.personas:
                self.personas[p_name] = persona
            for al in persona.aliases:
                if al not in self.personas_by_alias:
                    self.personas_by_alias[al] = persona
        return loaded

    def resolve_skill_command(self, slash_cmd: str) -> PluginSkill | None:
        """Look up a skill by `/egm-brainstorm` or `/egm:egm-brainstorm`."""
        key = slash_cmd.strip().lower()
        if not key.startswith("/"):
            key = "/" + key
        return self.skills_by_command.get(key)

    def resolve_persona(self, identifier: str) -> PluginPersona | None:
        """Resolve a subagent persona by canonical name, stem, or `agents/<file>.md`."""
        clean = identifier.strip().lower().strip("`'\"")
        if clean in self.personas_by_alias:
            return self.personas_by_alias[clean]
        # Handle full path ending with `/agents/<file>.md`
        if "/agents/" in clean:
            tail = "agents/" + clean.rsplit("/agents/", 1)[-1]
            if tail in self.personas_by_alias:
                return self.personas_by_alias[tail]
        base = Path(clean).stem.lower()
        return self.personas_by_alias.get(base)

    def all_slash_commands(self) -> list[str]:
        """Return sorted slash commands exposed by all enabled plugins."""
        return sorted(self.skills_by_command.keys())

    def format_progressive_disclosure_catalog(self) -> str:
        """Compact summary of installed plugins, auto-activatable skills, and subagent personas."""
        if not self.plugins and not self.skills and not self.personas:
            return ""

        lines: list[str] = []
        auto_skills = [s for s in self.skills.values() if not s.disable_model_invocation]
        manual_skills = [s for s in self.skills.values() if s.disable_model_invocation]

        if auto_skills:
            lines.append("Available Skills (read `SKILL.md` via `ws_read` when relevant):")
            for s in auto_skills:
                lines.append(f"- `{s.name}` (`{s.skill_path}`): {s.description}")

        if manual_skills:
            cmds_preview = ", ".join(f"`/{s.name}`" for s in manual_skills[:10])
            lines.append(
                f"Installed Slash-Command Workflows (user invokes explicitly): {cmds_preview}"
            )

        if self.personas:
            lines.append("Registered Fresh-Context Subagents (spawn via `invoke_subagent`):")
            for p in self.personas.values():
                lines.append(f"- `{p.name}` (`{p.persona_path}`): {p.description}")

        return "\n".join(lines)

    def build_active_skill_prompt_block(self, skill: PluginSkill) -> str:
        """Build the system-prompt directive block for an active multi-turn plugin skill (e.g. EGM)."""
        sibling_personas = [
            p for p in self.personas.values() if p.plugin_root == skill.plugin_root
        ] or list(self.personas.values())

        persona_lines = "\n".join(
            f"  - `{p.name}` (file: `{p.persona_path}`): {p.description}"
            for p in sibling_personas
        )

        standards_dir = skill.plugin_root / "resources" / "document_standards"
        standards_note = ""
        if standards_dir.is_dir():
            stds = sorted(f.name for f in standards_dir.glob("*.md"))
            if stds:
                standards_note = (
                    f"- Bundled Document Standards Directory: `{standards_dir}` "
                    f"({', '.join(f'`{s}`' for s in stds)})\n"
                )

        exec_instr = skill.plugin_root / "resources" / "execution_instructions.md"
        exec_note = (
            f"- Shared Execution Instructions: `{exec_instr}` (readable directly via `ws_read`)\n"
            if exec_instr.is_file()
            else ""
        )

        return (
            f"=== ACTIVE PLUGIN WORKFLOW: `{skill.qualified_name}` ===\n"
            f"- Plugin Root (`<plugin-root>` / `CLAUDE_PLUGIN_ROOT`): `{skill.plugin_root}`\n"
            f"- Skill File: `{skill.skill_path}`\n"
            f"- Working / Artifact Directory: `{self.workspace_root}` (write deliverable `.md` files here via `write_file`)\n"
            f"{exec_note}"
            f"{standards_note}"
            f"- Subagent Delegation Rules in HASE:\n"
            f"  * HASE provides genuine fresh-context, read-only Goldfish subagents via the `invoke_subagent` tool (`name`, `role`, `prompt`).\n"
            f"  * Emit multiple `invoke_subagent` tool calls in the SAME assistant turn to execute Goldfish reviewers in PARALLEL.\n"
            f"  * Subagent nesting is disabled (subagents are read-only Goldfish): ALWAYS use **direct parallel dispatch** of individual reviewers (`egm-zoom-out`, `egm-design`, `egm-comprehension`, etc.) from this root Elephant agent rather than delegating to `egm-synthesizer` or `egm-bootstrap-orchestrator`, and compile/write the report file yourself via `write_file`.\n"
            f"  * Interactive single-select gates use the `ask_question` tool (emit visible chat prose explaining context/file path alongside or before invoking `ask_question`).\n"
            + (f"- Registered Personas for `invoke_subagent`:\n{persona_lines}\n" if persona_lines else "")
            + f"\n--- BEGIN SKILL INSTRUCTIONS (`{skill.name}`) ---\n"
            f"{skill.body}\n"
            f"--- END SKILL INSTRUCTIONS (`{skill.name}`) ---"
        )
