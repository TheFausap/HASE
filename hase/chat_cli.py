"""CLI entry point for `hase-chat`: the Self-Evolving HASE Brainstorming REPL."""

from __future__ import annotations

import argparse
from pathlib import Path

from hase.agent.repl import BrainstormREPL
from hase.backends.strata_api import StrataAPIBackend
from hase.backends.torch_grpo import TorchGRPOBackend


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="HASE Self-Evolving Interactive Brainstorming Agent"
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Project workspace directory (stores persistent harness & memories in `<workspace>/.hase/`)",
    )
    parser.add_argument(
        "--backend",
        choices=["strata", "torch"],
        default="strata",
        help="LLM policy backend (default: strata)",
    )
    parser.add_argument("--strata-url", default=None, help="OpenAI-compatible Strata base URL")
    parser.add_argument("--strata-key", default=None, help="Strata API key")
    parser.add_argument("--strata-model", default="qwen3.8-flash-next", help="Model ID on Strata")
    parser.add_argument("--torch-model", default="tiny", help="Local HF model path or 'tiny'")
    parser.add_argument(
        "--fanout",
        type=int,
        default=3,
        help="Default number of candidate angles for `/fanout` (default: 3)",
    )
    parser.add_argument(
        "--max-tool-steps",
        type=int,
        default=32,
        help="Max workspace read/edit/shell tool rounds per turn before synthesis (default: 32)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="Max output tokens per LLM call (default: 16384)",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=300.0,
        help="Per-turn read timeout in seconds before retrying/waiting (default: 300.0)",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable extended `<think>` traces on Strata turns",
    )
    parser.add_argument(
        "--freeze-policy",
        action="store_true",
        help="Disable GRPO behavioral prior updates (evolve `.hase/` harness only)",
    )
    parser.add_argument(
        "--auto-evolve",
        action="store_true",
        help="Automatically run `/evolve` on `/quit` if new feedback/mistakes occurred",
    )
    parser.add_argument(
        "--allow-shell",
        action="store_true",
        help="Auto-approve `<bash>` shell commands without prompting (toggleable via `/shell`)",
    )
    parser.add_argument(
        "--deny-shell",
        action="store_true",
        help="Disable `<bash>` shell execution initially (toggleable via `/shell`)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start with an empty chat window instead of auto-resuming the last 6 turns from `.hase/episodes.jsonl`",
    )
    parser.add_argument(
        "--lora-reload-url",
        default=None,
        help="Optional vLLM / llama-server / Strata webhook URL to hot-reload exported LoRA adapters",
    )
    parser.add_argument(
        "--plugin-dir",
        action="append",
        default=[],
        help="Additional Agent Plugin directory to mount alongside `~/.gemini/config/plugins/` and `.agents/plugins/`",
    )
    args = parser.parse_args(argv)

    if args.backend == "strata":
        policy = StrataAPIBackend(
            base_url=args.strata_url,
            api_key=args.strata_key,
            model=args.strata_model,
            freeze_policy=args.freeze_policy,
            timeout=args.request_timeout,
        )
    else:
        policy = TorchGRPOBackend(
            model_name_or_path=args.torch_model,
            freeze_policy=args.freeze_policy,
        )

    shell_pol = "allow" if args.allow_shell else ("deny" if args.deny_shell else "ask")
    repl = BrainstormREPL(
        workspace_root=Path(args.workspace).resolve(),
        policy=policy,
        max_tool_steps=args.max_tool_steps,
        max_tokens_per_turn=args.max_tokens,
        default_fanout=args.fanout,
        enable_thinking=args.enable_thinking,
        auto_evolve_on_exit=args.auto_evolve,
        shell_policy=shell_pol,
        resume_turns=0 if args.fresh else 6,
        lora_reload_url=args.lora_reload_url,
        extra_plugin_dirs=[Path(p).resolve() for p in args.plugin_dir],
    )
    return repl.run_interactive()


if __name__ == "__main__":
    raise SystemExit(main())
