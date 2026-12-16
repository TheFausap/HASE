"""CLI entry point for `hase-chat`: the Self-Evolving HASE Brainstorming REPL."""

from __future__ import annotations

import argparse
from pathlib import Path

from hase.agent.repl import BrainstormREPL
from hase.backends.strata_api import StrataAPIBackend
from hase.backends.torch_grpo import TorchGRPOBackend
from hase.backends.vllm_sleep_lora import VLLMSleepWakeLoRABackend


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
        choices=["strata", "vllm_lora", "torch"],
        default="strata",
        help="LLM policy backend (`strata`, `vllm_lora` for online sleep/wake LoRA co-evolution, or `torch`)",
    )
    parser.add_argument("--strata-url", default=None, help="OpenAI-compatible vLLM / Strata base URL")
    parser.add_argument("--strata-key", default=None, help="vLLM / Strata API key")
    parser.add_argument("--strata-model", default=None, help="Model ID on vLLM / Strata (defaults to STRATA_MODEL/.env)")
    parser.add_argument("--torch-model", default="tiny", help="Local HF model path or 'tiny'")
    parser.add_argument(
        "--lora-model",
        default=None,
        help="HF model ID/path (or 'tiny') for online vLLM sleep/wake LoRA training (`--backend vllm_lora`)",
    )
    parser.add_argument("--lora-rank", type=int, default=8, help="LoRA rank r (`--backend vllm_lora`)")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha (`--backend vllm_lora`)")
    parser.add_argument("--lora-lr", type=float, default=1e-4, help="LoRA learning rate (`--backend vllm_lora`)")
    parser.add_argument(
        "--lora-device",
        default=None,
        help="PyTorch training device for co-located `--backend vllm_lora` ('cuda' or 'cpu')",
    )
    parser.add_argument(
        "--lora-adapter-name",
        default="hase-online-lora",
        help="Dynamic LoRA adapter name registered on vLLM (`--backend vllm_lora`)",
    )
    parser.add_argument(
        "--vllm-lora-path",
        default=None,
        help="Adapter directory path as mounted inside vLLM container (or HASE_VLLM_LORA_PATH in .env)",
    )
    parser.add_argument(
        "--sleep-level",
        type=int,
        choices=[1, 2],
        default=1,
        help="vLLM `/sleep` offload level during `--backend vllm_lora` updates (default: 1)",
    )
    parser.add_argument(
        "--adapter-sync-cmd",
        default=None,
        help="Optional shell command hook to sync adapter dir before `/v1/load_lora_adapter`",
    )
    parser.add_argument(
        "--lora-worker-url",
        default=None,
        help="Optional zero-SSH HTTP `hase-lora-worker` URL on the vLLM host (e.g. http://<vllm-ip>:9101) for online LoRA and/or LatentMAS `/latent`",
    )
    parser.add_argument(
        "--lora-worker-key",
        default=None,
        help="Optional Bearer key for `:9101` worker if different from `--strata-key` / `STRATA_API_KEY` (or `HASE_LORA_WORKER_KEY` in .env)",
    )
    parser.add_argument(
        "--latent-model",
        default=None,
        help="Optional HuggingFace CausalLM ID/path (or 'tiny') for LatentMAS continuous multi-agent collaboration (`/latent` & `latent_collaborate`)",
    )
    parser.add_argument(
        "--latent-steps",
        type=int,
        default=16,
        help="Default continuous latent thought steps m per upstream agent in `/latent` (default: 16)",
    )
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
        help="Disable GRPO behavioral prior & LoRA updates (evolve `.hase/` harness only)",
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
        help="Optional vLLM / llama-server / Strata webhook URL to hot-reload offline exported LoRA adapters",
    )
    parser.add_argument(
        "--plugin-dir",
        action="append",
        default=[],
        help="Additional Agent Plugin directory to mount alongside `~/.gemini/config/plugins/` and `.agents/plugins/`",
    )
    args = parser.parse_args(argv)

    ws_root = Path(args.workspace).resolve()
    if args.backend == "vllm_lora":
        default_adapter_dir = ws_root / ".hase" / "adapters" / "latest"
        policy = VLLMSleepWakeLoRABackend(
            base_url=args.strata_url,
            api_key=args.strata_key,
            model=args.strata_model,
            lora_model_name_or_path=args.lora_model,
            adapter_dir=default_adapter_dir,
            vllm_adapter_path=args.vllm_lora_path,
            adapter_name=args.lora_adapter_name,
            sleep_level=args.sleep_level,
            lora_r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_lr=args.lora_lr,
            train_device=args.lora_device,
            adapter_sync_cmd=args.adapter_sync_cmd,
            lora_worker_url=args.lora_worker_url,
            lora_worker_key=args.lora_worker_key,
            freeze_policy=args.freeze_policy,
            timeout=args.request_timeout,
        )
    elif args.backend == "strata":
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
        workspace_root=ws_root,
        policy=policy,
        max_tool_steps=args.max_tool_steps,
        max_tokens_per_turn=args.max_tokens,
        default_fanout=args.fanout,
        enable_thinking=args.enable_thinking,
        auto_evolve_on_exit=args.auto_evolve,
        shell_policy=shell_pol,
        resume_turns=0 if args.fresh else 6,
        lora_reload_url=args.lora_reload_url,
        lora_worker_url=args.lora_worker_url,
        lora_worker_key=args.lora_worker_key,
        latent_model=args.latent_model,
        default_latent_steps=args.latent_steps,
        extra_plugin_dirs=[Path(p).resolve() for p in args.plugin_dir],
    )
    return repl.run_interactive()


if __name__ == "__main__":
    raise SystemExit(main())
