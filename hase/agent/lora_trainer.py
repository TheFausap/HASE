"""Zero-Copy PyTorch LoRA GRPO Trainer, PEFT `.safetensors` Exporter, & Server Hot-Reload.

Closes HASE's neural weight co-evolution loop (§3.3, §4.1.2, Appendix D):
  - Injects genuine low-rank `LoRALinear` adapters (`W_0 x + (α/r) B A x`, base `W_0` frozen)
    into HuggingFace `AutoModelForCausalLM` (e.g. `gpt2`, `Qwen/Qwen3-4B-*`) or `TinyCausalLM`.
  - Evaluates exact reference log-probabilities `log π_ref` via a zero-copy `disable_lora(model)`
    context manager (requiring ZERO duplicate base-model memory!).
  - Optimizes LoRA matrices `(A, B)` on `.hase/trajectories.jsonl` (and `.hase/episodes.jsonl`)
    using entropic adaptive-β group advantages and `grpo_surrogate_loss`.
  - Exports standard HuggingFace PEFT format (`adapter_model.safetensors` + `adapter_config.json`)
    into `.hase/adapters/latest/`, plus optional HTTP hot-swap hooks for vLLM, `llama-server`,
    or custom Strata reload endpoints.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors

from hase.agent.store import HASEBrainstormStore, LoggedTrajectory
from hase.backends.torch_grpo import TinyCausalLM, _ByteTokenizer
from hase.grpo import compute_entropic_advantages, grpo_surrogate_loss

# vLLM-safe attention-only defaults for HuggingFace CausalLMs (works cleanly on both dense & MoE models!)
HF_ATTENTION_TARGET_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "c_attn",
    "c_proj",
)

TINY_TARGET_SUFFIXES = (
    "linear1",
    "linear2",
    "out_proj",
)

DEFAULT_TARGET_SUFFIXES = HF_ATTENTION_TARGET_SUFFIXES + TINY_TARGET_SUFFIXES


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around a frozen `nn.Linear` (or Conv1D-like 2D weight) layer."""

    def __init__(
        self,
        base_layer: nn.Module,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        # Handle both standard nn.Linear (out, in) and HF GPT-2 Conv1D (in, out)
        weight = getattr(base_layer, "weight")
        is_conv1d = type(base_layer).__name__ == "Conv1D"
        self.is_conv1d = is_conv1d
        if is_conv1d:
            in_features, out_features = int(weight.shape[0]), int(weight.shape[1])
        else:
            out_features, in_features = int(weight.shape[0]), int(weight.shape[1])

        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = float(lora_alpha) / float(max(1, r))
        self.dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        # Standard PEFT parameter shapes: lora_A is (r, in_features), lora_B is (out_features, r)
        self.lora_A = nn.Parameter(
            torch.empty((r, in_features), dtype=torch.float32, device=weight.device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((out_features, r), dtype=torch.float32, device=weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_enabled: bool = True

    @property
    def weight(self) -> torch.Tensor:
        w = self.base_layer.weight
        if not self.lora_enabled or self.r <= 0:
            return w
        delta = (self.lora_B @ self.lora_A) * self.scaling
        if self.is_conv1d:
            delta = delta.t()
        return w + delta.to(w.dtype)

    @property
    def bias(self) -> torch.Tensor | None:
        return getattr(self.base_layer, "bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if not self.lora_enabled or self.r <= 0:
            return base_out
        x_f = self.dropout(x.to(self.lora_A.dtype))
        delta = F.linear(F.linear(x_f, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(base_out.dtype)


def inject_lora_modules(
    model: nn.Module,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_suffixes: tuple[str, ...] = DEFAULT_TARGET_SUFFIXES,
) -> list[str]:
    """Freeze all base parameters and replace matching projections with `LoRALinear`."""
    for p in model.parameters():
        p.requires_grad = False

    replaced_names: list[str] = []
    # Collect `(parent_module, attr_name, full_name, child_module)` first to avoid mutating while iterating
    candidates: list[tuple[nn.Module, str, str, nn.Module]] = []
    for full_name, module in model.named_modules():
        if not full_name:
            continue
        is_linear_like = isinstance(module, nn.Linear) or type(module).__name__ == "Conv1D"
        if not is_linear_like:
            continue
        if any(full_name.endswith(sfx) for sfx in target_suffixes):
            parts = full_name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            candidates.append((parent, parts[-1], full_name, module))

    for parent, attr, full_name, child in candidates:
        setattr(
            parent,
            attr,
            LoRALinear(child, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout),
        )
        replaced_names.append(full_name)

    return replaced_names


@contextlib.contextmanager
def disable_lora(model: nn.Module) -> Iterator[None]:
    """Temporarily disable all `LoRALinear` adapters to evaluate exact frozen π_ref."""
    lora_mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    prev_states = [m.lora_enabled for m in lora_mods]
    try:
        for m in lora_mods:
            m.lora_enabled = False
        yield
    finally:
        for m, st in zip(lora_mods, prev_states):
            m.lora_enabled = st


def export_peft_safetensors(
    model: nn.Module,
    output_dir: Path,
    base_model_name: str,
    r: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules: list[str],
    metrics: dict[str, Any],
) -> Path:
    """Save PEFT-compatible `adapter_model.safetensors` and `adapter_config.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            prefix = f"base_model.model.{name}"
            tensors[f"{prefix}.lora_A.weight"] = module.lora_A.detach().cpu().contiguous()
            tensors[f"{prefix}.lora_B.weight"] = module.lora_B.detach().cpu().contiguous()

    save_safetensors(tensors, str(output_dir / "adapter_model.safetensors"))

    short_targets = sorted({n.split(".")[-1] for n in target_modules})
    peft_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_name,
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": short_targets,
        "bias": "none",
        "inference_mode": True,
    }
    (output_dir / "adapter_config.json").write_text(
        json.dumps(peft_cfg, indent=2), encoding="utf-8"
    )
    (output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return output_dir


def reload_lora_on_server(
    reload_url: str,
    adapter_dir: Path,
    adapter_name: str = "hase-latest",
    api_key: str | None = None,
    load_inplace: bool = True,
) -> dict[str, Any]:
    """Trigger hot-swap LoRA reload on vLLM (`load_inplace` + unload fallback), `llama-server`, or Strata."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = reload_url.rstrip("/")
    try:
        if url.endswith("/v1/load_lora_adapter"):
            payload: Any = {"lora_name": adapter_name, "lora_path": str(adapter_dir)}
            if load_inplace:
                payload["load_inplace"] = True
            resp = requests.post(url, headers=headers, json=payload, timeout=30.0)
            if resp.status_code in {400, 404, 409, 422} and load_inplace:
                # First-time load or older vLLM without `load_inplace`: unload if present, then plain load
                unload_url = url[: -len("/load_lora_adapter")] + "/unload_lora_adapter"
                requests.post(
                    unload_url,
                    headers=headers,
                    json={"lora_name": adapter_name},
                    timeout=15.0,
                )
                resp = requests.post(
                    url,
                    headers=headers,
                    json={"lora_name": adapter_name, "lora_path": str(adapter_dir)},
                    timeout=30.0,
                )
            return {
                "ok": resp.status_code < 400,
                "status_code": resp.status_code,
                "body": resp.text[:300],
            }
        if url.endswith("/lora-adapters"):
            payload = [{"id": 0, "scale": 1.0, "path": str(adapter_dir)}]
        else:
            payload = {
                "action": "reload_lora",
                "adapter_name": adapter_name,
                "adapter_dir": str(adapter_dir),
            }
        resp = requests.post(url, headers=headers, json=payload, timeout=15.0)
        return {
            "ok": resp.status_code < 400,
            "status_code": resp.status_code,
            "body": resp.text[:300],
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def build_turn_batch_from_store(
    store: HASEBrainstormStore,
    aligned_harness: Any | None = None,
    max_trajectories: int = 32,
) -> tuple[list[dict[str, Any]], int, str | None]:
    """Collect logged `hase-chat` trajectories/episodes and compute entropic GRPO turn advantages.

    Returns `(turn_batch, num_trajectories, skip_reason)` ready for `VLLMSleepWakeLoRABackend.update_from_turn_batch`.
    """
    harness = aligned_harness or store.load_harness()
    trajs = store.list_trajectories()
    if len(trajs) >= 2:
        trajs = trajs[-max_trajectories:]
    else:
        trajs = []
        for ep in store.list_episodes()[-max_trajectories:]:
            trajs.append(
                LoggedTrajectory(
                    episode_id=ep.episode_id,
                    group_id=ep.group_id or "session_pool",
                    session_id=ep.session_id,
                    query=ep.query,
                    lens=ep.lens,
                    steps=[
                        {
                            "prompt_messages": [
                                {"role": "system", "content": harness.files.get("prompt.md", "")},
                                {"role": "user", "content": ep.query},
                            ],
                            "assistant_text": ep.response,
                        }
                    ],
                    final_response=ep.response,
                    proxy_score=ep.proxy_score,
                    oracle_score=ep.oracle_score,
                    timestamp=ep.timestamp,
                )
            )

    if len(trajs) < 2:
        return [], len(trajs), "Need at least 2 logged trajectories/episodes."

    by_group: dict[str, list[LoggedTrajectory]] = defaultdict(list)
    singletons: list[LoggedTrajectory] = []
    temp_groups: dict[str, list[LoggedTrajectory]] = defaultdict(list)
    for tr in trajs:
        temp_groups[tr.group_id].append(tr)
    for gid, items in temp_groups.items():
        if len(items) >= 2:
            by_group[gid].extend(items)
        else:
            singletons.extend(items)
    if len(singletons) >= 2:
        by_group["pooled_session"] = singletons
    elif singletons and by_group:
        first_k = next(iter(by_group))
        by_group[first_k].extend(singletons)

    turn_batch: list[dict[str, Any]] = []
    for items in by_group.values():
        rewards: list[float] = []
        for tr in items:
            if tr.oracle_score is not None:
                rewards.append(float(tr.oracle_score))
            else:
                sc, _, _ = store.run_critic(tr.query, tr.final_response, harness=harness)
                rewards.append(float(sc))
        advs = compute_entropic_advantages(rewards, target_entropy_ratio=0.75)
        for tr, adv in zip(items, advs):
            if abs(adv) < 1e-6:
                continue
            for st in tr.steps[:4]:
                turn_batch.append(
                    {
                        "prompt_messages": st.get("prompt_messages", []),
                        "assistant_text": st.get("assistant_text", ""),
                        "advantage": float(adv),
                    }
                )

    if not turn_batch:
        return [], len(trajs), "All trajectory rewards were identical (zero advantage variance)."
    return turn_batch, len(trajs), None


class LoRAGRPOTrainer:
    """Offline/On-demand PyTorch LoRA GRPO Trainer over `.hase/trajectories.jsonl`."""

    def __init__(
        self,
        store: HASEBrainstormStore,
        model_name_or_path: str = "tiny",
        device: str = "cpu",
        r: int = 8,
        lora_alpha: int = 16,
        lr: float = 2e-4,
        clip_eps: float = 0.2,
        kl_coef: float = 0.02,
        epochs: int = 3,
    ) -> None:
        self.store = store
        self.model_name = model_name_or_path
        self.device = torch.device(device)
        self.r = r
        self.lora_alpha = lora_alpha
        self.lr = lr
        self.clip_eps = clip_eps
        self.kl_coef = kl_coef
        self.epochs = epochs

        if model_name_or_path == "tiny":
            self.is_hf = False
            self.tokenizer: Any = _ByteTokenizer()
            self.model: nn.Module = TinyCausalLM().to(self.device)
            self.eos_id = _ByteTokenizer.EOS_ID
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.is_hf = True
            preferred_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_name_or_path, local_files_only=True, trust_remote_code=True
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name_or_path,
                    local_files_only=True,
                    trust_remote_code=True,
                    dtype=preferred_dtype,
                ).to(self.device)
            except OSError:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_name_or_path, trust_remote_code=True
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name_or_path,
                    trust_remote_code=True,
                    dtype=preferred_dtype,
                ).to(self.device)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.eos_id = int(self.tokenizer.eos_token_id)

        target_suffixes = (
            HF_ATTENTION_TARGET_SUFFIXES if self.is_hf else TINY_TARGET_SUFFIXES
        )
        self.target_modules = inject_lora_modules(
            self.model,
            r=self.r,
            lora_alpha=self.lora_alpha,
            target_suffixes=target_suffixes,
        )
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.trainable_param_count = sum(p.numel() for p in trainable)
        self.optimizer = torch.optim.AdamW(trainable, lr=self.lr)

    def _encode_pair(
        self, prompt_messages: list[dict[str, str]], assistant_text: str
    ) -> tuple[list[int], list[int]]:
        prompt_str = (
            "\n".join(f"[{m.get('role', 'user').upper()}]\n{m.get('content', '')}" for m in prompt_messages)
            + "\n[ASSISTANT]\n"
        )
        if self.is_hf:
            p_ids = [
                int(x)
                for x in self.tokenizer.encode(prompt_str, truncation=True, max_length=512)
            ]
            r_ids = [
                int(x)
                for x in self.tokenizer.encode(
                    assistant_text, add_special_tokens=False, truncation=True, max_length=256
                )
            ] or [self.eos_id]
            return p_ids, r_ids
        p_ids = self.tokenizer.encode(prompt_str, max_len=512)
        r_ids = list(assistant_text.encode("utf-8", errors="replace"))[:256] + [self.eos_id]
        return p_ids, r_ids

    def _forward_logprobs(self, p_ids: list[int], r_ids: list[int]) -> torch.Tensor:
        full = torch.tensor([p_ids + r_ids], dtype=torch.long, device=self.device)
        out = self.model(full)
        logits = out.logits if hasattr(out, "logits") else out
        P, R = len(p_ids), len(r_ids)
        pred = logits[0, P - 1 : P - 1 + R, :]
        lps = F.log_softmax(pred, dim=-1)
        tgt = torch.tensor(r_ids, dtype=torch.long, device=self.device).unsqueeze(-1)
        return lps.gather(dim=-1, index=tgt).squeeze(-1)

    def _collect_training_trajectories(self) -> list[LoggedTrajectory]:
        trajs = self.store.list_trajectories()
        if len(trajs) >= 2:
            return trajs[-32:]
        # Fallback: synthesize single-step trajectories from `episodes.jsonl`
        harness = self.store.load_harness()
        synth: list[LoggedTrajectory] = []
        for ep in self.store.list_episodes()[-32:]:
            synth.append(
                LoggedTrajectory(
                    episode_id=ep.episode_id,
                    group_id=ep.group_id or "session_pool",
                    session_id=ep.session_id,
                    query=ep.query,
                    lens=ep.lens,
                    steps=[
                        {
                            "prompt_messages": [
                                {"role": "system", "content": harness.files.get("prompt.md", "")},
                                {"role": "user", "content": ep.query},
                            ],
                            "assistant_text": ep.response,
                        }
                    ],
                    final_response=ep.response,
                    proxy_score=ep.proxy_score,
                    oracle_score=ep.oracle_score,
                    timestamp=ep.timestamp,
                )
            )
        return synth

    def train_and_export(
        self,
        reload_url: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        """Run multi-epoch token-level GRPO on LoRA parameters and save PEFT `.safetensors`."""
        trajs = self._collect_training_trajectories()
        if len(trajs) < 2:
            return {"updated": False, "reason": "Need at least 2 logged trajectories/episodes."}

        harness = self.store.load_harness()
        # Group by `group_id` when `/fanout` groups exist; pool singleton turns together
        by_group: dict[str, list[LoggedTrajectory]] = defaultdict(list)
        singletons: list[LoggedTrajectory] = []
        temp_groups: dict[str, list[LoggedTrajectory]] = defaultdict(list)
        for tr in trajs:
            temp_groups[tr.group_id].append(tr)
        for gid, items in temp_groups.items():
            if len(items) >= 2:
                by_group[gid].extend(items)
            else:
                singletons.extend(items)
        if len(singletons) >= 2:
            by_group["pooled_session"] = singletons
        elif singletons and by_group:
            first_k = next(iter(by_group))
            by_group[first_k].extend(singletons)

        # Build `(p_ids, r_ids, advantage)` turn records across groups
        turn_items: list[tuple[list[int], list[int], float]] = []
        for items in by_group.values():
            rewards: list[float] = []
            for tr in items:
                if tr.oracle_score is not None:
                    rewards.append(float(tr.oracle_score))
                else:
                    sc, _, _ = self.store.run_critic(
                        tr.query, tr.final_response, harness=harness
                    )
                    rewards.append(float(sc))
            advs = compute_entropic_advantages(rewards, target_entropy_ratio=0.75)
            for tr, adv in zip(items, advs):
                if abs(adv) < 1e-6:
                    continue
                for st in tr.steps[:3]:
                    p_ids, r_ids = self._encode_pair(
                        st.get("prompt_messages", []), st.get("assistant_text", "")
                    )
                    turn_items.append((p_ids, r_ids, float(adv)))

        if not turn_items:
            return {"updated": False, "reason": "All trajectory rewards were identical (zero advantage variance)."}

        # Precompute `old_logprobs` and zero-copy `ref_logprobs` (`disable_lora`)
        self.model.eval()
        old_lps_list: list[torch.Tensor] = []
        ref_lps_list: list[torch.Tensor] = []
        with torch.no_grad():
            for p_ids, r_ids, _ in turn_items:
                old_lps_list.append(self._forward_logprobs(p_ids, r_ids).detach())
            with disable_lora(self.model):
                for p_ids, r_ids, _ in turn_items:
                    ref_lps_list.append(self._forward_logprobs(p_ids, r_ids).detach())

        self.model.train()
        init_loss = 0.0
        final_loss = 0.0
        final_kl = 0.0
        step_count = 0

        for ep_idx in range(self.epochs):
            self.optimizer.zero_grad()
            losses: list[torch.Tensor] = []
            kls: list[float] = []
            for idx, (p_ids, r_ids, adv) in enumerate(turn_items):
                new_lps = self._forward_logprobs(p_ids, r_ids)
                loss, m = grpo_surrogate_loss(
                    new_logprobs=new_lps,
                    old_logprobs=old_lps_list[idx],
                    ref_logprobs=ref_lps_list[idx],
                    advantage=adv,
                    clip_eps=self.clip_eps,
                    kl_coef=self.kl_coef,
                )
                losses.append(loss)
                kls.append(m["kl"])
                step_count += 1

            mean_loss = torch.stack(losses).mean()
            if ep_idx == 0:
                init_loss = float(mean_loss.item())
            final_loss = float(mean_loss.item())
            final_kl = sum(kls) / max(1, len(kls))
            mean_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], max_norm=1.0
            )
            self.optimizer.step()

        ts = int(time.time())
        version_dir = self.store.adapters_dir / f"adapter_{ts}"
        latest_dir = self.store.adapters_dir / "latest"

        gguf_export_hint = (
            f"llama-export-lora -m <PATH_TO_BASE_GGUF> --lora-Merged -o {latest_dir}/hase_lora.gguf"
        )
        metrics: dict[str, Any] = {
            "updated": True,
            "base_model": self.model_name,
            "lora_r": self.r,
            "lora_alpha": self.lora_alpha,
            "trainable_params": self.trainable_param_count,
            "num_trajectories": len(trajs),
            "active_turns": len(turn_items),
            "epochs": self.epochs,
            "steps": step_count,
            "init_loss": round(init_loss, 6),
            "loss": round(final_loss, 6),
            "kl": round(final_kl, 6),
            "gguf_export_hint": gguf_export_hint,
            "timestamp": ts,
        }

        export_peft_safetensors(
            model=self.model,
            output_dir=version_dir,
            base_model_name=self.model_name,
            r=self.r,
            lora_alpha=self.lora_alpha,
            lora_dropout=0.05,
            target_modules=self.target_modules,
            metrics=metrics,
        )
        if latest_dir.exists():
            shutil.rmtree(latest_dir)
        shutil.copytree(version_dir, latest_dir)

        reload_status: dict[str, Any] | None = None
        if reload_url:
            reload_status = reload_lora_on_server(
                reload_url=reload_url, adapter_dir=latest_dir, api_key=api_key
            )
            metrics["reload_status"] = reload_status

        metrics["adapter_dir"] = str(latest_dir.relative_to(self.store.workspace_root))
        return metrics


def main(argv: list[str] | None = None) -> int:
    """Standalone `hase-lora` CLI for running offline PyTorch LoRA GRPO export."""
    parser = argparse.ArgumentParser(
        description="Train & export PEFT LoRA GRPO adapters from `.hase/trajectories.jsonl`"
    )
    parser.add_argument("--workspace", default=".", help="Workspace containing `.hase/`")
    parser.add_argument("--model", default="gpt2", help="Local HF model ID/path or 'tiny'")
    parser.add_argument("--device", default="cpu", help="Device ('cpu' or 'cuda')")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank r")
    parser.add_argument("--alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--epochs", type=int, default=3, help="GRPO optimization epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument(
        "--reload-url",
        default=None,
        help="Optional vLLM / llama-server / Strata webhook URL to hot-load exported adapter",
    )
    args = parser.parse_args(argv)

    store = HASEBrainstormStore(Path(args.workspace).resolve())
    trainer = LoRAGRPOTrainer(
        store=store,
        model_name_or_path=args.model,
        device=args.device,
        r=args.rank,
        lora_alpha=args.alpha,
        lr=args.lr,
        epochs=args.epochs,
    )
    res = trainer.train_and_export(reload_url=args.reload_url)
    print(json.dumps(res, indent=2))
    return 0 if res.get("updated") else 1


if __name__ == "__main__":
    raise SystemExit(main())
