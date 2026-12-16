"""Online In-Loop vLLM Sleep/Wake + PyTorch LoRA GRPO Co-Evolution Backend (§4.1.2, Appendix D).

Implements VeRL-style single-node / split-node online RL weight updates against a live vLLM server
running with `VLLM_SERVER_DEV_MODE=1`, `--enable-sleep-mode`, `--enable-lora`, and
`VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`:

  1. Rollout Phase (vLLM Awake):
     - Executes multi-turn HASE sandbox rollouts via `/v1/chat/completions` (`logprobs=True`),
       capturing exact behavior-policy token log-probabilities `old_token_logprobs` and token counts.
     - Automatically routes inference to the hot-loaded LoRA adapter (`model=adapter_name`) after
       the first GRPO update epoch, or the base model ID on Epoch 0 (and throughout `--freeze-policy`).

  2. Online GRPO Weight Update Phase (Algorithm 1 Line 12):
     - Step A (`POST /sleep?level={1|2}&mode=wait`): Puts vLLM to sleep after draining in-flight
       requests and polls `GET /is_sleeping` until `is_sleeping == true`, freeing KV-cache and
       offloading vLLM GPU weights.
     - Step B (PyTorch LoRA GRPO Step): Computes zero-copy reference log-probabilities `log π_ref`
       via `disable_lora(model)`, evaluates `grpo_surrogate_loss` (clipped ratio + Schulman k3 KL)
       using entropic adaptive-β group advantages, steps `AdamW`, exports PEFT
       `adapter_model.safetensors` + `adapter_config.json`, and offloads transient PyTorch CUDA
       allocations (`model.to('cpu')` + `torch.cuda.empty_cache()`) so vLLM reclaims full VRAM.
     - Step C (`finally: POST /wake_up`): Guaranteed wake-up even if training raises an exception,
       followed by `POST /reset_prefix_cache` and `POST /v1/load_lora_adapter` (`load_inplace=True`
       on updates, with automatic fallback to `/v1/unload_lora_adapter` + load on older vLLM builds).

  3. Zero-SSH Split Client/Server Mode (Optional):
     - Co-located mode (default, `lora_worker_url=None`): Runs PyTorch LoRA updates directly in-process
       (e.g., when HASE runs directly on an NVIDIA GB10 / multi-GPU server alongside vLLM).
     - Split HTTP worker mode (`--lora-worker-url http://<vllm-host>:9101`): Delegates the sleep ->
       PyTorch LoRA step -> wake -> hot-load cycle over pure HTTP JSON to `hase-lora-worker` running
       on the vLLM host — requiring ZERO SSH access between machines.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import requests
import torch
import torch.nn as nn
import torch.nn.functional as F

from hase.agent.lora_trainer import (
    HF_ATTENTION_TARGET_SUFFIXES,
    TINY_TARGET_SUFFIXES,
    disable_lora,
    export_peft_safetensors,
    inject_lora_modules,
)
from hase.backends.base import PolicyTurnOutput
from hase.backends.strata_api import StrataAPIBackend, _load_dotenv_fallbacks
from hase.backends.torch_grpo import TinyCausalLM, _ByteTokenizer
from hase.grpo import grpo_surrogate_loss
from hase.latent_mas import LatentMASCollaborator, LatentMASResult, RemoteLatentMASClient
from hase.types import Trajectory


def _server_root_from_v1(base_url: str) -> str:
    clean = base_url.rstrip("/")
    return clean[:-3] if clean.endswith("/v1") else clean


class VLLMSleepWakeController:
    """HTTP lifecycle controller for vLLM Dev-Mode Sleep/Wake, Prefix Cache, and Dynamic LoRA APIs."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "EMPTY",
        timeout: float = 120.0,
        poll_interval: float = 0.25,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self.v1_url = base_url.rstrip("/")
        if not self.v1_url.endswith("/v1"):
            self.v1_url = f"{self.v1_url}/v1"
        self.root_url = _server_root_from_v1(self.v1_url)
        self.api_key = api_key
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.on_status = on_status

    def _emit(self, msg: str) -> None:
        if self.on_status is not None:
            self.on_status(msg)
        else:
            print(msg, flush=True)

    def _headers(self) -> dict[str, str]:
        hdr = {"Content-Type": "application/json"}
        if self.api_key:
            hdr["Authorization"] = f"Bearer {self.api_key}"
        return hdr

    def is_sleeping(self) -> bool:
        """Query `GET /is_sleeping` on vLLM."""
        resp = requests.get(
            f"{self.root_url}/is_sleeping",
            headers=self._headers(),
            timeout=15.0,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict):
            return bool(data.get("is_sleeping", False))
        return bool(data)

    def sleep(self, level: int = 1, mode: str = "wait", max_wait: float = 60.0) -> dict[str, Any]:
        """Put vLLM engine to sleep (`POST /sleep?level=...&mode=...`) and confirm `is_sleeping`."""
        t0 = time.monotonic()
        resp = requests.post(
            f"{self.root_url}/sleep",
            params={"level": int(level), "mode": mode},
            headers=self._headers(),
            timeout=self.timeout,
        )
        resp.raise_for_status()

        # Poll `/is_sleeping` until true (or until max_wait)
        sleeping = False
        while time.monotonic() - t0 < max_wait:
            try:
                sleeping = self.is_sleeping()
                if sleeping:
                    break
            except requests.RequestException:
                pass
            time.sleep(self.poll_interval)

        elapsed = round(time.monotonic() - t0, 3)
        return {"ok": sleeping, "level": level, "mode": mode, "elapsed_s": elapsed}

    def wake_up(self, tags: list[str] | None = None, max_wait: float = 60.0) -> dict[str, Any]:
        """Wake up vLLM engine (`POST /wake_up`) and confirm `is_sleeping == False`."""
        t0 = time.monotonic()
        params: dict[str, Any] = {}
        if tags:
            params["tags"] = tags
        resp = requests.post(
            f"{self.root_url}/wake_up",
            params=params or None,
            headers=self._headers(),
            timeout=self.timeout,
        )
        resp.raise_for_status()

        awake = False
        while time.monotonic() - t0 < max_wait:
            try:
                if not self.is_sleeping():
                    awake = True
                    break
            except requests.RequestException:
                pass
            time.sleep(self.poll_interval)

        elapsed = round(time.monotonic() - t0, 3)
        return {"ok": awake, "elapsed_s": elapsed}

    def reset_prefix_cache(self) -> dict[str, Any]:
        """Flush vLLM prefix cache (`POST /reset_prefix_cache`) after weight/adapter updates."""
        try:
            resp = requests.post(
                f"{self.root_url}/reset_prefix_cache",
                headers=self._headers(),
                timeout=15.0,
            )
            return {"ok": resp.status_code < 400, "status_code": resp.status_code}
        except requests.RequestException as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def tokenize(self, model: str, prompt: str) -> list[int] | None:
        """Tokenize text via vLLM `POST /tokenize` when exact server token IDs are needed."""
        try:
            resp = requests.post(
                f"{self.root_url}/tokenize",
                headers=self._headers(),
                json={"model": model, "prompt": prompt},
                timeout=15.0,
            )
            if resp.ok:
                tokens = resp.json().get("tokens")
                if isinstance(tokens, list):
                    return [int(t) for t in tokens]
        except requests.RequestException:
            pass
        return None

    def load_lora_adapter(
        self,
        lora_name: str,
        lora_path: str,
        load_inplace: bool = False,
    ) -> dict[str, Any]:
        """Hot-load or in-place refresh a PEFT LoRA adapter on vLLM (`POST /v1/load_lora_adapter`).

        Automatically falls back to `POST /v1/unload_lora_adapter` + fresh `POST /v1/load_lora_adapter`
        if the server rejects `load_inplace=True` (for backwards compatibility with older vLLM builds).
        """
        payload: dict[str, Any] = {
            "lora_name": lora_name,
            "lora_path": lora_path,
        }
        if load_inplace:
            payload["load_inplace"] = True

        resp = requests.post(
            f"{self.v1_url}/load_lora_adapter",
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code < 400:
            return {
                "ok": True,
                "status_code": resp.status_code,
                "lora_name": lora_name,
                "lora_path": lora_path,
                "inplace": load_inplace,
            }

        # Fallback: unload existing adapter and re-load without `load_inplace`
        if load_inplace or resp.status_code in {400, 409, 422}:
            requests.post(
                f"{self.v1_url}/unload_lora_adapter",
                headers=self._headers(),
                json={"lora_name": lora_name},
                timeout=30.0,
            )
            resp2 = requests.post(
                f"{self.v1_url}/load_lora_adapter",
                headers=self._headers(),
                json={"lora_name": lora_name, "lora_path": lora_path},
                timeout=self.timeout,
            )
            return {
                "ok": resp2.status_code < 400,
                "status_code": resp2.status_code,
                "lora_name": lora_name,
                "lora_path": lora_path,
                "inplace": False,
                "body": resp2.text[:300],
            }

        return {
            "ok": False,
            "status_code": resp.status_code,
            "lora_name": lora_name,
            "lora_path": lora_path,
            "body": resp.text[:300],
        }


class OnlineLoRAGRPOUpdater:
    """Stateful PyTorch LoRA GRPO optimizer supporting GPU staging during vLLM sleep windows."""

    def __init__(
        self,
        model_name_or_path: str,
        adapter_output_dir: str | Path,
        train_device: str | None = None,
        offload_to_cpu_after_step: bool = True,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lr: float = 1e-4,
        clip_eps: float = 0.2,
        kl_coef: float = 0.02,
        ppo_epochs: int = 2,
        max_prompt_tokens: int = 2048,
        max_response_tokens: int = 1024,
        gradient_checkpointing: bool = True,
        target_suffixes: tuple[str, ...] | None = None,
    ) -> None:
        self.model_name = model_name_or_path
        self.adapter_output_dir = Path(adapter_output_dir).resolve()
        self.train_device = torch.device(
            train_device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.offload_to_cpu_after_step = (
            offload_to_cpu_after_step and self.train_device.type == "cuda"
        )
        self.r = r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lr = lr
        self.clip_eps = clip_eps
        self.kl_coef = kl_coef
        self.ppo_epochs = ppo_epochs
        self.max_prompt_tokens = max_prompt_tokens
        self.max_response_tokens = max_response_tokens
        self.gradient_checkpointing = gradient_checkpointing
        self.target_suffixes = target_suffixes

        self._initialized = False
        self.is_hf = model_name_or_path != "tiny"
        self.tokenizer: Any = None
        self.model: nn.Module | None = None
        self.eos_id: int = 0
        self.target_modules: list[str] = []
        self.trainable_param_count: int = 0
        self.optimizer: torch.optim.Optimizer | None = None
        self.step_index: int = 0

    def _lazy_init_model(self) -> None:
        """Initialize base model + LoRA modules on first sleep window (not while vLLM is awake!)."""
        if self._initialized:
            return

        init_device = torch.device("cpu") if self.offload_to_cpu_after_step else self.train_device

        if not self.is_hf:
            self.tokenizer = _ByteTokenizer()
            self.model = TinyCausalLM().to(init_device)
            self.eos_id = _ByteTokenizer.EOS_ID
            suffixes = self.target_suffixes or TINY_TARGET_SUFFIXES
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            preferred_dtype: Any = (
                torch.bfloat16 if self.train_device.type == "cuda" else torch.float32
            )
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name, local_files_only=True, trust_remote_code=True
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    local_files_only=True,
                    trust_remote_code=True,
                    dtype=preferred_dtype,
                ).to(init_device)
            except OSError:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name, trust_remote_code=True
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    dtype=preferred_dtype,
                ).to(init_device)

            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.eos_id = int(self.tokenizer.eos_token_id)
            suffixes = self.target_suffixes or HF_ATTENTION_TARGET_SUFFIXES

        assert self.model is not None
        self.target_modules = inject_lora_modules(
            self.model,
            r=self.r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_suffixes=suffixes,
        )

        if self.is_hf and self.gradient_checkpointing:
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
            elif hasattr(self.model, "get_input_embeddings"):
                emb = self.model.get_input_embeddings()
                if emb is not None:
                    emb.register_forward_hook(
                        lambda _mod, _inp, out: out.requires_grad_(True)
                    )
            if hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable()

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.trainable_param_count = sum(p.numel() for p in trainable)
        self.optimizer = torch.optim.AdamW(trainable, lr=self.lr)
        self._initialized = True

    def _move_optimizer_state(self, device: torch.device) -> None:
        if self.optimizer is None:
            return
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)

    def _encode_turn(
        self, prompt_messages: list[dict[str, Any]], assistant_text: str
    ) -> tuple[list[int], list[int]]:
        if self.is_hf and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                clean_msgs = [
                    {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                    for m in prompt_messages
                ]
                rendered = self.tokenizer.apply_chat_template(
                    clean_msgs, tokenize=False, add_generation_prompt=True
                )
                p_ids = [
                    int(x)
                    for x in self.tokenizer.encode(
                        rendered,
                        add_special_tokens=False,
                        truncation=True,
                        max_length=self.max_prompt_tokens,
                    )
                ]
                r_ids = [
                    int(x)
                    for x in self.tokenizer.encode(
                        assistant_text,
                        add_special_tokens=False,
                        truncation=True,
                        max_length=self.max_response_tokens,
                    )
                ] or [self.eos_id]
                if p_ids:
                    return p_ids, r_ids
            except Exception:  # noqa: BLE001
                pass

        prompt_str = (
            "\n".join(
                f"[{str(m.get('role', 'user')).upper()}]\n{m.get('content', '')}"
                for m in prompt_messages
            )
            + "\n[ASSISTANT]\n"
        )
        if self.is_hf:
            p_ids = [
                int(x)
                for x in self.tokenizer.encode(
                    prompt_str, truncation=True, max_length=self.max_prompt_tokens
                )
            ]
            r_ids = [
                int(x)
                for x in self.tokenizer.encode(
                    assistant_text,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=self.max_response_tokens,
                )
            ] or [self.eos_id]
            return p_ids, r_ids

        p_ids = self.tokenizer.encode(prompt_str, max_len=self.max_prompt_tokens)
        r_ids = list(assistant_text.encode("utf-8", errors="replace"))[
            : self.max_response_tokens
        ] + [self.eos_id]
        return p_ids, r_ids

    def _forward_logprobs(self, p_ids: list[int], r_ids: list[int]) -> torch.Tensor:
        assert self.model is not None
        full = torch.tensor([p_ids + r_ids], dtype=torch.long, device=self.train_device)
        out = self.model(full)
        logits = out.logits if hasattr(out, "logits") else out
        p_len, r_len = len(p_ids), len(r_ids)
        pred = logits[0, p_len - 1 : p_len - 1 + r_len, :].float()
        lps = F.log_softmax(pred, dim=-1)
        tgt = torch.tensor(r_ids, dtype=torch.long, device=self.train_device).unsqueeze(-1)
        return lps.gather(dim=-1, index=tgt).squeeze(-1)

    def step_on_turn_batch(self, turn_batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Run in-loop GRPO LoRA gradient update on `turn_batch` and export PEFT `.safetensors`.

        Each item in `turn_batch` has:
          - `prompt_messages`: list[dict[str, str]]
          - `assistant_text`: str
          - `advantage`: float
          - optional `vllm_old_logprobs`: list[float] (when token tokenization aligns in length)
        """
        active = [item for item in turn_batch if abs(float(item.get("advantage", 0.0))) > 1e-7]
        if not active:
            return {"updated": False, "reason": "zero_advantage_variance"}

        self._lazy_init_model()
        assert self.model is not None and self.optimizer is not None

        try:
            self.model.to(self.train_device)
            self._move_optimizer_state(self.train_device)

            encoded_items: list[tuple[list[int], list[int], float, list[float] | None]] = []
            for item in active:
                p_ids, r_ids = self._encode_turn(
                    item.get("prompt_messages", []),
                    str(item.get("assistant_text", "")),
                )
                vllm_lps = item.get("vllm_old_logprobs")
                aligned_vllm_lps = (
                    [float(x) for x in vllm_lps]
                    if isinstance(vllm_lps, list) and len(vllm_lps) == len(r_ids)
                    else None
                )
                encoded_items.append((p_ids, r_ids, float(item["advantage"]), aligned_vllm_lps))

            # Precompute behavior-policy `old_logprobs` and zero-copy frozen `ref_logprobs`
            self.model.eval()
            old_lps_list: list[torch.Tensor] = []
            ref_lps_list: list[torch.Tensor] = []
            with torch.no_grad():
                for p_ids, r_ids, _, vllm_lps in encoded_items:
                    if vllm_lps is not None:
                        old_lps_list.append(
                            torch.tensor(vllm_lps, dtype=torch.float32, device=self.train_device)
                        )
                    else:
                        old_lps_list.append(self._forward_logprobs(p_ids, r_ids).detach())
                with disable_lora(self.model):
                    for p_ids, r_ids, _, _ in encoded_items:
                        ref_lps_list.append(self._forward_logprobs(p_ids, r_ids).detach())

            self.model.train()
            init_loss = 0.0
            final_loss = 0.0
            final_kl = 0.0
            final_clip = 0.0
            grad_steps = 0

            for ep in range(self.ppo_epochs):
                self.optimizer.zero_grad()
                losses: list[torch.Tensor] = []
                kls: list[float] = []
                clips: list[float] = []
                for idx, (p_ids, r_ids, adv, _) in enumerate(encoded_items):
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
                    clips.append(m["clipped_frac"])
                    grad_steps += 1

                mean_loss = torch.stack(losses).mean()
                if ep == 0:
                    init_loss = float(mean_loss.item())
                final_loss = float(mean_loss.item())
                final_kl = sum(kls) / max(1, len(kls))
                final_clip = sum(clips) / max(1, len(clips))
                mean_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad], max_norm=1.0
                )
                self.optimizer.step()

            self.step_index += 1
            metrics: dict[str, Any] = {
                "updated": True,
                "mode": "vllm_sleep_wake_lora_grpo",
                "step": self.step_index,
                "base_model": self.model_name,
                "lora_r": self.r,
                "lora_alpha": self.lora_alpha,
                "trainable_params": self.trainable_param_count,
                "active_turns": len(encoded_items),
                "ppo_epochs": self.ppo_epochs,
                "grad_steps": grad_steps,
                "init_loss": round(init_loss, 6),
                "loss": round(final_loss, 6),
                "kl": round(final_kl, 6),
                "clipped_frac": round(final_clip, 4),
                "adapter_dir": str(self.adapter_output_dir),
            }

            # Atomic staging write so vLLM never reads a partially written `.safetensors` file
            staging_dir = self.adapter_output_dir.parent / f".staging_{self.adapter_output_dir.name}"
            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            export_peft_safetensors(
                model=self.model,
                output_dir=staging_dir,
                base_model_name=self.model_name,
                r=self.r,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                target_modules=self.target_modules,
                metrics=metrics,
            )
            self.adapter_output_dir.mkdir(parents=True, exist_ok=True)
            for item_p in staging_dir.iterdir():
                shutil.copy2(item_p, self.adapter_output_dir / item_p.name)
            shutil.rmtree(staging_dir, ignore_errors=True)
            return metrics
        finally:
            # Release GPU VRAM BEFORE vLLM `/wake_up` restores weights & KV-cache blocks!
            if self.offload_to_cpu_after_step and self.model is not None:
                self.model.to("cpu")
                self._move_optimizer_state(torch.device("cpu"))
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


class VLLMSleepWakeLoRABackend(StrataAPIBackend):
    """Online HASE policy backend orchestrating vLLM Sleep/Wake + PyTorch LoRA GRPO weight updates."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        lora_model_name_or_path: str | None = None,
        adapter_dir: str | Path = "runs/vllm_online_lora/latest",
        vllm_adapter_path: str | None = None,
        adapter_name: str = "hase-online-lora",
        sleep_level: int = 1,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_lr: float = 1e-4,
        ppo_epochs: int = 2,
        train_device: str | None = None,
        offload_to_cpu_after_step: bool = True,
        adapter_sync_cmd: str | None = None,
        lora_worker_url: str | None = None,
        lora_worker_key: str | None = None,
        latent_model_name_or_path: str | None = None,
        freeze_policy: bool = False,
        timeout: float = 300.0,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            api_key=api_key,
            model=model,
            freeze_policy=freeze_policy,
            timeout=timeout,
            on_status=on_status,
        )
        self.request_logprobs = True
        file_env = _load_dotenv_fallbacks()
        self.controller = VLLMSleepWakeController(
            base_url=self.base_url,
            api_key=self.api_key,
            on_status=on_status,
        )
        self.adapter_dir = Path(adapter_dir).resolve()
        resolved_vllm_path = (
            vllm_adapter_path
            or os.environ.get("HASE_VLLM_LORA_PATH")
            or file_env.get("HASE_VLLM_LORA_PATH")
            or str(self.adapter_dir)
        )
        self.vllm_adapter_path = str(resolved_vllm_path)
        self.adapter_name = adapter_name
        self.sleep_level = sleep_level
        self.adapter_sync_cmd = adapter_sync_cmd
        resolved_worker = (
            lora_worker_url
            or os.environ.get("HASE_LORA_WORKER_URL")
            or file_env.get("HASE_LORA_WORKER_URL")
        )
        self.lora_worker_url = resolved_worker.rstrip("/") if resolved_worker else None
        self.lora_worker_key = (
            lora_worker_key
            or os.environ.get("HASE_LORA_WORKER_KEY")
            or file_env.get("HASE_LORA_WORKER_KEY")
            or self.api_key
        )
        self.latent_model_name = (
            latent_model_name_or_path
            or os.environ.get("HASE_LATENT_MODEL")
            or file_env.get("HASE_LATENT_MODEL")
        )
        self._local_latent_collaborator: LatentMASCollaborator | None = None
        self.adapter_loaded_on_vllm = False
        self.use_online_adapter = True
        self.base_model_id: str | None = None

        train_model_id = lora_model_name_or_path or self.requested_model
        self.updater: OnlineLoRAGRPOUpdater | None = (
            None
            if self.lora_worker_url
            else OnlineLoRAGRPOUpdater(
                model_name_or_path=train_model_id,
                adapter_output_dir=self.adapter_dir,
                train_device=train_device,
                offload_to_cpu_after_step=offload_to_cpu_after_step,
                r=lora_r,
                lora_alpha=lora_alpha,
                lr=lora_lr,
                ppo_epochs=ppo_epochs,
            )
        )

    def resolve_base_model(self) -> str:
        """Resolve the underlying base model ID on vLLM (ignoring loaded LoRA aliases)."""
        if self.base_model_id:
            return self.base_model_id
        models = []
        try:
            models = [m for m in self.list_remote_models() if m != self.adapter_name]
        except Exception:  # noqa: BLE001
            pass
        if self.requested_model in models:
            self.base_model_id = self.requested_model
        elif models:
            self.base_model_id = models[0]
        else:
            self.base_model_id = self.requested_model
        return self.base_model_id

    def resolve_model(self, force_refresh: bool = False) -> str:
        """Route rollouts/chat turns to `self.adapter_name` once hot-loaded on vLLM, else base model."""
        base_id = self.resolve_base_model()
        if self.adapter_loaded_on_vllm and self.use_online_adapter and not self.freeze_policy:
            self.resolved_model = self.adapter_name
            return self.adapter_name
        self.resolved_model = base_id
        return base_id

    def set_model(self, model_name: str) -> str:
        """Allow `/model` in `hase-chat` to toggle between the online LoRA adapter and base model."""
        if model_name == self.adapter_name and self.adapter_loaded_on_vllm:
            self.use_online_adapter = True
            self.resolved_model = self.adapter_name
            return self.adapter_name
        self.use_online_adapter = False
        self.base_model_id = None
        self.requested_model = model_name
        return self.resolve_base_model()

    def deactivate_online_adapter(self) -> str:
        """Revert active inference routing back to the base model (e.g., on `/rollback`)."""
        self.use_online_adapter = False
        base_id = self.resolve_base_model()
        self.resolved_model = base_id
        return base_id

    @staticmethod
    def _extract_turn_batch(trajectories: list[Trajectory]) -> list[dict[str, Any]]:
        """Reconstruct per-turn `(prompt_messages, assistant_text, advantage, vllm_old_logprobs)`."""
        batch: list[dict[str, Any]] = []
        for traj in trajectories:
            if abs(traj.advantage) < 1e-7 or not traj.turns:
                continue
            running_msgs: list[dict[str, str]] = []
            for idx, turn in enumerate(traj.turns):
                if idx == 0:
                    running_msgs.append({"role": "user", "content": turn.observation})
                else:
                    running_msgs.append({"role": "user", "content": turn.observation})
                batch.append(
                    {
                        "prompt_messages": [dict(m) for m in running_msgs],
                        "assistant_text": turn.assistant_response,
                        "advantage": float(traj.advantage),
                        "vllm_old_logprobs": turn.old_token_logprobs,
                    }
                )
                running_msgs.append({"role": "assistant", "content": turn.assistant_response})
        return batch

    def update_from_turn_batch(self, turn_batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Execute online vLLM `/sleep` -> PyTorch LoRA GRPO step -> `/wake_up` -> `/v1/load_lora_adapter`."""
        if self.freeze_policy:
            return {"updated": False, "mode": "frozen"}
        if not turn_batch:
            return {
                "updated": False,
                "mode": "vllm_sleep_wake_lora_grpo",
                "reason": "zero_advantage_variance",
            }

        # Mode B: Delegate to Zero-SSH HTTP Worker on the vLLM host (`--lora-worker-url`)
        if self.lora_worker_url:
            self._emit_status(
                f"[vLLM-LoRA] Sending {len(turn_batch)} advantage-weighted turns to `{self.lora_worker_url}/step`..."
            )
            worker_hdr = {"Content-Type": "application/json"}
            if self.lora_worker_key and self.lora_worker_key != "EMPTY":
                worker_hdr["Authorization"] = f"Bearer {self.lora_worker_key}"
            resp = requests.post(
                f"{self.lora_worker_url}/step",
                headers=worker_hdr,
                json={
                    "turn_batch": turn_batch,
                    "adapter_name": self.adapter_name,
                    "vllm_adapter_path": self.vllm_adapter_path,
                    "sleep_level": self.sleep_level,
                    "already_loaded": self.adapter_loaded_on_vllm,
                },
                timeout=600.0,
            )
            resp.raise_for_status()
            res = resp.json()
            if res.get("updated") and res.get("lora_reload", {}).get("ok"):
                self.adapter_loaded_on_vllm = True
                self.use_online_adapter = True
                self.resolved_model = self.adapter_name
            return res

        # Mode A: Co-located in-process Sleep -> PyTorch LoRA GRPO -> Wake -> Hot-Load
        assert self.updater is not None
        self._emit_status(f"[vLLM-LoRA] Putting vLLM to sleep (level={self.sleep_level})...")
        sleep_info = self.controller.sleep(level=self.sleep_level, mode="wait")
        train_metrics: dict[str, Any] = {"updated": False}
        wake_info: dict[str, Any] = {}
        try:
            train_metrics = self.updater.step_on_turn_batch(turn_batch)
        finally:
            self._emit_status("[vLLM-LoRA] Waking vLLM back up...")
            wake_info = self.controller.wake_up()

        train_metrics["sleep"] = sleep_info
        train_metrics["wake"] = wake_info

        if not train_metrics.get("updated"):
            return train_metrics

        if self.adapter_sync_cmd:
            import subprocess

            sync_proc = subprocess.run(  # noqa: S602
                self.adapter_sync_cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            train_metrics["adapter_sync"] = {
                "returncode": sync_proc.returncode,
                "stdout": sync_proc.stdout[:200],
                "stderr": sync_proc.stderr[:200],
            }

        self.controller.reset_prefix_cache()
        reload_info = self.controller.load_lora_adapter(
            lora_name=self.adapter_name,
            lora_path=self.vllm_adapter_path,
            load_inplace=self.adapter_loaded_on_vllm,
        )
        train_metrics["lora_reload"] = reload_info
        if reload_info.get("ok"):
            self.adapter_loaded_on_vllm = True
            self.use_online_adapter = True
            self.resolved_model = self.adapter_name
        return train_metrics

    def update_policy(self, trajectories: list[Trajectory]) -> dict[str, Any]:
        """HASEOrchestrator hook converting rollout `Trajectory` objects into an online LoRA update."""
        if self.freeze_policy or not trajectories:
            return {"updated": False, "mode": "frozen"}
        turn_batch = self._extract_turn_batch(trajectories)
        return self.update_from_turn_batch(turn_batch)

    def latent_collaborate(
        self,
        query: str,
        context: str = "",
        mode: str = "sequential",
        latent_steps: int = 16,
        agents: list[dict[str, Any]] | None = None,
        max_new_tokens: int = 2048,
        temperature: float = 0.3,
        enable_thinking: bool = False,
    ) -> LatentMASResult:
        """Run training-free LatentMAS collaboration via `:9101` GB10 worker or local PyTorch model."""
        if self.lora_worker_url:
            client = RemoteLatentMASClient(
                worker_url=self.lora_worker_url,
                api_key=self.lora_worker_key,
                timeout=self.timeout,
            )
            return client.collaborate(
                query=query,
                context=context,
                mode=mode,
                latent_steps=latent_steps,
                agents=agents,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                enable_thinking=enable_thinking,
            )
        model_target = self.latent_model_name or (
            self.updater.model_name if self.updater is not None else self.requested_model
        )
        if self._local_latent_collaborator is None:
            self._local_latent_collaborator = LatentMASCollaborator(
                model_name_or_path=model_target,
                default_latent_steps=latent_steps,
            )
        return self._local_latent_collaborator.collaborate(
            query=query,
            context=context,
            mode=mode,
            latent_steps=latent_steps,
            agents=agents,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
        )


class LoRAWorkerHTTPServer:
    """Zero-SSH HTTP worker on port 9101 serving BOTH Online Sleep/Wake LoRA GRPO and LatentMAS."""

    def __init__(
        self,
        controller: VLLMSleepWakeController,
        updater: OnlineLoRAGRPOUpdater,
        latent_collaborator: LatentMASCollaborator | None = None,
        sleep_vllm_for_latent: bool = False,
        host: str = "0.0.0.0",
        port: int = 9101,
        api_key: str | None = None,
    ) -> None:
        self.controller = controller
        self.updater = updater
        self.latent_collaborator = latent_collaborator
        self.sleep_vllm_for_latent = sleep_vllm_for_latent
        self.host = host
        self.port = port
        self.api_key = api_key
        self._httpd: ThreadingHTTPServer | None = None

    def build_server(self) -> ThreadingHTTPServer:
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _check_auth(self) -> bool:
                if not outer.api_key or outer.api_key == "EMPTY":
                    return True
                auth = self.headers.get("Authorization", "")
                return auth == f"Bearer {outer.api_key}"

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    lc = outer.latent_collaborator
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "base_model": outer.updater.model_name,
                            "step": outer.updater.step_index,
                            "adapter_dir": str(outer.updater.adapter_output_dir),
                            "latent_mas": {
                                "enabled": lc is not None,
                                "model": lc.model_name if lc is not None else None,
                                "loaded": lc.is_loaded if lc is not None else False,
                                "sleep_vllm_for_latent": outer.sleep_vllm_for_latent,
                            },
                        },
                    )
                    return
                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._check_auth():
                    self._send_json(401, {"error": "unauthorized"})
                    return
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")

                if self.path == "/latent_collaborate":
                    lc = outer.latent_collaborator
                    if lc is None:
                        req_m = str(body.get("model") or "").strip()
                        if req_m:
                            lc = LatentMASCollaborator(model_name_or_path=req_m)
                            outer.latent_collaborator = lc
                        else:
                            self._send_json(
                                400,
                                {
                                    "ok": False,
                                    "error": (
                                        "LatentMAS collaborator model not configured on worker. "
                                        "Start `hase-lora-worker` with `--latent-model <HF_MODEL_ID>` "
                                        "(e.g. `Qwen/Qwen3-4B` or `Qwen/Qwen3-8B`)."
                                    ),
                                },
                            )
                            return

                    need_sleep = bool(
                        body.get("sleep_vllm", outer.sleep_vllm_for_latent)
                    )
                    try:
                        if need_sleep:
                            outer.controller.sleep(level=1, mode="wait")
                        try:
                            res = lc.collaborate(
                                query=str(body.get("query") or ""),
                                context=str(body.get("context") or ""),
                                mode=str(body.get("mode") or "sequential"),
                                latent_steps=int(
                                    body.get("latent_steps") or lc.default_latent_steps
                                ),
                                agents=body.get("agents"),
                                max_new_tokens=int(body.get("max_new_tokens") or 2048),
                                temperature=float(
                                    0.3
                                    if body.get("temperature") is None
                                    else body["temperature"]
                                ),
                                enable_thinking=bool(body.get("enable_thinking", False)),
                            )
                        finally:
                            if need_sleep:
                                if lc.model is not None and lc.device.type == "cuda":
                                    lc.model.to("cpu")
                                    lc._loaded = False
                                    gc.collect()
                                    if torch.cuda.is_available():
                                        torch.cuda.empty_cache()
                                outer.controller.wake_up()
                        self._send_json(200, res.to_dict())
                    except Exception as exc:  # noqa: BLE001
                        self._send_json(
                            500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                        )
                    return

                if self.path != "/step":
                    self._send_json(404, {"error": "not_found"})
                    return
                turn_batch = body.get("turn_batch") or []
                adapter_name = str(body.get("adapter_name") or "hase-online-lora")
                vllm_path = str(
                    body.get("vllm_adapter_path") or outer.updater.adapter_output_dir
                )
                sleep_level = int(body.get("sleep_level") or 1)
                already_loaded = bool(body.get("already_loaded", False))

                # If an always-resident CUDA latent collaborator is loaded, keep it untouched on GB10 (128GB)
                sleep_info = outer.controller.sleep(level=sleep_level, mode="wait")
                try:
                    metrics = outer.updater.step_on_turn_batch(turn_batch)
                finally:
                    wake_info = outer.controller.wake_up()

                metrics["sleep"] = sleep_info
                metrics["wake"] = wake_info
                if metrics.get("updated"):
                    outer.controller.reset_prefix_cache()
                    reload_info = outer.controller.load_lora_adapter(
                        lora_name=adapter_name,
                        lora_path=vllm_path,
                        load_inplace=already_loaded,
                    )
                    metrics["lora_reload"] = reload_info
                self._send_json(200, metrics)

        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self.port = int(self._httpd.server_address[1])
        return self._httpd

    def serve_forever(self) -> None:
        srv = self._httpd or self.build_server()
        lc_str = (
            f", latent_mas={self.latent_collaborator.model_name}"
            if self.latent_collaborator is not None
            else ""
        )
        print(
            f"[hase-lora-worker] Listening on http://{self.host}:{self.port} "
            f"(vLLM={self.controller.v1_url}, lora_model={self.updater.model_name}, "
            f"adapter_dir={self.updater.adapter_output_dir}{lc_str})",
            flush=True,
        )
        srv.serve_forever()

    def shutdown(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `hase-lora-worker` (zero-SSH HTTP sleep/wake LoRA trainer daemon)."""
    file_env = _load_dotenv_fallbacks()
    parser = argparse.ArgumentParser(
        description="Run HASE Zero-SSH HTTP LoRA GRPO Sleep/Wake Worker alongside vLLM"
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host for worker HTTP server")
    parser.add_argument("--port", type=int, default=9101, help="Bind port for worker HTTP server")
    parser.add_argument(
        "--vllm-url",
        default=os.environ.get("STRATA_BASE_URL")
        or file_env.get("STRATA_BASE_URL")
        or "http://localhost:8000/v1",
        help="Local vLLM OpenAI-compatible `/v1` URL",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("STRATA_API_KEY")
        or file_env.get("STRATA_API_KEY")
        or "EMPTY",
        help="Bearer API key for vLLM and worker authentication",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("STRATA_MODEL")
        or file_env.get("STRATA_MODEL")
        or "Qwen/Qwen4-35B-A3B-FP8",
        help="HF model ID/path (or 'tiny') to train with LoRA during vLLM sleep windows",
    )
    parser.add_argument(
        "--adapter-dir",
        default="/tmp/hase_online_lora/latest",
        help="Shared directory visible to both worker and vLLM container",
    )
    parser.add_argument("--device", default=None, help="PyTorch device ('cuda' or 'cpu')")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank r")
    parser.add_argument("--alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--lr", type=float, default=1e-4, help="LoRA AdamW learning rate")
    parser.add_argument("--ppo-epochs", type=int, default=2, help="PPO/GRPO epochs per sleep cycle")
    parser.add_argument(
        "--latent-model",
        default=os.environ.get("HASE_LATENT_MODEL") or file_env.get("HASE_LATENT_MODEL"),
        help="Optional HF model ID/path (e.g. 'Qwen/Qwen3-4B', 'Qwen/Qwen3-8B', or 'tiny') for live LatentMAS collaboration on /latent_collaborate",
    )
    parser.add_argument(
        "--latent-device",
        default=None,
        help="PyTorch device for LatentMAS collaborator (defaults to 'cuda' if available)",
    )
    parser.add_argument(
        "--latent-steps",
        type=int,
        default=16,
        help="Default auto-regressive continuous latent thought steps per upstream agent (default: 16)",
    )
    parser.add_argument(
        "--preload-latent",
        action="store_true",
        help="Eagerly load `--latent-model` and compute W_a at worker startup",
    )
    parser.add_argument(
        "--sleep-vllm-for-latent",
        action="store_true",
        help="Put vLLM to sleep during `/latent_collaborate` calls (only needed if `--latent-model` is too large to coexist with vLLM in GPU memory)",
    )
    args = parser.parse_args(argv)

    controller = VLLMSleepWakeController(base_url=args.vllm_url, api_key=args.api_key)
    updater = OnlineLoRAGRPOUpdater(
        model_name_or_path=args.model,
        adapter_output_dir=args.adapter_dir,
        train_device=args.device,
        r=args.rank,
        lora_alpha=args.alpha,
        lr=args.lr,
        ppo_epochs=args.ppo_epochs,
    )
    latent_collab: LatentMASCollaborator | None = None
    if args.latent_model:
        latent_collab = LatentMASCollaborator(
            model_name_or_path=args.latent_model,
            device=args.latent_device or args.device,
            default_latent_steps=args.latent_steps,
            lazy_load=not args.preload_latent,
        )

    worker = LoRAWorkerHTTPServer(
        controller=controller,
        updater=updater,
        latent_collaborator=latent_collab,
        sleep_vllm_for_latent=args.sleep_vllm_for_latent,
        host=args.host,
        port=args.port,
        api_key=args.api_key,
    )
    worker.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
