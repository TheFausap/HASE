"""Training-Free Latent Multi-Agent Collaboration (`LatentMAS`, arXiv:2511.20639) for HASE.

Implements the core continuous latent-space collaboration engine from Gen-Verse/LatentMAS
(*Latent Collaboration in Multi-Agent Systems*, arXiv:2511.20639v1):

  1. Closed-Form Input-Output Ridge Alignment (`W_a` + Target Norm Stabilization):
     Computes `W_a = (W_out^T W_out + λ I)^{-1} W_out^T W_in` across the shared vocabulary
     and rescales each projected latent thought `e_{t+1} = normalize(h_t @ W_a) * target_norm`
     onto the model's native input-embedding hypersphere (`target_norm = E[||W_in[v]||_2]`),
     preventing norm drift across 16–64 auto-regressive latent steps without any fine-tuning.

  2. Sequential LatentMAS (`mode="sequential"`, `Planner -> Critic -> Refiner -> Judger`):
     Upstream agents reason for `latent_steps` purely in continuous latent space via
     `inputs_embeds` and transfer their complete internal cognitive state losslessly by
     passing `past_key_values` (layer-wise KV-cache working memory) directly to successor
     agents; only the final `Judger` decodes discrete text tokens.

  3. Hierarchical LatentMAS (`mode="hierarchical"`, `Specialists -> Judger`, EGM Goldfish-safe):
     Parallel domain/perspective specialists each run `latent_steps` in a strictly isolated
     fresh KV context (`past_key_values=None`), emitting compact aligned latent thought
     matrices `E^{(k)} in R^{m x d}` that are spliced directly into the `Judger`'s
     `inputs_embeds` prefill with monotonic RoPE positions — shrinking thousands of subagent
     report tokens down to `K * m` virtual latent steps.
"""

from __future__ import annotations

import inspect
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import requests
import torch
import torch.nn as nn
import torch.nn.functional as F

from hase.backends.torch_grpo import TinyCausalLM, _ByteTokenizer


@dataclass
class LatentAgentSpec:
    """Role specification for one agent in a LatentMAS collaboration pipeline."""

    name: str
    role_prompt: str
    latent_steps: int = 16


@dataclass
class LatentMASResult:
    """Output and telemetry from a Sequential or Hierarchical LatentMAS run."""

    ok: bool
    mode: str
    model: str
    final_text: str
    agents: list[str]
    per_agent_latent_steps: dict[str, int]
    total_latent_steps: int
    completion_tokens: int
    estimated_text_tokens_saved: int
    mean_latent_norms: dict[str, float] = field(default_factory=dict)
    alignment_target_norm: float = 0.0
    elapsed_s: float = 0.0
    thinking_text: str = ""

    @property
    def agent_names(self) -> list[str]:
        return self.agents

    @property
    def elapsed_sec(self) -> float:
        return self.elapsed_s

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_SEQUENTIAL_ROLES: list[tuple[str, str]] = [
    (
        "Planner",
        "You are the Planner agent. Decompose the problem into core mathematical, architectural, "
        "and algorithmic sub-goals, identifying constraints and edge cases in latent working memory.",
    ),
    (
        "Critic",
        "You are the Critic agent. Audit the upstream latent plan for hidden assumptions, numerical "
        "instabilities, complexity bottlenecks, or missing failure modes.",
    ),
    (
        "Refiner",
        "You are the Refiner agent. Resolve every weakness identified in latent working memory and "
        "crystallize concrete quantitative design decisions and implementation steps.",
    ),
    (
        "Judger",
        "You are the final Judger & Synthesizer. Using the full shared latent working memory from "
        "Planner, Critic, and Refiner, deliver a clear, rigorous, directly actionable final answer.",
    ),
]

DEFAULT_HIERARCHICAL_ROLES: list[tuple[str, str]] = [
    (
        "FirstPrinciples",
        "You are the First-Principles Specialist. Analyze fundamental invariants, mathematical bounds, "
        "and minimal sufficient abstractions for the task.",
    ),
    (
        "AdversarialAuditor",
        "You are the Adversarial Failure-Mode Auditor. Hunt for subtle bugs, scaling cliffs, leakage, "
        "race conditions, and worst-case inputs.",
    ),
    (
        "SystemsPragmatist",
        "You are the Pragmatic Systems Engineer. Focus on concrete APIs, memory/latency budgets, "
        "reuse of existing modules, and clean testability.",
    ),
    (
        "Judger",
        "You are the Hierarchical Judger & Synthesizer. Integrate the continuous latent thought "
        "streams from all independent specialists into one cohesive, high-precision response.",
    ),
]


def _prompt_ends_in_unclosed_think(rendered: str) -> bool:
    """Return True when a rendered prompt opens `<think>` without a subsequent `</think>`."""
    low = rendered.lower()
    last_open = low.rfind("<think>")
    if last_open == -1:
        return False
    last_close = low.rfind("</think>")
    return last_open > last_close


def split_thinking_and_answer(
    text: str, *, started_in_thinking: bool = False
) -> tuple[str, str, bool]:
    """Separate `<think>...</think>` reasoning from the final Judger answer.

    Returns `(final_text, thinking_text, unclosed_thinking)`.
    """
    raw = text or ""
    low = raw.lower()
    close_tag = "</think>"
    open_tag = "<think>"
    last_close = low.rfind(close_tag)
    if last_close != -1:
        before = raw[:last_close]
        after = raw[last_close + len(close_tag) :].strip()
        # Strip any `<think>` wrapper tags from the thinking portion
        think_clean = before
        while True:
            idx = think_clean.lower().find(open_tag)
            if idx == -1:
                break
            think_clean = think_clean[:idx] + think_clean[idx + len(open_tag) :]
        return after, think_clean.strip(), False

    open_idx = low.find(open_tag)
    if open_idx != -1:
        before = raw[:open_idx].strip()
        after_open = raw[open_idx + len(open_tag) :].strip()
        return before, after_open, True

    if started_in_thinking:
        return "", raw.strip(), True

    return raw.strip(), "", False


def _sample_next_token(
    logits_1d: torch.Tensor,
    temperature: float,
    top_p: float = 0.95,
    top_k: int = 20,
    *,
    generated_ids: list[int] | None = None,
    repetition_penalty: float = 1.0,
    consecutive_repeat_penalty: float = 0.0,
) -> int:
    """Greedy or top-k + nucleus (top-p) sampling with mild repetition & punctuation-loop guards."""
    work = logits_1d.float()
    if generated_ids and repetition_penalty > 1.0:
        work = work.clone()
        recent = set(generated_ids[-64:])
        vocab_sz = int(work.shape[-1])
        valid = [tid for tid in recent if 0 <= tid < vocab_sz]
        if valid:
            idx_t = torch.tensor(valid, dtype=torch.long, device=work.device)
            vals = work[idx_t]
            work[idx_t] = torch.where(
                vals > 0, vals / float(repetition_penalty), vals * float(repetition_penalty)
            )
    if generated_ids and consecutive_repeat_penalty > 0.0 and len(generated_ids) >= 2:
        last_tok = generated_ids[-1]
        if 0 <= last_tok < int(work.shape[-1]) and generated_ids[-2] == last_tok:
            run_len = 2
            for k in range(len(generated_ids) - 3, -1, -1):
                if generated_ids[k] == last_tok:
                    run_len += 1
                else:
                    break
            if work is logits_1d:
                work = work.clone()
            work[last_tok] = work[last_tok] - float(consecutive_repeat_penalty) * float(run_len)

    if temperature <= 1e-5:
        return int(torch.argmax(work, dim=-1).item())
    scaled = work / float(temperature)
    if top_k > 0 and top_k < int(scaled.shape[-1]):
        top_vals, _ = torch.topk(scaled, top_k)
        scaled = scaled.masked_fill(scaled < top_vals[-1], float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cum_probs > top_p
        if int(remove_mask.shape[0]) > 1:
            remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        scaled = scaled.clone()
        scaled.scatter_(0, sorted_idx[remove_mask], float("-inf"))
    probs = F.softmax(scaled, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return int(torch.argmax(work, dim=-1).item())
    return int(torch.multinomial(probs, num_samples=1).item())


def _extract_eos_ids(model: Any, tokenizer: Any, fallback_eos: int) -> set[int]:
    """Collect all EOS token IDs from tokenizer, generation_config, and model config."""
    ids: set[int] = {int(fallback_eos)}

    def _add(val: Any) -> None:
        if isinstance(val, int):
            ids.add(val)
        elif isinstance(val, (list, tuple, set)):
            for item in val:
                if isinstance(item, int):
                    ids.add(item)

    if tokenizer is not None:
        _add(getattr(tokenizer, "eos_token_id", None))
    if model is not None:
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None:
            _add(getattr(gen_cfg, "eos_token_id", None))
        cfg = getattr(model, "config", None)
        if cfg is not None:
            _add(getattr(cfg, "eos_token_id", None))
    return ids


def _past_kv_length(past_key_values: Any) -> int:
    """Extract cached sequence length across `transformers` 4.x/5.x `DynamicCache` and tuple caches."""
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "get_seq_length"):
        try:
            return int(past_key_values.get_seq_length())
        except Exception:  # noqa: BLE001
            pass
    if isinstance(past_key_values, (tuple, list)) and past_key_values:
        first_layer = past_key_values[0]
        if isinstance(first_layer, (tuple, list)) and len(first_layer) >= 1 and hasattr(first_layer[0], "shape"):
            # Standard HF KV shape: (batch, num_heads, seq_len, head_dim)
            return int(first_layer[0].shape[-2])
    return 0


class LatentMASCollaborator:
    """PyTorch / HuggingFace continuous latent multi-agent collaboration engine (arXiv:2511.20639)."""

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3-4B",
        device: str | None = None,
        ridge_lambda: float = 1e-5,
        default_latent_steps: int = 16,
        lazy_load: bool = True,
        latent_projection: str = "soft_manifold",
    ) -> None:
        self.model_name = model_name_or_path
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.ridge_lambda = ridge_lambda
        self.default_latent_steps = default_latent_steps
        self.is_hf = model_name_or_path != "tiny"
        self.latent_projection = (
            "ridge" if str(latent_projection).lower() == "ridge" else "soft_manifold"
        )

        self._lock = threading.Lock()
        self._loaded = False
        self.tokenizer: Any = None
        self.model: nn.Module | None = None
        self.eos_id: int = 0
        self.eos_ids: set[int] = {0}
        self._realign_matrix: torch.Tensor | None = None
        self._target_norm: float = 1.0
        self._forward_sig_params: set[str] | None = None
        self._forward_sig_model_id: int | None = None

        if not lazy_load:
            self.ensure_loaded()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_name_or_path(self) -> str:
        return self.model_name

    def ensure_loaded(self) -> None:
        """Load HF `AutoModelForCausalLM` (or `TinyCausalLM`) and compute closed-form `W_a` once."""
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            if not self.is_hf:
                self.tokenizer = _ByteTokenizer()
                self.model = TinyCausalLM().to(self.device)
                self.model.eval()
                self.eos_id = _ByteTokenizer.EOS_ID
                self.eos_ids = {self.eos_id}
            else:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                preferred_dtype = (
                    torch.bfloat16 if self.device.type == "cuda" else torch.float32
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
                    ).to(self.device)
                except OSError:
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        self.model_name, trust_remote_code=True
                    )
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        trust_remote_code=True,
                        dtype=preferred_dtype,
                    ).to(self.device)

                self.model.eval()
                if self.tokenizer.pad_token_id is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                raw_eos = self.tokenizer.eos_token_id
                if isinstance(raw_eos, (list, tuple)):
                    self.eos_id = int(raw_eos[0]) if raw_eos else 0
                else:
                    self.eos_id = int(raw_eos) if raw_eos is not None else 0
                self.eos_ids = _extract_eos_ids(self.model, self.tokenizer, self.eos_id)

            for p in self.model.parameters():
                p.requires_grad = False

            self._realign_matrix, self._target_norm = self._build_latent_realign_matrix(
                self.model
            )
            self._loaded = True

    def _get_input_and_output_embeddings(
        self, model: nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(model, TinyCausalLM):
            return model.tok_emb.weight, model.lm_head.weight
        in_emb_mod = model.get_input_embeddings()  # type: ignore[operator]
        out_emb_mod = (
            model.get_output_embeddings()  # type: ignore[operator]
            if hasattr(model, "get_output_embeddings")
            else None
        )
        w_in = in_emb_mod.weight
        w_out = out_emb_mod.weight if (out_emb_mod is not None and hasattr(out_emb_mod, "weight")) else w_in
        return w_in, w_out

    def _build_latent_realign_matrix(
        self, model: nn.Module
    ) -> tuple[torch.Tensor, float]:
        """Compute closed-form ridge regression alignment `W_a = (W_out^T W_out + λ I)^{-1} W_out^T W_in`."""
        with torch.no_grad():
            w_in_raw, w_out_raw = self._get_input_and_output_embeddings(model)
            # Align shared vocabulary rows in FP32
            v_shared = min(int(w_in_raw.shape[0]), int(w_out_raw.shape[0]))
            d_in = int(w_in_raw.shape[1])
            d_out = int(w_out_raw.shape[1])

            w_in = w_in_raw[:v_shared].detach().to(device=self.device, dtype=torch.float32)
            w_out = w_out_raw[:v_shared].detach().to(device=self.device, dtype=torch.float32)

            target_norm = float(w_in.norm(dim=-1).mean().clamp_min(1e-5).item())

            # Fast shortcut when input & output embeddings are tied (`W_out is W_in`)
            if w_in_raw.data_ptr() == w_out_raw.data_ptr() and d_in == d_out:
                eye = torch.eye(d_out, device=self.device, dtype=torch.float32)
                return eye, target_norm

            gram = w_out.t() @ w_out
            reg = max(1e-7, float(self.ridge_lambda))
            gram_reg = gram + reg * torch.eye(d_out, device=self.device, dtype=torch.float32)
            rhs = w_out.t() @ w_in  # (d_out, d_in)
            try:
                w_a = torch.linalg.solve(gram_reg, rhs)
            except RuntimeError:
                w_a = torch.linalg.lstsq(gram_reg, rhs).solution
            return w_a, target_norm

    def apply_latent_realignment(self, last_hidden: torch.Tensor) -> torch.Tensor:
        """Project `last_hidden` (`(B, d)`) through `W_a` and rescale onto the input embedding norm sphere."""
        assert self._realign_matrix is not None and self.model is not None
        h_fp32 = last_hidden.to(dtype=torch.float32)
        aligned = torch.matmul(h_fp32, self._realign_matrix)
        norm = aligned.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        rescaled = (aligned / norm) * self._target_norm
        model_dtype = next(self.model.parameters()).dtype
        return rescaled.to(dtype=model_dtype)

    def _collect_latent_exclude_ids(self, vocab_size: int) -> list[int]:
        """Collect special/control token IDs that must not be mixed into continuous latent thoughts."""
        excluded: set[int] = set(self._get_eos_ids())
        if self.is_hf and self.tokenizer is not None:
            raw_special = getattr(self.tokenizer, "all_special_ids", None)
            if isinstance(raw_special, (list, tuple, set)):
                for tid in raw_special:
                    if isinstance(tid, int):
                        excluded.add(tid)
            for tag in ("<think>", "</think>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"):
                excluded.update(self._single_tag_token_ids(tag))
        return [tid for tid in excluded if 0 <= tid < vocab_size]

    def compute_latent_embedding(
        self,
        last_hidden: torch.Tensor,
        last_logits: torch.Tensor | None = None,
        *,
        top_k: int = 64,
        top_p: float = 0.95,
    ) -> torch.Tensor:
        """Compute the next in-manifold continuous latent embedding `(B, d)`.

        In default `soft_manifold` mode, builds a probability-weighted continuous
        superposition over the top-K native input embeddings `W_in[v]` (excluding
        control/EOS tokens) and stabilizes its L2 norm onto `target_norm`. This keeps
        every continuous latent step strictly inside the span of `W_in` with zero
        RMSNorm outlier-channel pollution (preventing BPE spacing corruption and
        punctuation drift on tied-embedding models like Qwen3-4B).
        """
        assert self.model is not None
        if self.latent_projection == "ridge" or last_logits is None:
            return self.apply_latent_realignment(last_hidden)

        w_in_raw, _ = self._get_input_and_output_embeddings(self.model)
        v_shared = min(int(w_in_raw.shape[0]), int(last_logits.shape[-1]))
        if v_shared <= 1:
            return self.apply_latent_realignment(last_hidden)

        logits_f = last_logits[:, :v_shared].float()
        exclude_ids = self._collect_latent_exclude_ids(v_shared)
        if exclude_ids and (v_shared - len(exclude_ids)) >= 4:
            logits_f = logits_f.clone()
            ex_t = torch.tensor(exclude_ids, dtype=torch.long, device=logits_f.device)
            logits_f.index_fill_(-1, ex_t, float("-inf"))

        k = min(max(1, int(top_k)), v_shared)
        top_vals, top_idx = torch.topk(logits_f, k, dim=-1)
        probs = F.softmax(top_vals, dim=-1)

        if 0.0 < top_p < 1.0 and k > 1:
            cum_probs = torch.cumsum(probs, dim=-1)
            keep_mask = cum_probs <= top_p
            keep_mask[:, 0] = True
            # Keep the boundary token that crosses `top_p`
            keep_mask[:, 1:] = keep_mask[:, 1:] | (cum_probs[:, :-1] < top_p)
            masked_vals = top_vals.masked_fill(~keep_mask, float("-inf"))
            probs = F.softmax(masked_vals, dim=-1)

        if not torch.isfinite(probs).all():
            return self.apply_latent_realignment(last_hidden)

        top_embeds = w_in_raw[top_idx].to(device=last_hidden.device, dtype=torch.float32)
        soft_vec = torch.sum(probs.unsqueeze(-1) * top_embeds, dim=1)
        norm = soft_vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        rescaled = (soft_vec / norm) * self._target_norm
        model_dtype = next(self.model.parameters()).dtype
        return rescaled.to(dtype=model_dtype)

    def _get_forward_params(self) -> set[str]:
        assert self.model is not None
        mid = id(self.model)
        if self._forward_sig_model_id == mid and self._forward_sig_params is not None:
            return self._forward_sig_params
        try:
            params = set(inspect.signature(self.model.forward).parameters.keys())
        except (TypeError, ValueError):
            params = set()
        self._forward_sig_params = params
        self._forward_sig_model_id = mid
        return params

    def _model_forward_cached(
        self,
        *,
        past_key_values: Any = None,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_hidden_states: bool = False,
    ) -> Any:
        """Invoke `self.model(...)` with exact monotonic `position_ids` & `cache_position`."""
        assert self.model is not None
        if input_ids is not None:
            seq_len = int(input_ids.shape[1])
        else:
            assert inputs_embeds is not None
            seq_len = int(inputs_embeds.shape[1])
        past_len = _past_kv_length(past_key_values)
        attn_mask = torch.ones((1, past_len + seq_len), dtype=torch.long, device=self.device)
        cache_position = torch.arange(
            past_len, past_len + seq_len, dtype=torch.long, device=self.device
        )
        position_ids = cache_position.unsqueeze(0)

        kwargs: dict[str, Any] = {
            "attention_mask": attn_mask,
            "use_cache": True,
            "return_dict": True,
        }
        if past_key_values is not None:
            kwargs["past_key_values"] = past_key_values
        if input_ids is not None:
            kwargs["input_ids"] = input_ids
        else:
            kwargs["inputs_embeds"] = inputs_embeds
        if output_hidden_states:
            kwargs["output_hidden_states"] = True

        fwd_params = self._get_forward_params()
        if "position_ids" in fwd_params:
            kwargs["position_ids"] = position_ids
        if "cache_position" in fwd_params:
            kwargs["cache_position"] = cache_position
        return self.model(**kwargs)

    def _decode_tokens_clean(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        """Decode token IDs without `clean_up_tokenization_spaces` mangling punctuation/spacing."""
        if not self.is_hf:
            return str(self.tokenizer.decode(token_ids))
        try:
            return str(
                self.tokenizer.decode(
                    token_ids,
                    skip_special_tokens=skip_special_tokens,
                    clean_up_tokenization_spaces=False,
                )
            )
        except TypeError:
            return str(self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens))

    def _apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str | None:
        if not (self.is_hf and hasattr(self.tokenizer, "apply_chat_template")):
            return None
        try:
            return str(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=enable_thinking,
                )
            )
        except TypeError:
            # Older tokenizers / templates without an `enable_thinking` kwarg
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=add_generation_prompt,
                    )
                )
            except Exception:  # noqa: BLE001
                return None
        except Exception:  # noqa: BLE001
            return None

    def _encode_prompt(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 3072,
        *,
        enable_thinking: bool = False,
    ) -> tuple[torch.Tensor, bool]:
        rendered = self._apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        if rendered is not None:
            ids = self.tokenizer.encode(
                rendered,
                add_special_tokens=False,
                truncation=True,
                max_length=max_tokens,
            )
            if ids:
                return (
                    torch.tensor([ids], dtype=torch.long, device=self.device),
                    _prompt_ends_in_unclosed_think(rendered),
                )

        joined = (
            "\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in messages)
            + "\n[ASSISTANT]\n"
        )
        if self.is_hf:
            ids = self.tokenizer.encode(joined, truncation=True, max_length=max_tokens)
        else:
            ids = self.tokenizer.encode(joined, max_len=max_tokens)
        return torch.tensor([ids], dtype=torch.long, device=self.device), False

    def _encode_continuation_prompt(
        self,
        handoff_content: str,
        *,
        enable_thinking: bool = False,
        max_tokens: int = 3072,
    ) -> tuple[torch.Tensor, bool]:
        """Encode a multi-agent KV continuation turn that closes the prior assistant turn cleanly."""
        sentinel_u = "__HASE_CONT_U__"
        sentinel_a = "__HASE_CONT_A__"
        rendered = self._apply_chat_template(
            [
                {"role": "user", "content": sentinel_u},
                {"role": "assistant", "content": sentinel_a},
                {"role": "user", "content": handoff_content},
            ],
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        if rendered is not None and sentinel_a in rendered:
            delta = rendered.split(sentinel_a, 1)[1]
            ids = self.tokenizer.encode(
                delta,
                add_special_tokens=False,
                truncation=True,
                max_length=max_tokens,
            )
            if ids:
                return (
                    torch.tensor([ids], dtype=torch.long, device=self.device),
                    _prompt_ends_in_unclosed_think(delta),
                )

        fallback_txt = f"\n[USER]\n{handoff_content}\n[ASSISTANT]\n"
        if self.is_hf:
            ids = self.tokenizer.encode(
                fallback_txt,
                add_special_tokens=False,
                truncation=True,
                max_length=max_tokens,
            )
        else:
            ids = self.tokenizer.encode(fallback_txt, max_len=max_tokens)
        return torch.tensor([ids], dtype=torch.long, device=self.device), False

    def _encode_hierarchical_judger_frame(
        self,
        judger: LatentAgentSpec,
        task_block: str,
        *,
        enable_thinking: bool = False,
        max_tokens: int = 3072,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Split the Judger chat-template prompt so specialist latents splice INSIDE the user turn."""
        sentinel = "__HASE_LATENT_STREAMS__"
        msgs = [
            {"role": "system", "content": judger.role_prompt},
            {
                "role": "user",
                "content": (
                    f"Task:\n{task_block}\n\n"
                    f"Shared Specialist Latent Working Memory:\n{sentinel}\n\n"
                    "Synthesize all specialist latent streams above into a clear, rigorous, "
                    "directly actionable final answer."
                ),
            },
        ]
        rendered = self._apply_chat_template(
            msgs,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        if rendered is not None and sentinel in rendered:
            prefix_txt, suffix_txt = rendered.split(sentinel, 1)
            p_ids = self.tokenizer.encode(
                prefix_txt, add_special_tokens=False, truncation=True, max_length=max_tokens
            )
            s_ids = self.tokenizer.encode(
                suffix_txt, add_special_tokens=False, truncation=True, max_length=max_tokens
            )
            if p_ids and s_ids:
                return (
                    torch.tensor([p_ids], dtype=torch.long, device=self.device),
                    torch.tensor([s_ids], dtype=torch.long, device=self.device),
                    _prompt_ends_in_unclosed_think(suffix_txt),
                )

        prefix_txt = (
            f"[SYSTEM]\n{judger.role_prompt}\n[USER]\nTask:\n{task_block}\n\n"
            "Shared Specialist Latent Working Memory:\n"
        )
        suffix_txt = (
            "\n\nSynthesize all specialist latent streams above into a clear, rigorous, "
            "directly actionable final answer.\n[ASSISTANT]\n"
        )
        if self.is_hf:
            p_ids = self.tokenizer.encode(prefix_txt, truncation=True, max_length=max_tokens)
            s_ids = self.tokenizer.encode(
                suffix_txt, add_special_tokens=False, truncation=True, max_length=max_tokens
            )
        else:
            p_ids = self.tokenizer.encode(prefix_txt, max_len=max_tokens)
            s_ids = self.tokenizer.encode(suffix_txt, max_len=max_tokens)
        return (
            torch.tensor([p_ids], dtype=torch.long, device=self.device),
            torch.tensor([s_ids], dtype=torch.long, device=self.device),
            False,
        )

    def _get_eos_ids(self) -> set[int]:
        return set(self.eos_ids) | {int(self.eos_id)}

    def _single_tag_token_ids(self, tag: str) -> set[int]:
        if not self.is_hf or self.tokenizer is None:
            return set()
        ids: set[int] = set()
        try:
            enc = self.tokenizer.encode(tag, add_special_tokens=False)
            if isinstance(enc, list) and len(enc) == 1:
                ids.add(int(enc[0]))
        except Exception:  # noqa: BLE001
            pass
        if hasattr(self.tokenizer, "convert_tokens_to_ids"):
            try:
                tid = self.tokenizer.convert_tokens_to_ids(tag)
                unk = getattr(self.tokenizer, "unk_token_id", None)
                if isinstance(tid, int) and tid >= 0 and tid != unk:
                    ids.add(tid)
            except Exception:  # noqa: BLE001
                pass
        return ids

    def _embed_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.model is not None
        if isinstance(self.model, TinyCausalLM):
            return self.model.tok_emb(input_ids)
        return self.model.get_input_embeddings()(input_ids)  # type: ignore[operator]

    def _tiny_forward_embeds(self, embeds_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Support `inputs_embeds` forward on `TinyCausalLM` (`(last_hidden, last_logits)`)."""
        assert isinstance(self.model, TinyCausalLM)
        bsz, seq_len, _ = embeds_seq.shape
        pos = torch.arange(seq_len, device=embeds_seq.device).unsqueeze(0).expand(bsz, seq_len)
        x = embeds_seq + self.model.pos_emb(pos % self.model.max_seq_len)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=embeds_seq.device),
            diagonal=1,
        )
        x = self.model.blocks(x, mask=causal_mask)
        h = self.model.ln_f(x)
        logits = self.model.lm_head(h)
        return h[:, -1, :], logits[:, -1, :]

    def _decode_from_state(
        self,
        last_logits: torch.Tensor,
        past_key_values: Any,
        tiny_embeds_seq: torch.Tensor | None,
        max_new_tokens: int,
        temperature: float,
        *,
        top_p: float | None = None,
        top_k: int = 20,
        repetition_penalty: float | None = None,
        consecutive_repeat_penalty: float | None = None,
        started_in_thinking: bool = False,
        enable_thinking: bool = False,
    ) -> tuple[str, str, int]:
        """Decode discrete text tokens ONLY at the final Judger stage.

        Enforces a thinking-token budget when a reasoning model enters `<think>`:
        if the model does not close `</think>` in time, `\n</think>\n\n` is injected
        into the live KV cache so the remaining token budget always produces a
        complete final answer instead of a truncated thinking trace.
        """
        assert self.model is not None
        generated: list[int] = []
        cur_logits = last_logits
        past = past_key_values
        cur_embeds = tiny_embeds_seq
        eos_ids = self._get_eos_ids()
        open_think_ids = self._single_tag_token_ids("<think>")
        close_think_ids = self._single_tag_token_ids("</think>")

        # Qwen3 best-practice sampling defaults: tighter top_p + mild repetition guard in non-thinking mode
        eff_top_p = (0.95 if enable_thinking else 0.8) if top_p is None else float(top_p)
        eff_rep_pen = (
            (1.0 if (enable_thinking or temperature <= 1e-5) else 1.05)
            if repetition_penalty is None
            else float(repetition_penalty)
        )
        eff_consec_pen = (
            (0.0 if temperature <= 1e-5 else 2.0)
            if consecutive_repeat_penalty is None
            else float(consecutive_repeat_penalty)
        )

        cap = max(1, min(max_new_tokens, 256 if not self.is_hf else max_new_tokens))
        in_thinking = bool(started_in_thinking)
        forced_close = False
        if enable_thinking:
            answer_reserve = min(1024, max(4, cap // 2))
        else:
            answer_reserve = min(1536, max(4, (cap * 2) // 3))
        think_budget = max(1, cap - answer_reserve)
        total_limit = cap

        while len(generated) < total_limit:
            next_id = _sample_next_token(
                cur_logits[0],
                temperature=temperature,
                top_p=eff_top_p,
                top_k=top_k,
                generated_ids=generated,
                repetition_penalty=eff_rep_pen,
                consecutive_repeat_penalty=eff_consec_pen,
            )
            if next_id in eos_ids and generated:
                break
            generated.append(next_id)
            if next_id in eos_ids:
                break

            if next_id in open_think_ids:
                in_thinking = True
            elif next_id in close_think_ids:
                in_thinking = False
            elif self.is_hf and (
                not (open_think_ids and close_think_ids)
                and (len(generated) <= 16 or len(generated) % 8 == 0 or len(generated) >= think_budget)
            ):
                partial = self._decode_tokens_clean(generated, skip_special_tokens=False)
                if started_in_thinking:
                    in_thinking = "</think>" not in partial.lower()
                else:
                    in_thinking = _prompt_ends_in_unclosed_think(partial)

            tok_t = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
            if isinstance(self.model, TinyCausalLM):
                assert cur_embeds is not None
                cur_embeds = torch.cat([cur_embeds, self._embed_ids(tok_t)], dim=1)
                _, cur_logits = self._tiny_forward_embeds(cur_embeds)
            else:
                out = self._model_forward_cached(
                    input_ids=tok_t,
                    past_key_values=past,
                )
                past = out.past_key_values
                cur_logits = out.logits[:, -1, :]

                # Budget-force closing `</think>` if a reasoning model is still inside `<think>`
                if (
                    self.is_hf
                    and cap >= 8
                    and in_thinking
                    and not forced_close
                    and len(generated) >= think_budget
                ):
                    close_ids = self.tokenizer.encode("\n</think>\n\n", add_special_tokens=False)
                    if close_ids:
                        close_t = torch.tensor([close_ids], dtype=torch.long, device=self.device)
                        c_out = self._model_forward_cached(
                            input_ids=close_t,
                            past_key_values=past,
                        )
                        past = c_out.past_key_values
                        cur_logits = c_out.logits[:, -1, :]
                        generated.extend(int(t) for t in close_ids)
                        total_limit = max(total_limit, len(generated) + answer_reserve)
                        in_thinking = False
                        forced_close = True

        if self.is_hf:
            # Prefer token-level `</think>` split so even special-token `</think>` markers are preserved
            last_close_pos = -1
            if close_think_ids:
                for pos in range(len(generated) - 1, -1, -1):
                    if generated[pos] in close_think_ids:
                        last_close_pos = pos
                        break
            if last_close_pos != -1:
                think_raw = self._decode_tokens_clean(
                    generated[:last_close_pos], skip_special_tokens=True
                )
                ans_raw = self._decode_tokens_clean(
                    generated[last_close_pos + 1 :], skip_special_tokens=True
                )
                # Also strip any nested/stray `<think>` tags inside either side
                _, think_clean, _ = split_thinking_and_answer(
                    f"{think_raw}</think>", started_in_thinking=True
                )
                final_text = ans_raw.strip()
                thinking_text = think_clean
            else:
                raw_text = self._decode_tokens_clean(generated, skip_special_tokens=True)
                final_text, thinking_text, _ = split_thinking_and_answer(
                    raw_text, started_in_thinking=started_in_thinking
                )
        else:
            final_text = self._decode_tokens_clean(generated).strip()
            thinking_text = ""

        return final_text, thinking_text, len(generated)

    def _build_agent_specs(
        self,
        mode: str,
        agents: list[dict[str, Any] | LatentAgentSpec] | None,
        latent_steps: int,
    ) -> list[LatentAgentSpec]:
        if agents:
            specs: list[LatentAgentSpec] = []
            for a in agents:
                if isinstance(a, LatentAgentSpec):
                    specs.append(a)
                else:
                    specs.append(
                        LatentAgentSpec(
                            name=str(a.get("name", f"Agent{len(specs)+1}")),
                            role_prompt=str(a.get("role_prompt", "")),
                            latent_steps=int(a.get("latent_steps", latent_steps)),
                        )
                    )
            return specs

        template = (
            DEFAULT_HIERARCHICAL_ROLES if mode == "hierarchical" else DEFAULT_SEQUENTIAL_ROLES
        )
        specs = []
        for idx, (r_name, r_prompt) in enumerate(template):
            is_final = idx == len(template) - 1
            specs.append(
                LatentAgentSpec(
                    name=r_name,
                    role_prompt=r_prompt,
                    latent_steps=0 if is_final else latent_steps,
                )
            )
        return specs

    def collaborate(
        self,
        query: str,
        context: str = "",
        mode: str = "sequential",
        latent_steps: int | None = None,
        agents: list[dict[str, Any] | LatentAgentSpec] | None = None,
        max_new_tokens: int = 2048,
        temperature: float = 0.3,
        enable_thinking: bool = False,
    ) -> LatentMASResult:
        """Execute training-free Sequential or Hierarchical LatentMAS collaboration."""
        t0 = time.monotonic()
        self.ensure_loaded()
        assert self.model is not None

        norm_mode = "hierarchical" if mode.lower().startswith("hier") else "sequential"
        steps_per_agent = self.default_latent_steps if latent_steps is None else max(1, int(latent_steps))
        specs = self._build_agent_specs(norm_mode, agents, steps_per_agent)
        if len(specs) < 2:
            specs.append(
                LatentAgentSpec(
                    name="Judger",
                    role_prompt="Synthesize the final answer clearly from latent working memory.",
                    latent_steps=0,
                )
            )

        task_block = f"{query.strip()}\n\nContext:\n{context.strip()}" if context.strip() else query.strip()
        per_agent_steps: dict[str, int] = {}
        mean_norms: dict[str, float] = {}
        thinking_text = ""

        with self._lock, torch.no_grad():
            if norm_mode == "sequential":
                past: Any = None
                tiny_seq: torch.Tensor | None = None
                last_logits: torch.Tensor | None = None
                judger_in_thinking = False

                for idx, ag in enumerate(specs):
                    is_last = idx == len(specs) - 1
                    if idx == 0:
                        msgs = [
                            {"role": "system", "content": ag.role_prompt},
                            {"role": "user", "content": task_block},
                        ]
                        seg_ids, seg_in_thinking = self._encode_prompt(
                            msgs, enable_thinking=enable_thinking
                        )
                    else:
                        handoff_txt = (
                            f"[{ag.name} Handoff]: {ag.role_prompt}\n"
                            + (
                                "Now synthesize and output the final answer directly."
                                if is_last
                                else "Continue reasoning in latent working memory."
                            )
                        )
                        seg_ids, seg_in_thinking = self._encode_continuation_prompt(
                            handoff_txt, enable_thinking=enable_thinking
                        )
                    if is_last:
                        judger_in_thinking = seg_in_thinking

                    if isinstance(self.model, TinyCausalLM):
                        seg_emb = self._embed_ids(seg_ids)
                        tiny_seq = (
                            seg_emb if tiny_seq is None else torch.cat([tiny_seq, seg_emb], dim=1)
                        )
                        last_hidden, last_logits = self._tiny_forward_embeds(tiny_seq)
                    else:
                        out = self._model_forward_cached(
                            input_ids=seg_ids,
                            past_key_values=past,
                            output_hidden_states=True,
                        )
                        past = out.past_key_values
                        last_hidden = out.hidden_states[-1][:, -1, :]
                        last_logits = out.logits[:, -1, :]

                    m_steps = 0 if is_last else max(1, ag.latent_steps)
                    per_agent_steps[ag.name] = m_steps
                    step_norms: list[float] = []

                    for _ in range(m_steps):
                        latent_vec = self.compute_latent_embedding(last_hidden, last_logits)
                        step_norms.append(float(latent_vec.float().norm(dim=-1).mean().item()))
                        latent_embed = latent_vec.unsqueeze(1)  # (1, 1, d)
                        if isinstance(self.model, TinyCausalLM):
                            assert tiny_seq is not None
                            tiny_seq = torch.cat([tiny_seq, latent_embed], dim=1)
                            last_hidden, last_logits = self._tiny_forward_embeds(tiny_seq)
                        else:
                            out = self._model_forward_cached(
                                inputs_embeds=latent_embed,
                                past_key_values=past,
                                output_hidden_states=True,
                            )
                            past = out.past_key_values
                            last_hidden = out.hidden_states[-1][:, -1, :]
                            last_logits = out.logits[:, -1, :]

                    if step_norms:
                        mean_norms[ag.name] = round(sum(step_norms) / len(step_norms), 4)

                assert last_logits is not None
                final_text, thinking_text, comp_toks = self._decode_from_state(
                    last_logits=last_logits,
                    past_key_values=past,
                    tiny_embeds_seq=tiny_seq,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    started_in_thinking=judger_in_thinking,
                    enable_thinking=enable_thinking,
                )
            else:
                # Hierarchical LatentMAS: Each specialist runs in an isolated fresh KV context,
                # then all specialists' aligned continuous latent streams are spliced into Judger's `inputs_embeds`!
                specialists = specs[:-1]
                judger = specs[-1]
                specialist_streams: list[tuple[str, torch.Tensor]] = []

                for sp in specialists:
                    sp_msgs = [
                        {"role": "system", "content": sp.role_prompt},
                        {"role": "user", "content": task_block},
                    ]
                    sp_ids, _ = self._encode_prompt(sp_msgs, enable_thinking=enable_thinking)
                    m_steps = max(1, sp.latent_steps)
                    per_agent_steps[sp.name] = m_steps
                    collected_latents: list[torch.Tensor] = []
                    step_norms = []

                    if isinstance(self.model, TinyCausalLM):
                        sp_seq = self._embed_ids(sp_ids)
                        last_hidden, sp_logits = self._tiny_forward_embeds(sp_seq)
                        for _ in range(m_steps):
                            l_vec = self.compute_latent_embedding(last_hidden, sp_logits)
                            step_norms.append(float(l_vec.float().norm(dim=-1).mean().item()))
                            l_emb = l_vec.unsqueeze(1)
                            collected_latents.append(l_emb)
                            sp_seq = torch.cat([sp_seq, l_emb], dim=1)
                            last_hidden, sp_logits = self._tiny_forward_embeds(sp_seq)
                    else:
                        out = self._model_forward_cached(
                            input_ids=sp_ids,
                            past_key_values=None,
                            output_hidden_states=True,
                        )
                        sp_past = out.past_key_values
                        last_hidden = out.hidden_states[-1][:, -1, :]
                        sp_logits = out.logits[:, -1, :]
                        for _ in range(m_steps):
                            l_vec = self.compute_latent_embedding(last_hidden, sp_logits)
                            step_norms.append(float(l_vec.float().norm(dim=-1).mean().item()))
                            l_emb = l_vec.unsqueeze(1)
                            collected_latents.append(l_emb)
                            out = self._model_forward_cached(
                                inputs_embeds=l_emb,
                                past_key_values=sp_past,
                                output_hidden_states=True,
                            )
                            sp_past = out.past_key_values
                            last_hidden = out.hidden_states[-1][:, -1, :]
                            sp_logits = out.logits[:, -1, :]

                    mean_norms[sp.name] = round(sum(step_norms) / len(step_norms), 4)
                    specialist_streams.append((sp.name, torch.cat(collected_latents, dim=1)))

                per_agent_steps[judger.name] = 0
                # Assemble Judger composite `inputs_embeds` with specialist latents spliced INSIDE the user turn
                prefix_ids, suffix_ids, judger_in_thinking = self._encode_hierarchical_judger_frame(
                    judger=judger,
                    task_block=task_block,
                    enable_thinking=enable_thinking,
                )
                embed_chunks: list[torch.Tensor] = [self._embed_ids(prefix_ids)]
                for sp_name, sp_latents in specialist_streams:
                    tag_txt = f"\n[{sp_name} Latent Stream]: "
                    if self.is_hf:
                        t_ids = self.tokenizer.encode(tag_txt, add_special_tokens=False) or [self.eos_id]
                    else:
                        t_ids = list(tag_txt.encode("utf-8"))
                    tag_t = torch.tensor([t_ids], dtype=torch.long, device=self.device)
                    embed_chunks.append(self._embed_ids(tag_t))
                    embed_chunks.append(sp_latents)
                embed_chunks.append(self._embed_ids(suffix_ids))

                full_embeds = torch.cat(embed_chunks, dim=1)
                if isinstance(self.model, TinyCausalLM):
                    _, j_logits = self._tiny_forward_embeds(full_embeds)
                    j_past = None
                    j_tiny_seq: torch.Tensor | None = full_embeds
                else:
                    j_out = self._model_forward_cached(
                        inputs_embeds=full_embeds,
                        past_key_values=None,
                    )
                    j_past = j_out.past_key_values
                    j_logits = j_out.logits[:, -1, :]
                    j_tiny_seq = None

                final_text, thinking_text, comp_toks = self._decode_from_state(
                    last_logits=j_logits,
                    past_key_values=j_past,
                    tiny_embeds_seq=j_tiny_seq,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    started_in_thinking=judger_in_thinking,
                    enable_thinking=enable_thinking,
                )

        total_latent = sum(per_agent_steps.values())
        # In text-based MAS, each non-final specialist typically emits ~350–600 tokens (~12x its latent steps)
        num_upstream = max(1, len(specs) - 1)
        est_saved = max(0, num_upstream * max(256, comp_toks) - total_latent)
        elapsed = round(time.monotonic() - t0, 3)

        return LatentMASResult(
            ok=True,
            mode=norm_mode,
            model=self.model_name,
            final_text=final_text,
            agents=[s.name for s in specs],
            per_agent_latent_steps=per_agent_steps,
            total_latent_steps=total_latent,
            completion_tokens=comp_toks,
            estimated_text_tokens_saved=est_saved,
            mean_latent_norms=mean_norms,
            alignment_target_norm=round(self._target_norm, 4),
            elapsed_s=elapsed,
            thinking_text=thinking_text,
        )


class RemoteLatentMASClient:
    """Zero-SSH HTTP client talking to `POST <worker_url>/latent_collaborate` on port 9101."""

    def __init__(
        self,
        worker_url: str,
        api_key: str = "EMPTY",
        timeout: float = 300.0,
    ) -> None:
        self.worker_url = worker_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        hdr = {"Content-Type": "application/json"}
        if self.api_key:
            hdr["Authorization"] = f"Bearer {self.api_key}"
        return hdr

    def collaborate(
        self,
        query: str,
        context: str = "",
        mode: str = "sequential",
        latent_steps: int = 16,
        agents: list[dict[str, Any]] | None = None,
        max_new_tokens: int = 2048,
        temperature: float = 0.3,
        model_name_or_path: str | None = None,
        sleep_vllm: bool | None = None,
        enable_thinking: bool = False,
    ) -> LatentMASResult:
        payload: dict[str, Any] = {
            "query": query,
            "context": context,
            "mode": mode,
            "latent_steps": int(latent_steps),
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "enable_thinking": bool(enable_thinking),
        }
        if agents:
            payload["agents"] = agents
        if model_name_or_path:
            payload["model"] = model_name_or_path
        if sleep_vllm is not None:
            payload["sleep_vllm"] = bool(sleep_vllm)
        try:
            resp = requests.post(
                f"{self.worker_url}/latent_collaborate",
                headers=self._headers(),
                json=payload,
                timeout=self.timeout,
            )
        except requests.ConnectionError as exc:
            raise RuntimeError(
                f"Cannot reach LatentMAS worker at `{self.worker_url}/latent_collaborate` (connection refused / port closed). "
                "Make sure you ran `git pull` on the GPU server and started `hase-lora-worker --host 0.0.0.0 --port 9101 "
                "--latent-model <HF_MODEL>` (and published `-p 9101:9101` or `--network host` if inside Docker)."
            ) from exc
        if resp.status_code == 401:
            raise requests.HTTPError(
                f"Worker at `{self.worker_url}` returned HTTP 401 Unauthorized. "
                "Ensure `--api-key` on `hase-lora-worker` matches `STRATA_API_KEY` (or set `HASE_LORA_WORKER_KEY` / "
                "`--lora-worker-key` on the client, or omit `--api-key` on `hase-lora-worker` to disable worker auth on a trusted LAN).",
                response=resp,
            )
        if resp.status_code == 404:
            raise requests.HTTPError(
                f"Worker at `{self.worker_url}` returned HTTP 404 for `/latent_collaborate`. "
                "The GPU host is running an older `hase-lora-worker` process from before LatentMAS was added — "
                "run `git pull` on the GPU server and restart `hase-lora-worker --latent-model <HF_MODEL>`.",
                response=resp,
            )
        if resp.status_code >= 400:
            detail = resp.text[:400]
            try:
                detail = str(resp.json().get("error") or detail)
            except Exception:  # noqa: BLE001
                pass
            raise requests.HTTPError(
                f"LatentMAS worker HTTP {resp.status_code} from {self.worker_url}/latent_collaborate: {detail}",
                response=resp,
            )
        data = resp.json()
        return LatentMASResult(
            ok=bool(data.get("ok", True)),
            mode=str(data.get("mode", mode)),
            model=str(data.get("model", "remote")),
            final_text=str(data.get("final_text", "")),
            agents=list(data.get("agents", [])),
            per_agent_latent_steps=dict(data.get("per_agent_latent_steps", {})),
            total_latent_steps=int(data.get("total_latent_steps", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            estimated_text_tokens_saved=int(data.get("estimated_text_tokens_saved", 0)),
            mean_latent_norms=dict(data.get("mean_latent_norms", {})),
            alignment_target_norm=float(data.get("alignment_target_norm", 0.0)),
            elapsed_s=float(data.get("elapsed_s", 0.0)),
            thinking_text=str(data.get("thinking_text", "")),
        )
