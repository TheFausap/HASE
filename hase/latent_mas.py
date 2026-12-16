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
        ridge_lambda: float = 1e-3,
        default_latent_steps: int = 16,
        lazy_load: bool = True,
    ) -> None:
        self.model_name = model_name_or_path
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.ridge_lambda = ridge_lambda
        self.default_latent_steps = default_latent_steps
        self.is_hf = model_name_or_path != "tiny"

        self._lock = threading.Lock()
        self._loaded = False
        self.tokenizer: Any = None
        self.model: nn.Module | None = None
        self.eos_id: int = 0
        self._realign_matrix: torch.Tensor | None = None
        self._target_norm: float = 1.0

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
                self.eos_id = int(self.tokenizer.eos_token_id)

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
            reg = float(self.ridge_lambda) * (
                float(torch.diagonal(gram).mean().abs().item()) or 1.0
            )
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

    def _encode_prompt(self, messages: list[dict[str, str]], max_tokens: int = 3072) -> torch.Tensor:
        if self.is_hf and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                rendered = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                ids = self.tokenizer.encode(
                    rendered,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=max_tokens,
                )
                if ids:
                    return torch.tensor([ids], dtype=torch.long, device=self.device)
            except Exception:  # noqa: BLE001
                pass

        joined = (
            "\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in messages)
            + "\n[ASSISTANT]\n"
        )
        if self.is_hf:
            ids = self.tokenizer.encode(joined, truncation=True, max_length=max_tokens)
        else:
            ids = self.tokenizer.encode(joined, max_len=max_tokens)
        return torch.tensor([ids], dtype=torch.long, device=self.device)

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
    ) -> tuple[str, int]:
        """Decode discrete text tokens ONLY at the final Judger stage."""
        assert self.model is not None
        generated: list[int] = []
        cur_logits = last_logits
        past = past_key_values
        cur_embeds = tiny_embeds_seq

        cap = max(1, min(max_new_tokens, 256 if not self.is_hf else max_new_tokens))
        for _ in range(cap):
            if temperature <= 1e-5:
                next_id = int(torch.argmax(cur_logits[0], dim=-1).item())
            else:
                probs = F.softmax(cur_logits[0].float() / temperature, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())
            if next_id == self.eos_id and generated:
                break
            generated.append(next_id)
            if next_id == self.eos_id:
                break

            tok_t = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
            if isinstance(self.model, TinyCausalLM):
                assert cur_embeds is not None
                cur_embeds = torch.cat([cur_embeds, self._embed_ids(tok_t)], dim=1)
                _, cur_logits = self._tiny_forward_embeds(cur_embeds)
            else:
                past_len = _past_kv_length(past)
                attn_mask = torch.ones((1, past_len + 1), dtype=torch.long, device=self.device)
                out = self.model(
                    input_ids=tok_t,
                    attention_mask=attn_mask,
                    past_key_values=past,
                    use_cache=True,
                    return_dict=True,
                )
                past = out.past_key_values
                cur_logits = out.logits[:, -1, :]

        if self.is_hf:
            text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        else:
            text = self.tokenizer.decode(generated).strip()
        return text, len(generated)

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
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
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

        with self._lock, torch.no_grad():
            if norm_mode == "sequential":
                past: Any = None
                tiny_seq: torch.Tensor | None = None
                last_logits: torch.Tensor | None = None

                for idx, ag in enumerate(specs):
                    is_last = idx == len(specs) - 1
                    if idx == 0:
                        msgs = [
                            {"role": "system", "content": ag.role_prompt},
                            {"role": "user", "content": task_block},
                        ]
                    else:
                        msgs = [
                            {
                                "role": "user",
                                "content": (
                                    f"[{ag.name} Handoff]: {ag.role_prompt}\n"
                                    + (
                                        "Now synthesize and output the final answer."
                                        if is_last
                                        else "Continue reasoning in latent working memory."
                                    )
                                ),
                            }
                        ]
                    seg_ids = self._encode_prompt(msgs)

                    if isinstance(self.model, TinyCausalLM):
                        seg_emb = self._embed_ids(seg_ids)
                        tiny_seq = (
                            seg_emb if tiny_seq is None else torch.cat([tiny_seq, seg_emb], dim=1)
                        )
                        last_hidden, last_logits = self._tiny_forward_embeds(tiny_seq)
                    else:
                        past_len = _past_kv_length(past)
                        attn_mask = torch.ones(
                            (1, past_len + int(seg_ids.shape[1])),
                            dtype=torch.long,
                            device=self.device,
                        )
                        out = self.model(
                            input_ids=seg_ids,
                            attention_mask=attn_mask,
                            past_key_values=past,
                            use_cache=True,
                            output_hidden_states=True,
                            return_dict=True,
                        )
                        past = out.past_key_values
                        last_hidden = out.hidden_states[-1][:, -1, :]
                        last_logits = out.logits[:, -1, :]

                    m_steps = 0 if is_last else max(1, ag.latent_steps)
                    per_agent_steps[ag.name] = m_steps
                    step_norms: list[float] = []

                    for _ in range(m_steps):
                        latent_vec = self.apply_latent_realignment(last_hidden)
                        step_norms.append(float(latent_vec.float().norm(dim=-1).mean().item()))
                        latent_embed = latent_vec.unsqueeze(1)  # (1, 1, d)
                        if isinstance(self.model, TinyCausalLM):
                            assert tiny_seq is not None
                            tiny_seq = torch.cat([tiny_seq, latent_embed], dim=1)
                            last_hidden, last_logits = self._tiny_forward_embeds(tiny_seq)
                        else:
                            p_len = _past_kv_length(past)
                            l_mask = torch.ones(
                                (1, p_len + 1), dtype=torch.long, device=self.device
                            )
                            out = self.model(
                                inputs_embeds=latent_embed,
                                attention_mask=l_mask,
                                past_key_values=past,
                                use_cache=True,
                                output_hidden_states=True,
                                return_dict=True,
                            )
                            past = out.past_key_values
                            last_hidden = out.hidden_states[-1][:, -1, :]
                            last_logits = out.logits[:, -1, :]

                    if step_norms:
                        mean_norms[ag.name] = round(sum(step_norms) / len(step_norms), 4)

                assert last_logits is not None
                final_text, comp_toks = self._decode_from_state(
                    last_logits=last_logits,
                    past_key_values=past,
                    tiny_embeds_seq=tiny_seq,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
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
                    sp_ids = self._encode_prompt(sp_msgs)
                    m_steps = max(1, sp.latent_steps)
                    per_agent_steps[sp.name] = m_steps
                    collected_latents: list[torch.Tensor] = []
                    step_norms = []

                    if isinstance(self.model, TinyCausalLM):
                        sp_seq = self._embed_ids(sp_ids)
                        last_hidden, _ = self._tiny_forward_embeds(sp_seq)
                        for _ in range(m_steps):
                            l_vec = self.apply_latent_realignment(last_hidden)
                            step_norms.append(float(l_vec.float().norm(dim=-1).mean().item()))
                            l_emb = l_vec.unsqueeze(1)
                            collected_latents.append(l_emb)
                            sp_seq = torch.cat([sp_seq, l_emb], dim=1)
                            last_hidden, _ = self._tiny_forward_embeds(sp_seq)
                    else:
                        sp_mask = torch.ones_like(sp_ids, dtype=torch.long, device=self.device)
                        out = self.model(
                            input_ids=sp_ids,
                            attention_mask=sp_mask,
                            use_cache=True,
                            output_hidden_states=True,
                            return_dict=True,
                        )
                        sp_past = out.past_key_values
                        last_hidden = out.hidden_states[-1][:, -1, :]
                        for _ in range(m_steps):
                            l_vec = self.apply_latent_realignment(last_hidden)
                            step_norms.append(float(l_vec.float().norm(dim=-1).mean().item()))
                            l_emb = l_vec.unsqueeze(1)
                            collected_latents.append(l_emb)
                            p_len = _past_kv_length(sp_past)
                            l_mask = torch.ones(
                                (1, p_len + 1), dtype=torch.long, device=self.device
                            )
                            out = self.model(
                                inputs_embeds=l_emb,
                                attention_mask=l_mask,
                                past_key_values=sp_past,
                                use_cache=True,
                                output_hidden_states=True,
                                return_dict=True,
                            )
                            sp_past = out.past_key_values
                            last_hidden = out.hidden_states[-1][:, -1, :]

                    mean_norms[sp.name] = round(sum(step_norms) / len(step_norms), 4)
                    specialist_streams.append((sp.name, torch.cat(collected_latents, dim=1)))

                per_agent_steps[judger.name] = 0
                # Assemble Judger composite `inputs_embeds`: [intro_embeds, tag_1, E^{(1)}, ..., outro_embeds]
                intro_ids = self._encode_prompt(
                    [
                        {"role": "system", "content": judger.role_prompt},
                        {
                            "role": "user",
                            "content": f"Task:\n{task_block}\n\nShared Specialist Latent Working Memory:",
                        },
                    ]
                )
                embed_chunks: list[torch.Tensor] = [self._embed_ids(intro_ids)]
                for sp_name, sp_latents in specialist_streams:
                    tag_txt = f"\n[{sp_name} Latent Stream]: "
                    if self.is_hf:
                        t_ids = self.tokenizer.encode(tag_txt, add_special_tokens=False) or [self.eos_id]
                    else:
                        t_ids = list(tag_txt.encode("utf-8"))
                    tag_t = torch.tensor([t_ids], dtype=torch.long, device=self.device)
                    embed_chunks.append(self._embed_ids(tag_t))
                    embed_chunks.append(sp_latents)

                outro_txt = "\nSynthesize all specialist latent streams into the final answer:\n"
                if self.is_hf:
                    o_ids = self.tokenizer.encode(outro_txt, add_special_tokens=False) or [self.eos_id]
                else:
                    o_ids = list(outro_txt.encode("utf-8"))
                outro_t = torch.tensor([o_ids], dtype=torch.long, device=self.device)
                embed_chunks.append(self._embed_ids(outro_t))

                full_embeds = torch.cat(embed_chunks, dim=1)
                if isinstance(self.model, TinyCausalLM):
                    _, j_logits = self._tiny_forward_embeds(full_embeds)
                    j_past = None
                    j_tiny_seq: torch.Tensor | None = full_embeds
                else:
                    j_mask = torch.ones(
                        (1, int(full_embeds.shape[1])), dtype=torch.long, device=self.device
                    )
                    j_out = self.model(
                        inputs_embeds=full_embeds,
                        attention_mask=j_mask,
                        use_cache=True,
                        return_dict=True,
                    )
                    j_past = j_out.past_key_values
                    j_logits = j_out.logits[:, -1, :]
                    j_tiny_seq = None

                final_text, comp_toks = self._decode_from_state(
                    last_logits=j_logits,
                    past_key_values=j_past,
                    tiny_embeds_seq=j_tiny_seq,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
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
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
        model_name_or_path: str | None = None,
        sleep_vllm: bool | None = None,
    ) -> LatentMASResult:
        payload: dict[str, Any] = {
            "query": query,
            "context": context,
            "mode": mode,
            "latent_steps": int(latent_steps),
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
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
        )
