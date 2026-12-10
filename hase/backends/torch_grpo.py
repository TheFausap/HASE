"""Real PyTorch GRPO Policy Backend for HASE (§3.3, Appendix D).

Supports two model modes:
  1. HuggingFace `AutoModelForCausalLM` (e.g., `gpt2` or any local HF causal LM),
     updating either top transformer blocks / LM head or full weights via AdamW
     using `grpo_surrogate_loss` (clipped ratio + Schulman KL against frozen π_ref).
  2. Built-in lightweight `TinyCausalLM` (byte-level causal transformer) for fast
     CPU/GPU unit verification and self-contained GRPO weight co-evolution tests.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from hase.backends.base import PolicyBackend, PolicyTurnOutput
from hase.grpo import grpo_surrogate_loss
from hase.types import Trajectory


class _ByteTokenizer:
    """Minimal deterministic byte-level tokenizer (vocab=260) for TinyCausalLM."""

    PAD_ID = 256
    BOS_ID = 257
    EOS_ID = 258
    VOCAB_SIZE = 260

    def encode(self, text: str, max_len: int = 1024) -> list[int]:
        raw = list(text.encode("utf-8", errors="replace"))[: max_len - 1]
        return [self.BOS_ID] + raw

    def decode(self, ids: list[int]) -> str:
        clean = [b for b in ids if 0 <= b < 256]
        return bytes(clean).decode("utf-8", errors="replace")


class TinyCausalLM(nn.Module):
    """Compact causal transformer for fast local GRPO weight-update verification."""

    def __init__(
        self,
        vocab_size: int = 260,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.tok_emb(input_ids) + self.pos_emb(pos % self.max_seq_len)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=input_ids.device),
            diagonal=1,
        )
        x = self.blocks(x, mask=causal_mask)
        x = self.ln_f(x)
        return self.lm_head(x)


class TorchGRPOBackend(PolicyBackend):
    """Genuine PyTorch GRPO policy backend updating neural weights θ across epochs."""

    def __init__(
        self,
        model_name_or_path: str = "tiny",
        device: str | None = None,
        lr: float = 1e-4,
        clip_eps: float = 0.2,
        kl_coef: float = 0.02,
        ppo_steps_per_update: int = 2,
        freeze_policy: bool = False,
        action_candidates: list[str] | None = None,
    ) -> None:
        super().__init__(freeze_policy=freeze_policy)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.clip_eps = clip_eps
        self.kl_coef = kl_coef
        self.ppo_steps_per_update = ppo_steps_per_update
        # Optional discrete action-template bank for structured decoding with small LMs
        self.action_candidates = action_candidates

        if model_name_or_path == "tiny":
            self.is_hf = False
            self.tokenizer: Any = _ByteTokenizer()
            self.model: nn.Module = TinyCausalLM().to(self.device)
            self.eos_token_id = _ByteTokenizer.EOS_ID
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.is_hf = True
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name_or_path, local_files_only=True
            )
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.eos_token_id = int(self.tokenizer.eos_token_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path, local_files_only=True
            ).to(self.device)
            # Freeze bottom layers to fit comfortably in 6GB VRAM / CPU
            params = list(self.model.parameters())
            if len(params) > 24:
                for p in params[:-16]:
                    p.requires_grad = False

        # Frozen reference policy π_ref for KL regularization
        self.ref_model = copy.deepcopy(self.model).to(self.device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable_params, lr=lr)
        self.update_count = 0

    def _encode_messages(self, messages: list[dict[str, str]], max_prompt_tokens: int = 768) -> list[int]:
        joined = "\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in messages) + "\n[ASSISTANT]\n"
        if self.is_hf:
            ids = self.tokenizer.encode(joined, truncation=True, max_length=max_prompt_tokens)
            return [int(x) for x in ids]
        return self.tokenizer.encode(joined, max_len=max_prompt_tokens)

    def _encode_response(self, text: str, max_resp_tokens: int = 512) -> list[int]:
        if self.is_hf:
            ids = self.tokenizer.encode(
                text, add_special_tokens=False, truncation=True, max_length=max_resp_tokens
            )
            return [int(x) for x in ids] or [self.eos_token_id]
        raw = list(text.encode("utf-8", errors="replace"))[:max_resp_tokens]
        return raw + [self.eos_token_id]

    def _forward_response_logprobs(
        self,
        model: nn.Module,
        prompt_ids: list[int],
        response_ids: list[int],
    ) -> torch.Tensor:
        """Compute per-token log π(response_t | prompt, response_<t) of shape (len(response_ids),)."""
        full_ids = torch.tensor([prompt_ids + response_ids], dtype=torch.long, device=self.device)
        outputs = model(full_ids)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        # Token at full_ids[0, P + k] is predicted by logits[0, P + k - 1]
        P = len(prompt_ids)
        R = len(response_ids)
        pred_logits = logits[0, P - 1 : P - 1 + R, :]  # (R, V)
        log_probs = F.log_softmax(pred_logits, dim=-1)
        target = torch.tensor(response_ids, dtype=torch.long, device=self.device).unsqueeze(-1)
        selected = log_probs.gather(dim=-1, index=target).squeeze(-1)  # (R,)
        return selected

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 256,
        enable_thinking: bool = True,
        tools: list[dict[str, Any]] | None = None,
    ) -> PolicyTurnOutput:
        self.model.eval()
        prompt_ids = self._encode_messages(messages)

        # Structured candidate-scoring mode when `action_candidates` are supplied:
        # samples from π_θ(candidate | prompt) proportional to length-normalized LM log-prob!
        if self.action_candidates:
            cand_resp_ids: list[list[int]] = []
            cand_tok_lps: list[list[float]] = []
            cand_scores: list[float] = []
            with torch.no_grad():
                for cand in self.action_candidates:
                    r_ids = self._encode_response(cand)
                    tok_lp = self._forward_response_logprobs(self.model, prompt_ids, r_ids)
                    cand_resp_ids.append(r_ids)
                    cand_tok_lps.append([float(x) for x in tok_lp.cpu().tolist()])
                    cand_scores.append(float(tok_lp.mean().item()))

            scores_t = torch.tensor(cand_scores, dtype=torch.float32)
            if temperature <= 1e-5:
                idx = int(torch.argmax(scores_t).item())
            else:
                probs = F.softmax(scores_t / temperature, dim=-1)
                idx = int(torch.multinomial(probs, num_samples=1).item())

            return PolicyTurnOutput(
                text=self.action_candidates[idx],
                prompt_token_ids=prompt_ids,
                response_token_ids=cand_resp_ids[idx],
                token_logprobs=cand_tok_lps[idx],
            )

        # Autoregressive token sampling mode
        generated: list[int] = []
        tok_logprobs: list[float] = []
        cur_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        cap = min(max_tokens, 256)

        with torch.no_grad():
            for _ in range(cap):
                out = self.model(cur_ids)
                logits = (out.logits if hasattr(out, "logits") else out)[0, -1, :]
                log_probs = F.log_softmax(logits, dim=-1)
                if temperature <= 1e-5:
                    next_id = int(torch.argmax(log_probs).item())
                else:
                    scaled = F.softmax(logits / temperature, dim=-1)
                    next_id = int(torch.multinomial(scaled, num_samples=1).item())
                generated.append(next_id)
                tok_logprobs.append(float(log_probs[next_id].item()))
                if next_id == self.eos_token_id:
                    break
                cur_ids = torch.cat(
                    [cur_ids, torch.tensor([[next_id]], dtype=torch.long, device=self.device)],
                    dim=1,
                )

        if self.is_hf:
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
        else:
            text = self.tokenizer.decode(generated)
        return PolicyTurnOutput(
            text=text,
            prompt_token_ids=prompt_ids,
            response_token_ids=generated,
            token_logprobs=tok_logprobs,
        )

    def update_policy(self, trajectories: list[Trajectory]) -> dict[str, Any]:
        """Run GRPO clipped-surrogate + KL gradient steps over rollout turns."""
        if self.freeze_policy or not trajectories:
            return {"updated": False, "mode": "frozen"}

        # Gather valid turns with non-zero trajectory advantage and token traces
        active_turns: list[tuple[list[int], list[int], list[float], float]] = []
        for traj in trajectories:
            if abs(traj.advantage) < 1e-8:
                continue
            for turn in traj.turns:
                if (
                    turn.prompt_token_ids
                    and turn.response_token_ids
                    and turn.old_token_logprobs
                ):
                    active_turns.append(
                        (
                            turn.prompt_token_ids,
                            turn.response_token_ids,
                            turn.old_token_logprobs,
                            traj.advantage,
                        )
                    )

        if not active_turns:
            return {"updated": False, "reason": "zero_advantage_variance"}

        self.model.train()
        metrics_accum = {"loss": 0.0, "policy_obj": 0.0, "kl": 0.0, "clipped_frac": 0.0}
        total_steps = 0

        # Precompute reference policy logprobs once
        ref_lps_cache: list[torch.Tensor] = []
        with torch.no_grad():
            for p_ids, r_ids, _, _ in active_turns:
                ref_lps_cache.append(self._forward_response_logprobs(self.ref_model, p_ids, r_ids))

        for _ in range(self.ppo_steps_per_update):
            self.optimizer.zero_grad()
            batch_losses: list[torch.Tensor] = []
            for idx, (p_ids, r_ids, old_lps_list, adv) in enumerate(active_turns):
                new_lps = self._forward_response_logprobs(self.model, p_ids, r_ids)
                old_lps = torch.tensor(old_lps_list, dtype=new_lps.dtype, device=self.device)
                loss, m = grpo_surrogate_loss(
                    new_logprobs=new_lps,
                    old_logprobs=old_lps,
                    ref_logprobs=ref_lps_cache[idx],
                    advantage=adv,
                    clip_eps=self.clip_eps,
                    kl_coef=self.kl_coef,
                )
                batch_losses.append(loss)
                for k in metrics_accum:
                    metrics_accum[k] += m[k]
                total_steps += 1

            mean_loss = torch.stack(batch_losses).mean()
            mean_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

        self.update_count += 1
        for k in metrics_accum:
            metrics_accum[k] /= max(1, total_steps)
        metrics_accum["updated"] = True
        metrics_accum["update_count"] = self.update_count
        metrics_accum["active_turns"] = len(active_turns)
        return metrics_accum
