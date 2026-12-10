"""Live PyTorch Neural Policy/Value Head (`V_φ`) for Immediate Strata Rollout Adaptation.

Provides real gradient-based neural adaptation alongside remote HTTP inference servers
(like Strata serving quantized `qwen3.8-flash-next-iq3_s`):
  - Maps `(query, lens, response)` via signed multi-scale n-gram & structural feature
    hashing (`D = 2048`) into a residual MLP `PolicyValueNet` (`~280K` parameters).
  - Trains via Smooth-L1 GRPO reward/advantage regression + pairwise Bradley-Terry
    margin ranking loss on `.hase/episodes.jsonl` and `.hase/mismatches.jsonl`.
  - Persists weights in `.hase/neural_head.pt` and runs in `<2ms` on CPU to:
      1) Route 1-on-1 conversational turns to the highest-expected-value lens, and
      2) Re-weight `/fanout` candidates (`π_θ(y|x) ∝ π_base(y|x) exp(β V_φ(x, y))`).
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hase.agent.store import HASEBrainstormStore
from hase.grpo import compute_entropic_advantages
from hase.types import HarnessState

FEATURE_DIM = 2048


def _hash_slot_and_sign(token: str, dim: int = FEATURE_DIM - 16) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    slot = val % dim
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return slot, sign


def featurize_interaction(query: str, response: str, lens: str = "") -> np.ndarray:
    """Encode `(query, lens, response)` into a fixed `FEATURE_DIM` float32 vector."""
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    hash_dim = FEATURE_DIM - 16

    q_toks = re.findall(r"[a-z0-9_]+", (query or "").lower())[:120]
    r_toks = re.findall(r"[a-z0-9_]+", (response or "").lower())[:400]
    l_toks = re.findall(r"[a-z0-9_]+", (lens or "").lower())[:20]

    for tok in q_toks:
        s, sgn = _hash_slot_and_sign(f"q:{tok}", hash_dim)
        vec[s] += 0.5 * sgn

    for tok in l_toks:
        s, sgn = _hash_slot_and_sign(f"l:{tok}", hash_dim)
        vec[s] += 1.0 * sgn
        for qt in q_toks[:25]:
            s2, sgn2 = _hash_slot_and_sign(f"ql:{qt}:{tok}", hash_dim)
            vec[s2] += 0.4 * sgn2

    for idx, tok in enumerate(r_toks):
        s, sgn = _hash_slot_and_sign(f"r:{tok}", hash_dim)
        vec[s] += sgn
        if idx + 1 < len(r_toks):
            s_bi, sgn_bi = _hash_slot_and_sign(f"r2:{tok}_{r_toks[idx + 1]}", hash_dim)
            vec[s_bi] += 0.7 * sgn_bi

    # Query-response overlap interaction terms
    q_set = set(q_toks)
    overlap_cnt = 0
    for tok in set(r_toks):
        if tok in q_set:
            overlap_cnt += 1
            so, sgno = _hash_slot_and_sign(f"qr:{tok}", hash_dim)
            vec[so] += 1.2 * sgno

    # Normalize hashed bag component
    norm = float(np.linalg.norm(vec[:hash_dim]))
    if norm > 1e-6:
        vec[:hash_dim] /= norm

    # Explicit structural / quantitative quality features in last 16 dims
    raw_r = response or ""
    low_r = raw_r.lower()
    base = hash_dim
    vec[base + 0] = min(1.0, len(r_toks) / 200.0)
    vec[base + 1] = 1.0 if "```" in raw_r else 0.0
    vec[base + 2] = min(1.0, len(re.findall(r"\b\d+(?:\.\d+)?\s*(?:us|ms|ns|kb|mb|gb|hz|%)\b", low_r)) / 5.0)
    vec[base + 3] = 1.0 if ("trade-off" in low_r or "tradeoff" in low_r) else 0.0
    vec[base + 4] = 1.0 if ("failure mode" in low_r or "edge case" in low_r or "recovery" in low_r) else 0.0
    vec[base + 5] = min(1.0, overlap_cnt / max(1, len(q_set)))
    vec[base + 6] = 1.0 if any(bw in low_r for bw in ("synergy", "blockchain", "paradigm shift")) else 0.0
    vec[base + 7] = min(1.0, raw_r.count("\n- ") / 8.0)
    return vec


class PolicyValueNet(nn.Module):
    """Residual MLP predicting expected oracle preference / value in [0, 1]."""

    def __init__(self, in_dim: int = FEATURE_DIM, hidden_dim: int = 128) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.res_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.res_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln1(self.in_proj(x)))
        r = self.res_fc2(F.gelu(self.res_fc1(h)))
        h = self.ln2(h + r)
        return torch.sigmoid(self.head(h)).squeeze(-1)


class NeuralPolicyAdapter:
    """Manages training, persistence, and live rollout scoring for `PolicyValueNet`."""

    def __init__(self, store: HASEBrainstormStore, lr: float = 2e-3) -> None:
        self.store = store
        self.lr = lr
        self.model = PolicyValueNet()
        self.is_trained = False
        self.train_steps = 0
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if self.store.neural_head_file.exists():
            try:
                ckpt = torch.load(
                    self.store.neural_head_file, map_location="cpu", weights_only=True
                )
                self.model.load_state_dict(ckpt["state_dict"])
                self.train_steps = int(ckpt.get("train_steps", 1))
                self.is_trained = self.train_steps > 0
            except Exception:  # noqa: BLE001
                self.is_trained = False

    def save(self) -> None:
        torch.save(
            {"state_dict": self.model.state_dict(), "train_steps": self.train_steps},
            self.store.neural_head_file,
        )

    def score_candidate(self, query: str, response: str, lens: str = "") -> float:
        """Predict scalar policy value V_φ(query, lens, response) in [0, 1]."""
        if not self.is_trained:
            return 0.5
        self.model.eval()
        feat = featurize_interaction(query, response, lens)
        with torch.no_grad():
            pred = self.model(torch.from_numpy(feat).unsqueeze(0))
        return float(pred[0].item())

    def select_best_lens(
        self, query: str, lenses: list[tuple[str, str]]
    ) -> tuple[str, str, float]:
        """Select highest-value lens `(name, description, score)` for a 1-on-1 query."""
        if not self.is_trained or not lenses:
            return lenses[0][0], lenses[0][1], 0.5
        best_idx = 0
        best_val = -1.0
        for idx, (l_name, l_desc) in enumerate(lenses):
            val = self.score_candidate(query, response=l_desc, lens=l_name)
            if val > best_val:
                best_val = val
                best_idx = idx
        return lenses[best_idx][0], lenses[best_idx][1], best_val

    def train_from_store(
        self, aligned_harness: HarnessState | None = None, epochs: int = 25
    ) -> dict[str, Any]:
        """Train `PolicyValueNet` on episodes + mismatch counterexamples using PyTorch."""
        episodes = self.store.list_episodes()
        mismatches = self.store.list_mismatches()
        if len(episodes) + len(mismatches) < 2:
            return {"updated": False, "samples": len(episodes)}

        active_h = aligned_harness or self.store.load_harness()
        feats_list: list[np.ndarray] = []
        targets_list: list[float] = []
        raw_rewards: list[float] = []

        for ep in episodes[-64:]:
            if ep.oracle_score is not None:
                r = float(ep.oracle_score)
            else:
                r, _, _ = self.store.run_critic(ep.query, ep.response, harness=active_h)
            feats_list.append(featurize_interaction(ep.query, ep.response, ep.lens))
            targets_list.append(float(max(0.0, min(1.0, r))))
            raw_rewards.append(r)

        # Pairwise preference pairs `(good_feat, bad_feat)` from mismatches and `/fanout`
        pref_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for mc in mismatches[-32:]:
            bad_f = featurize_interaction(mc.query, mc.response, "")
            if mc.kind == "overrated_mistake":
                feats_list.append(bad_f)
                targets_list.append(0.05)
                raw_rewards.append(0.0)
            elif mc.kind == "underrated_good":
                feats_list.append(bad_f)
                targets_list.append(0.95)
                raw_rewards.append(1.0)
            elif mc.kind == "pairwise_inversion" and mc.better_response:
                good_f = featurize_interaction(mc.query, mc.better_response, "")
                pref_pairs.append((good_f, bad_f))
                feats_list.extend([good_f, bad_f])
                targets_list.extend([0.95, 0.15])
                raw_rewards.extend([1.0, 0.1])

        if len(feats_list) < 2:
            return {"updated": False, "samples": len(feats_list)}

        # Weight sample importance using GRPO entropic adaptive-β advantages!
        advs = compute_entropic_advantages(raw_rewards, target_entropy_ratio=0.75)
        sample_weights = np.clip(1.0 + 0.35 * np.abs(np.asarray(advs, dtype=np.float32)), 0.5, 2.5)

        x_t = torch.from_numpy(np.stack(feats_list, axis=0))
        y_t = torch.tensor(targets_list, dtype=torch.float32)
        w_t = torch.from_numpy(sample_weights)

        good_pair_t: torch.Tensor | None = None
        bad_pair_t: torch.Tensor | None = None
        if pref_pairs:
            good_pair_t = torch.from_numpy(np.stack([p[0] for p in pref_pairs], axis=0))
            bad_pair_t = torch.from_numpy(np.stack([p[1] for p in pref_pairs], axis=0))

        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

        init_loss = 0.0
        final_loss = 0.0
        for ep_idx in range(epochs):
            opt.zero_grad()
            preds = self.model(x_t)
            reg_loss = (F.smooth_l1_loss(preds, y_t, reduction="none") * w_t).mean()

            rank_loss = torch.tensor(0.0)
            if good_pair_t is not None and bad_pair_t is not None:
                v_good = self.model(good_pair_t)
                v_bad = self.model(bad_pair_t)
                # Bradley-Terry pairwise preference loss with temperature 0.25
                rank_loss = -F.logsigmoid((v_good - v_bad) / 0.25).mean()

            loss = reg_loss + 0.5 * rank_loss
            if ep_idx == 0:
                init_loss = float(loss.item())
            final_loss = float(loss.item())
            loss.backward()
            opt.step()

        self.train_steps += epochs
        self.is_trained = True
        self.save()
        return {
            "updated": True,
            "samples": len(feats_list),
            "pairs": len(pref_pairs),
            "init_loss": round(init_loss, 5),
            "final_loss": round(final_loss, 5),
            "train_steps": self.train_steps,
        }
