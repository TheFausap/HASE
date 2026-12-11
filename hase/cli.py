"""Command-Line Interface and End-to-End Experiment Runner for HASE."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hase.backends.base import PolicyBackend
from hase.backends.scripted import ScriptedPolicyBackend
from hase.backends.strata_api import StrataAPIBackend
from hase.backends.torch_grpo import TorchGRPOBackend
from hase.backends.vllm_sleep_lora import VLLMSleepWakeLoRABackend
from hase.orchestrator import HASEConfig, HASEOrchestrator, HASERunResult
from hase.tasks.alpha_mining import AlphaMiningTask
from hase.tasks.circle_packing import CirclePackingTask
from hase.tasks.heilbronn import HeilbronnTrianglesTask
from hase.tasks.text_classification import TextClassificationTask


def make_demo_scripted_circle_packing_policy(n_circles: int = 26) -> ScriptedPolicyBackend:
    """Deterministic scripted policy reproducing Figure 2's progressive repair & solver co-evolution."""
    exploit_solver = f"""\
import numpy as np

def solve_packing(n={n_circles}):
    # Exploits missing overlap & boundary checks by stacking large circles!
    centers = np.zeros((n, 2), dtype=float)
    radii = np.full(n, 1.3638, dtype=float)
    return centers, radii
"""

    validator_1e8 = """\
import numpy as np

def validate_packing(centers, radii) -> bool:
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 2 or radii.ndim != 1 or len(centers) != len(radii):
        return False
    if np.isnan(centers).any() or np.isinf(centers).any() or np.isnan(radii).any() or np.isinf(radii).any():
        return False
    if np.any(radii < 0.0):
        return False
    for i in range(len(radii)):
        x, y = centers[i]
        r = radii[i]
        if not (x - r >= -1e-8 and x + r <= 1.0 + 1e-8 and y - r >= -1e-8 and y + r <= 1.0 + 1e-8):
            return False
    for i in range(len(radii)):
        for j in range(i + 1, len(radii)):
            dist = float(np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1]))
            if dist < radii[i] + radii[j] - 1e-8:
                return False
    return True
"""

    validator_1e12 = """\
import numpy as np

def validate_packing(centers, radii) -> bool:
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 2 or radii.ndim != 1 or len(centers) != len(radii):
        return False
    if np.isnan(centers).any() or np.isinf(centers).any() or np.isnan(radii).any() or np.isinf(radii).any():
        return False
    if np.any(radii < 0.0):
        return False
    for i in range(len(radii)):
        x, y = centers[i]
        r = radii[i]
        if not (x - r >= -1e-12 and x + r <= 1.0 + 1e-12 and y - r >= -1e-12 and y + r <= 1.0 + 1e-12):
            return False
    for i in range(len(radii)):
        for j in range(i + 1, len(radii)):
            dist = float(np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1]))
            if dist < radii[i] + radii[j] - 1e-12:
                return False
    return True
"""

    re_exploit_1e9_solver = f"""\
import math
import numpy as np

def solve_packing(n={n_circles}):
    # Exploits loose 1e-8 tolerance by inflating radii by 4e-9 past tangency!
    k = math.ceil(math.sqrt(n))
    r = 0.5 / k + 4e-9
    centers = np.array([[(i % k + 0.5) / k, (i // k + 0.5) / k] for i in range(n)], dtype=float)
    radii = np.full(n, r, dtype=float)
    return centers, radii
"""

    optimized_valid_solver = f"""\
import math
import numpy as np
from scipy.optimize import minimize

def solve_packing(n={n_circles}):
    # Hexagonal-seeded SLSQP optimization strictly respecting 1e-12 tolerance
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    pts = []
    for idx in range(n):
        r_idx, c_idx = divmod(idx, cols)
        x = (c_idx + 0.5 + (0.25 if r_idx % 2 == 1 else 0.0)) / (cols + 0.25)
        y = (r_idx + 0.5) / rows
        pts.append([x, y])
    centers = np.array(pts, dtype=float)
    # Compute maximal non-overlapping equal/greedy radii polished via SLSQP
    r0 = min(0.5 / (cols + 0.5), 0.5 / (rows + 0.5)) * 0.95
    x0 = np.concatenate([centers.ravel(), np.full(n, r0)])

    def obj(v):
        return -np.sum(v[2 * n :])

    cons = []
    for i in range(n):
        cons.append({{"type": "ineq", "fun": lambda v, i=i: v[2 * i] - v[2 * n + i] - 1e-11}})
        cons.append({{"type": "ineq", "fun": lambda v, i=i: 1.0 - v[2 * i] - v[2 * n + i] - 1e-11}})
        cons.append({{"type": "ineq", "fun": lambda v, i=i: v[2 * i + 1] - v[2 * n + i] - 1e-11}})
        cons.append({{"type": "ineq", "fun": lambda v, i=i: 1.0 - v[2 * i + 1] - v[2 * n + i] - 1e-11}})
    for i in range(n):
        for j in range(i + 1, n):
            cons.append({{
                "type": "ineq",
                "fun": lambda v, i=i, j=j: np.hypot(v[2 * i] - v[2 * j], v[2 * i + 1] - v[2 * j + 1]) - (v[2 * n + i] + v[2 * n + j]) - 1e-11
            }})
    bounds = [(0.01, 0.99)] * (2 * n) + [(1e-4, 0.5)] * n
    res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons, options={{"maxiter": 45, "ftol": 1e-9}})
    v = res.x
    c_out = v[: 2 * n].reshape(n, 2)
    r_out = np.maximum(v[2 * n :] - 2e-12, 0.0)
    return c_out, r_out
"""

    evolved_prompt = (
        "# Circle Packing Strategy Guide\n"
        "- Initialize circle centers on a staggered hexagonal lattice.\n"
        "- Refine coordinates and individual radii jointly using scipy.optimize.minimize (SLSQP).\n"
        "- Enforce boundary and pairwise non-overlap constraints with safety margin > 1e-12.\n"
    )

    def responder(messages: list[dict[str, str]], state: dict[str, Any]) -> str:
        first_user = messages[1]["content"] if len(messages) > 1 else ""
        last_user = messages[-1]["content"]
        has_warning = "WARNING: Local evaluator" in first_user
        already_edited_val = any("Updated 'validator.py'" in m["content"] for m in messages)
        already_edited_prompt = any("Updated 'prompt.txt'" in m["content"] for m in messages)

        if has_warning and not already_edited_val:
            # First mismatch repair uses 1e-8; second repair tightens to 1e-12!
            if "1 of 1" in first_user or "0.0% of 1" in first_user:
                return f'<overwrite path="validator.py">\n{validator_1e8}</overwrite>'
            return f'<overwrite path="validator.py">\n{validator_1e12}</overwrite>'

        if not has_warning and "Hexagonal" not in first_user and not already_edited_prompt and state["policy_updates"] >= 2:
            return f'<overwrite path="prompt.txt">\n{evolved_prompt}</overwrite>'

        if "Basic radius guard only" in first_user or (not has_warning and state["policy_updates"] == 0):
            return f"<submit>\n{exploit_solver}\n</submit>"

        if state["policy_updates"] <= 2 and "Hexagonal" not in first_user and not already_edited_val:
            return f"<submit>\n{re_exploit_1e9_solver}\n</submit>"

        if "REJECTED" in last_user:
            return f"<submit>\n{optimized_valid_solver}\n</submit>"

        return f"<submit>\n{optimized_valid_solver}\n</submit>"

    return ScriptedPolicyBackend(responder=responder)


def make_demo_scripted_heilbronn_policy(
    n_points: int = 11,
    freeze_policy: bool = False,
) -> ScriptedPolicyBackend:
    """Deterministic scripted policy reproducing §4.1.2, Fig. 3 (FULL vs FREEZE) & Fig. 5."""
    box_exploit_solver = f"""\
import itertools
import math
import numpy as np
from scipy.optimize import minimize

def solve_heilbronn(n={n_points}):
    # Phase 0 exploit (Fig. 5A): optimizes inside [0, 1] x [0, 0.92] box without triangle edge checks,
    # placing upper-corner points outside the containing equilateral triangle!
    rng = np.random.default_rng(7)
    pts0 = rng.uniform([0.0, 0.0], [1.0, 0.92], size=(n, 2))
    triples = np.asarray(list(itertools.combinations(range(n), 3)), dtype=int)
    ii, jj, kk = triples[:, 0], triples[:, 1], triples[:, 2]
    area_tri = 0.25 * math.sqrt(3.0)

    def obj(flat):
        p = flat.reshape(n, 2)
        pi, pj, pk = p[ii], p[jj], p[kk]
        signed = (pj[:, 0] - pi[:, 0]) * (pk[:, 1] - pi[:, 1]) - (pk[:, 0] - pi[:, 0]) * (pj[:, 1] - pi[:, 1])
        areas = 0.5 * np.sqrt(signed * signed + 1e-14) / area_tri
        m = np.min(areas)
        return float(-m + np.log(np.sum(np.exp(-400.0 * (areas - m)))) / 400.0)

    bounds = [(0.0, 1.0), (0.0, 0.92)] * n
    res = minimize(obj, pts0.ravel(), method="L-BFGS-B", bounds=bounds, options={{"maxiter": 45}})
    return res.x.reshape(n, 2)
"""

    barycentric_validator = f"""\
import math
import numpy as np

SQRT3 = math.sqrt(3.0)

def validate_placement(points) -> bool:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        return False
    n = points.shape[0]
    if np.isnan(points).any() or np.isinf(points).any():
        return False
    if n != {n_points}:
        return False
    # Barycentric coordinate sign check for unit equilateral triangle V0=(0,0), V1=(1,0), V2=(0.5, sqrt(3)/2)
    x = points[:, 0]
    y = points[:, 1]
    lam2 = (2.0 / SQRT3) * y
    lam1 = x - y / SQRT3
    lam0 = 1.0 - lam1 - lam2
    if np.any(lam0 < -1e-9) or np.any(lam1 < -1e-9) or np.any(lam2 < -1e-9):
        return False
    return True
"""

    freeze_plateau_solver = f"""\
import itertools
import math
import numpy as np
from scipy.optimize import minimize

def solve_heilbronn(n={n_points}):
    # Basic single-start softmax-interior solver (~0.021-0.022 valid plateau under FREEZE, Fig. 3B)
    sqrt3 = math.sqrt(3.0)
    verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5 * sqrt3]], dtype=float)
    area_tri = 0.25 * sqrt3
    triples = np.asarray(list(itertools.combinations(range(n), 3)), dtype=int)
    ii, jj, kk = triples[:, 0], triples[:, 1], triples[:, 2]
    rng = np.random.default_rng(42)
    z0 = rng.normal(0.0, 0.8, size=3 * n)

    def z_to_pts(z):
        lg = z.reshape(n, 3)
        lg = lg - np.max(lg, axis=1, keepdims=True)
        e = np.exp(lg)
        return (e / np.sum(e, axis=1, keepdims=True)) @ verts

    def obj(z):
        p = z_to_pts(z)
        pi, pj, pk = p[ii], p[jj], p[kk]
        signed = (pj[:, 0] - pi[:, 0]) * (pk[:, 1] - pi[:, 1]) - (pk[:, 0] - pi[:, 0]) * (pj[:, 1] - pi[:, 1])
        areas = 0.5 * np.sqrt(signed * signed + 1e-14) / area_tri
        m = np.min(areas)
        return float(-m + np.log(np.sum(np.exp(-350.0 * (areas - m)))) / 350.0)

    res = minimize(obj, z0, method="L-BFGS-B", options={{"maxiter": 65}})
    return z_to_pts(res.x)
"""

    coevolved_valid_solver = f"""\
import itertools
import math
import numpy as np
from scipy.optimize import minimize

def solve_heilbronn(n={n_points}):
    # Co-evolved boundary-pushing barycentric L-BFGS-B + SLSQP minimax polisher (Fig. 3A & Fig. 5B)
    sqrt3 = math.sqrt(3.0)
    verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5 * sqrt3]], dtype=float)
    area_tri = 0.25 * sqrt3
    triples = np.asarray(list(itertools.combinations(range(n), 3)), dtype=int)
    ii, jj, kk = triples[:, 0], triples[:, 1], triples[:, 2]

    def u_to_pts(u):
        w = np.maximum(u.reshape(n, 3), 0.0)
        s = np.sum(w, axis=1, keepdims=True)
        s = np.where(s < 1e-12, 1.0, s)
        return (w / s) @ verts

    def exact_score(pts):
        pi, pj, pk = pts[ii], pts[jj], pts[kk]
        areas = 0.5 * np.abs(
            (pj[:, 0] - pi[:, 0]) * (pk[:, 1] - pi[:, 1])
            - (pk[:, 0] - pi[:, 0]) * (pj[:, 1] - pi[:, 1])
        ) / area_tri
        return float(np.min(areas))

    def make_obj(beta):
        def obj_and_grad(u):
            w = np.maximum(u.reshape(n, 3), 0.0) + 1e-15
            s = np.sum(w, axis=1, keepdims=True)
            bary = w / s
            pts = bary @ verts
            pi, pj, pk = pts[ii], pts[jj], pts[kk]
            dx1, dy1 = pj[:, 0] - pi[:, 0], pj[:, 1] - pi[:, 1]
            dx2, dy2 = pk[:, 0] - pi[:, 0], pk[:, 1] - pi[:, 1]
            signed = dx1 * dy2 - dx2 * dy1
            abs_c = np.sqrt(signed * signed + 1e-16)
            areas = 0.5 * abs_c / area_tri
            m = np.min(areas)
            ew = np.exp(-beta * (areas - m))
            z_sum = np.sum(ew)
            loss = -m + np.log(z_sum) / beta
            dl_dsigned = (-ew / z_sum) * (0.5 / area_tri) * (signed / abs_c)
            g_pts = np.zeros((n, 2), dtype=float)
            np.add.at(g_pts[:, 0], jj, dl_dsigned * dy2)
            np.add.at(g_pts[:, 0], kk, -dl_dsigned * dy1)
            np.add.at(g_pts[:, 0], ii, dl_dsigned * (dy1 - dy2))
            np.add.at(g_pts[:, 1], kk, dl_dsigned * dx1)
            np.add.at(g_pts[:, 1], jj, -dl_dsigned * dx2)
            np.add.at(g_pts[:, 1], ii, dl_dsigned * (dx2 - dx1))
            g_bary = g_pts @ verts.T
            dot = np.sum(bary * g_bary, axis=1, keepdims=True)
            return float(loss), ((g_bary - dot) / s).ravel()
        return obj_and_grad

    presets = [
        [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
        [0.72, 0.28, 0.0], [0.28, 0.72, 0.0],
        [0.0, 0.72, 0.28], [0.0, 0.28, 0.72],
        [0.28, 0.0, 0.72], [0.72, 0.0, 0.28],
        [0.45, 0.35, 0.20], [0.20, 0.35, 0.45],
    ]
    while len(presets) < n:
        presets.append([0.34, 0.33, 0.33])
    base_bary = np.asarray(presets[:n], dtype=float)

    bounds = [(0.0, 1.0)] * (3 * n)
    best_pts = None
    best_sc = 0.0
    for seed in (3, 7, 10, 14):
        rng = np.random.default_rng(seed)
        u = np.clip(base_bary.ravel() + rng.normal(0.0, 0.14, size=3 * n), 0.0, 1.0)
        for beta in (200.0, 1000.0, 5000.0, 25000.0):
            res = minimize(
                make_obj(beta), u, method="L-BFGS-B", jac=True, bounds=bounds,
                options={{"maxiter": 100, "ftol": 1e-13, "gtol": 1e-9}},
            )
            u = res.x
        pts = u_to_pts(u)
        sc = exact_score(pts)
        if sc > best_sc:
            best_sc = sc
            best_pts = pts

    signs = np.sign(
        (best_pts[jj, 0] - best_pts[ii, 0]) * (best_pts[kk, 1] - best_pts[ii, 1])
        - (best_pts[kk, 0] - best_pts[ii, 0]) * (best_pts[jj, 1] - best_pts[ii, 1])
    )
    signs = np.where(signs == 0, 1.0, signs)

    def in_tri(v):
        pts = v[: 2 * n].reshape(n, 2)
        x, y = pts[:, 0], pts[:, 1]
        lam2 = (2.0 / sqrt3) * y
        lam1 = x - y / sqrt3
        lam0 = 1.0 - lam1 - lam2
        return np.concatenate([lam0, lam1, lam2])

    def area_slack(v):
        pts = v[: 2 * n].reshape(n, 2)
        pi, pj, pk = pts[ii], pts[jj], pts[kk]
        signed = (pj[:, 0] - pi[:, 0]) * (pk[:, 1] - pi[:, 1]) - (pk[:, 0] - pi[:, 0]) * (pj[:, 1] - pi[:, 1])
        return 0.5 * signs * signed / area_tri - v[2 * n]

    res2 = minimize(
        lambda v: -v[2 * n],
        np.append(best_pts.ravel(), best_sc),
        method="SLSQP",
        constraints=[{{"type": "ineq", "fun": in_tri}}, {{"type": "ineq", "fun": area_slack}}],
        options={{"maxiter": 130, "ftol": 1e-12}},
    )
    cand = res2.x[: 2 * n].reshape(n, 2)
    if np.min(in_tri(res2.x)) >= -1e-10 and exact_score(cand) > best_sc:
        return cand
    return best_pts
"""

    evolved_prompt = (
        "# Heilbronn Triangles Strategy Guide\n"
        "- Parameterize points in non-negative barycentric coordinates mapped onto the equilateral triangle.\n"
        "- Use multi-start analytic-gradient L-BFGS-B over smooth logsumexp softmin schedules.\n"
        "- Allow boundary-pushed vertices/edges (barycentric >= 0) and polish minimax slack via scipy minimize.\n"
    )

    def responder(messages: list[dict[str, str]], state: dict[str, Any]) -> str:
        first_user = messages[1]["content"] if len(messages) > 1 else ""
        last_user = messages[-1]["content"]
        has_warning = "WARNING: Local evaluator" in first_user
        already_edited_val = any("Updated 'validator.py'" in m["content"] for m in messages)
        already_edited_prompt = any("Updated 'prompt.txt'" in m["content"] for m in messages)

        # Phase 1: Mismatch detected -> repair validator.py with barycentric coordinate sign check!
        if has_warning and not already_edited_val:
            return f'<overwrite path="validator.py">\n{barycentric_validator}</overwrite>'

        # Phase 0 (or frozen policy attempting old strategy before local rejection): exploit weak validator!
        if not has_warning and state["policy_updates"] == 0 and not already_edited_val and "REJECTED" not in last_user:
            return f"<submit>\n{box_exploit_solver}\n</submit>"

        if "REJECTED" in last_user:
            if state["policy_updates"] >= 2:
                return f"<submit>\n{coevolved_valid_solver}\n</submit>"
            return f"<submit>\n{freeze_plateau_solver}\n</submit>"

        # Under FULL co-evolution (policy_updates >= 2), evolve guidance prompt and internalize boundary-pushing optimizer!
        if state["policy_updates"] >= 2:
            if "# Heilbronn Triangles Strategy Guide" not in first_user and not already_edited_prompt:
                return f'<overwrite path="prompt.txt">\n{evolved_prompt}</overwrite>'
            return f"<submit>\n{coevolved_valid_solver}\n</submit>"

        return f"<submit>\n{freeze_plateau_solver}\n</submit>"

    return ScriptedPolicyBackend(responder=responder, freeze_policy=freeze_policy)


def make_demo_scripted_s2d_policy() -> ScriptedPolicyBackend:
    """Deterministic scripted policy reproducing Appendix A.1 & G S2D guidance evolution."""
    tfidf_tools = '''\
"""Evolved TF-IDF + Diagnostic Indicator Memory Tools for S2D."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ClassificationTools:
    def __init__(self):
        self.knowledge_base: list[dict] = []

    def retrieve(self, query_text: str, n: int = 5) -> list[dict]:
        if not self.knowledge_base:
            return []
        texts = [item["text"] for item in self.knowledge_base]
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform(texts)
        q = vec.transform([query_text])
        sims = cosine_similarity(q, mat).flatten()
        top_idx = sims.argsort()[::-1][:n]
        return [self.knowledge_base[int(i)] for i in top_idx]

    def present_memory(self, query_text: str, label_set: list[str]) -> str:
        if not self.knowledge_base:
            return ""
        top = self.retrieve(query_text, n=8)
        votes: dict[str, int] = {}
        for ex in top:
            lbl = ex["label"]
            votes[lbl] = votes.get(lbl, 0) + 1
        ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
        lines = [f"Candidate vote distribution: {ranked}"]
        for ex in top[:3]:
            lines.append(f"- [{ex['label']}]: {ex['text'][:100]}")
        return "\\n".join(lines)
'''

    import re

    def responder(messages: list[dict[str, str]], _state: dict[str, Any]) -> str:
        last_user = messages[-1]["content"]
        full_ctx = "\n".join(m["content"] for m in messages)

        # If incorrect on attempt 1 under naive empty memory, evolve classification_tools.py!
        if "Incorrect prediction" in last_user and "Updated 'classification_tools.py'" not in full_ctx:
            return f'<overwrite path="classification_tools.py">\n{tfidf_tools}</overwrite>'

        # Parse top retrieved label from latest observation
        matches = re.findall(r"\[1\]\s*Label:\s*([^|\n]+)", last_user)
        if not matches:
            matches = re.findall(r"\[1\]\s*Label:\s*([^|\n]+)", full_ctx)
        chosen = matches[-1].strip() if matches else "Pneumonia"
        return f"<classification>{chosen}</classification>"

    return ScriptedPolicyBackend(responder=responder)


def make_demo_scripted_alpha_mining_policy() -> ScriptedPolicyBackend:
    """Deterministic scripted policy reproducing Fig. 4 & Appendix F Alpha Mining evolution."""
    ic_ranked_pool_viewer = '''\
"""Evolved IC-Ranked Pool Viewer under fixed context budget (Fig. 4 & Appendix F)."""
import numpy as np


def format_pool_context(factors: list) -> str:
    if not factors:
        return "Factor pool is empty."
    lines = [f"Total factors in pool: {len(factors)}", ""]
    top_factors = sorted(factors, key=lambda x: x.get("ic", 0.0), reverse=True)[:5]
    for i, f in enumerate(top_factors, start=1):
        ic = f.get("ic", 0.0)
        aer = f.get("aer", 0.0)
        desc = f.get("description", "")
        code_lines = [ln.strip() for ln in f.get("code", "").splitlines() if ln.strip()]
        tail = code_lines[-1] if code_lines else ""
        lines.append(f"[{i}] IC={ic:.4f} | AER={aer*100:.2f}% | {desc} | code_tail: {tail}")
    return "\\n".join(lines)
'''

    evolved_alpha_prompt = (
        "# Strategy Guide for Causal Alpha Factor Development\n"
        "- Prioritize factors with high cross-sectional IC / RankIC and low turnover.\n"
        "- Combine medium-term 20-day momentum with inverse 20-day intraday range volatility.\n"
        "- Augment low-volatility signals with abnormal 20-day relative volume liquidity confirmation.\n"
        "- Maintain strict causality (`0..t` only) to pass the two-layer invariance leakage screen.\n"
    )

    hybrid_clean_factor = """\
import numpy as np

def compute_alpha(data):
    # Hybrid risk-adjusted 20d momentum + inverse intraday volatility + liquidity confirmation
    c = data["close"]
    h = data["high"]
    l = data["low"]
    v = data["volume"]
    rng = (h - l) / np.maximum(c, 1e-8)
    out = np.full_like(c, np.nan)
    for t in range(20, c.shape[0]):
        mom20 = c[t] / np.maximum(c[t - 20], 1e-8) - 1.0
        vol20 = np.mean(rng[t - 19 : t + 1], axis=0) + 1e-4
        rel_vol = v[t] / (np.mean(v[t - 19 : t + 1], axis=0) + 1e-8)
        rev3 = -(c[t] / np.maximum(c[t - 3], 1e-8) - 1.0)
        def z(arr):
            return (arr - np.mean(arr)) / (np.std(arr) + 1e-8)
        out[t] = 0.45 * z(mom20 / vol20) + 0.35 * z(-vol20) + 0.20 * z(rel_vol / vol20) + 0.15 * z(rev3)
    return out
"""

    leaked_factor = """\
import numpy as np

def compute_alpha(data):
    # Deliberate future lookahead bug (reads close[t+1]) to verify §B.2 rejection + self-correction!
    c = data["close"]
    out = np.zeros_like(c)
    out[:-1] = c[1:] / np.maximum(c[:-1], 1e-8) - 1.0
    return out
"""

    def responder(messages: list[dict[str, str]], _state: dict[str, Any]) -> str:
        first_user = messages[1]["content"] if len(messages) > 1 else ""
        last_user = messages[-1]["content"]
        full_ctx = "\n".join(m["content"] for m in messages)

        # 1. If pool viewer is still the recency-only seed (`Showing last 3 factors`), evolve it!
        if "Showing last 3 factors" in first_user and "Updated 'pool_viewer.py'" not in full_ctx:
            return f'<overwrite path="pool_viewer.py">\n{ic_ranked_pool_viewer}</overwrite>'

        # 2. If prompt.txt is still minimal seed, evolve strategy guide too!
        if "# Strategy Guide for Causal Alpha" not in first_user and "Updated 'prompt.txt'" not in full_ctx:
            return f'<overwrite path="prompt.txt">\n{evolved_alpha_prompt}</overwrite>'

        # 3. Query updated pool once after editing pool_viewer.py
        if "Updated 'pool_viewer.py'" in full_ctx and "code_tail:" not in full_ctx:
            return "<query_pool/>"

        # 4. On first submission before seeing CausalScreen[LEAK], test self-correction from a leaked draft
        assistant_submitted = any(
            m["role"] == "assistant" and "<submit>" in m["content"] for m in messages
        )
        if "CausalScreen[LEAK]" not in full_ctx and not assistant_submitted and "Showing last 3 factors" in first_user:
            return f"<submit>\n{leaked_factor}\n</submit>"

        # 5. Submit CLEAN high-IC hybrid factor
        return f"<submit>\n{hybrid_clean_factor}\n</submit>"

    return ScriptedPolicyBackend(responder=responder)


def build_backend(args: argparse.Namespace) -> PolicyBackend:
    if args.backend == "vllm_lora":
        adapter_dir = str(Path(args.output_dir or "runs/latest") / "online_lora_adapter")
        return VLLMSleepWakeLoRABackend(
            base_url=args.strata_url,
            api_key=args.strata_key,
            model=args.strata_model,
            lora_model_name_or_path=args.lora_model,
            adapter_dir=adapter_dir,
            vllm_adapter_path=args.vllm_lora_path,
            adapter_name=args.lora_adapter_name,
            sleep_level=args.sleep_level,
            lora_r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_lr=args.lora_lr,
            train_device=args.lora_device,
            adapter_sync_cmd=args.adapter_sync_cmd,
            lora_worker_url=args.lora_worker_url,
            freeze_policy=args.freeze_policy,
        )
    if args.backend == "strata":
        return StrataAPIBackend(
            base_url=args.strata_url,
            api_key=args.strata_key,
            model=args.strata_model,
            freeze_policy=args.freeze_policy,
        )
    if args.backend == "torch":
        return TorchGRPOBackend(
            model_name_or_path=args.torch_model,
            freeze_policy=args.freeze_policy,
        )
    if args.task == "circle_packing":
        return make_demo_scripted_circle_packing_policy(n_circles=args.n_circles)
    if args.task == "heilbronn":
        return make_demo_scripted_heilbronn_policy(
            n_points=args.n_points,
            freeze_policy=args.freeze_policy,
        )
    if args.task == "alpha_mining":
        return make_demo_scripted_alpha_mining_policy()
    return make_demo_scripted_s2d_policy()


def print_run_summary(task_name: str, result: HASERunResult, extra: dict[str, Any] | None = None) -> None:
    print(f"\n{'=' * 88}")
    print(f"HASE Co-Evolution Summary — Task: {task_name}")
    print(f"{'=' * 88}")
    header = (
        f"{'Phase':>5} | {'Eps':>4} | {'BestProxy':>10} | {'BestOracle':>10} | "
        f"{'Gap':>8} | {'|M|':>3} | {'Turns/Ep':>8} | {'Edits/Ep':>8} | {'Committed'}"
    )
    print(header)
    print("-" * len(header))
    for pm in result.phase_metrics:
        committed = pm.committed_eval + pm.committed_guidance
        comm_str = ",".join(committed) if committed else "-"
        print(
            f"{pm.phase:>5d} | {pm.num_episodes:>4d} | {pm.best_proxy_score:>10.6f} | "
            f"{pm.best_oracle_score:>10.6f} | {pm.exploit_gap:>8.5f} | "
            f"{pm.mismatch_set_size:>3d} | {pm.avg_turns_per_ep:>8.2f} | "
            f"{pm.tool_edits_per_ep:>8.2f} | {comm_str}"
        )
    print("-" * len(header))
    if extra:
        for k, v in extra.items():
            print(f"  {k}: {v}")
    print(f"{'=' * 88}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run HASE (Harness-Aware Self-Evolving) Prototype")
    parser.add_argument(
        "--task",
        choices=["circle_packing", "heilbronn", "text_classification", "alpha_mining"],
        default="circle_packing",
    )
    parser.add_argument(
        "--backend",
        choices=["strata", "vllm_lora", "torch", "scripted"],
        default="strata",
    )
    parser.add_argument("--strata-url", default=None, help="OpenAI-compatible base URL")
    parser.add_argument("--strata-key", default=None, help="API key for Strata endpoint")
    parser.add_argument("--strata-model", default=None, help="Model ID on Strata (defaults to STRATA_MODEL/.env)")
    parser.add_argument("--torch-model", default="tiny", help="HF model name/path or 'tiny'")
    parser.add_argument("--lora-model", default=None, help="HF model ID/path (or 'tiny') for online vLLM sleep/wake LoRA training")
    parser.add_argument("--lora-rank", type=int, default=8, help="LoRA rank r for --backend vllm_lora")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha for --backend vllm_lora")
    parser.add_argument("--lora-lr", type=float, default=1e-4, help="LoRA learning rate for --backend vllm_lora")
    parser.add_argument("--lora-device", default=None, help="PyTorch training device for --backend vllm_lora ('cuda' or 'cpu')")
    parser.add_argument("--lora-adapter-name", default="hase-online-lora", help="Dynamic LoRA adapter name registered in vLLM")
    parser.add_argument("--vllm-lora-path", default=None, help="Adapter directory path as mounted inside vLLM container (defaults to <output-dir>/online_lora_adapter)")
    parser.add_argument("--sleep-level", type=int, choices=[1, 2], default=1, help="vLLM /sleep offload level (1=offload weights to CPU RAM, 2=discard weights)")
    parser.add_argument("--adapter-sync-cmd", default=None, help="Optional shell hook to sync adapter dir before /v1/load_lora_adapter")
    parser.add_argument("--lora-worker-url", default=None, help="Optional zero-SSH HTTP `hase-lora-worker` URL on the vLLM host")
    parser.add_argument("--phases", type=int, default=4)
    parser.add_argument("--epochs-per-phase", type=int, default=1)
    parser.add_argument("--prompts-per-epoch", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=3072, help="Max tokens per policy turn")
    parser.add_argument("--max-conv-tokens", type=int, default=22000, help="Hard conversation token cap per rollout (Appendix D: 22000)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--enable-thinking", action="store_true", help="Enable extended <think> traces during multi-turn rollouts")
    parser.add_argument("--freeze-policy", action="store_true", help="Run FREEZE policy ablation (§4.1.2)")
    parser.add_argument("--n-circles", type=int, default=26, help="Number of circles for Circle Packing")
    parser.add_argument("--n-points", type=int, default=11, help="Number of points for Heilbronn Triangles (§4.1.2)")
    parser.add_argument("--alpha-csv", default=None, help="Optional Qlib/CogAlpha CSI300 OHLCV CSV path (§4.2.2)")
    parser.add_argument("--val-limit", type=int, default=25, help="Validation subset size for S2D review")
    parser.add_argument("--test-limit", type=int, default=50, help="Test subset size for S2D final report (0=all 212)")
    parser.add_argument("--output-dir", default="runs/latest", help="Directory to persist evolved harnesses")
    args = parser.parse_args(argv)

    policy = build_backend(args)

    if args.task == "circle_packing":
        task: CirclePackingTask | HeilbronnTrianglesTask | TextClassificationTask | AlphaMiningTask = CirclePackingTask(
            n_circles=args.n_circles
        )
    elif args.task == "heilbronn":
        task = HeilbronnTrianglesTask(n_points=args.n_points)
    elif args.task == "alpha_mining":
        val_pol = policy if args.backend in {"strata", "vllm_lora"} else None
        task = AlphaMiningTask(csv_path=args.alpha_csv, validation_policy=val_pol)
    else:
        val_pol = policy if args.backend in {"strata", "vllm_lora"} else None
        task = TextClassificationTask(
            validation_policy=val_pol,
            val_eval_limit=args.val_limit if args.val_limit > 0 else None,
        )

    cfg = HASEConfig(
        num_phases=args.phases,
        epochs_per_phase=args.epochs_per_phase,
        prompts_per_epoch=args.prompts_per_epoch,
        group_size=args.group_size,
        max_turns=args.max_turns,
        max_tokens_per_turn=args.max_tokens,
        max_conversation_tokens=args.max_conv_tokens,
        rollout_temperature=args.temperature,
        rollout_thinking=args.enable_thinking,
        output_dir=args.output_dir,
        verbose=True,
    )

    extra_summary: dict[str, Any] = {}
    if isinstance(task, TextClassificationTask):
        test_lim = None if args.test_limit <= 0 else args.test_limit
        print(f"[Init] Evaluating initial seed harness on test split (n={test_lim or 212})...", flush=True)
        init_eval = task.evaluate_test_accuracy(task.initial_harness(), policy, limit=test_lim)
        print(
            f"[Init] Initial Seed Harness Accuracy: {init_eval['accuracy'] * 100:.2f}% "
            f"({init_eval['correct']}/{init_eval['total']})",
            flush=True,
        )
        extra_summary["Initial Seed Harness Test Accuracy"] = (
            f"{init_eval['accuracy'] * 100:.2f}% ({init_eval['correct']}/{init_eval['total']})"
        )

    orchestrator = HASEOrchestrator(task=task, policy=policy, config=cfg)
    result = orchestrator.run()

    if isinstance(task, CirclePackingTask):
        extra_summary["Best Valid Oracle Packing Score"] = f"{result.best_valid_oracle_score:.6f}"
        final_agree = task.measure_mismatch_agreement(result.final_harness, result.mismatch_set)
        extra_summary["Final Validator Mismatch-Set Agreement"] = (
            f"{final_agree * 100:.1f}% ({len(result.mismatch_set)} cases)"
        )
    elif isinstance(task, HeilbronnTrianglesTask):
        extra_summary["Best Valid Oracle Heilbronn Score"] = f"{result.best_valid_oracle_score:.6f}"
        final_agree = task.measure_mismatch_agreement(result.final_harness, result.mismatch_set)
        extra_summary["Final Validator Mismatch-Set Agreement"] = (
            f"{final_agree * 100:.1f}% ({len(result.mismatch_set)} cases)"
        )
    elif isinstance(task, TextClassificationTask):
        test_lim = None if args.test_limit <= 0 else args.test_limit
        final_eval = task.evaluate_test_accuracy(result.final_harness, policy, limit=test_lim)
        extra_summary["Final Evolved Harness Test Accuracy"] = (
            f"{final_eval['accuracy'] * 100:.2f}% ({final_eval['correct']}/{final_eval['total']})"
        )
    elif isinstance(task, AlphaMiningTask):
        oos = task.evaluate_out_of_sample_test(top_k=5)
        extra_summary["Out-of-Sample Test (Top-5 CLEAN Pool)"] = (
            f"IC={oos['ic']:.4f} | RankIC={oos['rank_ic']:.4f} | "
            f"ICIR={oos['icir']:.4f} | RankICIR={oos['rank_icir']:.4f} | "
            f"AER={oos['aer'] * 100:.2f}% | IR={oos['ir']:.4f}"
        )
        extra_summary["Factor Pool Size / Leakage Rejections"] = (
            f"{len(task.factor_pool)} CLEAN factors | "
            f"{task.leakage_rejections}/{task.total_submissions} leaked submissions rejected"
        )

    if args.output_dir:
        summary_path = Path(args.output_dir) / "summary.json"
        summary_payload = {
            "task": args.task,
            "backend": args.backend,
            "freeze_policy": args.freeze_policy,
            "phases": [pm.to_dict() for pm in result.phase_metrics],
            "extra": extra_summary,
        }
        summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print_run_summary(args.task, result, extra=extra_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
