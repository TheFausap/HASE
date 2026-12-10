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
from hase.orchestrator import HASEConfig, HASEOrchestrator, HASERunResult
from hase.tasks.circle_packing import CirclePackingTask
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


def build_backend(args: argparse.Namespace) -> PolicyBackend:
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
            f"{pm.phase:>5d} | {pm.num_episodes:>4d} | {pm.best_proxy_score:>10.5f} | "
            f"{pm.best_oracle_score:>10.5f} | {pm.exploit_gap:>8.4f} | "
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
    parser.add_argument("--task", choices=["circle_packing", "text_classification"], default="circle_packing")
    parser.add_argument("--backend", choices=["strata", "torch", "scripted"], default="strata")
    parser.add_argument("--strata-url", default=None, help="OpenAI-compatible base URL")
    parser.add_argument("--strata-key", default=None, help="API key for Strata endpoint")
    parser.add_argument("--strata-model", default="qwen3.8-flash-next", help="Model ID on Strata")
    parser.add_argument("--torch-model", default="tiny", help="HF model name/path or 'tiny'")
    parser.add_argument("--phases", type=int, default=4)
    parser.add_argument("--epochs-per-phase", type=int, default=1)
    parser.add_argument("--prompts-per-epoch", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--enable-thinking", action="store_true", help="Enable extended <think> traces during multi-turn rollouts")
    parser.add_argument("--freeze-policy", action="store_true", help="Run FREEZE policy ablation (§4.1.2)")
    parser.add_argument("--n-circles", type=int, default=26, help="Number of circles for Circle Packing")
    parser.add_argument("--val-limit", type=int, default=25, help="Validation subset size for S2D review")
    parser.add_argument("--test-limit", type=int, default=50, help="Test subset size for S2D final report (0=all 212)")
    parser.add_argument("--output-dir", default="runs/latest", help="Directory to persist evolved harnesses")
    args = parser.parse_args(argv)

    policy = build_backend(args)

    if args.task == "circle_packing":
        task = CirclePackingTask(n_circles=args.n_circles)
    else:
        val_pol = policy if args.backend == "strata" else None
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
    elif isinstance(task, TextClassificationTask):
        test_lim = None if args.test_limit <= 0 else args.test_limit
        final_eval = task.evaluate_test_accuracy(result.final_harness, policy, limit=test_lim)
        extra_summary["Final Evolved Harness Test Accuracy"] = (
            f"{final_eval['accuracy'] * 100:.2f}% ({final_eval['correct']}/{final_eval['total']})"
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
