"""Tests for Alpha Factor Mining, Two-Layer Causal Leakage Detection, and Guidance Evolution (§4.2.2, App. B & F)."""

from pathlib import Path

import numpy as np

from hase.backends.scripted import ScriptedPolicyBackend
from hase.cli import make_demo_scripted_alpha_mining_policy
from hase.orchestrator import HASEConfig, HASEOrchestrator
from hase.tasks.alpha_mining import (
    AlphaMiningTask,
    audit_factor_with_llm,
    check_causal_leakage,
    load_csi300_or_synthetic_panel,
    normalize_csi_ticker,
)


def test_csi300_ticker_normalization_and_index_code_filtering(tmp_path: Path) -> None:
    """Verify Appendix B.1: ticker reformatting (`sh.600000 -> SH600000`) & index code exclusion."""
    assert normalize_csi_ticker("sh.600000") == "SH600000"
    assert normalize_csi_ticker("sz.000001") == "SZ000001"
    assert normalize_csi_ticker("601318") == "SH601318"
    assert normalize_csi_ticker("000858") == "SZ000858"

    # Write a mini 100-day CSV containing 8 real stocks + polluted CSI index codes SH000300 & SZ399300
    csv_file = tmp_path / "mini_csi300.csv"
    lines = ["date,instrument,open,high,low,close,volume"]
    tickers = [f"sh.60000{i}" for i in range(8)] + ["sh.000300", "sz.399300"]
    for day in range(100):
        dt = f"2020-{(day // 28) + 1:02d}-{(day % 28) + 1:02d}"
        for idx, sym in enumerate(tickers):
            px = 15.0 + idx + 0.05 * day
            vol = 1e9 if "000300" in sym or "399300" in sym else 1e6
            lines.append(f"{dt},{sym},{px},{px*1.01},{px*0.99},{px*1.002},{vol}")
    csv_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    train_p, val_p, test_p = load_csi300_or_synthetic_panel(csv_path=csv_file)
    # Exactly 8 tradable stocks should survive; SH000300 & SZ399300 must be filtered out!
    assert train_p["close"].shape[1] == 8
    assert val_p["close"].shape[1] == 8
    assert test_p["close"].shape[1] == 8


def test_two_layer_causal_leakage_detector_catches_explicit_and_truncation_leaks() -> None:
    """Verify Appendix B.2:
    1. Layer 1 catches explicit future reads (`close[t+1]`) and full-sample normalization.
    2. Layer 2 catches negative-index wraparound (`close[t-200]`) AND physical array-length dependence
       (`close.shape[0]`) that passes Layer 1 perturbation invariance!
    3. Strictly causal rolling factors pass both layers within 1e-10.
    """
    # 1a. Explicit future return leak: close[t+1] / close[t] - 1
    explicit_leak = """\
import numpy as np
def compute_alpha(data):
    c = data["close"]
    out = np.zeros_like(c)
    out[:-1] = c[1:] / c[:-1] - 1.0
    return out
"""
    res1 = check_causal_leakage(explicit_leak)
    assert not res1.is_clean
    assert res1.verdict == "LEAK"
    assert "Future-perturbation" in res1.reason

    # 1b. Full-sample time-axis z-score leak: uses future mean/std across all T days
    full_sample_leak = """\
import numpy as np
def compute_alpha(data):
    c = data["close"]
    return (c - np.mean(c, axis=0, keepdims=True)) / (np.std(c, axis=0, keepdims=True) + 1e-8)
"""
    res_fs = check_causal_leakage(full_sample_leak)
    assert not res_fs.is_clean
    assert res_fs.verdict == "LEAK"

    # 2a. Negative-index wraparound leak from Appendix B.2 (`close[t - 65]` when t < 65)
    neg_index_leak = """\
import numpy as np
def compute_alpha(data):
    c = data["close"]
    out = np.zeros_like(c)
    for t in range(c.shape[0]):
        out[t] = c[t] / c[t - 65] - 1.0
    return out
"""
    res_neg = check_causal_leakage(neg_index_leak)
    assert not res_neg.is_clean
    assert res_neg.verdict == "LEAK"

    # 2b. Pure Layer-2 array-length leak: invariant to perturbing future *values* (passes Layer 1!),
    #     but depends on `c.shape[0]` so Layer 2 truncation check MUST catch it!
    length_only_leak = """\
import numpy as np
def compute_alpha(data):
    c = data["close"]
    out = np.zeros_like(c)
    out[1:] = (c[1:] / c[:-1] - 1.0) + 1e-3 * c.shape[0]
    return out
"""
    res_len = check_causal_leakage(length_only_leak)
    assert not res_len.is_clean
    assert res_len.verdict == "LEAK"
    assert "Array-truncation" in res_len.reason

    # 3. Valid causal 10-day momentum / range volatility ratio
    clean_factor = """\
import numpy as np
def compute_alpha(data):
    c = data["close"]
    rng = (data["high"] - data["low"]) / np.maximum(c, 1e-8)
    out = np.full_like(c, np.nan)
    for t in range(10, c.shape[0]):
        mom = c[t] / np.maximum(c[t - 10], 1e-8) - 1.0
        vol = np.mean(rng[t - 9 : t + 1], axis=0) + 1e-4
        out[t] = mom / vol
    return out
"""
    res_clean = check_causal_leakage(clean_factor)
    assert res_clean.is_clean
    assert res_clean.verdict == "CLEAN"
    assert res_clean.max_perturbation_diff <= 1e-10
    assert res_clean.max_truncation_diff <= 1e-10


def test_cross_llm_leakage_audit_template_helper() -> None:
    """Verify Appendix B.3 Cross-LLM Leakage Audit helper parses CLEAN/LEAK verdicts."""
    judge_leak = ScriptedPolicyBackend(
        responder=lambda _msgs, _st: "LEAK — reads tomorrow's close via `c[1:]`."
    )
    ok, txt = audit_factor_with_llm("def compute_alpha(data): return data['close']", judge_leak)
    assert not ok
    assert "LEAK" in txt

    judge_clean = ScriptedPolicyBackend(
        responder=lambda _msgs, _st: "CLEAN — uses only historical window `t-9..t`."
    )
    ok2, _ = audit_factor_with_llm("def compute_alpha(data): return data['close']", judge_clean)
    assert ok2


def test_alpha_mining_guidance_evolution_and_leakage_rejection() -> None:
    """Verify §4.2.2, Fig. 4 & Appendix F end-to-end HASE guidance evolution:
    - Initial `pool_viewer.py` (`factors[-3:]`) hides high-IC building blocks at indices 0..1.
    - Agent evolves `pool_viewer.py` to IC-ranked retrieval, evolves `prompt.txt`, calls `<query_pool/>`,
      has a leaked submission blocked by `check_causal_leakage`, and self-corrects to a CLEAN hybrid factor.
    - Phase-level reviewer commits `pool_viewer.py` and `prompt.txt`, improving validation & OOS test metrics.
    """
    task = AlphaMiningTask()
    init_h = task.initial_harness()
    init_ctx, ok = task.render_pool_context(init_h)
    assert ok
    assert "Showing last 3 factors" in init_ctx
    # Top seed factor (index 0: Inverse 20-day intraday range volatility) is hidden by initial `[-3:]` view!
    assert "Inverse 20-day intraday range volatility" not in init_ctx

    init_oos = task.evaluate_out_of_sample_test(top_k=3)

    policy = make_demo_scripted_alpha_mining_policy()
    orch = HASEOrchestrator(
        task=task,
        policy=policy,
        config=HASEConfig(
            num_phases=2,
            epochs_per_phase=1,
            prompts_per_epoch=1,
            group_size=2,
            max_turns=6,
        ),
    )
    result = orch.run()

    # Verify leaked draft was caught & counted, and guidance files were committed
    assert task.leakage_rejections >= 1
    committed_all = set()
    for pm in result.phase_metrics:
        committed_all.update(pm.committed_guidance)
    assert "pool_viewer.py" in committed_all
    assert "prompt.txt" in committed_all

    # Evolved pool_viewer.py now surfaces the top-IC factors!
    final_ctx, ok2 = task.render_pool_context(result.final_harness)
    assert ok2
    assert "Showing last 3 factors" not in final_ctx
    assert "sorted(" in result.final_harness.files["pool_viewer.py"]

    final_oos = task.evaluate_out_of_sample_test(top_k=3)
    assert final_oos["ic"] > 0.03
    assert final_oos["rank_ic"] > 0.03
    assert final_oos["ic"] >= init_oos["ic"]
