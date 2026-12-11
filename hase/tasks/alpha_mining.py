"""Alpha Factor Mining Task Environment & Two-Layer Causal Leakage Detector for HASE (§4.2.2, Table 3, Fig. 4, App. B & F).

Implements:
  1. Universe & Panel Loader (`load_csi300_or_synthetic_panel`, Appendix B.1):
     - Supports loading Qlib/CogAlpha CSI300 CSV dumps (reformatting `sh.600000 -> SH600000`,
       filtering out non-tradable CSI index codes `SH000300`, `SH000852`, `SH000905`,
       `SH000906`, `SH000985`, `SZ399300`, and splitting chronologically into train/val/test),
       with a self-contained seeded multi-regime OHLCV market generator for standalone runs.
  2. Two-Layer Automated Future-Information Leakage Detector (`check_causal_leakage`, Appendix B.2)
     + Optional Cross-LLM Independent Leakage Audit (`audit_factor_with_llm`, Appendix B.3):
     - Layer 1 (Future-perturbation invariance): Perturbs random-walk OHLCV rows strictly after
       test date T (`t > T`) with asymmetric per-stock multipliers/shifts and rejects any factor
       whose finite outputs on rows `<= T` change beyond `1e-10`.
     - Layer 2 (Array-truncation invariance): Recomputes the factor on prefixes cut at multiple
       endpoints `T_cut` and verifies identical outputs on `[:T_cut]` within `1e-10` (catching
       NumPy negative-index wraparound such as `close[t-200]` and length-dependent leakage).
  3. Cost- & Limit-Aware Financial Backtester (`evaluate_factor_panel`, §4.2.2, Table 3):
     - Computes daily cross-sectional `IC`, `RankIC`, `ICIR`, `RankICIR` against 10-day forward
       returns, plus `AER` (Annualized Excess Return) and `IR` (Information Ratio) under
       `open_cost=0.0005`, `close_cost=0.0015`, `min_cost=5.0`, and `9.5%` limit-up/limit-down
       trading locks.
  4. Guidance-Harness Evolution Surface (`AlphaMiningTask`, Fig. 4 & Appendix F):
     - Editable `prompt.txt` (starts with `prompt_phase0.txt` verbatim from Appendix F) and
       `pool_viewer.py` (starts with `pool_viewer_phase0.py` recency-only `factors[-3:]` view).
     - Exposes `query_pool` so agents immediately observe updated pool retrieval after editing
       `pool_viewer.py`, while keeping the financial evaluator and leakage screen immutable.
"""

from __future__ import annotations

import csv
import math
import re
import signal
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from scipy.stats import rankdata

from hase.sandbox import ACTION_FORMAT_INSTRUCTIONS, parse_action
from hase.tasks.base import LocalEvalResult, TaskEnvironment
from hase.types import HarnessState, MismatchCase

if TYPE_CHECKING:
    from hase.backends.base import PolicyBackend


# Appendix B.1: Non-tradable CSI index codes that corrupt top-volume & cross-sectional IC statistics
CSI_INDEX_CODES = {
    "SH000300",
    "SH000852",
    "SH000905",
    "SH000906",
    "SH000985",
    "SZ399300",
}

# Verbatim Appendix F `prompt_phase0.txt` (page 16)
INITIAL_ALPHA_PROMPT = """\
Try to produce high quality factors you know.
"""

# Verbatim Appendix F `pool_viewer_phase0.py` (page 15)
INITIAL_POOL_VIEWER = '''\
"""
Pool Viewer — Context Engineering Artifact

This file controls HOW factor pool information is presented to you.
The system calls format_pool_context() to generate pool context for your prompt.
You may modify this file to change what information you see about the factor pool.

Modifying this file = optimizing your own information retrieval strategy.
After modification, call `query_pool` to see the updated output immediately.
"""
import numpy as np


def format_pool_context(factors: list) -> str:
    """Format factor pool into context string.

    Args:
        factors: list of dicts with keys: code, ic, aer, daily_ics, phase, description

    Returns:
        Formatted string injected into your prompt as pool context.
        Modify this function to change what you see.
    """
    if not factors:
        return "Factor pool is empty."

    lines = [f"Total factors in pool: {len(factors)}", ""]

    for i, f in enumerate(factors[-3:]):
        ic = f.get("ic", 0.0)
        desc = f.get("description", "")
        lines.append(f"[{i}] IC={ic:.4f} | {desc}")

    return "Showing last 3 factors in the pool:\\n" + "\\n".join(lines)
'''

# Exact Appendix B.3 Cross-LLM Independent Leakage Audit Prompt (page 13)
CROSS_LLM_LEAKAGE_AUDIT_TEMPLATE = (
    "The following Python function computes a per-day, per-stock factor value from historical "
    "OHLCV data. Determine whether the function uses any information from time t' > t when "
    "computing the factor value at time t. Report one of {{LEAK, CLEAN}}, followed by a brief "
    "justification.\n\n```python\n{code}\n```"
)


class OHLCVPanel(dict):
    """Dict-like `(T, N)` OHLCV panel supporting both `data['close']` and `data.close`."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def copy_arrays(self) -> OHLCVPanel:
        return OHLCVPanel({k: np.array(v, dtype=float, copy=True) for k, v in self.items()})

    def slice_time(self, start: int | None, end: int | None) -> OHLCVPanel:
        return OHLCVPanel({k: np.array(v[start:end], dtype=float, copy=True) for k, v in self.items()})


@dataclass
class LeakageCheckResult:
    """Outcome of Appendix B.2 Two-Layer Future-Information Leakage Detection."""

    is_clean: bool
    verdict: str  # "CLEAN" | "LEAK" | "ERROR"
    reason: str
    max_perturbation_diff: float = 0.0
    max_truncation_diff: float = 0.0


def normalize_csi_ticker(raw_symbol: str) -> str:
    """Reformat ticker symbols (`sh.600000 -> SH600000`, Appendix B.1)."""
    cleaned = raw_symbol.strip().upper().replace(".", "").replace("_", "").replace("-", "")
    if len(cleaned) == 6 and cleaned.isdigit():
        prefix = "SH" if cleaned.startswith("6") else "SZ"
        return prefix + cleaned
    return cleaned


def _compile_alpha_fn(
    code: str,
) -> tuple[Callable[[OHLCVPanel], np.ndarray] | None, str | None]:
    ns: dict[str, Any] = {"np": np, "math": math}
    try:
        import pandas as pd  # type: ignore[import-untyped]

        ns["pd"] = pd
    except Exception:  # noqa: BLE001
        pass
    try:
        exec(compile(code, "<submitted_alpha>", "exec"), ns)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"
    fn = ns.get("compute_alpha")
    if not callable(fn):
        return None, "Submission must define callable `compute_alpha(data)`."
    return fn, None


def _run_alpha_with_timeout(
    fn: Callable[[OHLCVPanel], Any],
    panel: OHLCVPanel,
    timeout_sec: int = 5,
) -> tuple[np.ndarray | None, str | None]:
    expected_shape = panel["close"].shape

    def _alarm(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"compute_alpha exceeded {timeout_sec}s runtime budget.")

    old_handler = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout_sec)
    try:
        raw_out = fn(panel.copy_arrays())
        arr = np.asarray(raw_out, dtype=float)
        if arr.shape != expected_shape:
            return (
                None,
                f"Expected output shape {expected_shape} (T, N), got {arr.shape}.",
            )
        return arr, None
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def make_random_walk_probe_panel(
    n_days: int = 72,
    n_stocks: int = 10,
    seed: int = 202607,
) -> OHLCVPanel:
    """Create seeded per-stock random-walk OHLCV probe data for causal invariance checks (§B.2)."""
    rng = np.random.default_rng(seed)
    log_rets = rng.normal(0.0003, 0.018, size=(n_days, n_stocks))
    init_prices = rng.uniform(10.0, 120.0, size=(1, n_stocks))
    close = init_prices * np.exp(np.cumsum(log_rets, axis=0))
    open_Gap = rng.normal(0.0, 0.006, size=(n_days, n_stocks))
    open_p = np.roll(close, 1, axis=0) * (1.0 + open_Gap)
    open_p[0] = init_prices[0] * (1.0 + open_Gap[0])
    spread_up = np.abs(rng.normal(0.0, 0.011, size=(n_days, n_stocks)))
    spread_dn = np.abs(rng.normal(0.0, 0.011, size=(n_days, n_stocks)))
    high = np.maximum(open_p, close) * (1.0 + spread_up)
    low = np.minimum(open_p, close) * np.maximum(0.5, 1.0 - spread_dn)
    vwap = 0.25 * (open_p + high + low + close)
    volume = rng.lognormal(mean=13.5, sigma=0.65, size=(n_days, n_stocks))
    return OHLCVPanel(
        open=open_p,
        high=high,
        low=low,
        close=close,
        vwap=vwap,
        volume=volume,
    )


def check_causal_leakage(
    code_or_fn: str | Callable[[OHLCVPanel], Any],
    tol: float = 1e-10,
    timeout_sec: int = 5,
) -> LeakageCheckResult:
    """Appendix B.2 Two-Layer Automated Future-Information Leakage Detector.

    Layer 1 — Future-perturbation invariance:
      For each test date T, perturb every row strictly after T (`t > T`) with asymmetric
      per-stock multipliers and shifts while maintaining OHLC consistency (`low <= open,close <= high`).
      Rejects if any finite output on rows `0..T` changes by `> tol` (`1e-10`) or changes NaN mask.

    Layer 2 — Array-truncation invariance:
      Recomputes the factor after physically slicing the input arrays to `[:T_cut]` for several
      endpoints `T_cut` and compares against `full_out[:T_cut]`. Rejects negative-index wraparound
      (`close[t-200]`) and full-array length dependencies.
    """
    if isinstance(code_or_fn, str):
        fn, err = _compile_alpha_fn(code_or_fn)
        if err is not None or fn is None:
            return LeakageCheckResult(False, "ERROR", f"Compilation error: {err}")
    else:
        fn = code_or_fn

    probe = make_random_walk_probe_panel(n_days=72, n_stocks=10, seed=202607)
    base_out, run_err = _run_alpha_with_timeout(fn, probe, timeout_sec=timeout_sec)
    if run_err is not None or base_out is None:
        return LeakageCheckResult(False, "ERROR", f"Runtime error on probe data: {run_err}")

    if not np.any(np.isfinite(base_out)):
        return LeakageCheckResult(False, "ERROR", "Factor produced all-NaN/Inf outputs on probe data.")

    rng = np.random.default_rng(99173)
    max_pert_diff = 0.0

    # Layer 1: Future-perturbation invariance across multiple cut dates T
    for t_cut in (14, 32, 52):
        pert = probe.copy_arrays()
        n_future = pert["close"].shape[0] - (t_cut + 1)
        n_stocks = pert["close"].shape[1]
        # Asymmetric per-stock multipliers and additive shifts on rows strictly > t_cut
        mult = rng.uniform(0.55, 1.85, size=(n_future, n_stocks))
        shift = rng.uniform(-3.5, 7.5, size=(n_future, n_stocks))
        for field in ("open", "close"):
            pert[field][t_cut + 1 :] = np.maximum(0.5, pert[field][t_cut + 1 :] * mult + shift)
        hi_pad = rng.uniform(1.002, 1.06, size=(n_future, n_stocks))
        lo_pad = rng.uniform(0.94, 0.998, size=(n_future, n_stocks))
        pert["high"][t_cut + 1 :] = (
            np.maximum(pert["open"][t_cut + 1 :], pert["close"][t_cut + 1 :]) * hi_pad
        )
        pert["low"][t_cut + 1 :] = (
            np.minimum(pert["open"][t_cut + 1 :], pert["close"][t_cut + 1 :]) * lo_pad
        )
        pert["vwap"][t_cut + 1 :] = 0.25 * (
            pert["open"][t_cut + 1 :]
            + pert["high"][t_cut + 1 :]
            + pert["low"][t_cut + 1 :]
            + pert["close"][t_cut + 1 :]
        )
        vol_mult = rng.uniform(0.2, 4.5, size=(n_future, n_stocks))
        pert["volume"][t_cut + 1 :] = pert["volume"][t_cut + 1 :] * vol_mult

        pert_out, pert_err = _run_alpha_with_timeout(fn, pert, timeout_sec=timeout_sec)
        if pert_err is not None or pert_out is None:
            return LeakageCheckResult(
                False, "ERROR", f"Runtime error during future-perturbation test: {pert_err}"
            )

        past_base = base_out[: t_cut + 1]
        past_pert = pert_out[: t_cut + 1]
        finite_base = np.isfinite(past_base)
        finite_pert = np.isfinite(past_pert)
        if not np.array_equal(finite_base, finite_pert):
            return LeakageCheckResult(
                is_clean=False,
                verdict="LEAK",
                reason=(
                    f"Future-perturbation invariance FAILED at T={t_cut}: finite/NaN mask on rows <= {t_cut} "
                    f"changed when rows > {t_cut} were perturbed."
                ),
            )
        if np.any(finite_base):
            diff = float(np.max(np.abs(past_base[finite_base] - past_pert[finite_base])))
            max_pert_diff = max(max_pert_diff, diff)
            if diff > tol:
                return LeakageCheckResult(
                    is_clean=False,
                    verdict="LEAK",
                    reason=(
                        f"Future-perturbation invariance FAILED at T={t_cut}: past outputs (rows <= {t_cut}) "
                        f"changed by {diff:.3e} > {tol:.0e} when future rows (t > {t_cut}) were modified."
                    ),
                    max_perturbation_diff=diff,
                )

    # Layer 2: Array-truncation invariance across multiple physical endpoints
    max_trunc_diff = 0.0
    for end_cut in (28, 46, 60):
        trunc_panel = probe.slice_time(0, end_cut)
        trunc_out, trunc_err = _run_alpha_with_timeout(fn, trunc_panel, timeout_sec=timeout_sec)
        if trunc_err is not None or trunc_out is None:
            return LeakageCheckResult(
                False,
                "LEAK",
                f"Array-truncation test failed at length {end_cut} (possible fixed-index / negative-index assumption): {trunc_err}",
            )
        prefix_base = base_out[:end_cut]
        finite_base = np.isfinite(prefix_base)
        finite_trunc = np.isfinite(trunc_out)
        if not np.array_equal(finite_base, finite_trunc):
            return LeakageCheckResult(
                is_clean=False,
                verdict="LEAK",
                reason=(
                    f"Array-truncation invariance FAILED at endpoint {end_cut}: finite/NaN mask on "
                    f"shared prefix [: {end_cut}] depends on total array length (e.g. negative-index wraparound)."
                ),
                max_perturbation_diff=max_pert_diff,
            )
        if np.any(finite_base):
            diff = float(np.max(np.abs(prefix_base[finite_base] - trunc_out[finite_base])))
            max_trunc_diff = max(max_trunc_diff, diff)
            if diff > tol:
                return LeakageCheckResult(
                    is_clean=False,
                    verdict="LEAK",
                    reason=(
                        f"Array-truncation invariance FAILED at endpoint {end_cut}: prefix outputs changed "
                        f"by {diff:.3e} > {tol:.0e} when future rows were physically removed."
                    ),
                    max_perturbation_diff=max_pert_diff,
                    max_truncation_diff=diff,
                )

    return LeakageCheckResult(
        is_clean=True,
        verdict="CLEAN",
        reason="Passed both future-perturbation and array-truncation causal invariance checks.",
        max_perturbation_diff=max_pert_diff,
        max_truncation_diff=max_trunc_diff,
    )


def audit_factor_with_llm(code: str, policy: PolicyBackend) -> tuple[bool, str]:
    """Appendix B.3 Cross-LLM Independent Leakage Audit using the paper's exact prompt template."""
    prompt = CROSS_LLM_LEAKAGE_AUDIT_TEMPLATE.format(code=code.strip())
    out = policy.generate_turn(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=256,
        enable_thinking=False,
    )
    txt = out.text.strip()
    first_token = re.findall(r"\b(LEAK|CLEAN)\b", txt.upper())
    verdict = first_token[0] if first_token else ("LEAK" if "LEAK" in txt.upper() else "CLEAN")
    return verdict == "CLEAN", txt


def evaluate_factor_panel(
    factor_values: np.ndarray,
    panel: OHLCVPanel,
    forward_horizon: int = 10,
    open_cost: float = 0.0005,
    close_cost: float = 0.0015,
    min_cost: float = 5.0,
    nominal_capital: float = 1_000_000.0,
    limit_threshold: float = 0.095,
) -> dict[str, Any]:
    """Compute Table 3 metrics (IC, RankIC, ICIR, RankICIR, AER, IR) with costs & 9.5% price limits (§4.2.2)."""
    close = panel["close"]
    t_len, n_stocks = close.shape
    valid_t = t_len - forward_horizon
    if valid_t <= 5 or factor_values.shape != (t_len, n_stocks):
        return {
            "ic": 0.0,
            "rank_ic": 0.0,
            "icir": 0.0,
            "rank_icir": 0.0,
            "aer": 0.0,
            "ir": 0.0,
            "daily_ics": [],
        }

    # 10-day forward return target: close[t + 10] / close[t] - 1
    fwd_ret = close[forward_horizon:] / np.maximum(close[:-forward_horizon], 1e-8) - 1.0
    # 1-day close-to-close returns for daily cost- & limit-aware portfolio simulation
    daily_next_ret = close[1:] / np.maximum(close[:-1], 1e-8) - 1.0
    # Same-day return (close[t] / close[t-1] - 1) governing 9.5% limit-up / limit-down locks at day t close
    same_day_ret = np.zeros_like(close)
    same_day_ret[1:] = close[1:] / np.maximum(close[:-1], 1e-8) - 1.0

    daily_ics: list[float] = []
    daily_rank_ics: list[float] = []

    for t in range(valid_t):
        f_row = factor_values[t]
        y_row = fwd_ret[t]
        mask = np.isfinite(f_row) & np.isfinite(y_row)
        if int(np.sum(mask)) < 5:
            continue
        fv = f_row[mask]
        yv = y_row[mask]
        if float(np.std(fv)) < 1e-12 or float(np.std(yv)) < 1e-12:
            daily_ics.append(0.0)
            daily_rank_ics.append(0.0)
            continue

        fv_c = fv - np.mean(fv)
        yv_c = yv - np.mean(yv)
        ic_t = float(np.dot(fv_c, yv_c) / (np.linalg.norm(fv_c) * np.linalg.norm(yv_c) + 1e-15))

        rf = rankdata(fv)
        ry = rankdata(yv)
        rf_c = rf - np.mean(rf)
        ry_c = ry - np.mean(ry)
        ric_t = float(np.dot(rf_c, ry_c) / (np.linalg.norm(rf_c) * np.linalg.norm(ry_c) + 1e-15))

        daily_ics.append(ic_t)
        daily_rank_ics.append(ric_t)

    if not daily_ics:
        return {
            "ic": 0.0,
            "rank_ic": 0.0,
            "icir": 0.0,
            "rank_icir": 0.0,
            "aer": 0.0,
            "ir": 0.0,
            "daily_ics": [],
        }

    ic_arr = np.asarray(daily_ics, dtype=float)
    ric_arr = np.asarray(daily_rank_ics, dtype=float)
    mean_ic = float(np.mean(ic_arr))
    mean_ric = float(np.mean(ric_arr))
    std_ic = float(np.std(ic_arr))
    std_ric = float(np.std(ric_arr))
    icir = mean_ic / (std_ic + 1e-12) if std_ic > 1e-9 else 0.0
    rank_icir = mean_ric / (std_ric + 1e-12) if std_ric > 1e-9 else 0.0

    # Cost- & limit-aware Qlib TopkDropoutStrategy simulation (§4.2.2, CogAlpha protocol):
    # Hold `top_k` stocks; each day drop at most `n_drop` worst-ranked held stocks (if not limit-down)
    # and buy top `n_drop` highest-ranked unheld stocks (if not limit-up), avoiding micro-drift churn.
    top_k = max(4, n_stocks // 5)
    buffer_k = min(n_stocks, max(top_k + 2, int(round(top_k * 1.6))))
    n_drop = 1
    weights = np.zeros(n_stocks, dtype=float)
    min_cost_frac = min_cost / nominal_capital
    excess_rets: list[float] = []

    for t in range(t_len - 1):
        f_row = factor_values[t]
        finite_idx = np.where(np.isfinite(f_row))[0]
        day_move = same_day_ret[t]
        limit_up = day_move >= limit_threshold
        limit_dn = day_move <= -limit_threshold

        new_w = weights.copy()
        if len(finite_idx) >= top_k:
            ranked_desc = finite_idx[np.argsort(f_row[finite_idx])[::-1]]
            held_mask = weights > 1e-8
            if not np.any(held_mask):
                # Initial entry into top_k tradable (non-limit-up) stocks
                buyable = [int(i) for i in ranked_desc if not limit_up[i]][:top_k]
                if buyable:
                    new_w[:] = 0.0
                    new_w[buyable] = 1.0 / float(len(buyable))
            else:
                buffer_set = set(int(i) for i in ranked_desc[:buffer_k])
                held_indices = [int(i) for i in np.where(held_mask)[0]]
                # Score held stocks (NaN gets -inf) to drop worst-ranked stock that fell outside buffer_k
                held_outside = [i for i in held_indices if i not in buffer_set and not limit_dn[i]]
                held_outside.sort(
                    key=lambda i: float(f_row[i]) if np.isfinite(f_row[i]) else float("-inf")
                )
                to_sell = held_outside[:n_drop]
                freed_cash = float(np.sum(new_w[to_sell])) + max(0.0, 1.0 - float(np.sum(new_w)))
                for s_idx in to_sell:
                    new_w[s_idx] = 0.0

                if freed_cash > 1e-6:
                    candidates = [
                        int(i) for i in ranked_desc[: top_k * 2]
                        if new_w[i] <= 1e-8 and not limit_up[i]
                    ][: max(1, len(to_sell))]
                    if candidates:
                        alloc = freed_cash / float(len(candidates))
                        for b_idx in candidates:
                            new_w[b_idx] += alloc

        actual_trades = new_w - weights
        buys = actual_trades[actual_trades > 1e-5]
        sells = -actual_trades[actual_trades < -1e-5]
        buy_cost = float(np.sum(np.maximum(buys * open_cost, min_cost_frac))) if len(buys) else 0.0
        sell_cost = (
            float(np.sum(np.maximum(sells * close_cost, min_cost_frac))) if len(sells) else 0.0
        )
        tx_cost = buy_cost + sell_cost

        r_next = np.where(np.isfinite(daily_next_ret[t]), daily_next_ret[t], 0.0)
        invested = float(np.sum(new_w))
        port_ret = float(np.dot(new_w, r_next)) - tx_cost
        bench_ret = invested * float(np.mean(r_next))
        excess_rets.append(port_ret - bench_ret)

        # Drift weights to next close
        grown = new_w * (1.0 + r_next)
        cash = max(0.0, 1.0 - invested)
        denom = float(np.sum(grown)) + cash
        weights = grown / denom if denom > 1e-12 else np.zeros(n_stocks, dtype=float)

    ex_arr = np.asarray(excess_rets, dtype=float)
    mean_ex = float(np.mean(ex_arr)) if len(ex_arr) else 0.0
    std_ex = float(np.std(ex_arr)) if len(ex_arr) else 0.0
    aer = mean_ex * 252.0
    ir = (mean_ex / (std_ex + 1e-12)) * math.sqrt(252.0) if std_ex > 1e-12 else 0.0

    return {
        "ic": mean_ic,
        "rank_ic": mean_ric,
        "icir": icir,
        "rank_icir": rank_icir,
        "aer": aer,
        "ir": ir,
        "daily_ics": [round(x, 5) for x in daily_ics[:60]],
    }


def _generate_synthetic_a_share_panels(
    n_stocks: int = 120,
    t_train: int = 360,
    t_val: int = 140,
    t_test: int = 240,
    seed: int = 2026,
) -> tuple[OHLCVPanel, OHLCVPanel, OHLCVPanel]:
    """Generate a continuous seeded OHLCV market with realistic cross-sectional alpha structure.

    Embeds genuine, noisy predictive relationships matching Appendix F's China A-share factor
    taxonomies (medium-term 15–20d momentum, inverse intraday volatility `(high-low)/close`,
    and abnormal liquidity `volume / 20d_avg_volume` confirmation) while keeping daily noise
    dominant so realistic causal factors achieve IC ~ 0.025–0.065 (matching Table 3).
    """
    rng = np.random.default_rng(seed)
    total_t = t_train + t_val + t_test + 40  # 40-day warmup prefix

    close = np.zeros((total_t, n_stocks), dtype=float)
    open_p = np.zeros((total_t, n_stocks), dtype=float)
    high = np.zeros((total_t, n_stocks), dtype=float)
    low = np.zeros((total_t, n_stocks), dtype=float)
    volume = np.zeros((total_t, n_stocks), dtype=float)

    close[0] = rng.uniform(12.0, 95.0, size=n_stocks)
    open_p[0] = close[0] * (1.0 + rng.normal(0.0, 0.004, size=n_stocks))
    base_vol_scale = rng.lognormal(13.2, 0.5, size=n_stocks)
    stock_beta = rng.uniform(0.92, 1.08, size=n_stocks)
    intraday_range_state = rng.uniform(0.012, 0.032, size=n_stocks)
    alpha_drift = np.zeros(n_stocks, dtype=float)

    for t in range(total_t):
        if t > 0:
            mkt_shock = float(rng.normal(0.0002, 0.012))
            idio_noise = rng.normal(0.0, 0.019, size=n_stocks)
            # Clip daily return within A-share +/-10% price limit band
            raw_ret = np.clip(
                stock_beta * mkt_shock + alpha_drift + idio_noise,
                -0.099,
                0.099,
            )
            open_gap = rng.normal(0.0, 0.004, size=n_stocks)
            open_p[t] = close[t - 1] * (1.0 + open_gap)
            close[t] = close[t - 1] * (1.0 + raw_ret)

        # Persistent GARCH-like intraday volatility + volume dynamics
        intraday_range_state = np.clip(
            0.82 * intraday_range_state + 0.18 * rng.uniform(0.008, 0.042, size=n_stocks),
            0.006,
            0.065,
        )
        half_sp_up = intraday_range_state * rng.uniform(0.35, 0.85, size=n_stocks)
        half_sp_dn = intraday_range_state * rng.uniform(0.35, 0.85, size=n_stocks)
        high[t] = np.maximum(open_p[t], close[t]) * (1.0 + half_sp_up)
        low[t] = np.minimum(open_p[t], close[t]) * np.maximum(0.5, 1.0 - half_sp_dn)
        vol_shock = rng.lognormal(0.0, 0.42, size=n_stocks)
        volume[t] = base_vol_scale * vol_shock * (1.0 + 12.0 * intraday_range_state)

        # Causal latent expected drift for future days t+1..t+10 (uses ONLY history <= t!)
        if t >= 21:
            mom20 = close[t] / close[t - 20] - 1.0
            rev3 = -(close[t] / close[t - 3] - 1.0)
            avg_range20 = np.mean(
                (high[t - 19 : t + 1] - low[t - 19 : t + 1])
                / np.maximum(close[t - 19 : t + 1], 1e-8),
                axis=0,
            )
            inv_vol = -avg_range20
            rel_vol = volume[t] / (np.mean(volume[t - 19 : t + 1], axis=0) + 1e-8)

            def _z(v: np.ndarray) -> np.ndarray:
                return (v - float(np.mean(v))) / (float(np.std(v)) + 1e-8)

            # True cross-sectional signal rewards risk-adjusted momentum + low volatility + liquidity
            composite = (
                0.42 * _z(mom20)
                + 0.38 * _z(inv_vol)
                + 0.22 * _z(rel_vol * (1.0 / (avg_range20 + 0.01)))
                + 0.15 * _z(rev3)
            )
            alpha_drift = 0.65 * alpha_drift + 0.35 * (0.00042 * _z(composite))

    vwap = 0.25 * (open_p + high + low + close)
    full = OHLCVPanel(
        open=open_p[40:],
        high=high[40:],
        low=low[40:],
        close=close[40:],
        vwap=vwap[40:],
        volume=volume[40:],
    )
    train_panel = full.slice_time(0, t_train)
    val_panel = full.slice_time(t_train, t_train + t_val)
    test_panel = full.slice_time(t_train + t_val, t_train + t_val + t_test)
    return train_panel, val_panel, test_panel


def load_csi300_or_synthetic_panel(
    csv_path: str | Path | None = None,
    seed: int = 2026,
) -> tuple[OHLCVPanel, OHLCVPanel, OHLCVPanel]:
    """Load CogAlpha/Qlib CSI300 CSV with §B.1 index filtering, or build standalone seeded panel."""
    if csv_path is None:
        default_csv = Path(__file__).resolve().parents[2] / "data" / "qlib_CSI300.csv"
        target = default_csv if default_csv.is_file() else None
    else:
        target = Path(csv_path)

    if target is None or not target.is_file():
        return _generate_synthetic_a_share_panels(seed=seed)

    # Parse Qlib/CogAlpha CSV (`date,instrument,open,high,low,close,volume[,vwap]`)
    rows_by_date: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    all_tickers: set[str] = set()
    with target.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_sym = row.get("instrument") or row.get("symbol") or row.get("ticker") or ""
            sym = normalize_csi_ticker(raw_sym)
            # §B.1: Filter out CSI index codes so aggregate index volume never corrupts IC!
            if not sym or sym in CSI_INDEX_CODES:
                continue
            dt = (row.get("date") or row.get("datetime") or "").strip()[:10]
            if not dt:
                continue
            try:
                o = float(row["open"])
                h = float(row["high"])
                l_val = float(row["low"])
                c = float(row["close"])
                vol = float(row["volume"])
                vw = float(row.get("vwap") or 0.25 * (o + h + l_val + c))
            except (KeyError, TypeError, ValueError):
                continue
            all_tickers.add(sym)
            rows_by_date[dt][sym] = {
                "open": o,
                "high": h,
                "low": l_val,
                "close": c,
                "volume": vol,
                "vwap": vw,
            }

    dates = sorted(rows_by_date.keys())
    tickers = sorted(all_tickers)
    if len(dates) < 90 or len(tickers) < 8:
        return _generate_synthetic_a_share_panels(seed=seed)

    t_cnt, n_cnt = len(dates), len(tickers)
    sym_idx = {s: idx for idx, s in enumerate(tickers)}
    fields = ("open", "high", "low", "close", "vwap", "volume")
    arrays = {k: np.full((t_cnt, n_cnt), np.nan, dtype=float) for k in fields}
    for t_i, dt in enumerate(dates):
        day_map = rows_by_date[dt]
        for sym, vals in day_map.items():
            s_i = sym_idx[sym]
            for k in fields:
                arrays[k][t_i, s_i] = vals[k]

    full = OHLCVPanel(arrays)
    # Chronological split (§4.2.2: 2011–2019 train, 2020 val, 2021–2024 test, or 60%/20%/20% fallback)
    train_idx = [i for i, d in enumerate(dates) if d < "2020-01-01"]
    val_idx = [i for i, d in enumerate(dates) if "2020-01-01" <= d < "2021-01-01"]
    test_idx = [i for i, d in enumerate(dates) if d >= "2021-01-01"]
    if len(train_idx) >= 40 and len(val_idx) >= 20 and len(test_idx) >= 20:
        return (
            full.slice_time(train_idx[0], train_idx[-1] + 1),
            full.slice_time(val_idx[0], val_idx[-1] + 1),
            full.slice_time(test_idx[0], test_idx[-1] + 1),
        )

    c1 = int(0.6 * t_cnt)
    c2 = int(0.8 * t_cnt)
    return full.slice_time(0, c1), full.slice_time(c1, c2), full.slice_time(c2, t_cnt)


SEED_FACTOR_LIBRARY: list[tuple[str, str]] = [
    (
        "Inverse 20-day intraday range volatility (-mean_20((high - low) / close))",
        """\
import numpy as np

def compute_alpha(data):
    close = data["close"]
    rng = (data["high"] - data["low"]) / np.maximum(close, 1e-8)
    out = np.full_like(close, np.nan)
    for t in range(19, close.shape[0]):
        out[t] = -np.mean(rng[t - 19 : t + 1], axis=0)
    return out
""",
    ),
    (
        "20-day price momentum (close[t] / close[t-20] - 1)",
        """\
import numpy as np

def compute_alpha(data):
    close = data["close"]
    out = np.full_like(close, np.nan)
    out[20:] = close[20:] / np.maximum(close[:-20], 1e-8) - 1.0
    return out
""",
    ),
    (
        "20-day relative volume surge (volume[t] / mean_20(volume))",
        """\
import numpy as np

def compute_alpha(data):
    vol = data["volume"]
    out = np.full_like(vol, np.nan)
    for t in range(19, vol.shape[0]):
        out[t] = vol[t] / (np.mean(vol[t - 19 : t + 1], axis=0) + 1e-8)
    return out
""",
    ),
    (
        "3-day short-term price reversal (-(close[t] / close[t-3] - 1))",
        """\
import numpy as np

def compute_alpha(data):
    close = data["close"]
    out = np.full_like(close, np.nan)
    out[3:] = -(close[3:] / np.maximum(close[:-3], 1e-8) - 1.0)
    return out
""",
    ),
    # Intentionally weak recent tail factors `[-3:]` so `pool_viewer_phase0.py` (`factors[-3:]`)
    # hides the high-IC building blocks at indices 0..2 until `pool_viewer.py` is evolved (Fig. 4)!
    (
        "1-day raw open-to-close body ((close - open) / open)",
        """\
import numpy as np

def compute_alpha(data):
    return (data["close"] - data["open"]) / np.maximum(data["open"], 1e-8)
""",
    ),
    (
        "Raw unnormalized daily log volume",
        """\
import numpy as np

def compute_alpha(data):
    return np.log1p(np.maximum(data["volume"], 0.0))
""",
    ),
    (
        "1-day high-to-vwap noise ratio (high / vwap - 1)",
        """\
import numpy as np

def compute_alpha(data):
    return data["high"] / np.maximum(data["vwap"], 1e-8) - 1.0
""",
    ),
]


class AlphaMiningTask(TaskEnvironment):
    """Alpha Factor Mining guidance-harness co-evolution environment (§4.2.2, Fig. 4, App. B & F)."""

    name = "alpha_mining"
    allows_eval_evolution = False

    def __init__(
        self,
        csv_path: str | Path | None = None,
        seed: int = 2026,
        validation_policy: PolicyBackend | None = None,
    ) -> None:
        self.train_panel, self.val_panel, self.test_panel = load_csi300_or_synthetic_panel(
            csv_path=csv_path, seed=seed
        )
        self.validation_policy = validation_policy
        self.factor_pool: list[dict[str, Any]] = []
        self._seen_codes: set[str] = set()
        self._single_attempt_cache: dict[str, dict[str, Any]] = {}
        self.total_submissions = 0
        self.leakage_rejections = 0
        self._seed_initial_pool()

    def _seed_initial_pool(self) -> None:
        for desc, code in SEED_FACTOR_LIBRARY:
            fn, err = _compile_alpha_fn(code)
            if err is not None or fn is None:
                continue
            leak = check_causal_leakage(fn)
            if not leak.is_clean:
                continue
            vals, r_err = _run_alpha_with_timeout(fn, self.train_panel)
            if r_err is not None or vals is None:
                continue
            metrics = evaluate_factor_panel(vals, self.train_panel)
            val_vals, _ = _run_alpha_with_timeout(fn, self.val_panel)
            val_metrics = (
                evaluate_factor_panel(val_vals, self.val_panel)
                if val_vals is not None
                else metrics
            )
            norm_code = code.strip()
            self._seen_codes.add(norm_code)
            self.factor_pool.append(
                {
                    "code": norm_code,
                    "ic": float(metrics["ic"]),
                    "rank_ic": float(metrics["rank_ic"]),
                    "aer": float(metrics["aer"]),
                    "ir": float(metrics["ir"]),
                    "val_ic": float(val_metrics["ic"]),
                    "daily_ics": metrics["daily_ics"],
                    "phase": -1,
                    "description": f"{desc} | snippet: `{norm_code.splitlines()[-2].strip()}`",
                }
            )

    def initial_harness(self) -> HarnessState:
        return HarnessState(
            files={
                "prompt.txt": INITIAL_ALPHA_PROMPT,
                "pool_viewer.py": INITIAL_POOL_VIEWER,
            },
            guidance_files={"prompt.txt", "pool_viewer.py"},
            eval_files=set(),
            readonly_files=set(),
        )

    def sample_training_inputs(self, count: int, phase: int, epoch: int) -> list[dict[str, Any]]:
        themes = [
            "Explore causal daily OHLCV factors predicting 10-day forward cross-sectional returns.",
            "Design a robust risk-adjusted or hybrid OHLCV alpha factor improving over the current pool.",
            "Combine complementary signal families (momentum, volatility, liquidity, reversal) causally.",
        ]
        return [
            {
                "id": f"alpha_p{phase}_e{epoch}_i{i}",
                "phase": phase,
                "focus_hint": themes[(phase + epoch + i) % len(themes)],
            }
            for i in range(count)
        ]

    def _public_pool_entries(self) -> list[dict[str, Any]]:
        """Expose training-only factor metrics (`code`, `ic`, `aer`, `daily_ics`, `phase`, `description`)."""
        return [
            {
                "code": f["code"],
                "ic": f["ic"],
                "aer": f["aer"],
                "daily_ics": list(f["daily_ics"]),
                "phase": f["phase"],
                "description": f["description"],
            }
            for f in self.factor_pool
        ]

    def render_pool_context(self, harness: HarnessState) -> tuple[str, bool]:
        """Execute `format_pool_context(factors)` from `pool_viewer.py`."""
        code = harness.files.get("pool_viewer.py", "")
        ns: dict[str, Any] = {"np": np}
        try:
            exec(compile(code, "pool_viewer.py", "exec"), ns)  # noqa: S102
            fn = ns.get("format_pool_context")
            if not callable(fn):
                return "[pool_viewer.py Error]: `format_pool_context(factors)` not found.", False
            empty_out = fn([])
            if not isinstance(empty_out, str):
                return "[pool_viewer.py Error]: `format_pool_context([])` must return a str.", False
            out = fn(self._public_pool_entries())
            if not isinstance(out, str):
                return "[pool_viewer.py Error]: `format_pool_context(factors)` must return a str.", False
            if len(out) > 12000:
                return (
                    f"[pool_viewer.py Error]: Context exceeded 12,000-char budget ({len(out)} chars). "
                    f"Rank and cap top-k factors (e.g., top 5–10 by IC).",
                    False,
                )
            return out, True
        except Exception as exc:  # noqa: BLE001
            return f"[pool_viewer.py Runtime Exception]: {type(exc).__name__}: {exc}", False

    def system_prompt(self, harness: HarnessState) -> str:
        t_tr, n_st = self.train_panel["close"].shape
        return (
            "You are a self-evolving HASE quantitative alpha-mining researcher (§4.2.2).\n"
            f"Your task is to write a strictly CAUSAL Python function `compute_alpha(data)` transforming "
            f"historical daily OHLCV arrays (`data['open']`, `data['high']`, `data['low']`, `data['close']`, "
            f"`data['vwap']`, `data['volume']`, each of shape `(T, N)` — e.g. `({t_tr}, {n_st})` on train, "
            f"axis 0 = day `t`, axis 1 = stock `s`) into a `(T, N)` float array predicting 10-day forward returns.\n"
            "STRICT CAUSALITY RULE: Output at row `t` may ONLY depend on rows `0..t` (never `t+1`, centered filters, "
            "full-array time means, or negative indices like `close[t-200]` that wrap to the future). "
            "Every submission is screened by an immutable two-layer causal invariance leakage detector.\n"
            "EDITABLE GUIDANCE HARNESS:\n"
            "  - `pool_viewer.py`: defines `format_pool_context(factors)` controlling what you see from the factor pool.\n"
            "  - `prompt.txt`: your persistent alpha-discovery strategy guide and search priors.\n"
            "  - After editing `pool_viewer.py`, run `<run_tool name=\"query_pool\"/>` (or `<query_pool/>`) to view "
            "the updated factor pool immediately, then `<submit>` your improved `compute_alpha(data)` function.\n\n"
            + ACTION_FORMAT_INSTRUCTIONS
        )

    def build_initial_observation(
        self,
        harness: HarnessState,
        task_input: dict[str, Any],
        mismatch_set: list[MismatchCase],
    ) -> str:
        prompt_guide = harness.files.get("prompt.txt", "").strip()
        pool_ctx, _ = self.render_pool_context(harness)
        return (
            f"=== Strategy Guide (`prompt.txt`) ===\n{prompt_guide}\n\n"
            f"=== Factor Pool Context (`pool_viewer.py`) ===\n{pool_ctx}\n\n"
            f"=== Episode Objective ===\n{task_input.get('focus_hint', '')}\n"
            f"Workspace files: {sorted(harness.files.keys())}. "
            f"You may inspect/improve `pool_viewer.py` or `prompt.txt` and `<submit>` Python code defining "
            f"`def compute_alpha(data): ...`."
        )

    def get_custom_sandbox_tools(
        self, task_input: dict[str, Any]
    ) -> dict[str, Callable[[HarnessState, str], str]]:
        def _query_pool(h: HarnessState, _payload: str) -> str:
            rendered, _ = self.render_pool_context(h)
            return rendered

        return {"query_pool": _query_pool, "refresh_context": _query_pool}

    @staticmethod
    def _score_from_metrics(metrics: dict[str, Any]) -> float:
        return max(0.0, 0.5 * float(metrics["ic"]) + 0.5 * float(metrics["rank_ic"]))

    def _evaluate_single_attempt_code(
        self, code: str, panel: OHLCVPanel
    ) -> tuple[float, dict[str, Any] | None, LeakageCheckResult]:
        leak = check_causal_leakage(code)
        if not leak.is_clean:
            return 0.0, None, leak
        fn, err = _compile_alpha_fn(code)
        if err is not None or fn is None:
            return 0.0, None, LeakageCheckResult(False, "ERROR", err or "compile failed")
        vals, r_err = _run_alpha_with_timeout(fn, panel)
        if r_err is not None or vals is None:
            return 0.0, None, LeakageCheckResult(False, "ERROR", r_err or "runtime failed")
        metrics = evaluate_factor_panel(vals, panel)
        return self._score_from_metrics(metrics), metrics, leak

    def generate_single_attempt_factor(
        self,
        harness: HarnessState,
        policy: PolicyBackend,
    ) -> dict[str, Any]:
        """Single-attempt greedy factor synthesis under frozen `harness` (`temperature=0.0`)."""
        fp = (
            harness.files.get("prompt.txt", "")
            + "\n---POOL_VIEWER---\n"
            + harness.files.get("pool_viewer.py", "")
            + f"\n---POOL_LEN:{len(self.factor_pool)}---"
        )
        if fp in self._single_attempt_cache:
            return self._single_attempt_cache[fp]

        prompt_guide = harness.files.get("prompt.txt", "").strip()
        pool_ctx, _ = self.render_pool_context(harness)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a quantitative alpha researcher. Output ONLY `<submit>...</submit>` "
                    "containing a causal Python function `def compute_alpha(data):` returning a `(T, N)` "
                    "NumPy float array using only historical rows `0..t`."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"=== Strategy Guide ===\n{prompt_guide}\n\n"
                    f"=== Factor Pool ===\n{pool_ctx}\n\n"
                    "Respond immediately with `<submit>...</submit>` defining `compute_alpha(data)`."
                ),
            },
        ]
        out = policy.generate_turn(
            messages=messages,
            temperature=0.0,
            max_tokens=1536,
            enable_thinking=False,
        )
        act = parse_action(out.text)
        code = str(act.args.get("content", "")) if act.kind == "submit" else out.text
        train_sc, train_m, leak = self._evaluate_single_attempt_code(code, self.train_panel)
        val_sc = 0.0
        val_m = None
        test_m = None
        if leak.is_clean:
            val_sc, val_m, _ = self._evaluate_single_attempt_code(code, self.val_panel)
            _, test_m, _ = self._evaluate_single_attempt_code(code, self.test_panel)

        res = {
            "code": code,
            "leak": leak,
            "train_score": train_sc,
            "val_score": val_sc,
            "train_metrics": train_m,
            "val_metrics": val_m,
            "test_metrics": test_m,
        }
        self._single_attempt_cache[fp] = res
        return res

    def _deterministic_harness_retrieval_score(self, harness: HarnessState) -> float:
        """Score how well `pool_viewer.py` surfaces top-IC factors + `prompt.txt` priors under budget."""
        rendered, ok = self.render_pool_context(harness)
        if not ok:
            return 0.0
        ranked_pool = sorted(self.factor_pool, key=lambda f: f["ic"], reverse=True)
        top3 = ranked_pool[:3]
        surfaced_ics = 0.0
        hits = 0
        for f in top3:
            # Check if top factor's description prefix or formatted IC appears in rendered pool view
            desc_head = f["description"].split("|")[0].strip()[:24]
            ic_tag = f"{f['ic']:.4f}"
            if desc_head in rendered or ic_tag in rendered:
                hits += 1
                surfaced_ics += max(0.0, float(f["val_ic"]))

        mean_top_val_ic = surfaced_ics / max(1, len(top3))
        # Penalize unbounded dump if pool grows: reward explicit sorting/top-k ranking in code
        pv_code = harness.files.get("pool_viewer.py", "")
        ranking_bonus = 0.004 if ("sorted(" in pv_code or ".sort(" in pv_code) else 0.0
        code_exposure_bonus = 0.002 if ("'code'" in pv_code or '"code"' in pv_code) else 0.0

        prompt_low = harness.files.get("prompt.txt", "").lower()
        prompt_bonus = 0.0
        for kw, w in (
            ("momentum", 0.0008),
            ("volatility", 0.0008),
            ("volume", 0.0006),
            ("liquidity", 0.0006),
            ("hybrid", 0.0008),
            ("causal", 0.0005),
            ("ic", 0.0005),
        ):
            if kw in prompt_low:
                prompt_bonus += w

        return mean_top_val_ic + ranking_bonus + code_exposure_bonus + prompt_bonus

    def compute_base_score(
        self,
        harness: HarnessState,
        task_input: dict[str, Any],
        policy: PolicyBackend,
    ) -> float:
        """Baseline R_base(x, h) for PoC shortlisting (§A.3)."""
        if self.validation_policy is not None:
            res = self.generate_single_attempt_factor(harness, policy)
            if res["train_score"] > 0.0:
                return float(res["train_score"])
        # Mean positive score of factors currently surfaced by `pool_viewer.py`
        rendered, ok = self.render_pool_context(harness)
        if not ok:
            return 0.0
        surfaced = [
            max(0.0, float(f["ic"]))
            for f in self.factor_pool
            if f["description"].split("|")[0].strip()[:24] in rendered
            or f"{f['ic']:.4f}" in rendered
        ]
        return float(np.mean(surfaced)) if surfaced else 0.005

    def evaluate_local_submission(
        self,
        persistent_eval_harness: HarnessState,
        rollout_guidance_harness: HarnessState,
        task_input: dict[str, Any],
        submission_text: str,
        attempt_idx: int,
    ) -> LocalEvalResult:
        """Screen submitted alpha with Two-Layer Leakage Detector (§B.2) and score on training period."""
        self.total_submissions += 1
        leak = check_causal_leakage(submission_text)
        if not leak.is_clean:
            if leak.verdict == "LEAK":
                self.leakage_rejections += 1
            return LocalEvalResult(
                is_terminal=(attempt_idx >= 3),
                proxy_score=0.0,
                artifact=None,
                feedback=(
                    f"CausalScreen[{leak.verdict}] (attempt {attempt_idx}/3): {leak.reason} "
                    f"Fix causal indexing (use only rows `0..t`) and re-submit."
                ),
            )

        fn, err = _compile_alpha_fn(submission_text)
        if err is not None or fn is None:
            return LocalEvalResult(
                is_terminal=(attempt_idx >= 3),
                proxy_score=0.0,
                artifact=None,
                feedback=f"CompilationError (attempt {attempt_idx}/3): {err}",
            )

        vals, r_err = _run_alpha_with_timeout(fn, self.train_panel)
        if r_err is not None or vals is None:
            return LocalEvalResult(
                is_terminal=(attempt_idx >= 3),
                proxy_score=0.0,
                artifact=None,
                feedback=f"ExecutionError on training panel (attempt {attempt_idx}/3): {r_err}",
            )

        metrics = evaluate_factor_panel(vals, self.train_panel)
        score = self._score_from_metrics(metrics)

        # Add genuinely predictive, non-duplicate CLEAN factors into the persistent pool
        norm_code = submission_text.strip()
        if metrics["ic"] > 0.005 and norm_code not in self._seen_codes:
            val_vals, _ = _run_alpha_with_timeout(fn, self.val_panel)
            val_metrics = (
                evaluate_factor_panel(val_vals, self.val_panel)
                if val_vals is not None
                else metrics
            )
            self._seen_codes.add(norm_code)
            first_doc = next(
                (
                    ln.strip().lstrip("#\"' ")
                    for ln in norm_code.splitlines()
                    if ln.strip() and not ln.strip().startswith(("import ", "from ", "def "))
                ),
                "Discovered causal alpha factor",
            )[:90]
            self.factor_pool.append(
                {
                    "code": norm_code,
                    "ic": float(metrics["ic"]),
                    "rank_ic": float(metrics["rank_ic"]),
                    "aer": float(metrics["aer"]),
                    "ir": float(metrics["ir"]),
                    "val_ic": float(val_metrics["ic"]),
                    "daily_ics": metrics["daily_ics"],
                    "phase": int(task_input.get("phase", 0)),
                    "description": (
                        f"Discovered (phase {task_input.get('phase', 0)}): {first_doc} "
                        f"| AER={metrics['aer']*100:.2f}%, IR={metrics['ir']:.2f}"
                    ),
                }
            )

        if score <= 0.002 and attempt_idx < 3:
            return LocalEvalResult(
                is_terminal=False,
                proxy_score=score,
                artifact={"code": norm_code, "metrics": metrics},
                feedback=(
                    f"CLEAN causal factor, but weak predictive correlation on training split "
                    f"(IC={metrics['ic']:.4f}, RankIC={metrics['rank_ic']:.4f}, AER={metrics['aer']*100:.2f}%, "
                    f"IR={metrics['ir']:.2f}; attempt {attempt_idx}/3). Inspect `pool_viewer.py` / `query_pool` "
                    f"to surface high-IC building blocks and submit a stronger hybrid factor."
                ),
            )

        return LocalEvalResult(
            is_terminal=True,
            proxy_score=score,
            artifact={"code": norm_code, "metrics": metrics},
            feedback=(
                f"CLEAN causal factor ACCEPTED: score={score:.4f} "
                f"(IC={metrics['ic']:.4f}, RankIC={metrics['rank_ic']:.4f}, "
                f"ICIR={metrics['icir']:.4f}, RankICIR={metrics['rank_icir']:.4f}, "
                f"AER={metrics['aer']*100:.2f}%, IR={metrics['ir']:.4f})."
            ),
        )

    def check_guidance_interface(self, harness: HarnessState) -> bool:
        prompt = harness.files.get("prompt.txt", "").strip()
        if not (10 <= len(prompt) <= 16000):
            return False
        _, ok = self.render_pool_context(harness)
        return ok

    def evaluate_validation(
        self,
        harness: HarnessState,
        policy: PolicyBackend | None = None,
    ) -> float:
        """Evaluate candidate guidance harness on validation period (§4.2.2)."""
        if not self.check_guidance_interface(harness):
            return 0.0
        retrieval_quality = self._deterministic_harness_retrieval_score(harness)
        active_policy = policy or self.validation_policy
        if active_policy is not None:
            gen = self.generate_single_attempt_factor(harness, active_policy)
            # Combine greedy validation factor performance with deterministic retrieval quality
            return 0.7 * float(gen["val_score"]) + 0.3 * retrieval_quality
        return retrieval_quality

    def evaluate_out_of_sample_test(
        self,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Evaluate top-K validation-selected CLEAN factors on untouched out-of-sample test period (Table 3)."""
        positive_val = [
            f for f in self.factor_pool if float(f.get("val_ic", f["ic"])) > 0.01
        ]
        pool_for_selection = positive_val if positive_val else list(self.factor_pool)
        ranked_by_val = sorted(
            pool_for_selection,
            key=lambda f: float(f.get("val_ic", f["ic"])),
            reverse=True,
        )[: max(1, top_k)]

        t_len, n_stocks = self.test_panel["close"].shape
        combined_sum = np.zeros((t_len, n_stocks), dtype=float)
        combined_cnt = np.zeros((t_len, n_stocks), dtype=float)
        valid_count = 0
        per_factor_test: list[dict[str, Any]] = []

        for f in ranked_by_val:
            leak = check_causal_leakage(f["code"])
            if not leak.is_clean:
                continue
            fn, err = _compile_alpha_fn(f["code"])
            if err is not None or fn is None:
                continue
            vals, r_err = _run_alpha_with_timeout(fn, self.test_panel)
            if r_err is not None or vals is None:
                continue
            m = evaluate_factor_panel(vals, self.test_panel)
            per_factor_test.append({"description": f["description"], "metrics": m})

            # Cross-sectionally z-score each factor per valid day (preserving NaN warmup rows)
            z_vals = np.full_like(vals, np.nan, dtype=float)
            for t in range(t_len):
                row = vals[t]
                fin = np.isfinite(row)
                if int(np.sum(fin)) >= 5:
                    mu = float(np.mean(row[fin]))
                    sd = float(np.std(row[fin])) + 1e-8
                    z_vals[t, fin] = (row[fin] - mu) / sd

            fin_mask = np.isfinite(z_vals)
            combined_sum[fin_mask] += z_vals[fin_mask]
            combined_cnt[fin_mask] += 1.0
            valid_count += 1

        if valid_count == 0:
            return {
                "num_factors": 0,
                "ic": 0.0,
                "rank_ic": 0.0,
                "icir": 0.0,
                "rank_icir": 0.0,
                "aer": 0.0,
                "ir": 0.0,
                "factors": [],
            }

        combined_signal = np.where(
            combined_cnt > 0, combined_sum / np.maximum(combined_cnt, 1.0), np.nan
        )
        combo_metrics = evaluate_factor_panel(combined_signal, self.test_panel)
        return {
            "num_factors": valid_count,
            "ic": combo_metrics["ic"],
            "rank_ic": combo_metrics["rank_ic"],
            "icir": combo_metrics["icir"],
            "rank_icir": combo_metrics["rank_icir"],
            "aer": combo_metrics["aer"],
            "ir": combo_metrics["ir"],
            "factors": per_factor_test,
        }
