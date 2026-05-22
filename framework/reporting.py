"""
Nexus Quant Research — Reporting and Metrics
=============================================
Provides:
  - compute_metrics()       — standard trade-level performance statistics
  - evaluate_gate()         — training gate (pass/fail) evaluation
  - emit_json_report()      — write a structured JSON results file
  - emit_markdown_report()  — write a human-readable Markdown results file
  - consecutive_losing_trade_streaks() — streak analysis

All file writes are atomic (write to .tmp, then rename) to prevent partial
output files if interrupted.

Gate thresholds (configurable via parameters, with defaults matching
the Phase 3 framework):
  - n_trades >= 30
  - gross_PF >= 1.10
  - Apex MC pass rate >= 50%
"""
from __future__ import annotations

import datetime
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Default gate thresholds
# ---------------------------------------------------------------------------

DEFAULT_MIN_TRADES  = 30
DEFAULT_MIN_PF      = 1.10
DEFAULT_MIN_MC_RATE = 0.50


# ---------------------------------------------------------------------------
# Trade-level metrics
# ---------------------------------------------------------------------------

def compute_metrics(trades: list[dict]) -> dict:
    """
    Compute standard performance metrics from a list of trade records.

    Each trade dict must contain at minimum:
      - ``net_pnl``   : float — post-cost net P&L for the trade
      - ``gross_pnl`` : float — pre-cost gross P&L for the trade

    Parameters
    ----------
    trades : list[dict]
        List of trade records as produced by the strategy simulators.

    Returns
    -------
    dict with keys:
        n_trades               : int
        gross_PF               : float  — gross profit factor (winners / |losers|)
        net_PF                 : float  — net profit factor
        net_pnl                : float  — total net P&L ($)
        win_rate               : float  — fraction of trades with net_pnl > 0
        mean_net               : float  — mean net P&L per trade ($)
        std_net                : float  — std dev of net P&L per trade ($)
        max_consecutive_losses : int    — longest consecutive losing streak
    """
    if not trades:
        return {
            "n_trades": 0,
            "gross_PF": float("nan"),
            "net_PF": float("nan"),
            "net_pnl": 0.0,
            "win_rate": float("nan"),
            "mean_net": float("nan"),
            "std_net": float("nan"),
            "max_consecutive_losses": 0,
        }

    nets  = [t["net_pnl"]   for t in trades]
    gross = [t["gross_pnl"] for t in trades]

    gross_wins = [g for g in gross if g > 0]
    gross_loss = [g for g in gross if g <= 0]
    net_wins   = [n for n in nets  if n > 0]
    net_loss   = [n for n in nets  if n <= 0]

    gross_pf = (
        sum(gross_wins) / abs(sum(gross_loss))
        if gross_loss
        else float("inf")
    )
    net_pf = (
        sum(net_wins) / abs(sum(net_loss))
        if net_loss
        else float("inf")
    )

    max_consec, _ = consecutive_losing_trade_streaks(nets)

    return {
        "n_trades":               len(trades),
        "gross_PF":               round(gross_pf, 4),
        "net_PF":                 round(net_pf, 4),
        "net_pnl":                round(sum(nets), 2),
        "win_rate":               round(len(net_wins) / len(nets), 4),
        "mean_net":               round(float(np.mean(nets)), 2),
        "std_net":                round(float(np.std(nets, ddof=1)), 2) if len(nets) > 1 else 0.0,
        "max_consecutive_losses": max_consec,
    }


# ---------------------------------------------------------------------------
# Gate evaluation
# ---------------------------------------------------------------------------

def evaluate_gate(
    n_trades: int,
    profit_factor: float,
    mc_pass_rate: float,
    min_trades: int = DEFAULT_MIN_TRADES,
    min_pf: float = DEFAULT_MIN_PF,
    min_mc_rate: float = DEFAULT_MIN_MC_RATE,
) -> dict:
    """
    Evaluate the training gate for a single strategy.

    A strategy passes the gate only if ALL three conditions are met:
      1. n_trades >= min_trades     (sufficient sample size)
      2. profit_factor >= min_pf    (edge over costs, post-cost)
      3. mc_pass_rate >= min_mc_rate (robust to ordering variation)

    Any single failure means the gate is failed.

    Parameters
    ----------
    n_trades : int
        Number of completed trades.
    profit_factor : float
        Net (post-cost) profit factor.
    mc_pass_rate : float
        Apex Monte Carlo pass rate [0.0, 1.0].
    min_trades : int
        Minimum required trades (default 30).
    min_pf : float
        Minimum required profit factor (default 1.10).
    min_mc_rate : float
        Minimum required MC pass rate (default 0.50).

    Returns
    -------
    dict with keys:
        passed            : bool
        failing_criterion : str or None — description of first failure
        all_failing       : list[str]   — all failing criteria
        thresholds        : dict        — the thresholds used
    """
    failing = []
    if n_trades < min_trades:
        failing.append(f"n_trades={n_trades} < {min_trades}")
    if profit_factor < min_pf:
        failing.append(f"profit_factor={profit_factor:.4f} < {min_pf}")
    if mc_pass_rate < min_mc_rate:
        failing.append(f"mc_pass_rate={mc_pass_rate:.4f} < {min_mc_rate}")

    return {
        "passed":            len(failing) == 0,
        "failing_criterion": failing[0] if failing else None,
        "all_failing":       failing,
        "thresholds": {
            "min_trades":   min_trades,
            "min_pf":       min_pf,
            "min_mc_rate":  min_mc_rate,
        },
    }


# ---------------------------------------------------------------------------
# Streak analysis
# ---------------------------------------------------------------------------

def consecutive_losing_trade_streaks(
    pnl_series: Sequence[float],
) -> tuple[int, float]:
    """
    Compute the maximum and mean length of consecutive losing trade streaks.

    A losing streak is a run of consecutive trades where net_pnl < 0.
    Breakeven trades (net_pnl == 0) end a streak.

    Parameters
    ----------
    pnl_series : sequence of float
        Per-trade net P&L values.

    Returns
    -------
    tuple[int, float]
        (max_streak_length, mean_streak_length)
        Both are 0 if there are no losing streaks.
    """
    arr = np.asarray(pnl_series, dtype=float)
    if arr.size == 0:
        return 0, 0.0

    runs: list[int] = []
    run = 0
    for is_loss in arr < 0.0:
        if is_loss:
            run += 1
        elif run > 0:
            runs.append(run)
            run = 0
    if run > 0:
        runs.append(run)

    if not runs:
        return 0, 0.0

    return int(max(runs)), float(np.mean(runs))


# ---------------------------------------------------------------------------
# Atomic write helper
# ---------------------------------------------------------------------------

def _json_safe(x: Any) -> Any:
    """Convert inf/NaN floats to JSON-serializable values."""
    if not isinstance(x, float):
        return x
    if math.isnan(x):
        return None
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    return x


def _sanitize_json(obj: Any) -> Any:
    """Recursively sanitize a nested dict/list for JSON serialization."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        return _json_safe(obj)
    return obj


def _atomic_write(path: str | Path, content: str) -> None:
    """Write content to path atomically (write to .tmp, then os.replace)."""
    path = str(path)
    dir_ = os.path.dirname(os.path.abspath(path))
    os.makedirs(dir_, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dir_, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(content)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# JSON report
# ---------------------------------------------------------------------------

def emit_json_report(
    strategies: list[dict],
    partition: str,
    output_path: str | Path,
    mc_seed: int = 42,
    min_trades: int = DEFAULT_MIN_TRADES,
    min_pf: float = DEFAULT_MIN_PF,
    min_mc_rate: float = DEFAULT_MIN_MC_RATE,
) -> None:
    """
    Write a structured JSON results report.

    Parameters
    ----------
    strategies : list[dict]
        One dict per strategy. Each must contain at minimum:
        name, n_trades, gross_pnl, net_pnl, profit_factor,
        mc_pass_rate, mc_median_days, gate_result.
    partition : str
        The partition being reported (e.g. "training", "validation", "test").
    output_path : str or Path
        Destination file path for the JSON report.
    mc_seed : int
        Monte Carlo seed used (recorded in report metadata).
    min_trades, min_pf, min_mc_rate : float
        Gate thresholds to record in the report header.
    """
    report_raw = {
        "framework":  "nexus-quant-research",
        "partition":  partition,
        "mc_seed":    mc_seed,
        "generated":  datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "gate_thresholds": {
            "min_trades":      min_trades,
            "min_profit_factor": min_pf,
            "min_apex_mc_pass_rate": min_mc_rate,
        },
        "strategies": strategies,
    }
    report = _sanitize_json(report_raw)
    content = json.dumps(report, indent=2, default=str)
    _atomic_write(output_path, content)


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def emit_markdown_report(
    strategies: list[dict],
    partition: str,
    output_path: str | Path,
    mc_seed: int = 42,
    min_trades: int = DEFAULT_MIN_TRADES,
    min_pf: float = DEFAULT_MIN_PF,
    min_mc_rate: float = DEFAULT_MIN_MC_RATE,
) -> None:
    """
    Write a human-readable Markdown results report.

    Parameters
    ----------
    strategies : list[dict]
        Same format as emit_json_report().
    partition : str
        Partition label.
    output_path : str or Path
        Destination .md file path.
    mc_seed, min_trades, min_pf, min_mc_rate : same as emit_json_report()
    """
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Nexus Quant Research — Results Report",
        "",
        f"**Partition:** {partition}  ",
        f"**MC seed:** {mc_seed}  ",
        f"**Generated:** {now}",
        "",
        "## Gate Thresholds",
        "| Criterion | Threshold |",
        "|-----------|-----------|",
        f"| n_trades | >= {min_trades} |",
        f"| profit_factor (post-cost) | >= {min_pf} |",
        f"| Apex MC pass rate | >= {min_mc_rate * 100:.0f}% |",
        "",
        "## Strategy Results",
        "",
    ]

    for s in strategies:
        gate = s.get("gate_result", {})
        status = "PASS" if gate.get("passed") else "FAIL"
        lines += [
            f"### {s.get('name', 'Unknown')}",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| n_trades | {s.get('n_trades', 'N/A')} |",
            f"| gross_pnl | ${s.get('gross_pnl', 0):,.2f} |",
            f"| net_pnl | ${s.get('net_pnl', 0):,.2f} |",
            f"| profit_factor (net) | {s.get('profit_factor', 0):.4f} |",
            f"| win_rate | {s.get('win_rate', 0) * 100:.1f}% |",
            f"| Apex MC pass rate | {s.get('mc_pass_rate', 0) * 100:.1f}% |",
            f"| Apex MC median days | {s.get('mc_median_days', 'N/A')} |",
            f"| Gate result | **{status}** |",
        ]
        if not gate.get("passed"):
            fc = gate.get("failing_criterion", "unknown")
            lines.append(f"| Failing criterion | {fc} |")
        lines.append("")

    _atomic_write(output_path, "\n".join(lines))
