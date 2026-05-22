"""
Nexus Quant Research — Apex Trader Funding Challenge Simulator
==============================================================
Standalone implementation of the Apex Trader Funding (ATF) evaluation account
rules. No external project dependencies — everything is self-contained.

Rules modeled (based on the $50,000 evaluation account):
  - Profit target:       $3,000 above starting balance
  - Max daily loss:      $1,000 (hard intraday drawdown limit; resets daily)
  - Max overall DD:      $2,000 trailing drawdown from the highest balance ever
                         reached (the "trailing max drawdown" rule)
  - Min trading days:    10 (must trade on at least 10 distinct calendar days)
  - Max trading days:    30 (must hit target within 30 days or the attempt fails)

IMPORTANT NOTES:
  - These rules reflect the general structure of Apex evaluation accounts as
    understood at the time of implementation. Always verify current rules on
    the Apex Trader Funding website before making trading decisions.
  - The max_daily_loss threshold is applied as a hard floor: if the end-of-day
    P&L for any single day is worse than -max_daily_loss, the attempt fails.
  - The trailing drawdown tracks the *highest balance ever reached* and fails
    the attempt if the current balance drops more than max_overall_drawdown
    below that peak.

Usage
-----
    from framework.apex_sim import ApexConfig, ApexSimulator, run_apex_mc

    cfg = ApexConfig()  # 50k / 3k / 1k / 2k defaults
    sim = ApexSimulator(cfg)

    # Single chronological run:
    result = sim.run(daily_pnls=[450.0, -200.0, 300.0, ...])
    print(result.passed, result.days_to_target)

    # Bootstrap Monte Carlo over 1000 shuffled orderings:
    mc = run_apex_mc(daily_pnls, n=1000, seed=42)
    print(f"MC pass rate: {mc['pass_rate']:.1%}")
"""
from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class ApexConfig:
    """
    Parameters for an Apex Trader Funding evaluation account.

    All dollar amounts are in USD.

    Attributes
    ----------
    account_size : float
        Starting account balance (default $50,000).
    profit_target : float
        Dollar amount above account_size required to pass (default $3,000).
    max_daily_loss : float
        Maximum allowable single-day loss before the attempt is failed
        (default $1,000 — represents 2% of a $50k account).
    max_overall_drawdown : float
        Maximum trailing drawdown from the peak balance reached during the
        attempt (default $2,000). The attempt fails if balance ever drops
        more than this amount below the running peak.
    min_trading_days : int
        Minimum number of calendar days on which at least one trade must
        occur before the profit target can be claimed (default 10).
    max_trading_days : int
        Maximum number of days allowed to hit the profit target (default 30).
        Exceeding this results in a failed attempt.
    """
    account_size: float = 50_000.0
    profit_target: float = 3_000.0
    max_daily_loss: float = 1_000.0
    max_overall_drawdown: float = 2_000.0
    min_trading_days: int = 10
    max_trading_days: int = 30


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ApexSimResult:
    """
    Result of a single Apex challenge simulation run.

    Attributes
    ----------
    passed : bool
        True if the account hit the profit target within the allowed days,
        without violating the daily loss or trailing drawdown rules.
    days_to_target : int or None
        Number of trading days elapsed when the profit target was reached.
        None if the attempt failed before reaching the target.
    final_balance : float
        Account balance at the end of the simulation (or at the point of
        failure/success).
    max_drawdown : float
        The worst (deepest) peak-to-trough drawdown observed during the run,
        expressed as a positive dollar amount.
    breach_reason : str or None
        Human-readable description of why the attempt failed, if applicable.
        None if the attempt passed.
    days_traded : int
        Number of distinct trading days on which a P&L was recorded.
    """
    passed: bool
    days_to_target: Optional[int]
    final_balance: float
    max_drawdown: float
    breach_reason: Optional[str]
    days_traded: int = 0


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class ApexSimulator:
    """
    Simulates an Apex Trader Funding evaluation attempt.

    Parameters
    ----------
    config : ApexConfig
        Challenge parameters. Uses default 50k/3k account if not provided.
    """

    def __init__(self, config: Optional[ApexConfig] = None):
        self.cfg = config or ApexConfig()

    def run(self, daily_pnls: list[float]) -> ApexSimResult:
        """
        Simulate the evaluation attempt against the provided daily P&L sequence.

        The simulation proceeds day-by-day:
          1. Apply the day's P&L to the balance.
          2. Check for a daily loss breach (single day > max_daily_loss).
          3. Check for a trailing drawdown breach (balance < peak - max_dd).
          4. Check whether the profit target has been reached.
          5. After min_trading_days, allow the pass condition to trigger.
          6. After max_trading_days, force a failure.

        Parameters
        ----------
        daily_pnls : list[float]
            Ordered sequence of daily net P&L values (post-cost, in dollars).
            Each element represents one trading day.

        Returns
        -------
        ApexSimResult
        """
        cfg = self.cfg
        balance = cfg.account_size
        peak_balance = cfg.account_size
        worst_drawdown = 0.0
        days_traded = 0

        pass_balance = cfg.account_size + cfg.profit_target
        floor_from_start = cfg.account_size - cfg.max_overall_drawdown

        for day_idx, pnl in enumerate(daily_pnls):
            days_traded += 1

            # Apply P&L
            balance += pnl

            # Update peak and trailing drawdown
            peak_balance = max(peak_balance, balance)
            current_drawdown = peak_balance - balance
            worst_drawdown = max(worst_drawdown, current_drawdown)

            # Check 1: single-day loss breach
            if pnl < -cfg.max_daily_loss:
                return ApexSimResult(
                    passed=False,
                    days_to_target=None,
                    final_balance=balance,
                    max_drawdown=worst_drawdown,
                    breach_reason=(
                        f"Daily loss breach on day {day_idx + 1}: "
                        f"${pnl:,.2f} exceeds -${cfg.max_daily_loss:,.0f} limit"
                    ),
                    days_traded=days_traded,
                )

            # Check 2: trailing drawdown breach
            # The drawdown is from the peak balance ever achieved, not from start.
            # Additionally, the trailing drawdown floor can never go above account_size
            # (Apex rule: the floor is locked once balance reaches account_size + profit_target).
            trailing_floor = peak_balance - cfg.max_overall_drawdown
            if balance < trailing_floor:
                return ApexSimResult(
                    passed=False,
                    days_to_target=None,
                    final_balance=balance,
                    max_drawdown=worst_drawdown,
                    breach_reason=(
                        f"Trailing drawdown breach on day {day_idx + 1}: "
                        f"balance ${balance:,.2f} < floor ${trailing_floor:,.2f} "
                        f"(peak was ${peak_balance:,.2f})"
                    ),
                    days_traded=days_traded,
                )

            # Check 3: profit target reached (only after min_trading_days)
            if balance >= pass_balance and days_traded >= cfg.min_trading_days:
                return ApexSimResult(
                    passed=True,
                    days_to_target=days_traded,
                    final_balance=balance,
                    max_drawdown=worst_drawdown,
                    breach_reason=None,
                    days_traded=days_traded,
                )

            # Check 4: exceeded max trading days
            if days_traded >= cfg.max_trading_days:
                return ApexSimResult(
                    passed=False,
                    days_to_target=None,
                    final_balance=balance,
                    max_drawdown=worst_drawdown,
                    breach_reason=(
                        f"Exceeded max trading days ({cfg.max_trading_days}): "
                        f"balance ${balance:,.2f} vs target ${pass_balance:,.2f}"
                    ),
                    days_traded=days_traded,
                )

        # Ran out of days without passing
        return ApexSimResult(
            passed=False,
            days_to_target=None,
            final_balance=balance,
            max_drawdown=worst_drawdown,
            breach_reason=(
                f"Insufficient P&L after {days_traded} days: "
                f"balance ${balance:,.2f} vs target ${pass_balance:,.2f}"
            ),
            days_traded=days_traded,
        )


# ---------------------------------------------------------------------------
# Monte Carlo bootstrap
# ---------------------------------------------------------------------------

def run_apex_mc(
    daily_pnls: list[float],
    n: int = 1000,
    seed: int = 42,
    cfg: Optional[ApexConfig] = None,
) -> dict:
    """
    Bootstrap Monte Carlo simulation over n random orderings of daily_pnls.

    The chronological order of daily P&Ls matters for drawdown calculation
    (a string of losses early vs late in the sequence has different impact on
    the trailing drawdown rule). The MC bootstrap explores this uncertainty by
    shuffling the same P&L pool 1000 times and recording the pass rate.

    A pass rate of 60%+ suggests the strategy is robust to ordering variation.
    A pass rate below 50% indicates significant path-dependent risk — the
    strategy may pass on the "best" ordering but fail on average.

    Parameters
    ----------
    daily_pnls : list[float]
        Daily net P&L values (post-cost, in dollars).
    n : int
        Number of Monte Carlo paths to simulate (default 1000).
    seed : int
        Random seed for reproducibility (default 42).
    cfg : ApexConfig or None
        Challenge configuration. Uses default 50k/3k account if None.

    Returns
    -------
    dict with keys:
        pass_rate           : float  — fraction of paths that passed [0.0, 1.0]
        median_days_to_pass : float or None — median days-to-target across
                              passing paths; None if no paths passed
        mean_days_to_pass   : float or None — mean days-to-target (passing only)
        n_passed            : int    — number of paths that passed
        n_paths             : int    — total paths simulated
        seed                : int    — the seed used
        max_drawdown_p50    : float  — median max drawdown across all paths
        max_drawdown_p95    : float  — 95th-percentile max drawdown (tail risk)
    """
    if cfg is None:
        cfg = ApexConfig()

    simulator = ApexSimulator(cfg)
    rng = random.Random(seed)

    n_passed = 0
    days_to_pass_list: list[int] = []
    max_drawdowns: list[float] = []

    for _ in range(n):
        shuffled = list(daily_pnls)
        rng.shuffle(shuffled)
        result = simulator.run(shuffled)
        max_drawdowns.append(result.max_drawdown)
        if result.passed:
            n_passed += 1
            if result.days_to_target is not None:
                days_to_pass_list.append(result.days_to_target)

    pass_rate = n_passed / n

    if days_to_pass_list:
        median_days = statistics.median(days_to_pass_list)
        mean_days = statistics.mean(days_to_pass_list)
    else:
        median_days = None
        mean_days = None

    # Drawdown percentiles
    sorted_dd = sorted(max_drawdowns)
    p50_idx = int(0.50 * len(sorted_dd))
    p95_idx = int(0.95 * len(sorted_dd))
    dd_p50 = sorted_dd[min(p50_idx, len(sorted_dd) - 1)]
    dd_p95 = sorted_dd[min(p95_idx, len(sorted_dd) - 1)]

    return {
        "pass_rate":            pass_rate,
        "median_days_to_pass":  median_days,
        "mean_days_to_pass":    mean_days,
        "n_passed":             n_passed,
        "n_paths":              n,
        "seed":                 seed,
        "max_drawdown_p50":     round(dd_p50, 2),
        "max_drawdown_p95":     round(dd_p95, 2),
    }
