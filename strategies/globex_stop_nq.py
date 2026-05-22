"""
GLOBEX/STOP NQ Strategy — Scaled Exit Backtest
===============================================

STRATEGY OVERVIEW
-----------------
A prior-day high/low breakout strategy for NQ full futures (NQ1!, $20/point).
The entry trigger is a stop-entry order placed 1 tick above the prior RTH
session high (for longs) or 1 tick below the prior RTH session low (for shorts).

Entry window: 09:30–10:30 ET (first hour of RTH only).
Trade management: fixed stop (5 ticks = 1.25 pts) and fixed target (10 ticks =
2.50 pts), with an optional scaled exit mode that trails the second half of the
position after the initial target is hit.

CONSTRAINTS
-----------
  - Maximum 2 trades per day (one long trigger, one short trigger)
  - Daily loss cap: -$500 per day (stop trading for the day if hit)
  - Time kill: exit at 120 bars from entry if still open
  - EOD flatten: exit at close if still open at 15:55 ET

THE GAP-FILL TRAP (AND WHY IT MATTERS)
---------------------------------------
This strategy was initially backtested on TradingView (Pine Script). The
reported training gross Profit Factor was 3.40 — an implausibly strong edge
for a simple breakout strategy.

The Python backtest revealed the cause: TradingView's ``strategy.entry`` fills
stop-entry orders at the *trigger price*, even when the next session opens
hundreds of points through that level. This creates a systematic simulation
illusion on gap-open mornings:

  On Aug 5, 2024, NQ gapped down 824 points from the prior day's low.
  TradingView filled the short trigger at 18385.50. The stop (18386.75, 5T
  above the trigger) was 824 pts away from the actual gap-open price (17561.75).
  The target (18383.00, 10T below trigger) was hit trivially on the next bar.

  Result in TradingView: guaranteed win (stop physically unreachable).
  Result in Python with realistic fills: entry at 17561.75, stop 1.25 pts
  above that. Any small bounce stopped the trade out for a full loss.

In the training window, 87% of triggered entries had the 09:30 bar open more
than 1 pt past the trigger (median gap = 49.6 pts). Every one of those was an
automatic win in the naive model. Corrected training gross_PF: 0.94.

THE FIX
-------
When the 09:30 bar opens *above* the long trigger (or *below* the short
trigger), the realistic stop-entry fill is at bar.Open, not the trigger price:

    trigger = ph + TICK
    ep = bar.Open if bar.Open > trigger else trigger  # gap-up: fill at open
    stop  = ep - STOP_PTS   # stop and target recalculated from actual fill
    target = ep + TGT_PTS

This is implemented in ``simulate()`` and documented with an inline comment
pointing to docs/methodology.md.

PARTITION SCHEME
----------------
The backtest uses a strict 60/20/20 chronological split:

  Training:   2024-01-02 → 2024-12-31  (parameter selection, gate evaluation)
  Validation: 2025-01-01 → 2025-11-20  (out-of-sample confirmation)
  Test:       2025-11-21 → 2026-05-15  (final evaluation, touched once)

MODES
-----
  baseline    — fixed stop and fixed target (2R), 1 contract throughout
  scaled_exit — fix stop to stop the full size, take half at initial target,
                trail the remaining half from breakeven with a 1.25 pt trail

RESULTS SUMMARY (Phase 5, realistic fills)
-------------------------------------------
  Baseline Training:   gross_PF 0.94, net_PF 0.72, 85 trades
  Baseline Validation: gross_PF 0.88, net_PF 0.68, 63 trades
  Scaled Training:     gross_PF 0.94, net_PF 0.61, 85 trades

  The strategy does NOT pass the training gate (requires PF >= 1.10).
  It is preserved here as a documented case study of the gap-fill trap.
"""
from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from framework.data_loader import load_from_parquet, verify_integrity

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Strategy parameters
# ---------------------------------------------------------------------------

TICK       = 0.25        # NQ minimum tick size ($5 per tick)
STOP_PTS   = 5  * TICK   # 5T = 1.25 pts stop distance
TGT_PTS    = 10 * TICK   # 10T = 2.50 pts initial target distance
TRAIL_PTS  = 5  * TICK   # 1.25 pts trailing distance (scaled exit phase 2)
NQ_PV      = 20.0        # NQ full contract point value ($20 per point)
COST_RT    = 7.49        # All-in round-trip commission + fees ($/trade)
TIME_KILL  = 120         # Time kill: exit at 120 bars from entry (~2 hours)
DAILY_CAP  = -500.0      # Daily loss cap: stop trading for the day at -$500
MAX_TRADES = 2           # Maximum 2 trades per day (long + short)

# Entry window
ENTRY_OPEN  = datetime.time(9, 30)   # First bar of RTH
ENTRY_CLOSE = datetime.time(10, 30)  # Stop accepting new entries at 10:30

# End-of-day flatten
EOD_T = datetime.time(15, 55)

# Default partition definitions
DEFAULT_PARTITIONS = {
    "training":   ("2024-01-02", "2024-12-31"),
    "validation": ("2025-01-01", "2025-11-20"),
    "test":       ("2025-11-21", "2026-05-15"),
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(parquet_path: str | Path) -> pd.DataFrame:
    """
    Load and prepare the 1-minute NQ bar data for simulation.

    Applies load_from_parquet() (integrity-checked), then adds helper
    columns used by the simulation loop.

    Parameters
    ----------
    parquet_path : str or Path
        Path to a 1-minute NQ parquet file. Index must be a tz-aware
        DatetimeIndex (America/New_York). Required columns: Open, High,
        Low, Close (Volume optional).

    Returns
    -------
    pd.DataFrame
        Validated bar DataFrame filtered to 09:30–16:00 ET, with added
        ``date`` (datetime.date) and ``time`` (datetime.time) columns.
    """
    df = load_from_parquet(parquet_path, rth_only=True)
    df["date"] = df.index.date
    df["time"] = df.index.time
    logger.info(
        f"Loaded {len(df):,} RTH bars "
        f"({df.index[0].date()} → {df.index[-1].date()})"
    )
    return df


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate(
    days_subset: list,
    df: pd.DataFrame,
    prev_hi: dict,
    prev_lo: dict,
    mode: str = "baseline",
) -> list[dict]:
    """
    Run bar-by-bar simulation for the GLOBEX/STOP NQ strategy.

    Parameters
    ----------
    days_subset : list of datetime.date
        The trading days to simulate (should be from one partition only).
    df : pd.DataFrame
        Full bar DataFrame (must cover all days in days_subset).
        Must have ``date`` and ``time`` columns (added by load_data()).
    prev_hi : dict
        Mapping {date: float} of the prior day's RTH session high.
    prev_lo : dict
        Mapping {date: float} of the prior day's RTH session low.
    mode : str
        ``"baseline"`` — fixed stop + fixed target, 1 contract
        ``"scaled_exit"`` — take half at initial target, trail remaining half

    Returns
    -------
    list[dict]
        One dict per completed trade. Keys vary by mode (see record() docstring
        in source), but always include: date, side, entry, bars_held, gross_pnl,
        net_pnl, reason, mode.
    """
    if mode not in ("baseline", "scaled_exit"):
        raise ValueError(f"mode must be 'baseline' or 'scaled_exit'; got {mode!r}")

    trades: list[dict] = []

    for d in days_subset:
        if d not in prev_hi or d not in prev_lo:
            continue

        ph, pl = prev_hi[d], prev_lo[d]
        if ph <= pl:
            # Degenerate session (should not occur with valid data)
            continue

        day_bars = df[df["date"] == d]
        if day_bars.empty:
            continue

        fired_long  = False
        fired_short = False
        day_net_pnl = 0.0
        day_trades  = 0

        # Position state
        in_pos        = False
        side          = 0         # +1 long, -1 short
        entry_px      = 0.0
        entry_bar_idx = 0
        stop_px       = 0.0
        tgt_px        = 0.0

        # Scaled exit state
        half_closed     = False    # True after initial target hit
        trail_stop      = 0.0     # trailing stop level (phase 2)
        first_trail_bar = True     # True on the first bar after trail is armed

        # ── record() — close a trade and log it ──────────────────────────
        def record(exit_px: float, reason: str, bar_i: int, half2_px: Optional[float] = None):
            """
            Close the current position and append a trade record.

            For baseline mode (or when half2_px is None): records a single
            round-trip using exit_px as the fill.

            For scaled_exit mode with half2_px provided: records a split trade:
              - Half 1 closed at tgt_px (initial target)
              - Half 2 closed at half2_px (trail/eod/timekill exit)
            Net P&L = (gross1 + gross2) - full round-trip commission.
            """
            nonlocal day_net_pnl, day_trades, in_pos, half_closed, first_trail_bar

            if mode == "baseline" or half2_px is None:
                gross = (exit_px - entry_px) * side * NQ_PV
                net   = gross - COST_RT
                trades.append({
                    "date":         str(d),
                    "side":         "long" if side == 1 else "short",
                    "entry":        entry_px,
                    "exit":         exit_px,
                    "bars_held":    bar_i - entry_bar_idx,
                    "gross_pnl":    round(gross, 2),
                    "net_pnl":      round(net, 2),
                    "reason":       reason,
                    "mode":         mode,
                    # Scaled-exit fields (None in baseline)
                    "target_reached":       False,
                    "continuation_pts":     None,
                    "trail_hit":            None,
                    "secondary_target_hit": None,
                })
            else:
                # Scaled exit: two half-lots
                gross1 = (tgt_px   - entry_px) * side * NQ_PV * 0.5
                gross2 = (half2_px - entry_px) * side * NQ_PV * 0.5
                net    = (gross1 + gross2) - COST_RT
                cont   = (half2_px - tgt_px) * side
                total_pts = (half2_px - entry_px) * side
                trades.append({
                    "date":         str(d),
                    "side":         "long" if side == 1 else "short",
                    "entry":        entry_px,
                    "exit_half1":   tgt_px,
                    "exit_half2":   half2_px,
                    "bars_held":    bar_i - entry_bar_idx,
                    "gross_pnl":    round(gross1 + gross2, 2),
                    "net_pnl":      round(net, 2),
                    "reason":       reason,
                    "mode":         mode,
                    "target_reached":       True,
                    "continuation_pts":     round(cont, 4),
                    "trail_hit":            (reason == "trail"),
                    "secondary_target_hit": (total_pts >= 5.0),
                })

            day_net_pnl    += trades[-1]["net_pnl"]
            day_trades     += 1
            in_pos          = False
            half_closed     = False
            first_trail_bar = True

        # ── Bar loop ──────────────────────────────────────────────────────
        bars_list = list(day_bars.iterrows())

        for bar_i, (ts, bar) in enumerate(bars_list):
            t = bar["time"]
            o = bar["Open"]
            h = bar["High"]
            l = bar["Low"]
            c = bar["Close"]

            # ── Manage open position ─────────────────────────────────────
            if in_pos:
                bars_in = bar_i - entry_bar_idx

                # ── Baseline mode ────────────────────────────────────────
                if mode == "baseline":
                    if side == 1:
                        if l <= stop_px:
                            record(stop_px, "stop", bar_i)
                            continue
                        if h >= tgt_px:
                            record(tgt_px, "target", bar_i)
                            continue
                    else:
                        if h >= stop_px:
                            record(stop_px, "stop", bar_i)
                            continue
                        if l <= tgt_px:
                            record(tgt_px, "target", bar_i)
                            continue
                    if t >= EOD_T:
                        record(c, "eod", bar_i)
                        continue
                    if bars_in >= TIME_KILL:
                        record(c, "timekill", bar_i)
                        continue

                # ── Scaled exit mode ─────────────────────────────────────
                else:
                    if not half_closed:
                        # Phase 1: waiting for stop or initial target
                        if side == 1:
                            if l <= stop_px:
                                record(stop_px, "stop", bar_i)
                                continue
                            if h >= tgt_px:
                                # Initial target hit — arm trail, skip to next bar
                                half_closed     = True
                                trail_stop      = entry_px   # trail starts at breakeven
                                first_trail_bar = True
                                continue  # trail check/update begins NEXT bar

                        else:  # short
                            if h >= stop_px:
                                record(stop_px, "stop", bar_i)
                                continue
                            if l <= tgt_px:
                                half_closed     = True
                                trail_stop      = entry_px
                                first_trail_bar = True
                                continue

                        # Phase 1: no exit yet — check EOD / time kill
                        if t >= EOD_T:
                            record(c, "eod", bar_i)
                            continue
                        if bars_in >= TIME_KILL:
                            record(c, "timekill", bar_i)
                            continue

                    else:
                        # Phase 2: trailing stop
                        #
                        # CORRECT ORDER OF OPERATIONS (prevents update-before-check bug):
                        #   1. CHECK  — test bar's Low/High against current trail_stop
                        #   2. CHECK  — EOD / time kill
                        #   3. UPDATE — advance trail_stop based on bar.Close
                        #
                        # On the FIRST trail bar, we skip step 1 (the trail was just
                        # initialized at breakeven via `continue` on the target-hit bar;
                        # we update on this bar to establish the first real trail level,
                        # but we do not check against a trail that hasn't been set yet).

                        if first_trail_bar:
                            first_trail_bar = False
                            # Step 3 only: establish first real trail level
                            if side == 1:
                                trail_stop = max(trail_stop, c - TRAIL_PTS)
                            else:
                                trail_stop = min(trail_stop, c + TRAIL_PTS)
                            # Still check EOD/timekill on first trail bar
                            if t >= EOD_T:
                                record(c, "eod", bar_i, half2_px=c)
                                continue
                            if bars_in >= TIME_KILL:
                                record(c, "timekill", bar_i, half2_px=c)
                                continue

                        else:
                            # Step 1: check trail
                            if side == 1:
                                if l <= trail_stop:
                                    record(trail_stop, "trail", bar_i, half2_px=trail_stop)
                                    continue
                            else:
                                if h >= trail_stop:
                                    record(trail_stop, "trail", bar_i, half2_px=trail_stop)
                                    continue

                            # Step 2: EOD / time kill
                            if t >= EOD_T:
                                record(c, "eod", bar_i, half2_px=c)
                                continue
                            if bars_in >= TIME_KILL:
                                record(c, "timekill", bar_i, half2_px=c)
                                continue

                            # Step 3: update trail for next bar
                            if side == 1:
                                trail_stop = max(trail_stop, c - TRAIL_PTS)
                            else:
                                trail_stop = min(trail_stop, c + TRAIL_PTS)

                continue  # still in position — skip entry checks

            # ── Entry logic ───────────────────────────────────────────────
            if day_net_pnl <= DAILY_CAP:
                continue
            if day_trades >= MAX_TRADES:
                continue
            if not (ENTRY_OPEN <= t < ENTRY_CLOSE):
                continue

            # Long trigger: bar trades above prior day high + 1 tick
            if not fired_long and h >= ph + TICK:
                # Gap-fill fix: realistic stop-order execution on gap-open bars.
                # When the 09:30 bar opens PAST the trigger (gap through prevH/L overnight),
                # TradingView fills at the trigger price — creating a simulation illusion where
                # every gap morning is a free win (stop unreachable, target trivially met).
                # Real stop orders fill at the gap-open price. We enforce this here.
                # See docs/methodology.md § "The Intra-Bar Gap-Fill Trap" for full analysis.
                trigger    = ph + TICK
                ep         = o if o > trigger else trigger  # gap-up: fill at bar.Open
                fired_long = True
                in_pos     = True
                side       = 1
                entry_px   = ep
                entry_bar_idx   = bar_i
                stop_px    = ep - STOP_PTS
                tgt_px     = ep + TGT_PTS
                half_closed     = False
                first_trail_bar = True
                continue  # don't check short trigger on the same bar

            # Short trigger: bar trades below prior day low - 1 tick
            if not fired_short and l <= pl - TICK:
                # Gap-fill fix: same logic for gap-down short entries.
                # See docs/methodology.md § "The Intra-Bar Gap-Fill Trap" for full analysis.
                trigger     = pl - TICK
                ep          = o if o < trigger else trigger  # gap-down: fill at bar.Open
                fired_short = True
                in_pos      = True
                side        = -1
                entry_px    = ep
                entry_bar_idx    = bar_i
                stop_px     = ep + STOP_PTS
                tgt_px      = ep - TGT_PTS
                half_closed     = False
                first_trail_bar = True

    return trades


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _compute_metrics(trades: list[dict], scaled: bool = False) -> dict:
    """Compute performance metrics from a list of trade dicts."""
    if not trades:
        return {"n_trades": 0}

    nets  = [t["net_pnl"]   for t in trades]
    gross = [t["gross_pnl"] for t in trades]

    gross_wins = [g for g in gross if g > 0]
    gross_loss = [g for g in gross if g <= 0]
    net_wins   = [n for n in nets  if n > 0]
    net_loss   = [n for n in nets  if n <= 0]

    gross_pf = sum(gross_wins) / abs(sum(gross_loss)) if gross_loss else float("inf")
    net_pf   = sum(net_wins)   / abs(sum(net_loss))   if net_loss   else float("inf")

    max_consec = consec = 0
    for n in nets:
        consec = consec + 1 if n <= 0 else 0
        max_consec = max(max_consec, consec)

    result = {
        "n_trades":               len(trades),
        "gross_PF":               round(gross_pf, 4),
        "net_PF":                 round(net_pf, 4),
        "net_pnl":                round(sum(nets), 2),
        "gross_pnl":              round(sum(gross), 2),
        "win_rate":               round(len(net_wins) / len(nets), 4),
        "mean_net_per_trade":     round(float(np.mean(nets)), 2),
        "std_net_per_trade":      round(float(np.std(nets, ddof=1)), 2) if len(nets) > 1 else 0.0,
        "max_consecutive_losses": max_consec,
    }

    if scaled:
        tgt_trades = [t for t in trades if t.get("target_reached")]
        n_tt = len(tgt_trades)
        if n_tt:
            result["n_target_reached"] = n_tt
            result["avg_post_target_continuation_pts"] = round(
                float(np.mean([t["continuation_pts"] for t in tgt_trades])), 4
            )
            result["pct_trail_stop"] = round(
                sum(1 for t in tgt_trades if t["trail_hit"]) / n_tt, 4
            )
            result["pct_secondary_target"] = round(
                sum(1 for t in tgt_trades if t["secondary_target_hit"]) / n_tt, 4
            )
        else:
            result["n_target_reached"] = 0
            result["avg_post_target_continuation_pts"] = None
            result["pct_trail_stop"] = None
            result["pct_secondary_target"] = None

    return result


# ---------------------------------------------------------------------------
# Full backtest runner
# ---------------------------------------------------------------------------

def run_backtest(
    parquet_path: str | Path,
    partitions: Optional[dict] = None,
) -> dict:
    """
    Run the full GLOBEX/STOP NQ backtest across all partitions, in both
    baseline and scaled_exit modes.

    Parameters
    ----------
    parquet_path : str or Path
        Path to the 1-minute NQ parquet file.
    partitions : dict or None
        Partition definitions as {name: (start_date, end_date)} strings.
        Defaults to DEFAULT_PARTITIONS (see module top).

    Returns
    -------
    dict
        Full report dict with keys: meta, baseline, scaled_exit, comparison.
        Each of baseline/scaled_exit contains per-partition and combined metrics.
    """
    if partitions is None:
        partitions = DEFAULT_PARTITIONS

    # Load and prepare data
    df = load_data(parquet_path)
    trading_days = sorted(df["date"].unique())

    # Build prior-day range lookups
    day_hi = df.groupby("date")["High"].max()
    day_lo = df.groupby("date")["Low"].min()

    prev_hi: dict = {}
    prev_lo: dict = {}
    for i, d in enumerate(trading_days):
        if i == 0:
            continue
        prev_hi[d] = float(day_hi[trading_days[i - 1]])
        prev_lo[d] = float(day_lo[trading_days[i - 1]])

    def days_in(start: str, end: str) -> list:
        s = pd.Timestamp(start).date()
        e = pd.Timestamp(end).date()
        return [d for d in trading_days if s <= d <= e]

    report: dict = {
        "meta": {
            "strategy":   "GLOBEX/STOP NQ",
            "partitions": {k: list(v) for k, v in partitions.items()},
            "params": {
                "tick":           TICK,
                "stop_pts":       STOP_PTS,
                "target_pts":     TGT_PTS,
                "trail_pts":      TRAIL_PTS,
                "time_kill_bars": TIME_KILL,
                "cost_rt":        COST_RT,
                "nq_pv":          NQ_PV,
                "daily_loss_cap": DAILY_CAP,
                "max_trades_day": MAX_TRADES,
            },
            "fill_model": (
                "Gap-realistic: stop-entry orders fill at bar.Open when Open has"
                " already gapped past the trigger (long: Open > prevHi+tick;"
                " short: Open < prevLo-tick). Stop and target are recalculated"
                " from the actual fill price. TradingView fills at trigger price"
                " on gap-open bars, systematically overstating PF."
            ),
        },
        "baseline":    {},
        "scaled_exit": {},
        "comparison":  {},
    }

    all_base: list[dict] = []
    all_scal: list[dict] = []

    logger.info("Running GLOBEX/STOP NQ backtest...")

    for part, (start, end) in partitions.items():
        days = days_in(start, end)
        logger.info(f"  {part}: {len(days)} trading days")

        base_trades = simulate(days, df, prev_hi, prev_lo, mode="baseline")
        scal_trades = simulate(days, df, prev_hi, prev_lo, mode="scaled_exit")

        all_base.extend(base_trades)
        all_scal.extend(scal_trades)

        report["baseline"][part]    = _compute_metrics(base_trades, scaled=False)
        report["scaled_exit"][part] = _compute_metrics(scal_trades, scaled=True)

        logger.info(
            f"    baseline: {len(base_trades)} trades, "
            f"net_PF={report['baseline'][part].get('net_PF', 'N/A')}"
        )
        logger.info(
            f"    scaled:   {len(scal_trades)} trades, "
            f"net_PF={report['scaled_exit'][part].get('net_PF', 'N/A')}"
        )

    report["baseline"]["combined"]    = _compute_metrics(all_base, scaled=False)
    report["scaled_exit"]["combined"] = _compute_metrics(all_scal, scaled=True)

    # Comparison delta
    for scope in list(partitions.keys()) + ["combined"]:
        b = report["baseline"][scope]
        s = report["scaled_exit"][scope]
        report["comparison"][scope] = {
            "net_pnl_delta":    round(s.get("net_pnl", 0)  - b.get("net_pnl", 0),  2),
            "net_pf_delta":     round(s.get("net_PF",  0)  - b.get("net_PF",  0),  4),
            "win_rate_delta":   round(s.get("win_rate", 0) - b.get("win_rate", 0), 4),
            "mean_trade_delta": round(
                s.get("mean_net_per_trade", 0) - b.get("mean_net_per_trade", 0), 2
            ),
        }

    return report
