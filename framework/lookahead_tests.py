"""
Nexus Quant Research — Lookahead Bias and Data Integrity Tests
==============================================================
Pytest test suite covering:

  1. test_no_lookahead_rolling_stats   — rolling feature shift(1) excludes current bar
  2. test_duplicate_index_rejected     — verify_integrity catches duplicate timestamps
  3. test_tz_naive_index_rejected      — verify_integrity catches tz-naive index
  4. test_guard_train_rejects_validation_dates — TestDataGuard enforcement
  5. test_gap_fill_trap                — documents the TradingView gap-fill illusion

Run with:
    pytest framework/lookahead_tests.py -v

Or from repository root:
    pytest -v
"""
from __future__ import annotations

import datetime
from datetime import date

import numpy as np
import pandas as pd
import pytest

from framework.data_loader import verify_integrity
from framework.holdout_splits import TestDataGuard, TestDataGuardException

ET_TZ = "America/New_York"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_valid_df(n: int = 10) -> pd.DataFrame:
    """Build a minimal valid bar DataFrame for testing."""
    idx = pd.date_range("2024-01-02 09:30", periods=n, freq="1min", tz=ET_TZ)
    return pd.DataFrame(
        {
            "Open":   np.linspace(100.0, 110.0, n),
            "High":   np.linspace(101.0, 111.0, n),
            "Low":    np.linspace(99.0, 109.0, n),
            "Close":  np.linspace(100.5, 110.5, n),
            "Volume": np.ones(n, dtype=int) * 500,
        },
        index=idx,
    )


def _make_synthetic_bars(n_days: int = 52, spike_day: int = 25) -> pd.DataFrame:
    """
    Build a synthetic 1-minute RTH session frame with n_days of data.
    spike_day (0-indexed) gets an artificially large intraday range.
    """
    rows = []
    idx  = []
    base_price = 5000.0
    rng = np.random.default_rng(seed=0)

    for d in range(n_days):
        date_ts = pd.Timestamp("2024-01-02") + pd.offsets.BDay(d)
        session_start = date_ts.replace(hour=9, minute=30, second=0).tz_localize(ET_TZ)

        # Spike day: very wide range (50 pts)
        if d == spike_day:
            day_hi = base_price + 25.0
            day_lo = base_price - 25.0
        else:
            day_hi = base_price + rng.uniform(1.0, 5.0)
            day_lo = base_price - rng.uniform(1.0, 5.0)

        for bar_i in range(30):
            bar_ts = session_start + pd.Timedelta(minutes=bar_i)
            h = day_hi
            lo = day_lo
            cls = base_price + rng.uniform(-2, 2)
            opn = base_price + rng.uniform(-2, 2)
            rows.append({
                "Open":   opn,
                "High":   h,
                "Low":    lo,
                "Close":  cls,
                "Volume": int(rng.integers(100, 2000)),
            })
            idx.append(bar_ts)

    df = pd.DataFrame(rows, index=pd.DatetimeIndex(idx))
    df.index.name = "Datetime"
    return df


# ---------------------------------------------------------------------------
# Test 1: Rolling features with shift(1) exclude the current bar
# ---------------------------------------------------------------------------

def test_no_lookahead_rolling_stats():
    """
    Assert that when rolling statistics are shifted by 1 bar, the statistic
    at any given bar does not reflect that bar's own value.

    This is the fundamental anti-lookahead discipline: the Z-score, mean,
    or standard deviation applied to bar N must only incorporate bars 0..N-1.

    Protocol:
      - Insert an artificial spike (50 pts range) at bar 25
      - Compute rolling 20-bar mean without shift (raw) and with shift(1)
      - The shifted mean at the spike bar should be substantially smaller than
        the spike value (because the spike is not yet in the window)
      - The Z-score using the shifted mean should be larger than with unshifted
        (the shifted version correctly identifies the spike as extreme)
    """
    df = _make_synthetic_bars(n_days=52, spike_day=25)
    trading_days = sorted(set(df.index.date))

    # Compute daily range (High - Low) by day
    daily_range = {}
    for d in trading_days:
        day_bars = df[df.index.date == d]
        daily_range[d] = float(day_bars["High"].max() - day_bars["Low"].min())

    range_series = pd.Series(
        {pd.Timestamp(d): v for d, v in daily_range.items()}
    ).sort_index()

    mean_raw      = range_series.rolling(20, min_periods=5).mean()
    std_raw       = range_series.rolling(20, min_periods=5).std()
    mean_shifted  = mean_raw.shift(1)
    std_shifted   = std_raw.shift(1)

    spike_date_ts = pd.Timestamp(trading_days[25])
    spike_range   = daily_range[trading_days[25]]

    mean_at_spike     = float(mean_shifted.loc[spike_date_ts])
    std_at_spike      = float(std_shifted.loc[spike_date_ts])
    mean_raw_at_spike = float(mean_raw.loc[spike_date_ts])

    assert not np.isnan(mean_at_spike), "Shifted mean at spike day must not be NaN"
    assert not np.isnan(std_at_spike),  "Shifted std at spike day must not be NaN"
    assert std_at_spike > 0,            "Shifted std must be positive"

    # Shifted mean should be much smaller than the 50-pt spike
    assert mean_at_spike < spike_range, (
        f"shift(1) not working: mean_at_spike={mean_at_spike:.2f} should be < "
        f"spike_range={spike_range:.2f}. This indicates look-ahead bias."
    )

    z_with_shift    = (spike_range - mean_at_spike) / std_at_spike
    z_without_shift = (spike_range - mean_raw_at_spike) / std_raw.loc[spike_date_ts]

    # With correct shift, the spike looks more extreme (larger z-score)
    assert z_with_shift > z_without_shift, (
        f"z_with_shift ({z_with_shift:.4f}) should exceed z_without_shift "
        f"({z_without_shift:.4f}). The shifted version must detect the spike more strongly."
    )


# ---------------------------------------------------------------------------
# Test 2: Duplicate index is rejected
# ---------------------------------------------------------------------------

def test_duplicate_index_rejected():
    """
    verify_integrity must raise ValueError when the DataFrame contains
    duplicate timestamps in its index.
    """
    df = _make_valid_df(10)
    dup_idx = df.index.tolist()
    dup_idx[5] = dup_idx[4]  # inject duplicate at position 5
    df_dup = df.copy()
    df_dup.index = pd.DatetimeIndex(dup_idx)

    with pytest.raises(ValueError, match="duplicate"):
        verify_integrity(df_dup, label="dup_test")


# ---------------------------------------------------------------------------
# Test 3: tz-naive index is rejected
# ---------------------------------------------------------------------------

def test_tz_naive_index_rejected():
    """
    verify_integrity must raise ValueError when the DataFrame's index is
    timezone-naive (no tz info attached).

    This guards against common bugs where tz_localize() was forgotten after
    reading a parquet file or reindexing.
    """
    df = _make_valid_df(10)
    df_naive = df.copy()
    df_naive.index = df_naive.index.tz_localize(None)  # strip timezone

    with pytest.raises(ValueError, match="tz-naive"):
        verify_integrity(df_naive, label="tz_naive_test")


# ---------------------------------------------------------------------------
# Test 4: TestDataGuard rejects validation-territory dates in train mode
# ---------------------------------------------------------------------------

def test_guard_train_rejects_validation_dates():
    """
    TestDataGuard with partition='train' must reject any date >= train_end.

    The guard is the enforcement mechanism for the 60/20/20 partition scheme.
    In 'train' mode, touching any date from the validation or test windows
    constitutes look-ahead bias.
    """
    # 10 trading dates: 2024-01-02 through 2024-01-11
    all_dates = [date(2024, 1, i) for i in range(2, 12)]

    n         = len(all_dates)
    train_end = all_dates[int(n * 0.60)]  # index 6 → 2024-01-08
    val_end   = all_dates[int(n * 0.80)]  # index 8 → 2024-01-10

    guard = TestDataGuard(
        all_dates=all_dates,
        train_end=train_end,
        val_end=val_end,
        active_partition="train",
    )

    # Date well within training window — must NOT raise
    train_date = all_dates[3]  # 2024-01-05
    guard.check(train_date)    # should pass silently

    # First date in validation territory — must raise
    with pytest.raises(TestDataGuardException):
        guard.check(train_end)

    # Date in test territory — must also raise
    with pytest.raises(TestDataGuardException):
        guard.check(val_end)


# ---------------------------------------------------------------------------
# Test 5: Gap-fill trap — documents the TradingView simulation illusion
# ---------------------------------------------------------------------------

def test_gap_fill_trap():
    """
    Documents and verifies the "intra-bar gap-fill trap" that invalidates
    naive stop-entry backtests when overnight gap-opens occur.

    THE TRAP:
    ---------
    On TradingView (Pine Script), a stop-entry order set at ``prevHigh + 1 tick``
    is filled at the *trigger price* even when the next session opens hundreds
    of points through that level. This creates a systematic simulation illusion:

      - Stop loss (placed a few ticks below entry) becomes unreachable — the
        price never trades down to it from a gap-open that is already far above.
      - Profit target is trivially met — you're already at the target price.
      - Result: 100% of gap-open mornings appear as free winners.

    THE FIX:
    --------
    Real stop-entry orders fill at the best available price when the market
    opens — which is the bar's ``Open`` price when that open is already above
    (or below) the trigger. We enforce:

        ep = bar.Open  if bar.Open > trigger  (gap-up long)
        ep = trigger   otherwise              (normal stop-entry)

    With this fix, entry on a gap morning is at the elevated open price, and
    the stop (placed 5 ticks below entry) is now only 1.25 pts from the open.
    A small intraday reversal stops the trade out.

    SYNTHETIC SCENARIO:
    -------------------
    Day 1:  Normal session, prevHigh = 20000.00
    Day 2:  Opens at 20300.00 — gap up 300 pts through long trigger (20000.25)

    Naive fill (TradingView):
      - Entry price:  20000.25  (trigger)
      - Stop:         18999.00  (5T below trigger — 1001.25 pts below gap-open)
      - Target:       20002.75  (10T above trigger — trivially hit by open bar)
      → Guaranteed win: stop is ~1001 pts from open, target ~2.5 pts

    Realistic fill (gap-fill fix):
      - Entry price:  20300.00  (bar.Open)
      - Stop:         20298.75  (5T below actual entry)
      - Target:       20302.50  (10T above actual entry)
      → Stop is 1.25 pts from open: any small bounce stops you out
    """
    TICK     = 0.25
    STOP_PTS = 5 * TICK   # 1.25 pts
    TGT_PTS  = 10 * TICK  # 2.50 pts

    prev_high = 20000.00
    trigger   = prev_high + TICK          # 20000.25
    gap_open  = 20300.00                  # gap up 300 pts through trigger

    # ── Naive fill (TradingView behavior) ──────────────────────────────────
    naive_entry  = trigger
    naive_stop   = naive_entry - STOP_PTS   # 20000.25 - 1.25 = 18999.00
    naive_target = naive_entry + TGT_PTS    # 20000.25 + 2.50 = 20002.75

    # With naive fill, the stop is far below the gap-open price.
    # The price would need to fall ~1001 pts from gap_open to hit the stop.
    stop_distance_from_gap_naive = gap_open - naive_stop
    # The target is already essentially met by the gap-open bar itself.
    target_distance_from_gap_naive = naive_target - gap_open

    # Assertions documenting the "free win" illusion
    assert naive_entry == pytest.approx(trigger, abs=1e-9), \
        "Naive entry should equal the trigger price"
    assert stop_distance_from_gap_naive > 1000, (
        f"Naive stop should be > 1000 pts below gap-open, "
        f"got {stop_distance_from_gap_naive:.2f} pts. "
        "This is unreachable — the stop is a simulation artifact."
    )
    assert target_distance_from_gap_naive < 0, (
        f"Naive target ({naive_target}) should already be BELOW gap_open ({gap_open}), "
        f"meaning the target is trivially met on the gap bar. "
        f"Got target_distance = {target_distance_from_gap_naive:.2f}"
    )

    # ── Realistic fill (gap-fill fix) ──────────────────────────────────────
    # The fix: when bar.Open > trigger, fill at bar.Open (not trigger)
    realistic_entry  = gap_open if gap_open > trigger else trigger
    realistic_stop   = realistic_entry - STOP_PTS   # 20300.00 - 1.25 = 20298.75
    realistic_target = realistic_entry + TGT_PTS    # 20300.00 + 2.50 = 20302.50

    # With realistic fill, the stop is only 1.25 pts from the open
    stop_distance_from_gap_realistic = realistic_entry - realistic_stop

    assert realistic_entry == pytest.approx(gap_open, abs=1e-9), \
        "Realistic entry should equal bar.Open on a gap-through bar"
    assert stop_distance_from_gap_realistic == pytest.approx(STOP_PTS, abs=1e-9), \
        "Realistic stop must be exactly STOP_PTS (1.25 pts) below entry"

    # The key contrast: stop is now within normal NQ tick noise from the open
    # (1.25 pts vs 1001.25 pts in the naive case)
    assert stop_distance_from_gap_realistic < 5.0, (
        f"Realistic stop ({stop_distance_from_gap_realistic:.2f} pts) should be "
        "within 5 pts of the open — vulnerable to any small reversal."
    )

    # The difference between the two approaches is stark
    illusion_factor = stop_distance_from_gap_naive / stop_distance_from_gap_realistic
    assert illusion_factor > 100, (
        f"The naive model makes the stop {illusion_factor:.0f}x further away than "
        "the realistic model. This confirms the simulation illusion magnitude."
    )
