# Holdout Design: Walk-Forward Partitioning and Overfitting Prevention

This document explains the three-partition walk-forward design used in this
framework, the `TestDataGuard` mechanism that enforces partition boundaries, and
the gate criteria a strategy must clear before its holdout results are examined.

---

## 1. Why Chronological Holdout Matters

Financial time series data has a structure that makes random train/test splits
fundamentally unsound:

- **Market regimes change over time.** A model trained on 2021 volatility may not
  generalize to 2023 calm or 2024 macro turbulence.
- **Random splits leak the future into the past.** If you train on bars from March
  and test on bars from January, your model has implicitly "seen" the future during
  training — any parameter tuned on the January test data contaminates the March
  training output.
- **Overfitting to noise is invisible within-sample.** A strategy can have a
  perfect equity curve on training data by memorizing idiosyncratic patterns that
  don't repeat. Only an untouched holdout reveals this.

**The correct approach for time series:** a strict chronological split where:
1. All training data precedes all validation data in calendar time
2. All validation data precedes all test data in calendar time
3. No data crosses boundaries in any direction

---

## 2. The 60/20/20 Walk-Forward Design

### Partition Boundaries

Given a dataset of N sorted trading days, the framework computes:

```
Training:   days[0]        →  days[int(N * 0.60) - 1]
Validation: days[int(N * 0.60)]  →  days[int(N * 0.80) - 1]
Test:       days[int(N * 0.80)]  →  days[N - 1]
```

For the GLOBEX/STOP NQ dataset (602 trading days, 2024-01-02 → 2026-05-15):

| Partition | Date Range | Trading Days |
|-----------|-----------|-------------|
| Training | 2024-01-02 → 2024-12-31 | 255 (42%) |
| Validation | 2025-01-01 → 2025-11-20 | 226 (38%) |
| Test | 2025-11-21 → 2026-05-15 | 121 (20%) |

> Note: the exact split percentages differ slightly from 60/20/20 because partition
> boundaries fall on trading days, not calendar days.

### Workflow

```
Training
  → Develop and iterate on strategy parameters
  → Must clear gate (see §4) before proceeding

Validation
  → Single forward-test on unseen data
  → Results inform parameter robustness, not further tuning

Test (BLIND)
  → Examined ONCE — only after validation confirms the strategy holds
  → Never used to make any parameter decision
  → Test results are the final published performance claim
```

The test partition is only examined once, ever. If test results disappoint, the
strategy is discarded — not modified to "fix" the test.

---

## 3. TestDataGuard

The `TestDataGuard` class enforces partition boundaries at the code level. It is
instantiated with a declared `active_partition` and raises `TestDataGuardException`
if any signal-generation code requests data outside the allowed range.

```python
from framework.holdout_splits import TestDataGuard, TestDataGuardException

guard = TestDataGuard(
    all_dates=all_trading_dates,
    train_end=split["train_end"],
    val_end=split["val_end"],
    active_partition="train",        # or "validation" or "test"
)

# Anywhere in signal code:
guard.check(current_date)            # raises TestDataGuardException if out of bounds
```

**The guard cannot be deactivated programmatically.** There is no `disable()` method,
no `bypass` flag, and no override kwarg. The only way to access a different partition
is to instantiate a new `TestDataGuard` with the correct `active_partition`. This
prevents accidental data leakage from a future partition into a past one.

### Boundary Rules

| Active partition | Allowed dates | Rejects |
|-----------------|---------------|---------|
| `"train"` | `date < train_end` | `date >= train_end` |
| `"validation"` | `date < val_end` | `date >= val_end` |
| `"test"` | any date | — |

The test partition has no restriction because it is only ever called after training
and validation are complete.

---

## 4. Gate Criteria: Training → Validation

A strategy clears the training gate and is permitted to proceed to the validation
partition only when all three criteria are met simultaneously:

### Criterion 1: Minimum Trades

```
n_trades ≥ 30
```

Fewer than 30 trades provides insufficient statistical mass. A strategy with 10
trades and a 3.0 gross PF could easily be noise.

### Criterion 2: Minimum Gross Profit Factor

```
gross_PF ≥ 1.10
```

Gross PF = total gross wins / total gross losses (ignoring commissions). Using gross
PF for the gate prevents strategies that appear profitable only by trading very
frequently and relying on commission structure. A strategy with gross_PF 1.10 has
10% more gross win dollars than gross loss dollars before costs.

This threshold is intentionally undemanding (1.10 vs. a more impressive 1.50+)
because the Apex MC criterion does the heavy lifting on robustness.

### Criterion 3: Apex Monte Carlo Pass Rate

```
Apex MC pass rate ≥ 50%  (1,000 paths, seed=42)
```

The Apex MC simulation bootstraps 1,000 random orderings of the strategy's daily
P&L distribution and asks: *"What fraction of random orderings successfully complete
the prop-firm challenge?"*

This matters because the chronological path through the training data is just one
of many possible orderings. A strategy where only 20% of random orderings pass the
Apex challenge is unlikely to pass in live trading — where the order of good and bad
days is determined by the market, not a favorable historical sequence.

**Why 50%?** A 50% pass rate means the strategy passes the Apex challenge more
often than not, across random orderings. This is a floor, not a target.

---

## 5. Monte Carlo Robustness

### Why Path Order Matters for Drawdown

Apex Trader Funding (and most prop firms) use a **trailing maximum drawdown**. This
means a string of early losses can eliminate the account before any wins arrive to
recover them — even if the overall strategy is profitable.

Consider two strategies with identical daily P&L distributions but different orderings:

```
Strategy A (favorable path): +200, +200, +200, -100, -100, -100, +200, +200
  → Max DD: $300 — passes the challenge

Strategy A (unfavorable path): -100, -100, -100, +200, +200, +200, -100, +200
  → Max DD: $300 in different position — may breach trailing limit
```

The Monte Carlo simulation surfaces this path-dependence by shuffling the daily P&L
list 1,000 times with a fixed seed (42, printed in every call for reproducibility)
and checking each path against the full Apex rule set.

### `run_apex_mc` API

```python
from framework.apex_sim import run_apex_mc

result = run_apex_mc(
    daily_pnls=[...],     # list of float: daily net P&L
    n=1000,               # number of paths
    seed=42,              # reproducible
)

print(result["pass_rate"])            # e.g. 0.641
print(result["median_days_to_pass"])  # e.g. 14.0
```

The `seed` is always printed to stdout when called so that anyone reproducing results
can verify the exact shuffle sequence used.

---

## 6. Common Overfitting Patterns This Design Prevents

| Pattern | How this design prevents it |
|---------|---------------------------|
| In-sample curve fitting | Gate requires validation to proceed; no test access during tuning |
| Multiple comparisons (strategy mining) | Each strategy runs once per partition; no iterating on validation |
| Parameter searching on holdout | TestDataGuard enforces partition; tuning loop can only touch training data |
| Look-ahead bias in features | `lookahead_tests.py` enforces shift(1) on all rolling stats |
| Survivorship in data | `verify_integrity` catches gaps/duplicates; no delisting filter applied |
| Gap-fill illusion | Realistic open-price fills enforced; test is in `lookahead_tests.py` |
