# Apex Trader Funding Constraints: Simulation Methodology

This document describes the prop-firm account rules being modeled in `framework/apex_sim.py`
and explains the Monte Carlo approach used to stress-test strategy robustness against
those rules.

---

## 1. Apex Trader Funding Rules Being Modeled

The `ApexSimulator` replicates the core rules of a standard Apex Trader Funding
**50K Evaluation Account** as understood from publicly available documentation.
This is not an official Apex product — it is a simulation for research purposes.

### Account Parameters (ApexConfig defaults)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `account_size` | $50,000 | Starting simulated balance |
| `profit_target` | $3,000 | Must reach to "pass" the challenge |
| `max_daily_loss` | $1,000 | Daily loss limit (breach = day violation) |
| `max_overall_drawdown` | $2,000 | Maximum trailing drawdown from peak balance |
| `min_trading_days` | 10 | Minimum days required before taking profit |
| `max_trading_days` | 30 | Challenge expires after this many days |

### Rule Details

**Profit Target ($3,000):** The account balance must reach `account_size + profit_target`
($53,000 for a 50K account) with a minimum of `min_trading_days` elapsed. Reaching
the target in fewer than 10 days still requires 10 trading days to officially pass.

**Daily Loss Limit ($1,000):** If the net P&L for a single trading day falls below
`-$1,000`, that day counts as a **daily loss violation**. In the simulator, the
account state is still updated (the loss is applied to the balance), but a violation
is logged. A second daily violation on the same challenge typically results in failure
(note: this simulator counts violations but does not automatically fail on the second).
Adjust `ApexConfig` if your firm's rules differ.

**Maximum Trailing Drawdown ($2,000):** The peak balance is tracked throughout the
challenge. If the current balance falls more than `$2,000` below the peak, the
challenge fails immediately. This is a **trailing** drawdown — it tightens as the
account makes new highs.

```python
peak_balance = max(peak_balance, current_balance)
if (peak_balance - current_balance) > max_overall_drawdown:
    return ApexSimResult(passed=False, breach_reason="trailing_drawdown")
```

**Trading Day Limit (30 days):** If the profit target is not reached within
`max_trading_days`, the challenge fails. This forces consistency — a strategy cannot
simply wait indefinitely for a lucky sequence.

---

## 2. Simulation Methodology

### Single-Path Run

`ApexSimulator.run(daily_pnls)` accepts a list of daily net P&L values (floats) and
simulates the challenge day by day in the order provided:

```python
from framework.apex_sim import ApexSimulator, ApexConfig

cfg = ApexConfig(account_size=50_000, profit_target=3_000)
sim = ApexSimulator(cfg)

result = sim.run(daily_pnls=[+250.0, -180.0, +420.0, ...])
print(result.passed)           # True or False
print(result.days_to_target)   # int or None
print(result.max_drawdown)     # float
print(result.breach_reason)    # "trailing_drawdown", "day_limit", or None
```

**Note on daily P&L granularity:** The simulator operates at the daily level. It does
not model intraday drawdown — if a strategy has an average daily net P&L of +$200
but achieves it through intraday swings of -$800, the intraday drawdown is not
captured. Use strategy-level P&L lists with realistic worst-day estimates to account
for this limitation.

### Monte Carlo Bootstrap

`run_apex_mc(daily_pnls, n=1000, seed=42)` generates 1,000 shuffled orderings of
the same daily P&L list and runs `ApexSimulator.run()` on each:

```python
from framework.apex_sim import run_apex_mc

result = run_apex_mc(
    daily_pnls=strategy_daily_pnls,
    n=1000,
    seed=42,
)

print(f"Pass rate: {result['pass_rate']:.1%}")
print(f"Median days to pass: {result['median_days_to_pass']}")
print(f"Paths: {result['n_passed']} / {result['n_paths']}")
```

The seed is printed on every call:
```
MC seed=42
```

This ensures any researcher reproducing the run can verify the exact random sequence.

---

## 3. Why Monte Carlo, Not a Single Chronological Run

### The Path-Dependence Problem

The Apex trailing drawdown rule is **path-dependent**. The same daily P&L distribution
can pass or fail the challenge depending entirely on the order in which the days occur:

**Example:** 20 trading days with daily P&L: 10 × (+$350) and 10 × (-$200).
- Total P&L: $1,500. Both target ($3,000) not reached — challenge fails regardless.

**Example:** 20 trading days with daily P&L: 10 × (+$350) and 10 × (-$150).
- Total P&L: $2,000.
- Favorable order (wins first): balance rises steadily, max DD small → **PASS**
- Unfavorable order (losses first): early DD may breach $2,000 limit before wins → **FAIL**

The single chronological backtest path is just one of many possible orderings. If that
path happens to have a favorable win/loss sequence, the challenge looks easy. If it has
an unfavorable sequence, the same strategy looks risky. Neither tells you the true
probability distribution of outcomes.

The Monte Carlo bootstrap samples 1,000 orderings to estimate this probability
distribution, giving you a **pass rate** — a robust measure of how often the
strategy survives the challenge across realistic sequences.

### Interpreting the Pass Rate

| Pass Rate | Interpretation |
|-----------|---------------|
| ≥ 80% | Strong — strategy survives most orderings |
| 50–80% | Moderate — viable but path-sensitive |
| 20–50% | Weak — success depends heavily on favorable early days |
| < 20% | Poor — fails in most orderings; not recommended for live challenge |

The training gate uses **≥ 50%** as the minimum threshold.

---

## 4. Known Limitations

### No Intraday Drawdown Modeling

The simulator receives **daily** P&L aggregates. It cannot see intraday equity
swings. A strategy with +$200 average daily net P&L but intraday peaks and troughs
of ±$800 may hit the daily loss limit intraday even on days that close positive.
This limitation is inherent to daily-aggregation simulation.

**Mitigation:** Use the strategy's worst single-trade P&L as a proxy for intraday
risk when evaluating whether the daily loss limit is at risk.

### No Cross-Day Correlation

The bootstrap shuffle assumes each day's P&L is independent of adjacent days. In
reality, markets have volatility clustering (bad days tend to cluster). The shuffle
may underestimate the risk of losing streaks. This is a conservative limitation — the
real pass rate may be lower than the simulation suggests.

### Fixed Account Rules

`ApexConfig` uses static thresholds. Real Apex accounts may have rule variations,
promotions, or per-account adjustments not captured here. Always verify current Apex
rules before using these results to make a live challenge decision.

### No Position Sizing Adjustment

The simulator takes P&L as-is. It does not model dynamic position sizing (e.g.,
scaling down after a loss streak to reduce drawdown). A strategy that implements
adaptive sizing in live trading would have a different (typically better) drawdown
profile than the flat-size simulation shows.

---

## 5. Customizing ApexConfig

To model a different account size or rule set:

```python
from framework.apex_sim import ApexConfig, run_apex_mc
from dataclasses import replace

# 100K account
cfg_100k = ApexConfig(
    account_size=100_000,
    profit_target=6_000,
    max_daily_loss=2_000,
    max_overall_drawdown=4_000,
    min_trading_days=10,
    max_trading_days=30,
)

result = run_apex_mc(daily_pnls=strategy_pnls, cfg=cfg_100k)
```
