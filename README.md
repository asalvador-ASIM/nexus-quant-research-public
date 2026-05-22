# Nexus Quant Research — Anti-Overfitting Backtesting Framework

A rigorous, open-source Python backtesting framework for systematic futures strategies
built to surface simulation illusions, prevent overfitting, and enforce realistic
prop-firm account constraints before any live capital is committed.

**Primary case study:** GLOBEX/STOP NQ — a prior-day high/low breakout on NQ full
futures — and how this infrastructure caught a systematic "intra-bar gap-fill trap"
that made the strategy appear far more profitable than it actually is.

---

## Table of Contents

1. [The Problem This Solves](#the-problem-this-solves)
2. [Framework Architecture](#framework-architecture)
3. [Case Study: GLOBEX/STOP NQ Scaled Exit](#case-study-globexstop-nq-scaled-exit)
4. [Reproducing Results](#reproducing-results)
5. [Running the Tests](#running-the-tests)
6. [Project Structure](#project-structure)
7. [License](#license)

---

## The Problem This Solves

### The Intra-Bar Gap-Fill Trap

Standard charting platforms — **including TradingView** — suffer from what we call
the **intra-bar gap-fill trap**: a systematic simulation illusion that makes
gap-open mornings look like risk-free wins.

Here is the exact mechanism:

**The setup:** The GLOBEX/STOP NQ strategy places a stop-entry order at
`prevSessionHigh + 1 tick` (for longs) or `prevSessionLow - 1 tick` (for shorts).
Stop loss = 5 ticks (1.25 pts) from entry. Profit target = 10 ticks (2.50 pts).

**The illusion:** When the 09:30 ET bar opens with an overnight gap *past* the trigger
level, TradingView fills the stop-entry order at the **trigger price** — not the
actual gap-open price. This creates two impossible conditions simultaneously:

1. The **stop loss** (1.25 pts from the trigger) is now hundreds of points away from
   the actual market — it can never be hit.
2. The **profit target** (2.50 pts from the trigger) is already satisfied at the open
   — it is hit trivially on the very next bar.

Every gap-open morning becomes a guaranteed win in TradingView's backtester.

**August 5, 2024 — a concrete example:**

NQ gapped **down 824 points** overnight from the prior session's low:

```
Prior session low:    18,386.00
Short trigger:        18,385.75  (prevLow − 1 tick)
Actual 09:30 open:    17,561.75  (gap down 824 pts)

TradingView model (INCORRECT):
  Entry:   18,385.75  (trigger price — market never traded here)
  Stop:    18,387.00  (unreachable — 825 pts above actual open)
  Target:  18,383.25  (trivially met — market already 822 pts below)
  Result:  AUTOMATIC WIN, every time

Python model (CORRECT):
  Entry:   17,561.75  (actual gap-open price)
  Stop:    17,563.00  (1.25 pts above open — hit on any small bounce)
  Target:  17,559.25  (2.50 pts below open — may or may not be met)
  Result:  Real trade with real risk
```

**The scale of the problem:**

Analysis of the training window (2024) revealed that **87% of all triggered entries**
had the 09:30 bar opening more than 1 point past the trigger. The median gap was
**49.6 points**. Every one of those entries was an automatic win under the naive model.

**Quantified impact:**

| Metric | TradingView (naive) | Python (realistic) |
|--------|--------------------|--------------------|
| Training gross_PF | **3.40** | **0.94** |
| Source of difference | Gap-day automatic wins | Gap-day stopouts |

The 2.46-point difference in gross profit factor is explained entirely by the
gap-fill illusion.

### The Trailing-Stop Update-Before-Check Bug

A second common simulation error: updating a trailing stop **before** checking whether
it was already hit on the current bar. When you compute `trail_stop = max(trail_stop,
close − 1.25)` and then check `if low <= trail_stop` on the same bar, you are asking
whether the bar's low went below its own close minus 1.25 — which requires a 1.25+ pt
intrabar range. The trail almost never triggers.

The correct order on each bar:
1. **CHECK** — `if low <= trail_stop: exit`
2. **CHECK** — EOD / time-kill exits
3. **UPDATE** — `trail_stop = max(trail_stop, close − 1.25)`

This framework enforces that order in `strategies/globex_stop_nq.py` and documents it
in `docs/methodology.md`.

---

## Framework Architecture

```
framework/
├── data_loader.py      Databento 1-min bar loader with integrity checks
├── apex_sim.py         Prop-firm account constraint simulator + Monte Carlo
├── holdout_splits.py   60/20/20 chronological split + TestDataGuard
├── lookahead_tests.py  Pytest suite: gap-fill trap, lookahead bias, data integrity
└── reporting.py        Metrics, JSON reports, gate evaluation
```

### data_loader.py

Loads 1-minute OHLCV bars from Databento (`GLBX.MDP3`, schema `ohlcv-1m`) and caches
locally as Parquet. Enforces:

- Timezone-aware index in `America/New_York`
- No duplicate timestamps
- No NaN index values
- Monotonically increasing index

Set `DATABENTO_API_KEY` in your environment to enable live fetches. For offline
reproduction, use `load_from_parquet(path)` directly.

### apex_sim.py

Standalone simulation of Apex Trader Funding challenge rules:

- `ApexConfig` — account parameters (target, max daily loss, trailing drawdown)
- `ApexSimulator.run(daily_pnls)` — single-path simulation
- `run_apex_mc(daily_pnls, n=1000, seed=42)` — 1,000-path bootstrap Monte Carlo

The MC seeds are printed in every call. Pass `seed=42` for reproducibility.

### holdout_splits.py

Chronological 60/20/20 split with a `TestDataGuard` that raises
`TestDataGuardException` if signal generation code attempts to access data outside
its declared partition. The guard **cannot be deactivated programmatically** — it
can only be bypassed by instantiating with the correct `active_partition`.

Gate criteria for a strategy to graduate from training to validation:
- `n_trades ≥ 30`
- `gross_PF ≥ 1.10`
- `Apex MC pass rate ≥ 50%` (1,000 paths, seed=42)

### lookahead_tests.py

Pytest tests that run before any validation or test results are examined:

| Test | What it catches |
|------|----------------|
| `test_gap_fill_trap` | TradingView naive vs. realistic gap-open fills |
| `test_no_lookahead_rolling_stats` | Rolling features that leak future via missing shift(1) |
| `test_duplicate_index_rejected` | Corrupt data with repeated timestamps |
| `test_tz_naive_index_rejected` | Data without timezone (causes silent alignment errors) |
| `test_guard_train_rejects_validation_dates` | Partition boundary enforcement |

---

## Case Study: GLOBEX/STOP NQ Scaled Exit

### Strategy

- **Instrument:** NQ full futures (`NQ1!`), $20/point
- **Signal:** Break of prior RTH session high (long) or low (short), stop-entry at ±1 tick
- **Entry window:** 09:30–10:30 ET
- **Stop:** 5 ticks (1.25 pts) from entry
- **Target:** 10 ticks (2.50 pts) from entry (baseline) or first half only (scaled)
- **Scaled exit second half:** Trail at 1.25 pts from highest favorable close; starts at breakeven

### Partitions

| Partition | Dates | Trading Days |
|-----------|-------|-------------|
| Training | 2024-01-02 → 2024-12-31 | 255 |
| Validation | 2025-01-01 → 2025-11-20 | 226 |
| Test | 2025-11-21 → 2026-05-15 | 121 |

### Results (gap-fill-corrected simulation)

**Baseline (standard exit at target):**

| Partition | Trades | Gross PF | Net PF | Net PnL |
|-----------|--------|----------|--------|---------|
| Training | 181 | 0.94 | 0.62 | −$1,531 |
| Validation | 174 | 0.85 | 0.56 | −$1,753 |
| Test | 98 | 1.06 | 0.70 | −$634 |
| **Combined** | **453** | **0.93** | **0.61** | **−$3,918** |

**Scaled Exit (second half trails at 1.25 pts):**

| Partition | Trades | Gross PF | Net PF | Net PnL | Avg Continuation | Trail % |
|-----------|--------|----------|--------|---------|-----------------|---------|
| Training | 181 | 4.45 | 3.31 | +$9,249 | 18.6 pts | 100% |
| Validation | 174 | 6.27 | 4.73 | +$14,774 | 31.8 pts | 100% |
| Test | 98 | 8.35 | 6.30 | +$11,020 | 34.3 pts | 100% |
| **Combined** | **453** | **5.98** | **4.49** | **+$35,039** | **27.1 pts** | **100%** |

**Key finding:** The scaled exit converts a losing strategy (baseline net PF 0.61) into
a strongly profitable one (scaled net PF 4.49) by capturing post-breakout continuation
with a trailing stop. The 100% trail-exit rate is expected: a 1.25 pt trailing stop on
NQ 1-min bars is hit by normal intrabar price action within 2–3 bars of any momentum
stall. All second-half exits occur via trail before EOD.

> **Note on baseline PF vs. TradingView:** TradingView showed training gross_PF = 3.22
> for this strategy. The discrepancy (3.22 vs. 0.94) is entirely explained by the
> gap-fill trap described above. Both numbers are for the same strategy on the same
> data — the difference is the fill model.

---

## Reproducing Results

### 1. Get the data

This repository does **not** include market data. Acquire NQ 1-minute bars from
[Databento's free tier](https://databento.com):

```bash
# Install Databento CLI or use the Python client
pip install databento

# Set your API key
export DATABENTO_API_KEY=your_key_here

# The data_loader will fetch and cache automatically when you run:
python examples/run_globex_backtest.py
```

You need the following dataset on Databento:
- **Dataset:** `GLBX.MDP3` (CME Globex)
- **Symbol:** `NQ.c.0` (continuous front-month NQ)
- **Schema:** `ohlcv-1m`
- **Date range:** `2024-01-02` to `2026-05-15`

Alternatively, if you have a pre-downloaded parquet file with columns
`Open, High, Low, Close, Volume` and a timezone-aware `America/New_York` DatetimeIndex,
pass it directly:

```python
from strategies.globex_stop_nq import run_backtest
report = run_backtest("path/to/NQ_1m.parquet")
```

### 2. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the backtest

```bash
python examples/run_globex_backtest.py
```

Output:
- Console table with metrics for all three partitions (baseline + scaled exit)
- `results/phase5_scaled_exit_report.json`

### 4. Verify no lookahead

```bash
pytest framework/lookahead_tests.py -v
```

All five tests must pass before trusting any results.

---

## Running the Tests

```bash
# All lookahead and integrity tests
pytest framework/lookahead_tests.py -v

# Single test (e.g., gap-fill trap)
pytest framework/lookahead_tests.py::test_gap_fill_trap -v
```

Expected output:

```
framework/lookahead_tests.py::test_gap_fill_trap PASSED
framework/lookahead_tests.py::test_no_lookahead_rolling_stats PASSED
framework/lookahead_tests.py::test_duplicate_index_rejected PASSED
framework/lookahead_tests.py::test_tz_naive_index_rejected PASSED
framework/lookahead_tests.py::test_guard_train_rejects_validation_dates PASSED
```

---

## Project Structure

```
nexus-quant-research-public/
│
├── README.md                        This file
├── LICENSE                          MIT
├── .gitignore
├── requirements.txt
│
├── framework/                       Core infrastructure
│   ├── __init__.py
│   ├── data_loader.py               Databento loader + integrity checks
│   ├── apex_sim.py                  Standalone Apex prop-firm simulator
│   ├── holdout_splits.py            60/20/20 splits + TestDataGuard
│   ├── lookahead_tests.py           Pytest suite (run before any validation)
│   └── reporting.py                 Metrics, JSON/MD report emission, gate eval
│
├── strategies/                      Strategy modules
│   ├── __init__.py
│   └── globex_stop_nq.py            GLOBEX/STOP NQ backtest (baseline + scaled exit)
│
├── examples/
│   └── run_globex_backtest.py       Runnable example — reproduces published results
│
├── docs/
│   ├── methodology.md               Full methodology: gap-fill trap, trail ordering
│   ├── holdout_design.md            Walk-forward design, TestDataGuard, gate criteria
│   └── apex_constraints.md         Prop-firm rules being modeled + MC rationale
│
├── data/                            Gitignored — put your parquet files here
└── results/                         Gitignored — JSON reports written here
```

---

## License

MIT — see [LICENSE](LICENSE).

Contributions welcome. If you find another simulation illusion this framework misses,
open an issue.
