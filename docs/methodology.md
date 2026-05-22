# Methodology: Simulation Discipline and Bias Prevention

This document covers the simulation design decisions that separate this framework
from a standard chart-platform backtest. Each section addresses a specific category
of bias or error that produces misleading results in practice.

---

## 1. The Intra-Bar Gap-Fill Trap

This is the most significant simulation illusion uncovered during development. It
affects any strategy that uses stop-entry orders (buy-stop or sell-stop) when
overnight gaps can push price through the trigger level before the session opens.

### Mechanism

A stop-entry order placed at `prevSessionHigh + 1 tick` is designed to fire when
the market *breaks out* above the prior session's high during the trading day. The
typical scenario looks like this:

```
Prior session high:   20,000.00
Long trigger:         20,000.25  (prevHigh + 1 tick)
09:30 open:           19,998.00  (opens slightly below trigger)
09:32: market ticks up through 20,000.25
→ Long entry at 20,000.25
   Stop:   19,999.00  (1.25 pts below entry)
   Target: 20,002.75  (2.50 pts above entry)
```

This is a genuine breakout. The stop is meaningful. The target requires actual upside
follow-through.

**The trap triggers when there is a large overnight gap:**

```
Prior session high:   20,000.00
Long trigger:         20,000.25
09:30 open:           20,350.00  (gapped UP 350 pts overnight)
```

**TradingView's behavior:** The stop-entry order fills at the **trigger price**
(`20,000.25`), not the gap-open price (`20,350.00`). This produces:

```
Entry:   20,000.25  (trigger — market never traded here since the prior session)
Stop:    18,999.00  (1.25 pts below trigger — 1,351 pts below actual open)
Target:  20,002.75  (2.50 pts above trigger — 347 pts below actual open)
```

The stop is unreachable (price would need to crash 1,351 pts). The target is already
satisfied (market opened 350 pts above it). On the very next bar, the high trivially
exceeds `20,002.75`, and TradingView records a **guaranteed win**.

**Correct behavior (this framework):**

A stop-entry order, when triggered by a gap, fills at the **first available market
price** — which is the bar's open. This framework enforces:

```python
trigger = prev_high + TICK
ep = bar["Open"] if bar["Open"] > trigger else trigger
# gap-up: fill at actual open price
```

With a gap-open fill:
```
Entry:   20,350.00  (actual gap-open price)
Stop:    20,348.75  (1.25 pts below — reachable by any small pullback)
Target:  20,352.50  (2.50 pts above — requires actual follow-through)
```

This is a real trade with real risk.

### The August 5, 2024 Case Study (Crash Day)

August 5, 2024 was a severe market dislocation triggered by the unwinding of the
Japanese yen carry trade. NQ futures gapped down **824 points** at the 09:30 open.

```
Prior session low:    18,386.00
Short trigger:        18,385.75  (prevLow − 1 tick)
09:30 open:           17,561.75  (gap down 824 pts)

TradingView (incorrect):
  Entry:  18,385.75
  Stop:   18,387.00  (825 pts above actual open — unreachable)
  Target: 18,383.25  (trivially met — open is already 822 pts below)
  → Recorded as WIN: +$50 first half, then massive trail continuation

Python framework (correct):
  Entry:  17,561.75
  Stop:   17,563.00  (1.25 pts above open — hit on any small bounce)
  Target: 17,559.25  (requires 2.50 pts of downside follow-through)
  → Real trade: stopout risk on first bounce above 17,563
```

Under the naive model, this trade recorded a **778-pt "continuation"** on the
second half of the scaled exit. The market was at 17,561 and the trail stop was
initialized at the trigger price (18,385.75 = breakeven), then immediately adjusted
to `min(18,385.75, 17,603.75 + 1.25) = 17,605.00`. When price ticked from 17,561
to 17,605, the trail "hit" — producing a 778-pt continuation that was never real.

### Scale of the Problem

Analysis of the 2024 training window:

| Gap magnitude past trigger | Days affected | % of triggered entries |
|---------------------------|---------------|----------------------|
| > 1 pt | 94 | 87.0% |
| > 10 pts | 88 | 81.5% |
| > 50 pts | 53 | 49.1% |
| > 100 pts | 32 | 29.6% |

**Median gap: 49.6 pts.** Almost half of all triggered entries had the 09:30 bar
opening more than 50 points past the trigger level. Each of those was an automatic
win under the naive model.

**Impact on measured performance:**

| Model | Training Gross PF | Notes |
|-------|------------------|-------|
| TradingView (naive fill) | 3.40 | Gap days = automatic wins |
| Python (realistic fill) | 0.94 | Gap days = real risk, frequent stopouts |

The 2.46-point difference in gross profit factor is entirely attributable to the
gap-fill illusion. The strategy is identical in both cases.

---

## 2. Trailing-Stop Order of Operations

The second most common simulation error for trail-based exits is checking and
updating the trail on the same bar in the wrong order.

### The Bug

```python
# INCORRECT — update before check
trail_stop = max(trail_stop, bar.close - trail_distance)
if bar.low <= trail_stop:
    exit()
```

When you update first, the trail check `bar.low <= trail_stop` becomes equivalent to
`bar.low <= bar.close - trail_distance`, which asks: *"did this bar's low go more
than `trail_distance` pts below its own close?"*

For a `trail_distance = 1.25 pts`, this requires an intrabar downswing of 1.25+ pts
**below the bar's own close**. In trending conditions (where close is near the high),
the low is typically above `close − 1.25`. The trail almost never triggers.

### The Fix

The correct order on every bar:

```python
# Step 1: CHECK — use trail_stop from the PREVIOUS bar's update
if bar.low <= trail_stop:
    exit()

# Step 2: CHECK — time-based exits (EOD, time kill)
if time >= EOD_TIME or bars_held >= TIME_KILL:
    exit()

# Step 3: UPDATE — advance trail_stop for the NEXT bar
trail_stop = max(trail_stop, bar.close - trail_distance)
```

This framework also handles the **first trail bar** separately: on the bar where the
initial target is hit, `continue` is called immediately (skipping all further
processing). On the *next* bar (the first trail bar), only **update** is performed —
no check — because the trail was just initialized at breakeven and hasn't had a full
bar to develop. Checking on this bar would be equivalent to checking against an
unvalidated initialization level.

```python
if first_trail_bar:
    first_trail_bar = False
    trail_stop = max(trail_stop, bar.close - TRAIL_PTS)  # update only
    # then EOD/timekill checks
else:
    # check → EOD/timekill → update
```

### Why pct_trail_stop ≈ 100% on NQ 1-Min

For the GLOBEX/STOP NQ scaled exit with a 1.25 pt trail, the test results show that
virtually all second-half exits occur via trail stop rather than EOD or time kill.
This is correct and expected.

The trail stop is updated to `max(trail_stop, close − 1.25)` on each bar. On the next
bar, the trail triggers if `low ≤ previous_close − 1.25`. This asks: *did this bar
trade more than 1.25 pts below the prior bar's close?*

For NQ 1-minute bars, which have a typical range of 5–15 pts, any small momentum
stall or brief pullback easily produces a low that is 1.25+ pts below the prior close.
On a day where price runs 40 pts after the breakout, this happens within 3–5 bars of
the highest close.

The 1.25 pt trail is intentionally tight — it is designed to lock in profits quickly
and capture the full initial momentum surge, not to hold through multi-hour trend days.

---

## 3. Data Integrity Requirements

Every bar dataset entering the simulation passes `verify_integrity()` which asserts:

1. **Timezone-aware index** — must be `America/New_York`. A tz-naive index causes
   silent errors when comparing bar timestamps to ET session boundaries. Operations
   like `between_time("09:30", "16:00")` silently return wrong results on naive indices.

2. **No duplicate timestamps** — duplicate index entries cause `prev_high` lookups
   to return incorrect values and inflate trade counts.

3. **Monotonically increasing index** — required for `shift(1)` and `rolling()` to
   produce correct look-back windows.

4. **No NaN timestamps** — NaT entries in the index corrupt any join or time comparison.

These checks run on every cache load and every Databento fetch. A violation raises
`ValueError` with a descriptive message before any simulation code executes.

---

## 4. Prior-Day Range Computation

The strategy's entry trigger depends on the prior session's high and low. These are
computed from **RTH bars only** (09:30–16:00 ET), not from the full 23/7 Globex
session. This matches how the strategy is specified (prior RTH range) and avoids
overnight price action contaminating the breakout level.

```python
day_hi = df.groupby("date")["High"].max()   # RTH-only max per day
day_lo = df.groupby("date")["Low"].min()    # RTH-only min per day

for i, d in enumerate(trading_days):
    if i == 0:
        continue
    prev_hi[d] = day_hi[trading_days[i - 1]]
    prev_lo[d] = day_lo[trading_days[i - 1]]
```

The `df` passed to this computation has already been filtered to RTH via
`between_time("09:30", "16:00")`. No look-ahead: `prev_hi[d]` is the prior
**completed** day's high — it cannot include any of day `d`'s data.

---

## 5. Session Isolation in the Inner Loop

Each trading day is processed in a fully isolated inner loop:

```python
for d in days_subset:
    day_bars = df[df["date"] == d]
    bars_list = list(day_bars.iterrows())
    # All position state initialized here, scoped to this day
    in_pos = False
    trail_stop = 0.0
    ...
    for bar_i, (ts, bar) in enumerate(bars_list):
        ...
```

`day_bars` contains only the bars for date `d`. An open position **cannot carry over**
to the next day. If a position is still open at the end of `bars_list`, it is silently
abandoned (this does not occur in practice because the 15:55 ET EOD exit and 120-bar
time kill cover all cases that reach end-of-session, except for trades entered in the
final minutes, which are filtered out by the 10:30 entry window close).

---

## 6. Cost Model

Every trade incurs `COST_RT = $7.49` per round trip, applied regardless of outcome
(stop, target, trail, EOD, or time kill). This covers:

- Exchange fees (NQ: ~$1.50/side)
- NFA regulatory fee (~$0.02/side)
- Clearing (~$0.25/side)
- Brokerage commission (~$1.25/side)

The $7.49 RT figure is consistent with a discount futures broker at standard retail
rates. No rebates or volume discounts are applied.

For the **scaled exit**, each half-position trade incurs **half** the commission at
execution, summing to `COST_RT` total per original entry:

```python
net = (gross1 + gross2) - COST_RT
```

This means the split exit has no cost advantage over the single exit — both pay the
same total commission for the same entry/exit cycle.
