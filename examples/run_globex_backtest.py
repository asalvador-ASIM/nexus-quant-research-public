"""
run_globex_backtest.py
======================
Runnable example that reproduces the published GLOBEX/STOP NQ results.

Usage
-----
# With a pre-downloaded parquet file:
    python examples/run_globex_backtest.py --parquet path/to/NQ_1m.parquet

# With Databento live fetch (requires DATABENTO_API_KEY env var):
    export DATABENTO_API_KEY=your_key_here
    python examples/run_globex_backtest.py

# Override partitions (ISO date strings):
    python examples/run_globex_backtest.py \\
        --train-end 2024-12-31 \\
        --val-end   2025-11-20 \\
        --test-end  2026-05-15

Data source
-----------
This script does NOT include market data. To reproduce results:

  Option A — Databento (recommended):
    1. Create a free account at https://databento.com
    2. Set DATABENTO_API_KEY in your environment
    3. Run this script — it fetches and caches NQ 1-min bars automatically

  Option B — Pre-downloaded parquet:
    1. Download NQ.c.0 ohlcv-1m from Databento, 2024-01-02 to 2026-05-15
    2. Export as parquet (columns: Open, High, Low, Close, Volume;
       index: DatetimeIndex, timezone-aware America/New_York)
    3. Pass --parquet path/to/file.parquet

Published results use GLBX.MDP3 NQ.c.0 continuous front-month, 1-min resolution.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure project root is importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from strategies.globex_stop_nq import run_backtest  # noqa: E402


# ---------------------------------------------------------------------------
# Databento fetch helper
# ---------------------------------------------------------------------------

def _fetch_databento(data_dir: Path) -> Path:
    """Download NQ 1-min bars from Databento and cache as parquet."""
    api_key = os.getenv("DATABENTO_API_KEY")
    if not api_key:
        print(
            "\nERROR: No parquet file found and DATABENTO_API_KEY is not set.\n"
            "\nTo reproduce results, do ONE of the following:\n"
            "\n  Option A — Set your Databento API key:\n"
            "    export DATABENTO_API_KEY=your_key_here\n"
            "    python examples/run_globex_backtest.py\n"
            "\n  Option B — Provide a pre-downloaded parquet file:\n"
            "    python examples/run_globex_backtest.py --parquet path/to/NQ_1m.parquet\n"
            "\n  Data required:\n"
            "    Dataset:    GLBX.MDP3\n"
            "    Symbol:     NQ.c.0  (continuous front-month NQ)\n"
            "    Schema:     ohlcv-1m\n"
            "    Date range: 2024-01-02 to 2026-05-15\n"
            "    Free tier available at: https://databento.com\n"
        )
        sys.exit(1)

    try:
        import databento as db
    except ImportError:
        print("ERROR: databento package not installed. Run: pip install databento")
        sys.exit(1)

    import pandas as pd

    out_path = data_dir / "NQ_1m_2024-2026.parquet"
    if out_path.exists():
        print(f"Using cached parquet: {out_path}")
        return out_path

    print("Fetching NQ.c.0 1-min bars from Databento (GLBX.MDP3) ...")
    client = db.Historical(api_key)
    data = client.timeseries.get_range(
        dataset="GLBX.MDP3",
        symbols=["NQ.c.0"],
        stype_in="continuous",
        schema="ohlcv-1m",
        start="2024-01-02",
        end="2026-05-16T00:00:00Z",
    )
    df = data.to_df()
    df.columns = [c.lower() for c in df.columns]
    df = df.rename(columns={
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "volume": "Volume",
    })
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep]

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("America/New_York")
    else:
        df.index = df.index.tz_convert("America/New_York")

    data_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp)
    tmp.rename(out_path)
    print(f"Saved to {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Result printer
# ---------------------------------------------------------------------------

def _print_results(report: dict) -> None:
    SEP = "=" * 72

    def _row(d: dict, keys: list) -> str:
        parts = []
        for k in keys:
            v = d.get(k)
            if v is None:
                parts.append(f"{k}: --")
            elif isinstance(v, float):
                parts.append(f"{k}: {v:.4g}")
            else:
                parts.append(f"{k}: {v}")
        return "  ".join(parts)

    CORE = [
        "n_trades", "gross_PF", "net_PF", "net_pnl",
        "win_rate", "mean_net_per_trade", "std_net_per_trade",
        "max_consecutive_losses",
    ]
    EXTRA = [
        "n_target_reached", "avg_post_target_continuation_pts",
        "pct_trail_stop", "pct_secondary_target",
    ]

    scopes = ["training", "validation", "test", "combined"]

    for label, key, extra in [
        ("BASELINE", "baseline", False),
        ("SCALED EXIT", "scaled_exit", True),
    ]:
        print(f"\n{SEP}\n{label}\n{SEP}")
        for s in scopes:
            d = report.get(key, {}).get(s, {})
            print(f"\n  [{s.upper()}]")
            print("  " + _row(d, CORE))
            if extra:
                print("  " + _row(d, EXTRA))

    print(f"\n{SEP}\nCOMPARISON (scaled − baseline)\n{SEP}")
    for s in scopes:
        c = report.get("comparison", {}).get(s, {})
        net_d  = c.get("net_pnl_delta", 0)
        pf_d   = c.get("net_pf_delta", 0)
        wr_d   = c.get("win_rate_delta", 0)
        mtr_d  = c.get("mean_trade_delta", 0)
        print(
            f"\n  [{s.upper()}]  "
            f"ΔnetPnl=${net_d:+.2f}  "
            f"ΔnetPF={pf_d:+.4f}  "
            f"Δwinrate={wr_d:+.4f}  "
            f"Δmean/trade=${mtr_d:+.2f}"
        )
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="GLOBEX/STOP NQ backtest — baseline + scaled exit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=None,
        help="Path to a pre-downloaded NQ 1-min parquet file.",
    )
    parser.add_argument(
        "--train-end",
        default="2024-12-31",
        help="Last date (inclusive) of the training partition. Default: 2024-12-31",
    )
    parser.add_argument(
        "--val-end",
        default="2025-11-20",
        help="Last date (inclusive) of the validation partition. Default: 2025-11-20",
    )
    parser.add_argument(
        "--test-end",
        default="2026-05-15",
        help="Last date (inclusive) of the test partition. Default: 2026-05-15",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "results" / "phase5_scaled_exit_report.json",
        help="Output path for JSON report.",
    )
    args = parser.parse_args()

    # Resolve data source
    data_dir = PROJECT_ROOT / "data"
    if args.parquet is not None:
        parquet_path = args.parquet
        if not parquet_path.exists():
            print(f"ERROR: parquet file not found: {parquet_path}")
            sys.exit(1)
    else:
        # Look for any parquet in data/
        candidates = sorted(data_dir.glob("*.parquet"))
        if candidates:
            parquet_path = candidates[-1]
            print(f"Found parquet: {parquet_path}")
        else:
            parquet_path = _fetch_databento(data_dir)

    # Build partition spec
    partitions = {
        "training":   ("2024-01-02", args.train_end),
        "validation": ("2025-01-01", args.val_end),
        "test":       (
            # day after val_end
            str(
                __import__("pandas").Timestamp(args.val_end).date()
                + __import__("datetime").timedelta(days=1)
            ),
            args.test_end,
        ),
    }

    # Run
    print(f"\nRunning GLOBEX/STOP NQ backtest on {parquet_path.name} ...\n")
    report = run_backtest(parquet_path, partitions=partitions)

    # Print
    _print_results(report)

    # Save JSON
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.json")
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2, default=str)
    tmp.rename(args.out)
    print(f"Report saved to {args.out}")


if __name__ == "__main__":
    main()
