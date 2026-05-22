"""
Nexus Quant Research — Data Loader
====================================
Loads 1-minute OHLCV bar data for futures continuous contracts and performs
rigorous integrity validation before any strategy logic touches the data.

For data acquisition, see docs/methodology.md. The recommended path is
Databento's free tier (GLBX.MDP3 dataset, ohlcv-1m schema) for NQ/ES/MNQ/MES
continuous contracts. Any 1-minute futures parquet with the following structure
also works directly via ``load_from_parquet()``:

  - Index: timezone-aware DatetimeIndex (America/New_York)
  - Columns: Open, High, Low, Close, Volume (case-insensitive; will be normalized)

Data directory resolution:
  1. Set NEXUS_DATA_DIR environment variable to your data folder, OR
  2. Place parquet files in a ./data/ subdirectory relative to your working dir.

Integrity checks enforced on every load:
  - Index is tz-aware in America/New_York
  - No NaN timestamps
  - No duplicate indices
  - Monotonically increasing index
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ET_TZ     = "America/New_York"
RTH_START = pd.Timestamp("09:30").time()
RTH_END   = pd.Timestamp("16:00").time()

# Data directory: override with NEXUS_DATA_DIR environment variable.
_DATA_DIR = Path(os.getenv("NEXUS_DATA_DIR", "./data"))


# ---------------------------------------------------------------------------
# Integrity verification
# ---------------------------------------------------------------------------

def verify_integrity(df: pd.DataFrame, label: str = "") -> None:
    """
    Assert all four integrity conditions on a bar DataFrame:

      1. Index is tz-aware America/New_York
      2. No NaN timestamps
      3. No duplicate indices
      4. Monotonically increasing index

    Raises
    ------
    ValueError
        On the first violated condition, with a descriptive message.

    Parameters
    ----------
    df : pd.DataFrame
        Bar DataFrame with a DatetimeIndex.
    label : str
        Optional label prepended to error messages for easier diagnosis.
    """
    tag = f"[{label}] " if label else ""

    # 1. tz-aware
    if df.index.tz is None:
        raise ValueError(
            f"{tag}Index is tz-naive; must be tz-aware America/New_York. "
            "Use _to_et() or load_from_parquet() to localize."
        )
    tz_str = str(df.index.tz)
    if not any(s in tz_str for s in ("New_York", "EST", "EDT", "US/Eastern")):
        raise ValueError(
            f"{tag}Index tz is {df.index.tz!r}; expected America/New_York. "
            "Convert with df.index.tz_convert('America/New_York')."
        )

    # 2. No NaN timestamps
    if df.index.isna().any():
        raise ValueError(f"{tag}Index contains NaN timestamps.")

    # 3. No duplicates
    dups = df.index.duplicated()
    if dups.any():
        n_dups = int(dups.sum())
        raise ValueError(
            f"{tag}Index has {n_dups} duplicate timestamp(s). "
            "Use df[~df.index.duplicated(keep='first')] to deduplicate."
        )

    # 4. Monotonically increasing
    if not df.index.is_monotonic_increasing:
        raise ValueError(
            f"{tag}Index is not monotonically increasing. "
            "Use df.sort_index() to fix."
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _filter_rth(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only bars within the 09:30–16:00 ET regular trading session."""
    if df.empty:
        return df
    mask = (df.index.time >= RTH_START) & (df.index.time <= RTH_END)
    return df[mask].copy()


def _to_et(df: pd.DataFrame) -> pd.DataFrame:
    """Convert or localize a DataFrame's DatetimeIndex to America/New_York."""
    df = df.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(ET_TZ)
    else:
        df.index = df.index.tz_convert(ET_TZ)
    return df


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename OHLCV columns to title-case (Open, High, Low, Close, Volume).
    Handles any capitalization variant (open, OPEN, Open, etc.).
    """
    rename = {}
    for col in df.columns:
        lc = col.lower()
        if lc in ("open", "high", "low", "close", "volume"):
            rename[col] = lc.capitalize()
    if rename:
        df = df.rename(columns=rename)
    return df


# ---------------------------------------------------------------------------
# Public: load from parquet (primary path for reproducibility)
# ---------------------------------------------------------------------------

def load_from_parquet(path: str | Path, rth_only: bool = True) -> pd.DataFrame:
    """
    Load a pre-downloaded parquet file of 1-minute bar data.

    This is the recommended entry point for reproducing published results
    without a live Databento subscription.

    Parameters
    ----------
    path : str or Path
        Path to a parquet file with OHLCV 1-minute bar data.
        Index must be a DatetimeIndex (tz-aware or UTC; will be converted).
        Columns must include Open/High/Low/Close/Volume (case-insensitive).
    rth_only : bool
        If True (default), filter to 09:30–16:00 ET regular trading hours.
        Set to False to keep extended/overnight bars.

    Returns
    -------
    pd.DataFrame
        Validated bar DataFrame with tz-aware (America/New_York) DatetimeIndex.

    Raises
    ------
    FileNotFoundError
        If the parquet file does not exist.
    ValueError
        If the loaded data fails integrity checks.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Parquet file not found: {path}\n"
            "See docs/methodology.md for data acquisition instructions."
        )

    logger.info(f"Loading parquet: {path}")
    df = pd.read_parquet(path)
    df = _normalize_columns(df)
    df = _to_et(df)

    required = {"Open", "High", "Low", "Close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Parquet file is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df.sort_index()

    if rth_only:
        df = _filter_rth(df)

    verify_integrity(df, label=path.name)
    logger.info(f"Loaded {len(df):,} bars ({df.index[0]} → {df.index[-1]})")
    return df


# ---------------------------------------------------------------------------
# Public: load via Databento (requires DATABENTO_API_KEY)
# ---------------------------------------------------------------------------

def load_1m_bars(
    symbol: str,
    start: str = "2024-01-02",
    end: str = "2026-01-01",
    force_refresh: bool = False,
    rth_only: bool = True,
) -> tuple[pd.DataFrame, str]:
    """
    Load 1-minute OHLCV bars for a futures continuous contract from Databento,
    with local parquet caching.

    Requires DATABENTO_API_KEY environment variable. The cache is stored in
    NEXUS_DATA_DIR (default: ./data/).

    Parameters
    ----------
    symbol : str
        Databento continuous contract symbol, e.g. "NQ.c.0", "MNQ.c.0",
        "ES.c.0", "MES.c.0".
    start : str
        Start date in YYYY-MM-DD format.
    end : str
        End date in YYYY-MM-DD format (will be passed to Databento as-is).
    force_refresh : bool
        If True, bypass the local cache and fetch fresh from Databento.
    rth_only : bool
        If True (default), filter to 09:30–16:00 ET regular trading hours.

    Returns
    -------
    tuple[pd.DataFrame, str]
        (bar_dataframe, source_label) where source_label describes the data origin.

    Raises
    ------
    RuntimeError
        If DATABENTO_API_KEY is not set, or if the fetch fails and no cache exists.
    ValueError
        If the loaded data fails integrity checks.
    """
    api_key = os.getenv("DATABENTO_API_KEY")
    if not api_key:
        raise RuntimeError(
            "DATABENTO_API_KEY is not set.\n"
            "Set it in your shell: export DATABENTO_API_KEY=your_key_here\n"
            "Or in .env file (never commit .env to version control).\n"
            "Alternatively, use load_from_parquet() if you already have data."
        )

    sym_short = symbol.split(".")[0]
    rth_tag = "rth" if rth_only else "full"
    cache_name = f"{sym_short}_1m_{rth_tag}_{start}_{end}.parquet"
    cache_path = _DATA_DIR / cache_name

    if not force_refresh and cache_path.exists():
        logger.info(f"Loading cached 1m bars from {cache_path}")
        df = pd.read_parquet(cache_path)
        df = _normalize_columns(df)
        df = _to_et(df)
        if rth_only:
            df = _filter_rth(df)
        verify_integrity(df, label=f"{sym_short} cache")
        return df, f"{symbol} 1m [{rth_tag}] [CACHED]"

    import databento as db

    logger.info(f"Fetching {symbol} from Databento [{start} → {end}] rth_only={rth_only}")
    client = db.Historical(api_key)

    data = client.timeseries.get_range(
        dataset="GLBX.MDP3",
        symbols=[symbol],
        stype_in="continuous",
        schema="ohlcv-1m",
        start=start,
        end=end,
    )
    df_raw = data.to_df()
    df_raw = _normalize_columns(df_raw)
    df_raw = _to_et(df_raw)
    df_raw = df_raw.dropna(how="all")

    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df_raw.columns]
    df_raw = df_raw[keep]

    if rth_only:
        df_raw = _filter_rth(df_raw)

    verify_integrity(df_raw, label=f"{sym_short} databento")

    # Atomic cache write
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.parquet")
    df_raw.to_parquet(tmp)
    tmp.rename(cache_path)
    logger.info(f"Cached {sym_short} 1m bars to {cache_path}")

    return df_raw, f"{symbol} (Databento GLBX.MDP3 1m [{rth_tag}])"


# ---------------------------------------------------------------------------
# ATR14 on 5-minute bars
# ---------------------------------------------------------------------------

def compute_atr14_5m(df_1m: pd.DataFrame) -> pd.Series:
    """
    Resample 1-minute bars to 5-minute, compute ATR(14) with EMA smoothing,
    and apply .shift(1) to prevent look-ahead bias.

    The shift means the ATR value available at any bar reflects only
    information from prior bars — the current bar does not influence its
    own ATR value.

    Parameters
    ----------
    df_1m : pd.DataFrame
        1-minute bar DataFrame with Open/High/Low/Close columns.

    Returns
    -------
    pd.Series
        ATR14 values indexed by 5-minute bar timestamps (shifted by 1 bar).
        Align back to 1-minute bars as needed via .reindex() + .ffill().
    """
    df_5m = df_1m.resample("5min").agg({
        "Open":   "first",
        "High":   "max",
        "Low":    "min",
        "Close":  "last",
        "Volume": "sum",
    }).dropna(subset=["Open", "Close"])

    high  = df_5m["High"]
    low   = df_5m["Low"]
    close = df_5m["Close"]
    prev  = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev).abs(),
        (low  - prev).abs(),
    ], axis=1).max(axis=1)

    # EMA-smoothed ATR (Wilder's: span=14, adjust=False)
    atr14 = tr.ewm(span=14, adjust=False).mean()

    # Shift by 1 bar: current bar uses ATR from the prior bar only
    atr14_shifted = atr14.shift(1)
    atr14_shifted.name = "ATR14"
    return atr14_shifted
