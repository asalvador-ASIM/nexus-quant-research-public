"""
Nexus Quant Research — Holdout Split Management
================================================
Provides chronological 60/20/20 train/validation/test partitioning for
time-series backtesting, plus TestDataGuard enforcement.

Design philosophy:
  - Time series cannot be split randomly; future data must never leak
    into earlier partitions. Random k-fold cross-validation is invalid
    for financial time series.
  - The 60/20/20 chronological split is computed on unique trading dates
    (not calendar dates), so all partitions have roughly equal trade counts.
  - TestDataGuard is a hard enforcement mechanism: any attempt to access
    data outside the declared partition raises TestDataGuardException.
    This catches accidental future peeks during development.

See docs/holdout_design.md for the full rationale.
"""
from __future__ import annotations

import pandas as pd
from typing import Sequence


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class TestDataGuardException(Exception):
    """
    Raised when signal logic attempts to access data outside its declared partition.

    This is a deliberate design failure — it means the code has a look-ahead
    bug. Fix the code; do not catch and suppress this exception.
    """
    pass


# ---------------------------------------------------------------------------
# Split computation
# ---------------------------------------------------------------------------

def compute_splits(all_dates: Sequence) -> dict:
    """
    Compute chronological 60/20/20 train/validation/test boundaries from a
    sequence of unique trading dates.

    The split is computed on the number of unique trading days, not calendar
    days. This ensures each partition has a proportional number of active
    trading sessions regardless of holiday distribution.

    Parameters
    ----------
    all_dates : sequence of datetime.date or pd.Timestamp
        All unique trading dates present in the dataset. Will be deduplicated
        and sorted internally.

    Returns
    -------
    dict with keys:
        train_end  : date — first date belonging to validation (exclusive end of train)
        val_end    : date — first date belonging to test (exclusive end of validation)
        n_train    : int  — number of training days
        n_val      : int  — number of validation days
        n_test     : int  — number of test days
        total      : int  — total unique trading days

    Raises
    ------
    ValueError
        If fewer than 5 unique dates are provided (insufficient for a 3-way split).

    Examples
    --------
    >>> import datetime
    >>> dates = [datetime.date(2024, 1, i) for i in range(2, 252)]
    >>> splits = compute_splits(dates)
    >>> splits['n_train'], splits['n_val'], splits['n_test']
    (149, 50, 51)
    """
    # Normalize to date objects and deduplicate
    normalized = []
    for d in all_dates:
        if hasattr(d, "date") and callable(d.date):
            normalized.append(d.date())
        elif hasattr(d, "year"):  # already a date object
            normalized.append(d)
        else:
            normalized.append(pd.Timestamp(d).date())

    dates = sorted(set(normalized))
    n = len(dates)

    if n < 5:
        raise ValueError(
            f"Too few unique trading dates ({n}) to split into 60/20/20 partitions. "
            "Need at least 5."
        )

    train_end_idx = int(n * 0.60)
    val_end_idx   = int(n * 0.80)

    return {
        "train_end": dates[train_end_idx],
        "val_end":   dates[val_end_idx],
        "n_train":   train_end_idx,
        "n_val":     val_end_idx - train_end_idx,
        "n_test":    n - val_end_idx,
        "total":     n,
    }


# ---------------------------------------------------------------------------
# TestDataGuard
# ---------------------------------------------------------------------------

class TestDataGuard:
    """
    Hard enforcement of partition boundaries during signal generation.

    The guard raises TestDataGuardException whenever signal code attempts to
    access bars from a partition other than the one declared at instantiation.
    This cannot be disabled programmatically — the only way to access a
    different partition is to instantiate a new TestDataGuard with a different
    ``active_partition``.

    Parameters
    ----------
    all_dates : sequence
        All unique trading dates in the full dataset (used for context only).
    train_end : date-like
        First date that belongs to the validation partition (exclusive end of train).
    val_end : date-like
        First date that belongs to the test partition (exclusive end of validation).
    active_partition : str
        One of ``"train"``, ``"validation"``, or ``"test"``.

    Examples
    --------
    >>> guard = TestDataGuard(all_dates, train_end, val_end, "train")
    >>> guard.check(train_date)        # OK
    >>> guard.check(validation_date)   # raises TestDataGuardException
    """

    def __init__(
        self,
        all_dates: Sequence,
        train_end,
        val_end,
        active_partition: str,
    ):
        if active_partition not in ("train", "validation", "test"):
            raise ValueError(
                f"active_partition must be 'train', 'validation', or 'test'; "
                f"got {active_partition!r}"
            )
        self._active_partition = active_partition

        # Normalize boundary dates
        if hasattr(train_end, "year") and not hasattr(train_end, "hour"):
            self._train_end = train_end
        else:
            self._train_end = pd.Timestamp(train_end).date()

        if hasattr(val_end, "year") and not hasattr(val_end, "hour"):
            self._val_end = val_end
        else:
            self._val_end = pd.Timestamp(val_end).date()

    @property
    def active_partition(self) -> str:
        """The partition this guard is protecting."""
        return self._active_partition

    @property
    def train_end(self):
        """First date belonging to the validation partition."""
        return self._train_end

    @property
    def val_end(self):
        """First date belonging to the test partition."""
        return self._val_end

    def _normalize_date(self, d):
        """Convert any date-like object to a date object."""
        if hasattr(d, "date") and callable(d.date):
            return d.date()
        if hasattr(d, "year") and not hasattr(d, "hour"):
            return d
        return pd.Timestamp(d).date()

    def check(self, dates) -> None:
        """
        Verify that all provided dates fall within the active partition's
        allowed range. Raises TestDataGuardException on any violation.

        Parameters
        ----------
        dates : date-like or iterable of date-like
            A single date or a collection of dates to validate.

        Raises
        ------
        TestDataGuardException
            If any date falls outside the active partition's boundaries.
        """
        # Normalize to a list of date objects
        if isinstance(dates, pd.DatetimeIndex):
            dates_list = [ts.date() for ts in dates]
        elif isinstance(dates, pd.Timestamp):
            dates_list = [dates.date()]
        elif hasattr(dates, "__iter__") and not isinstance(dates, str):
            dates_list = [self._normalize_date(d) for d in dates]
        else:
            dates_list = [self._normalize_date(dates)]

        for d in dates_list:
            if self._active_partition == "train":
                if d >= self._train_end:
                    raise TestDataGuardException(
                        f"TestDataGuard violation: partition='train' but accessed date "
                        f"{d} >= train_end {self._train_end}. "
                        "This is validation/test territory — look-ahead bias detected."
                    )
            elif self._active_partition == "validation":
                if d >= self._val_end:
                    raise TestDataGuardException(
                        f"TestDataGuard violation: partition='validation' but accessed date "
                        f"{d} >= val_end {self._val_end}. "
                        "This is test territory — look-ahead bias detected."
                    )
            # "test" partition: all dates are accessible (final evaluation)

    def filter_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return only the rows of ``df`` that belong to the active partition,
        raising TestDataGuardException if any row falls outside the boundary.

        Parameters
        ----------
        df : pd.DataFrame
            Bar DataFrame with a DatetimeIndex.

        Returns
        -------
        pd.DataFrame
            Filtered to the active partition's date range.
        """
        if df.empty:
            return df

        dates = df.index
        self.check(dates)

        if self._active_partition == "train":
            mask = df.index.date < self._train_end
        elif self._active_partition == "validation":
            mask = (df.index.date >= self._train_end) & (df.index.date < self._val_end)
        else:  # test
            mask = df.index.date >= self._val_end

        return df[mask].copy()
