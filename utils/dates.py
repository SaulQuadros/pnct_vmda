from __future__ import annotations

import pandas as pd


def limit_end_to_max_days(start: pd.Timestamp, end: pd.Timestamp, max_days: int) -> pd.Timestamp:
    """Clamp end to at most max_days from start (inclusive of start day)."""
    max_end = start + pd.Timedelta(days=max_days) - pd.Timedelta(seconds=1)
    return min(end, max_end)


def day_bounds(day: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(day).normalize()
    end = start + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    return start, end


def month_bounds(any_day_in_month: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(any_day_in_month).replace(day=1).normalize()
    end = (start + pd.offsets.MonthEnd(1)).replace(hour=23, minute=59, second=59)
    return start, end


def year_bounds(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(year=int(year), month=1, day=1)
    end = pd.Timestamp(year=int(year), month=12, day=31, hour=23, minute=59, second=59)
    return start, end
