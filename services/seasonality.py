from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd

from core.config import ALL_CLASS_CODES
from utils.dates import month_bounds, year_bounds


CLASS_CODES = [code for code in ALL_CLASS_CODES if code != "L"]

SERIES_ORDER: List[str] = (
    ["total_sem_L"]
    + [f"classe_{code}" for code in CLASS_CODES]
    + ["comerciais_leves", "comerciais_medios", "comerciais_pesados"]
)

SERIES_LABELS: Dict[str, str] = {
    "total_sem_L": "Total",
    "comerciais_leves": "VCL",
    "comerciais_medios": "VCM",
    "comerciais_pesados": "VCP",
}
for code in CLASS_CODES:
    SERIES_LABELS[f"classe_{code}"] = code


@dataclass(frozen=True)
class SeasonalityStatus:
    ok: bool
    message: str
    missing_days: Tuple[pd.Timestamp, ...] = ()


def _daily_reference(df_ref: pd.DataFrame) -> pd.DataFrame:
    if df_ref.empty:
        return pd.DataFrame()

    class_cols = [f"classe_{code}" for code in CLASS_CODES if f"classe_{code}" in df_ref.columns]
    group_cols = [
        col
        for col in ["comerciais_leves", "comerciais_medios", "comerciais_pesados"]
        if col in df_ref.columns
    ]
    cols = class_cols + group_cols
    if not cols:
        return pd.DataFrame()

    daily = df_ref.groupby(df_ref["datetime"].dt.date)[cols].sum().reset_index()
    daily = daily.rename(columns={daily.columns[0]: "data"})

    if class_cols:
        daily["total_sem_L"] = daily[class_cols].sum(axis=1)

    return daily


def _date_mask(dates: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    ts = pd.to_datetime(dates, errors="coerce").dt.normalize()
    return (ts >= start) & (ts <= end)


def compute_seasonality_factors(
    df_ref: pd.DataFrame,
    ref_start,
    ref_end,
) -> tuple[pd.DataFrame, SeasonalityStatus]:
    daily = _daily_reference(df_ref)
    if daily.empty:
        return pd.DataFrame(), SeasonalityStatus(False, "Sem dados PNCT para calcular sazonalidade.")

    start = pd.Timestamp(ref_start).normalize()
    end = pd.Timestamp(ref_end).normalize()
    if end < start:
        end = start

    period_days = pd.date_range(start, end, freq="D")
    available_days = set(pd.to_datetime(daily["data"]).dt.normalize())
    missing = [day for day in period_days if day not in available_days]
    if missing:
        return (
            pd.DataFrame(),
            SeasonalityStatus(
                False,
                "Sem dados PNCT para todos os dias do período selecionado.",
                tuple(missing),
            ),
        )

    week_period = start.to_period("W-SAT")
    week_start = week_period.start_time.normalize()
    week_end = week_period.end_time.normalize()
    month_start, month_end = month_bounds(start)
    year_start, year_end = year_bounds(start.year)

    period_mask = _date_mask(daily["data"], start, end)
    week_mask = _date_mask(daily["data"], week_start, week_end)
    month_mask = _date_mask(daily["data"], month_start, month_end)
    year_mask = _date_mask(daily["data"], year_start, year_end)

    rows: List[dict] = []
    days_in_period = len(period_days)

    for series in SERIES_ORDER:
        if series not in daily.columns:
            continue
        period_mean = daily.loc[period_mask, series].mean()
        week_mean = daily.loc[week_mask, series].mean()
        month_mean = daily.loc[month_mask, series].mean()
        year_mean = daily.loc[year_mask, series].mean()

        if days_in_period == 7:
            fs = 1.0
        elif period_mean and period_mean > 0:
            fs = week_mean / period_mean
        else:
            fs = float("nan")

        if week_mean and week_mean > 0:
            fm = month_mean / week_mean
        else:
            fm = float("nan")

        if month_mean and month_mean > 0:
            fa = year_mean / month_mean
        else:
            fa = float("nan")

        rows.append(
            {
                "serie": SERIES_LABELS.get(series, series),
                "fs": fs,
                "fm": fm,
                "fa": fa,
            }
        )

    if not rows:
        return pd.DataFrame(), SeasonalityStatus(False, "Sem séries PNCT suficientes para calcular sazonalidade.")

    factors = pd.DataFrame(rows)
    return factors, SeasonalityStatus(True, "OK")
