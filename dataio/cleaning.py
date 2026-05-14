from __future__ import annotations

import re
import pandas as pd

from core.config import (
    DATE_COL,
    DIRECTION_COL,
    HOUR_COL,
    PNCT_CLASS_COLUMNS,
)


CLASS_CODE_PATTERN = re.compile(r"^\((?P<code>[A-L])\)")


def _ensure_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


def _normalize_class_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize PNCT class columns by code prefix like '(A)', '(B)', ..."""
    rename_map: dict[str, str] = {}
    for col in df.columns:
        if not isinstance(col, str):
            continue
        match = CLASS_CODE_PATTERN.match(col.strip())
        if not match:
            continue
        code = match.group("code")
        target = PNCT_CLASS_COLUMNS.get(code)
        if target and col != target:
            rename_map[col] = target

    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def normalize_pnct_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize PNCT columns and create a datetime seed column.

    Output guarantees:
    - datetime: hourly timestamp built from Data + Hora
    - sentido: uppercase string (C/D)
    - PNCT class columns are numeric when present
    """
    out = df.copy()

    # Normalize class columns even if naming differs (accents, etc.)
    out = _normalize_class_columns(out)

    missing = [c for c in (DATE_COL, HOUR_COL, DIRECTION_COL) if c not in out.columns]
    if missing:
        raise ValueError(f"CSV PNCT sem colunas obrigatórias: {missing}")

    date_series = pd.to_datetime(out[DATE_COL], dayfirst=True, errors="coerce")
    hour_series = pd.to_numeric(out[HOUR_COL], errors="coerce").fillna(0).astype(int)

    out["datetime"] = date_series + pd.to_timedelta(hour_series, unit="h")
    out["date"] = out["datetime"].dt.date

    out["sentido"] = out[DIRECTION_COL].astype(str).str.upper().str.strip()

    class_columns = [col for col in PNCT_CLASS_COLUMNS.values() if col in out.columns]
    out = _ensure_numeric(out, class_columns)

    # Drop rows where datetime could not be parsed
    out = out[out["datetime"].notna()].copy()

    return out
