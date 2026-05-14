from __future__ import annotations

import pandas as pd


GRANULARITY_FREQ = {
    "hora": "h",
    "dia": "D",
    # Semana fechando no sábado: domingo 00:00 -> sábado 23:59
    "semana": "W-SAT",
    "mes": "MS",
}


def _safe_value_columns(df: pd.DataFrame, requested: list[str]) -> list[str]:
    cols = [c for c in requested if c in df.columns]
    if not cols:
        raise ValueError("Nenhuma série selecionada está disponível nos dados.")
    return cols


def _aggregate(df: pd.DataFrame, granularity: str, value_columns: list[str]) -> pd.DataFrame:
    freq = GRANULARITY_FREQ.get(granularity, "h")
    grouped = (
        df.groupby(pd.Grouper(key="datetime", freq=freq))[value_columns]
        .sum()
        .reset_index()
        .sort_values("datetime")
    )
    return grouped


def _rename_with_prefix(df: pd.DataFrame, prefix: str, value_columns: list[str]) -> pd.DataFrame:
    rename_map = {col: f"{prefix} | {col}" for col in value_columns}
    return df.rename(columns=rename_map)


def aggregate_volume(df: pd.DataFrame, controls: dict) -> pd.DataFrame:
    """Aggregate PNCT volumes from the hourly seed column.

    If controls["sentido"] == "Todos", returns 3 curves: Ambos, C, D.
    """
    if df.empty:
        return df.copy()

    granularity = str(controls.get("granularity", "hora"))
    requested_values = controls.get("value_columns", ["total_geral"])
    value_columns = _safe_value_columns(df, list(requested_values))

    sentido = str(controls.get("sentido", "Ambos"))

    if sentido != "Todos":
        return _aggregate(df, granularity, value_columns)

    # Sentido = Todos: gera 3 curvas (Ambos, C e D)
    agg_all = _aggregate(df, granularity, value_columns)
    agg_c = _aggregate(df[df["sentido"] == "C"], granularity, value_columns)
    agg_d = _aggregate(df[df["sentido"] == "D"], granularity, value_columns)

    agg_all = _rename_with_prefix(agg_all, "Ambos", value_columns)
    agg_c = _rename_with_prefix(agg_c, "C", value_columns)
    agg_d = _rename_with_prefix(agg_d, "D", value_columns)

    merged = agg_all.merge(agg_c, on="datetime", how="outer").merge(agg_d, on="datetime", how="outer")
    merged = merged.fillna(0).sort_values("datetime")

    return merged
