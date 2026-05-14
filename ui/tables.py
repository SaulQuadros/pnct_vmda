from __future__ import annotations

import pandas as pd
import streamlit as st

from domain.pnct_groups import series_label


def _pretty_label(name: str) -> str:
    if "|" in name:
        prefix, raw = [part.strip() for part in name.split("|", 1)]
        return f"{prefix} — {series_label(raw)}"
    return series_label(name)


def render_summary_table(df_agg: pd.DataFrame, controls: dict) -> None:
    if df_agg.empty:
        return

    y_cols = [c for c in df_agg.columns if c != "datetime"]
    if not y_cols:
        return

    totals = df_agg[y_cols].sum().to_frame(name="volume_total")
    totals.index = [_pretty_label(idx) for idx in totals.index]
    totals.index.name = "serie"

    st.subheader("Resumo")
    st.dataframe(totals, use_container_width=True)
