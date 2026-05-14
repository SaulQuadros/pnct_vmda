from __future__ import annotations

import pandas as pd
import streamlit as st

from core.config import DEFAULTS
from domain.pnct_groups import available_series_columns, series_label_map
from utils.dates import day_bounds, year_bounds


def render_uploader():
    st.sidebar.header("Entrada")
    uploaded_file = st.sidebar.file_uploader(
        "Upload do CSV PNCT",
        type=["csv"],
        accept_multiple_files=False,
    )
    return uploaded_file


def _date_limits(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    min_dt = pd.Timestamp(df["datetime"].min()).normalize()
    max_dt = pd.Timestamp(df["datetime"].max()).normalize()
    return min_dt, max_dt


def _same_day_next_month(date_value: pd.Timestamp) -> pd.Timestamp:
    return (pd.Timestamp(date_value) + pd.DateOffset(months=1)).normalize()


def render_controls(df: pd.DataFrame) -> dict:
    st.sidebar.header("Configurações")

    min_date, max_date = _date_limits(df)
    min_date_only = min_date.date()
    max_date_only = max_date.date()

    sentido = st.sidebar.radio(
        "Sentido",
        ["Todos", "Ambos", "C", "D"],
        index=0,
        help="Todos: mostra curvas de Ambos, C e D simultaneamente.",
    )

    timeframe_label = st.sidebar.selectbox(
        "Timeframe de análise",
        ["Hora", "Dia", "Semana", "Mês"],
        index=0,
        help=(
            "Hora: 1 dia. Dia: até o mesmo dia do mês seguinte. "
            "Semana: semanas dentro de um mês. Mês: meses de um ano."
        ),
    )

    start_datetime: pd.Timestamp | None = None
    end_datetime: pd.Timestamp | None = None
    granularity = "hora"
    max_days_window: int | None = None

    if timeframe_label == "Hora":
        st.sidebar.caption("Para hora, selecione apenas um dia.")
        dia_default = min_date_only
        dia = st.sidebar.date_input(
            "Dia",
            value=dia_default,
            min_value=min_date_only,
            max_value=max_date_only,
            key="tf_hora_dia",
        )
        start_datetime, end_datetime = day_bounds(pd.Timestamp(dia))
        granularity = "hora"

    elif timeframe_label == "Dia":
        st.sidebar.caption("Para dia, a data final pode ir até o mesmo dia do mês seguinte.")
        start_default = min_date_only

        start_date = st.sidebar.date_input(
            "Início",
            value=start_default,
            min_value=min_date_only,
            max_value=max_date_only,
            key="tf_dia_inicio",
        )

        max_end = min(max_date, _same_day_next_month(pd.Timestamp(start_date)))

        end_default = min(max_end, max_date)
        end_date = st.sidebar.date_input(
            "Fim",
            value=end_default,
            min_value=start_date,
            max_value=max_end,
            key="tf_dia_fim",
        )

        if end_date < start_date:
            end_date = start_date

        end_ts = pd.Timestamp(end_date)
        if end_ts > max_end:
            end_ts = max_end

        start_datetime = pd.Timestamp(start_date).normalize()
        end_datetime = end_ts.replace(hour=23, minute=59, second=59)
        granularity = "dia"
        max_days_window = None

    elif timeframe_label == "Semana":
        st.sidebar.caption("Para semana, selecione um período (semanas fechando no sábado).")
        ano_base = max_date.year
        start_default = max(min_date_only, pd.Timestamp(year=ano_base, month=1, day=1).date())
        end_default = min(max_date_only, pd.Timestamp(year=ano_base, month=12, day=31).date())

        start_date = st.sidebar.date_input(
            "Início",
            value=start_default,
            min_value=min_date_only,
            max_value=max_date_only,
            key="tf_semana_inicio",
        )
        end_date = st.sidebar.date_input(
            "Fim",
            value=end_default,
            min_value=start_date,
            max_value=max_date_only,
            key="tf_semana_fim",
        )

        if end_date < start_date:
            end_date = start_date

        start_datetime = pd.Timestamp(start_date).normalize()
        end_datetime = pd.Timestamp(end_date).replace(hour=23, minute=59, second=59)
        granularity = "semana"

    elif timeframe_label == "Mês":
        st.sidebar.caption("Para mês, selecione um ano (serão plotados os 12 meses).")
        ano_default = int(min_date.year) if min_date.year <= max_date.year else DEFAULTS.default_year
        ano = st.sidebar.number_input(
            "Ano",
            min_value=int(min_date.year),
            max_value=int(max_date.year),
            value=int(ano_default),
            step=1,
            key="tf_mes_ano",
        )
        start_datetime, end_datetime = year_bounds(int(ano))
        granularity = "mes"

    st.sidebar.header("Séries")
    series_options = available_series_columns(df)
    label_map = series_label_map(series_options)

    series_default = ["total_geral"] if "total_geral" in series_options else series_options[:1]

    selected_series = st.sidebar.multiselect(
        "Quais volumes plotar?",
        options=series_options,
        default=series_default,
        format_func=lambda key: label_map.get(key, key),
    )

    controls = {
        "sentido": sentido,
        "timeframe_label": timeframe_label,
        "start_datetime": start_datetime,
        "end_datetime": end_datetime,
        "granularity": granularity,
        "value_columns": selected_series,
        "series_label_map": label_map,
        "max_days_window": max_days_window,
    }

    return controls
