from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st

from dataio.loader import load_volumetry_excel
from domain.pnct_groups import available_series_columns, series_label_map
from services.volumetry_export import build_volumetry_diagnostic_excel
from services.volumetry_stats import (
    WEEKDAY_ORDER_PT,
    build_base_from_pnct,
    describe_hourly,
    probability_in_band,
    split_stats_by_weekday,
)


def _fmt_int(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    try:
        return f"{float(x):,.0f}".replace(",", ".")
    except Exception:
        return "—"


def _fmt_float(x, nd=4) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    try:
        return f"{float(x):.{nd}f}".replace(".", ",")
    except Exception:
        return "—"


def _render_statistical_glossary() -> None:
    with st.expander("Glossário Estatístico"):
        st.markdown("**Resumo executivo**")
        st.markdown(
            """
            - **O que esta análise entrega**: probabilidade de um volume ocorrer em uma faixa e diagnóstico estatístico por dia/hora.
            - **Quando usar Empírico**: leitura direta do histórico observado.
            - **Quando usar ECDF**: leitura acumulada mais suave que a contagem pura.
            - **Quando usar KDE**: suavização contínua da distribuição (útil em amostras com variação irregular).
            - **Como ler IC95%**: faixa de incerteza da probabilidade estimada.
            - **Como ler N e k**: `N` é quantidade de observações; `k` é quantas caem no evento.
            - **Como ler o Excel**: `Base_Dados` é a base; abas por dia trazem estatísticas por hora e série.
            """
        )
        st.markdown("**Detalhe técnico**")
        st.markdown(
            """
            **Modelos de probabilidade**

            - **Empírico (contagem na faixa)**: estima a probabilidade por frequência observada na amostra.
            - **ECDF (interpolada)**: usa a função de distribuição empírica acumulada com interpolação linear.
            - **KDE (suavizada)**: estima uma densidade contínua por kernel gaussiano e integra na faixa do evento.

            **Intervalo de confiança (IC95%)**

            - **Wilson**: intervalo binomial robusto para proporções.
            - **Bootstrap**: reamostragem para estimar incerteza da probabilidade.
            - **Auto**: Wilson para Empírico/ECDF e Bootstrap para KDE.

            **Variáveis da consulta**

            - **Volume-alvo**: valor central de referência.
            - **Tolerância (%)**: amplitude relativa da faixa.
            - **Evento**: intervalo `[band_low, band_high]` ao redor do alvo.
            - **p (Probabilidade)**: chance estimada de o volume cair na faixa do evento.
            - **N**: tamanho da amostra (número de observações válidas).
            - **k**: número de observações dentro da faixa do evento.
            - **Percentil do alvo**: `P(X <= alvo)` pela distribuição empírica.

            **Indicadores da tabela de diagnóstico**

            - **Média / Mediana**: tendência central.
            - **DesvPad**: dispersão absoluta.
            - **CV**: dispersão relativa (`DesvPad / Média`).
            - **P10 / P90**: percentis 10% e 90%.
            - **Min / Max**: limites observados.
            - **Skew**: assimetria da distribuição.
            - **Forma**: classificação textual da assimetria.

            **Colunas do Excel (diagnóstico de volumetria)**

            - **Base_Dados**: `DateTime`, `Data`, `DiaSemana`, `Hora`, `Vol_C`, `Vol_D`, `Vol_Total`.
            - **Abas por dia** (`Segunda` ... `Domingo`): estatísticas por hora e por série (`C`, `D`, `Total`).

            """
        )


@st.cache_data(show_spinner=False)
def _cached_build_base_from_pnct(df: pd.DataFrame, series_col: str) -> pd.DataFrame:
    return build_base_from_pnct(df, series_col)


@st.cache_data(show_spinner=False)
def _cached_describe(base_df: pd.DataFrame) -> pd.DataFrame:
    return describe_hourly(base_df)


def render_volumetry_stats_tool(df_pnct: pd.DataFrame) -> None:
    st.divider()
    st.subheader("Ferramenta Estatística • Volumetria por hora (C, D e Total)")
    st.caption(
        "Gera diagnóstico por dia da semana e hora (0–23) e permite consultar a probabilidade de um volume-alvo "
        "(com IC95%) via método empírico, ECDF (interpolada) ou KDE (suavizada)."
    )

    src = st.radio(
        "Fonte de dados",
        options=["Usar o CSV PNCT carregado", "Upload de Excel do Diagnóstico"],
        horizontal=True,
        key="vol_src",
    )

    base_df = None

    if src == "Usar o CSV PNCT carregado":
        series_cols = available_series_columns(df_pnct)
        if not series_cols:
            st.warning("Não encontrei séries agregáveis no CSV atual.")
            return
        labels = series_label_map(series_cols)
        series_col = st.selectbox(
            "Série para volumetria (base)",
            options=series_cols,
            format_func=lambda k: labels.get(k, k),
            index=series_cols.index("total_geral") if "total_geral" in series_cols else 0,
            key="vol_series",
        )
        base_df = _cached_build_base_from_pnct(df_pnct, series_col)

    else:
        up = st.file_uploader(
            "Envie um Excel com a aba Base_Dados (DateTime/Data/DiaSemana/Hora/Vol_C/Vol_D/Vol_Total)",
            type=["xlsx"],
            key="vol_xlsx",
        )
        if not up:
            st.info("Envie um Excel para habilitar a análise.")
            return
        base_df = load_volumetry_excel(up)

    if base_df is None or base_df.empty:
        st.warning("Sem dados para análise.")
        return

    stats_long = _cached_describe(base_df)
    by_day = split_stats_by_weekday(stats_long)

    st.markdown("**Consulta de probabilidade (por dia/hora)**")

    row1 = st.columns(4)
    day_sel = row1[0].selectbox("Dia da semana", WEEKDAY_ORDER_PT, key="q_day")
    hour_sel = row1[1].number_input("Hora (0–23)", min_value=0, max_value=23, value=8, step=1, key="q_hour")
    tipo_sel = row1[2].selectbox("Série", ["C", "D", "Total"], key="q_tipo")
    method_ui = row1[3].selectbox(
        "Método",
        options=[
            ("empirical", "Empírico (contagem na faixa)"),
            ("ecdf", "ECDF (interpolada)"),
            ("kde", "KDE (suavizada)"),
        ],
        format_func=lambda t: t[1],
        key="q_method",
    )[0]

    row2 = st.columns(4)
    target = row2[0].number_input("Volume-alvo", min_value=0, value=500, step=1, key="q_target")
    tol = row2[1].number_input("Tolerância (%)", min_value=0.0, value=10.0, step=1.0, key="q_tol")
    ci_ui = row2[2].selectbox(
        "IC95%",
        options=[
            ("auto", "Auto (Wilson p/ empírico/ECDF; bootstrap p/ KDE)"),
            ("wilson", "Wilson (binomial)"),
            ("bootstrap", "Bootstrap"),
        ],
        format_func=lambda t: t[1],
        key="q_ci",
    )[0]
    n_boot = row2[3].slider("Bootstrap (repetições)", min_value=200, max_value=2000, value=500, step=100, key="q_boot")

    st.markdown("---")

    if "DiaSemana" not in base_df.columns or "Hora" not in base_df.columns:
        st.error("A Base_Dados precisa conter as colunas 'DiaSemana' e 'Hora'.")
        return

    col_map = {"C": "Vol_C", "D": "Vol_D", "Total": "Vol_Total"}
    vcol = col_map[tipo_sel]
    if vcol not in base_df.columns:
        st.error(f"A Base_Dados não contém a coluna {vcol}.")
        return

    sample = base_df[(base_df["DiaSemana"] == day_sel) & (base_df["Hora"] == hour_sel)][vcol]
    res = probability_in_band(
        values=sample,
        target=float(target),
        tol_pct=float(tol),
        method=method_ui,
        ci_method=ci_ui,
        n_boot=int(n_boot),
    )

    if np.isnan(res.p):
        st.warning("Sem dados suficientes para essa combinação (dia/hora/série).")
    else:
        lo = f"{res.band_low:.2f}".replace(".", ",")
        hi = f"{res.band_high:.2f}".replace(".", ",")
        p_pct = f"{100*res.p:.1f}%".replace(".", ",")
        ci_pct = "—"
        if res.ci_low is not None and res.ci_high is not None:
            ci_pct = f"{100*res.ci_low:.1f}% – {100*res.ci_high:.1f}%".replace(".", ",")
        perc_txt = f"{100*res.percentile:.1f}%".replace(".", ",")

        m1, m2, m3, m4, m5 = st.columns(5)
        st.markdown(
            """
            <style>
            div[data-testid="stMetricLabel"] > div {
                font-size: 0.78rem !important;
            }
            div[data-testid="stMetricValue"] > div {
                font-size: 1.05rem !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        m1.metric("Probabilidade", p_pct)
        m2.metric("IC95%", ci_pct)
        m3.metric("N", f"{res.n}")
        m4.metric("k", f"{res.k}")
        m5.metric("Percentil", perc_txt)

        st.success(f"Evento: {lo} ≤ V ≤ {hi}")
        st.caption(f"método: {res.method} • CI: {res.ci_method}")

        ctx = stats_long[
            (stats_long["DiaSemana"] == day_sel)
            & (stats_long["Hora"] == hour_sel)
            & (stats_long["Tipo"] == tipo_sel)
        ]
        if not ctx.empty:
            r = ctx.iloc[0]
            st.markdown(
                "**Contexto (histórico)**  "
                f"N={int(r['N'])} • Média={_fmt_int(r['Média'])} • Mediana={_fmt_int(r['Mediana'])} • "
                f"P10={_fmt_int(r['P10'])} • P90={_fmt_int(r['P90'])} • Skew={_fmt_float(r['Skew'], 3)}"
            )

    export_col1, export_col2 = st.columns([1, 3])
    with export_col1:
        if st.button("Gerar Excel do diagnóstico", key="vol_export"):
            try:
                excel_bytes = build_volumetry_diagnostic_excel(base_df)
                st.download_button(
                    "Baixar Excel",
                    data=excel_bytes,
                    file_name="diagnostico_volumetria.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            except Exception as exc:
                st.error(f"Falha ao gerar Excel: {exc}")

    _render_statistical_glossary()

    st.divider()
    st.markdown("**Diagnóstico por dia da semana**")
    tabs = st.tabs(WEEKDAY_ORDER_PT)
    for i, day in enumerate(WEEKDAY_ORDER_PT):
        with tabs[i]:
            ddf = by_day.get(day)
            if ddf is None or ddf.empty:
                st.caption("Sem dados.")
                continue

            show = ddf.copy()
            for c in ["Média", "Mediana", "DesvPad", "P10", "P90", "Min", "Max"]:
                show[c] = show[c].round(2)
            show["CV"] = show["CV"].round(4)
            show["Skew"] = show["Skew"].round(3)

            st.dataframe(show, use_container_width=True, height=420)
