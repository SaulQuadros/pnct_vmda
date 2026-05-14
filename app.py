from __future__ import annotations

from io import BytesIO

import altair as alt
import pandas as pd
import streamlit as st

from core.config import COMMERCIAL_CLASSES
from core.logging import setup_logging
from dataio.cleaning import normalize_pnct_df
from dataio.loader import load_pnct_csv
from domain.pnct_groups import add_pnct_groups
from services.aggregation import aggregate_volume
from services.export import (
    append_total_minus_group_row,
    adjust_commercial_percentages_to_survey_year,
    build_partial_commercial_mean_percentages,
    build_resumo_grupos_all_sazonal,
    build_resumo_grupos_bus_truck_sazonal,
    build_partial_truck_groups_sazonal_report,
    build_linear_projection_0_to_10_years,
    build_pnct_daily_excel,
    build_pnct_daily_report,
)
from services.filters import apply_filters
from services.seasonality import compute_seasonality_factors
from ui.charts import render_main_chart
from ui.comparative import render_comparative_analysis
from ui.sidebar import render_controls, render_uploader
from ui.tables import render_summary_table
from ui.volumetry_stats import render_volumetry_stats_tool

logger = setup_logging()

st.set_page_config(page_title="PNCT Volumetria", layout="wide")
st.title("PNCT • Volumetria de Tráfego")

# Force Vega/Vega-Lite locale to avoid browser-dependent axis formatting.
alt.renderers.set_embed_options(locale="en-US")


def _sanitize_traffic_columns_for_export(df: pd.DataFrame) -> pd.DataFrame:
    """Format export columns: traffic as integers, percentages with 2 decimals, and export-friendly names."""
    if df is None or df.empty:
        return df

    out = df.copy()
    exact_names = {
        "vmd",
        "vmd_campo",
        "VMD",
        "VMDs",
        "VMDm",
        "VMDa",
    }
    prefix_names = ("Vt_Ano_",)

    for col in out.columns:
        if not isinstance(col, str):
            continue
        is_traffic = (
            (col in exact_names)
            or col.startswith("VMDa (Pesq.")
            or col.startswith("VMDa (Abertura")
            or any(col.startswith(prefix) for prefix in prefix_names)
        )
        if not is_traffic:
            is_percentage = ("percentual" in col.lower()) or col.startswith("pct_") or col == "taxa_crescimento_pct_a.a."
            if is_percentage:
                values = pd.to_numeric(out[col], errors="coerce")
                out[col] = values.round(2)
            continue

        values = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
        out[col] = values.round().clip(lower=0).astype("int64")

    rename_map = {
        col: col.replace("percentual_", "%_")
        for col in out.columns
        if isinstance(col, str) and "percentual_" in col
    }
    semantic_volume_names = {
        "VMDs": "VMD semanal",
        "VMDm": "VMD mensal",
        "VMDa": "VMD anual",
    }
    for src, dst in semantic_volume_names.items():
        if src in out.columns:
            rename_map[src] = dst
    if "percentual" in out.columns:
        rename_map["percentual"] = "%_veic_total"
    if "percentual_fd" in out.columns:
        rename_map["percentual_fd"] = "%_veic_total_fd"
    if rename_map:
        out = out.rename(columns=rename_map)

    return out


def _compute_fd_by_series(
    df_ref: pd.DataFrame,
    ref_start,
    ref_end,
    hour_start: int,
    hour_end: int,
) -> dict[str, float]:
    """Compute fd = VMD_2 / VMD_1 by series for the selected PNCT reference period."""
    if df_ref.empty:
        return {}

    start_ts = pd.Timestamp(ref_start).normalize()
    end_ts = pd.Timestamp(ref_end).normalize()
    if end_ts < start_ts:
        end_ts = start_ts

    day_mask = (df_ref["datetime"].dt.normalize() >= start_ts) & (df_ref["datetime"].dt.normalize() <= end_ts)
    base = df_ref.loc[day_mask].copy()
    if base.empty:
        return {}

    end_hour = min(int(hour_end), 24)
    partial_mask = (base["datetime"].dt.hour >= int(hour_start)) & (base["datetime"].dt.hour < end_hour)

    series_candidates = [f"classe_{c}" for c in "ABCDEFGHIJ"]
    series_candidates += ["comerciais_leves", "comerciais_medios", "comerciais_pesados", "total_geral"]
    series_cols = [c for c in series_candidates if c in base.columns]
    if not series_cols:
        return {}

    daily_full = base.groupby(base["datetime"].dt.date)[series_cols].sum()
    daily_partial = base.loc[partial_mask].groupby(base.loc[partial_mask, "datetime"].dt.date)[series_cols].sum()
    daily_partial = daily_partial.reindex(daily_full.index).fillna(0.0)

    fd_map: dict[str, float] = {}
    for col in series_cols:
        vmd_1 = float(daily_partial[col].mean())
        vmd_2 = float(daily_full[col].mean())
        if vmd_1 > 0:
            fd_map[col] = vmd_2 / vmd_1
        else:
            fd_map[col] = float("nan")

    return fd_map


def _apply_fd_to_field_volume(raw_value: float, fd_value: float) -> float:
    """Convert field VMD to 24h-equivalent VMD using fd (VMD_2/VMD_1)."""
    if pd.notna(fd_value) and float(fd_value) > 0:
        return float(raw_value) * float(fd_value)
    return float(raw_value)


def _weighted_fd_from_codes(fd_map: dict[str, float], mean_pcts: pd.Series, codes: list[str]) -> float:
    weighted_sum = 0.0
    total_weight = 0.0
    for code in codes:
        fd_val = fd_map.get(f"classe_{code}", float("nan"))
        pct_val = float(mean_pcts.get(f"pct_{code}", 0.0))
        if pd.notna(fd_val) and float(fd_val) > 0 and pct_val > 0:
            weighted_sum += float(fd_val) * pct_val
            total_weight += pct_val
    if total_weight > 0:
        return weighted_sum / total_weight
    return float("nan")

uploaded_file = render_uploader()

if not uploaded_file:
    st.info("Faça upload de um arquivo CSV PNCT para começar.")
    st.stop()

try:
    df_raw = load_pnct_csv(uploaded_file)
    df_norm = normalize_pnct_df(df_raw)
    df = add_pnct_groups(df_norm)

    years = pd.to_datetime(df["datetime"], errors="coerce").dt.year.dropna().unique()
    if len(years) != 1:
        st.error(
            "O arquivo PNCT deve conter dados de um único ano. "
            f"Foram encontrados {len(years)} anos: {sorted(int(y) for y in years)}."
        )
        st.stop()

    controls = render_controls(df)
    base_col = "total_geral" if "total_geral" in df.columns else None
    if base_col:
        sentido_badge = controls.get("sentido", "Ambos")
        if sentido_badge in {"C", "D"}:
            df_badge = df[df["sentido"] == sentido_badge]
        else:
            df_badge = df
        daily_totals = df_badge.groupby(df_badge["datetime"].dt.date)[base_col].sum()
        days_count = int(daily_totals.shape[0])
        vmda = float(daily_totals.sum() / days_count) if days_count else 0
        vmda_fmt = f"{vmda:,.0f}".replace(",", ".")
        sentido_label = sentido_badge if sentido_badge in {"C", "D"} else "Ambos"
        st.markdown(
            f"""
            <style>
            #vmda-badge {{
                position: fixed;
                top: 80px;
                right: 20px;
                background: #ffffff;
                border: 1px solid #e0e0e0;
                padding: 10px 14px;
                border-radius: 8px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.08);
                z-index: 1000;
                font-size: 14px;
            }}
            #vmda-badge small {{
                color: #666666;
            }}
            </style>
            <div id="vmda-badge">
                <div><strong>VMDa ({sentido_label})</strong>: {vmda_fmt}</div>
                <div><small>(Dias contabilizados = {days_count})</small></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    df_filtered = apply_filters(df, controls)
    df_agg = aggregate_volume(df_filtered, controls)
    min_date = df["datetime"].min().date()
    max_date = df["datetime"].max().date()

    tab_dados_postos, tab_analise_estatistica, tab_analise_comparativa, tab_analise_dados = st.tabs(
        ["Dados - Postos", "Análise Estatística", "Análise Comparativa", "Análise Dados"]
    )

    with tab_dados_postos:
        render_main_chart(df_agg, controls)
        render_summary_table(df_agg, controls)

        st.divider()
        st.subheader("Exportar Excel PNCT (Diário)")
        st.caption(
            "Gera um Excel apenas com as categorias PNCT (A–L), com total diário e % por categoria. "
            "A classe L é excluída do denominador dos percentuais."
        )

        col1, col2 = st.columns(2)
        start_date = col1.date_input(
            "Início (Exportação)",
            value=min_date,
            min_value=min_date,
            max_value=max_date,
            key="exp_start",
        )
        end_date = col2.date_input(
            "Fim (Exportação)",
            value=max_date,
            min_value=start_date,
            max_value=max_date,
            key="exp_end",
        )

        if end_date < start_date:
            end_date = start_date

        if st.button("Gerar Excel PNCT"):
            report_df = build_pnct_daily_report(df, start_date, end_date)
            if report_df.empty:
                st.warning("Sem dados para o período selecionado.")
            else:
                excel_bytes = build_pnct_daily_excel(df, start_date, end_date)
                filename = f"pnct_diario_{start_date}_a_{end_date}.xlsx"
                st.download_button(
                    "Baixar Excel",
                    data=excel_bytes,
                    file_name=filename,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
                with st.expander("Prévia do relatório"):
                    st.dataframe(report_df, use_container_width=True)

    with tab_analise_estatistica:
        render_volumetry_stats_tool(df)

    with tab_analise_comparativa:
        render_comparative_analysis(df)

    with tab_analise_dados:
        st.subheader("Distribuição PNCT • Pesquisa de Campo")
        st.caption(
            "Informe os volumes do dia médio da semana (VMD) e selecione o período PNCT de referência "
            "para calcular os percentuais médios das classes A–H."
        )

        col1, col2, col3, col4 = st.columns(4)
        sentido_ref = controls.get("sentido", "Ambos")
        moto_vmd = col1.number_input("Moto (Classe J)", min_value=0, step=1, value=0)
        auto_vmd = col2.number_input("Automóvel (Classe I)", min_value=0, step=1, value=0)
        bus_vmd = col3.number_input("Ônibus", min_value=0, step=1, value=0)
        truck_vmd = col4.number_input("Caminhões", min_value=0, step=1, value=0)
        bus_truck_vmd = bus_vmd + truck_vmd
        total_vmd = moto_vmd + auto_vmd + bus_truck_vmd
        col1.caption(f"VMD: {total_vmd:,.0f}".replace(",", "."))
        sentido_display = sentido_ref if sentido_ref in {"C", "D"} else "Ambos"
        col2.caption(f"Sentido: {sentido_display}")
        col4.caption(f"Total Ônibus + Caminhões: {bus_truck_vmd:,.0f}".replace(",", "."))

        detected_year = int(years[0]) if len(years) else int(pd.Timestamp.now().year)
        col_date1, col_date2, col_sep, col_hour1, col_hour2 = st.columns([2, 2, 0.2, 1.2, 1.2])
        ref_start = col_date1.date_input(
            "Período PNCT (início)",
            value=min_date,
            min_value=min_date,
            max_value=max_date,
            key="ref_start",
        )
        max_ref_end = min(max_date, (pd.Timestamp(ref_start) + pd.Timedelta(days=6)).date())
        ref_end = col_date2.date_input(
            "Período PNCT (fim)",
            value=max_ref_end,
            min_value=ref_start,
            max_value=max_ref_end,
            key="ref_end",
        )
        if ref_end < ref_start:
            ref_end = ref_start
        col_sep.markdown("<div style='text-align:center; padding-top: 32px;'>|</div>", unsafe_allow_html=True)
        survey_hour_start = int(
            col_hour1.number_input(
                "Hora início pesquisa",
                min_value=0,
                max_value=23,
                value=0,
                step=1,
                key="survey_hour_start",
            )
        )
        survey_hour_end = int(
            col_hour2.number_input(
                "Hora fim pesquisa",
                min_value=1,
                max_value=24,
                value=24,
                step=1,
                key="survey_hour_end",
            )
        )

        if survey_hour_end <= survey_hour_start:
            st.error("Hora fim pesquisa deve ser maior que a hora início.")
            st.stop()
        if (survey_hour_end - survey_hour_start) < 12:
            st.error("Pesquisa de campo deve ter pelo menos 12 horas (hora fim - hora início).")
            st.stop()

        pnct_year = int(pd.Timestamp(ref_start).year)
        ref_end_year = int(pd.Timestamp(ref_end).year)
        if pnct_year != ref_end_year:
            st.error(
                "Período PNCT deve estar em um único ano. "
                "Ajuste as datas de início e fim para o mesmo ano."
            )
            st.stop()

        st.caption(
            "Taxa de crescimento linear anual (% a.a.) para projeção de tráfego "
            "(colunas Vt_Ano_0..Vt_Ano_9 equivalem aos horizontes Ano_1..Ano_10)."
        )
        col_tx1, col_tx2, col_tx3, col_tx4, col_tx5, col_tx6, col_years = st.columns(
            [1, 1, 1, 1, 1, 1, 2.6]
        )
        growth_moto_pct = col_tx1.number_input(
            "Moto (% a.a.)",
            min_value=-99.99,
            value=0.0,
            step=0.1,
            key="growth_moto_pct",
        )
        growth_auto_pct = col_tx2.number_input(
            "Auto (% a.a.)",
            min_value=-99.99,
            value=0.0,
            step=0.1,
            key="growth_auto_pct",
        )
        growth_bus_pct = col_tx3.number_input(
            "Ônibus (% a.a.)",
            min_value=-99.99,
            value=0.0,
            step=0.1,
            key="growth_bus_pct",
        )
        growth_vcl_pct = col_tx4.number_input(
            "VCL (% a.a.)",
            min_value=-99.99,
            value=0.0,
            step=0.1,
            key="growth_vcl_pct",
        )
        growth_vcm_pct = col_tx5.number_input(
            "VCM (% a.a.)",
            min_value=-99.99,
            value=0.0,
            step=0.1,
            key="growth_vcm_pct",
        )
        growth_vcp_pct = col_tx6.number_input(
            "VCP (% a.a.)",
            min_value=-99.99,
            value=0.0,
            step=0.1,
            key="growth_vcp_pct",
        )
        col_sep_tx, col_tx7, col_tx8 = col_years.columns([0.15, 1, 1])
        col_sep_tx.markdown("<div style='text-align:center; padding-top: 32px;'>|</div>", unsafe_allow_html=True)
        field_survey_year = int(
            col_tx7.number_input(
                "Ano Pesquisa",
                min_value=1900,
                max_value=2300,
                value=pnct_year,
                step=1,
                key="field_survey_year",
            )
        )
        opening_year = int(
            col_tx8.number_input(
                "Ano abertura proj.",
                min_value=field_survey_year,
                max_value=2300,
                value=field_survey_year,
                step=1,
                key="opening_year",
            )
        )

        with st.expander("Glossário • Ajuda"):
            st.markdown(
                """
                **Fluxo de Cálculo (Resumo)**

                **Pipeline:** `Pesquisa de campo` → `Distribuição PNCT` → `Expansão diária (fd)` → `Sazonalidade (fs/fm/fa)` → `Projeção linear (Vt por ano)`

                **Excel (resumo):**
                - `Distribuicao_Expansao_PNCT` + resumos de distribuição
                - `Sazonalidade_PNCT` + resumos sazonais
                - `Projecao_Linear_0a10_BusTruck` e `Projecao_Linear_0a10_Total`
                """
            )

            st.markdown(
                """
                **Distribuição**

                - **Entradas de campo**: Moto, Automóvel, Ônibus e Caminhões (VMD da pesquisa).
                - **Período PNCT**: define os dias representativos para calcular os percentuais médios das classes A–H.
                - **Distribuição comercial**: o total Ônibus + Caminhões é repartido em A–H pelos percentuais PNCT médios.
                - **Composição final**: classes I (Automóvel) e J (Moto) entram com os valores informados/corrigidos.
                - **Resumo por grupos**: VCL (A+B), VCM (C+D), VCP (E+F+G+H), sempre obtidos pela soma das classes já expandidas.
                """
            )

            st.markdown(
                """
                **Sazonalidade**

                - **Classificação dos fatores**:
                  `fd` é **fator de expansão diária (24h)**;
                  `fs`, `fm`, `fa` são **fatores sazonais** (semana, mês e ano).
                - **fd (fator diário)**: `fd = VMD_2 / VMD_1`.
                - **VMD_1**: média diária no intervalo de horas da pesquisa de campo.
                - **VMD_2**: média diária de 24h para os mesmos dias PNCT.
                - **Correção diária**: `VMD = VMD_campo * fd`.
                - **fd dos grupos (VCL/VCM/VCP)**: após aplicar `fd` em cada classe PNCT, os grupos são obtidos por soma
                  das classes expandidas. Em seguida, o `fd` do grupo é retrocalculado por
                  `fd_grupo = VMD_grupo / VMD_campo_grupo`.
                - **Exemplos de agrupamento**: `VCL = A + B`, `VCM = C + D`, `VCP = E + F + G + H`.
                - **Fatores semana/mês/ano**: `fs`, `fm`, `fa`.
                - **Encadeamento dos volumes**:
                  `VMDs = VMD * fs`, `VMDm = VMDs * fm`, `VMDa = VMDm * fa`.
                - **Séries mostradas**: classes PNCT, VCL/VCM/VCP e Total.
                - **Fechamento dos grupos**: os grupos e o total comercial são derivados da soma das classes, evitando diferenças por uso de `fd` médio agregado.
                """
            )

            st.markdown(
                """
                **Projeção**

                - **Taxa de crescimento (% a.a.)**: aplicada de forma linear por categoria.
                - **Ano pesquisa campo**: informado pelo usuário (pode diferir do ano PNCT de referência).
                - **Ano abertura proj.**: define o início da série de projeção.
                - **Colunas de projeção no Excel**:
                  `VMDa (Pesq. YYYY)`, `VMDa (Abertura YYYY)`, `taxa_crescimento_pct_a.a.` e `Vt_Ano_YYYY`.
                - **Horizonte projetado**: anos calendário de abertura até abertura+9.
                - **Abas de projeção**: `Projecao_Linear_0a10_BusTruck` e `Projecao_Linear_0a10_Total`.
                """
            )

        if sentido_ref in {"C", "D"}:
            df_ref = df[df["sentido"] == sentido_ref]
        else:
            df_ref = df

        ref_report = build_pnct_daily_report(df_ref, ref_start, ref_end)
        mean_pcts = build_partial_commercial_mean_percentages(
            df_ref,
            ref_start,
            ref_end,
            survey_hour_start,
            survey_hour_end,
        )
        if ref_report.empty or mean_pcts.empty:
            st.warning("Sem dados PNCT para o período de referência.")
        else:
            mean_pcts = adjust_commercial_percentages_to_survey_year(
                mean_pcts,
                pnct_year=pnct_year,
                survey_year=field_survey_year,
                growth_rates_pct={
                    "VCL": float(growth_vcl_pct),
                    "VCM": float(growth_vcm_pct),
                    "VCP": float(growth_vcp_pct),
                },
            )

            fd_map = _compute_fd_by_series(
                df_ref=df_ref,
                ref_start=ref_start,
                ref_end=ref_end,
                hour_start=survey_hour_start,
                hour_end=survey_hour_end,
            )

            fd_rows = []
            for code in "ABCDEFGHIJ":
                key = f"classe_{code}"
                if key in fd_map:
                    fd_rows.append({"serie": code, "fd": fd_map[key]})
            if fd_rows:
                fd_df = pd.DataFrame(fd_rows)
                invalid_fd_codes = fd_df.loc[(fd_df["fd"].isna()) | (fd_df["fd"] <= 0), "serie"].tolist()
                if invalid_fd_codes:
                    st.warning(
                        "fd indisponível/ inválido para: "
                        + ", ".join(invalid_fd_codes)
                        + ". Nessas séries, o VMD de campo foi mantido sem correção por fd."
                    )

            # Ônibus é parte de A/B; aplica fd equivalente (ponderado pelos percentuais A/B)
            fd_bus_ab = _weighted_fd_from_codes(fd_map, mean_pcts, ["A", "B"])
            bus_vmd_corr = _apply_fd_to_field_volume(bus_vmd, fd_bus_ab)

            dist_rows = []
            for code in COMMERCIAL_CLASSES:
                pct = float(mean_pcts.get(f"pct_{code}", 0.0))
                volume_raw = bus_truck_vmd * pct / 100.0
                fd_code = fd_map.get(f"classe_{code}", float("nan"))
                volume_24h = round(_apply_fd_to_field_volume(volume_raw, fd_code))
                dist_rows.append(
                    {
                        "classe_pnct": code,
                        "percentual_veic_comerc": pct,
                        "vmd_campo": round(volume_raw),
                        "fd": fd_code,
                        "vmd": volume_24h,
                    }
                )

            auto_corr = round(_apply_fd_to_field_volume(auto_vmd, fd_map.get("classe_I", float("nan"))))
            moto_corr = round(_apply_fd_to_field_volume(moto_vmd, fd_map.get("classe_J", float("nan"))))
            dist_rows.append(
                {
                    "classe_pnct": "I",
                    "percentual_veic_comerc": pd.NA,
                    "vmd_campo": auto_vmd,
                    "fd": fd_map.get("classe_I", float("nan")),
                    "vmd": auto_corr,
                }
            )
            dist_rows.append(
                {
                    "classe_pnct": "J",
                    "percentual_veic_comerc": pd.NA,
                    "vmd_campo": moto_vmd,
                    "fd": fd_map.get("classe_J", float("nan")),
                    "vmd": moto_corr,
                }
            )

            dist_df = pd.DataFrame(dist_rows)
            mask_comercial_dist_df = dist_df["classe_pnct"].isin(COMMERCIAL_CLASSES)
            total_comercial_fd = float(pd.to_numeric(dist_df.loc[mask_comercial_dist_df, "vmd"], errors="coerce").fillna(0).sum())
            dist_df["percentual_veic_comerc_fd"] = pd.NA
            if total_comercial_fd > 0:
                dist_df.loc[mask_comercial_dist_df, "percentual_veic_comerc_fd"] = (
                    pd.to_numeric(dist_df.loc[mask_comercial_dist_df, "vmd"], errors="coerce").fillna(0)
                    / total_comercial_fd
                    * 100.0
                )

            total_all_raw = float(pd.to_numeric(dist_df["vmd_campo"], errors="coerce").fillna(0).sum())
            dist_df["percentual"] = dist_df["vmd_campo"].apply(
                lambda v: (float(v) / total_all_raw * 100.0) if total_all_raw else 0.0
            )
            total_all = dist_df["vmd"].sum()
            dist_df["percentual_fd"] = dist_df["vmd"].apply(
                lambda v: (v / total_all * 100.0) if total_all else 0.0
            )
            dist_total = {
                "classe_pnct": "Total",
                "percentual_veic_comerc": pd.to_numeric(dist_df["percentual_veic_comerc"], errors="coerce").fillna(0).sum(),
                "percentual_veic_comerc_fd": pd.to_numeric(
                    dist_df["percentual_veic_comerc_fd"], errors="coerce"
                ).fillna(0).sum(),
                "vmd_campo": pd.to_numeric(dist_df["vmd_campo"], errors="coerce").fillna(0).sum(),
                "fd": (
                    float(
                        pd.to_numeric(dist_df["vmd"], errors="coerce").fillna(0).sum()
                        / pd.to_numeric(dist_df["vmd_campo"], errors="coerce").fillna(0).sum()
                    )
                    if float(pd.to_numeric(dist_df["vmd_campo"], errors="coerce").fillna(0).sum()) > 0
                    else pd.NA
                ),
                "vmd": dist_df["vmd"].sum(),
                "percentual": dist_df["percentual"].sum(),
                "percentual_fd": dist_df["percentual_fd"].sum(),
            }
            dist_df = pd.concat([dist_df, pd.DataFrame([dist_total])], ignore_index=True)
            dist_df = dist_df[
                [
                    "classe_pnct",
                    "percentual_veic_comerc",
                    "vmd_campo",
                    "percentual",
                    "fd",
                    "vmd",
                    "percentual_fd",
                    "percentual_veic_comerc_fd",
                ]
            ]
            dist_df = dist_df.rename(
                columns={
                    "percentual": "%_veic_total",
                    "percentual_fd": "%_veic_total_fd",
                }
            )

            vcl = int(dist_df[dist_df["classe_pnct"].isin(["A", "B"])]["vmd"].sum())
            vcm = int(dist_df[dist_df["classe_pnct"].isin(["C", "D"])]["vmd"].sum())
            vcp = int(dist_df[dist_df["classe_pnct"].isin(["E", "F", "G", "H"])]["vmd"].sum())
            bus_vmd_effective = min(int(round(bus_vmd_corr)), vcl)
            if bus_vmd_effective < int(round(bus_vmd_corr)):
                st.warning(
                    "Ônibus informado excede o VCL estimado no período. "
                    f"Para o resumo por grupos, Ônibus foi limitado de {int(round(bus_vmd_corr))} para {bus_vmd_effective}."
                )
            if pd.notna(fd_bus_ab) and float(fd_bus_ab) > 0:
                st.caption(
                    f"Ônibus corrigido por fd(A/B): {bus_vmd:.0f} -> {bus_vmd_corr:.0f} "
                    f"(fd={float(fd_bus_ab):.4f})"
                )

            resumo = pd.DataFrame(
                [
                    {"grupo": "VCL", "vmd": vcl},
                    {"grupo": "VCM", "vmd": vcm},
                    {"grupo": "VCP", "vmd": vcp},
                ]
            )
            total_comercial = resumo["vmd"].sum()
            resumo["percentual_veic_comerc"] = resumo["vmd"].apply(
                lambda v: (v / total_comercial * 100.0) if total_comercial else 0.0
            )
            resumo["percentual"] = resumo["vmd"].apply(
                lambda v: (v / total_all * 100.0) if total_all else 0.0
            )
            resumo = resumo[["grupo", "percentual_veic_comerc", "vmd", "percentual"]]
            resumo_total = {
                "grupo": "Total",
                "percentual_veic_comerc": resumo["percentual_veic_comerc"].sum(),
                "vmd": resumo["vmd"].sum(),
                "percentual": resumo["percentual"].sum(),
            }
            resumo = pd.concat([resumo, pd.DataFrame([resumo_total])], ignore_index=True)

            resumo_distr_all = pd.DataFrame(
                [
                    {"grupo": "VCL", "vmd": vcl},
                    {"grupo": "VCM", "vmd": vcm},
                    {"grupo": "VCP", "vmd": vcp},
                    {"grupo": "Automóvel", "vmd": auto_corr},
                    {"grupo": "Moto", "vmd": moto_corr},
                ]
            )
            total_all_distr = float(resumo_distr_all["vmd"].sum())
            total_comercial_distr = float(
                resumo_distr_all[resumo_distr_all["grupo"].isin(["VCL", "VCM", "VCP"])]["vmd"].sum()
            )
            resumo_distr_all["percentual_veic_comerc"] = resumo_distr_all.apply(
                lambda r: (
                    (r["vmd"] / total_comercial_distr * 100.0)
                    if (r["grupo"] in {"VCL", "VCM", "VCP"} and total_comercial_distr)
                    else pd.NA
                ),
                axis=1,
            )
            resumo_distr_all["percentual"] = resumo_distr_all["vmd"].apply(
                lambda v: (v / total_all_distr * 100.0) if total_all_distr else 0.0
            )
            resumo_distr_total = {
                "grupo": "Total",
                "percentual_veic_comerc": float(
                    pd.to_numeric(resumo_distr_all["percentual_veic_comerc"], errors="coerce").fillna(0).sum()
                ),
                "vmd": float(resumo_distr_all["vmd"].sum()),
                "percentual": float(resumo_distr_all["percentual"].sum()),
            }
            resumo_distr_all = pd.concat(
                [resumo_distr_all, pd.DataFrame([resumo_distr_total])],
                ignore_index=True,
            )
            resumo_distr_all = resumo_distr_all[["grupo", "percentual_veic_comerc", "vmd", "percentual"]]

            resumo_bus_truck = pd.DataFrame(
                [
                    {"grupo": "Ônibus", "vmd": bus_vmd_effective},
                    {"grupo": "VCL", "vmd": vcl - bus_vmd_effective},
                    {"grupo": "VCM", "vmd": vcm},
                    {"grupo": "VCP", "vmd": vcp},
                ]
            )
            total_bt = resumo_bus_truck["vmd"].sum()
            resumo_bus_truck["percentual_veic_comerc"] = resumo_bus_truck["vmd"].apply(
                lambda v: (v / total_bt * 100.0) if total_bt else 0.0
            )
            resumo_bus_truck["percentual"] = resumo_bus_truck["vmd"].apply(
                lambda v: (v / total_all * 100.0) if total_all else 0.0
            )
            resumo_bus_truck = resumo_bus_truck[["grupo", "percentual_veic_comerc", "vmd", "percentual"]]
            resumo_bt_total = {
                "grupo": "Total",
                "percentual_veic_comerc": resumo_bus_truck["percentual_veic_comerc"].sum(),
                "vmd": resumo_bus_truck["vmd"].sum(),
                "percentual": resumo_bus_truck["percentual"].sum(),
            }
            resumo_bus_truck = pd.concat([resumo_bus_truck, pd.DataFrame([resumo_bt_total])], ignore_index=True)

            seasonality_export_df = None
            dist_seasonal_export_df = None
            resumo_sazonal_export_df = None
            resumo_sazonal_all_export_df = None
            resumo_bus_truck_sazonal_export_df = None
            resumo_all_sazonal_export_df = None
            projection_bus_truck_export_df = None
            projection_total_export_df = None
            total_vmda_dist = 0.0
            total_comercial_vmda_dist = 0.0
            total_bt_vmda_resumo = 0.0
            total_vmda_all = 0.0

            grouped_codes = {
                "VCL": ["A", "B"],
                "VCM": ["C", "D"],
                "VCP": ["E", "F", "G", "H"],
                "Total": list("ABCDEFGHIJ"),
            }

            group_metrics: dict[str, dict[str, float]] = {}
            for group, codes in grouped_codes.items():
                mask_group = dist_df["classe_pnct"].isin(codes)
                raw_group = float(pd.to_numeric(dist_df.loc[mask_group, "vmd_campo"], errors="coerce").fillna(0.0).sum())
                exp_group = float(pd.to_numeric(dist_df.loc[mask_group, "vmd"], errors="coerce").fillna(0.0).sum())
                group_metrics[group] = {
                    "vmd_campo": raw_group,
                    "vmd": exp_group,
                    "fd": (exp_group / raw_group) if raw_group > 0 else float("nan"),
                }

            fd_series_map: dict[str, float] = {}
            for code in list("ABCDEFGHIJ"):
                fd_series_map[code] = fd_map.get(f"classe_{code}", float("nan"))
            for group, metrics in group_metrics.items():
                fd_series_map[group] = metrics["fd"]

            factors_df, seasonality_status = compute_seasonality_factors(df_ref, ref_start, ref_end)
            if not seasonality_status.ok:
                st.warning(seasonality_status.message)
            else:
                vmd_local_map = dist_df.set_index("classe_pnct")["vmd"].to_dict()
                vmd_local_map["Total"] = group_metrics["Total"]["vmd"]
                vmd_local_map["VCL"] = group_metrics["VCL"]["vmd"]
                vmd_local_map["VCM"] = group_metrics["VCM"]["vmd"]
                vmd_local_map["VCP"] = group_metrics["VCP"]["vmd"]

                factors_df["vmd_local"] = factors_df["serie"].map(vmd_local_map)
                factors_df["fd"] = factors_df["serie"].map(fd_series_map)
                factors_df["VMD"] = factors_df["vmd_local"]
                factors_df["VMDs"] = factors_df["VMD"] * factors_df["fs"]
                factors_df["VMDm"] = factors_df["VMDs"] * factors_df["fm"]
                factors_df["VMDa"] = factors_df["VMDm"] * factors_df["fa"]

                for group, codes in grouped_codes.items():
                    mask_group_rows = factors_df["serie"].isin(codes)
                    if not mask_group_rows.any():
                        continue
                    group_vmd = float(pd.to_numeric(factors_df.loc[mask_group_rows, "VMD"], errors="coerce").fillna(0.0).sum())
                    group_vmds = float(pd.to_numeric(factors_df.loc[mask_group_rows, "VMDs"], errors="coerce").fillna(0.0).sum())
                    group_vmdm = float(pd.to_numeric(factors_df.loc[mask_group_rows, "VMDm"], errors="coerce").fillna(0.0).sum())
                    group_vmda = float(pd.to_numeric(factors_df.loc[mask_group_rows, "VMDa"], errors="coerce").fillna(0.0).sum())
                    mask_target_row = factors_df["serie"] == group
                    if not mask_target_row.any():
                        continue
                    factors_df.loc[mask_target_row, "fd"] = group_metrics[group]["fd"]
                    factors_df.loc[mask_target_row, "VMD"] = group_vmd
                    factors_df.loc[mask_target_row, "VMDs"] = group_vmds
                    factors_df.loc[mask_target_row, "VMDm"] = group_vmdm
                    factors_df.loc[mask_target_row, "VMDa"] = group_vmda
                    factors_df.loc[mask_target_row, "fs"] = (group_vmds / group_vmd) if group_vmd else 0.0
                    factors_df.loc[mask_target_row, "fm"] = (group_vmdm / group_vmds) if group_vmds else 0.0
                    factors_df.loc[mask_target_row, "fa"] = (group_vmda / group_vmdm) if group_vmdm else 0.0

                total_row = factors_df[factors_df["serie"] == "Total"]
                if not total_row.empty:
                    total_row = total_row.iloc[0]
                    if pd.notna(total_row["fs"]):
                        st.caption(
                            "Total • "
                            f"fs: {total_row['fs']:.4f} • "
                            f"fm: {total_row['fm']:.4f} • "
                            f"fa: {total_row['fa']:.4f} • "
                            f"VMD: {total_row['VMD']:.0f} • "
                            f"VMDs: {total_row['VMDs']:.0f} • "
                            f"VMDm: {total_row['VMDm']:.0f} • "
                            f"VMDa: {total_row['VMDa']:.0f}"
                        )

                display_df = factors_df.copy()
                display_df["VMD"] = display_df["VMD"].round(0)
                display_df["fs"] = display_df["fs"].round(4)
                display_df["fm"] = display_df["fm"].round(4)
                display_df["fa"] = display_df["fa"].round(4)
                display_df["VMDs"] = display_df["VMDs"].round(0)
                display_df["VMDm"] = display_df["VMDm"].round(0)
                display_df["VMDa"] = display_df["VMDa"].round(0)
                display_df = display_df.rename(
                    columns={
                        "serie": "Série",
                        "VMD": "VMD",
                        "fs": "fs",
                        "fm": "fm",
                        "fa": "fa",
                        "VMDs": "VMDs",
                        "VMDm": "VMDm",
                        "VMDa": "VMDa",
                    }
                )
                st.markdown("**Sazonalidade PNCT (fs/fm/fa e VMD corrigido)**")
                st.dataframe(
                    display_df.rename(
                        columns={
                            "VMDs": "VMD semanal",
                            "VMDm": "VMD mensal",
                            "VMDa": "VMD anual",
                        }
                    )[["Série", "fs", "fm", "fa", "VMD", "VMD semanal", "VMD mensal", "VMD anual"]],
                    use_container_width=True,
                )
                seasonality_export_df = display_df.rename(
                    columns={
                        "VMDs": "VMD semanal",
                        "VMDm": "VMD mensal",
                        "VMDa": "VMD anual",
                    }
                )[
                    ["Série", "fs", "fm", "fa", "VMD", "VMD semanal", "VMD mensal", "VMD anual"]
                ].copy()

                seasonality_map = factors_df.set_index("serie")[["fs", "fm", "fa"]]

                dist_sazonal = dist_df.copy()
                dist_sazonal["fd"] = dist_sazonal["classe_pnct"].map(fd_series_map)
                dist_sazonal["VMD"] = dist_sazonal["vmd"]
                for factor in ["fs", "fm", "fa"]:
                    dist_sazonal[factor] = dist_sazonal["classe_pnct"].map(seasonality_map[factor])
                dist_sazonal["VMDs"] = dist_sazonal["VMD"] * dist_sazonal["fs"]
                dist_sazonal["VMDm"] = dist_sazonal["VMDs"] * dist_sazonal["fm"]
                dist_sazonal["VMDa"] = dist_sazonal["VMDm"] * dist_sazonal["fa"]

                mask_total_dist = dist_sazonal["classe_pnct"] == "Total"
                mask_comercial_dist = dist_sazonal["classe_pnct"].isin(COMMERCIAL_CLASSES)
                total_vmda_dist = float(dist_sazonal.loc[mask_total_dist, "VMDa"].iloc[0]) if mask_total_dist.any() else 0.0
                total_comercial_vmda_dist = float(dist_sazonal.loc[mask_comercial_dist, "VMDa"].sum())
                dist_sazonal["percentual_veic_comerc_VMDa"] = pd.NA
                if total_comercial_vmda_dist:
                    dist_sazonal.loc[mask_comercial_dist, "percentual_veic_comerc_VMDa"] = (
                        dist_sazonal.loc[mask_comercial_dist, "VMDa"] / total_comercial_vmda_dist * 100.0
                    )
                    dist_sazonal.loc[mask_total_dist, "percentual_veic_comerc_VMDa"] = 100.0
                # For the seasonal distribution sheet, percentual_veic_comerc reflects the
                # post-seasonality composition (based on VMDa).
                dist_sazonal["percentual_veic_comerc"] = dist_sazonal["percentual_veic_comerc_VMDa"]
                dist_sazonal["percentual_VMDa"] = dist_sazonal["VMDa"].apply(
                    lambda v: (v / total_vmda_dist * 100.0) if total_vmda_dist else 0.0
                )
                dist_seasonal_export_df = dist_sazonal[
                    [
                        "classe_pnct",
                        "percentual_veic_comerc",
                        "percentual_veic_comerc_fd",
                        "vmd",
                        "%_veic_total",
                        "%_veic_total_fd",
                        "VMD",
                        "fs",
                        "fm",
                        "fa",
                        "VMDs",
                        "VMDm",
                        "VMDa",
                        "percentual_VMDa",
                    ]
                ].copy()

                resumo_sazonal = resumo.copy()
                resumo_sazonal["fd"] = resumo_sazonal["grupo"].map(fd_series_map)
                resumo_sazonal["VMD"] = resumo_sazonal["vmd"]
                resumo_sazonal["fs"] = 0.0
                resumo_sazonal["fm"] = 0.0
                resumo_sazonal["fa"] = 0.0
                resumo_sazonal["VMDs"] = 0.0
                resumo_sazonal["VMDm"] = 0.0
                resumo_sazonal["VMDa"] = 0.0

                for group, codes in grouped_codes.items():
                    if group == "Total":
                        continue
                    gdf = dist_sazonal[dist_sazonal["classe_pnct"].isin(codes)]
                    g_vmd = float(pd.to_numeric(gdf["VMD"], errors="coerce").fillna(0.0).sum())
                    g_vmds = float(pd.to_numeric(gdf["VMDs"], errors="coerce").fillna(0.0).sum())
                    g_vmdm = float(pd.to_numeric(gdf["VMDm"], errors="coerce").fillna(0.0).sum())
                    g_vmda = float(pd.to_numeric(gdf["VMDa"], errors="coerce").fillna(0.0).sum())
                    mask_group = resumo_sazonal["grupo"] == group
                    resumo_sazonal.loc[mask_group, "VMD"] = g_vmd
                    resumo_sazonal.loc[mask_group, "vmd"] = g_vmd
                    resumo_sazonal.loc[mask_group, "fd"] = group_metrics[group]["fd"]
                    resumo_sazonal.loc[mask_group, "VMDs"] = g_vmds
                    resumo_sazonal.loc[mask_group, "VMDm"] = g_vmdm
                    resumo_sazonal.loc[mask_group, "VMDa"] = g_vmda
                    resumo_sazonal.loc[mask_group, "fs"] = (g_vmds / g_vmd) if g_vmd else 0.0
                    resumo_sazonal.loc[mask_group, "fm"] = (g_vmdm / g_vmds) if g_vmds else 0.0
                    resumo_sazonal.loc[mask_group, "fa"] = (g_vmda / g_vmdm) if g_vmdm else 0.0

                mask_total_resumo = resumo_sazonal["grupo"] == "Total"
                mask_comercial_resumo = resumo_sazonal["grupo"].isin(["VCL", "VCM", "VCP"])
                total_vmd_resumo = float(resumo_sazonal.loc[mask_comercial_resumo, "VMD"].sum())
                total_vmds_resumo = float(resumo_sazonal.loc[mask_comercial_resumo, "VMDs"].sum())
                total_vmdm_resumo = float(resumo_sazonal.loc[mask_comercial_resumo, "VMDm"].sum())
                total_vmda_resumo = float(resumo_sazonal.loc[mask_comercial_resumo, "VMDa"].sum())
                resumo_sazonal.loc[mask_total_resumo, "VMD"] = total_vmd_resumo
                resumo_sazonal.loc[mask_total_resumo, "vmd"] = total_vmd_resumo
                resumo_sazonal.loc[mask_total_resumo, "VMDs"] = total_vmds_resumo
                resumo_sazonal.loc[mask_total_resumo, "VMDm"] = total_vmdm_resumo
                resumo_sazonal.loc[mask_total_resumo, "VMDa"] = total_vmda_resumo
                resumo_sazonal.loc[mask_total_resumo, "fs"] = (
                    (total_vmds_resumo / total_vmd_resumo) if total_vmd_resumo else 0.0
                )
                resumo_sazonal.loc[mask_total_resumo, "fm"] = (
                    (total_vmdm_resumo / total_vmds_resumo) if total_vmds_resumo else 0.0
                )
                resumo_sazonal.loc[mask_total_resumo, "fa"] = (
                    (total_vmda_resumo / total_vmdm_resumo) if total_vmdm_resumo else 0.0
                )
                total_comercial_vmda_resumo = total_vmda_resumo
                resumo_sazonal["percentual_veic_comerc_VMDa"] = 0.0
                if total_comercial_vmda_resumo:
                    resumo_sazonal.loc[mask_comercial_resumo, "percentual_veic_comerc_VMDa"] = (
                        resumo_sazonal.loc[mask_comercial_resumo, "VMDa"] / total_comercial_vmda_resumo * 100.0
                    )
                    resumo_sazonal.loc[mask_total_resumo, "percentual_veic_comerc_VMDa"] = 100.0
                resumo_sazonal["percentual_VMDa"] = resumo_sazonal["VMDa"].apply(
                    lambda v: (v / total_vmda_dist * 100.0) if total_vmda_dist else 0.0
                )
                # Exported later as a partial copy of "Grupos_Sazonal", so it must
                # keep the same column layout/order. It is rebuilt after the
                # "all groups" summary is available.
                resumo_sazonal_export_df = None

                # Versão "all" do resumo sazonal: VCL/VCM/VCP + Automóvel + Moto
                class_to_group = {
                    "A": "VCL",
                    "B": "VCL",
                    "C": "VCM",
                    "D": "VCM",
                    "E": "VCP",
                    "F": "VCP",
                    "G": "VCP",
                    "H": "VCP",
                    "I": "Automóvel",
                    "J": "Moto",
                }
                dist_all_base = dist_sazonal[dist_sazonal["classe_pnct"].isin(class_to_group.keys())].copy()
                dist_all_base["grupo"] = dist_all_base["classe_pnct"].map(class_to_group)

                if not dist_all_base.empty:
                    groups_order = ["VCL", "VCM", "VCP", "Automóvel", "Moto"]
                    rows_all = []

                    def _weighted_factor(df_group: pd.DataFrame, factor_col: str) -> float:
                        if df_group.empty:
                            return 0.0
                        w = pd.to_numeric(df_group["VMD"], errors="coerce").fillna(0.0)
                        x = pd.to_numeric(df_group[factor_col], errors="coerce").fillna(0.0)
                        wsum = float(w.sum())
                        if wsum <= 0:
                            return 0.0
                        return float((x * w).sum() / wsum)

                    all_vmd = float(pd.to_numeric(dist_all_base["vmd"], errors="coerce").fillna(0.0).sum())
                    all_vmda = float(pd.to_numeric(dist_all_base["VMDa"], errors="coerce").fillna(0.0).sum())
                    comercial_vmd = float(
                        pd.to_numeric(
                            dist_all_base[dist_all_base["grupo"].isin(["VCL", "VCM", "VCP"])]["vmd"],
                            errors="coerce",
                        ).fillna(0.0).sum()
                    )
                    comercial_vmda = float(
                        pd.to_numeric(
                            dist_all_base[dist_all_base["grupo"].isin(["VCL", "VCM", "VCP"])]["VMDa"],
                            errors="coerce",
                        ).fillna(0.0).sum()
                    )

                    for g in groups_order:
                        gdf = dist_all_base[dist_all_base["grupo"] == g]
                        vmd_g = float(pd.to_numeric(gdf["vmd"], errors="coerce").fillna(0.0).sum())
                        vmd24_g = float(pd.to_numeric(gdf["VMD"], errors="coerce").fillna(0.0).sum())
                        vmds_g = float(pd.to_numeric(gdf["VMDs"], errors="coerce").fillna(0.0).sum())
                        vmdm_g = float(pd.to_numeric(gdf["VMDm"], errors="coerce").fillna(0.0).sum())
                        vmda_g = float(pd.to_numeric(gdf["VMDa"], errors="coerce").fillna(0.0).sum())

                        rows_all.append(
                            {
                                "grupo": g,
                                "percentual_veic_comerc": (
                                    (vmd_g / comercial_vmd * 100.0)
                                    if (g in {"VCL", "VCM", "VCP"} and comercial_vmd)
                                    else pd.NA
                                ),
                                "vmd": vmd_g,
                                "percentual": (vmd_g / all_vmd * 100.0) if all_vmd else 0.0,
                                "fd": _weighted_factor(gdf, "fd"),
                                "VMD": vmd24_g,
                                "fs": _weighted_factor(gdf, "fs"),
                                "fm": _weighted_factor(gdf, "fm"),
                                "fa": _weighted_factor(gdf, "fa"),
                                "VMDs": vmds_g,
                                "VMDm": vmdm_g,
                                "VMDa": vmda_g,
                                "percentual_veic_comerc_VMDa": (
                                    (vmda_g / comercial_vmda * 100.0)
                                    if (g in {"VCL", "VCM", "VCP"} and comercial_vmda)
                                    else pd.NA
                                ),
                                "percentual_VMDa": (vmda_g / all_vmda * 100.0) if all_vmda else 0.0,
                            }
                        )

                    resumo_sazonal_all = pd.DataFrame(rows_all)
                    total_row_all = {
                        "grupo": "Total",
                        "percentual_veic_comerc": (
                            float(pd.to_numeric(
                                resumo_sazonal_all["percentual_veic_comerc"],
                                errors="coerce",
                            ).fillna(0.0).sum())
                        ),
                        "vmd": float(pd.to_numeric(resumo_sazonal_all["vmd"], errors="coerce").fillna(0.0).sum()),
                        "percentual": float(
                            pd.to_numeric(resumo_sazonal_all["percentual"], errors="coerce").fillna(0.0).sum()
                        ),
                        "fd": (
                            float(
                                pd.to_numeric(resumo_sazonal_all["VMD"], errors="coerce").fillna(0.0).sum()
                                / pd.to_numeric(resumo_sazonal_all["vmd"], errors="coerce").fillna(0.0).sum()
                            )
                            if float(pd.to_numeric(resumo_sazonal_all["vmd"], errors="coerce").fillna(0.0).sum()) > 0
                            else 0.0
                        ),
                        "VMD": float(pd.to_numeric(resumo_sazonal_all["VMD"], errors="coerce").fillna(0.0).sum()),
                        "fs": (
                            float(
                                pd.to_numeric(resumo_sazonal_all["VMDs"], errors="coerce").fillna(0.0).sum()
                                / pd.to_numeric(resumo_sazonal_all["VMD"], errors="coerce").fillna(0.0).sum()
                            )
                            if float(pd.to_numeric(resumo_sazonal_all["VMD"], errors="coerce").fillna(0.0).sum()) > 0
                            else 0.0
                        ),
                        "fm": (
                            float(
                                pd.to_numeric(resumo_sazonal_all["VMDm"], errors="coerce").fillna(0.0).sum()
                                / pd.to_numeric(resumo_sazonal_all["VMDs"], errors="coerce").fillna(0.0).sum()
                            )
                            if float(pd.to_numeric(resumo_sazonal_all["VMDs"], errors="coerce").fillna(0.0).sum()) > 0
                            else 0.0
                        ),
                        "fa": (
                            float(
                                pd.to_numeric(resumo_sazonal_all["VMDa"], errors="coerce").fillna(0.0).sum()
                                / pd.to_numeric(resumo_sazonal_all["VMDm"], errors="coerce").fillna(0.0).sum()
                            )
                            if float(pd.to_numeric(resumo_sazonal_all["VMDm"], errors="coerce").fillna(0.0).sum()) > 0
                            else 0.0
                        ),
                        "VMDs": float(pd.to_numeric(resumo_sazonal_all["VMDs"], errors="coerce").fillna(0.0).sum()),
                        "VMDm": float(pd.to_numeric(resumo_sazonal_all["VMDm"], errors="coerce").fillna(0.0).sum()),
                        "VMDa": float(pd.to_numeric(resumo_sazonal_all["VMDa"], errors="coerce").fillna(0.0).sum()),
                        "percentual_veic_comerc_VMDa": float(
                            pd.to_numeric(
                                resumo_sazonal_all["percentual_veic_comerc_VMDa"],
                                errors="coerce",
                            ).fillna(0.0).sum()
                        ),
                        "percentual_VMDa": float(
                            pd.to_numeric(resumo_sazonal_all["percentual_VMDa"], errors="coerce").fillna(0.0).sum()
                        ),
                    }
                    resumo_sazonal_all = pd.concat(
                        [resumo_sazonal_all, pd.DataFrame([total_row_all])],
                        ignore_index=True,
                    )
                    resumo_sazonal_all_export_df = resumo_sazonal_all[
                        [
                            "grupo",
                            "percentual_veic_comerc",
                            "vmd",
                            "percentual",
                            "fs",
                            "fm",
                            "fa",
                            "VMDs",
                            "VMDm",
                            "VMDa",
                            "percentual_veic_comerc_VMDa",
                            "percentual_VMDa",
                        ]
                    ].copy()
                    resumo_sazonal_all_export_df = resumo_sazonal_all_export_df.rename(columns={"vmd": "VMD"})

                    # "Grupos_Truck_Sazonal" should be a partial copy of
                    # "Grupos_Sazonal": same columns/order, restricted to the
                    # commercial groups and their commercial total.
                    resumo_sazonal_export_df = build_partial_truck_groups_sazonal_report(resumo_sazonal_all)

                fs_vcl = float(seasonality_map.loc["VCL", "fs"]) if "VCL" in seasonality_map.index else float("nan")
                fm_vcl = float(seasonality_map.loc["VCL", "fm"]) if "VCL" in seasonality_map.index else float("nan")
                fa_vcl = float(seasonality_map.loc["VCL", "fa"]) if "VCL" in seasonality_map.index else float("nan")
                bus_vmda = bus_vmd_effective * fs_vcl * fm_vcl * fa_vcl

                vcl_vmda_resumo = float(
                    resumo_sazonal.loc[resumo_sazonal["grupo"] == "VCL", "VMDa"].iloc[0]
                ) if (resumo_sazonal["grupo"] == "VCL").any() else 0.0
                vcm_vmda_resumo = float(
                    resumo_sazonal.loc[resumo_sazonal["grupo"] == "VCM", "VMDa"].iloc[0]
                ) if (resumo_sazonal["grupo"] == "VCM").any() else 0.0
                vcp_vmda_resumo = float(
                    resumo_sazonal.loc[resumo_sazonal["grupo"] == "VCP", "VMDa"].iloc[0]
                ) if (resumo_sazonal["grupo"] == "VCP").any() else 0.0
                resumo_bus_truck_sazonal_export_df = build_resumo_grupos_bus_truck_sazonal(
                    bus_vmda=bus_vmda,
                    vcl_vmda_resumo=vcl_vmda_resumo,
                    vcm_vmda_resumo=vcm_vmda_resumo,
                    vcp_vmda_resumo=vcp_vmda_resumo,
                    total_vmda_dist=total_vmda_dist,
                )
                vcl_sem_bus_vmda = max(0.0, vcl_vmda_resumo - bus_vmda)
                total_bt_vmda_resumo = float(
                    resumo_bus_truck_sazonal_export_df.loc[
                        resumo_bus_truck_sazonal_export_df["grupo"] == "Total", "VMDa"
                    ].iloc[0]
                )

                growth_rates = {
                    "Ônibus": float(growth_bus_pct),
                    "VCL": float(growth_vcl_pct),
                    "VCM": float(growth_vcm_pct),
                    "VCP": float(growth_vcp_pct),
                }
                projection_bus_truck_export_df = build_linear_projection_0_to_10_years(
                    resumo_bus_truck_sazonal_export_df,
                    growth_rates,
                    survey_year=field_survey_year,
                    opening_year=opening_year,
                )
                auto_vmda = float(dist_sazonal.loc[dist_sazonal["classe_pnct"] == "I", "VMDa"].sum())
                moto_vmda = float(dist_sazonal.loc[dist_sazonal["classe_pnct"] == "J", "VMDa"].sum())
                total_vmda_all = float(total_bt_vmda_resumo + auto_vmda + moto_vmda)

                resumo_total_sazonal_export_df = build_resumo_grupos_all_sazonal(
                    bus_vmda=bus_vmda,
                    vcl_vmda_resumo=vcl_vmda_resumo,
                    vcm_vmda_resumo=vcm_vmda_resumo,
                    vcp_vmda_resumo=vcp_vmda_resumo,
                    auto_vmda=auto_vmda,
                    moto_vmda=moto_vmda,
                )
                growth_rates_total = {
                    "Ônibus": float(growth_bus_pct),
                    "VCL": float(growth_vcl_pct),
                    "VCM": float(growth_vcm_pct),
                    "VCP": float(growth_vcp_pct),
                    "Automóvel": float(growth_auto_pct),
                    "Moto": float(growth_moto_pct),
                }
                projection_total_export_df = build_linear_projection_0_to_10_years(
                    resumo_total_sazonal_export_df,
                    growth_rates_total,
                    survey_year=field_survey_year,
                    opening_year=opening_year,
                )
                projection_total_export_df = append_total_minus_group_row(
                    projection_total_export_df,
                    group_to_subtract="Moto",
                    label="Total - Moto",
                )

                if not projection_bus_truck_export_df.empty:
                    st.markdown(
                        f"**Projeção linear de tráfego BusTruck (abertura {opening_year} • Ano_1 a Ano_10)**"
                    )
                    st.caption(
                        "Observação: para coerência com unidades de tráfego, o cálculo de Vt usa "
                        "VMDa (Pesq.) e VMDa (Abertura) arredondados para inteiro."
                    )
                    st.dataframe(projection_bus_truck_export_df, use_container_width=True)
                if projection_total_export_df is not None and not projection_total_export_df.empty:
                    st.markdown(
                        f"**Projeção linear de tráfego Total (com Automóvel e Moto) (abertura {opening_year} • Ano_1 a Ano_10)**"
                    )
                    st.dataframe(projection_total_export_df, use_container_width=True)

            st.caption("Excel oficial (estrutura atual completa).")

            if st.button("Gerar Excel • Distribuição PNCT"):
                output = BytesIO()
                with pd.ExcelWriter(output, engine="openpyxl") as writer:
                        dados_pesq_campo_df = pd.DataFrame(
                            [
                                {"campo": "sentido_ref", "valor": str(sentido_ref)},
                                {"campo": "periodo_pnct_inicio", "valor": str(ref_start)},
                                {"campo": "periodo_pnct_fim", "valor": str(ref_end)},
                                {"campo": "hora_inicio_pesquisa", "valor": int(survey_hour_start)},
                                {"campo": "hora_fim_pesquisa", "valor": int(survey_hour_end)},
                                {"campo": "moto_vmd_campo", "valor": float(moto_vmd)},
                                {"campo": "auto_vmd_campo", "valor": float(auto_vmd)},
                                {"campo": "onibus_vmd_campo", "valor": float(bus_vmd)},
                                {"campo": "caminhoes_vmd_campo", "valor": float(truck_vmd)},
                                {"campo": "total_onibus_caminhoes_vmd_campo", "valor": float(bus_truck_vmd)},
                                {"campo": "total_vmd_campo", "valor": float(total_vmd)},
                                {"campo": "taxa_moto_pct_aa", "valor": float(growth_moto_pct)},
                                {"campo": "taxa_auto_pct_aa", "valor": float(growth_auto_pct)},
                                {"campo": "taxa_onibus_pct_aa", "valor": float(growth_bus_pct)},
                                {"campo": "taxa_vcl_pct_aa", "valor": float(growth_vcl_pct)},
                                {"campo": "taxa_vcm_pct_aa", "valor": float(growth_vcm_pct)},
                                {"campo": "taxa_vcp_pct_aa", "valor": float(growth_vcp_pct)},
                                {"campo": "ano_pnct_referencia", "valor": int(pnct_year)},
                                {"campo": "ano_pesquisa_campo", "valor": int(field_survey_year)},
                                {"campo": "ano_abertura_proj", "valor": int(opening_year)},
                            ]
                        )
                        dados_pesq_campo_df = _sanitize_traffic_columns_for_export(dados_pesq_campo_df)
                        dados_pesq_campo_df.to_excel(
                            writer,
                            index=False,
                            sheet_name="Dados_Pesq_Campo",
                        )

                        dist_export_df = _sanitize_traffic_columns_for_export(dist_df)
                        resumo_distr_all_export_df = _sanitize_traffic_columns_for_export(resumo_distr_all)
                        resumo_bus_truck_export_df = _sanitize_traffic_columns_for_export(resumo_bus_truck)
    
                        dist_export_df.to_excel(writer, index=False, sheet_name="Distribuicao_Expansao_PNCT")
                        resumo_distr_all_export_df.to_excel(
                            writer,
                            index=False,
                            sheet_name="Resumo_Grupos_Distr.",
                        )
                        resumo_bus_truck_export_df.to_excel(
                            writer,
                            index=False,
                            sheet_name="Resumo_Grupos_BusTruck",
                        )
                        if seasonality_export_df is not None and not seasonality_export_df.empty:
                            seasonality_export_df_exp = _sanitize_traffic_columns_for_export(seasonality_export_df)
                            seasonality_export_df_exp.to_excel(
                                writer,
                                index=False,
                                sheet_name="Sazonalidade_PNCT",
                            )
                        if dist_seasonal_export_df is not None and not dist_seasonal_export_df.empty:
                            dist_seasonal_export_df_exp = _sanitize_traffic_columns_for_export(dist_seasonal_export_df)
                            dist_seasonal_export_df_exp.to_excel(
                                writer,
                                index=False,
                                sheet_name="Distribuicao_PNCT_Sazonal",
                            )
                        if resumo_sazonal_all_export_df is not None and not resumo_sazonal_all_export_df.empty:
                            resumo_sazonal_all_export_df_exp = _sanitize_traffic_columns_for_export(
                                resumo_sazonal_all_export_df
                            )
                            resumo_sazonal_all_export_df_exp.to_excel(
                                writer,
                                index=False,
                                sheet_name="Grupos_Sazonal",
                            )
                        if resumo_sazonal_export_df is not None and not resumo_sazonal_export_df.empty:
                            resumo_sazonal_export_df_exp = _sanitize_traffic_columns_for_export(resumo_sazonal_export_df)
                            resumo_sazonal_export_df_exp.to_excel(
                                writer,
                                index=False,
                                sheet_name="Grupos_Truck_Sazonal",
                            )
                        if (
                            resumo_bus_truck_sazonal_export_df is not None
                            and not resumo_bus_truck_sazonal_export_df.empty
                        ):
                            resumo_bus_truck_sazonal_export_df_exp = _sanitize_traffic_columns_for_export(
                                resumo_bus_truck_sazonal_export_df
                            )
                            resumo_bus_truck_sazonal_export_df_exp.to_excel(
                                writer,
                                index=False,
                                sheet_name="Resumo_Grupos_BusTruck_Sazonal",
                            )
                        if resumo_total_sazonal_export_df is not None and not resumo_total_sazonal_export_df.empty:
                            resumo_total_sazonal_export_df_exp = _sanitize_traffic_columns_for_export(
                                resumo_total_sazonal_export_df
                            )
                            resumo_total_sazonal_export_df_exp.to_excel(
                                writer,
                                index=False,
                                sheet_name="Resumo_Grupos_All_Sazonal",
                            )
                        if projection_bus_truck_export_df is not None and not projection_bus_truck_export_df.empty:
                            projection_bus_truck_export_df_exp = _sanitize_traffic_columns_for_export(
                                projection_bus_truck_export_df
                            )
                            projection_bus_truck_export_df_exp.to_excel(
                                writer,
                                index=False,
                                sheet_name="Projecao_Linear_0a10_BusTruck",
                            )
                            ws = writer.sheets.get("Projecao_Linear_0a10_BusTruck")
                            if ws is not None:
                                vt_cols: list[int] = []
                                for col_idx in range(1, ws.max_column + 1):
                                    header = ws.cell(row=1, column=col_idx).value
                                    if isinstance(header, str) and header.startswith("Vt_Ano_"):
                                        vt_cols.append(col_idx)
                                for col_idx in vt_cols:
                                    for row_idx in range(2, ws.max_row + 1):
                                        cell = ws.cell(row=row_idx, column=col_idx)
                                        if isinstance(cell.value, (int, float)) and pd.notna(cell.value):
                                            cell.number_format = "#,##0"
                        if projection_total_export_df is not None and not projection_total_export_df.empty:
                            projection_total_export_df_exp = _sanitize_traffic_columns_for_export(
                                projection_total_export_df
                            )
                            projection_total_export_df_exp.to_excel(
                                writer,
                                index=False,
                                sheet_name="Projecao_Linear_0a10_Total",
                            )
                            ws_total = writer.sheets.get("Projecao_Linear_0a10_Total")
                            if ws_total is not None:
                                vt_cols_total: list[int] = []
                                for col_idx in range(1, ws_total.max_column + 1):
                                    header = ws_total.cell(row=1, column=col_idx).value
                                    if isinstance(header, str) and header.startswith("Vt_Ano_"):
                                        vt_cols_total.append(col_idx)
                                for col_idx in vt_cols_total:
                                    for row_idx in range(2, ws_total.max_row + 1):
                                        cell = ws_total.cell(row=row_idx, column=col_idx)
                                        if isinstance(cell.value, (int, float)) and pd.notna(cell.value):
                                            cell.number_format = "#,##0"
                st.download_button(
                    "Baixar Excel da Distribuição",
                    data=output.getvalue(),
                    file_name="distribuicao_pnct.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

        with st.expander("Prévia dos dados normalizados"):
            st.dataframe(df.head(200), use_container_width=True)
        with st.expander("Prévia dos dados agregados"):
            st.dataframe(df_agg.head(200), use_container_width=True)

    logger.info(
        "Processamento concluído",
        extra={
            "rows_raw": len(df_raw),
            "rows_norm": len(df_norm),
            "rows_filtered": len(df_filtered),
            "rows_agg": len(df_agg),
            "controls": controls,
        },
    )

except Exception as exc:  # pragma: no cover - streamlit surface
    logger.exception("Erro ao processar CSV PNCT")
    st.error(f"Erro ao processar o arquivo: {exc}")
    st.exception(exc)
