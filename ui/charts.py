from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st
import altair as alt
from datetime import datetime

try:
    import vl_convert as vlc
    from PIL import Image
    EXPORT_AVAILABLE = True
except Exception:
    vlc = None
    Image = None
    EXPORT_AVAILABLE = False

from domain.pnct_groups import series_label


COLOR_DOMAIN = ["Ambos", "C", "D"]
COLOR_RANGE = ["#111111", "#1f77b4", "#d62728"]
MONTH_ABBR = {
    1: "jan",
    2: "fev",
    3: "mar",
    4: "abr",
    5: "mai",
    6: "jun",
    7: "jul",
    8: "ago",
    9: "set",
    10: "out",
    11: "nov",
    12: "dez",
}
WEEKDAY_PT = {
    0: "segunda-feira",
    1: "terca-feira",
    2: "quarta-feira",
    3: "quinta-feira",
    4: "sexta-feira",
    5: "sabado",
    6: "domingo",
}


def _normalize_text(value: str) -> str:
    return (
        value.replace("á", "a")
        .replace("à", "a")
        .replace("â", "a")
        .replace("ã", "a")
        .replace("é", "e")
        .replace("ê", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ô", "o")
        .replace("õ", "o")
        .replace("ú", "u")
        .replace("ç", "c")
    )


def _pretty_column(name: str) -> str:
    if "|" in name:
        prefix, raw = [part.strip() for part in name.split("|", 1)]
        return f"{prefix} — {series_label(raw)}"
    return series_label(name)


def _month_label(value: pd.Timestamp) -> str:
    ts = pd.Timestamp(value)
    abbr = MONTH_ABBR.get(ts.month, "")
    return f"{abbr}{ts.year % 100:02d}"

def _is_month_granularity(controls: dict) -> bool:
    granularity = str(controls.get("granularity", "")).strip().lower()
    timeframe = str(controls.get("timeframe_label", "")).strip().lower()
    return _normalize_text(granularity) == "mes" or _normalize_text(timeframe) == "mes"


def _is_week_granularity(controls: dict) -> bool:
    granularity = str(controls.get("granularity", "")).strip().lower()
    timeframe = str(controls.get("timeframe_label", "")).strip().lower()
    return _normalize_text(granularity) == "semana" or _normalize_text(timeframe) == "semana"


def _overlap_days(
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
    selected_start: pd.Timestamp,
    selected_end: pd.Timestamp,
) -> int:
    start = max(period_start.normalize(), selected_start.normalize())
    end = min(period_end.normalize(), selected_end.normalize())
    if end < start:
        return 0
    return int((end - start).days) + 1


def _add_daily_mean(long_df: pd.DataFrame, controls: dict, granularity: str) -> pd.DataFrame:
    if long_df.empty:
        return long_df

    selected_start = pd.Timestamp(controls.get("start_datetime") or long_df["datetime"].min())
    selected_end = pd.Timestamp(controls.get("end_datetime") or long_df["datetime"].max())
    if selected_end < selected_start:
        selected_end = selected_start

    dates = pd.to_datetime(long_df["datetime"], errors="coerce")
    unique_dates = pd.Series(dates.dropna().unique())
    if unique_dates.empty:
        return long_df

    days_map: dict[pd.Timestamp, int] = {}
    if granularity == "semana":
        for dt in unique_dates:
            end = pd.Timestamp(dt).normalize()
            start = end - pd.Timedelta(days=6)
            days_map[pd.Timestamp(dt)] = _overlap_days(start, end, selected_start, selected_end)
    elif granularity == "mes":
        for dt in unique_dates:
            start = pd.Timestamp(dt).normalize()
            end = (start + pd.offsets.MonthEnd(1)).normalize()
            days_map[pd.Timestamp(dt)] = _overlap_days(start, end, selected_start, selected_end)
    else:
        return long_df

    out = long_df.copy()
    out["period_days"] = pd.to_datetime(out["datetime"], errors="coerce").map(days_map).astype("Int64")
    divisor = pd.to_numeric(out["period_days"], errors="coerce")
    out["value"] = out["value"] / divisor.where(divisor > 0, 1.0)
    out["value"] = pd.to_numeric(out["value"], errors="coerce").fillna(0.0).round().clip(lower=0).astype("int64")
    return out


def _to_long(df: pd.DataFrame, default_prefix: str) -> pd.DataFrame:
    cols = [c for c in df.columns if c != "datetime"]
    long_df = df.melt("datetime", value_vars=cols, var_name="series_key", value_name="value")
    long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce").fillna(0.0).round().clip(lower=0).astype("int64")
    long_df["label"] = long_df["series_key"].map(_pretty_column)

    def _prefix(series_key: str) -> str:
        if "|" in series_key:
            return series_key.split("|", 1)[0].strip()
        return default_prefix

    long_df["prefix"] = long_df["series_key"].map(_prefix)
    return long_df


def render_main_chart(df_agg: pd.DataFrame, controls: dict) -> None:
    st.subheader("Gráfico")

    if df_agg.empty:
        st.warning("Sem dados para os filtros selecionados.")
        return

    y_cols = [c for c in df_agg.columns if c != "datetime"]
    if not y_cols:
        st.warning("Selecione ao menos uma série.")
        return

    sentido = controls.get("sentido", "Ambos")
    granularity = str(controls.get("granularity", "hora")).strip().lower()
    is_month = _is_month_granularity(controls)
    is_week = _is_week_granularity(controls)
    show_vmd_toggle = is_week or is_month
    use_vmd = False
    if show_vmd_toggle:
        use_vmd = st.checkbox(
            "VMD (média diária)",
            value=True,
            key=f"use_vmd_{granularity}",
            help=(
                "Quando habilitado, cada ponto semanal/mensal é o volume total do período dividido "
                "pela quantidade de dias desse período dentro do intervalo selecionado."
            ),
        )

    default_prefix = sentido if sentido in COLOR_DOMAIN else "Ambos"
    long_df = _to_long(df_agg, default_prefix=default_prefix)
    if use_vmd:
        long_df = _add_daily_mean(long_df, controls, granularity)

    color_scale = alt.Scale(domain=COLOR_DOMAIN, range=COLOR_RANGE)

    if is_month:
        long_df = long_df.copy()
        month_start = pd.to_datetime(long_df["datetime"], errors="coerce").dt.to_period("M").dt.to_timestamp()
        long_df["month_start"] = month_start
        long_df["month_label"] = long_df["month_start"].map(_month_label).astype(str).str.lower()
        long_df["month_sort"] = long_df["month_start"].dt.year * 12 + long_df["month_start"].dt.month
        months = (
            long_df.dropna(subset=["month_label", "month_sort"])
            .sort_values("month_sort")[["month_sort", "month_label"]]
            .drop_duplicates()
        )
        labels = months["month_label"].tolist()
        index_map = {int(sort): idx for idx, sort in enumerate(months["month_sort"].tolist())}
        long_df["month_index"] = long_df["month_sort"].map(index_map)
        # Drop datetime to avoid Vega treating the axis as temporal.
        long_df = long_df.drop(columns=["datetime", "month_start"])
        label_expr = f"[{', '.join(repr(label) for label in labels)}][datum.value]"
        x_axis = alt.X(
            "month_index:Q",
            title="Mês/Ano",
            axis=alt.Axis(
                values=list(range(len(labels))),
                labelExpr=label_expr,
                labelAngle=315,
                labelOverlap="greedy",
            ),
        )
        nearest_fields = ["month_index", "label", "prefix"]
        tooltip = [
            alt.Tooltip("month_label:N", title="Mês/Ano"),
            alt.Tooltip("prefix:N", title="Sentido"),
            alt.Tooltip("label:N", title="Série"),
            alt.Tooltip("value:Q", title="VMD" if use_vmd else "Volume"),
        ]
        if use_vmd:
            tooltip.append(alt.Tooltip("period_days:Q", title="Dias no período"))
    else:
        x_axis = alt.X("datetime:T", title="Data/Hora")
        nearest_fields = ["datetime", "label", "prefix"]
        tooltip = [
            alt.Tooltip("datetime:T", title="Data/Hora", format="%d/%m/%Y %H:%M"),
            alt.Tooltip("prefix:N", title="Sentido"),
            alt.Tooltip("label:N", title="Série"),
            alt.Tooltip("value:Q", title="VMD" if use_vmd else "Volume"),
        ]
        if granularity == "dia":
            long_df = long_df.copy()
            weekday_num = pd.to_datetime(long_df["datetime"], errors="coerce").dt.dayofweek
            long_df["weekday_label"] = weekday_num.map(WEEKDAY_PT)
            tooltip.insert(1, alt.Tooltip("weekday_label:N", title="Dia da semana"))
        if granularity == "semana":
            long_df = long_df.copy()
            long_df["week_num"] = pd.to_datetime(long_df["datetime"], errors="coerce").dt.isocalendar().week.astype("Int64")
            long_df["week_label"] = long_df["week_num"].map(lambda w: f"{int(w)}ª semana" if pd.notna(w) else "")
            tooltip.insert(0, alt.Tooltip("week_label:N", title="Semana do ano"))
        if use_vmd:
            tooltip.append(alt.Tooltip("period_days:Q", title="Dias no período"))

    base = alt.Chart(long_df).encode(
        x=x_axis,
        y=alt.Y("value:Q", title="VMD" if use_vmd else "Volume"),
    )

    line = base.mark_line().encode(
        color=alt.Color("prefix:N", scale=color_scale, title="Sentido"),
        strokeDash=alt.StrokeDash("label:N", title="Série"),
    )

    nearest = alt.selection_point(
        nearest=True,
        on="mouseover",
        fields=nearest_fields,
        empty=False,
    )

    points = base.mark_point().encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
        color=alt.Color("prefix:N", scale=color_scale, title="Sentido"),
        strokeDash=alt.StrokeDash("label:N", title="Série"),
        tooltip=tooltip,
    ).add_params(nearest)

    rule = base.mark_rule(color="gray").encode(
        opacity=alt.condition(nearest, alt.value(0.3), alt.value(0)),
    )

    chart = (line + points + rule).interactive()

    st.altair_chart(chart, use_container_width=True)
    with st.expander("Exportar gráfico"):
        if not EXPORT_AVAILABLE:
            st.info("Instale `vl-convert-python` e `pillow` para habilitar exportação PNG/JPG.")
        else:
            col_png, col_jpg = st.columns(2)
            export_chart = chart.properties(width=1200, height=600)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if col_png.button("Gerar PNG"):
                png_bytes = vlc.vegalite_to_png(export_chart.to_dict(), scale=2)
                col_png.download_button(
                    "Baixar PNG",
                    data=png_bytes,
                    file_name=f"grafico_pnct_{timestamp}.png",
                    mime="image/png",
                )
            if col_jpg.button("Gerar JPG"):
                png_bytes = vlc.vegalite_to_png(export_chart.to_dict(), scale=2)
                image = Image.open(BytesIO(png_bytes)).convert("RGB")
                output = BytesIO()
                image.save(output, format="JPEG", quality=90)
                col_jpg.download_button(
                    "Baixar JPG",
                    data=output.getvalue(),
                    file_name=f"grafico_pnct_{timestamp}.jpg",
                    mime="image/jpeg",
                )
    mode_label = "VMD (média diária)" if use_vmd else "Volume total"
    st.caption(f"Granularidade: {granularity} • Sentido: {sentido} • Modo: {mode_label}")
