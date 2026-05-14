from __future__ import annotations

from io import BytesIO

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from dataio.cleaning import normalize_pnct_df
from dataio.loader import load_pnct_csv
from domain.pnct_groups import add_pnct_groups, available_series_columns, series_label_map


GRANULARITY_FREQ = {
    "Dia": "D",
    "Semana": "W-SAT",
    "Mês": "MS",
}
WEEKDAY_PT = {
    0: "Segunda",
    1: "Terça",
    2: "Quarta",
    3: "Quinta",
    4: "Sexta",
    5: "Sábado",
    6: "Domingo",
}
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


def _safe_map_month_day_to_year(value: pd.Timestamp, target_year: int) -> pd.Timestamp:
    month = int(pd.Timestamp(value).month)
    day = int(pd.Timestamp(value).day)
    max_day = int(pd.Period(f"{int(target_year)}-{month:02d}").days_in_month)
    day = min(day, max_day)
    return pd.Timestamp(year=int(target_year), month=month, day=day)


def _align_period_bounds(
    start: pd.Timestamp,
    end: pd.Timestamp,
    granularity_ui: str,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    s = pd.Timestamp(start).normalize()
    e = pd.Timestamp(end).normalize()
    if e < s:
        e = s

    if granularity_ui == "Semana":
        # Semana operacional: Domingo 00:00 até Sábado 23:59:59.
        s = s - pd.Timedelta(days=(s.dayofweek + 1) % 7)
        e = e + pd.Timedelta(days=(5 - e.dayofweek) % 7)
    elif granularity_ui == "Mês":
        s = s.replace(day=1)
        e = (e + pd.offsets.MonthEnd(0)).normalize()

    return s, e


def _filter_df_by_comparative_window(
    df: pd.DataFrame,
    target_year: int,
    base_start: pd.Timestamp,
    base_end: pd.Timestamp,
    granularity_ui: str,
) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    mapped_start = _safe_map_month_day_to_year(base_start, int(target_year))
    mapped_end = _safe_map_month_day_to_year(base_end, int(target_year))
    if mapped_end < mapped_start:
        mapped_end = mapped_start

    start_aligned, end_aligned = _align_period_bounds(mapped_start, mapped_end, granularity_ui)
    start_dt = start_aligned.normalize()
    end_dt = end_aligned.replace(hour=23, minute=59, second=59)

    out = df[(df["datetime"] >= start_dt) & (df["datetime"] <= end_dt)].copy()
    return out


def _extract_single_year(df: pd.DataFrame) -> int:
    years = pd.to_datetime(df["datetime"], errors="coerce").dt.year.dropna().unique()
    years = sorted(int(y) for y in years)
    if len(years) != 1:
        raise ValueError(f"Arquivo deve conter exatamente 1 ano. Encontrado(s): {years}")
    return years[0]


def _with_groups(df_raw: pd.DataFrame) -> pd.DataFrame:
    return add_pnct_groups(normalize_pnct_df(df_raw))


def _filter_sentido(df: pd.DataFrame, sentido: str) -> pd.DataFrame:
    if sentido in {"C", "D"}:
        return df[df["sentido"] == sentido].copy()
    return df.copy()


def _hourly_series(df: pd.DataFrame, series_col: str, sentido: str) -> pd.Series:
    base = _filter_sentido(df, sentido)
    hourly = base.groupby("datetime")[series_col].sum().sort_index()
    return pd.to_numeric(hourly, errors="coerce").fillna(0.0)


def _quality_metrics(df: pd.DataFrame, series_col: str, sentido: str) -> dict[str, float]:
    hourly = _hourly_series(df, series_col, sentido)
    if hourly.empty:
        return {
            "horas_observadas": 0,
            "horas_esperadas": 0,
            "horas_faltantes": 0,
            "faltantes_pct": 0.0,
            "horas_zero": 0,
            "zeros_pct": 0.0,
            "dias_observados": 0,
            "dias_esperados": 0,
            "dias_ausentes": 0,
            "dias_ausentes_pct": 0.0,
            "dias_incompletos": 0,
            "dias_incompletos_pct": 0.0,
        }

    dt_min = pd.Timestamp(hourly.index.min()).floor("h")
    dt_max = pd.Timestamp(hourly.index.max()).floor("h")
    expected_hours = int(len(pd.date_range(dt_min, dt_max, freq="h")))
    observed_hours = int(hourly.shape[0])
    missing = max(expected_hours - observed_hours, 0)
    zeros = int((hourly <= 0).sum())
    hourly_counts_by_day = hourly.groupby(hourly.index.normalize()).size()
    observed_days = int(hourly_counts_by_day.shape[0])
    expected_days = int(len(pd.date_range(dt_min.normalize(), dt_max.normalize(), freq="D")))
    missing_days = max(expected_days - observed_days, 0)
    incomplete_days = int((hourly_counts_by_day < 24).sum())

    return {
        "horas_observadas": observed_hours,
        "horas_esperadas": expected_hours,
        "horas_faltantes": missing,
        "faltantes_pct": (missing / expected_hours * 100.0) if expected_hours else 0.0,
        "horas_zero": zeros,
        "zeros_pct": (zeros / observed_hours * 100.0) if observed_hours else 0.0,
        "dias_observados": observed_days,
        "dias_esperados": expected_days,
        "dias_ausentes": missing_days,
        "dias_ausentes_pct": (missing_days / expected_days * 100.0) if expected_days else 0.0,
        "dias_incompletos": incomplete_days,
        "dias_incompletos_pct": (incomplete_days / expected_days * 100.0) if expected_days else 0.0,
    }


def _outlier_count_iqr(values: pd.Series) -> int:
    s = pd.to_numeric(values, errors="coerce").dropna()
    if s.shape[0] < 4:
        return 0
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0:
        return 0
    low = q1 - (1.5 * iqr)
    high = q3 + (1.5 * iqr)
    return int(((s < low) | (s > high)).sum())


def _year_summary(df: pd.DataFrame, year: int, series_col: str, sentido: str) -> dict[str, float | int]:
    hourly = _hourly_series(df, series_col, sentido)
    daily = hourly.groupby(hourly.index.normalize()).sum() if not hourly.empty else pd.Series(dtype="float64")
    q = _quality_metrics(df, series_col, sentido)
    n = int(hourly.shape[0])
    mean = float(hourly.mean()) if n else 0.0
    std = float(hourly.std(ddof=1)) if n > 1 else 0.0
    total = float(hourly.sum()) if n else 0.0
    days = int(daily.shape[0])
    vmd = float(total / days) if days else 0.0
    outliers = _outlier_count_iqr(hourly)

    return {
        "ano": int(year),
        "total": int(round(max(total, 0.0))),
        "vmd": int(round(max(vmd, 0.0))),
        "media_hora": int(round(max(mean, 0.0))),
        "mediana_hora": int(round(max(float(hourly.median()) if n else 0.0, 0.0))),
        "p10_hora": int(round(max(float(hourly.quantile(0.10)) if n else 0.0, 0.0))),
        "p90_hora": int(round(max(float(hourly.quantile(0.90)) if n else 0.0, 0.0))),
        "desvpad_hora": int(round(max(std, 0.0))),
        "cv_hora_pct": (std / mean * 100.0) if mean > 0 else 0.0,
        "outliers_iqr": int(outliers),
        "outliers_iqr_pct": (outliers / n * 100.0) if n else 0.0,
        "dias_com_dados": int(days),
        "horas_observadas": int(q["horas_observadas"]),
        "horas_esperadas": int(q["horas_esperadas"]),
        "horas_faltantes": int(q["horas_faltantes"]),
        "faltantes_pct": float(q["faltantes_pct"]),
        "horas_zero": int(q["horas_zero"]),
        "zeros_pct": float(q["zeros_pct"]),
        "dias_observados": int(q["dias_observados"]),
        "dias_esperados": int(q["dias_esperados"]),
        "dias_ausentes": int(q["dias_ausentes"]),
        "dias_ausentes_pct": float(q["dias_ausentes_pct"]),
        "dias_incompletos": int(q["dias_incompletos"]),
        "dias_incompletos_pct": float(q["dias_incompletos_pct"]),
    }


def _aggregate_for_chart(df: pd.DataFrame, year: int, series_col: str, sentido: str, granularity_ui: str) -> pd.DataFrame:
    freq = GRANULARITY_FREQ[granularity_ui]
    base = _filter_sentido(df, sentido)
    agg = (
        base.groupby(pd.Grouper(key="datetime", freq=freq))[series_col]
        .sum()
        .reset_index()
        .sort_values("datetime")
    )
    agg["ano"] = int(year)
    agg["value"] = pd.to_numeric(agg[series_col], errors="coerce").fillna(0.0).round().clip(lower=0).astype("int64")

    if granularity_ui == "Dia":
        agg["period_idx"] = pd.to_datetime(agg["datetime"], errors="coerce").dt.dayofyear
        agg["period_label"] = agg["period_idx"].astype("int64").astype(str)
        x_title = "Dia do ano"
    elif granularity_ui == "Semana":
        agg["period_idx"] = np.arange(1, len(agg) + 1)
        agg["period_label"] = agg["period_idx"].astype("int64").astype(str)
        x_title = "Semana (índice no ano)"
    else:
        agg["period_idx"] = pd.to_datetime(agg["datetime"], errors="coerce").dt.month.astype("int64")
        agg["period_label"] = agg["period_idx"].map(MONTH_ABBR).fillna("")
        x_title = "Mês"

    agg["x_title"] = x_title
    return agg[["ano", "datetime", "period_idx", "period_label", "value", "x_title"]]


def _add_vmd_to_chart_period(
    chart_df: pd.DataFrame,
    datasets: dict[int, pd.DataFrame],
    series_col: str,
    sentido: str,
    granularity_ui: str,
) -> pd.DataFrame:
    if chart_df.empty or granularity_ui not in {"Semana", "Mês"}:
        return chart_df

    out = chart_df.copy()
    out["period_days"] = 0

    for year, dfi in datasets.items():
        base = _filter_sentido(dfi, sentido)
        if series_col not in base.columns:
            continue
        base = base.copy()
        base["datetime"] = pd.to_datetime(base["datetime"], errors="coerce")
        series_valid = pd.to_numeric(base[series_col], errors="coerce")
        base = base[base["datetime"].notna() & series_valid.notna()].copy()
        if base.empty:
            continue
        base["day_ref"] = base["datetime"].dt.normalize()
        freq = "W-SAT" if granularity_ui == "Semana" else "MS"
        days_by_period = (
            base.groupby(pd.Grouper(key="datetime", freq=freq))["day_ref"]
            .nunique()
            .astype("int64")
        )
        period_days_map = {
            pd.Timestamp(period_key).normalize(): int(days)
            for period_key, days in days_by_period.items()
            if pd.notna(period_key)
        }

        mask = out["ano"] == int(year)
        idxs = out.index[mask]
        for idx in idxs:
            dt = pd.Timestamp(out.at[idx, "datetime"]).normalize()
            out.at[idx, "period_days"] = int(period_days_map.get(dt, 0))

    divisor = pd.to_numeric(out["period_days"], errors="coerce").replace(0, 1)
    out["value"] = (pd.to_numeric(out["value"], errors="coerce").fillna(0.0) / divisor).round().clip(lower=0).astype(
        "int64"
    )
    out["period_days"] = pd.to_numeric(out["period_days"], errors="coerce").fillna(0).astype("int64")
    return out


def _format_pct(value: float) -> str:
    return f"{float(value):.2f}%".replace(".", ",")


def _pct_delta(current: float, base: float) -> float:
    if base <= 0:
        return 0.0
    return (current / base - 1.0) * 100.0


def _render_comparative_glossary() -> None:
    with st.expander("Como interpretar esta aba"):
        st.markdown(
            """
            **Leitura recomendada (passo a passo)**

            1. **Nível diário (tendência)**:
               compare `vmd` e `delta_vmd_pct_vs_base` para entender crescimento/queda entre anos.
            2. **Comportamento horário (dispersão)**:
               use `media_hora`, `mediana_hora`, `p10_hora`, `p90_hora`, `desvpad_hora` e `cv_hora_pct`.
            3. **Qualidade dos dados**:
               valide `faltantes_pct`, `dias_ausentes_pct`, `dias_incompletos_pct`, `zeros_pct` e `outliers_iqr_pct`.
            4. **Conclusão com cautela**:
               se houver baixa qualidade, trate a comparação de tendência com ressalvas.

            **Como ler cada planilha do Excel exportado**

            - **Resumo_Comparativo**: visão principal por ano (nível, dispersão e qualidade).
            - **Serie_Comparada**: série por período para visualização temporal.
            - **Detalhe_Horario**: base horária consolidada para auditoria/análises adicionais.
            - **Distribuicao_KS_ECDF**: comparação de forma da distribuição do ano vs base.
            - **Anomalias_DiaHora**: pontos de ausência/desvio por dia da semana e hora.

            **Glossário de métricas**

            **Campos da planilha/tabela "Resumo por ano"**

            - **ano**: ano de referência do arquivo comparado.
            - **total**: soma de todos os volumes horários da série no ano.
            - **vmd**: Volume Médio Diário do ano (`total / dias_com_dados`).
            - **media_hora**: média dos volumes horários observados.
            - **mediana_hora**: mediana dos volumes horários observados.
            - **p10_hora**: percentil 10% dos volumes horários.
            - **p90_hora**: percentil 90% dos volumes horários.
            - **desvpad_hora**: desvio padrão dos volumes horários.
            - **cv_hora_pct**: coeficiente de variação em % (`desvpad_hora / media_hora * 100`).
            - **outliers_iqr**: quantidade de outliers detectados pela regra do IQR.
            - **outliers_iqr_pct**: percentual de outliers (`outliers_iqr / total_observacoes * 100`).
            - **dias_com_dados**: número de dias com pelo menos uma observação.
            - **horas_observadas**: quantidade de timestamps horários realmente presentes.
            - **horas_esperadas**: quantidade de horas esperadas entre o menor e o maior timestamp do ano.
            - **horas_faltantes**: diferença entre esperado e observado (`horas_esperadas - horas_observadas`).
            - **faltantes_pct**: percentual de horas faltantes (`horas_faltantes / horas_esperadas * 100`).
            - **horas_zero**: quantidade de horas com volume igual a zero.
            - **zeros_pct**: percentual de horas com volume zero (`horas_zero / horas_observadas * 100`).
            - **dias_observados**: quantidade de dias com pelo menos uma hora observada.
            - **dias_esperados**: total de dias esperados entre a menor e a maior data do ano.
            - **dias_ausentes**: dias esperados sem nenhuma observação (`dias_esperados - dias_observados`).
            - **dias_ausentes_pct**: percentual de dias ausentes (`dias_ausentes / dias_esperados * 100`).
            - **dias_incompletos**: dias observados com menos de 24 horas registradas.
            - **dias_incompletos_pct**: percentual de dias incompletos sobre dias esperados.
            - **delta_total_pct_vs_base**: variação percentual do `total` vs ano base.
            - **delta_vmd_pct_vs_base**: variação percentual do `vmd` vs ano base.
            - **crescimento_yoy_total_pct**: crescimento percentual do `total` em relação ao ano imediatamente anterior.

            **Campos da planilha/tabela "Anos com maior alerta"**

            - **ano**: ano avaliado no ranking de alerta.
            - **faltantes_pct**: percentual de horas faltantes no ano.
            - **dias_ausentes_pct**: percentual de dias sem nenhuma observação no ano.
            - **outliers_iqr_pct**: percentual de observações atípicas detectadas por IQR.
            - **zeros_pct**: percentual de horas com volume igual a zero.
            - **delta_vmd_pct_vs_base**: diferença percentual do VMD do ano em relação ao ano base.
            - **score_alerta**: índice composto para priorização de risco:
              `0.30*faltantes_pct + 0.20*dias_ausentes_pct + 0.25*outliers_iqr_pct + 0.15*zeros_pct + 0.10*abs(delta_vmd_pct_vs_base)`.
              Quanto maior o score, maior o alerta.

            **O que é KS e ECDF**

            - **ECDF (Empirical Cumulative Distribution Function)**: função de distribuição acumulada empírica.
              Mostra, para cada volume `x`, a fração observada de dados com valor `<= x`.
            - **KS (Kolmogorov-Smirnov, 2 amostras)**: teste estatístico que compara duas distribuições
              usando a maior distância vertical entre suas ECDFs.

            **Campos da planilha/tabela "Diferença de distribuição (KS/ECDF)"**

            - **ano**: ano comparado contra o ano base.
            - **n_base**: tamanho da amostra do ano base usada na comparação.
            - **n_cmp**: tamanho da amostra do ano comparado.
            - **ks_d**: estatística D do teste KS (máxima diferença entre ECDFs). Quanto maior, mais diferentes.
            - **ks_pvalue_aprox**: p-valor aproximado do KS. Valores menores sugerem diferença estatística relevante.
            - **ecdf_mae**: erro médio absoluto entre quantis das distribuições (distância média de forma/nível).
            - **delta_mediana_vs_base**: diferença da mediana do ano comparado menos a mediana do ano base.
            - **delta_p90_vs_base**: diferença do percentil 90 do ano comparado menos o do ano base.
            - **distribuicao_diferente_5pct**: flag booleana (`True/False`) indicando diferença a 5% (`p < 0,05`).

            **Campos da planilha/tabela "Anomalias por dia/hora (vs ano base)"**

            - **ano**: ano comparado contra o ano base.
            - **weekday**: dia da semana do bucket de análise (Segunda...Domingo).
            - **hora**: hora do bucket (0 a 23).
            - **n_base**: quantidade de observações desse bucket no ano base.
            - **n_cmp**: quantidade de observações desse bucket no ano comparado.
            - **base_mediana**: mediana do volume no bucket do ano base.
            - **base_media**: média do volume no bucket do ano base.
            - **base_desvpad**: desvio padrão do volume no bucket do ano base.
            - **base_mad**: MAD (Median Absolute Deviation) do bucket no ano base.
            - **cmp_media**: média do volume no bucket do ano comparado.
            - **delta_media_vs_base**: diferença `cmp_media - base_media`.
            - **ausencia_cmp**: `True` quando o bucket existe no base e não tem observação no comparado (`n_cmp = 0`).
            - **z_robusto**: escore de desvio robusto do bucket, usando MAD (com fallback para desvio padrão).
            - **anomalia_desvio**: `True` quando `|z_robusto| >= 3`.
            - **score_anomalia**: prioridade de alerta do bucket (ausência recebe 999; caso contrário usa `|z_robusto|`).

            **Variação total (min->max)**

            - **O que é**: variação percentual entre o menor e o maior volume total anual dentro dos anos comparados.
            - **Como mede**: `((max(total) / min(total)) - 1) * 100`.
            - **Leitura**: mostra a amplitude global de crescimento/queda entre os anos da comparação.

            **Pior % faltantes**

            - **O que é**: maior percentual de horas faltantes entre os anos comparados.
            - **Como mede**:
              `horas_faltantes = horas_esperadas - horas_observadas`,
              `% faltantes = horas_faltantes / horas_esperadas * 100`.
            - **Leitura**: indica o ano com maior problema de cobertura de dados.

            **Pior % outliers (IQR)**

            - **O que é**: maior percentual de observações consideradas atípicas (outliers) entre os anos.
            - **Como mede**:
              `outliers_iqr_pct = quantidade_outliers / total_observacoes * 100`.
            - **Leitura**: indica o ano com maior nível de valores extremos.

            **IQR (Intervalo Interquartil)**

            - **O que é**: medida de dispersão central da distribuição.
            - **Como mede**:
              `IQR = Q3 - Q1`, onde `Q1` é o percentil 25% e `Q3` é o percentil 75%.
            - **Regra de outlier usada**:
              limite inferior `Q1 - 1.5*IQR` e limite superior `Q3 + 1.5*IQR`.
              Valores fora desses limites são marcados como outliers.
            """
        )


def _ks_2samp_stat(base_values: pd.Series, cmp_values: pd.Series) -> tuple[float, float]:
    x = np.sort(pd.to_numeric(base_values, errors="coerce").dropna().to_numpy(dtype=float))
    y = np.sort(pd.to_numeric(cmp_values, errors="coerce").dropna().to_numpy(dtype=float))
    n1 = int(x.size)
    n2 = int(y.size)
    if n1 == 0 or n2 == 0:
        return (0.0, 1.0)

    data_all = np.sort(np.concatenate([x, y]))
    cdf1 = np.searchsorted(x, data_all, side="right") / n1
    cdf2 = np.searchsorted(y, data_all, side="right") / n2
    d = float(np.max(np.abs(cdf1 - cdf2)))

    n_eff = (n1 * n2) / (n1 + n2)
    if n_eff <= 0:
        return (d, 1.0)
    lam = (np.sqrt(n_eff) + 0.12 + 0.11 / np.sqrt(n_eff)) * d
    j = np.arange(1, 101, dtype=float)
    p = float(2.0 * np.sum(((-1.0) ** (j - 1.0)) * np.exp(-2.0 * (j**2) * (lam**2))))
    p = max(min(p, 1.0), 0.0)
    return (d, p)


def _ecdf_distance(base_values: pd.Series, cmp_values: pd.Series) -> float:
    x = pd.to_numeric(base_values, errors="coerce").dropna()
    y = pd.to_numeric(cmp_values, errors="coerce").dropna()
    if x.empty or y.empty:
        return 0.0
    qs = np.linspace(0.01, 0.99, 99)
    qx = x.quantile(qs).to_numpy(dtype=float)
    qy = y.quantile(qs).to_numpy(dtype=float)
    return float(np.mean(np.abs(qx - qy)))


def _distribution_comparison(
    detail_df: pd.DataFrame,
    base_year: int,
) -> pd.DataFrame:
    out_rows: list[dict[str, float | int | str]] = []
    base_vals = detail_df.loc[detail_df["ano"] == int(base_year), "volume"]
    if base_vals.empty:
        return pd.DataFrame()

    years = sorted(detail_df["ano"].dropna().astype(int).unique().tolist())
    base_med = float(pd.to_numeric(base_vals, errors="coerce").median())
    base_p90 = float(pd.to_numeric(base_vals, errors="coerce").quantile(0.90))
    for year in years:
        cmp_vals = detail_df.loc[detail_df["ano"] == int(year), "volume"]
        d, p = _ks_2samp_stat(base_vals, cmp_vals)
        ecdf_mae = _ecdf_distance(base_vals, cmp_vals)
        cmp_med = float(pd.to_numeric(cmp_vals, errors="coerce").median()) if not cmp_vals.empty else 0.0
        cmp_p90 = float(pd.to_numeric(cmp_vals, errors="coerce").quantile(0.90)) if not cmp_vals.empty else 0.0
        out_rows.append(
            {
                "ano": int(year),
                "n_base": int(base_vals.shape[0]),
                "n_cmp": int(cmp_vals.shape[0]),
                "ks_d": float(d),
                "ks_pvalue_aprox": float(p),
                "ecdf_mae": float(ecdf_mae),
                "delta_mediana_vs_base": float(cmp_med - base_med),
                "delta_p90_vs_base": float(cmp_p90 - base_p90),
                "distribuicao_diferente_5pct": bool((year != int(base_year)) and (p < 0.05)),
            }
        )

    out = pd.DataFrame(out_rows).sort_values("ano").reset_index(drop=True)
    for col in ["delta_mediana_vs_base", "delta_p90_vs_base"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).round().astype("int64")
    for col in ["ks_d", "ks_pvalue_aprox", "ecdf_mae"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).round(4)
    return out


def _build_hour_bucket(df: pd.DataFrame, series_col: str, sentido: str) -> pd.DataFrame:
    base = _filter_sentido(df, sentido).copy()
    base["volume"] = pd.to_numeric(base[series_col], errors="coerce").fillna(0.0)
    base["weekday_num"] = pd.to_datetime(base["datetime"], errors="coerce").dt.dayofweek
    base["weekday"] = base["weekday_num"].map(WEEKDAY_PT)
    base["hora"] = pd.to_datetime(base["datetime"], errors="coerce").dt.hour
    return base[["datetime", "weekday", "hora", "volume"]].dropna(subset=["datetime", "weekday", "hora"])


def _hourly_anomaly_panel(
    datasets: dict[int, pd.DataFrame],
    base_year: int,
    series_col: str,
    sentido: str,
) -> pd.DataFrame:
    if int(base_year) not in datasets:
        return pd.DataFrame()

    base_hour = _build_hour_bucket(datasets[int(base_year)], series_col, sentido)
    if base_hour.empty:
        return pd.DataFrame()

    prof = (
        base_hour.groupby(["weekday", "hora"])["volume"]
        .agg(
            n_base="count",
            base_mediana="median",
            base_media="mean",
            base_desvpad="std",
        )
        .reset_index()
    )
    mad = (
        base_hour.groupby(["weekday", "hora"])["volume"]
        .apply(lambda s: np.median(np.abs(s - np.median(s))))
        .reset_index(name="base_mad")
    )
    prof = prof.merge(mad, on=["weekday", "hora"], how="left")

    rows: list[dict[str, float | int | str | bool]] = []
    for year, dfi in sorted(datasets.items()):
        if int(year) == int(base_year):
            continue
        cmp_hour = _build_hour_bucket(dfi, series_col, sentido)
        cmp_prof = (
            cmp_hour.groupby(["weekday", "hora"])["volume"]
            .agg(n_cmp="count", cmp_media="mean")
            .reset_index()
        )
        merged = prof.merge(cmp_prof, on=["weekday", "hora"], how="left")
        merged["n_cmp"] = pd.to_numeric(merged["n_cmp"], errors="coerce").fillna(0).astype("int64")
        merged["cmp_media"] = pd.to_numeric(merged["cmp_media"], errors="coerce")
        merged["ausencia_cmp"] = merged["n_cmp"] == 0

        scale = pd.to_numeric(merged["base_mad"], errors="coerce").fillna(0.0) * 1.4826
        fallback = pd.to_numeric(merged["base_desvpad"], errors="coerce").fillna(0.0)
        denom = np.where(scale > 0, scale, np.where(fallback > 0, fallback, 1.0))
        delta = pd.to_numeric(merged["cmp_media"], errors="coerce").fillna(0.0) - pd.to_numeric(
            merged["base_mediana"], errors="coerce"
        ).fillna(0.0)
        merged["z_robusto"] = delta / denom
        merged["anomalia_desvio"] = (~merged["ausencia_cmp"]) & (merged["z_robusto"].abs() >= 3.0)
        merged["ano"] = int(year)

        rows.append(merged)

    if not rows:
        return pd.DataFrame()

    out = pd.concat(rows, ignore_index=True)
    out["delta_media_vs_base"] = (
        pd.to_numeric(out["cmp_media"], errors="coerce").fillna(0.0)
        - pd.to_numeric(out["base_media"], errors="coerce").fillna(0.0)
    ).round()
    out["delta_media_vs_base"] = out["delta_media_vs_base"].astype("int64")
    out["base_media"] = pd.to_numeric(out["base_media"], errors="coerce").fillna(0.0).round().astype("int64")
    out["cmp_media"] = pd.to_numeric(out["cmp_media"], errors="coerce").fillna(0.0).round().astype("int64")
    out["base_mediana"] = pd.to_numeric(out["base_mediana"], errors="coerce").fillna(0.0).round().astype("int64")
    out["base_mad"] = pd.to_numeric(out["base_mad"], errors="coerce").fillna(0.0).round(2)
    out["z_robusto"] = pd.to_numeric(out["z_robusto"], errors="coerce").fillna(0.0).round(2)
    out["score_anomalia"] = np.where(
        out["ausencia_cmp"],
        999.0,
        np.abs(pd.to_numeric(out["z_robusto"], errors="coerce").fillna(0.0)),
    )

    return out.sort_values(["score_anomalia", "ano"], ascending=[False, True]).reset_index(drop=True)


def _build_comparison_excel(
    summary: pd.DataFrame,
    chart_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    distribution_df: pd.DataFrame,
    anomaly_df: pd.DataFrame,
) -> bytes:
    readme_df = pd.DataFrame(
        [
            {
                "seção": "Objetivo",
                "orientação": "Comparar anos diferentes com foco em nível diário (VMD), comportamento horário e qualidade dos dados.",
            },
            {
                "seção": "Leitura 1",
                "orientação": "Comece em Resumo_Comparativo: compare vmd e delta_vmd_pct_vs_base para tendência anual.",
            },
            {
                "seção": "Leitura 2",
                "orientação": "No Resumo_Comparativo, avalie dispersão horária com media_hora, mediana_hora, p10_hora, p90_hora, desvpad_hora e cv_hora_pct.",
            },
            {
                "seção": "Leitura 3",
                "orientação": "Valide qualidade em faltantes_pct, dias_ausentes_pct, dias_incompletos_pct, zeros_pct e outliers_iqr_pct antes da conclusão.",
            },
            {
                "seção": "Planilha",
                "orientação": "Serie_Comparada: evolução por período (ponto no tempo) para comparação visual entre anos.",
            },
            {
                "seção": "Planilha",
                "orientação": "Detalhe_Horario: observações horárias usadas nos cálculos estatísticos.",
            },
            {
                "seção": "Planilha",
                "orientação": "Distribuicao_KS_ECDF: mede diferença de distribuição vs ano base (KS, p-valor e distâncias).",
            },
            {
                "seção": "Planilha",
                "orientação": "Anomalias_DiaHora: identifica ausências e desvios relevantes por bucket de dia da semana/hora.",
            },
            {
                "seção": "Nota VMD",
                "orientação": "Nos gráficos semanal/mensal em modo VMD, o divisor usa dias com dados no período (não dias de calendário).",
            },
        ]
    )
    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        readme_df.to_excel(writer, index=False, sheet_name="README")
        summary.to_excel(writer, index=False, sheet_name="Resumo_Comparativo")
        chart_df.to_excel(writer, index=False, sheet_name="Serie_Comparada")
        detail_df.to_excel(writer, index=False, sheet_name="Detalhe_Horario")
        distribution_df.to_excel(writer, index=False, sheet_name="Distribuicao_KS_ECDF")
        anomaly_df.to_excel(writer, index=False, sheet_name="Anomalias_DiaHora")
    return out.getvalue()


def _extract_selected_point_ids(event_state, selection_name: str) -> list[int]:
    if event_state is None:
        return []

    selection_root = None
    if hasattr(event_state, "selection"):
        selection_root = getattr(event_state, "selection")
    elif isinstance(event_state, dict):
        selection_root = event_state.get("selection")
    if selection_root is None:
        return []

    payload = None
    if isinstance(selection_root, dict):
        payload = selection_root.get(selection_name)
    elif hasattr(selection_root, selection_name):
        payload = getattr(selection_root, selection_name)
    if payload is None:
        return []

    ids: list[int] = []
    if isinstance(payload, dict):
        if "point_id" in payload:
            val = payload["point_id"]
            if isinstance(val, (list, tuple)):
                ids.extend(int(v) for v in val)
            else:
                ids.append(int(val))
        if "values" in payload and isinstance(payload["values"], list):
            for item in payload["values"]:
                if isinstance(item, dict) and "point_id" in item:
                    ids.append(int(item["point_id"]))
    elif isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict) and "point_id" in item:
                ids.append(int(item["point_id"]))
            elif isinstance(item, (int, float)):
                ids.append(int(item))

    return sorted(set(ids))


def _render_magnet_measure_tool(
    chart_df: pd.DataFrame,
    granularity_ui: str,
    use_vmd: bool,
    selected_point_ids: list[int],
) -> None:
    if chart_df.empty:
        return

    st.markdown("**Ferramenta de medição (imã)**")
    if len(selected_point_ids) < 2:
        st.caption("Com o imã ativo, clique em dois pontos no gráfico para medir a variação. Dê duplo clique para limpar.")
        return

    work = chart_df.copy().sort_values(["ano", "datetime"]).reset_index(drop=True)
    selected = work[work["point_id"].isin(selected_point_ids)].copy()
    selected = selected.sort_values("datetime")
    p_start = selected.iloc[0]
    p_end = selected.iloc[-1]
    dt_start = pd.Timestamp(p_start["datetime"])
    dt_end = pd.Timestamp(p_end["datetime"])

    v_start = float(p_start["value"])
    v_end = float(p_end["value"])
    delta_abs = v_end - v_start
    delta_pct = ((v_end / v_start) - 1.0) * 100.0 if v_start > 0 else np.nan

    if granularity_ui == "Dia":
        periods = int((dt_end.normalize() - dt_start.normalize()).days)
        period_text = f"{periods} dia(s)"
    elif granularity_ui == "Semana":
        periods = max(int((dt_end.normalize() - dt_start.normalize()).days // 7), 0)
        period_text = f"{periods} semana(s)"
    else:
        periods = max((dt_end.year - dt_start.year) * 12 + (dt_end.month - dt_start.month), 0)
        period_text = f"{periods} mês(es)"

    value_label = "VMD" if use_vmd else "Volume"
    msg = (
        f"**Início:** {int(round(v_start))}  "
        f"• **Fim:** {int(round(v_end))}  "
        f"• **Δ abs:** {int(round(delta_abs))}  "
        f"• **Δ %:** {'—' if pd.isna(delta_pct) else f'{delta_pct:.2f}%'}  \n"
        f"**Período medido:** {dt_start.strftime('%d/%m/%Y')} até {dt_end.strftime('%d/%m/%Y')} "
        f"({period_text})  \n"
        f"**Métrica:** {value_label}"
    )
    st.caption(f"Pontos selecionados: {len(selected_point_ids)} (usando primeiro e último por data)")
    st.info(msg)


def render_comparative_analysis(base_df: pd.DataFrame) -> None:
    st.subheader("Análise Comparativa")
    st.caption(
        "Compare estatisticamente o CSV base (carregado no sidebar) com outros CSVs PNCT de anos diferentes."
    )
    _render_comparative_glossary()

    try:
        base_year = _extract_single_year(base_df)
    except Exception as exc:
        st.error(f"CSV base inválido para comparação: {exc}")
        return

    base_signature = (
        f"{int(base_year)}|{int(base_df.shape[0])}|"
        f"{pd.Timestamp(base_df['datetime'].min())}|{pd.Timestamp(base_df['datetime'].max())}"
    )
    if st.session_state.get("cmp_base_signature") != base_signature:
        st.session_state["cmp_base_signature"] = base_signature
        st.session_state["cmp_uploader_nonce"] = int(st.session_state.get("cmp_uploader_nonce", 0)) + 1
        for key in [
            "cmp_series",
            "cmp_sentido",
            "cmp_gran",
            "cmp_anomaly_filter",
            "cmp_anomaly_max_rows",
            "cmp_period_start",
            "cmp_period_end",
            "cmp_m_start",
            "cmp_m_end",
            "cmp_use_vmd_semana",
            "cmp_use_vmd_mês",
            "cmp_active_years",
        ]:
            st.session_state.pop(key, None)

    uploader_key = f"cmp_csvs_{int(st.session_state.get('cmp_uploader_nonce', 0))}"
    uploads = st.file_uploader(
        "Upload de CSVs comparativos (mesma estrutura PNCT)",
        type=["csv"],
        accept_multiple_files=True,
        key=uploader_key,
    )

    uploaded_datasets: dict[int, pd.DataFrame] = {}
    errors: list[str] = []

    for up in uploads or []:
        try:
            up.seek(0)
            raw = load_pnct_csv(up)
            df_cmp = _with_groups(raw)
            year = _extract_single_year(df_cmp)
            if year == int(base_year):
                errors.append(f"{up.name}: ano {year} é o mesmo do CSV base.")
                continue
            if year in uploaded_datasets:
                errors.append(f"{up.name}: ano {year} duplicado (já carregado).")
                continue
            uploaded_datasets[year] = df_cmp
        except Exception as exc:
            errors.append(f"{up.name}: {exc}")

    if errors:
        st.warning("Alguns arquivos não foram incluídos:")
        for msg in errors:
            st.write(f"- {msg}")

    active_uploaded_years = sorted(uploaded_datasets.keys())
    if active_uploaded_years:
        selected_years = st.multiselect(
            "Arquivos comparativos ativos",
            options=active_uploaded_years,
            default=active_uploaded_years,
            format_func=lambda y: f"Ano {int(y)}",
            key="cmp_active_years",
            help="Desmarque anos para excluir imediatamente da análise comparativa.",
        )
    else:
        selected_years = []

    datasets: dict[int, pd.DataFrame] = {int(base_year): base_df}
    for year in selected_years:
        datasets[int(year)] = uploaded_datasets[int(year)]

    years_sorted = sorted(datasets.keys())
    st.caption(f"Ano base: {base_year} • Anos disponíveis: {', '.join(str(y) for y in years_sorted)}")

    if len(years_sorted) < 2:
        st.info("Envie ao menos 1 CSV adicional para habilitar a comparação entre anos.")
        return

    series_options = available_series_columns(base_df)
    labels = series_label_map(series_options)

    c1, c2, c3 = st.columns(3)
    series_col = c1.selectbox(
        "Série comparada",
        options=series_options,
        index=series_options.index("total_geral") if "total_geral" in series_options else 0,
        format_func=lambda s: labels.get(s, s),
        key="cmp_series",
    )
    sentido = c2.selectbox("Sentido", options=["Ambos", "C", "D"], index=0, key="cmp_sentido")
    granularity_ui = c3.selectbox("Granularidade", options=["Dia", "Semana", "Mês"], index=2, key="cmp_gran")
    use_vmd = False
    if granularity_ui in {"Semana", "Mês"}:
        use_vmd = st.checkbox(
            "VMD (média diária)",
            value=True,
            key=f"cmp_use_vmd_{granularity_ui.lower()}",
            help="Quando habilitado, cada ponto semanal/mensal é o volume total dividido pelos dias do período.",
        )

    base_dates = pd.to_datetime(base_df["datetime"], errors="coerce").dropna()
    base_min_date = pd.Timestamp(base_dates.min()).date()
    base_max_date = pd.Timestamp(base_dates.max()).date()

    period_col1, period_col2 = st.columns(2)
    if granularity_ui == "Mês":
        start_month = period_col1.number_input("Mês inicial", min_value=1, max_value=12, value=1, step=1, key="cmp_m_start")
        end_month = period_col2.number_input("Mês final", min_value=1, max_value=12, value=12, step=1, key="cmp_m_end")
        if end_month < start_month:
            end_month = start_month
        filter_start_base = pd.Timestamp(year=int(base_year), month=int(start_month), day=1)
        end_base_raw = pd.Timestamp(year=int(base_year), month=int(end_month), day=1)
        filter_end_base = (end_base_raw + pd.offsets.MonthEnd(0)).normalize()
    else:
        start_default = base_min_date
        end_default = base_max_date
        filter_start_date = period_col1.date_input(
            "Início do período comparativo (ano base)",
            value=start_default,
            min_value=base_min_date,
            max_value=base_max_date,
            key="cmp_period_start",
        )
        filter_end_date = period_col2.date_input(
            "Fim do período comparativo (ano base)",
            value=end_default,
            min_value=filter_start_date,
            max_value=base_max_date,
            key="cmp_period_end",
        )
        filter_start_base = pd.Timestamp(filter_start_date)
        filter_end_base = pd.Timestamp(filter_end_date)

    aligned_s, aligned_e = _align_period_bounds(filter_start_base, filter_end_base, granularity_ui)
    st.caption(
        "Período base aplicado: "
        f"{aligned_s.strftime('%d/%m/%Y')} a {aligned_e.strftime('%d/%m/%Y')} ({granularity_ui})"
    )

    filtered_datasets: dict[int, pd.DataFrame] = {}
    for year in years_sorted:
        filtered_datasets[year] = _filter_df_by_comparative_window(
            datasets[year],
            int(year),
            pd.Timestamp(filter_start_base),
            pd.Timestamp(filter_end_base),
            granularity_ui,
        )

    summary_rows: list[dict[str, float | int]] = []
    chart_parts: list[pd.DataFrame] = []
    detail_rows: list[pd.DataFrame] = []

    for year in years_sorted:
        dfi = filtered_datasets[year]
        if dfi.empty:
            continue
        summary_rows.append(_year_summary(dfi, year, series_col, sentido))
        chart_parts.append(_aggregate_for_chart(dfi, year, series_col, sentido, granularity_ui))
        hourly = _hourly_series(dfi, series_col, sentido).reset_index()
        hourly.columns = ["datetime", "volume"]
        hourly["ano"] = year
        hourly["volume"] = pd.to_numeric(hourly["volume"], errors="coerce").fillna(0.0).round().clip(lower=0).astype("int64")
        detail_rows.append(hourly[["ano", "datetime", "volume"]])

    if not summary_rows:
        st.warning("Sem dados no período comparativo selecionado.")
        return

    summary = pd.DataFrame(summary_rows).sort_values("ano").reset_index(drop=True)
    base_row = summary[summary["ano"] == int(base_year)]
    if base_row.empty:
        st.error("Não foi possível localizar o ano base para cálculo de deltas.")
        return

    base_total = float(base_row["total"].iloc[0])
    base_vmd = float(base_row["vmd"].iloc[0])
    summary["delta_total_pct_vs_base"] = summary["total"].apply(lambda x: _pct_delta(float(x), base_total))
    summary["delta_vmd_pct_vs_base"] = summary["vmd"].apply(lambda x: _pct_delta(float(x), base_vmd))
    summary["crescimento_yoy_total_pct"] = summary["total"].pct_change().fillna(0.0) * 100.0

    colk1, colk2, colk3, colk4 = st.columns(4)
    total_growth = _pct_delta(float(summary["total"].max()), float(summary["total"].min()))
    worst_missing = float(summary["faltantes_pct"].max())
    worst_outlier = float(summary["outliers_iqr_pct"].max())
    colk1.metric("Anos comparados", f"{len(summary)}")
    colk2.metric("Variação total (min->max)", _format_pct(total_growth))
    colk3.metric("Pior % faltantes", _format_pct(worst_missing))
    colk4.metric("Pior % outliers (IQR)", _format_pct(worst_outlier))

    st.markdown("**Resumo por ano**")
    show = summary.copy()
    int_cols = [
        "total",
        "vmd",
        "media_hora",
        "mediana_hora",
        "p10_hora",
        "p90_hora",
        "desvpad_hora",
        "outliers_iqr",
        "dias_com_dados",
        "horas_observadas",
        "horas_esperadas",
        "horas_faltantes",
        "horas_zero",
        "dias_observados",
        "dias_esperados",
        "dias_ausentes",
        "dias_incompletos",
    ]
    for col in int_cols:
        if col in show.columns:
            show[col] = pd.to_numeric(show[col], errors="coerce").fillna(0).astype("int64")
    for col in [
        "cv_hora_pct",
        "outliers_iqr_pct",
        "faltantes_pct",
        "zeros_pct",
        "dias_ausentes_pct",
        "dias_incompletos_pct",
        "delta_total_pct_vs_base",
        "delta_vmd_pct_vs_base",
        "crescimento_yoy_total_pct",
    ]:
        if col in show.columns:
            show[col] = pd.to_numeric(show[col], errors="coerce").fillna(0.0).round(2)
    st.dataframe(show, use_container_width=True)

    st.markdown("**Série comparada por período**")
    chart_df = pd.concat(chart_parts, ignore_index=True)
    if use_vmd:
        chart_df = _add_vmd_to_chart_period(chart_df, filtered_datasets, series_col, sentido, granularity_ui)
    chart_df = chart_df.copy()
    chart_df["point_id"] = chart_df.reset_index().index.astype(int)
    x_title = str(chart_df["x_title"].iloc[0]) if not chart_df.empty else "Período"
    y_title = "VMD" if use_vmd else "Volume"
    tooltip_fields = [
        alt.Tooltip("ano:N", title="Ano"),
        alt.Tooltip("datetime:T", title="Data de referência", format="%d/%m/%Y"),
        alt.Tooltip("value:Q", title=y_title),
    ]
    if granularity_ui == "Mês":
        tooltip_fields.insert(1, alt.Tooltip("period_label:N", title="Mês"))
        x_encoding = alt.X(
            "period_label:N",
            title=x_title,
            sort=list(MONTH_ABBR.values()),
        )
    else:
        tooltip_fields.insert(1, alt.Tooltip("period_idx:Q", title=x_title))
        x_encoding = alt.X("period_idx:Q", title=x_title)
    if use_vmd:
        tooltip_fields.append(alt.Tooltip("period_days:Q", title="Dias com dados no período"))
    base_chart = alt.Chart(chart_df).encode(
        x=x_encoding,
        y=alt.Y("value:Q", title=y_title),
        color=alt.Color("ano:N", title="Ano"),
        tooltip=tooltip_fields,
    )
    chart = base_chart.mark_line(point=True).interactive()
    st.altair_chart(
        chart,
        use_container_width=True,
        key="cmp_chart",
    )

    st.markdown("**Anos com maior alerta**")
    alerts = summary[
        [
            "ano",
            "faltantes_pct",
            "dias_ausentes_pct",
            "outliers_iqr_pct",
            "zeros_pct",
            "delta_vmd_pct_vs_base",
        ]
    ].copy()
    alerts["score_alerta"] = (
        alerts["faltantes_pct"] * 0.30
        + alerts["dias_ausentes_pct"] * 0.20
        + alerts["outliers_iqr_pct"] * 0.25
        + alerts["zeros_pct"] * 0.15
        + alerts["delta_vmd_pct_vs_base"].abs() * 0.10
    )
    alerts = alerts.sort_values("score_alerta", ascending=False).reset_index(drop=True)
    for col in [
        "faltantes_pct",
        "dias_ausentes_pct",
        "outliers_iqr_pct",
        "zeros_pct",
        "delta_vmd_pct_vs_base",
        "score_alerta",
    ]:
        alerts[col] = alerts[col].round(2)
    st.dataframe(alerts, use_container_width=True)

    detail_df = pd.concat(detail_rows, ignore_index=True).sort_values(["ano", "datetime"])

    st.markdown("**Diferença de distribuição (KS/ECDF)**")
    distribution_df = _distribution_comparison(detail_df, int(base_year))
    if distribution_df.empty:
        st.info("Sem dados suficientes para comparar distribuições.")
    else:
        dist_show = distribution_df.copy()
        for col in ["ks_d", "ks_pvalue_aprox", "ecdf_mae"]:
            dist_show[col] = pd.to_numeric(dist_show[col], errors="coerce").fillna(0.0).round(4)
        st.dataframe(dist_show, use_container_width=True)

    st.markdown("**Anomalias por dia/hora (vs ano base)**")
    anomaly_df = _hourly_anomaly_panel(filtered_datasets, int(base_year), series_col, sentido)
    if anomaly_df.empty:
        st.info("Sem dados suficientes para análise de anomalias por dia/hora.")
    else:
        filter_col1, filter_col2 = st.columns(2)
        anomaly_filter = filter_col1.selectbox(
            "Filtro de anomalia",
            options=[
                "Todos",
                "Somente ausências",
                "Somente desvios",
                "Ausências + desvios",
            ],
            index=0,
            key="cmp_anomaly_filter",
        )
        max_rows = int(
            filter_col2.number_input(
                "Máximo de linhas",
                min_value=20,
                max_value=2000,
                value=200,
                step=20,
                key="cmp_anomaly_max_rows",
            )
        )

        filtered_anom = anomaly_df.copy()
        if anomaly_filter == "Somente ausências":
            filtered_anom = filtered_anom[filtered_anom["ausencia_cmp"]]
        elif anomaly_filter == "Somente desvios":
            filtered_anom = filtered_anom[filtered_anom["anomalia_desvio"]]
        elif anomaly_filter == "Ausências + desvios":
            filtered_anom = filtered_anom[filtered_anom["ausencia_cmp"] | filtered_anom["anomalia_desvio"]]

        top_anom = filtered_anom[
            [
                "ano",
                "weekday",
                "hora",
                "n_base",
                "n_cmp",
                "base_media",
                "cmp_media",
                "delta_media_vs_base",
                "ausencia_cmp",
                "anomalia_desvio",
                "z_robusto",
                "score_anomalia",
            ]
        ].copy()
        top_anom = top_anom.sort_values("score_anomalia", ascending=False).head(max_rows).reset_index(drop=True)
        top_anom["score_anomalia"] = pd.to_numeric(top_anom["score_anomalia"], errors="coerce").fillna(0.0).round(2)
        st.caption(f"Linhas exibidas: {len(top_anom)}")
        st.dataframe(top_anom, use_container_width=True, height=420)

    st.markdown("**Exportar comparação**")
    excel_bytes = _build_comparison_excel(show, chart_df, detail_df, distribution_df, anomaly_df)
    st.download_button(
        "Baixar Excel comparativo",
        data=excel_bytes,
        file_name=f"comparativo_pnct_{base_year}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="cmp_export_xlsx",
    )
