from __future__ import annotations

from io import BytesIO

import pandas as pd
from openpyxl import load_workbook

from ui.comparative import (
    _add_vmd_to_chart_period,
    _aggregate_for_chart,
    _build_comparison_excel,
    _distribution_comparison,
    _hourly_anomaly_panel,
    _ks_2samp_stat,
)


class TestComparative:
    def test_ks_detects_difference(self):
        base = pd.Series([10] * 100 + [20] * 100)
        cmp_ = pd.Series([100] * 200)
        d, p = _ks_2samp_stat(base, cmp_)
        assert d > 0.5
        assert p < 0.05

    def test_distribution_comparison_flags_non_base(self):
        detail = pd.DataFrame(
            {
                "ano": [2019] * 6 + [2020] * 6,
                "datetime": pd.date_range("2019-01-01", periods=6, freq="h").tolist()
                + pd.date_range("2020-01-01", periods=6, freq="h").tolist(),
                "volume": [10, 11, 9, 10, 10, 11] + [40, 41, 39, 38, 42, 40],
            }
        )
        out = _distribution_comparison(detail, base_year=2019)
        row_2020 = out[out["ano"] == 2020].iloc[0]
        assert bool(row_2020["distribuicao_diferente_5pct"])

    def test_hourly_anomaly_panel_marks_absence(self):
        base = pd.DataFrame(
            {
                "datetime": pd.date_range("2019-01-01 00:00:00", periods=24, freq="h"),
                "sentido": ["C"] * 24,
                "total_geral": [100] * 24,
            }
        )
        cmp_ = pd.DataFrame(
            {
                "datetime": pd.date_range("2020-01-01 00:00:00", periods=12, freq="h"),
                "sentido": ["C"] * 12,
                "total_geral": [100] * 12,
            }
        )
        out = _hourly_anomaly_panel(
            datasets={2019: base, 2020: cmp_},
            base_year=2019,
            series_col="total_geral",
            sentido="C",
        )
        assert not out.empty
        assert bool(out["ausencia_cmp"].any())

    def test_vmd_weekly_uses_days_with_data(self):
        dt = (
            pd.date_range("2020-01-05 00:00:00", periods=24, freq="h").tolist()
            + pd.date_range("2020-01-06 00:00:00", periods=24, freq="h").tolist()
            + pd.date_range("2020-01-07 00:00:00", periods=24, freq="h").tolist()
        )
        base = pd.DataFrame(
            {
                "datetime": dt,
                "sentido": ["C"] * len(dt),
                "total_geral": [10] * len(dt),
            }
        )
        chart_df = _aggregate_for_chart(base, year=2020, series_col="total_geral", sentido="C", granularity_ui="Semana")
        out = _add_vmd_to_chart_period(
            chart_df=chart_df,
            datasets={2020: base},
            series_col="total_geral",
            sentido="C",
            granularity_ui="Semana",
        )
        row = out.iloc[0]
        assert int(row["period_days"]) == 3
        assert int(row["value"]) == 240

    def test_vmd_monthly_uses_days_with_data(self):
        dt = (
            pd.date_range("2020-01-01 00:00:00", periods=24, freq="h").tolist()
            + pd.date_range("2020-01-15 00:00:00", periods=24, freq="h").tolist()
        )
        base = pd.DataFrame(
            {
                "datetime": dt,
                "sentido": ["C"] * len(dt),
                "total_geral": [5] * len(dt),
            }
        )
        chart_df = _aggregate_for_chart(base, year=2020, series_col="total_geral", sentido="C", granularity_ui="Mês")
        out = _add_vmd_to_chart_period(
            chart_df=chart_df,
            datasets={2020: base},
            series_col="total_geral",
            sentido="C",
            granularity_ui="Mês",
        )
        row = out.iloc[0]
        assert int(row["period_days"]) == 2
        assert int(row["value"]) == 120

    def test_comparison_excel_contains_readme_sheet(self):
        summary = pd.DataFrame([{"ano": 2020, "total": 1000, "vmd": 100}])
        chart_df = pd.DataFrame([{"ano": 2020, "datetime": pd.Timestamp("2020-01-01"), "period_idx": 1, "value": 100}])
        detail_df = pd.DataFrame([{"ano": 2020, "datetime": pd.Timestamp("2020-01-01 00:00:00"), "volume": 100}])
        distribution_df = pd.DataFrame([{"ano": 2020, "ks_d": 0.0, "ks_pvalue_aprox": 1.0, "ecdf_mae": 0.0}])
        anomaly_df = pd.DataFrame([{"ano": 2020, "weekday": "Segunda", "hora": 0, "score_anomalia": 0.0}])

        excel_bytes = _build_comparison_excel(summary, chart_df, detail_df, distribution_df, anomaly_df)
        wb = load_workbook(filename=BytesIO(excel_bytes), read_only=True)
        assert "README" in wb.sheetnames

        ws = wb["README"]
        assert ws["A1"].value == "seção"
        assert ws["B1"].value == "orientação"
