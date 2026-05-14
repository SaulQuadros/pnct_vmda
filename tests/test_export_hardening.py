from __future__ import annotations

import math
import unittest

import pandas as pd

from core.config import PNCT_CLASS_COLUMNS
from services.export import (
    append_total_minus_group_row,
    adjust_commercial_percentages_to_survey_year,
    build_partial_commercial_mean_percentages,
    build_resumo_grupos_all_sazonal,
    build_resumo_grupos_bus_truck_sazonal,
    build_partial_truck_groups_sazonal_report,
    build_linear_projection_0_to_10_years,
    build_pnct_commercial_daily_report,
    build_pnct_daily_report,
)


class ExportHardeningTests(unittest.TestCase):
    def _base_row(self, dt: str) -> dict:
        row = {"datetime": pd.Timestamp(dt)}
        for col in PNCT_CLASS_COLUMNS.values():
            row[col] = 0
        row["comerciais_leves"] = 0
        row["comerciais_medios"] = 0
        row["comerciais_pesados"] = 0
        return row

    def test_daily_report_zero_denominator_sets_percentages_to_zero(self) -> None:
        row = self._base_row("2024-01-15 08:00:00")
        row[PNCT_CLASS_COLUMNS["L"]] = 10
        df = pd.DataFrame([row])

        report = build_pnct_daily_report(df, "2024-01-15", "2024-01-15")
        self.assertFalse(report.empty)

        pct_cols = [c for c in report.columns if c.startswith("pct_")]
        self.assertTrue(pct_cols)
        for col in pct_cols:
            values = pd.to_numeric(report[col], errors="coerce").fillna(0).tolist()
            for value in values:
                self.assertTrue(math.isfinite(float(value)))
                self.assertEqual(float(value), 0.0)

    def test_commercial_report_zero_denominator_sets_percentages_to_zero(self) -> None:
        df = pd.DataFrame([self._base_row("2024-01-16 09:00:00")])

        report = build_pnct_commercial_daily_report(df, "2024-01-16", "2024-01-16")
        self.assertFalse(report.empty)

        pct_cols = [c for c in report.columns if c.startswith("pct_")]
        self.assertTrue(pct_cols)
        for col in pct_cols:
            values = pd.to_numeric(report[col], errors="coerce").fillna(0).tolist()
            for value in values:
                self.assertTrue(math.isfinite(float(value)))
                self.assertEqual(float(value), 0.0)

    def test_partial_commercial_mean_percentages_uses_survey_hour_window(self) -> None:
        rows = []
        # Day 1: within survey window A dominates; outside it B dominates.
        for hour in [8, 9]:
            rows.append(
                {
                    "datetime": pd.Timestamp(f"2024-01-15 {hour:02d}:00:00"),
                    PNCT_CLASS_COLUMNS["A"]: 90,
                    PNCT_CLASS_COLUMNS["B"]: 10,
                }
            )
        for hour in [20, 21]:
            rows.append(
                {
                    "datetime": pd.Timestamp(f"2024-01-15 {hour:02d}:00:00"),
                    PNCT_CLASS_COLUMNS["A"]: 10,
                    PNCT_CLASS_COLUMNS["B"]: 90,
                }
            )
        # Day 2: same pattern.
        for hour in [8, 9]:
            rows.append(
                {
                    "datetime": pd.Timestamp(f"2024-01-16 {hour:02d}:00:00"),
                    PNCT_CLASS_COLUMNS["A"]: 80,
                    PNCT_CLASS_COLUMNS["B"]: 20,
                }
            )
        for hour in [20, 21]:
            rows.append(
                {
                    "datetime": pd.Timestamp(f"2024-01-16 {hour:02d}:00:00"),
                    PNCT_CLASS_COLUMNS["A"]: 20,
                    PNCT_CLASS_COLUMNS["B"]: 80,
                }
            )
        df = pd.DataFrame(rows).fillna(0)

        mean_pcts = build_partial_commercial_mean_percentages(
            df,
            start_date="2024-01-15",
            end_date="2024-01-16",
            hour_start=8,
            hour_end=10,
        )

        self.assertAlmostEqual(float(mean_pcts["pct_A"]), 85.0, places=8)
        self.assertAlmostEqual(float(mean_pcts["pct_B"]), 15.0, places=8)

    def test_adjust_commercial_percentages_to_survey_year_uses_group_growth_rates(self) -> None:
        mean_pcts = pd.Series(
            {
                "pct_A": 20.0,
                "pct_B": 20.0,
                "pct_C": 20.0,
                "pct_D": 10.0,
                "pct_E": 10.0,
                "pct_F": 10.0,
                "pct_G": 5.0,
                "pct_H": 5.0,
            },
            dtype="float64",
        )

        out = adjust_commercial_percentages_to_survey_year(
            mean_pcts,
            pnct_year=2022,
            survey_year=2025,
            growth_rates_pct={"VCL": 10.0, "VCM": 0.0, "VCP": -10.0},
        )

        # VCL grows by factor 1.3, VCM stays at 1.0, VCP shrinks to 0.7
        self.assertAlmostEqual(float(out["pct_A"]), 25.2427184466, places=8)
        self.assertAlmostEqual(float(out["pct_B"]), 25.2427184466, places=8)
        self.assertAlmostEqual(float(out["pct_C"]), 19.4174757282, places=8)
        self.assertAlmostEqual(float(out["pct_D"]), 9.7087378641, places=8)
        self.assertAlmostEqual(float(out["pct_E"]), 6.7961165049, places=8)
        self.assertAlmostEqual(float(out["pct_H"]), 3.3980582524, places=8)
        self.assertAlmostEqual(float(out.sum()), 100.0, places=8)

    def test_linear_projection_0_to_10_years(self) -> None:
        resumo = pd.DataFrame(
            [
                {"grupo": "Ônibus", "percentual_veic_comerc_VMDa": 10.0, "VMDa": 100.0, "percentual_VMDa": 5.0},
                {"grupo": "VCL", "percentual_veic_comerc_VMDa": 30.0, "VMDa": 300.0, "percentual_VMDa": 15.0},
                {"grupo": "VCM", "percentual_veic_comerc_VMDa": 25.0, "VMDa": 250.0, "percentual_VMDa": 12.5},
                {"grupo": "VCP", "percentual_veic_comerc_VMDa": 35.0, "VMDa": 350.0, "percentual_VMDa": 17.5},
                {"grupo": "Total", "percentual_veic_comerc_VMDa": 100.0, "VMDa": 1000.0, "percentual_VMDa": 50.0},
            ]
        )
        growth = {"Ônibus": 0.0, "VCL": 2.0, "VCM": -1.0, "VCP": 10.0}

        out = build_linear_projection_0_to_10_years(
            resumo,
            growth,
            survey_year=2024,
            opening_year=2026,
        )
        self.assertFalse(out.empty)
        self.assertEqual(out.iloc[-1]["grupo"], "Total")
        self.assertIn("VMDa (Pesq. 2024)", out.columns)
        self.assertIn("VMDa (Abertura 2026)", out.columns)
        self.assertIn("Vt_Ano_2026", out.columns)
        self.assertIn("Vt_Ano_2035", out.columns)
        self.assertNotIn("Vt_Ano_2036", out.columns)
        self.assertNotIn("Vt_10_anos", out.columns)

        bus = out[out["grupo"] == "Ônibus"].iloc[0]
        self.assertEqual(float(bus["VMDa (Pesq. 2024)"]), 100.0)
        self.assertEqual(float(bus["VMDa (Abertura 2026)"]), 100.0)
        self.assertEqual(float(bus["Vt_Ano_2026"]), 36500.0)
        self.assertEqual(float(bus["Vt_Ano_2035"]), 365000.0)

        vcl = out[out["grupo"] == "VCL"].iloc[0]
        self.assertEqual(float(vcl["VMDa (Pesq. 2024)"]), 300.0)
        self.assertEqual(float(vcl["VMDa (Abertura 2026)"]), 312.0)
        self.assertEqual(float(vcl["Vt_Ano_2026"]), 113880.0)
        self.assertAlmostEqual(float(vcl["Vt_Ano_2035"]), 1241292.0, places=8)

    def test_linear_projection_supports_total_with_auto_and_moto(self) -> None:
        resumo = pd.DataFrame(
            [
                {"grupo": "Ônibus", "VMDa": 120.0},
                {"grupo": "VCL", "VMDa": 200.0},
                {"grupo": "VCM", "VMDa": 180.0},
                {"grupo": "VCP", "VMDa": 160.0},
                {"grupo": "Automóvel", "VMDa": 900.0},
                {"grupo": "Moto", "VMDa": 140.0},
                {"grupo": "Total", "VMDa": 1700.0},
            ]
        )
        growth = {"Ônibus": 1.0, "VCL": 1.0, "VCM": 1.0, "VCP": 1.0, "Automóvel": 2.0, "Moto": 3.0}
        out = build_linear_projection_0_to_10_years(
            resumo,
            growth,
            survey_year=2025,
            opening_year=2025,
        )
        self.assertIn("Automóvel", set(out["grupo"]))
        self.assertIn("Moto", set(out["grupo"]))
        self.assertIn("Vt_Ano_2025", out.columns)
        self.assertIn("Vt_Ano_2034", out.columns)
        self.assertEqual(out.iloc[-1]["grupo"], "Total")

    def test_append_total_minus_group_row_for_projection_total(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "grupo": "Ônibus",
                    "percentual_veic_comerc_VMDa": 10.0,
                    "VMDa (Pesq. 2025)": 120.0,
                    "VMDa (Abertura 2025)": 120.0,
                    "percentual_VMDa": 7.0,
                    "Vt_Ano_2025": 43800.0,
                    "Vt_Ano_2026": 87600.0,
                    "taxa_crescimento_pct_a.a.": 1.0,
                },
                {
                    "grupo": "Moto",
                    "percentual_veic_comerc_VMDa": pd.NA,
                    "VMDa (Pesq. 2025)": 140.0,
                    "VMDa (Abertura 2025)": 140.0,
                    "percentual_VMDa": 8.0,
                    "Vt_Ano_2025": 51100.0,
                    "Vt_Ano_2026": 102200.0,
                    "taxa_crescimento_pct_a.a.": 3.0,
                },
                {
                    "grupo": "Total",
                    "percentual_veic_comerc_VMDa": 100.0,
                    "VMDa (Pesq. 2025)": 1700.0,
                    "VMDa (Abertura 2025)": 1700.0,
                    "percentual_VMDa": 100.0,
                    "Vt_Ano_2025": 620500.0,
                    "Vt_Ano_2026": 1241000.0,
                    "taxa_crescimento_pct_a.a.": pd.NA,
                },
            ]
        )

        out = append_total_minus_group_row(df, group_to_subtract="Moto", label="Total - Moto")

        self.assertEqual(list(out["grupo"]), ["Ônibus", "Moto", "Total", "Total - Moto"])
        row = out[out["grupo"] == "Total - Moto"].iloc[0]
        self.assertEqual(float(row["VMDa (Pesq. 2025)"]), 1560.0)
        self.assertEqual(float(row["VMDa (Abertura 2025)"]), 1560.0)
        self.assertEqual(float(row["Vt_Ano_2025"]), 569400.0)
        self.assertEqual(float(row["Vt_Ano_2026"]), 1138800.0)
        self.assertEqual(float(row["percentual_VMDa"]), 92.0)
        self.assertTrue(pd.isna(row["percentual_veic_comerc_VMDa"]))
        self.assertTrue(pd.isna(row["taxa_crescimento_pct_a.a."]))

    def test_partial_truck_groups_sazonal_keeps_same_layout_as_all_groups(self) -> None:
        resumo_all = pd.DataFrame(
            [
                {
                    "grupo": "VCL",
                    "percentual_veic_comerc": 30.0,
                    "vmd": 300.0,
                    "percentual": 20.0,
                    "fd": 1.10,
                    "VMD": 330.0,
                    "fs": 1.01,
                    "fm": 1.02,
                    "fa": 1.03,
                    "VMDs": 333.3,
                    "VMDm": 339.966,
                    "VMDa": 350.16498,
                    "percentual_veic_comerc_VMDa": 31.0,
                    "percentual_VMDa": 19.0,
                },
                {
                    "grupo": "VCM",
                    "percentual_veic_comerc": 25.0,
                    "vmd": 250.0,
                    "percentual": 16.0,
                    "fd": 1.20,
                    "VMD": 300.0,
                    "fs": 1.00,
                    "fm": 1.01,
                    "fa": 1.02,
                    "VMDs": 300.0,
                    "VMDm": 303.0,
                    "VMDa": 309.06,
                    "percentual_veic_comerc_VMDa": 27.0,
                    "percentual_VMDa": 17.0,
                },
                {
                    "grupo": "VCP",
                    "percentual_veic_comerc": 45.0,
                    "vmd": 450.0,
                    "percentual": 29.0,
                    "fd": 1.30,
                    "VMD": 585.0,
                    "fs": 0.99,
                    "fm": 1.02,
                    "fa": 1.04,
                    "VMDs": 579.15,
                    "VMDm": 590.733,
                    "VMDa": 614.36232,
                    "percentual_veic_comerc_VMDa": 42.0,
                    "percentual_VMDa": 34.0,
                },
                {
                    "grupo": "Automóvel",
                    "percentual_veic_comerc": pd.NA,
                    "vmd": 400.0,
                    "percentual": 26.0,
                    "fd": 1.05,
                    "VMD": 420.0,
                    "fs": 1.00,
                    "fm": 1.00,
                    "fa": 1.00,
                    "VMDs": 420.0,
                    "VMDm": 420.0,
                    "VMDa": 420.0,
                    "percentual_veic_comerc_VMDa": pd.NA,
                    "percentual_VMDa": 23.0,
                },
                {
                    "grupo": "Moto",
                    "percentual_veic_comerc": pd.NA,
                    "vmd": 150.0,
                    "percentual": 9.0,
                    "fd": 1.00,
                    "VMD": 150.0,
                    "fs": 1.00,
                    "fm": 1.00,
                    "fa": 1.00,
                    "VMDs": 150.0,
                    "VMDm": 150.0,
                    "VMDa": 150.0,
                    "percentual_veic_comerc_VMDa": pd.NA,
                    "percentual_VMDa": 7.0,
                },
            ]
        )

        partial = build_partial_truck_groups_sazonal_report(resumo_all)

        self.assertEqual(
            list(partial.columns),
            [
                "grupo",
                "percentual_veic_comerc",
                "VMD",
                "percentual",
                "fs",
                "fm",
                "fa",
                "VMDs",
                "VMDm",
                "VMDa",
                "percentual_veic_comerc_VMDa",
                "percentual_VMDa",
            ],
        )
        self.assertEqual(partial.iloc[0]["grupo"], "VCL")
        self.assertEqual(float(partial.iloc[0]["VMDa"]), float(resumo_all.iloc[0]["VMDa"]))
        self.assertEqual(partial.columns[9], "VMDa")
        self.assertEqual(set(partial["grupo"]), {"VCL", "VCM", "VCP", "Total"})

        total = partial[partial["grupo"] == "Total"].iloc[0]
        self.assertAlmostEqual(float(total["VMD"]), 1000.0, places=8)
        self.assertAlmostEqual(float(total["VMDa"]), 1273.5873, places=6)
        self.assertAlmostEqual(float(total["percentual_veic_comerc"]), 100.0, places=8)
        self.assertAlmostEqual(float(total["percentual_veic_comerc_VMDa"]), 100.0, places=8)

    def test_bus_truck_and_all_summaries_are_compatible_with_group_sheets(self) -> None:
        grupos_sazonal = pd.DataFrame(
            [
                {"grupo": "VCL", "VMDa": 350.16498},
                {"grupo": "VCM", "VMDa": 309.06},
                {"grupo": "VCP", "VMDa": 614.36232},
                {"grupo": "Automóvel", "VMDa": 420.0},
                {"grupo": "Moto", "VMDa": 150.0},
                {"grupo": "Total", "VMDa": 1843.5873},
            ]
        )
        grupos_truck = build_partial_truck_groups_sazonal_report(
            pd.DataFrame(
                [
                    {
                        "grupo": "VCL",
                        "percentual_veic_comerc": 30.0,
                        "vmd": 300.0,
                        "percentual": 20.0,
                        "fd": 1.10,
                        "VMD": 330.0,
                        "fs": 1.01,
                        "fm": 1.02,
                        "fa": 1.03,
                        "VMDs": 333.3,
                        "VMDm": 339.966,
                        "VMDa": 350.16498,
                        "percentual_veic_comerc_VMDa": 31.0,
                        "percentual_VMDa": 19.0,
                    },
                    {
                        "grupo": "VCM",
                        "percentual_veic_comerc": 25.0,
                        "vmd": 250.0,
                        "percentual": 16.0,
                        "fd": 1.20,
                        "VMD": 300.0,
                        "fs": 1.00,
                        "fm": 1.01,
                        "fa": 1.02,
                        "VMDs": 300.0,
                        "VMDm": 303.0,
                        "VMDa": 309.06,
                        "percentual_veic_comerc_VMDa": 27.0,
                        "percentual_VMDa": 17.0,
                    },
                    {
                        "grupo": "VCP",
                        "percentual_veic_comerc": 45.0,
                        "vmd": 450.0,
                        "percentual": 29.0,
                        "fd": 1.30,
                        "VMD": 585.0,
                        "fs": 0.99,
                        "fm": 1.02,
                        "fa": 1.04,
                        "VMDs": 579.15,
                        "VMDm": 590.733,
                        "VMDa": 614.36232,
                        "percentual_veic_comerc_VMDa": 42.0,
                        "percentual_VMDa": 34.0,
                    },
                    {
                        "grupo": "Automóvel",
                        "percentual_veic_comerc": pd.NA,
                        "vmd": 400.0,
                        "percentual": 26.0,
                        "fd": 1.05,
                        "VMD": 420.0,
                        "fs": 1.00,
                        "fm": 1.00,
                        "fa": 1.00,
                        "VMDs": 420.0,
                        "VMDm": 420.0,
                        "VMDa": 420.0,
                        "percentual_veic_comerc_VMDa": pd.NA,
                        "percentual_VMDa": 23.0,
                    },
                    {
                        "grupo": "Moto",
                        "percentual_veic_comerc": pd.NA,
                        "vmd": 150.0,
                        "percentual": 9.0,
                        "fd": 1.00,
                        "VMD": 150.0,
                        "fs": 1.00,
                        "fm": 1.00,
                        "fa": 1.00,
                        "VMDs": 150.0,
                        "VMDm": 150.0,
                        "VMDa": 150.0,
                        "percentual_veic_comerc_VMDa": pd.NA,
                        "percentual_VMDa": 7.0,
                    },
                ]
            )
        )

        bus_vmda = 80.0
        resumo_bus_truck = build_resumo_grupos_bus_truck_sazonal(
            bus_vmda=bus_vmda,
            vcl_vmda_resumo=350.16498,
            vcm_vmda_resumo=309.06,
            vcp_vmda_resumo=614.36232,
            total_vmda_dist=1843.5873,
        )
        resumo_all = build_resumo_grupos_all_sazonal(
            bus_vmda=bus_vmda,
            vcl_vmda_resumo=350.16498,
            vcm_vmda_resumo=309.06,
            vcp_vmda_resumo=614.36232,
            auto_vmda=420.0,
            moto_vmda=150.0,
        )

        resumo_bt_vcl = float(resumo_bus_truck[resumo_bus_truck["grupo"] == "VCL"]["VMDa"].iloc[0])
        resumo_bt_bus = float(resumo_bus_truck[resumo_bus_truck["grupo"] == "Ônibus"]["VMDa"].iloc[0])
        self.assertAlmostEqual(
            resumo_bt_bus + resumo_bt_vcl,
            float(grupos_truck[grupos_truck["grupo"] == "VCL"]["VMDa"].iloc[0]),
            places=8,
        )
        self.assertAlmostEqual(
            float(resumo_bus_truck[resumo_bus_truck["grupo"] == "VCM"]["VMDa"].iloc[0]),
            float(grupos_truck[grupos_truck["grupo"] == "VCM"]["VMDa"].iloc[0]),
            places=8,
        )
        self.assertAlmostEqual(
            float(resumo_bus_truck[resumo_bus_truck["grupo"] == "VCP"]["VMDa"].iloc[0]),
            float(grupos_truck[grupos_truck["grupo"] == "VCP"]["VMDa"].iloc[0]),
            places=8,
        )
        self.assertAlmostEqual(
            float(resumo_bus_truck[resumo_bus_truck["grupo"] == "Total"]["VMDa"].iloc[0]),
            float(grupos_truck[grupos_truck["grupo"] == "Total"]["VMDa"].iloc[0]),
            places=8,
        )

        resumo_all_vcl = float(resumo_all[resumo_all["grupo"] == "VCL"]["VMDa"].iloc[0])
        resumo_all_bus = float(resumo_all[resumo_all["grupo"] == "Ônibus"]["VMDa"].iloc[0])
        self.assertAlmostEqual(
            resumo_all_bus + resumo_all_vcl,
            float(grupos_sazonal[grupos_sazonal["grupo"] == "VCL"]["VMDa"].iloc[0]),
            places=8,
        )
        for grupo in ["VCM", "VCP", "Automóvel", "Moto", "Total"]:
            self.assertAlmostEqual(
                float(resumo_all[resumo_all["grupo"] == grupo]["VMDa"].iloc[0]),
                float(grupos_sazonal[grupos_sazonal["grupo"] == grupo]["VMDa"].iloc[0]),
                places=8,
            )


if __name__ == "__main__":
    unittest.main()
