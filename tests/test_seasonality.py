from __future__ import annotations

import unittest

import pandas as pd

from services.seasonality import compute_seasonality_factors


class SeasonalityTests(unittest.TestCase):
    def _base_df(self) -> pd.DataFrame:
        rows = []
        for day in pd.date_range("2024-01-07", "2024-01-13", freq="D"):
            rows.append(
                {
                    "datetime": day + pd.Timedelta(hours=12),
                    "classe_A": 10.0,
                    "classe_B": 20.0,
                    "comerciais_leves": 30.0,
                    "comerciais_medios": 5.0,
                    "comerciais_pesados": 7.0,
                }
            )
        return pd.DataFrame(rows)

    def test_seasonality_ok_for_complete_week(self) -> None:
        df = self._base_df()
        factors, status = compute_seasonality_factors(df, "2024-01-07", "2024-01-13")
        self.assertTrue(status.ok)
        self.assertFalse(factors.empty)
        self.assertIn("Total", set(factors["serie"]))
        self.assertIn("VCL", set(factors["serie"]))
        self.assertTrue((factors["fs"] == 1.0).all())

    def test_seasonality_fails_with_missing_day(self) -> None:
        df = self._base_df()
        df = df[df["datetime"].dt.date != pd.Timestamp("2024-01-10").date()].copy()
        factors, status = compute_seasonality_factors(df, "2024-01-07", "2024-01-13")
        self.assertFalse(status.ok)
        self.assertTrue(factors.empty)
        self.assertIn(pd.Timestamp("2024-01-10"), set(status.missing_days))


if __name__ == "__main__":
    unittest.main()
