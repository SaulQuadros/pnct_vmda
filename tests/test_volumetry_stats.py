from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from services.volumetry_stats import build_base_from_pnct, probability_in_band


class VolumetryStatsTests(unittest.TestCase):
    def test_build_base_from_pnct_handles_missing_direction(self) -> None:
        df = pd.DataFrame(
            [
                {"datetime": pd.Timestamp("2024-01-15 08:00:00"), "sentido": "C", "total_geral": 12},
                {"datetime": pd.Timestamp("2024-01-15 09:00:00"), "sentido": "C", "total_geral": 20},
            ]
        )
        base = build_base_from_pnct(df, "total_geral")
        self.assertEqual(len(base), 2)
        self.assertTrue(base["Vol_D"].isna().all())
        self.assertTrue(base["Vol_Total"].isna().all())

    def test_probability_empirical_expected_values(self) -> None:
        res = probability_in_band(
            values=pd.Series([90, 100, 110, 130]),
            target=100,
            tol_pct=10,
            method="empirical",
            ci_method="wilson",
        )
        self.assertEqual(res.n, 4)
        self.assertEqual(res.k, 3)
        self.assertAlmostEqual(res.p, 0.75, places=8)
        self.assertAlmostEqual(res.percentile, 0.5, places=8)
        self.assertIsNotNone(res.ci_low)
        self.assertIsNotNone(res.ci_high)
        self.assertTrue(0.0 <= float(res.ci_low) <= float(res.ci_high) <= 1.0)

    def test_probability_kde_auto_uses_bootstrap(self) -> None:
        res = probability_in_band(
            values=np.array([80, 90, 100, 110, 120, 130, 140], dtype=float),
            target=110,
            tol_pct=10,
            method="kde",
            ci_method="auto",
            n_boot=200,
            random_state=7,
        )
        self.assertEqual(res.ci_method, "bootstrap")
        self.assertTrue(math.isfinite(res.p))
        self.assertTrue(0.0 <= res.p <= 1.0)
        self.assertIsNotNone(res.ci_low)
        self.assertIsNotNone(res.ci_high)

    def test_probability_empty_input(self) -> None:
        res = probability_in_band(
            values=pd.Series([], dtype=float),
            target=100,
            tol_pct=10,
            method="empirical",
        )
        self.assertEqual(res.n, 0)
        self.assertTrue(math.isnan(res.p))
        self.assertIsNone(res.ci_low)
        self.assertIsNone(res.ci_high)


if __name__ == "__main__":
    unittest.main()
