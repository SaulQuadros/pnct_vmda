from __future__ import annotations

import unittest

import pandas as pd

from services.aggregation import aggregate_volume


class AggregationTests(unittest.TestCase):
    def _df(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"datetime": pd.Timestamp("2024-01-01 08:00:00"), "sentido": "C", "total_geral": 10},
                {"datetime": pd.Timestamp("2024-01-01 08:00:00"), "sentido": "D", "total_geral": 15},
                {"datetime": pd.Timestamp("2024-01-02 08:00:00"), "sentido": "C", "total_geral": 20},
            ]
        )

    def test_aggregate_day_ambos(self) -> None:
        df = self._df()
        out = aggregate_volume(
            df,
            controls={"granularity": "dia", "value_columns": ["total_geral"], "sentido": "Ambos"},
        )
        self.assertEqual(len(out), 2)
        self.assertEqual(float(out.iloc[0]["total_geral"]), 25.0)
        self.assertEqual(float(out.iloc[1]["total_geral"]), 20.0)

    def test_aggregate_hour_uses_pandas_lowercase_frequency(self) -> None:
        df = self._df()
        out = aggregate_volume(
            df,
            controls={"granularity": "hora", "value_columns": ["total_geral"], "sentido": "Ambos"},
        )
        self.assertEqual(len(out), 25)
        self.assertEqual(float(out.iloc[0]["total_geral"]), 25.0)
        self.assertEqual(float(out.iloc[-1]["total_geral"]), 20.0)

    def test_aggregate_day_todos_with_prefixed_columns(self) -> None:
        df = self._df()
        out = aggregate_volume(
            df,
            controls={"granularity": "dia", "value_columns": ["total_geral"], "sentido": "Todos"},
        )
        self.assertEqual(len(out), 2)
        self.assertIn("Ambos | total_geral", out.columns)
        self.assertIn("C | total_geral", out.columns)
        self.assertIn("D | total_geral", out.columns)
        self.assertEqual(float(out.iloc[0]["Ambos | total_geral"]), 25.0)
        self.assertEqual(float(out.iloc[1]["D | total_geral"]), 0.0)


if __name__ == "__main__":
    unittest.main()
