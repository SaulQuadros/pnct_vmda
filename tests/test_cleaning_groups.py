from __future__ import annotations

import unittest

import pandas as pd

from core.config import PNCT_CLASS_COLUMNS
from dataio.cleaning import normalize_pnct_df
from domain.pnct_groups import add_pnct_groups


class CleaningAndGroupsTests(unittest.TestCase):
    def test_normalize_and_grouping(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "Data": "15/01/2024",
                    "Hora": "8",
                    "Sentido": " c ",
                    "(A) qualquer texto": "10",
                    "(B) outro texto": 5,
                    "(I) passeio livre": 2,
                    "(L) indefinido": 1,
                },
                {
                    "Data": "data invalida",
                    "Hora": "9",
                    "Sentido": "D",
                    "(A) qualquer texto": 3,
                    "(B) outro texto": 1,
                    "(I) passeio livre": 0,
                    "(L) indefinido": 0,
                },
            ]
        )

        norm = normalize_pnct_df(df)
        self.assertEqual(len(norm), 1)
        self.assertEqual(norm.iloc[0]["sentido"], "C")
        self.assertIn(PNCT_CLASS_COLUMNS["A"], norm.columns)
        self.assertIn(PNCT_CLASS_COLUMNS["B"], norm.columns)

        grouped = add_pnct_groups(norm)
        row = grouped.iloc[0]
        self.assertEqual(float(row["comerciais_leves"]), 15.0)
        self.assertEqual(float(row["comerciais_total"]), 15.0)
        self.assertEqual(float(row["recreacionais_total"]), 2.0)
        self.assertEqual(float(row["nao_classificado_total"]), 1.0)
        self.assertEqual(float(row["total_geral"]), 18.0)
        self.assertEqual(float(row["classe_A"]), 10.0)


if __name__ == "__main__":
    unittest.main()
