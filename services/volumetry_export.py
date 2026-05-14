from __future__ import annotations

from io import BytesIO

import pandas as pd

from services.volumetry_stats import WEEKDAY_ORDER_PT, describe_hourly, split_stats_by_weekday


def build_volumetry_diagnostic_excel(base_df: pd.DataFrame) -> bytes:
    """Build an Excel report with Base_Dados + one sheet per weekday.

    This is meant to mirror the manual workflow:
      - Base_Dados: (DateTime, Data, DiaSemana, Hora, Vol_C, Vol_D, Vol_Total)
      - Segunda..Domingo: stats per hour for C/D/Total
    """
    stats_long = describe_hourly(base_df)
    by_day = split_stats_by_weekday(stats_long)

    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        # A minimal summary sheet
        resumo = pd.DataFrame(
            {
                "Análise estatística da volumetria horária": ["Gerada pelo PNCT"],
                "Observações": ["As probabilidades são calculadas via método selecionado na UI."],
            }
        )
        resumo.to_excel(writer, index=False, sheet_name="Resumo")

        base_df.to_excel(writer, index=False, sheet_name="Base_Dados")

        for day in WEEKDAY_ORDER_PT:
            ddf = by_day.get(day)
            if ddf is None:
                continue
            ddf.to_excel(writer, index=False, sheet_name=day)

    return out.getvalue()
