from __future__ import annotations

from io import StringIO
from typing import BinaryIO, TextIO

import pandas as pd


def _read_text(file_obj: BinaryIO | TextIO) -> str:
    data = file_obj.read()
    if isinstance(data, bytes):
        return data.decode("utf-8-sig", errors="replace")
    return data


def load_pnct_csv(file_obj: BinaryIO | TextIO) -> pd.DataFrame:
    """Load a PNCT CSV file.

    The PNCT export in the example has two metadata rows before the header,
    uses ';' as separator, and may include a UTF-8 BOM.
    """
    raw_text = _read_text(file_obj)

    # Find the real header line to be resilient to extra metadata rows.
    lines = raw_text.splitlines()
    header_idx = 0
    for i, line in enumerate(lines[:20]):
        if line.startswith("Data;"):
            header_idx = i
            break

    csv_text = "\n".join(lines[header_idx:])
    buffer = StringIO(csv_text)

    df = pd.read_csv(buffer, sep=";", encoding="utf-8-sig")
    return df


def load_volumetry_excel(file_obj: BinaryIO | TextIO) -> pd.DataFrame:
    """Load an Excel with a Base_Dados sheet (as produced by the volumetry tool).

    Expected columns (case-insensitive):
      - DateTime (optional)
      - Data
      - DiaSemana
      - Hora
      - Vol_C, Vol_D, Vol_Total (at least C and D)

    If the workbook has no 'Base_Dados' sheet, the first sheet is used.
    """
    # streamlit uploader gives a BytesIO-like object
    try:
        xl = pd.ExcelFile(file_obj)
    except Exception as exc:
        raise ValueError(f"Falha ao ler Excel: {exc}") from exc

    sheet = 'Base_Dados' if 'Base_Dados' in xl.sheet_names else xl.sheet_names[0]
    df = xl.parse(sheet)
    return df
