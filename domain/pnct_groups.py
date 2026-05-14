from __future__ import annotations

import pandas as pd

from core.config import (
    ALL_CLASS_CODES,
    COMMERCIAL_CLASSES,
    PNCT_CLASS_COLUMNS,
    RECREATIONAL_CLASSES,
    UNCLASSIFIED_CLASSES,
)

# Agrupamentos comerciais conforme solicitado:
# VCL: A, B | VCM: C, D | VCP: E, F, G, H
COMMERCIAL_LIGHT = ["A", "B"]
COMMERCIAL_MEDIUM = ["C", "D"]
COMMERCIAL_HEAVY = ["E", "F", "G", "H"]

SERIES_LABELS: dict[str, str] = {
    "total_geral": "Total geral (A–L)",
    "comerciais_total": "Comerciais total (A–H)",
    "comerciais_leves": "VCL — Comerciais leves (A–B)",
    "comerciais_medios": "VCM — Comerciais médios (C–D)",
    "comerciais_pesados": "VCP — Comerciais pesados (E–H)",
    "recreacionais_total": "Recreacionais (I + J)",
    "nao_classificado_total": "Não classificado (L)",
}

CLASS_CODE_LABELS: dict[str, str] = {
    "A": "Classe A (2 eixos)",
    "B": "Classe B (3 eixos)",
    "C": "Classe C (4 eixos)",
    "D": "Classe D (5 eixos)",
    "E": "Classe E (6 eixos)",
    "F": "Classe F (7 eixos)",
    "G": "Classe G (8 eixos)",
    "H": "Classe H (9 eixos)",
    "I": "Classe I (carro/passeio)",
    "J": "Classe J (motocicleta)",
    "L": "Classe L (indefinido)",
}


def _existing_class_columns(df: pd.DataFrame, codes: list[str]) -> list[str]:
    cols: list[str] = []
    for code in codes:
        col = PNCT_CLASS_COLUMNS.get(code)
        if col and col in df.columns:
            cols.append(col)
    return cols


def _sum_codes(df: pd.DataFrame, codes: list[str]) -> pd.Series:
    cols = _existing_class_columns(df, codes)
    if not cols:
        return pd.Series(0, index=df.index, dtype="float64")
    return df[cols].sum(axis=1)


def add_pnct_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add PNCT aggregated groups as explicit numeric columns."""
    out = df.copy()

    # Totais por macrogrupo
    out["comerciais_total"] = _sum_codes(out, COMMERCIAL_CLASSES)
    out["recreacionais_total"] = _sum_codes(out, RECREATIONAL_CLASSES)
    out["nao_classificado_total"] = _sum_codes(out, UNCLASSIFIED_CLASSES)

    # Subgrupos comerciais (conforme VCL/VCM/VCP)
    out["comerciais_leves"] = _sum_codes(out, COMMERCIAL_LIGHT)
    out["comerciais_medios"] = _sum_codes(out, COMMERCIAL_MEDIUM)
    out["comerciais_pesados"] = _sum_codes(out, COMMERCIAL_HEAVY)

    # Total geral PNCT (A-L)
    out["total_geral"] = _sum_codes(out, ALL_CLASS_CODES)

    # Também expõe classes por código (A..L) para facilitar escolhas na UI
    for code in ALL_CLASS_CODES:
        col = PNCT_CLASS_COLUMNS.get(code)
        if col in out.columns:
            out[f"classe_{code}"] = out[col]

    return out


def available_series_columns(df: pd.DataFrame) -> list[str]:
    """Return series columns that are safe to aggregate and plot."""
    preferred = [
        "total_geral",
        "comerciais_total",
        "comerciais_leves",
        "comerciais_medios",
        "comerciais_pesados",
        "recreacionais_total",
        "nao_classificado_total",
    ]

    class_codes = [f"classe_{c}" for c in ALL_CLASS_CODES if f"classe_{c}" in df.columns]

    cols: list[str] = []
    for name in preferred + class_codes:
        if name in df.columns:
            cols.append(name)
    return cols


def series_label(series_key: str) -> str:
    if series_key.startswith("classe_"):
        code = series_key.replace("classe_", "")
        return CLASS_CODE_LABELS.get(code, series_key)
    return SERIES_LABELS.get(series_key, series_key)


def series_label_map(series_keys: list[str]) -> dict[str, str]:
    return {key: series_label(key) for key in series_keys}
