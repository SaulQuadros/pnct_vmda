from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

# Colunas esperadas no CSV PNCT (após pular metadados)
DATE_COL = "Data"
HOUR_COL = "Hora"
DIRECTION_COL = "Sentido"

# Classes PNCT no arquivo de exemplo
PNCT_CLASS_COLUMNS: Dict[str, str] = {
    "A": "(A) Ônibus/Caminhão de 2 eixos",
    "B": "(B) Ônibus/Caminhão de 3 eixos",
    "C": "(C) Caminhão de 4 eixos",
    "D": "(D) Caminhão de 5 eixos",
    "E": "(E) Caminhão de 6 eixos",
    "F": "(F) Caminhão de 7 eixos",
    "G": "(G) Caminhão de 8 eixos",
    "H": "(H) Caminhão de 9 eixos",
    "I": "(I) Passeio",
    "J": "(J) Motocicleta",
    "L": "(L) Indefinido",
}

COMMERCIAL_CLASSES: List[str] = list("ABCDEFGH")
RECREATIONAL_CLASSES: List[str] = ["I", "J"]
UNCLASSIFIED_CLASSES: List[str] = ["L"]

ALL_CLASS_CODES: List[str] = list(PNCT_CLASS_COLUMNS.keys())
ALL_CLASS_COLUMNS: List[str] = [PNCT_CLASS_COLUMNS[c] for c in ALL_CLASS_CODES]


@dataclass(frozen=True)
class AppDefaults:
    default_year: int = 2022
    max_days_window: int = 7


DEFAULTS = AppDefaults()
