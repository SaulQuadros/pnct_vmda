from __future__ import annotations

import pandas as pd

from utils.dates import limit_end_to_max_days


def apply_filters(df: pd.DataFrame, controls: dict) -> pd.DataFrame:
    """Apply direction and time window filters.

    Direction logic:
    - Ambos: keep both senses; aggregation will sum them.
    - C/D: filter to a single sense.
    """
    out = df.copy()

    sentido = str(controls.get("sentido", "Ambos"))
    if sentido in {"C", "D"}:
        out = out[out["sentido"] == sentido]

    start = controls.get("start_datetime")
    end = controls.get("end_datetime")

    if start is not None:
        start_ts = pd.Timestamp(start)
        out = out[out["datetime"] >= start_ts]
    else:
        start_ts = None

    if end is not None:
        end_ts = pd.Timestamp(end)
        max_days = controls.get("max_days_window")
        if start_ts is not None and max_days:
            end_ts = limit_end_to_max_days(start_ts, end_ts, int(max_days))
        out = out[out["datetime"] <= end_ts]

    return out
