from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

WEEKDAY_ORDER_PT = [
    "Segunda",
    "Terça",
    "Quarta",
    "Quinta",
    "Sexta",
    "Sábado",
    "Domingo",
]

ProbMethod = Literal["empirical", "ecdf", "kde"]
CiMethod = Literal["auto", "wilson", "bootstrap"]


# -----------------------------------------------------------------------------
# Base table builders
# -----------------------------------------------------------------------------

def build_base_from_pnct(df: pd.DataFrame, series_col: str) -> pd.DataFrame:
    """Build Base_Dados-like table from PNCT normalized dataframe.

    Requires columns:
      - datetime (pd.Timestamp)
      - sentido (C/D)
      - series_col (numeric)

    Output columns:
      - DateTime, Data, DiaSemana, Hora, Vol_C, Vol_D, Vol_Total
    """
    if "datetime" not in df.columns or "sentido" not in df.columns:
        raise ValueError("DataFrame PNCT deve conter colunas 'datetime' e 'sentido'.")
    if series_col not in df.columns:
        raise ValueError(f"Coluna de série '{series_col}' não encontrada no DataFrame.")

    tmp = df[["datetime", "sentido", series_col]].copy()
    tmp["sentido"] = tmp["sentido"].astype(str).str.upper().str.strip()
    tmp[series_col] = pd.to_numeric(tmp[series_col], errors="coerce")

    # Aggregate in case the input has multiple rows per hour/direction
    g = tmp.groupby(["datetime", "sentido"], as_index=False)[series_col].sum()
    p = g.pivot(index="datetime", columns="sentido", values=series_col)

    # Ensure both directions exist as columns (keep NaN if missing)
    for s in ["C", "D"]:
        if s not in p.columns:
            p[s] = np.nan

    base = pd.DataFrame({
        "DateTime": p.index,
        "Vol_C": p["C"].astype("float64"),
        "Vol_D": p["D"].astype("float64"),
    }).reset_index(drop=True)

    base["Data"] = pd.to_datetime(base["DateTime"]).dt.date
    base["Hora"] = pd.to_datetime(base["DateTime"]).dt.hour

    # Weekday name in Portuguese
    dow = pd.to_datetime(base["DateTime"]).dt.dayofweek
    mapping = {
        0: "Segunda",
        1: "Terça",
        2: "Quarta",
        3: "Quinta",
        4: "Sexta",
        5: "Sábado",
        6: "Domingo",
    }
    base["DiaSemana"] = dow.map(mapping)

    # Total only when both directions are present
    base["Vol_Total"] = np.where(
        base["Vol_C"].notna() & base["Vol_D"].notna(),
        base["Vol_C"] + base["Vol_D"],
        np.nan,
    )

    # Order columns
    base = base[["DateTime", "Data", "DiaSemana", "Hora", "Vol_C", "Vol_D", "Vol_Total"]].copy()

    return base


def normalize_base_columns(base: pd.DataFrame) -> pd.DataFrame:
    """Accepts a Base_Dados-like dataframe and normalizes/validates columns."""
    required = {"DiaSemana", "Hora"}
    if not required.issubset(set(base.columns)):
        raise ValueError("Base deve conter pelo menos as colunas 'DiaSemana' e 'Hora'.")

    out = base.copy()

    # Normalize weekday labels
    out["DiaSemana"] = out["DiaSemana"].astype(str).str.strip()

    # Normalize hour
    out["Hora"] = pd.to_numeric(out["Hora"], errors="coerce").astype("Int64")

    # Detect volume column names
    col_map = {}
    for col in out.columns:
        c = str(col).strip()
        if c.lower() in {"vol_c", "volume_c", "c", "sentido_c"}:
            col_map[col] = "Vol_C"
        if c.lower() in {"vol_d", "volume_d", "d", "sentido_d"}:
            col_map[col] = "Vol_D"
        if c.lower() in {"vol_total", "volume_total", "total", "c+d", "c_d"}:
            col_map[col] = "Vol_Total"
        if c.lower() in {"datetime", "dateTime".lower(), "datahora", "date_time"}:
            col_map[col] = "DateTime"
        if c.lower() in {"data", "date"}:
            col_map[col] = "Data"

    if col_map:
        out = out.rename(columns=col_map)

    for vcol in ["Vol_C", "Vol_D", "Vol_Total"]:
        if vcol in out.columns:
            out[vcol] = pd.to_numeric(out[vcol], errors="coerce")

    # If total not present, compute when possible
    if "Vol_Total" not in out.columns and "Vol_C" in out.columns and "Vol_D" in out.columns:
        out["Vol_Total"] = np.where(
            out["Vol_C"].notna() & out["Vol_D"].notna(),
            out["Vol_C"] + out["Vol_D"],
            np.nan,
        )

    # If DateTime missing but Data+Hora present, build it
    if "DateTime" not in out.columns and "Data" in out.columns and "Hora" in out.columns:
        data_dt = pd.to_datetime(out["Data"], errors="coerce")
        out["DateTime"] = data_dt + pd.to_timedelta(out["Hora"].fillna(0).astype(int), unit="h")

    return out


# -----------------------------------------------------------------------------
# Descriptive statistics
# -----------------------------------------------------------------------------


def _shape_label(skew: float | None) -> str:
    if skew is None or pd.isna(skew):
        return "(N insuficiente)"
    if abs(skew) < 0.5:
        return "Aprox. simétrica"
    if skew >= 0.5:
        return "Assimétrica à direita"
    return "Assimétrica à esquerda"


def describe_hourly(base: pd.DataFrame) -> pd.DataFrame:
    """Compute per (DiaSemana, Hora, Tipo) statistics for Vol_C, Vol_D, Vol_Total."""
    base = normalize_base_columns(base)
    needed = ["DiaSemana", "Hora", "Vol_C", "Vol_D", "Vol_Total"]
    missing = [c for c in needed if c not in base.columns]
    if missing:
        raise ValueError(f"Base sem colunas necessárias: {missing}")

    rows: list[dict] = []
    for day in WEEKDAY_ORDER_PT:
        day_df = base[base["DiaSemana"] == day]
        for hour in range(24):
            hdf = day_df[day_df["Hora"] == hour]
            for tipo, col in [("C", "Vol_C"), ("D", "Vol_D"), ("Total", "Vol_Total")]:
                s = pd.to_numeric(hdf[col], errors="coerce").dropna()
                n = int(s.shape[0])
                if n == 0:
                    rows.append(
                        {
                            "DiaSemana": day,
                            "Hora": hour,
                            "Tipo": tipo,
                            "N": 0,
                            "Média": np.nan,
                            "Mediana": np.nan,
                            "DesvPad": np.nan,
                            "CV": np.nan,
                            "P10": np.nan,
                            "P90": np.nan,
                            "Min": np.nan,
                            "Max": np.nan,
                            "Skew": np.nan,
                            "Forma": "(sem dados)",
                        }
                    )
                    continue

                mean = float(s.mean())
                median = float(s.median())
                std = float(s.std(ddof=1)) if n > 1 else 0.0
                cv = float(std / mean) if mean else np.nan
                p10 = float(s.quantile(0.10))
                p90 = float(s.quantile(0.90))
                smin = float(s.min())
                smax = float(s.max())
                skew = float(s.skew()) if n > 2 else np.nan

                rows.append(
                    {
                        "DiaSemana": day,
                        "Hora": hour,
                        "Tipo": tipo,
                        "N": n,
                        "Média": mean,
                        "Mediana": median,
                        "DesvPad": std,
                        "CV": cv,
                        "P10": p10,
                        "P90": p90,
                        "Min": smin,
                        "Max": smax,
                        "Skew": skew,
                        "Forma": _shape_label(skew),
                    }
                )

    out = pd.DataFrame(rows)
    return out


def split_stats_by_weekday(stats_long: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return one dataframe per weekday, ready to export/show."""
    out: dict[str, pd.DataFrame] = {}
    for day in WEEKDAY_ORDER_PT:
        ddf = stats_long[stats_long["DiaSemana"] == day].copy()
        # Sort by hour then type order C, D, Total
        type_order = pd.Categorical(ddf["Tipo"], categories=["C", "D", "Total"], ordered=True)
        ddf["Tipo"] = type_order
        ddf = ddf.sort_values(["Hora", "Tipo"], ascending=True)
        # Formatting-friendly: keep numeric columns; UI will format.
        out[day] = ddf.reset_index(drop=True)
    return out


# -----------------------------------------------------------------------------
# Probability queries with CI
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class ProbResult:
    method: str
    ci_method: str
    n: int
    k: int
    band_low: float
    band_high: float
    p: float
    ci_low: float | None
    ci_high: float | None
    percentile: float


def _wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (np.nan, np.nan)
    z = 1.959963984540054  # approx for 95% (alpha=0.05)
    if alpha != 0.05:
        # Fallback: approximate z via normal quantile using numpy (erfcinv) not available; keep 95%
        z = 1.959963984540054

    phat = k / n
    denom = 1 + (z**2) / n
    center = (phat + (z**2) / (2 * n)) / denom
    radius = (z / denom) * np.sqrt((phat * (1 - phat) / n) + (z**2) / (4 * n**2))
    return (max(0.0, center - radius), min(1.0, center + radius))


def _ecdf_cdf(values: np.ndarray, x: float) -> float:
    """Right-continuous empirical CDF: P(X <= x)."""
    if values.size == 0:
        return float("nan")
    v = np.sort(values)
    return float(np.searchsorted(v, x, side="right") / v.size)


def _ecdf_cdf_linear(values: np.ndarray, x: float) -> float:
    """Linearly-interpolated ECDF (smooth-ish), still bounded in [0,1]."""
    if values.size == 0:
        return float("nan")
    v = np.sort(values)
    y = np.arange(1, v.size + 1) / v.size
    return float(np.interp(x, v, y, left=0.0, right=1.0))


def _kde_prob(values: np.ndarray, a: float, b: float, gridsize: int = 2048) -> float:
    """Gaussian KDE probability mass on [a,b] using pure numpy.

    Notes:
      - This treats the variable as continuous; for discrete counts, it provides a smooth estimate.
      - If data is constant/too small, it falls back to an indicator probability.
    """
    if values.size == 0:
        return float("nan")
    if values.size == 1:
        return float(1.0 if (a <= values[0] <= b) else 0.0)

    x = values.astype(float)
    std = float(np.std(x, ddof=1))
    if std == 0.0:
        return float(1.0 if (a <= x[0] <= b) else 0.0)

    n = x.size
    # Scott's rule
    h = std * (n ** (-1 / 5))
    if h <= 0:
        h = std

    lo = min(float(np.min(x)), a) - 3 * h
    hi = max(float(np.max(x)), b) + 3 * h
    grid = np.linspace(lo, hi, int(gridsize))

    # Gaussian kernel
    u = (grid[:, None] - x[None, :]) / h
    pdf = np.mean(np.exp(-0.5 * u**2) / np.sqrt(2 * np.pi), axis=1) / h

    # integrate over [a,b]
    mask = (grid >= a) & (grid <= b)
    if not np.any(mask):
        return 0.0
    trapezoid = getattr(np, "trapezoid", None)
    if callable(trapezoid):
        return float(trapezoid(pdf[mask], grid[mask]))
    return float(np.trapz(pdf[mask], grid[mask]))


def probability_in_band(
    values: pd.Series | np.ndarray,
    target: float,
    tol_pct: float,
    method: ProbMethod = "empirical",
    ci_method: CiMethod = "auto",
    alpha: float = 0.05,
    n_boot: int = 500,
    random_state: int = 42,
) -> ProbResult:
    """Estimate probability that X falls within [target*(1-tol), target*(1+tol)].

    Returns:
      - p (estimate)
      - ci_low/ci_high (95% by default)
      - percentile = P(X <= target)

    CI behavior:
      - empirical/ecdf: Wilson interval by default
      - kde: bootstrap by default
    """
    if isinstance(values, pd.Series):
        x = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    else:
        x = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)

    n = int(x.size)
    tol = float(tol_pct) / 100.0
    a = float(target) * (1.0 - tol)
    b = float(target) * (1.0 + tol)

    if n == 0:
        return ProbResult(
            method=str(method),
            ci_method=str(ci_method),
            n=0,
            k=0,
            band_low=a,
            band_high=b,
            p=float("nan"),
            ci_low=None,
            ci_high=None,
            percentile=float("nan"),
        )

    # Count for binomial-style CI
    k = int(np.sum((x >= a) & (x <= b)))

    # Point estimate
    if method == "empirical":
        p = k / n
    elif method == "ecdf":
        p = max(0.0, min(1.0, _ecdf_cdf_linear(x, b) - _ecdf_cdf_linear(x, a)))
    elif method == "kde":
        p = max(0.0, min(1.0, _kde_prob(x, a, b)))
    else:
        raise ValueError(f"Método desconhecido: {method}")

    percentile = _ecdf_cdf(x, float(target))

    # CI selection
    if ci_method == "auto":
        ci_method_eff: CiMethod = "bootstrap" if method == "kde" else "wilson"
    else:
        ci_method_eff = ci_method

    ci_low: float | None
    ci_high: float | None

    if ci_method_eff == "wilson":
        lo, hi = _wilson_ci(k=k, n=n, alpha=alpha)
        ci_low, ci_high = float(lo), float(hi)
    elif ci_method_eff == "bootstrap":
        rng = np.random.default_rng(int(random_state))
        boots: list[float] = []
        bN = max(50, int(n_boot))
        for _ in range(bN):
            xb = rng.choice(x, size=n, replace=True)
            if method == "empirical":
                pb = float(np.mean((xb >= a) & (xb <= b)))
            elif method == "ecdf":
                pb = max(0.0, min(1.0, _ecdf_cdf_linear(xb, b) - _ecdf_cdf_linear(xb, a)))
            else:
                pb = max(0.0, min(1.0, _kde_prob(xb, a, b)))
            boots.append(pb)

        lo = float(np.quantile(boots, alpha / 2))
        hi = float(np.quantile(boots, 1 - alpha / 2))
        ci_low, ci_high = lo, hi
    else:
        raise ValueError(f"CI method desconhecido: {ci_method_eff}")

    return ProbResult(
        method=str(method),
        ci_method=str(ci_method_eff),
        n=n,
        k=k,
        band_low=a,
        band_high=b,
        p=float(p),
        ci_low=ci_low,
        ci_high=ci_high,
        percentile=float(percentile),
    )
