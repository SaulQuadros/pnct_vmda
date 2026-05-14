from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd

from core.config import PNCT_CLASS_COLUMNS, COMMERCIAL_CLASSES


GROUP_COLUMNS = [
    "comerciais_leves",   # VCL
    "comerciais_medios",  # VCM
    "comerciais_pesados", # VCP
]

GROUP_LABELS = {
    "comerciais_leves": "VCL",
    "comerciais_medios": "VCM",
    "comerciais_pesados": "VCP",
}

VCL_CODES = ["A", "B"]
VCM_CODES = ["C", "D"]
VCP_CODES = ["E", "F", "G", "H"]


def _existing_class_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in PNCT_CLASS_COLUMNS.values() if col in df.columns]


def _class_code_map() -> dict[str, str]:
    return {code: col for code, col in PNCT_CLASS_COLUMNS.items()}


def _codes_excluding_l() -> list[str]:
    return [code for code in PNCT_CLASS_COLUMNS.keys() if code != "L"]


def _existing_group_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in GROUP_COLUMNS if col in df.columns]


def _pct_col(code: str) -> str:
    return f"pct_{code}"


def _sum_pct(daily: pd.DataFrame, codes: list[str], label: str) -> None:
    cols = [_pct_col(code) for code in codes if _pct_col(code) in daily.columns]
    if not cols:
        daily[f"pct_{label}"] = 0
        return
    daily[f"pct_{label}"] = daily[cols].sum(axis=1)


def _safe_pct(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Return percentage in [numerator/denominator*100], using 0 when denominator <= 0."""
    den = pd.to_numeric(denominator, errors="coerce").astype(float)
    num = pd.to_numeric(numerator, errors="coerce").astype(float)
    pct = np.where(den > 0, (num / den) * 100.0, 0.0)
    out = pd.Series(pct, index=numerator.index, dtype="float64")
    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def build_linear_projection_0_to_10_years(
    resumo_sazonal_base: pd.DataFrame,
    growth_rates_pct: dict[str, float],
    survey_year: int | None = None,
    opening_year: int | None = None,
) -> pd.DataFrame:
    """Build a year-by-year linear projection (Ano 0..9 => Ano_1..Ano_10) as accumulated Vt.

    Uses the linear DNIT-style equations with:
      - VMDa(Pesq.) = base observed/sazonalized VMDa
      - VMDa(Abertura) = VMDa(Pesq.) * [1 + t * delta_anos]
      - V1 = VMDa(Abertura)
      - P = n + 1 for Vt_Ano_n, with n in [0..9]
      - fad = 1.0 (can be expanded later if needed)

      Vm(P) = (V1 * [2 + (P-1) * t]) / 2 * fad
      Vt(P) = 365 * P * Vm(P)

    Base rows expected in resumo_sazonal_base:
      - one row per group in column "grupo" (except "Total")
      - optional "Total" row (always recomputed)
      - required VMDa column
    """
    if resumo_sazonal_base.empty:
        return pd.DataFrame()

    required = {"grupo", "VMDa"}
    if not required.issubset(set(resumo_sazonal_base.columns)):
        return pd.DataFrame()

    src = resumo_sazonal_base.copy()
    src["grupo"] = src["grupo"].astype(str).str.strip()
    src = src[src["grupo"] != "Total"].copy()
    base_groups = src["grupo"].drop_duplicates().tolist()
    if not base_groups:
        return pd.DataFrame()
    keep_cols = ["grupo", "VMDa"]
    if "percentual_veic_comerc_VMDa" in src.columns:
        keep_cols.append("percentual_veic_comerc_VMDa")
    if "percentual_VMDa" in src.columns:
        keep_cols.append("percentual_VMDa")
    src = src[src["grupo"].isin(base_groups)][keep_cols].copy()
    if src.empty:
        return pd.DataFrame()

    src["VMDa"] = pd.to_numeric(src["VMDa"], errors="coerce").fillna(0.0)
    sy = int(survey_year) if survey_year is not None else 0
    oy = int(opening_year) if opening_year is not None else sy
    delta_years = max(0, oy - sy)
    pesq_col = f"VMDa (Pesq. {sy})"
    abertura_col = f"VMDa (Abertura {oy})"
    vt_year_cols = [f"Vt_Ano_{oy + offset}" for offset in range(10)]

    rows: list[dict] = []
    for group in base_groups:
        row_src = src[src["grupo"] == group]
        base_vmd = float(row_src["VMDa"].iloc[0]) if not row_src.empty else 0.0
        base_vmd = max(0.0, base_vmd)
        pct_comerc = np.nan
        if not row_src.empty and "percentual_veic_comerc_VMDa" in row_src.columns:
            pct_val = pd.to_numeric(row_src["percentual_veic_comerc_VMDa"].iloc[0], errors="coerce")
            if pd.notna(pct_val):
                pct_comerc = float(pct_val)

        pct_total = np.nan
        if not row_src.empty and "percentual_VMDa" in row_src.columns:
            pct_val = pd.to_numeric(row_src["percentual_VMDa"].iloc[0], errors="coerce")
            if pd.notna(pct_val):
                pct_total = float(pct_val)
        rate_pct = float(growth_rates_pct.get(group, 0.0))
        rate = rate_pct / 100.0
        base_vmd_int = int(round(base_vmd))
        opening_vmd = max(0.0, base_vmd * (1.0 + (rate * delta_years)))
        opening_vmd_int = int(round(opening_vmd))

        row: dict[str, float | str] = {
            "grupo": group,
            "percentual_veic_comerc_VMDa": pct_comerc,
            pesq_col: base_vmd_int,
            abertura_col: opening_vmd_int,
            "percentual_VMDa": pct_total,
        }
        fad = 1.0
        v1 = float(opening_vmd_int)
        for idx, col_name in enumerate(vt_year_cols):
            p = idx + 1
            vm = ((v1 * (2.0 + ((p - 1) * rate))) / 2.0) * fad
            row[col_name] = 365.0 * p * vm
        row["taxa_crescimento_pct_a.a."] = rate_pct
        rows.append(row)

    out = pd.DataFrame(rows)

    total_row: dict[str, float | str] = {
        "grupo": "Total",
        "percentual_veic_comerc_VMDa": 100.0,
        pesq_col: float(out[pesq_col].sum()),
        abertura_col: float(out[abertura_col].sum()),
        "percentual_VMDa": 100.0,
    }
    for col_name in vt_year_cols:
        total_row[col_name] = float(out[col_name].sum())
    total_row["taxa_crescimento_pct_a.a."] = np.nan

    out = pd.concat([out, pd.DataFrame([total_row])], ignore_index=True)
    ordered = [
        "grupo",
        "percentual_veic_comerc_VMDa",
        pesq_col,
        abertura_col,
        "percentual_VMDa",
    ] + vt_year_cols + ["taxa_crescimento_pct_a.a."]
    out = out[[col for col in ordered if col in out.columns]]
    return out


def append_total_minus_group_row(df: pd.DataFrame, group_to_subtract: str, label: str) -> pd.DataFrame:
    """Append a row computed as Total - <group> for all compatible numeric columns.

    Intended for exported projection sheets where a synthetic analytical subtotal
    is useful, e.g. "Total - Moto".
    """
    if df.empty or "grupo" not in df.columns:
        return df

    total_match = df[df["grupo"] == "Total"]
    group_match = df[df["grupo"] == str(group_to_subtract)]
    if total_match.empty or group_match.empty:
        return df

    total_row = total_match.iloc[0]
    group_row = group_match.iloc[0]

    out_row: dict[str, object] = {"grupo": str(label)}
    subtractible_prefixes = ("VMDa (Pesq.", "VMDa (Abertura", "Vt_Ano_")
    subtractible_exact = {"percentual_VMDa"}

    for col in df.columns:
        if col == "grupo":
            continue
        if (
            col in subtractible_exact
            or any(str(col).startswith(prefix) for prefix in subtractible_prefixes)
        ):
            total_val = pd.to_numeric(pd.Series([total_row[col]]), errors="coerce").iloc[0]
            group_val = pd.to_numeric(pd.Series([group_row[col]]), errors="coerce").iloc[0]
            total_num = float(total_val) if pd.notna(total_val) else 0.0
            group_num = float(group_val) if pd.notna(group_val) else 0.0
            out_row[col] = total_num - group_num
        elif col == "percentual_veic_comerc_VMDa":
            out_row[col] = pd.NA
        elif col == "taxa_crescimento_pct_a.a.":
            out_row[col] = pd.NA
        else:
            out_row[col] = pd.NA

    total_idx = int(total_match.index[0])
    top = df.iloc[: total_idx + 1]
    bottom = df.iloc[total_idx + 1 :]
    return pd.concat([top, pd.DataFrame([out_row]), bottom], ignore_index=True)


def build_partial_truck_groups_sazonal_report(resumo_sazonal_all: pd.DataFrame) -> pd.DataFrame:
    """Build a commercial-only partial copy of the 'Grupos_Sazonal' layout.

    Expected input:
      - dataframe with at least VCL/VCM/VCP rows
      - optional additional rows (e.g. Automóvel, Moto, Total)
      - columns aligned with the internal pre-export 'resumo_sazonal_all' frame

    Output:
      - same column order/layout used by the exported 'Grupos_Sazonal' sheet
      - rows restricted to VCL/VCM/VCP plus a recalculated commercial Total row
      - 'vmd' renamed to 'VMD' to match the exported sheet
    """
    if resumo_sazonal_all.empty:
        return pd.DataFrame()

    required = {
        "grupo",
        "percentual_veic_comerc",
        "vmd",
        "percentual",
        "VMD",
        "VMDs",
        "VMDm",
        "VMDa",
        "percentual_veic_comerc_VMDa",
        "percentual_VMDa",
    }
    if not required.issubset(set(resumo_sazonal_all.columns)):
        return pd.DataFrame()

    truck_groups = ["VCL", "VCM", "VCP"]
    truck_df = resumo_sazonal_all[resumo_sazonal_all["grupo"].isin(truck_groups)].copy()
    if truck_df.empty:
        return pd.DataFrame()

    total_row = {
        "grupo": "Total",
        "percentual_veic_comerc": float(
            pd.to_numeric(truck_df["percentual_veic_comerc"], errors="coerce").fillna(0.0).sum()
        ),
        "vmd": float(pd.to_numeric(truck_df["vmd"], errors="coerce").fillna(0.0).sum()),
        "percentual": float(pd.to_numeric(truck_df["percentual"], errors="coerce").fillna(0.0).sum()),
        "fd": (
            float(
                pd.to_numeric(truck_df["VMD"], errors="coerce").fillna(0.0).sum()
                / pd.to_numeric(truck_df["vmd"], errors="coerce").fillna(0.0).sum()
            )
            if float(pd.to_numeric(truck_df["vmd"], errors="coerce").fillna(0.0).sum()) > 0
            else 0.0
        ),
        "VMD": float(pd.to_numeric(truck_df["VMD"], errors="coerce").fillna(0.0).sum()),
        "fs": (
            float(
                pd.to_numeric(truck_df["VMDs"], errors="coerce").fillna(0.0).sum()
                / pd.to_numeric(truck_df["VMD"], errors="coerce").fillna(0.0).sum()
            )
            if float(pd.to_numeric(truck_df["VMD"], errors="coerce").fillna(0.0).sum()) > 0
            else 0.0
        ),
        "fm": (
            float(
                pd.to_numeric(truck_df["VMDm"], errors="coerce").fillna(0.0).sum()
                / pd.to_numeric(truck_df["VMDs"], errors="coerce").fillna(0.0).sum()
            )
            if float(pd.to_numeric(truck_df["VMDs"], errors="coerce").fillna(0.0).sum()) > 0
            else 0.0
        ),
        "fa": (
            float(
                pd.to_numeric(truck_df["VMDa"], errors="coerce").fillna(0.0).sum()
                / pd.to_numeric(truck_df["VMDm"], errors="coerce").fillna(0.0).sum()
            )
            if float(pd.to_numeric(truck_df["VMDm"], errors="coerce").fillna(0.0).sum()) > 0
            else 0.0
        ),
        "VMDs": float(pd.to_numeric(truck_df["VMDs"], errors="coerce").fillna(0.0).sum()),
        "VMDm": float(pd.to_numeric(truck_df["VMDm"], errors="coerce").fillna(0.0).sum()),
        "VMDa": float(pd.to_numeric(truck_df["VMDa"], errors="coerce").fillna(0.0).sum()),
        "percentual_veic_comerc_VMDa": float(
            pd.to_numeric(truck_df["percentual_veic_comerc_VMDa"], errors="coerce").fillna(0.0).sum()
        ),
        "percentual_VMDa": float(pd.to_numeric(truck_df["percentual_VMDa"], errors="coerce").fillna(0.0).sum()),
    }
    truck_df = pd.concat([truck_df, pd.DataFrame([total_row])], ignore_index=True)

    out = truck_df[
        [
            "grupo",
            "percentual_veic_comerc",
            "vmd",
            "percentual",
            "fs",
            "fm",
            "fa",
            "VMDs",
            "VMDm",
            "VMDa",
            "percentual_veic_comerc_VMDa",
            "percentual_VMDa",
        ]
    ].copy()
    return out.rename(columns={"vmd": "VMD"})


def build_resumo_grupos_bus_truck_sazonal(
    *,
    bus_vmda: float,
    vcl_vmda_resumo: float,
    vcm_vmda_resumo: float,
    vcp_vmda_resumo: float,
    total_vmda_dist: float,
) -> pd.DataFrame:
    """Build the seasonal BusTruck summary sheet.

    Splits VCL into:
      - Ônibus
      - VCL sem ônibus
    """
    vcl_sem_bus_vmda = max(0.0, float(vcl_vmda_resumo) - float(bus_vmda))
    total_bt_vmda_resumo = float(bus_vmda) + vcl_sem_bus_vmda + float(vcm_vmda_resumo) + float(vcp_vmda_resumo)

    out = pd.DataFrame(
        [
            {"grupo": "Ônibus", "VMDa": float(bus_vmda)},
            {"grupo": "VCL", "VMDa": float(vcl_sem_bus_vmda)},
            {"grupo": "VCM", "VMDa": float(vcm_vmda_resumo)},
            {"grupo": "VCP", "VMDa": float(vcp_vmda_resumo)},
            {"grupo": "Total", "VMDa": float(total_bt_vmda_resumo)},
        ]
    )
    total_comercial_bt_vmda = float(out[out["grupo"] != "Total"]["VMDa"].sum())
    out["percentual_veic_comerc_VMDa"] = out["VMDa"].apply(
        lambda v: (float(v) / total_comercial_bt_vmda * 100.0) if total_comercial_bt_vmda else 0.0
    )
    out.loc[out["grupo"] == "Total", "percentual_veic_comerc_VMDa"] = 100.0 if total_comercial_bt_vmda else 0.0
    out["percentual_VMDa"] = out["VMDa"].apply(
        lambda v: (float(v) / float(total_vmda_dist) * 100.0) if float(total_vmda_dist) else 0.0
    )
    return out[["grupo", "percentual_veic_comerc_VMDa", "VMDa", "percentual_VMDa"]].copy()


def build_resumo_grupos_all_sazonal(
    *,
    bus_vmda: float,
    vcl_vmda_resumo: float,
    vcm_vmda_resumo: float,
    vcp_vmda_resumo: float,
    auto_vmda: float,
    moto_vmda: float,
) -> pd.DataFrame:
    """Build the seasonal all-groups summary sheet.

    Includes:
      - Ônibus
      - VCL sem ônibus
      - VCM
      - VCP
      - Automóvel
      - Moto
      - Total
    """
    vcl_sem_bus_vmda = max(0.0, float(vcl_vmda_resumo) - float(bus_vmda))
    total_bt_vmda_resumo = float(bus_vmda) + vcl_sem_bus_vmda + float(vcm_vmda_resumo) + float(vcp_vmda_resumo)
    total_vmda_all = float(total_bt_vmda_resumo) + float(auto_vmda) + float(moto_vmda)

    out = pd.DataFrame(
        [
            {
                "grupo": "Ônibus",
                "percentual_veic_comerc_VMDa": (float(bus_vmda) / total_bt_vmda_resumo * 100.0)
                if total_bt_vmda_resumo
                else 0.0,
                "VMDa": float(bus_vmda),
                "percentual_VMDa": (float(bus_vmda) / total_vmda_all * 100.0) if total_vmda_all else 0.0,
            },
            {
                "grupo": "VCL",
                "percentual_veic_comerc_VMDa": (vcl_sem_bus_vmda / total_bt_vmda_resumo * 100.0)
                if total_bt_vmda_resumo
                else 0.0,
                "VMDa": float(vcl_sem_bus_vmda),
                "percentual_VMDa": (vcl_sem_bus_vmda / total_vmda_all * 100.0) if total_vmda_all else 0.0,
            },
            {
                "grupo": "VCM",
                "percentual_veic_comerc_VMDa": (float(vcm_vmda_resumo) / total_bt_vmda_resumo * 100.0)
                if total_bt_vmda_resumo
                else 0.0,
                "VMDa": float(vcm_vmda_resumo),
                "percentual_VMDa": (float(vcm_vmda_resumo) / total_vmda_all * 100.0) if total_vmda_all else 0.0,
            },
            {
                "grupo": "VCP",
                "percentual_veic_comerc_VMDa": (float(vcp_vmda_resumo) / total_bt_vmda_resumo * 100.0)
                if total_bt_vmda_resumo
                else 0.0,
                "VMDa": float(vcp_vmda_resumo),
                "percentual_VMDa": (float(vcp_vmda_resumo) / total_vmda_all * 100.0) if total_vmda_all else 0.0,
            },
            {
                "grupo": "Automóvel",
                "percentual_veic_comerc_VMDa": pd.NA,
                "VMDa": float(auto_vmda),
                "percentual_VMDa": (float(auto_vmda) / total_vmda_all * 100.0) if total_vmda_all else 0.0,
            },
            {
                "grupo": "Moto",
                "percentual_veic_comerc_VMDa": pd.NA,
                "VMDa": float(moto_vmda),
                "percentual_VMDa": (float(moto_vmda) / total_vmda_all * 100.0) if total_vmda_all else 0.0,
            },
            {
                "grupo": "Total",
                "percentual_veic_comerc_VMDa": 100.0,
                "VMDa": float(total_vmda_all),
                "percentual_VMDa": 100.0,
            },
        ]
    )
    return out


def build_pnct_daily_report(df: pd.DataFrame, start_date, end_date) -> pd.DataFrame:
    """Build daily PNCT report with volumes and % per class, excluding L from the denominator.

    Includes VCL/VCM/VCP group volumes and percentages.
    Percentages for VCL/VCM/VCP are computed as sums of class percentages.
    """
    if df.empty:
        return pd.DataFrame()

    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()

    filtered = df[(df["datetime"].dt.normalize() >= start_ts) & (df["datetime"].dt.normalize() <= end_ts)].copy()
    if filtered.empty:
        return pd.DataFrame()

    class_columns = _existing_class_columns(filtered)
    group_columns = _existing_group_columns(filtered)

    daily = (
        filtered.groupby(filtered["datetime"].dt.date)[class_columns + group_columns]
        .sum()
        .reset_index()
    )

    # Ensure the date column name is consistent
    daily = daily.rename(columns={daily.columns[0]: "data"})

    code_map = _class_code_map()
    codes_ex_l = _codes_excluding_l()

    # Compute total excluding L (based only on PNCT classes)
    cols_ex_l = [code_map[c] for c in codes_ex_l if code_map[c] in daily.columns]
    daily["total_excl_L"] = daily[cols_ex_l].sum(axis=1)

    # Percent columns per class (excluding L from denominator)
    for code, col in code_map.items():
        if col not in daily.columns:
            continue
        if code == "L":
            continue
        pct_col = _pct_col(code)
        daily[pct_col] = _safe_pct(daily[col], daily["total_excl_L"])

    # Percent columns for VCL/VCM/VCP as sum of class percentages
    _sum_pct(daily, VCL_CODES, "VCL")
    _sum_pct(daily, VCM_CODES, "VCM")
    _sum_pct(daily, VCP_CODES, "VCP")

    # Rename group columns to VCL/VCM/VCP
    daily = daily.rename(columns=GROUP_LABELS)

    # Build total row based on summed volumes (not sum of %)
    totals = daily.select_dtypes(include="number").sum(numeric_only=True)
    total_row = {"data": "TOTAL_PERIODO"}

    # Restore volume totals for classes and groups
    for col in class_columns:
        if col in totals:
            total_row[col] = totals[col]
    for col in GROUP_LABELS.values():
        if col in totals:
            total_row[col] = totals[col]

    total_excl_l = totals.get("total_excl_L", 0)
    total_row["total_excl_L"] = total_excl_l

    # Percent totals for classes
    for code, col in code_map.items():
        if col not in daily.columns or code == "L":
            continue
        pct_col = _pct_col(code)
        total_row[pct_col] = (totals.get(col, 0) / total_excl_l * 100) if total_excl_l else 0

    # Percent totals for VCL/VCM/VCP as sums of class percentages
    for label, codes in [("VCL", VCL_CODES), ("VCM", VCM_CODES), ("VCP", VCP_CODES)]:
        total_row[f"pct_{label}"] = sum(total_row.get(_pct_col(code), 0) for code in codes)

    daily = pd.concat([daily, pd.DataFrame([total_row])], ignore_index=True)

    # Average row: mean of daily % columns and mean of daily volumes
    pct_cols = [col for col in daily.columns if col.startswith("pct_")]
    vol_cols = [
        col
        for col in daily.columns
        if col not in {"data"} and not col.startswith("pct_")
    ]
    if pct_cols or vol_cols:
        avg_row = {"data": "MEDIA_PCT"}
        daily_only = daily[daily["data"] != "TOTAL_PERIODO"]
        for col in pct_cols:
            avg_row[col] = daily_only[col].mean()
        for col in vol_cols:
            avg_value = daily_only[col].mean()
            avg_row[col] = int(round(avg_value)) if pd.notna(avg_value) else 0
        daily = pd.concat([daily, pd.DataFrame([avg_row])], ignore_index=True)

    return daily


def build_pnct_commercial_daily_report(df: pd.DataFrame, start_date, end_date) -> pd.DataFrame:
    """Build daily report only for commercial classes (A-H) with % over commercial total."""
    if df.empty:
        return pd.DataFrame()

    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()

    filtered = df[(df["datetime"].dt.normalize() >= start_ts) & (df["datetime"].dt.normalize() <= end_ts)].copy()
    if filtered.empty:
        return pd.DataFrame()

    code_map = _class_code_map()
    commercial_cols = [code_map[c] for c in COMMERCIAL_CLASSES if code_map.get(c) in filtered.columns]
    if not commercial_cols:
        return pd.DataFrame()

    daily = (
        filtered.groupby(filtered["datetime"].dt.date)[commercial_cols]
        .sum()
        .reset_index()
    )
    daily = daily.rename(columns={daily.columns[0]: "data"})

    daily["total_comercial"] = daily[commercial_cols].sum(axis=1)

    for code in COMMERCIAL_CLASSES:
        col = code_map.get(code)
        if col not in daily.columns:
            continue
        daily[_pct_col(code)] = _safe_pct(daily[col], daily["total_comercial"])

    _sum_pct(daily, VCL_CODES, "VCL")
    _sum_pct(daily, VCM_CODES, "VCM")
    _sum_pct(daily, VCP_CODES, "VCP")

    vcl_cols = [code_map[c] for c in VCL_CODES if code_map.get(c) in daily.columns]
    vcm_cols = [code_map[c] for c in VCM_CODES if code_map.get(c) in daily.columns]
    vcp_cols = [code_map[c] for c in VCP_CODES if code_map.get(c) in daily.columns]
    daily["VCL"] = daily[vcl_cols].sum(axis=1) if vcl_cols else 0
    daily["VCM"] = daily[vcm_cols].sum(axis=1) if vcm_cols else 0
    daily["VCP"] = daily[vcp_cols].sum(axis=1) if vcp_cols else 0

    totals = daily.select_dtypes(include="number").sum(numeric_only=True)
    total_row = {"data": "TOTAL_PERIODO"}
    for col in commercial_cols + ["VCL", "VCM", "VCP", "total_comercial"]:
        if col in totals:
            total_row[col] = totals[col]

    total_comercial = totals.get("total_comercial", 0)
    for code in COMMERCIAL_CLASSES:
        col = code_map.get(code)
        if col not in daily.columns:
            continue
        total_row[_pct_col(code)] = (totals.get(col, 0) / total_comercial * 100) if total_comercial else 0

    for label, codes in [("VCL", VCL_CODES), ("VCM", VCM_CODES), ("VCP", VCP_CODES)]:
        total_row[f"pct_{label}"] = sum(total_row.get(_pct_col(code), 0) for code in codes)

    daily = pd.concat([daily, pd.DataFrame([total_row])], ignore_index=True)

    return daily


def build_partial_commercial_mean_percentages(
    df: pd.DataFrame,
    start_date,
    end_date,
    hour_start: int,
    hour_end: int,
) -> pd.Series:
    """Return mean A-H commercial percentages for the selected dates and survey-hour window.

    The percentages are computed day by day using only the hourly interval of the
    field survey, then averaged across the selected days. The denominator is the
    commercial subtotal (A-H) within the same interval.
    """
    if df.empty:
        return pd.Series(dtype="float64")

    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    if end_ts < start_ts:
        end_ts = start_ts

    end_hour = min(int(hour_end), 24)
    if end_hour <= int(hour_start):
        return pd.Series(dtype="float64")

    filtered = df[
        (df["datetime"].dt.normalize() >= start_ts)
        & (df["datetime"].dt.normalize() <= end_ts)
        & (df["datetime"].dt.hour >= int(hour_start))
        & (df["datetime"].dt.hour < end_hour)
    ].copy()
    if filtered.empty:
        return pd.Series(dtype="float64")

    code_map = _class_code_map()
    commercial_cols = [code_map[c] for c in COMMERCIAL_CLASSES if code_map.get(c) in filtered.columns]
    if not commercial_cols:
        return pd.Series(dtype="float64")

    daily = (
        filtered.groupby(filtered["datetime"].dt.date)[commercial_cols]
        .sum()
        .reset_index()
    )
    daily = daily.rename(columns={daily.columns[0]: "data"})
    daily["total_comercial"] = daily[commercial_cols].sum(axis=1)

    for code in COMMERCIAL_CLASSES:
        col = code_map.get(code)
        if col not in daily.columns:
            continue
        daily[_pct_col(code)] = _safe_pct(daily[col], daily["total_comercial"])

    pct_cols = [f"pct_{code}" for code in COMMERCIAL_CLASSES if f"pct_{code}" in daily.columns]
    if not pct_cols:
        return pd.Series(dtype="float64")

    mean_pcts = daily[pct_cols].mean().fillna(0.0)
    total_pct = float(mean_pcts.sum())
    if total_pct > 0:
        mean_pcts = mean_pcts / total_pct * 100.0
    return mean_pcts


def adjust_commercial_percentages_to_survey_year(
    mean_pcts: pd.Series,
    pnct_year: int,
    survey_year: int,
    growth_rates_pct: dict[str, float],
) -> pd.Series:
    """Adjust A-H commercial composition from PNCT year to field survey year.

    Uses the user-provided annual growth rates already available in the app,
    mapped by commercial group:
      - A/B -> VCL
      - C/D -> VCM
      - E/F/G/H -> VCP

    The adjustment is linear in years, consistent with the app's existing
    projection convention: factor = max(0, 1 + rate * delta_years).
    After applying class/group factors, the composition is re-normalized to 100%.
    """
    if mean_pcts.empty:
        return mean_pcts

    delta_years = int(survey_year) - int(pnct_year)
    if delta_years == 0:
        return mean_pcts.copy()

    code_to_group = {
        "A": "VCL",
        "B": "VCL",
        "C": "VCM",
        "D": "VCM",
        "E": "VCP",
        "F": "VCP",
        "G": "VCP",
        "H": "VCP",
    }

    adjusted: dict[str, float] = {}
    for code in COMMERCIAL_CLASSES:
        key = f"pct_{code}"
        base_pct = float(pd.to_numeric(pd.Series([mean_pcts.get(key, 0.0)]), errors="coerce").iloc[0] or 0.0)
        group_name = code_to_group.get(code, "")
        rate_pct = float(growth_rates_pct.get(group_name, 0.0))
        rate = rate_pct / 100.0
        factor = max(0.0, 1.0 + (rate * float(delta_years)))
        adjusted[key] = base_pct * factor

    out = pd.Series(adjusted, dtype="float64")
    total = float(out.sum())
    if total > 0:
        out = out / total * 100.0
    return out


def build_pnct_daily_excel(df: pd.DataFrame, start_date, end_date) -> bytes:
    """Generate Excel bytes for the PNCT daily report."""
    report = build_pnct_daily_report(df, start_date, end_date)
    commercial_report = build_pnct_commercial_daily_report(df, start_date, end_date)

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        report.to_excel(writer, index=False, sheet_name="PNCT_Diario")
        if not commercial_report.empty:
            commercial_report.to_excel(writer, index=False, sheet_name="PNCT_Comercial")

    return output.getvalue()
