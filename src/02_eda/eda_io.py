"""Data access helpers for the Module 2 EDA (wired to Module 1 canonical panel)."""
from __future__ import annotations

import os
from typing import Iterable

import pandas as pd

from eda_config import (DIAG_CSV, FOOD_ORDER, GROUP_LABEL, MACRO_CSV, PANEL_CSV,
                        RETAIL_ORDER, SECTOR_EN)

# Mapping from Module 1 canonical industry_code to Module 2 short sector_code
INDUSTRY_TO_CODE = {
    "food_chinese": "F1",
    "food_western": "F2",
    "food_jp_kr": "F3",
    "food_cha_chaan_teng": "F4",
    "food_fast_food": "F5",
    "food_others": "F6",
    "retail_supermarket": "R1",
    "retail_pharmacy": "R2",
    "retail_dept_store": "R3",
    "retail_cosmetics": "R4",
    "retail_clothing": "R5",
    "retail_footwear": "R6",
    "retail_leather": "R7",
    "retail_watches_jewellery": "R8",
    "retail_others": "R9",
}

M1_REQUIRED_COLUMNS = {
    "year_month", "sector", "industry_code", "industry_cn", "is_aggregate",
    "nominal_index", "real_index", "mom_pct", "yoy_pct", "cum_pct",
    "visitor_arrivals", "sameday_visitors", "overnight_visitors",
    "package_tour_visitors", "hotel_occupancy_rate", "hotel_guests",
    "cross_border_vehicles", "outbound_residents_package",
    "outbound_residents_nonpackage", "cpi", "cpi_yoy_pct", "overnight_share_pct",
}

REQUIRED_COLUMNS = {
    "date", "sector_code", "sector", "group", "epay_index",
    "visitors_total", "visitors_daytrip", "visitors_overnight",
    "hotel_occupancy", "hotel_guests", "cross_border_cars", "cpi_index",
}

MACRO_FEATURES = {
    "arrivals_yoy": "Arrivals\nYoY %",
    "daytrip_share": "Same-day\nshare %",
    "package_yoy": "Package\ntours %",
    "hotel_guests_yoy": "Hotel\nguests %",
    "occupancy": "Occupancy\n%",
    "cars_yoy": "Cross-border\ncars %",
    "cpi_yoy": "CPI\nYoY %",
    "residents_out_yoy": "Resident\noutbound %",
}


class SchemaError(ValueError):
    """Raised when the processed panel does not match the expected schema."""


def _adapt_m1_panel(raw: pd.DataFrame) -> pd.DataFrame:
    """Adapt Module 1's epayment_panel_long.csv to Module 2's EDA schema."""
    missing = M1_REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise SchemaError(
            "epayment_panel_long.csv is missing columns: " + ", ".join(sorted(missing))
        )

    is_agg = raw["is_aggregate"].astype(str).str.lower().isin({"true", "1"})
    df = raw.loc[~is_agg].copy()
    df["sector_code"] = df["industry_code"].map(INDUSTRY_TO_CODE)
    unmapped = df.loc[df["sector_code"].isna(), "industry_code"].unique().tolist()
    if unmapped:
        raise SchemaError(f"Unmapped Module 1 industry_code(s): {unmapped}")

    out = pd.DataFrame({
        "date": pd.to_datetime(df["year_month"].astype(str) + "-01"),
        "sector_code": df["sector_code"],
        "sector": df["industry_cn"].astype(str),
        "group": df["sector"].astype(str),
        "epay_index": pd.to_numeric(df["nominal_index"], errors="coerce"),
        "epay_real_index": pd.to_numeric(df["real_index"], errors="coerce"),
        "mom": pd.to_numeric(df["mom_pct"], errors="coerce"),
        "yoy": pd.to_numeric(df["yoy_pct"], errors="coerce"),
        "cum_change": pd.to_numeric(df["cum_pct"], errors="coerce"),
        "visitors_total": pd.to_numeric(df["visitor_arrivals"], errors="coerce"),
        "visitors_daytrip": pd.to_numeric(df["sameday_visitors"], errors="coerce"),
        "visitors_overnight": pd.to_numeric(df["overnight_visitors"], errors="coerce"),
        "visitors_package": pd.to_numeric(df["package_tour_visitors"], errors="coerce"),
        "hotel_occupancy": pd.to_numeric(df["hotel_occupancy_rate"], errors="coerce"),
        "hotel_guests": pd.to_numeric(df["hotel_guests"], errors="coerce"),
        "hotel_los": pd.to_numeric(df.get("avg_length_of_stay"), errors="coerce"),
        "cross_border_cars": pd.to_numeric(df["cross_border_vehicles"], errors="coerce"),
        "residents_out_package": pd.to_numeric(df["outbound_residents_package"], errors="coerce"),
        "residents_out_fit": pd.to_numeric(df["outbound_residents_nonpackage"], errors="coerce"),
        "cpi_index": pd.to_numeric(df["cpi"], errors="coerce"),
        "cpi_yoy": pd.to_numeric(df["cpi_yoy_pct"], errors="coerce"),
        "overnight_share": pd.to_numeric(df["overnight_share_pct"], errors="coerce") / 100.0,
    })
    return out


def load_panel(path: str = PANEL_CSV) -> pd.DataFrame:
    """Load the Module 1 canonical panel and adapt/validate it for Module 2 EDA."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run Module 1's src/01_data_prep/run_data_prep.py first."
        )
    raw = pd.read_csv(path)
    if "year_month" in raw.columns and "industry_code" in raw.columns:
        df = _adapt_m1_panel(raw)
    else:
        df = pd.read_csv(path, parse_dates=["date"])
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise SchemaError(
                f"{os.path.basename(path)} is missing columns: "
                + ", ".join(sorted(missing))
                + ". See src/02_eda/README.md for the expected schema."
            )
    df["sector"] = df["sector"].astype(str)
    df["group"] = df["group"].astype(str)
    return df.sort_values(["sector_code", "date"]).reset_index(drop=True)


def load_macro(path: str = MACRO_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "year_month" in df.columns and "date" not in df.columns:
        df["date"] = pd.to_datetime(df["year_month"].astype(str) + "-01")
    else:
        df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def load_diagnostics(path: str = DIAG_CSV) -> pd.DataFrame | None:
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def sector_wide(panel: pd.DataFrame, value: str = "epay_index") -> pd.DataFrame:
    """date x sector_code matrix, columns ordered food first then retail."""
    wide = panel.pivot_table(index="date", columns="sector_code", values=value)
    order = [c for c in FOOD_ORDER + RETAIL_ORDER if c in wide.columns]
    return wide[order].sort_index()


def sector_meta(panel: pd.DataFrame) -> pd.DataFrame:
    meta = panel.drop_duplicates("sector_code")[["sector_code", "sector", "group"]].copy()
    meta["sector_en"] = meta["sector_code"].map(SECTOR_EN)
    meta["group_en"] = meta["group"].map({"food": "Food & Beverage", "retail": "Retail Trade"})
    meta["group_label"] = meta["group"].map(GROUP_LABEL)
    meta["order"] = meta["sector_code"].map(
        {c: i for i, c in enumerate(FOOD_ORDER + RETAIL_ORDER)})
    return meta.sort_values("order").reset_index(drop=True)


def growth_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Monthly YoY (%) of every sector index, aligned with macro drivers."""
    wide = sector_wide(panel)
    yoy = wide.pct_change(12) * 100
    macro = panel.drop_duplicates("date").set_index("date").sort_index()

    def pct(s: pd.Series) -> pd.Series:
        return s.pct_change(12) * 100

    drivers = pd.DataFrame({
        "arrivals_yoy": pct(macro["visitors_total"]),
        "daytrip_share": macro["overnight_share"].rsub(1) * 100,
        "package_yoy": pct(macro["visitors_package"]),
        "hotel_guests_yoy": pct(macro["hotel_guests"]),
        "occupancy": macro["hotel_occupancy"],
        "cars_yoy": pct(macro["cross_border_cars"]),
        "cpi_yoy": macro["cpi_yoy"],
        "residents_out_yoy": pct(macro["residents_out_package"] + macro["residents_out_fit"]),
    })
    return yoy.join(drivers, how="inner").dropna()


def ytd_growth(wide: pd.DataFrame, year: int = 2026, months: Iterable[int] = range(1, 11)) -> pd.Series:
    """Year-to-date growth (%) of each column vs the same months one year earlier."""
    cur = [pd.Timestamp(year=year, month=m, day=1) for m in months]
    prev = [pd.Timestamp(year=year - 1, month=m, day=1) for m in months]
    cur = [d for d in cur if d in wide.index]
    prev = [d for d in prev if d in wide.index]
    return (wide.loc[cur].sum() / wide.loc[prev].sum() - 1) * 100
