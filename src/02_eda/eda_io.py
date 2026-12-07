"""Data access helpers for the Module 2 EDA."""
from __future__ import annotations

import os
from typing import Iterable

import pandas as pd

from eda_config import (DIAG_CSV, FOOD_ORDER, GROUP_LABEL, MACRO_CSV, PANEL_CSV,
                        RETAIL_ORDER, SECTOR_EN)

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


def load_panel(path: str = PANEL_CSV) -> pd.DataFrame:
    """Load the tidy sector-month panel and validate its schema."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run src/02_eda/_bootstrap/build_panel.py first, or "
            "point the EDA at Module 1's data/04_processed/panel_monthly.csv.")
    df = pd.read_csv(path, parse_dates=["date"])
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise SchemaError(
            "panel_monthly.csv is missing columns: " + ", ".join(sorted(missing)) +
            ". See src/02_eda/README.md for the expected schema.")
    df["sector"] = df["sector"].astype(str)
    df["group"] = df["group"].astype(str)
    return df.sort_values(["sector_code", "date"]).reset_index(drop=True)


def load_macro(path: str = MACRO_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    return df.sort_index()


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
