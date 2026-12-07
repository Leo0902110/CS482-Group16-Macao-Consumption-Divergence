"""Reproducible "numbers digest" for the Section 3.1 write-up.

Every figure quoted in report/drafts/sec3_1_eda.md is produced here and stored in
outputs/tables/tab5_key_findings.csv, so the text can be re-verified after a data
refresh.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from eda_config import OUT_TAB
from eda_io import load_panel, sector_meta, sector_wide, ytd_growth
from eda_stats import (arrivals_sensitivity, correlation_table, descriptive_table,
                       divergence_table, group_difference_test, seasonality_table)


def _pct(a: float, b: float) -> float:
    return (a / b - 1) * 100


def build(panel: pd.DataFrame) -> pd.DataFrame:
    macro = panel.drop_duplicates("date").set_index("date").sort_index()
    cur = macro.loc["2026-01-01":"2026-10-01"]
    prev = macro.loc["2025-01-01":"2025-10-01"]
    desc = descriptive_table(panel).set_index("sector_code")
    div = divergence_table(panel)
    corr, _ = correlation_table(panel)
    season = seasonality_table(panel)
    sens = arrivals_sensitivity(panel)
    grp = group_difference_test(panel)

    rows: list[tuple[str, float, str]] = []

    def add(metric: str, value: float, note: str = "") -> None:
        rows.append((metric, float(value), note))

    add("visitors_ytd_2026_pct", _pct(cur.visitors_total.sum(), prev.visitors_total.sum()),
        "Visitor arrivals, Jan-Oct 2026 YoY")
    add("daytrip_ytd_2026_pct", _pct(cur.visitors_daytrip.sum(), prev.visitors_daytrip.sum()),
        "Same-day visitors YoY")
    add("overnight_ytd_2026_pct", _pct(cur.visitors_overnight.sum(), prev.visitors_overnight.sum()),
        "Overnight visitors YoY")
    add("package_ytd_2026_pct", _pct(cur.visitors_package.sum(), prev.visitors_package.sum()),
        "Package-tour visitors YoY")
    add("overnight_share_2025_pct", prev.overnight_share.mean() * 100, "Overnight share, 2025 average (%)")
    add("overnight_share_2026_pct", cur.overnight_share.mean() * 100, "Overnight share, 2026 average (%)")
    add("hotel_guests_ytd_2026_pct", _pct(cur.hotel_guests.sum(), prev.hotel_guests.sum()),
        "Hotel guests YoY (YTD total)")
    add("cars_ytd_2026_pct", _pct(cur.cross_border_cars.sum(), prev.cross_border_cars.sum()),
        "Cross-border car flows YoY")
    add("residents_outbound_ytd_2026_pct",
        _pct((cur.residents_out_package + cur.residents_out_fit).sum(),
             (prev.residents_out_package + prev.residents_out_fit).sum()),
        "Resident outbound (package + non-package) YoY")
    add("cpi_yoy_2026_mean_pct", cur.cpi_yoy.mean(), "Composite CPI, Jan-Oct 2026 average YoY (%)")

    ytd = desc["published_cum_2026_10"].fillna(desc["ytd_2026_pct"])
    add("sector_ytd_max_pct", ytd.max(),
        f"Max: {desc.loc[ytd.idxmax(), 'sector_en']} (published cumulative change)")
    add("sector_ytd_min_pct", ytd.min(),
        f"Min: {desc.loc[ytd.idxmin(), 'sector_en']} (published cumulative change)")
    add("sector_ytd_spread_pp", ytd.max() - ytd.min(), "Max minus min")
    add("sector_ytd_std_pp", ytd.std(), "Cross-sectional standard deviation, 15 sub-sectors")
    add("recon_mean_abs_diff_pp", float(desc["recon_diff_pp"].abs().mean()),
        "Mean absolute gap between reconstructed and published YTD change (pp)")
    add("share_sectors_below_arrivals",
        float((ytd < _pct(cur.visitors_total.sum(), prev.visitors_total.sum())).mean()) * 100,
        "Share of sub-sectors growing slower than arrivals (%)")
    add("n_negative_sectors", float((ytd < 0).sum()), "Number of sub-sectors with negative YTD growth")
    add("mean_monthly_cross_std_2026", div.loc["2026-01-01":, "std_yoy"].mean(),
        "Mean monthly cross-sectional s.d. of YoY, 2026 (pp)")
    add("mean_monthly_cross_std_2025", div.loc["2025-02-01":"2025-12-01", "std_yoy"].mean(),
        "Mean monthly cross-sectional s.d. of YoY, 2025 (pp)")

    add("median_ytd_food_pct", grp["median_food"], "Median YTD change, food & beverage")
    add("median_ytd_retail_pct", grp["median_retail"], "Median YTD change, retail trade")
    add("mannwhitney_p_food_vs_retail", grp["p"], "Mann–Whitney U test, food vs retail YTD")

    kw = season.attrs["kruskal"]
    add("seasonality_kruskal_H", kw.statistic, "Kruskal–Wallis, MoM × calendar month")
    add("seasonality_kruskal_p", kw.pvalue, "Kruskal–Wallis, MoM × calendar month")
    add("mom_peak_month_pct", season["all"].max(),
        f"Peak month: {int(season['all'].idxmax())}")
    add("mom_trough_month_pct", season["all"].min(),
        f"Trough month: {int(season['all'].idxmin())}")

    add("corr_arrivals_F1", corr.loc["F1", "arrivals_yoy"], "Chinese restaurants vs visitor arrivals")
    add("corr_arrivals_F5", corr.loc["F5", "arrivals_yoy"], "Fast food vs visitor arrivals")
    add("corr_cars_R8", corr.loc["R8", "cars_yoy"], "Watches & jewellery vs cross-border cars")
    add("corr_cpi_R8", corr.loc["R8", "cpi_yoy"], "Watches & jewellery vs CPI")
    add("corr_cars_R3", corr.loc["R3", "cars_yoy"], "Department stores vs cross-border cars")

    add("ols_beta_arrivals_F1", sens.loc["F1", "beta"],
        "Slope of Chinese restaurants on arrivals YoY (indicative EDA only)")
    add("ols_beta_arrivals_R8", sens.loc["R8", "beta"],
        "Slope of watches & jewellery on arrivals YoY (indicative EDA only)")

    out = pd.DataFrame(rows, columns=["metric", "value", "note"])
    return out


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    panel = load_panel()
    out = build(panel)
    path = os.path.join(OUT_TAB, "tab5_key_findings.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print("key findings ->", path)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
