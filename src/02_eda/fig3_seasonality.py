"""Figure 3 (supplementary) - seasonality and the shifting Lunar New Year effect.

Outputs
  outputs/figures/fig3_seasonality.png
  outputs/tables/tab4_seasonality_month_effects.csv
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_config import C_FOOD, C_RETAIL, OUT_FIG, OUT_TAB, setup_style
from eda_io import load_panel, sector_wide
from eda_stats import seasonality_table

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _mom_year_matrix(panel: pd.DataFrame) -> pd.DataFrame:
    mom = (sector_wide(panel).pct_change() * 100)
    mom = mom.loc["2025-01-01":].mean(axis=1)
    df = mom.to_frame("mom")
    df["year"] = df.index.year
    df["month"] = df.index.month
    return df.pivot_table(index="month", columns="year", values="mom")


def plot(panel: pd.DataFrame, table: pd.DataFrame) -> str:
    setup_style()
    mat = _mom_year_matrix(panel)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2),
                             gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.26,
                                          "top": 0.80, "bottom": 0.14})
    ax, ax2 = axes

    # (a) two-year comparison of the month-on-month profile
    for year, color, marker in ((2025, C_FOOD, "o"), (2026, C_RETAIL, "s")):
        if year in mat.columns:
            s = mat[year].dropna()
            ax.plot(s.index, s.values, marker=marker, ms=4.5, lw=2.0, color=color,
                    label=f"{year}")
    ax.axhline(0, color="#4a4a4a", lw=0.8)
    ax.axvspan(0.6, 2.4, color="#f6d9a0", alpha=0.35, zorder=0)
    ax.text(1.5, ax.get_ylim()[1] * 0.90, "Lunar New Year", ha="center", fontsize=7.6,
            color="#b07a1a", va="top")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTHS, fontsize=8.6)
    ax.set_ylabel("Average MoM change, 15 sub-sectors (%)")
    ax.set_title("(a) Seasonal MoM profile: the Lunar New Year shifts", loc="left", pad=8)
    ax.legend(frameon=False, loc="lower right", fontsize=8.6, title=None)
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) cross-section distribution of MoM by calendar month
    mom = sector_wide(panel).pct_change() * 100
    mom = mom.loc["2025-02-01":]
    long = mom.stack().rename("mom").reset_index()
    long.columns = ["date", "sector_code", "mom"]
    long["month"] = long["date"].dt.month
    data = [long.loc[long["month"] == m, "mom"].dropna().values for m in range(1, 13)]
    bp = ax2.boxplot(data, positions=list(range(1, 13)), widths=0.62, patch_artist=True,
                     showfliers=False, medianprops=dict(color="#1c2530", lw=1.2),
                     whiskerprops=dict(color="#7b8794"), capprops=dict(color="#7b8794"))
    for patch, m in zip(bp["boxes"], range(1, 13)):
        patch.set_facecolor("#f2d7c2" if m in (1, 2) else "#dfe7ee")
        patch.set_edgecolor("#7b8794")
    ax2.axhline(0, color="#4a4a4a", lw=0.8)
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(MONTHS, fontsize=8.4)
    ax2.set_ylabel("Sub-sector MoM change (%)")
    ax2.set_title("(b) Distribution of MoM change by calendar month (Feb 2025 – Oct 2026)",
                  loc="left", pad=8)
    ax2.grid(axis="y", alpha=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    kw = table.attrs.get("kruskal")
    if kw is not None:
        ax2.text(0.02, 0.97, f"Kruskal–Wallis H = {kw.statistic:.2f}, p = {kw.pvalue:.3f}",
                 transform=ax2.transAxes, fontsize=8.2, va="top", color="#4a4a4a")

    fig.suptitle("Figure 3 (supplementary)  Seasonality of sub-sector e-payment values "
                 "and the Lunar New Year effect",
                 x=0.02, y=0.975, ha="left", fontsize=12.6, fontweight="bold")
    fig.text(0.02, 0.02,
             "Source: DSEC electronic payment statistics. Sample: month-on-month change of 15 sub-sectors "
             "(Jan 2025 – Oct 2026). The Lunar New Year fell on 29 Jan 2025 and 17 Feb 2026, so calendar-month "
             "effects are not stable across years; models should align on lunar holidays rather than month dummies.",
             fontsize=7.4, color="#5b6672")

    dest = os.path.join(OUT_FIG, "fig3_seasonality.png")
    fig.savefig(dest, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return dest


def main() -> None:
    panel = load_panel()
    table = seasonality_table(panel)
    table.to_csv(os.path.join(OUT_TAB, "tab4_seasonality_month_effects.csv"), encoding="utf-8-sig")
    dest = plot(panel, table)
    kw = table.attrs.get("kruskal")
    print("fig3 ->", dest)
    print(table.round(2).to_string())
    if kw is not None:
        print(f"Kruskal-Wallis H={kw.statistic:.2f}, p={kw.pvalue:.4f}")


if __name__ == "__main__":
    main()
