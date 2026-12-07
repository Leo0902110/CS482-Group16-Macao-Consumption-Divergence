"""Figure 1 - sub-sector divergence and the arrivals-vs-sectors "scissors" gap.

Outputs
  outputs/figures/fig1_subsector_divergence.png
  outputs/tables/tab1_descriptive_stats.csv
  outputs/tables/tab2_divergence_by_month.csv
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from eda_config import (C_FOOD, C_GREY, C_RETAIL, FOOD_COLORS, FOOD_ORDER, OUT_FIG,
                        OUT_TAB, RETAIL_COLORS, RETAIL_ORDER, setup_style)
from eda_io import load_panel, sector_meta, sector_wide
from eda_stats import descriptive_table, divergence_table

#: sectors whose end-of-line label is printed in panel (a)
HIGHLIGHT = {
    "R4": "Cosmetics",
    "R8": "Watches & Jewellery",
    "R5": "Clothing",
    "R3": "Department Store",
    "F1": "Chinese Restaurant",
}
#: disambiguate the two "Others" categories
LABEL_OVERRIDE = {"F6": "Others (Food)", "R9": "Others (Retail)"}


def _arrivals_ytd(panel: pd.DataFrame) -> float:
    macro = panel.drop_duplicates("date").set_index("date").sort_index()["visitors_total"]
    return (macro.loc["2026-01-01":"2026-10-01"].sum() /
            macro.loc["2025-01-01":"2025-10-01"].sum() - 1) * 100


def plot(panel: pd.DataFrame, desc: pd.DataFrame) -> str:
    setup_style()
    wide = sector_wide(panel).loc["2025-01-01":]
    meta = sector_meta(panel).set_index("sector_code")
    colors = {**dict(zip(FOOD_ORDER, FOOD_COLORS)), **dict(zip(RETAIL_ORDER, RETAIL_COLORS))}

    fig = plt.figure(figsize=(13.8, 7.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.33,
                          left=0.06, right=0.985, top=0.845, bottom=0.175)

    # ---------------------------------------------------------------- panel (a)
    ax = fig.add_subplot(gs[0, 0])
    ax.axhline(100, color=C_GREY, ls="--", lw=1.0, zorder=1)
    for code in wide.columns:
        s = wide[code]
        if code in HIGHLIGHT:
            ax.plot(s.index, s.values, color=colors[code], lw=2.6, zorder=3,
                    solid_capstyle="round")
        else:
            ax.plot(s.index, s.values, color=colors[code], lw=1.15, alpha=0.40, zorder=2)

    for code in HIGHLIGHT:
        s = wide[code].dropna()
        ax.annotate(HIGHLIGHT[code], xy=(s.index[-1], s.iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=8.2, color=colors[code], fontweight="bold")

    ax.set_xlim(wide.index.min() - pd.Timedelta(days=12),
                wide.index.max() + pd.Timedelta(days=175))
    ticks = pd.date_range("2025-01-01", "2026-10-01", freq="QS")
    ax.set_xticks(ticks)
    ax.set_xticklabels([t.strftime("%b %y") for t in ticks])
    ax.set_ylabel("E-payment transaction index (Jan 2025 = 100)")
    ax.set_title("(a) Monthly index by sub-sector", loc="left", pad=8)
    ax.grid(axis="y", alpha=0.7)
    ax.set_ylim(55, 178)
    for t in (pd.Timestamp("2025-02-01"), pd.Timestamp("2026-02-01")):
        ax.axvspan(t - pd.Timedelta(days=8), t + pd.Timedelta(days=10),
                   color="#f6d9a0", alpha=0.45, zorder=0.5)
        ax.text(t + pd.Timedelta(days=14), 175, "CNY", fontsize=7.6, color="#b07a1a",
                ha="left", va="top")

    # ---------------------------------------------------------------- panel (b)
    ax2 = fig.add_subplot(gs[0, 1])
    arr = _arrivals_ytd(panel)
    desc = desc.copy()
    desc["bar_value"] = desc["published_cum_2026_10"].fillna(desc["ytd_2026_pct"])
    order = desc.sort_values("bar_value")
    y = np.arange(len(order))
    bar_colors = [C_FOOD if g == "food" else C_RETAIL for g in order["group"]]
    ax2.barh(y, order["bar_value"], color=bar_colors, height=0.66,
             edgecolor="white", linewidth=0.6, zorder=3)
    for i, v in enumerate(order["bar_value"]):
        ax2.text(v + (2.4 if v >= 0 else -2.4), i, f"{v:+.1f}%", va="center",
                 ha="left" if v >= 0 else "right", fontsize=8.0, color="#2f3640", zorder=5)
    ax2.axvline(arr, color="#111111", ls="--", lw=1.4, zorder=4)
    ax2.text(arr + 0.8, len(order) - 0.4, f"Visitor arrivals {arr:+.1f}%", fontsize=8.4,
             color="#111111", va="top")
    ax2.set_yticks(y)
    labels = [LABEL_OVERRIDE.get(c, meta.loc[c, "sector_en"]) for c in order.index]
    ax2.set_yticklabels(labels, fontsize=8.8)
    ax2.axvline(0, color="#4a4a4a", lw=0.8)
    ax2.set_xlim(-13, 46)
    ax2.set_xlabel("2026 Jan–Oct cumulative change (%, YoY)")
    ax2.set_title("(b) Divergence and the arrivals “scissors” gap", loc="left", pad=8)
    ax2.grid(axis="x", alpha=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [Patch(color=C_FOOD, label="Food & Beverage"),
               Patch(color=C_RETAIL, label="Retail Trade"),
               Line2D([0], [0], color="#111111", ls="--", lw=1.4, label="Visitor arrivals (YoY)")]
    fig.legend(handles=handles, loc="lower left", ncol=3, frameon=False,
               bbox_to_anchor=(0.06, 0.905), fontsize=9)

    fig.suptitle("Figure 1  Divergence of e-payment transaction values across 15 food and "
                 "retail sub-sectors in Macao (Jan 2025 – Oct 2026)",
                 x=0.06, y=0.966, ha="left", fontsize=13.2, fontweight="bold")
    mean_gap = desc["recon_diff_pp"].abs().mean()
    fig.text(0.06, 0.038,
             "Source: DSEC, “Electronic Payment Transaction Statistics – Restaurants and Retail Trade”, "
             "22 monthly releases (Jan 2025 – Oct 2026), via Module 1 canonical panel (epayment_panel_long.csv). "
             "The index (Jan 2025 = 100) is chain-linked from\npublished MoM/YoY rates (mean absolute YTD gap "
             f"{mean_gap:.2f} pp vs. published cumulative rates). 2024 back-cast levels are used only for the "
             "YoY base and are not shown in panel (a).",
             fontsize=7.4, color="#5b6672", ha="left")

    dest = os.path.join(OUT_FIG, "fig1_subsector_divergence.png")
    fig.savefig(dest, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return dest


def main() -> None:
    panel = load_panel()
    desc = descriptive_table(panel).set_index("sector_code")
    div = divergence_table(panel)
    desc.to_csv(os.path.join(OUT_TAB, "tab1_descriptive_stats.csv"), encoding="utf-8-sig")
    div.to_csv(os.path.join(OUT_TAB, "tab2_divergence_by_month.csv"), encoding="utf-8-sig")
    dest = plot(panel, desc)

    order = desc.sort_values("ytd_2026_pct", ascending=False)
    print("fig1 ->", dest)
    print(order[["sector_en", "ytd_2026_pct", "std_yoy_2026_pp"]].head(4).round(2).to_string())
    print(order[["sector_en", "ytd_2026_pct", "std_yoy_2026_pp"]].tail(3).round(2).to_string())
    print(f"arrivals YTD {_arrivals_ytd(panel):.2f}%  spread "
          f"{order['ytd_2026_pct'].max() - order['ytd_2026_pct'].min():.1f} pp")


if __name__ == "__main__":
    main()
