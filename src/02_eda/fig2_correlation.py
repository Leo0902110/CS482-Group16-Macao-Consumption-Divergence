"""Figure 2 - macro-micro correlation heatmap (Spearman) with the YTD outcome bar.

Outputs
  outputs/figures/fig2_macro_micro_correlation.png
  outputs/tables/tab3_correlation_spearman.csv
  outputs/tables/tab3b_correlation_pvalues.csv
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_config import C_FOOD, C_RETAIL, OUT_FIG, OUT_TAB, setup_style
from eda_io import MACRO_FEATURES, load_panel, sector_meta
from eda_stats import correlation_table, descriptive_table

LABEL_OVERRIDE = {"F6": "Others (Food)", "R9": "Others (Retail)"}


def plot(r: pd.DataFrame, p: pd.DataFrame, desc: pd.DataFrame, panel: pd.DataFrame) -> str:
    setup_style()
    meta = sector_meta(panel).set_index("sector_code")
    desc = desc.copy()
    desc["bar_value"] = desc["published_cum_2026_10"].fillna(desc["ytd_2026_pct"])
    ytd = desc["bar_value"]

    order = []
    for grp in ("food", "retail"):
        codes = [c for c in r.index if meta.loc[c, "group"] == grp]
        order += sorted(codes, key=lambda c: ytd[c], reverse=True)
    r, p = r.loc[order], p.loc[order]

    feats = list(MACRO_FEATURES)
    fig = plt.figure(figsize=(13.2, 7.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[4.0, 0.9], wspace=0.02,
                          left=0.315, right=0.955, top=0.805, bottom=0.215)
    ax = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1], sharey=ax)

    data = r[feats].values.astype(float)
    im = ax.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            pv = p.iloc[i, j]
            if np.isnan(v):
                continue
            star = "**" if pv < 0.01 else ("*" if pv < 0.05 else "")
            ax.text(j, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=8.0,
                    color="white" if abs(v) > 0.62 else "#1c2530")

    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels([MACRO_FEATURES[f] for f in feats], fontsize=8.3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABEL_OVERRIDE.get(c, meta.loc[c, "sector_en"]) for c in order],
                       fontsize=8.4)
    for tick, c in zip(ax.get_yticklabels(), order):
        tick.set_color(C_FOOD if meta.loc[c, "group"] == "food" else C_RETAIL)

    n_food = sum(meta.loc[c, "group"] == "food" for c in order)
    for a in (ax, axb):
        a.axhline(n_food - 0.5, color="white", lw=4)
        a.set_ylim(len(order) - 0.5, -0.5)

    # group brackets
    for (lo, hi, label, color) in ((0, n_food - 1, "Food &\nBeverage", C_FOOD),
                                   (n_food, len(order) - 1, "Retail\nTrade", C_RETAIL)):
        ax.annotate(label, xy=(-0.265, (lo + hi) / 2), xycoords=("axes fraction", "data"),
                    fontsize=8.8, color=color, rotation=90, va="center", ha="center",
                    fontweight="bold")

    # dedicated colorbar axes: using ax= would shrink the heatmap and break the
    # vertical alignment with the marginal bar axes that shares its y-limits
    cax = ax.inset_axes([0.20, -0.155, 0.60, 0.032])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Spearman's ρ (monthly YoY change, Feb 2025 – Oct 2026, n = 22)", fontsize=8.4)
    cb.ax.tick_params(labelsize=8)

    axb.barh(range(len(order)), ytd.loc[order].values,
             color=[C_FOOD if meta.loc[c, "group"] == "food" else C_RETAIL for c in order],
             height=0.62)
    axb.axvline(0, color="#4a4a4a", lw=0.8)
    for i, c in enumerate(order):
        v = ytd[c]
        axb.text(v + (1.6 if v >= 0 else -1.6), i, f"{v:+.0f}", va="center",
                 ha="left" if v >= 0 else "right", fontsize=7.4, color="#2f3640")
    axb.set_xlim(-14, 50)
    axb.set_xlabel("2026 Jan–Oct\ncumulative change (%)", fontsize=8.2)
    axb.tick_params(axis="y", left=False, labelleft=False)
    for s in ("top", "right", "left"):
        axb.spines[s].set_visible(False)
    axb.grid(axis="x", alpha=0.5)
    axb.set_axisbelow(True)

    ax.set_title("Sub-sectors × macro drivers: rank-correlation structure", loc="left", pad=10)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)

    fig.suptitle("Figure 2  Correlation structure between macro drivers and the 15 sub-sectors "
                 "(Spearman ρ)", x=0.03, y=0.955, ha="left", fontsize=13.2, fontweight="bold")
    fig.text(0.03, 0.902,
             "* p<0.05   ** p<0.01 (two-sided). Correlations describe co-movement only and are "
             "not causal; common trends may induce spurious association. Elasticities are "
             "estimated in the Module 4 regression.",
             fontsize=8.2, color="#5b6672", ha="left")
    fig.text(0.03, 0.03,
             "Source: DSEC electronic payment statistics, visitor arrivals, hotel sector, cross-border "
             "vehicle flows, composite CPI and resident outbound travel. Blue = negative, red = positive.",
             fontsize=7.6, color="#5b6672", ha="left")

    dest = os.path.join(OUT_FIG, "fig2_macro_micro_correlation.png")
    fig.savefig(dest, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return dest


def main() -> None:
    panel = load_panel()
    desc = descriptive_table(panel).set_index("sector_code")
    r, p = correlation_table(panel)
    r.to_csv(os.path.join(OUT_TAB, "tab3_correlation_spearman.csv"), encoding="utf-8-sig")
    p.to_csv(os.path.join(OUT_TAB, "tab3b_correlation_pvalues.csv"), encoding="utf-8-sig")
    dest = plot(r, p, desc, panel)
    print("fig2 ->", dest)
    strong = (r.stack().rename("rho").reset_index()
              .rename(columns={"level_0": "sector", "level_1": "feature"}))
    strong = strong[strong["rho"].abs() >= 0.5].sort_values("rho")
    print(f"\n|rho| >= 0.5 pairs: {len(strong)}")
    print(strong.to_string(index=False))
    print(f"\nmax |rho| overall: {r.abs().max().max():.2f}")


if __name__ == "__main__":
    main()
