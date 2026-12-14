"""Build compact vector figures with readable labels at the report's print size.

Reads the verified result tables; does not refit models or overwrite them.
Run: python src/05_evaluation/build_report_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "outputs/tables"
FIGURES = ROOT / "outputs/figures"
COLORS = {1: "#c64b3d", 2: "#33865c", 3: "#247ba0", 4: "#8962a7"}


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })


def divergence():
    d = pd.read_csv(TABLES / "tab2_divergence_by_month.csv", parse_dates=["date"])
    d = d[d.date >= "2025-02-01"]
    bars = pd.read_csv(TABLES / "tab1_descriptive_stats.csv")
    bars = bars.sort_values("published_cum_2026_10")
    labels = {
        "F1": "Chinese restaurants", "F2": "Western restaurants",
        "F3": "Japanese / Korean", "F4": "Cafe / congee / noodles",
        "F5": "Fast food", "F6": "Other food",
        "R1": "Supermarkets", "R2": "Pharmacies", "R3": "Department stores",
        "R4": "Cosmetics / hygiene", "R5": "Clothing", "R6": "Footwear",
        "R7": "Leather goods", "R8": "Watches / jewellery", "R9": "Other retail",
    }
    fig = plt.figure(figsize=(6.8, 3.45))
    ax = fig.add_axes([0.09, 0.22, 0.34, 0.62])
    ax.plot(d.date, d.std_yoy, color="#247ba0", lw=1.4, marker="o", ms=2.5)
    for year, color in [(2025, "#8b9299"), (2026, "#c64b3d")]:
        segment = d[d.date.dt.year == year]
        avg = segment.std_yoy.mean()
        ax.hlines(avg, segment.date.min(), segment.date.max(), ls="--", lw=1,
                  color=color, label=f"{year} mean: {avg:.1f} pp")
    ax.set_title("(a) Dispersion of sector YoY growth", fontsize=8, loc="left", pad=8)
    ax.set_ylabel("Cross-sector standard deviation (pp)", fontsize=7)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=6.8, loc="upper left", frameon=False)

    ax = fig.add_axes([0.71, 0.22, 0.27, 0.62])
    values = bars.published_cum_2026_10.to_numpy()
    y = np.arange(len(bars))
    ax.barh(y, values, color=["#247ba0" if g == "food" else "#c64b3d" for g in bars.group], height=0.68)
    ax.set_yticks(y, [labels[c] for c in bars.sector_code], fontsize=7)
    for pos, value in zip(y, values):
        ax.text(value + (0.9 if value >= 0 else -0.9), pos, f"{value:+.1f}",
                va="center", ha="left" if value >= 0 else "right", fontsize=6.8)
    ax.axvline(8.6320513613, color="#333333", ls="--", lw=0.9)
    ax.axvline(0, color="#aaaaaa", lw=0.6)
    ax.set_xlim(-12, 46)
    ax.set_title("(b) Published Jan-Oct 2026 YoY", fontsize=8, loc="left", pad=8)
    ax.set_xlabel("Cumulative change (%)", fontsize=7)
    ax.grid(axis="x", alpha=0.2)
    fig.text(0.09, 0.95, "E-payment divergence across 15 Macao sub-sectors", fontsize=10, weight="bold")
    fig.text(0.09, 0.09, "Source: archived DSEC releases. (a) Nominal chain-linked indices; 2025 mean covers Feb-Dec.", fontsize=6.5)
    fig.text(0.09, 0.045, "(b) Official cumulative rates; dashed line = visitor arrivals (+8.6%). Blue = food; red = retail.", fontsize=6.5)
    fig.savefig(FIGURES / "fig1_report.pdf")
    plt.close(fig)


def forest():
    table = pd.read_csv(TABLES / "tab4_regression_ols_ridge.csv")
    targets = [
        ("C1_mean", "C1 mean", 1), ("retail_cosmetics", "Cosmetics", 1),
        ("retail_watches_jewellery", "Watches / jewellery", 1),
        ("C2_mean", "C2 mean", 2), ("food_cha_chaan_teng", "Cafe / noodles", 2),
        ("retail_pharmacy", "Pharmacies", 2), ("C3_mean", "C3 mean", 3),
        ("food_chinese", "Chinese restaurants", 3),
        ("retail_dept_store", "Department stores", 3),
        ("food_fast_food", "Fast food", 3), ("retail_footwear", "Footwear (C4)", 4),
    ]
    features = ["sameday_share_pct", "log_hotel_guests", "log_cb_vehicles"]
    titles = ["Same-day share\n(% per +1 pp, approx.)", "Hotel guests\n(elasticity)", "Cross-border vehicles\n(elasticity)"]
    fig = plt.figure(figsize=(6.8, 3.3))
    for j, (feature, title) in enumerate(zip(features, titles)):
        ax = fig.add_axes([0.235 + 0.255 * j, 0.23, 0.215, 0.56])
        for i, (code, label, group) in enumerate(targets):
            r = table[(table.target_code == code) & (table.feature == feature)].iloc[0]
            scale = 100 if j == 0 else 1
            beta, lo, hi = np.array([r.ols_beta, r.ci_low_95, r.ci_high_95]) * scale
            ax.errorbar(beta, i, xerr=[[beta-lo], [hi-beta]], fmt="o", ms=3.2,
                        color=COLORS[group], mfc=COLORS[group] if r.ols_p < 0.05 else "white",
                        capsize=1.8, lw=0.8)
            ax.plot(r.ridge_beta_orig * scale, i + 0.14, "D", ms=2.7,
                    color="#d58824", markeredgewidth=0.4)
        ax.set_ylim(10.6, -0.6)
        ax.set_yticks(range(len(targets)), [t[1] for t in targets] if j == 0 else [""] * len(targets))
        ax.tick_params(axis="y", length=0, labelsize=7.4)
        ax.axvline(0, color="#777777", ls="--", lw=0.7)
        ax.grid(axis="x", alpha=0.18)
        ax.set_title(title, fontsize=7.8, pad=7)
    fig.text(0.05, 0.94, "Conditional associations: OLS-HAC and Ridge (n = 34)", fontsize=10, weight="bold")
    handles = [Line2D([], [], marker="o", color="#555555", lw=0.8, ms=3, label="OLS + HAC 95% CI"),
               Line2D([], [], marker="o", color="#555555", mfc="white", lw=0, ms=3, label="Hollow: p >= 0.05"),
               Line2D([], [], marker="D", color="#d58824", lw=0, ms=3, label="Ridge coefficient")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.04), ncol=3, frameon=False, fontsize=7)
    fig.savefig(FIGURES / "fig4_report.pdf")
    plt.close(fig)


if __name__ == "__main__":
    setup()
    divergence()
    forest()
