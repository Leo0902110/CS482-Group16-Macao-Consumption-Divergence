"""Descriptive statistics, divergence metrics, seasonality and correlation tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from eda_io import MACRO_FEATURES, growth_frame, sector_meta, sector_wide, ytd_growth


def _gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    idx = np.arange(1, n + 1)
    return float((2 * idx - n - 1).dot(x) / (n * x.sum()))


def descriptive_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-sector descriptive statistics for the 2024-01..2026-10 window."""
    wide = sector_wide(panel)
    meta = sector_meta(panel)
    yoy = wide.pct_change(12) * 100
    mom = wide.pct_change() * 100

    ytd = ytd_growth(wide, 2026)
    yoy_2026 = yoy.loc["2026-01-01":]
    mom_2026 = mom.loc["2026-01-01":]
    month_effect = panel.assign(m=panel["date"].dt.month).groupby(
        ["sector_code", "m"])["epay_index"].apply(
        lambda s: s.pct_change().mean() * 100).groupby("sector_code").agg(lambda s: s.max() - s.min())

    rows = []
    for code in wide.columns:
        s = wide[code]
        rec = {
            "sector_code": code,
            "sector_en": meta.set_index("sector_code").loc[code, "sector_en"],
            "group": meta.set_index("sector_code").loc[code, "group"],
            "group_label": meta.set_index("sector_code").loc[code, "group_en"],
            "index_2026_10": s.loc["2026-10-01"],
            "ytd_2026_pct": ytd.get(code, np.nan),
            "yoy_2026_10_pct": (s.loc["2026-10-01"] / s.loc["2025-10-01"] - 1) * 100,
            "mean_yoy_2026_pct": yoy_2026[code].mean(),
            "std_yoy_2026_pp": yoy_2026[code].std(),
            "mom_std_pp": mom_2026[code].std(),
            "seasonal_range_pp": month_effect.get(code, np.nan),
            "neg_month_share_2026": float((mom_2026[code] < 0).mean()),
            "peak_date": s.idxmax().strftime("%Y-%m"),
            "trough_date": s.idxmin().strftime("%Y-%m"),
        }
        rows.append(rec)
    out = pd.DataFrame(rows)

    # published year-to-date change (Oct 2026 issue) and the reconstruction gap
    published = (panel.loc[panel["date"] == panel["date"].max()]
                 .set_index("sector_code")["cum_change"])
    out["published_cum_2026_10"] = out["sector_code"].map(published)
    out["recon_diff_pp"] = out["ytd_2026_pct"] - out["published_cum_2026_10"]
    return out


def divergence_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Month-by-month cross-sectional dispersion of sector YoY growth."""
    wide = sector_wide(panel)
    yoy = wide.pct_change(12) * 100
    macro = panel.drop_duplicates("date").set_index("date").sort_index()

    rows = []
    for date, row in yoy.dropna().iterrows():
        vals = row.values
        rows.append({
            "date": date,
            "n_sectors": len(vals),
            "mean_yoy": float(np.mean(vals)),
            "std_yoy": float(np.std(vals, ddof=1)),
            "range_yoy": float(np.max(vals) - np.min(vals)),
            "iqr_yoy": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
            "p90_p10": float(np.percentile(vals, 90) - np.percentile(vals, 10)),
            "share_negative": float((vals < 0).mean()),
            "gini_index_level": _gini(wide.loc[date].dropna().values),
            "visitors_yoy": (macro.loc[date, "visitors_total"] /
                             macro.loc[date - pd.DateOffset(years=1), "visitors_total"] - 1) * 100,
            "overnight_share": macro.loc[date, "overnight_share"] * 100,
        })
    out = pd.DataFrame(rows).set_index("date")
    out["gap_vs_arrivals"] = out["mean_yoy"] - out["visitors_yoy"]
    return out


def seasonality_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Average monthly MoM by calendar month, by group, plus a Kruskal-Wallis test.

    MoM (not YoY) is used because year-on-year growth already removes the
    calendar-month component; the seasonal peak is visible in the month-on-month
    profile, and its timing moves with the Lunar New Year.
    """
    wide = sector_wide(panel)
    mom = wide.pct_change() * 100
    # keep only months whose MoM is published directly (2025-02 onward); 2024 MoM
    # would be a derived quantity produced by the backcast
    mom = mom.loc["2025-02-01":]
    long = mom.stack().rename("mom").reset_index()
    long.columns = ["date", "sector_code", "mom"]
    long["month"] = long["date"].dt.month
    long = long.merge(sector_meta(panel)[["sector_code", "group"]], on="sector_code")

    table = long.pivot_table(index="month", columns="group", values="mom", aggfunc="mean")
    table["all"] = long.groupby("month")["mom"].mean()
    table["n_obs"] = long.groupby("month")["mom"].count()

    groups = [g["mom"].dropna().values for _, g in long.groupby("month")]
    kw = stats.kruskal(*groups) if len(groups) > 2 else None
    table.attrs["kruskal"] = kw
    return table


def correlation_table(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spearman rho and two-sided p-values: sector YoY vs macro drivers."""
    growth = growth_frame(panel)
    sectors = [c for c in sector_wide(panel).columns if c in growth.columns]
    features = list(MACRO_FEATURES)
    r = pd.DataFrame(index=sectors, columns=features, dtype=float)
    p = r.copy()
    for s in sectors:
        for f in features:
            sub = growth[[s, f]].dropna()
            if len(sub) < 6:
                continue
            rho, pv = stats.spearmanr(sub[s], sub[f])
            r.loc[s, f] = rho
            p.loc[s, f] = pv
    return r, p


def group_difference_test(panel: pd.DataFrame) -> dict:
    """Mann-Whitney U: 2026 YTD growth, food vs retail sub-sectors."""
    desc = descriptive_table(panel)
    food = desc.loc[desc["group"] == "food", "ytd_2026_pct"].dropna()
    retail = desc.loc[desc["group"] == "retail", "ytd_2026_pct"].dropna()
    u, p = stats.mannwhitneyu(food, retail, alternative="two-sided")
    return {"U": float(u), "p": float(p), "n_food": len(food), "n_retail": len(retail),
            "median_food": float(food.median()), "median_retail": float(retail.median())}


def arrivals_sensitivity(panel: pd.DataFrame) -> pd.DataFrame:
    """OLS slope of each sector's YoY on arrivals YoY (EDA-only, indicative)."""
    growth = growth_frame(panel)
    rows = []
    for code in [c for c in growth.columns if c in set(panel["sector_code"])]:
        sub = growth[[code, "arrivals_yoy"]].dropna()
        res = stats.linregress(sub["arrivals_yoy"], sub[code])
        rows.append({"sector_code": code, "beta": res.slope, "r": res.rvalue,
                     "p": res.pvalue, "n": len(sub)})
    return pd.DataFrame(rows).set_index("sector_code")
