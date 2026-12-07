"""Bootstrap: assemble the analysis panel used by Module 2 (EDA).

Outputs (data/04_processed/):
  epay_panel_wide.csv   date x 15 sub-sectors index + macro columns (wide)
  macro_monthly.csv     date x macro indicators (wide)
  panel_monthly.csv     tidy panel (sector x month)   <- EDA entry point
  index_fit_diagnostics.csv  per-sector reconstruction residuals

Index reconstruction
--------------------
The official monthly workbooks publish only *rates* (MoM / YoY / YTD), rounded to
0.1 pp, never levels. Two estimators are implemented:

  INDEX_METHOD = "chain"       I_t = I_{t-1} * (1 + MoM_t/100), 2025-01 = 100
  INDEX_METHOD = "reconciled"  weighted log-least-squares fit of
                               I_t/I_{t-1} = 1 + MoM_t   and   I_t/I_{t-12} = 1 + YoY_t

"reconciled" is the default because chaining 22 rounded MoM rates accumulates
drift: for several small, volatile sub-sectors the chained path departs from the
published YoY by >10 pp after 12 months. The LS fit spreads the rounding /
revision noise over both constraint families and keeps the trajectory smooth.
Residuals are written to index_fit_diagnostics.csv so the size of the problem is
documented instead of hidden.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsqr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsec_api  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PROC = os.path.join(ROOT, "data", "04_processed")
MACRO_DIR = os.path.join(ROOT, "data", "01_macro_monthly")

BASE_MONTH = pd.Timestamp("2025-01-01")
START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-10-01")
W_MOM, W_YOY, W_ANCHOR = 1.0, 1.0, 20.0


def load_epay_long() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(PROC, "epay_sector_monthly.csv"), parse_dates=["date"])
    return df.sort_values(["sector_code", "date"]).reset_index(drop=True)


def month_grid() -> pd.DatetimeIndex:
    return pd.date_range(START, END, freq="MS")


def chain_index(g: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.Series:
    idx = pd.Series(index=grid, dtype="float64")
    idx.loc[BASE_MONTH] = 100.0
    for t in grid[grid > BASE_MONTH]:
        prev = idx.loc[:t].dropna().index.max()
        mom = g["mom"].get(t, np.nan)
        idx.loc[t] = idx.loc[prev] * (1 + mom / 100.0) if pd.notna(mom) else idx.loc[prev]
    for i in range(1, 13):
        d25 = BASE_MONTH + pd.DateOffset(months=i - 1)
        yoy = g["yoy"].get(d25, np.nan)
        if pd.notna(yoy):
            idx.loc[d25 - pd.DateOffset(years=1)] = idx.loc[d25] / (1 + yoy / 100.0)
    return idx.sort_index()


def reconciled_index(g: pd.DataFrame, grid: pd.DatetimeIndex) -> tuple[pd.Series, dict]:
    pos = {d: i for i, d in enumerate(grid)}
    rows, cols, vals, rhs, kinds, dates = [], [], [], [], [], []

    def add(coefs, value, kind, date):
        r = len(rhs)
        for c, v in coefs:
            rows.append(r)
            cols.append(c)
            vals.append(v)
        rhs.append(value)
        kinds.append(kind)
        dates.append(date)

    for t in grid:
        if t > BASE_MONTH:
            mom = g["mom"].get(t, np.nan)
            if pd.notna(mom):
                add([(pos[t], 1.0), (pos[t - pd.DateOffset(months=1)], -1.0)],
                    np.log(1 + mom / 100.0), "mom", t)
    for t in grid:
        yoy = g["yoy"].get(t, np.nan)
        if pd.notna(yoy) and (t - pd.DateOffset(years=1)) in pos:
            add([(pos[t], 1.0), (pos[t - pd.DateOffset(years=1)], -1.0)],
                np.log(1 + yoy / 100.0), "yoy", t)
    add([(pos[BASE_MONTH], W_ANCHOR)], 0.0, "anchor", BASE_MONTH)

    A = sparse.csr_matrix((vals, (rows, cols)), shape=(len(rhs), len(grid)))
    b = np.array(rhs)
    sol = lsqr(A, b, atol=1e-10, btol=1e-10, iter_lim=5000)
    x = sol[0]
    fitted = np.exp(x) * 100.0

    resid = A @ x - b
    diag = pd.DataFrame({"kind": kinds, "date": dates, "resid_pp": (np.exp(np.abs(resid)) - 1) * 100})
    diag["kind"] = pd.Categorical(diag["kind"], ["mom", "yoy", "anchor"])
    return pd.Series(fitted, index=grid), diag


def build_indices(long: pd.DataFrame, method: str = "reconciled") -> tuple[pd.DataFrame, pd.DataFrame]:
    grid = month_grid()
    cols, diags = {}, []
    for code, g in long.groupby("sector_code"):
        g = g.set_index("date").sort_index()
        if method == "chain":
            idx = chain_index(g, grid)
        else:
            idx, diag = reconciled_index(g, grid)
            diag["sector_code"] = code
            diags.append(diag)
        cols[code] = idx
    out = pd.DataFrame(cols)
    out.index.name = "date"
    return out, (pd.concat(diags) if diags else pd.DataFrame())


def load_macro() -> pd.DataFrame:
    frames = {}
    for f in sorted(os.listdir(MACRO_DIR)):
        if f.endswith(".csv"):
            s = pd.read_csv(os.path.join(MACRO_DIR, f), parse_dates=["date"]).set_index("date")["value"]
            frames[f[:-4]] = s
    return pd.DataFrame(frames).sort_index()


def fetch_aggregates() -> pd.DataFrame:
    dest = os.path.join(PROC, "epay_aggregate_monthly.csv")
    if os.path.exists(dest):
        df = pd.read_csv(dest, parse_dates=["date"]).set_index("date")
        df.index = pd.to_datetime(df.index)
        return df
    rows = dsec_api.fetch_values([68898, 68899], period="M", num=60)
    food = dict(dsec_api.to_series(rows.get(68898, [])))
    retail = dict(dsec_api.to_series(rows.get(68899, [])))
    df = pd.DataFrame({"epay_food_total_mop_mn": pd.Series(food),
                       "epay_retail_total_mop_mn": pd.Series(retail)}).sort_index()
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df.reset_index().to_csv(dest, index=False, encoding="utf-8-sig")
    return df


def main(method: str = os.environ.get("INDEX_METHOD", "reconciled")) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    long = load_epay_long()
    idx, diag = build_indices(long, method)
    meta = long.groupby("sector_code")[["sector", "group"]].first()

    macro = load_macro()
    agg = fetch_aggregates()

    wide = idx.join(macro, how="left").join(agg, how="left").reindex(month_grid())
    wide["year"] = wide.index.year
    wide["month"] = wide.index.month
    wide["overnight_share"] = wide["visitors_overnight"] / wide["visitors_total"]
    wide["package_share"] = wide["visitors_package"] / wide["visitors_total"]
    wide["visitors_yoy"] = wide["visitors_total"].pct_change(12) * 100
    wide["cars_yoy"] = wide["cross_border_cars"].pct_change(12) * 100
    wide["cpi_rel"] = wide["cpi_index"] / wide["cpi_index"].loc[BASE_MONTH]

    for col in idx.columns:
        wide[f"{col}_real"] = wide[col] / wide["cpi_rel"]

    tidy = wide[idx.columns].stack().rename("epay_index").reset_index()
    tidy.columns = ["date", "sector_code", "epay_index"]
    tidy = tidy.merge(meta.reset_index(), on="sector_code", how="left")
    tidy = tidy.merge(long[["date", "sector_code", "mom", "yoy", "cum_change"]],
                      on=["date", "sector_code"], how="left")
    extra = [c for c in wide.columns if c not in idx.columns]
    tidy = tidy.merge(wide[extra], left_on="date", right_index=True, how="left")
    tidy = tidy.sort_values(["sector_code", "date"]).reset_index(drop=True)

    wide.to_csv(os.path.join(PROC, "epay_panel_wide.csv"), encoding="utf-8-sig")
    wide[[c for c in wide.columns if c in macro.columns or c in agg.columns]].to_csv(
        os.path.join(PROC, "macro_monthly.csv"), encoding="utf-8-sig")
    tidy.to_csv(os.path.join(PROC, "panel_monthly.csv"), index=False, encoding="utf-8-sig")
    if not diag.empty:
        diag.groupby(["sector_code", "kind"])["resid_pp"].agg(["mean", "max", "count"]).to_csv(
            os.path.join(PROC, "index_fit_diagnostics.csv"), encoding="utf-8-sig")

    print(f"method={method}  rows={len(tidy)}  sectors={tidy.sector_code.nunique()}  "
          f"window={tidy.date.min().date()}..{tidy.date.max().date()}")

    rows = []
    for code, g in tidy.groupby("sector_code"):
        g = g.set_index("date")["epay_index"]
        ytd = (g.loc["2026-01-01":"2026-10-01"].sum() / g.loc["2025-01-01":"2025-10-01"].sum() - 1) * 100
        pub = tidy[(tidy.sector_code == code) & (tidy.date == END)]["cum_change"].iloc[0]
        rows.append((code, ytd, pub, ytd - pub))
    cmp = pd.DataFrame(rows, columns=["code", "index_ytd", "published_ytd", "diff"])
    print("\nYTD 2026: reconstructed vs published cumulative change")
    print(cmp.round(1).to_string(index=False))
    print(f"mean|diff| = {cmp['diff'].abs().mean():.2f} pp, max|diff| = {cmp['diff'].abs().max():.2f} pp")
    if not diag.empty:
        print("\nfit residuals (pp):")
        print(diag.groupby("kind")["resid_pp"].agg(["mean", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
