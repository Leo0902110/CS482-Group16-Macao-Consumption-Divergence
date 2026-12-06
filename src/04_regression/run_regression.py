"""
Module 4: Statistical Modeling & Driver Attribution (CS482 Group 16)
--------------------------------------------------------------------
Author: Yang Lining (109766)
RQ2: Do rising same-day visitor share and cross-border vehicle traffic
     exert statistically different marginal elasticities across Macao's
     food & retail sub-sector camps?
RQ3: Are micro sub-sector e-payment trends consistent with official
     quarterly macro indicators (retail sales, visitor per-capita
     spending, gaming revenue)?

Pipeline:
1. Load Module 1 processed panel (epayment_panel_long.csv,
   epayment_real_index_wide.csv, macro_quarterly_master.csv) and
   Module 3 cluster assignments (tab1_cluster_assignments.csv).
2. Fit log-linear OLS with Newey-West (HAC, maxlags=3) robust standard
   errors and standardized Ridge regression (5-fold expanding-window
   TimeSeriesSplit CV) across:
     - 4 Cluster-mean indices (C1..C4)
     - 2 Sector totals (food_total, retail_total)
     - All 15 individual sub-sectors (highlighting 7 core representatives)
3. Conduct 3 robustness checks:
     - R1: 2025-01..2026-10 window (drop 2024 backcast, n=22)
     - R2: Nominal index + log(CPI) explicit price control (n=34)
     - R3: Adding log(outbound_residents_total) (n=34)
4. Perform quarterly macro-micro cross-validation (2024-Q1..2026-Q3, n=11).
5. Export structured tables (including residuals for Module 5 handoff)
   to outputs/tables/ and 300-DPI CN/EN figures to outputs/figures/.

Run:
    python src/04_regression/run_regression.py
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "04_processed"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"

PANEL_FILE = PROCESSED_DIR / "epayment_panel_long.csv"
WIDE_REAL_FILE = PROCESSED_DIR / "epayment_real_index_wide.csv"
WIDE_NOMINAL_FILE = PROCESSED_DIR / "epayment_nominal_index_wide.csv"
MACRO_Q_FILE = PROCESSED_DIR / "macro_quarterly_master.csv"
CLUSTER_FILE = TABLES_DIR / "tab1_cluster_assignments.csv"

CORE_FEATURES = [
    "sameday_share_pct",
    "log_hotel_guests",
    "log_cb_vehicles",
    "is_cny_month",
    "is_golden_week",
    "is_summer_peak",
]

FEATURE_LABELS = {
    "sameday_share_pct": ("不过夜旅客占比 (+1pp)", "Same-Day Share (+1 pp)"),
    "log_hotel_guests": ("酒店住客数 (对数弹性)", "Hotel Guests (Log Elasticity)"),
    "log_cb_vehicles": ("跨境汽车流量 (对数弹性)", "Cross-Border Vehicles (Log Elasticity)"),
    "is_cny_month": ("春节月哑变量", "CNY Month Dummy"),
    "is_golden_week": ("黄金周哑变量 (5/10月)", "Golden Week Dummy (May/Oct)"),
    "is_summer_peak": ("暑期旺季哑变量 (7/8月)", "Summer Peak Dummy (Jul/Aug)"),
    "log_cpi": ("CPI 指数 (对数)", "CPI (Log)"),
    "log_outbound_res": ("居民外游总数 (对数)", "Outbound Residents (Log)"),
}

# Core representatives spanning all clusters from Module 3
REPRESENTATIVE_TARGETS = [
    ("C1_mean", "阵营1均值：旅客高弹性增长型", "C1 Mean: Tourism-Elastic Growth", 1),
    ("retail_cosmetics", "化妆品及卫生用品 [C1]", "Cosmetics & Sanitary [C1]", 1),
    ("retail_watches_jewellery", "钟表及珠宝 [C1]", "Watches & Jewellery [C1]", 1),
    ("C2_mean", "阵营2均值：本地刚需稳健型", "C2 Mean: Local-Demand Resilient", 2),
    ("food_cha_chaan_teng", "茶餐厅及粥面店 [C2]", "Cafe, Congee & Noodle [C2]", 2),
    ("retail_pharmacy", "药房 [C2]", "Pharmacy [C2]", 2),
    ("C3_mean", "阵营3均值：结构承压型", "C3 Mean: Structurally Pressured", 3),
    ("food_chinese", "中式酒楼饭店 [C3]", "Chinese Restaurant [C3]", 3),
    ("retail_dept_store", "百货 [C3]", "Department Store [C3]", 3),
    ("food_fast_food", "快餐店 [C3]", "Fast-food Restaurant [C3]", 3),
    ("retail_footwear", "鞋类 [C4 极端子类]", "Footwear [C4 Extreme]", 4),
]

CLUSTER_COLORS = {
    1: "#d62728",  # Red - Tourism-Elastic Growth
    2: "#2ca02c",  # Green - Local-Demand Resilient
    3: "#1f77b4",  # Blue - Structurally Pressured
    4: "#9467bd",  # Purple - Deep Contraction
}


# ---------------------------------------------------------------------------
# Font & Plot Configuration
# ---------------------------------------------------------------------------
def configure_fonts(lang: str) -> None:
    """Register CJK fonts if present on Linux/macOS/Windows and set style."""
    if lang == "cn":
        detected = []
        candidate_paths = [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        ]
        for p in candidate_paths:
            if Path(p).exists():
                try:
                    fm.fontManager.addfont(p)
                    name = fm.FontProperties(fname=p).get_name()
                    if name and name not in detected:
                        detected.append(name)
                except Exception:
                    pass
        plt.rcParams["font.sans-serif"] = detected + [
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "Noto Sans CJK JP",
            "DejaVu Sans",
        ]
    else:
        plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# Statistical Modeling Core (Exact NumPy / SciPy Implementation)
# ---------------------------------------------------------------------------
def fit_ols_hac(y: np.ndarray, X_df: pd.DataFrame, maxlags: int = 3) -> Dict[str, object]:
    """
    Fit OLS and compute Newey-West (HAC) heteroskedasticity- and
    autocorrelation-consistent standard errors (Bartlett kernel,
    finite-sample adjustment n / (n - k)).
    """
    n = len(y)
    X = np.column_stack([np.ones(n), X_df.values.astype(float)])
    names = ["const"] + list(X_df.columns)
    k = X.shape[1]

    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    yhat = X @ beta
    resid = y - yhat

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k)
    rmse = float(np.sqrt(ss_res / n))

    # Newey-West HAC meat matrix
    S = np.zeros((k, k))
    for t in range(n):
        S += (resid[t] ** 2) * np.outer(X[t], X[t])
    for lag in range(1, maxlags + 1):
        w = 1.0 - lag / (maxlags + 1.0)
        Gamma = np.zeros((k, k))
        for t in range(lag, n):
            Gamma += resid[t] * resid[t - lag] * np.outer(X[t], X[t - lag])
        S += w * (Gamma + Gamma.T)

    cov_hac = (n / (n - k)) * (XtX_inv @ S @ XtX_inv)
    se_hac = np.sqrt(np.diag(cov_hac))

    # Classical OLS SE for reference
    sigma2 = ss_res / (n - k)
    se_ols = np.sqrt(np.diag(sigma2 * XtX_inv))

    df_resid = n - k
    t_vals = beta / se_hac
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_vals), df=df_resid))
    t_crit = float(stats.t.ppf(0.975, df=df_resid))
    ci_low = beta - t_crit * se_hac
    ci_high = beta + t_crit * se_hac

    dw = float(np.sum(np.diff(resid) ** 2) / ss_res)
    shapiro_stat, shapiro_p = stats.shapiro(resid)

    return {
        "n": n,
        "k": k,
        "df_resid": df_resid,
        "names": names,
        "beta": beta,
        "se_hac": se_hac,
        "se_ols": se_ols,
        "t": t_vals,
        "p": p_vals,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "r2": r2,
        "adj_r2": adj_r2,
        "rmse": rmse,
        "dw": dw,
        "shapiro_p": float(shapiro_p),
        "yhat": yhat,
        "resid": resid,
    }


def compute_vifs(X_df: pd.DataFrame) -> Dict[str, float]:
    """Compute Variance Inflation Factors for all predictors."""
    X = X_df.values.astype(float)
    vifs: Dict[str, float] = {}
    for i, col in enumerate(X_df.columns):
        y_i = X[:, i]
        X_other = np.column_stack([np.ones(len(X)), np.delete(X, i, axis=1)])
        b = np.linalg.lstsq(X_other, y_i, rcond=None)[0]
        ss_res = np.sum((y_i - X_other @ b) ** 2)
        ss_tot = np.sum((y_i - np.mean(y_i)) ** 2)
        r2_i = 1.0 - ss_res / ss_tot
        vifs[col] = round(float(1.0 / max(1.0 - r2_i, 1e-12)), 3)
    return vifs


def fit_ridge_tscv(
    y: np.ndarray, X_df: pd.DataFrame, n_splits: int = 5
) -> Dict[str, object]:
    """
    Standardized Ridge regression with expanding-window TimeSeriesSplit CV
    to select L2 penalty alpha across logspace(-2, 3, 60).
    """
    Xv = X_df.values.astype(float)
    n, p = Xv.shape
    alphas = np.logspace(-2, 3, 60)

    test_size = max(2, n // (n_splits + 1))
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_splits):
        train_end = n - (n_splits - i) * test_size
        val_end = train_end + test_size
        if train_end >= p + 2:
            splits.append((np.arange(0, train_end), np.arange(train_end, val_end)))

    best_alpha = 1.0
    best_mse = np.inf
    for a in alphas:
        fold_mses = []
        for tr, va in splits:
            mu = Xv[tr].mean(axis=0)
            sd = Xv[tr].std(axis=0)
            sd[sd == 0] = 1.0
            Xtr = (Xv[tr] - mu) / sd
            Xva = (Xv[va] - mu) / sd
            ymu = y[tr].mean()
            w = np.linalg.solve(Xtr.T @ Xtr + a * np.eye(p), Xtr.T @ (y[tr] - ymu))
            pred = ymu + Xva @ w
            fold_mses.append(float(np.mean((y[va] - pred) ** 2)))
        mean_mse = float(np.mean(fold_mses))
        if mean_mse < best_mse:
            best_mse = mean_mse
            best_alpha = float(a)

    # Also compute OLS expanding-window CV RMSE for direct comparison
    ols_fold_mses = []
    for tr, va in splits:
        Xtr_c = np.column_stack([np.ones(len(tr)), Xv[tr]])
        Xva_c = np.column_stack([np.ones(len(va)), Xv[va]])
        b_tr = np.linalg.lstsq(Xtr_c, y[tr], rcond=None)[0]
        ols_fold_mses.append(float(np.mean((y[va] - Xva_c @ b_tr) ** 2)))
    ols_cv_rmse = float(np.sqrt(np.mean(ols_fold_mses)))

    # Final refit on full sample
    mu = Xv.mean(axis=0)
    sd = Xv.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = (Xv - mu) / sd
    ymu = float(y.mean())
    w_std = np.linalg.solve(Xs.T @ Xs + best_alpha * np.eye(p), Xs.T @ (y - ymu))
    w_orig = w_std / sd
    yhat = ymu + Xs @ w_std
    resid = y - yhat
    r2 = 1.0 - float(np.sum(resid ** 2)) / float(np.sum((y - ymu) ** 2))

    return {
        "best_alpha": best_alpha,
        "w_std": w_std,
        "w_orig": w_orig,
        "cv_rmse": float(np.sqrt(best_mse)),
        "ols_cv_rmse": ols_cv_rmse,
        "r2": r2,
        "yhat": yhat,
        "resid": resid,
    }


# ---------------------------------------------------------------------------
# Data Loading & Design Matrix
# ---------------------------------------------------------------------------
def load_modeling_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel = pd.read_csv(PANEL_FILE, encoding="utf-8-sig")
    wide_real = pd.read_csv(WIDE_REAL_FILE, encoding="utf-8-sig").sort_values("year_month").reset_index(drop=True)
    wide_nom = pd.read_csv(WIDE_NOMINAL_FILE, encoding="utf-8-sig").sort_values("year_month").reset_index(drop=True)
    macro_q = pd.read_csv(MACRO_Q_FILE, encoding="utf-8-sig").sort_values("year_quarter").reset_index(drop=True)
    assign = pd.read_csv(CLUSTER_FILE, encoding="utf-8-sig")

    # Add cluster-mean series to wide_real & wide_nom
    for cid in sorted(assign["cluster_id"].unique()):
        members = assign[assign["cluster_id"] == cid]["industry_code"].tolist()
        wide_real[f"C{cid}_mean"] = wide_real[members].mean(axis=1)
        wide_nom[f"C{cid}_mean"] = wide_nom[members].mean(axis=1)

    return panel, wide_real, wide_nom, macro_q, assign


def build_design_matrix(panel: pd.DataFrame) -> pd.DataFrame:
    m = panel[panel["industry_code"] == "food_chinese"].sort_values("year_month").reset_index(drop=True)
    X_all = pd.DataFrame(
        {
            "year_month": m["year_month"],
            "year": m["year"],
            "month": m["month"],
            "sameday_share_pct": m["sameday_share_pct"].astype(float),
            "log_hotel_guests": np.log(m["hotel_guests"].astype(float)),
            "log_cb_vehicles": np.log(m["cross_border_vehicles"].astype(float)),
            "log_cpi": np.log(m["cpi"].astype(float)),
            "log_outbound_res": np.log(m["outbound_residents_total"].astype(float)),
            "is_cny_month": m["is_cny_month"].astype(float),
            "is_golden_week": m["is_golden_week"].astype(float),
            "is_summer_peak": m["is_summer_peak"].astype(float),
        }
    )
    return X_all


def sig_stars(p: float) -> str:
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


# ---------------------------------------------------------------------------
# Analysis Pipelines
# ---------------------------------------------------------------------------
def run_primary_models(
    wide_real: pd.DataFrame,
    X_all: pd.DataFrame,
    assign: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit primary OLS (HAC) + Ridge models for representatives and all 15 sub-sectors."""
    X_core = X_all[CORE_FEATURES]

    # 1. Core representative targets (detailed long table: target x predictor)
    detail_rows: List[Dict[str, object]] = []
    resid_frames: List[pd.DataFrame] = []

    for code, label_cn, label_en, cid in REPRESENTATIVE_TARGETS:
        y = np.log(wide_real[code].values.astype(float))
        ols = fit_ols_hac(y, X_core, maxlags=3)
        ridge = fit_ridge_tscv(y, X_core, n_splits=5)

        for j, feat in enumerate(CORE_FEATURES):
            idx = j + 1  # skip const
            detail_rows.append(
                {
                    "target_code": code,
                    "target_cn": label_cn,
                    "target_en": label_en,
                    "cluster_id": cid,
                    "feature": feat,
                    "feature_cn": FEATURE_LABELS[feat][0],
                    "feature_en": FEATURE_LABELS[feat][1],
                    "ols_beta": round(float(ols["beta"][idx]), 4),
                    "ols_se_hac": round(float(ols["se_hac"][idx]), 4),
                    "ols_t": round(float(ols["t"][idx]), 3),
                    "ols_p": round(float(ols["p"][idx]), 4),
                    "sig": sig_stars(float(ols["p"][idx])),
                    "ci_low_95": round(float(ols["ci_low"][idx]), 4),
                    "ci_high_95": round(float(ols["ci_high"][idx]), 4),
                    "ridge_beta_orig": round(float(ridge["w_orig"][j]), 4),
                    "ridge_beta_std": round(float(ridge["w_std"][j]), 4),
                    "ols_r2": round(float(ols["r2"]), 3),
                    "ols_adj_r2": round(float(ols["adj_r2"]), 3),
                    "ols_dw": round(float(ols["dw"]), 3),
                    "ols_shapiro_p": round(float(ols["shapiro_p"]), 4),
                    "ols_cv_rmse": round(float(ridge["ols_cv_rmse"]), 4),
                    "ridge_alpha": round(float(ridge["best_alpha"]), 3),
                    "ridge_r2": round(float(ridge["r2"]), 3),
                    "ridge_cv_rmse": round(float(ridge["cv_rmse"]), 4),
                }
            )

        resid_frames.append(
            pd.DataFrame(
                {
                    "year_month": X_all["year_month"],
                    "target_code": code,
                    "target_cn": label_cn,
                    "y_log_real": np.round(y, 5),
                    "ols_yhat": np.round(ols["yhat"], 5),
                    "ols_resid": np.round(ols["resid"], 5),
                    "ridge_yhat": np.round(ridge["yhat"], 5),
                    "ridge_resid": np.round(ridge["resid"], 5),
                }
            )
        )

    tab4_detail = pd.DataFrame(detail_rows)
    m4_residuals = pd.concat(resid_frames, ignore_index=True)

    # 2. All 15 sub-sectors + 2 totals + 4 cluster means compact summary table
    all_targets: List[Tuple[str, str, str, str]] = [
        ("C1_mean", "阵营1均值（旅客高弹性）", "C1 Mean (Tourism-Elastic)", "C1"),
        ("C2_mean", "阵营2均值（本地刚需）", "C2 Mean (Local-Resilient)", "C2"),
        ("C3_mean", "阵营3均值（结构承压）", "C3 Mean (Structurally Pressured)", "C3"),
        ("C4_mean", "阵营4均值（深度收缩）", "C4 Mean (Deep Contraction)", "C4"),
        ("retail_total", "零售业（总计）", "Retail Trade Total", "Total"),
        ("food_total", "饮食业（总计）", "Restaurants Total", "Total"),
    ]
    for _, row in assign.iterrows():
        all_targets.append(
            (
                row["industry_code"],
                row["industry_cn"],
                row["industry_en"],
                f"C{int(row['cluster_id'])}",
            )
        )

    summary_rows: List[Dict[str, object]] = []
    for code, name_cn, name_en, grp in all_targets:
        y = np.log(wide_real[code].values.astype(float))
        ols = fit_ols_hac(y, X_core, maxlags=3)
        ridge = fit_ridge_tscv(y, X_core, n_splits=5)
        summary_rows.append(
            {
                "group": grp,
                "target_code": code,
                "target_cn": name_cn,
                "target_en": name_en,
                "ols_sameday_share": round(float(ols["beta"][1]), 4),
                "p_sameday_share": round(float(ols["p"][1]), 4),
                "ridge_sameday_share": round(float(ridge["w_orig"][0]), 4),
                "ols_hotel_guests": round(float(ols["beta"][2]), 4),
                "p_hotel_guests": round(float(ols["p"][2]), 4),
                "ridge_hotel_guests": round(float(ridge["w_orig"][1]), 4),
                "ols_cb_vehicles": round(float(ols["beta"][3]), 4),
                "p_cb_vehicles": round(float(ols["p"][3]), 4),
                "ridge_cb_vehicles": round(float(ridge["w_orig"][2]), 4),
                "ols_r2": round(float(ols["r2"]), 3),
                "ols_adj_r2": round(float(ols["adj_r2"]), 3),
                "ols_dw": round(float(ols["dw"]), 3),
                "ols_cv_rmse": round(float(ridge["ols_cv_rmse"]), 4),
                "ridge_cv_rmse": round(float(ridge["cv_rmse"]), 4),
                "ridge_alpha": round(float(ridge["best_alpha"]), 2),
            }
        )

    tab5_all15 = pd.DataFrame(summary_rows)
    return tab4_detail, tab5_all15, m4_residuals


def run_robustness_checks(
    wide_real: pd.DataFrame, wide_nom: pd.DataFrame, X_all: pd.DataFrame
) -> pd.DataFrame:
    """Run 3 robustness checks on cluster means & key representative sub-sectors."""
    focus = [
        ("C1_mean", "阵营1均值（旅客高弹性）"),
        ("C2_mean", "阵营2均值（本地刚需）"),
        ("C3_mean", "阵营3均值（结构承压）"),
        ("retail_cosmetics", "化妆品及卫生用品"),
        ("food_cha_chaan_teng", "茶餐厅及粥面店"),
        ("food_chinese", "中式酒楼饭店"),
        ("retail_dept_store", "百货"),
    ]

    specs = [
        ("Primary (Real, 2024-01~2026-10, n=34)", "real", "2024-01", CORE_FEATURES),
        ("R1: Drop 2024 Backcast (Real, 2025-01~2026-10, n=22)", "real", "2025-01", CORE_FEATURES),
        ("R2: Nominal Index + log(CPI) (n=34)", "nominal", "2024-01", CORE_FEATURES + ["log_cpi"]),
        ("R3: Add log(Outbound Residents) (n=34)", "real", "2024-01", CORE_FEATURES + ["log_outbound_res"]),
    ]

    rows: List[Dict[str, object]] = []
    for spec_name, idx_type, start_ym, feats in specs:
        mask = X_all["year_month"] >= start_ym
        X_sub = X_all.loc[mask, feats].reset_index(drop=True)
        w_df = wide_real if idx_type == "real" else wide_nom
        vifs = compute_vifs(X_sub)
        max_vif = max(vifs.values())

        for code, cn in focus:
            y = np.log(w_df.loc[mask, code].values.astype(float))
            ols = fit_ols_hac(y, X_sub, maxlags=3)
            rows.append(
                {
                    "spec": spec_name,
                    "n": int(ols["n"]),
                    "max_vif": round(max_vif, 2),
                    "target_code": code,
                    "target_cn": cn,
                    "beta_sameday_share": round(float(ols["beta"][1]), 4),
                    "p_sameday_share": round(float(ols["p"][1]), 4),
                    "beta_hotel_guests": round(float(ols["beta"][2]), 4),
                    "p_hotel_guests": round(float(ols["p"][2]), 4),
                    "beta_cb_vehicles": round(float(ols["beta"][3]), 4),
                    "p_cb_vehicles": round(float(ols["p"][3]), 4),
                    "r2": round(float(ols["r2"]), 3),
                    "adj_r2": round(float(ols["adj_r2"]), 3),
                }
            )
    return pd.DataFrame(rows)


def run_quarterly_macro_validation(
    panel: pd.DataFrame, macro_q: pd.DataFrame, assign: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-validate quarterly-averaged micro e-payment indices against DSEC quarterly macro series."""
    p = panel.copy()
    p["year_quarter"] = p["year"].astype(str) + "-Q" + p["quarter"].astype(str)
    q_epay = (
        p[p["year_quarter"] <= "2026-Q3"]
        .groupby(["year_quarter", "industry_code"])["real_index"]
        .mean()
        .unstack()
    )
    for cid in [1, 2, 3]:
        members = assign[assign["cluster_id"] == cid]["industry_code"].tolist()
        q_epay[f"C{cid}_mean"] = q_epay[members].mean(axis=1)

    q_merged = macro_q[macro_q["year"] >= 2024].merge(q_epay, on="year_quarter", how="inner")

    targets = [
        ("retail_total", "零售业（总计）", "Retail Trade Total"),
        ("food_total", "饮食业（总计）", "Restaurants Total"),
        ("C1_mean", "阵营1均值（旅客高弹性）", "C1 Mean (Tourism-Elastic)"),
        ("C2_mean", "阵营2均值（本地刚需）", "C2 Mean (Local-Resilient)"),
        ("C3_mean", "阵营3均值（结构承压）", "C3 Mean (Structurally Pressured)"),
        ("retail_cosmetics", "化妆品及卫生用品", "Cosmetics & Sanitary"),
        ("retail_watches_jewellery", "钟表及珠宝", "Watches & Jewellery"),
        ("food_cha_chaan_teng", "茶餐厅及粥面店", "Cafe, Congee & Noodle"),
        ("food_chinese", "中式酒楼饭店", "Chinese Restaurant"),
        ("retail_dept_store", "百货", "Department Store"),
    ]

    macro_cols = [
        ("retail_sales_mop_mn", "retail_sales"),
        ("visitor_per_capita_spending", "per_capita_spend"),
        ("overnight_visitor_spending", "overnight_spend"),
        ("sameday_visitor_spending", "sameday_spend"),
        ("visitor_shopping_spending", "shopping_spend"),
        ("gaming_revenue_mop_mn", "gaming_rev"),
    ]

    val_rows: List[Dict[str, object]] = []
    for code, cn, en in targets:
        row: Dict[str, object] = {
            "target_code": code,
            "target_cn": cn,
            "target_en": en,
            "n_quarters": len(q_merged),
        }
        for mcol, short_name in macro_cols:
            r, pval = stats.pearsonr(q_merged[code], q_merged[mcol])
            row[f"r_{short_name}"] = round(float(r), 3)
            row[f"p_{short_name}"] = round(float(pval), 4)
        val_rows.append(row)

    return pd.DataFrame(val_rows), q_merged


# ---------------------------------------------------------------------------
# Publication-Grade Figures (300 DPI, CN + EN)
# ---------------------------------------------------------------------------
def plot_elasticity_forest(tab4: pd.DataFrame, out_path: Path, lang: str) -> None:
    """3-panel forest plot comparing OLS (95% HAC CI) vs. Ridge point estimates."""
    configure_fonts(lang)
    is_en = lang == "en"

    # Order targets top -> bottom
    order = [t[0] for t in REPRESENTATIVE_TARGETS]
    y_pos = np.arange(len(order))[::-1]
    label_map = {t[0]: (t[2] if is_en else t[1]) for t in REPRESENTATIVE_TARGETS}
    cid_map = {t[0]: t[3] for t in REPRESENTATIVE_TARGETS}

    panels = [
        (
            "sameday_share_pct",
            "(a) Same-Day Visitor Share\n(% Change per +1 pp)" if is_en else "(a) 不过夜旅客占比\n（每升 1 百分点对应的消费变动 %）",
            100.0,  # convert log-points to approx %
        ),
        (
            "log_hotel_guests",
            "(b) Hotel Guests\n(Log-Log Elasticity)" if is_en else "(b) 酒店住客数（过夜客群）\n（对数弹性：每增 1% 对应变动 %）",
            1.0,
        ),
        (
            "log_cb_vehicles",
            "(c) Cross-Border Vehicles\n(Log-Log Elasticity)" if is_en else "(c) 跨境汽车流量（“澳车北上”）\n（对数弹性：每增 1% 对应变动 %）",
            1.0,
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.8), sharey=True, dpi=300)

    for ax, (feat, title, scale) in zip(axes, panels):
        sub = tab4[tab4["feature"] == feat].set_index("target_code").loc[order]
        ax.axvline(0, color="#444444", linestyle="--", linewidth=1.1, zorder=1)

        # Subtle group dividers between clusters
        for sep_y in [7.5, 4.5, 0.5]:
            ax.axhline(sep_y, color="#dddddd", linestyle=":", linewidth=0.9, zorder=0)

        for y_i, code in zip(y_pos, order):
            row = sub.loc[code]
            cid = cid_map[code]
            color = CLUSTER_COLORS[cid]
            is_mean = code.endswith("_mean")

            b_ols = float(row["ols_beta"]) * scale
            lo = float(row["ci_low_95"]) * scale
            hi = float(row["ci_high_95"]) * scale
            b_ridge = float(row["ridge_beta_orig"]) * scale
            pval = float(row["ols_p"])

            # 95% HAC CI bar
            ax.plot([lo, hi], [y_i, y_i], color=color, linewidth=2.4 if is_mean else 1.5, alpha=0.85, zorder=2)
            ax.plot([lo, lo], [y_i - 0.12, y_i + 0.12], color=color, linewidth=1.2, alpha=0.85, zorder=2)
            ax.plot([hi, hi], [y_i - 0.12, y_i + 0.12], color=color, linewidth=1.2, alpha=0.85, zorder=2)

            # OLS point estimate (filled if p<0.05, hollow if n.s.)
            ax.scatter(
                b_ols,
                y_i,
                s=85 if is_mean else 55,
                marker="s" if is_mean else "o",
                facecolors=color if pval < 0.05 else "white",
                edgecolors=color,
                linewidths=1.6,
                zorder=4,
            )

            # Ridge point estimate (diamond)
            ax.scatter(
                b_ridge,
                y_i,
                s=45 if is_mean else 34,
                marker="D",
                facecolors="#ff7f0e",
                edgecolors="#222222",
                linewidths=0.6,
                zorder=5,
            )

        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.grid(axis="x", alpha=0.25)
        ax.tick_params(axis="x", labelsize=9)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([label_map[c] for c in order], fontsize=9.2)
    for tick_label, code in zip(axes[0].get_yticklabels(), order):
        if code.endswith("_mean"):
            tick_label.set_fontweight("bold")

    # Shared legend at bottom
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="gray", markerfacecolor="gray", markersize=7, linewidth=1.8, label="OLS (HAC 95% CI, p < 0.05)" if is_en else "OLS 弹性及 95% HAC 置信区间（实心 p < 0.05）"),
        plt.Line2D([0], [0], marker="o", color="gray", markerfacecolor="white", markersize=7, linewidth=1.5, label="OLS (n.s., p ≥ 0.05)" if is_en else "OLS 弹性（空心 p ≥ 0.05 不显著）"),
        plt.Line2D([0], [0], marker="s", color="gray", markerfacecolor="gray", markersize=7, linewidth=0, label="Cluster Mean Series" if is_en else "方形：阵营均值序列"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#ff7f0e", markeredgecolor="#222222", markersize=6.5, label="Ridge (TimeSeriesSplit CV)" if is_en else "菱形：Ridge 岭回归稳健估计"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2 if not is_en else 4,
        fontsize=8.8,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(
        "Driver Attribution Elasticities Across Sub-Sector Camps: OLS (HAC) vs. Ridge (2024.01–2026.10, n = 34)"
        if is_en
        else "澳门细分商业业态驱动归因弹性对比：OLS (HAC) 与 Ridge 岭回归（2024.01–2026.10，n = 34）",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_macro_quarterly_validation(
    q_merged: pd.DataFrame, val_df: pd.DataFrame, out_path: Path, lang: str
) -> None:
    """2-panel figure validating micro e-payment trends against DSEC quarterly macro indicators."""
    configure_fonts(lang)
    is_en = lang == "en"

    qs = q_merged["year_quarter"].tolist()
    x = np.arange(len(qs))
    r_ret = float(val_df.loc[val_df["target_code"] == "retail_total", "r_retail_sales"].iloc[0])
    p_ret = float(val_df.loc[val_df["target_code"] == "retail_total", "p_retail_sales"].iloc[0])
    r_shp = float(val_df.loc[val_df["target_code"] == "retail_total", "r_shopping_spend"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=300)

    # Panel A: Micro Retail E-Payment Index vs Official Quarterly Retail Sales + C1/C3 divergence
    ax1 = axes[0]
    l1 = ax1.plot(
        x,
        q_merged["retail_total"],
        color="#1f77b4",
        linewidth=2.5,
        marker="o",
        markersize=5,
        label="Retail E-Payment Real Index (Left)" if is_en else "零售业电子支付实际指数（左轴）",
    )
    l2 = ax1.plot(
        x,
        q_merged["C1_mean"],
        color="#d62728",
        linewidth=1.8,
        linestyle="--",
        marker="^",
        markersize=4,
        label="C1 Tourism-Elastic Mean (Left)" if is_en else "阵营1（美妆/钟表珠宝）均值（左轴）",
    )
    l3 = ax1.plot(
        x,
        q_merged["C3_mean"],
        color="#7f7f7f",
        linewidth=1.8,
        linestyle=":",
        marker="v",
        markersize=4,
        label="C3 Structurally Pressured Mean (Left)" if is_en else "阵营3（酒楼/百货等）均值（左轴）",
    )
    ax1.set_ylabel("Quarterly Avg Real E-Payment Index" if is_en else "季度平均实际电子支付指数（2025-01=100）", fontsize=9.5)
    ax1.set_ylim(55, 165)
    ax1.set_xticks(x)
    ax1.set_xticklabels(qs, rotation=35, fontsize=8.5)
    ax1.grid(alpha=0.25)

    ax1_r = ax1.twinx()
    l4 = ax1_r.bar(
        x,
        q_merged["retail_sales_mop_mn"] / 1000.0,
        width=0.48,
        color="#aec7e8",
        alpha=0.45,
        edgecolor="#4c78a8",
        linewidth=0.8,
        label="Official Retail Sales (MOP Bn, Right)" if is_en else "DSEC 官方季度零售额（十亿澳门元，右轴）",
    )
    ax1_r.set_ylabel("Official Quarterly Retail Sales (MOP Bn)" if is_en else "官方季度零售业销售额（十亿澳门元）", fontsize=9.5, color="#4c78a8")
    ax1_r.tick_params(axis="y", labelcolor="#4c78a8")
    ax1_r.set_ylim(0, 28)

    ax1.set_title(
        f"(a) Micro E-Payment vs. Macro Retail Sales (r = {r_ret:.3f}, p < 0.001)"
        if is_en
        else f"(a) 微观电子支付与官方季度零售额印证（r = {r_ret:.3f}, p < 0.001）",
        fontsize=11,
        fontweight="bold",
    )
    ax1.text(
        0.03,
        0.05,
        (
            f"Retail Total vs. Macro Retail: r = {r_ret:.3f} (p = {p_ret:.4f})\nRetail Total vs. Shopping Spend: r = {r_shp:.3f}"
            if is_en
            else f"零售电子支付 vs 官方零售额：r = {r_ret:.3f} (p = {p_ret:.4f})\n零售电子支付 vs 旅客人均购物：r = {r_shp:.3f}"
        ),
        transform=ax1.transAxes,
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    handles1 = l1 + l2 + l3 + [l4]
    labels1 = [h.get_label() for h in handles1]
    ax1.legend(handles1, labels1, fontsize=7.8, loc="upper left", frameon=True)

    # Panel B: Overnight vs Same-Day Visitor Per-Capita Spending & Spending Ratio
    ax2 = axes[1]
    w = 0.36
    b1 = ax2.bar(
        x - w / 2,
        q_merged["overnight_visitor_spending"],
        width=w,
        color="#2ca02c",
        alpha=0.82,
        label="Overnight Visitor Spend (MOP, Left)" if is_en else "留宿旅客人均消费（澳门元，左轴）",
    )
    b2 = ax2.bar(
        x + w / 2,
        q_merged["sameday_visitor_spending"],
        width=w,
        color="#ff7f0e",
        alpha=0.85,
        label="Same-Day Visitor Spend (MOP, Left)" if is_en else "不过夜旅客人均消费（澳门元，左轴）",
    )
    ax2.set_ylabel("Per-Capita Spending (MOP)" if is_en else "旅客人均消费（澳门元）", fontsize=9.5)
    ax2.set_ylim(0, 5000)
    ax2.set_xticks(x)
    ax2.set_xticklabels(qs, rotation=35, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    ax2_r = ax2.twinx()
    l_ratio = ax2_r.plot(
        x,
        q_merged["overnight_to_sameday_spend_ratio"],
        color="#d62728",
        linewidth=2.2,
        marker="D",
        markersize=5,
        label="Overnight / Same-Day Ratio (×, Right)" if is_en else "留宿 / 不过夜消费倍数（倍，右轴）",
    )
    ax2_r.set_ylabel("Overnight / Same-Day Spending Multiple (×)" if is_en else "留宿 / 不过夜人均消费倍数（倍）", fontsize=9.5, color="#d62728")
    ax2_r.tick_params(axis="y", labelcolor="#d62728")
    ax2_r.set_ylim(2.5, 8.5)

    ax2.set_title(
        "(b) Structural Spending Gap: Overnight vs. Same-Day Visitors (4.0×–7.2×)"
        if is_en
        else "(b) 旅客结构消费鸿沟：留宿与不过夜人均消费相差 4.0–7.2 倍",
        fontsize=11,
        fontweight="bold",
    )

    handles2 = [b1, b2] + l_ratio
    labels2 = [h.get_label() for h in handles2]
    ax2.legend(handles2, labels2, fontsize=8.0, loc="upper right", frameon=True)

    fig.suptitle(
        "Macro-Micro Cross-Validation: Quarterly E-Payment Dynamics vs. DSEC Official Macro Series (2024-Q1–2026-Q3)"
        if is_en
        else "微观电子支付与宏观季度指标交叉印证（2024-Q1 至 2026-Q3，n = 11 季度）",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading processed panel, quarterly macro, and Module 3 clusters...")
    panel, wide_real, wide_nom, macro_q, assign = load_modeling_data()
    X_all = build_design_matrix(panel)
    core_vifs = compute_vifs(X_all[CORE_FEATURES])
    print(f"      Monthly sample: {len(X_all)} months ({X_all['year_month'].min()} ~ {X_all['year_month'].max()}).")
    print(f"      Core specification VIFs: {core_vifs}")

    print("[2/5] Fitting primary OLS (HAC) + Ridge (TimeSeriesSplit CV) models...")
    tab4_detail, tab5_all15, m4_residuals = run_primary_models(wide_real, X_all, assign)
    tab4_detail.to_csv(TABLES_DIR / "tab4_regression_ols_ridge.csv", index=False, encoding="utf-8-sig")
    tab5_all15.to_csv(TABLES_DIR / "tab5_all15_elasticities.csv", index=False, encoding="utf-8-sig")
    m4_residuals.to_csv(TABLES_DIR / "m4_residuals_for_m5.csv", index=False, encoding="utf-8-sig")

    print("[3/5] Running robustness checks (2025-only window, Nominal+CPI, +Outbound Residents)...")
    tab6_robust = run_robustness_checks(wide_real, wide_nom, X_all)
    tab6_robust.to_csv(TABLES_DIR / "tab6_robustness_checks.csv", index=False, encoding="utf-8-sig")

    print("[4/5] Running quarterly macro-micro cross-validation (2024-Q1 ~ 2026-Q3)...")
    tab7_macro, q_merged = run_quarterly_macro_validation(panel, macro_q, assign)
    tab7_macro.to_csv(TABLES_DIR / "tab7_quarterly_macro_validation.csv", index=False, encoding="utf-8-sig")

    print("[5/5] Generating publication-grade figures (300 DPI, CN & EN)...")
    plot_elasticity_forest(tab4_detail, FIGURES_DIR / "fig4_elasticity_forest.png", lang="cn")
    plot_elasticity_forest(tab4_detail, FIGURES_DIR / "fig4_elasticity_forest_en.png", lang="en")
    plot_macro_quarterly_validation(q_merged, tab7_macro, FIGURES_DIR / "fig5_macro_quarterly_validation.png", lang="cn")
    plot_macro_quarterly_validation(q_merged, tab7_macro, FIGURES_DIR / "fig5_macro_quarterly_validation_en.png", lang="en")

    print("\n=== Core Regression Summary (Cluster Means & Key Representatives) ===")
    cols_show = [
        "group", "target_cn",
        "ols_sameday_share", "p_sameday_share",
        "ols_hotel_guests", "p_hotel_guests",
        "ols_cb_vehicles", "p_cb_vehicles",
        "ols_r2", "ols_cv_rmse", "ridge_cv_rmse",
    ]
    print(tab5_all15.head(12)[cols_show].to_string(index=False))

    print("\n=== Quarterly Macro Cross-Validation (Top Rows) ===")
    print(
        tab7_macro[
            ["target_cn", "r_retail_sales", "p_retail_sales", "r_per_capita_spend", "r_shopping_spend", "r_gaming_rev"]
        ].to_string(index=False)
    )

    print("\nSaved tables:")
    for fname in [
        "tab4_regression_ols_ridge.csv",
        "tab5_all15_elasticities.csv",
        "tab6_robustness_checks.csv",
        "tab7_quarterly_macro_validation.csv",
        "m4_residuals_for_m5.csv",
    ]:
        print(f"  - {TABLES_DIR / fname}")
    print("Saved figures:")
    for stem in ["fig4_elasticity_forest", "fig5_macro_quarterly_validation"]:
        print(f"  - {FIGURES_DIR / (stem + '.png')} (+ _en.png)")


if __name__ == "__main__":
    main()
