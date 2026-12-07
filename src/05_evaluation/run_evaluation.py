"""
Module 5: Model Evaluation, Diagnostics & Robustness (CS482 Group 16)
---------------------------------------------------------------------
Author: Liu Fuzheng (1230025156)

Goal (course Step 6: Evaluation & Interpretation):
   Independently verify the Module 3 (clustering) and Module 4 (regression)
   results and produce a single, self-contained diagnostics bundle:

   A. Regression diagnostics (log-linear OLS, HAC-robust inference):
      - Per-predictor Variance Inflation Factors (collinearity)
      - Durbin-Watson statistic (residual autocorrelation)
      - Jarque-Bera + Shapiro-Wilk (residual normality) + Q-Q check
      - Breusch-Pagan / White-style heteroskedasticity test
      - Expanding-window TimeSeriesSplit rolling CV -> RMSE / MAE / MAPE
        for OLS vs standardized Ridge (out-of-sample generalisation)

   B. Clustering diagnostics:
      - Silhouette / Davies-Bouldin / Calinski-Harabasz across K = 2..8
        for both Ward (primary) and K-Means (sanity check)
      - Stability re-check via Adjusted Rand Index against
        (i) the 2025-01 onward window and (ii) K-Means

   Outputs:
      outputs/tables/tab8a_model_diagnostics.csv
      outputs/tables/tab8b_vif_by_predictor.csv
      outputs/tables/tab8c_cluster_quality_extended.csv
      outputs/figures/fig6_model_evaluation.png (+ _en.png)

Run:
    python src/05_evaluation/run_evaluation.py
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
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

warnings.filterwarnings("ignore")

# --- Optional statsmodels (used for VIF / Breusch-Pagan if available) --------
try:
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    HAS_SM = True
except Exception:  # pragma: no cover - fallback keeps the script runnable
    HAS_SM = False

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "04_processed"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"

PANEL_FILE = PROCESSED_DIR / "epayment_panel_long.csv"
WIDE_REAL_FILE = PROCESSED_DIR / "epayment_real_index_wide.csv"
CLUSTER_FILE = TABLES_DIR / "tab1_cluster_assignments.csv"

BASE_MONTH = "2025-01"
FULL_START = "2024-01"
OFFICIAL_START = "2025-01"

CORE_FEATURES = [
    "sameday_share_pct",
    "log_hotel_guests",
    "log_cb_vehicles",
    "is_cny_month",
    "is_golden_week",
    "is_summer_peak",
]

FEATURE_LABELS_CN = {
    "sameday_share_pct": "不过夜旅客占比",
    "log_hotel_guests": "酒店住客数 ln",
    "log_cb_vehicles": "跨境汽车流量 ln",
    "is_cny_month": "春节月哑变量",
    "is_golden_week": "黄金周哑变量",
    "is_summer_peak": "暑期哑变量",
}

# Same 11 representative targets as Module 4 (Section 3.3, Table 3-2)
REPRESENTATIVE_TARGETS: List[Tuple[str, str, str, int]] = [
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

CLUSTER_COLORS = {1: "#d62728", 2: "#2ca02c", 3: "#1f77b4", 4: "#9467bd"}


# ---------------------------------------------------------------------------
# Font configuration (Windows / macOS / Linux friendly)
# ---------------------------------------------------------------------------
def configure_fonts(lang: str) -> None:
    if lang == "cn":
        candidates = [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        ]
        for p in candidates:
            if Path(p).exists():
                try:
                    fm.fontManager.addfont(p)
                except Exception:
                    pass
        plt.rcParams["font.sans-serif"] = [
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "DejaVu Sans",
        ]
    else:
        plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# Data loading & design matrix (rebuilt independently from processed panel)
# ---------------------------------------------------------------------------
def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel = pd.read_csv(PANEL_FILE, encoding="utf-8-sig")
    wide_real = (
        pd.read_csv(WIDE_REAL_FILE, encoding="utf-8-sig")
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    assign = pd.read_csv(CLUSTER_FILE, encoding="utf-8-sig")

    # Reconstruct cluster-mean series independently
    for cid in sorted(assign["cluster_id"].unique()):
        members = assign[assign["cluster_id"] == cid]["industry_code"].tolist()
        wide_real[f"C{cid}_mean"] = wide_real[members].mean(axis=1)
    return panel, wide_real, assign


def build_design_matrix(panel: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the exact Module 4 design matrix from the processed panel."""
    m = (
        panel[panel["industry_code"] == "food_chinese"]
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    return pd.DataFrame(
        {
            "year_month": m["year_month"],
            "sameday_share_pct": m["sameday_share_pct"].astype(float),
            "log_hotel_guests": np.log(m["hotel_guests"].astype(float)),
            "log_cb_vehicles": np.log(m["cross_border_vehicles"].astype(float)),
            "is_cny_month": m["is_cny_month"].astype(float),
            "is_golden_week": m["is_golden_week"].astype(float),
            "is_summer_peak": m["is_summer_peak"].astype(float),
        }
    )


# ---------------------------------------------------------------------------
# Estimation core (OLs + HAC, and standardized Ridge)
# ---------------------------------------------------------------------------
def _ols_fit(y: np.ndarray, X: np.ndarray, maxlags: int = 3) -> Dict[str, object]:
    """OLS with Newey-West HAC standard errors + residual diagnostics."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    yhat = X @ beta
    resid = y - yhat

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k)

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

    df_resid = n - k
    t_vals = beta / se_hac
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_vals), df=df_resid))

    return {
        "beta": beta,
        "se_hac": se_hac,
        "t": t_vals,
        "p": p_vals,
        "r2": r2,
        "adj_r2": adj_r2,
        "yhat": yhat,
        "resid": resid,
        "df_resid": df_resid,
        "n": n,
        "k": k,
    }


def _compute_vifs(X_df: pd.DataFrame) -> Dict[str, float]:
    """VIF per predictor; uses statsmodels if available, else numpy fallback."""
    cols = list(X_df.columns)
    Xv = X_df.values.astype(float)
    if HAS_SM:
        Xc = np.column_stack([np.ones(len(Xv)), Xv])
        return {
            c: float(variance_inflation_factor(Xc, i + 1)) for i, c in enumerate(cols)
        }
    vifs: Dict[str, float] = {}
    for i, c in enumerate(cols):
        yi = Xv[:, i]
        Xo = np.column_stack([np.ones(len(Xv)), np.delete(Xv, i, axis=1)])
        b = np.linalg.lstsq(Xo, yi, rcond=None)[0]
        r2_i = 1.0 - np.sum((yi - Xo @ b) ** 2) / np.sum((yi - yi.mean()) ** 2)
        vifs[c] = float(1.0 / max(1.0 - r2_i, 1e-12))
    return vifs


def _make_splits(n: int, n_splits: int, p: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    test_size = max(2, n // (n_splits + 1))
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_splits):
        train_end = n - (n_splits - i) * test_size
        val_end = train_end + test_size
        if train_end >= p + 2:
            splits.append((np.arange(0, train_end), np.arange(train_end, val_end)))
    return splits


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """RMSE / MAE on log scale; MAPE on back-transformed real index (%)."""
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    idx_true = np.exp(y_true)
    idx_pred = np.exp(y_pred)
    mape = float(np.mean(np.abs(idx_pred - idx_true) / np.abs(idx_true)) * 100.0)
    return rmse, mae, mape


def tscv_evaluate(
    y: np.ndarray, X_df: pd.DataFrame, n_splits: int = 5
) -> Dict[str, object]:
    """Expanding-window TimeSeriesSplit CV for OLS and standardized Ridge."""
    Xv = X_df.values.astype(float)
    n, p = Xv.shape
    splits = _make_splits(n, n_splits, p)
    alphas = np.logspace(-2, 3, 60)

    # ---- OLS expanding-window CV ------------------------------------------
    o_t, o_p = [], []
    for tr, va in splits:
        Xtr = np.column_stack([np.ones(len(tr)), Xv[tr]])
        Xva = np.column_stack([np.ones(len(va)), Xv[va]])
        b = np.linalg.lstsq(Xtr, y[tr], rcond=None)[0]
        o_t.append(y[va])
        o_p.append(Xva @ b)
    ols_rmse, ols_mae, ols_mape = _metrics(np.concatenate(o_t), np.concatenate(o_p))

    # ---- Ridge: pick alpha by CV, then report the same-fold metrics --------
    best_alpha, best_mse = 1.0, np.inf
    best_t, best_p = None, None
    for a in alphas:
        fold_mse, preds, trues = [], [], []
        for tr, va in splits:
            mu, sd = Xv[tr].mean(0), Xv[tr].std(0)
            sd[sd == 0] = 1.0
            Xtr = (Xv[tr] - mu) / sd
            Xva = (Xv[va] - mu) / sd
            ymu = y[tr].mean()
            w = np.linalg.solve(Xtr.T @ Xtr + a * np.eye(p), Xtr.T @ (y[tr] - ymu))
            pred = ymu + Xva @ w
            fold_mse.append(np.mean((y[va] - pred) ** 2))
            preds.append(pred)
            trues.append(y[va])
        m = float(np.mean(fold_mse))
        if m < best_mse:
            best_mse, best_alpha = m, float(a)
            best_t, best_p = np.concatenate(trues), np.concatenate(preds)
    ridge_rmse, ridge_mae, ridge_mape = _metrics(best_t, best_p)

    return {
        "ols_cv_rmse": ols_rmse,
        "ols_cv_mae": ols_mae,
        "ols_cv_mape": ols_mape,
        "ridge_cv_rmse": ridge_rmse,
        "ridge_cv_mae": ridge_mae,
        "ridge_cv_mape": ridge_mape,
        "ridge_alpha": best_alpha,
    }


# ---------------------------------------------------------------------------
# A. Regression diagnostics bundle
# ---------------------------------------------------------------------------
def run_regression_diagnostics(
    wide_real: pd.DataFrame, X_all: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X_core = X_all[CORE_FEATURES].reset_index(drop=True)
    vifs = _compute_vifs(X_core)
    max_vif = max(vifs.values())

    vif_rows = [
        {
            "feature": f,
            "feature_cn": FEATURE_LABELS_CN.get(f, f),
            "vif": round(vifs[f], 3),
            "flag_gt5": bool(vifs[f] > 5.0),
            "flag_gt10": bool(vifs[f] > 10.0),
        }
        for f in CORE_FEATURES
    ]
    tab8b = pd.DataFrame(vif_rows)

    rows: List[Dict[str, object]] = []
    for code, cn, en, cid in REPRESENTATIVE_TARGETS:
        y = np.log(wide_real[code].values.astype(float))
        Xc = np.column_stack([np.ones(len(y)), X_core.values.astype(float)])
        fit = _ols_fit(y, Xc, maxlags=3)
        resid = np.asarray(fit["resid"])

        dw = float(np.sum(np.diff(resid) ** 2) / np.sum(resid ** 2))
        jb_stat, jb_p = stats.jarque_bera(resid)
        sh_stat, sh_p = stats.shapiro(resid)
        if HAS_SM:
            bp_lm, bp_p, bp_f, bp_fp = het_breuschpagan(resid, Xc)
        else:
            bp_lm = bp_p = np.nan

        cv = tscv_evaluate(y, X_core, n_splits=5)
        improvement = (
            1.0 - cv["ridge_cv_rmse"] / cv["ols_cv_rmse"]
            if cv["ols_cv_rmse"] > 0
            else 0.0
        )

        rows.append(
            {
                "cluster_id": cid,
                "target_code": code,
                "target_cn": cn,
                "target_en": en,
                "n": int(fit["n"]),
                "k": int(fit["k"]),
                "max_vif": round(max_vif, 3),
                "r2": round(float(fit["r2"]), 3),
                "adj_r2": round(float(fit["adj_r2"]), 3),
                "durbin_watson": round(dw, 3),
                "dw_ok_1p5_2p5": bool(1.5 <= dw <= 2.5),
                "jarque_bera_p": round(float(jb_p), 4),
                "shapiro_p": round(float(sh_p), 4),
                "resid_normal_5pct": bool(sh_p > 0.05),
                "breusch_pagan_p": round(float(bp_p), 4) if HAS_SM else np.nan,
                "homoskedastic_5pct": bool(bp_p > 0.05) if HAS_SM else None,
                "ols_cv_rmse": round(cv["ols_cv_rmse"], 4),
                "ols_cv_mae": round(cv["ols_cv_mae"], 4),
                "ols_cv_mape_pct": round(cv["ols_cv_mape"], 3),
                "ridge_alpha": round(cv["ridge_alpha"], 3),
                "ridge_cv_rmse": round(cv["ridge_cv_rmse"], 4),
                "ridge_cv_mae": round(cv["ridge_cv_mae"], 4),
                "ridge_cv_mape_pct": round(cv["ridge_cv_mape"], 3),
                "ridge_rmse_improve_pct": round(improvement * 100.0, 2),
            }
        )
    return pd.DataFrame(rows), tab8b


# ---------------------------------------------------------------------------
# B. Clustering quality & stability
# ---------------------------------------------------------------------------
def _cluster_quality(log_mat: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    n_labels = len(set(labels))
    if n_labels < 2 or n_labels >= len(labels):
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {
        "silhouette": float(silhouette_score(log_mat, labels)),
        "davies_bouldin": float(davies_bouldin_score(log_mat, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(log_mat, labels)),
    }


def run_clustering_diagnostics(
    wide_real: pd.DataFrame, assign: pd.DataFrame
) -> pd.DataFrame:
    members_all = assign["industry_code"].tolist()
    # Row = one industry, column = one month on log real index -> (15, T)
    log_mat = np.log(wide_real[members_all].values.astype(float)).T

    # Primary (Ward) labelling at each K for ARI reference
    Z_full = linkage(pdist(log_mat, metric="euclidean"), method="ward")
    ward_labels = {k: fcluster(Z_full, t=k, criterion="maxclust") for k in range(2, 9)}
    km_labels = {
        k: KMeans(n_clusters=k, n_init=25, random_state=42).fit_predict(log_mat)
        for k in range(2, 9)
    }

    # Stability: same methods on the 2025-01 onward window
    mask = (wide_real["year_month"] >= OFFICIAL_START).values
    log_mat_w = log_mat[:, mask]
    Z_w = linkage(pdist(log_mat_w, metric="euclidean"), method="ward")
    ward_w = {k: fcluster(Z_w, t=k, criterion="maxclust") for k in range(2, 9)}

    primary_k4 = ward_labels[4]
    rows: List[Dict[str, object]] = []
    for k in range(2, 9):
        q_ward = _cluster_quality(log_mat, ward_labels[k])
        q_km = _cluster_quality(log_mat, km_labels[k])
        rows.append(
            {
                "family": "hierarchical_ward",
                "k": k,
                "silhouette": round(q_ward["silhouette"], 4),
                "davies_bouldin": round(q_ward["davies_bouldin"], 4),
                "calinski_harabasz": round(q_ward["calinski_harabasz"], 2),
                "ari_vs_primary_k4": round(adjusted_rand_score(primary_k4, ward_labels[k]), 4),
            }
        )
        rows.append(
            {
                "family": "kmeans",
                "k": k,
                "silhouette": round(q_km["silhouette"], 4),
                "davies_bouldin": round(q_km["davies_bouldin"], 4),
                "calinski_harabasz": round(q_km["calinski_harabasz"], 2),
                "ari_vs_primary_k4": round(adjusted_rand_score(primary_k4, km_labels[k]), 4),
            }
        )
        rows.append(
            {
                "family": "ward_2025_window",
                "k": k,
                "silhouette": round(_cluster_quality(log_mat_w, ward_w[k])["silhouette"], 4),
                "davies_bouldin": round(
                    _cluster_quality(log_mat_w, ward_w[k])["davies_bouldin"], 4
                ),
                "calinski_harabasz": round(
                    _cluster_quality(log_mat_w, ward_w[k])["calinski_harabasz"], 2
                ),
                "ari_vs_primary_k4": round(adjusted_rand_score(primary_k4, ward_w[k]), 4),
            }
        )
    return pd.DataFrame(rows), ward_labels, km_labels


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_evaluation_bundle(
    wide_real: pd.DataFrame,
    X_all: pd.DataFrame,
    diag_df: pd.DataFrame,
    cluster_q: pd.DataFrame,
    out_path: Path,
    lang: str,
) -> None:
    configure_fonts(lang)
    is_en = lang == "en"

    X_core = X_all[CORE_FEATURES].reset_index(drop=True)
    y = np.log(wide_real["C3_mean"].values.astype(float))
    Xc = np.column_stack([np.ones(len(y)), X_core.values.astype(float)])
    fit = _ols_fit(y, Xc, maxlags=3)
    resid = np.asarray(fit["resid"])

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.0), dpi=300)

    # (a) Q-Q plot of residuals (C3 mean) -------------------------------
    ax = axes[0, 0]
    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    ax.scatter(osm, osr, s=26, color="#1f77b4", edgecolors="white", linewidths=0.6, zorder=3)
    ax.plot(osm, slope * osm + intercept, color="#d62728", linewidth=1.6, zorder=2)
    ax.set_title(
        "(a) Residual Q-Q Plot (C3 Mean OLS)" if is_en else "(a) 残差正态 Q-Q 图（阵营3均值 OLS）",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Theoretical Quantiles" if is_en else "理论分位数", fontsize=9.5)
    ax.set_ylabel("Sample Quantiles" if is_en else "样本分位数", fontsize=9.5)
    ax.grid(alpha=0.25)

    # (b) Residuals over time (autocorrelation evidence) ----------------
    ax = axes[0, 1]
    xm = np.arange(len(resid))
    ax.axhline(0, color="#444444", linestyle="--", linewidth=1.0)
    stem = ax.vlines(xm, 0, resid, color="#7f7f7f", linewidth=1.0, alpha=0.8)
    ax.plot(xm, resid, color="#1f77b4", linewidth=1.2, marker="o", markersize=3.2, zorder=3)
    dw_val = float(diag_df.loc[diag_df["target_code"] == "C3_mean", "durbin_watson"].iloc[0])
    ax.set_title(
        f"(b) Residuals over Time (Durbin-Watson = {dw_val:.2f})"
        if is_en
        else f"(b) 残差时序图（Durbin-Watson = {dw_val:.2f}）",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Month index (2024-01 → 2026-10)" if is_en else "月份序号（2024-01 → 2026-10）", fontsize=9.5)
    ax.set_ylabel("OLS Residual (log scale)" if is_en else "OLS 残差（对数尺度）", fontsize=9.5)
    ax.grid(alpha=0.25)

    # (c) CV RMSE OLS vs Ridge across targets ---------------------------
    ax = axes[1, 0]
    order = [t[0] for t in REPRESENTATIVE_TARGETS]
    label_map = {t[0]: (t[2] if is_en else t[1]) for t in REPRESENTATIVE_TARGETS}
    d = diag_df.set_index("target_code").loc[order]
    ypos = np.arange(len(order))[::-1]
    ax.barh(ypos + 0.19, d["ols_cv_rmse"], height=0.36, color="#aec7e8", edgecolor="#4c78a8", label="OLS" if is_en else "OLS")
    ax.barh(ypos - 0.19, d["ridge_cv_rmse"], height=0.36, color="#ffbb78", edgecolor="#ff7f0e", label="Ridge" if is_en else "Ridge")
    ax.set_yticks(ypos)
    ax.set_yticklabels([label_map[c] for c in order], fontsize=8.3)
    ax.set_xlabel("TimeSeriesSplit CV RMSE (log scale)" if is_en else "TimeSeriesSplit 滚动 CV RMSE（对数尺度）", fontsize=9.5)
    ax.set_title(
        "(c) Out-of-Sample CV RMSE: OLS vs Ridge" if is_en else "(c) 样本外滚动 CV RMSE：OLS 与 Ridge 对比",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(fontsize=8.8, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # (d) Silhouette vs K ------------------------------------------------
    ax = axes[1, 1]
    ward = cluster_q[cluster_q["family"] == "hierarchical_ward"]
    km = cluster_q[cluster_q["family"] == "kmeans"]
    ax.plot(ward["k"], ward["silhouette"], marker="o", color="#1f77b4", linewidth=2.0, label="Ward" if is_en else "Ward 层次聚类")
    ax.plot(km["k"], km["silhouette"], marker="s", color="#d62728", linewidth=2.0, linestyle="--", label="K-Means" if is_en else "K-Means")
    for _, r in ward.iterrows():
        if r["k"] in (2, 4):
            ax.annotate(f"K={int(r['k'])}\n{r['silhouette']:.3f}", (r["k"], r["silhouette"]),
                        textcoords="offset points", xytext=(6, 6), fontsize=8.2, color="#1f77b4")
    ax.set_xlabel("Number of clusters K" if is_en else "聚类簇数 K", fontsize=9.5)
    ax.set_ylabel("Silhouette Score" if is_en else "轮廓系数（Silhouette）", fontsize=9.5)
    ax.set_title("(d) Cluster Count Selection" if is_en else "(d) 聚类簇数选择诊断", fontsize=11.5, fontweight="bold")
    ax.set_xticks(range(2, 9))
    ax.legend(fontsize=8.8)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Module 5 Model Evaluation & Diagnostics: Regression Assumptions and Clustering Quality"
        if is_en
        else "模块 5 模型评估与诊断：回归假设检验与聚类质量分析",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading processed panel, wide real index, and Module 3 clusters...")
    panel, wide_real, assign = load_data()
    X_all = build_design_matrix(panel)
    print(f"      Monthly sample: {len(X_all)} months ({X_all['year_month'].min()} ~ {X_all['year_month'].max()}).")

    print("[2/4] Regression diagnostics (VIF / DW / JB / Shapiro / Breusch-Pagan / CV)...")
    tab8a, tab8b = run_regression_diagnostics(wide_real, X_all)
    tab8a.to_csv(TABLES_DIR / "tab8a_model_diagnostics.csv", index=False, encoding="utf-8-sig")
    tab8b.to_csv(TABLES_DIR / "tab8b_vif_by_predictor.csv", index=False, encoding="utf-8-sig")

    print("[3/4] Clustering quality & stability (Silhouette / DB / CH / ARI)...")
    tab8c, ward_labels, km_labels = run_clustering_diagnostics(wide_real, assign)
    tab8c.to_csv(TABLES_DIR / "tab8c_cluster_quality_extended.csv", index=False, encoding="utf-8-sig")

    print("[4/4] Generating evaluation figures (300 DPI, CN & EN)...")
    plot_evaluation_bundle(wide_real, X_all, tab8a, tab8c, FIGURES_DIR / "fig6_model_evaluation.png", lang="cn")
    plot_evaluation_bundle(wide_real, X_all, tab8a, tab8c, FIGURES_DIR / "fig6_model_evaluation_en.png", lang="en")

    # ---- Console summary -------------------------------------------------
    print("\n=== VIF by predictor ===")
    print(tab8b.to_string(index=False))
    print("\n=== Regression diagnostics (core representatives) ===")
    show = [
        "target_cn", "durbin_watson", "shapiro_p", "breusch_pagan_p",
        "ols_cv_rmse", "ridge_cv_rmse", "ridge_rmse_improve_pct",
        "ols_cv_mape_pct", "ridge_cv_mape_pct",
    ]
    print(tab8a[show].to_string(index=False))
    print("\n=== Cluster quality (Ward vs K-Means vs 2025-window) ===")
    print(tab8c.to_string(index=False))

    print("\nSaved tables:")
    for f in [
        "tab8a_model_diagnostics.csv",
        "tab8b_vif_by_predictor.csv",
        "tab8c_cluster_quality_extended.csv",
    ]:
        print(f"  - {TABLES_DIR / f}")
    print("Saved figures:")
    print(f"  - {FIGURES_DIR / 'fig6_model_evaluation.png'} (+ _en.png)")


if __name__ == "__main__":
    main()
