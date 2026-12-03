"""
Module 3: Time-Series Clustering of Sub-Sector Real E-Payment Indices (CS482 Group 16)
--------------------------------------------------------------------------------------
RQ1: Can the 15 food & retail sub-sectors be objectively grouped into interpretable
     camps (tourism-elastic growth / local-demand resilient / structurally pressured)?

Pipeline:
1. Load the CPI-deflated chain-linked real index panel from Module 1
   (data/04_processed/epayment_real_index_wide.csv, 2025-01 = 100).
2. Build a 15 (series) x T (months) matrix on log real index.
3. Hierarchical clustering (Ward, Euclidean distance on log level paths) as the
   primary model; evaluate K = 2..6 with silhouette scores and a dendrogram.
4. Robustness / comparison:
   - alternative distance: correlation distance on monthly log growth;
   - alternative distance: DTW (Sakoe-Chiba band) on log level paths;
   - alternative algorithm: K-Means on log level paths;
   - alternative window: 2025-01 onward (drop back-cast 2024 months).
5. Export assignments, quality diagnostics and cluster profiles to outputs/,
   and 300-DPI figures (CN + EN) for the report.

Run:
    python src/03_clustering/run_clustering.py
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "04_processed"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"

INDEX_FILE = PROCESSED_DIR / "epayment_real_index_wide.csv"

# 15 sub-sectors (the two aggregate rows, food_total / retail_total, are excluded)
INDUSTRY_META: Dict[str, Tuple[str, str, str, str]] = {
    # code: (sector_cn, label_cn, label_en, short_cn, short_en)
    "food_chinese": ("饮食业", "中式酒楼饭店", "Chinese Restaurant", "中式酒楼", "Chinese Rest."),
    "food_western": ("饮食业", "西式餐厅", "Western Restaurant", "西式餐厅", "Western Rest."),
    "food_jp_kr": ("饮食业", "日韩餐厅", "Japanese & Korean Restaurant", "日韩餐厅", "Japanese/Korean"),
    "food_cha_chaan_teng": ("饮食业", "茶餐厅及粥面店", "Local Cafe, Congee & Noodle", "茶餐厅", "Cafe & Noodle"),
    "food_fast_food": ("饮食业", "快餐店", "Fast-food Restaurant", "快餐店", "Fast Food"),
    "food_others": ("饮食业", "饮食业_其他", "Restaurants - Others", "饮食其他", "Food Others"),
    "retail_supermarket": ("零售业", "超级市场", "Supermarket", "超市", "Supermarket"),
    "retail_pharmacy": ("零售业", "药房", "Pharmacy", "药房", "Pharmacy"),
    "retail_dept_store": ("零售业", "百货", "Department Store", "百货", "Dept Store"),
    "retail_cosmetics": ("零售业", "化妆品及卫生用品", "Cosmetics & Sanitary Articles", "化妆品", "Cosmetics"),
    "retail_clothing": ("零售业", "成人服装", "Adults' Clothing", "成人服装", "Clothing"),
    "retail_footwear": ("零售业", "鞋类", "Footwear", "鞋类", "Footwear"),
    "retail_leather": ("零售业", "皮具", "Leather Goods", "皮具", "Leather"),
    "retail_watches_jewellery": ("零售业", "钟表及珠宝", "Watches, Clocks & Jewellery", "钟表珠宝", "Watches & Jwl."),
    "retail_others": ("零售业", "零售业_其他", "Retail - Others", "零售其他", "Retail Others"),
}

SECTOR_ORDER = list(INDUSTRY_META.keys())
BASE_MONTH = "2025-01"
END_MONTH = "2026-10"

# Cluster names ordered by mean cumulative real growth (highest -> lowest)
CLUSTER_NAMES_4: List[Tuple[str, str]] = [
    ("旅客高弹性增长型", "Tourism-Elastic Growth"),
    ("本地刚需稳健型", "Local-Demand Resilient"),
    ("结构承压型", "Structurally Pressured"),
    ("深度收缩型", "Deep Contraction"),
]

CLUSTER_COLORS = ["#d62728", "#2ca02c", "#1f77b4", "#9467bd", "#ff7f0e", "#8c564b"]


def cluster_color(cid: int, k: int) -> str:
    """Color by sub-type, but let the extreme sub-case inherit the pressured-camp color."""
    if k == 4 and cid == 4:
        return CLUSTER_COLORS[2]
    return CLUSTER_COLORS[(cid - 1) % len(CLUSTER_COLORS)]


def cluster_linestyle(cid: int, k: int) -> str:
    return "--" if (k == 4 and cid == 4) else "-"


def cluster_display_name(cid: int, k: int, lang: str) -> str:
    names = cluster_names(k)
    label = names[cid - 1][1] if lang == "en" else names[cid - 1][0]
    if k == 4 and cid == 4:
        return label + (" (extreme sub-case)" if lang == "en" else "（极端子类）")
    return label


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_index_matrix(start_month: str) -> pd.DataFrame:
    """Load the wide real-index table and return a 15 x T matrix (rows = sectors)."""
    wide = pd.read_csv(INDEX_FILE, encoding="utf-8-sig", parse_dates=False)
    wide = wide.set_index("year_month").sort_index()
    missing = [c for c in SECTOR_ORDER if c not in wide.columns]
    if missing:
        raise KeyError(f"Missing sub-sector columns in {INDEX_FILE.name}: {missing}")
    mat = wide.loc[start_month:END_MONTH, SECTOR_ORDER].T
    if mat.isna().any().any():
        raise ValueError("Real-index matrix contains missing values.")
    return mat


# ---------------------------------------------------------------------------
# Distance helpers
# ---------------------------------------------------------------------------
def dtw_distance_matrix(matrix: np.ndarray, band: int = 6) -> np.ndarray:
    """Pairwise DTW distance with a Sakoe-Chiba band (pure NumPy, no extra dependency)."""

    def dtw(a: np.ndarray, b: np.ndarray) -> float:
        n, m = len(a), len(b)
        dp = np.full((n + 1, m + 1), np.inf)
        dp[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(max(1, i - band), min(m, i + band) + 1):
                cost = (a[i - 1] - b[j - 1]) ** 2
                dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
        return float(np.sqrt(dp[n, m]))

    n = matrix.shape[0]
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = dtw(matrix[i], matrix[j])
            dist[i, j] = dist[j, i] = d
    return dist


def cluster_sizes(labels: np.ndarray) -> List[int]:
    return sorted([int((labels == c).sum()) for c in set(labels)], reverse=True)


def safe_silhouette(dist: np.ndarray, labels: np.ndarray) -> float:
    if len(set(labels)) < 2:
        return float("nan")
    return float(silhouette_score(dist, labels, metric="precomputed"))


# ---------------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------------
def fit_hierarchical(
    matrix: np.ndarray, k: int, metric: str = "euclidean", linkage_method: str = "ward"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (Z, labels, pairwise_distance_matrix) for a given configuration."""
    if metric == "euclidean":
        condensed = pdist(matrix, metric="euclidean")
    elif metric == "correlation_growth":
        condensed = pdist(np.diff(matrix, axis=1), metric="correlation")
    elif metric == "dtw":
        dist = dtw_distance_matrix(matrix)
        condensed = squareform(dist)
        Z = linkage(condensed, method=linkage_method)
        return Z, fcluster(Z, k, criterion="maxclust"), dist
    else:
        raise ValueError(f"Unknown metric: {metric}")

    dist = squareform(condensed)
    Z = linkage(condensed, method=linkage_method)
    labels = fcluster(Z, k, criterion="maxclust")
    return Z, labels, dist


def order_cluster_ids(
    matrix_log: np.ndarray, labels: np.ndarray, base_idx: int, last_idx: int
) -> Tuple[np.ndarray, Dict[int, float]]:
    """Relabel clusters 1..K so that id 1 has the highest mean cumulative growth."""
    stats = {}
    for c in sorted(set(labels)):
        members = np.where(labels == c)[0]
        change = (np.exp(matrix_log[members, last_idx] - matrix_log[members, base_idx]) - 1.0) * 100.0
        stats[int(c)] = float(np.mean(change))
    ordered = sorted(stats, key=stats.get, reverse=True)
    mapping = {old: new for new, old in enumerate(ordered, start=1)}
    stats_ordered = {mapping[old]: value for old, value in stats.items()}
    return np.array([mapping[int(c)] for c in labels]), stats_ordered


def cluster_names(k: int) -> List[Tuple[str, str]]:
    if k == 4:
        return CLUSTER_NAMES_4
    fallback_cn = ["高增长型", "稳健型", "承压型", "深度收缩型", "极低型", "其他型"]
    fallback_en = ["High Growth", "Resilient", "Pressured", "Deep Contraction", "Very Low", "Other"]
    return list(zip(fallback_cn[:k], fallback_en[:k]))


def build_assignment_table(
    raw_index: pd.DataFrame, matrix_log: np.ndarray, labels: np.ndarray, k: int
) -> pd.DataFrame:
    names = cluster_names(k)
    base_idx = list(raw_index.columns).index(BASE_MONTH)
    last_idx = len(raw_index.columns) - 1

    rows = []
    for i, code in enumerate(SECTOR_ORDER):
        sector_cn, name_cn, name_en, _, _ = INDUSTRY_META[code]
        series = raw_index.iloc[i].values.astype(float)
        log_series = matrix_log[i]
        cid = int(labels[i])
        rows.append(
            {
                "industry_code": code,
                "sector_cn": sector_cn,
                "industry_cn": name_cn,
                "industry_en": name_en,
                "cluster_id": cid,
                "cluster_cn": names[cid - 1][0],
                "cluster_en": names[cid - 1][1],
                "real_index_2025_01": round(float(series[base_idx]), 2),
                "real_index_2026_10": round(float(series[last_idx]), 2),
                "cum_change_pct": round(float((series[last_idx] / series[base_idx] - 1.0) * 100.0), 2),
                "monthly_vol_pct": round(float(np.std(np.diff(log_series), ddof=1) * 100.0), 2),
                "share_negative_mom_pct": round(float((np.diff(log_series) < 0).mean() * 100.0), 1),
            }
        )
    df = pd.DataFrame(rows)

    # Two-level taxonomy: main camp determined by the sign of cluster mean growth
    cluster_mean = df.groupby("cluster_id")["cum_change_pct"].mean()
    camp_cn = {cid: ("增长大类" if value > 0 else "承压大类") for cid, value in cluster_mean.items()}
    camp_en = {cid: ("Growth Macro-Group" if value > 0 else "Pressured Macro-Group") for cid, value in cluster_mean.items()}
    df["camp_main_cn"] = df["cluster_id"].map(camp_cn)
    df["camp_main_en"] = df["cluster_id"].map(camp_en)

    ordered_cols = [
        "industry_code", "sector_cn", "industry_cn", "industry_en",
        "camp_main_cn", "camp_main_en", "cluster_id", "cluster_cn", "cluster_en",
        "real_index_2025_01", "real_index_2026_10", "cum_change_pct",
        "monthly_vol_pct", "share_negative_mom_pct",
    ]
    return df[ordered_cols].sort_values(
        ["cluster_id", "cum_change_pct"], ascending=[True, False]
    ).reset_index(drop=True)


def build_cluster_profile(assign_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cid, ccn, cen), grp in assign_df.groupby(["cluster_id", "cluster_cn", "cluster_en"], sort=True):
        rows.append(
            {
                "cluster_id": int(cid),
                "camp_main_cn": grp["camp_main_cn"].iloc[0],
                "camp_main_en": grp["camp_main_en"].iloc[0],
                "cluster_cn": ccn,
                "cluster_en": cen,
                "n_industries": len(grp),
                "members_cn": "、".join(grp["industry_cn"].tolist()),
                "members_en": "; ".join(grp["industry_en"].tolist()),
                "mean_cum_change_pct": round(float(grp["cum_change_pct"].mean()), 2),
                "median_cum_change_pct": round(float(grp["cum_change_pct"].median()), 2),
                "mean_monthly_vol_pct": round(float(grp["monthly_vol_pct"].mean()), 2),
                "mean_index_2026_10": round(float(grp["real_index_2026_10"].mean()), 2),
            }
        )
    ordered_cols = [
        "cluster_id", "camp_main_cn", "camp_main_en", "cluster_cn", "cluster_en",
        "n_industries", "members_cn", "members_en", "mean_cum_change_pct",
        "median_cum_change_pct", "mean_monthly_vol_pct", "mean_index_2026_10",
    ]
    return pd.DataFrame(rows)[ordered_cols].sort_values("cluster_id").reset_index(drop=True)


def build_quality_table(
    matrix_log: np.ndarray,
    primary_labels: np.ndarray,
    k_primary: int,
    start_month: str,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    max_k = min(6, matrix_log.shape[0] - 1)

    configs = [
        ("hierarchical", "euclidean_log", "ward"),
        ("hierarchical", "correlation_growth", "average"),
        ("hierarchical", "dtw_log", "average"),
    ]
    for family, distance, method in configs:
        for k in range(2, max_k + 1):
            metric = {"euclidean_log": "euclidean", "correlation_growth": "correlation_growth", "dtw_log": "dtw"}[distance]
            _, labels, dist = fit_hierarchical(matrix_log, k, metric=metric, linkage_method=method)
            rows.append(
                {
                    "family": family,
                    "distance": distance,
                    "linkage_or_algo": method,
                    "window": f"{start_month}~{END_MONTH}",
                    "k": k,
                    "silhouette": round(safe_silhouette(dist, labels), 3),
                    "cluster_sizes": "|".join(map(str, cluster_sizes(labels))),
                    "ari_vs_primary": (
                        round(adjusted_rand_score(primary_labels, labels), 3)
                        if k == k_primary
                        else np.nan
                    ),
                }
            )

    # K-Means comparison on the same log-level representation
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=50, random_state=42).fit(matrix_log)
        dist = squareform(pdist(matrix_log, metric="euclidean"))
        rows.append(
            {
                "family": "kmeans",
                "distance": "euclidean_log",
                "linkage_or_algo": "kmeans",
                "window": f"{start_month}~{END_MONTH}",
                "k": k,
                "silhouette": round(safe_silhouette(dist, km.labels_), 3),
                "cluster_sizes": "|".join(map(str, cluster_sizes(km.labels_))),
                "ari_vs_primary": (
                    round(adjusted_rand_score(primary_labels, km.labels_), 3) if k == k_primary else np.nan
                ),
            }
        )

    # Window robustness: drop the back-cast 2024 months
    if start_month < BASE_MONTH:
        robust_start = BASE_MONTH
        offset = len(pd.period_range(start_month, robust_start, freq="M")) - 1
        robust_mat = matrix_log[:, offset:]
        _, robust_labels, robust_dist = fit_hierarchical(robust_mat, k_primary, metric="euclidean", linkage_method="ward")
        rows.append(
            {
                "family": "robustness",
                "distance": "euclidean_log",
                "linkage_or_algo": "ward",
                "window": f"{robust_start}~{END_MONTH}",
                "k": k_primary,
                "silhouette": round(safe_silhouette(robust_dist, robust_labels), 3),
                "cluster_sizes": "|".join(map(str, cluster_sizes(robust_labels))),
                "ari_vs_primary": round(adjusted_rand_score(primary_labels, robust_labels), 3),
            }
        )

    # Leave-one-month-out stability of the primary partition
    lomo_aris = []
    for j in range(matrix_log.shape[1]):
        reduced = np.delete(matrix_log, j, axis=1)
        _, labels_j, _ = fit_hierarchical(reduced, k_primary, metric="euclidean", linkage_method="ward")
        lomo_aris.append(adjusted_rand_score(primary_labels, labels_j))
    for label, value in [
        ("leave-one-month-out (mean)", float(np.mean(lomo_aris))),
        ("leave-one-month-out (min)", float(np.min(lomo_aris))),
    ]:
        rows.append(
            {
                "family": "robustness",
                "distance": "euclidean_log",
                "linkage_or_algo": "ward",
                "window": label,
                "k": k_primary,
                "silhouette": np.nan,
                "cluster_sizes": "-",
                "ari_vs_primary": round(value, 3),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def set_plot_style(lang: str) -> None:
    if lang == "cn":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def short_label(code: str, lang: str) -> str:
    _, _, _, scn, sen = INDUSTRY_META[code]
    return scn if lang == "cn" else sen


def long_label(code: str, lang: str) -> str:
    _, cn, en, _, _ = INDUSTRY_META[code]
    return cn if lang == "cn" else en


def month_ticks(columns: pd.Index) -> Tuple[List[int], List[str]]:
    idx = list(range(0, len(columns), 3))
    return idx, [str(columns[i]) for i in idx]


def plot_dendrogram(
    Z: np.ndarray, labels: np.ndarray, k: int, out_path: Path, lang: str
) -> None:
    set_plot_style(lang)

    n_leaves = Z.shape[0] + 1
    leaf_cluster = {i: int(labels[i]) for i in range(n_leaves)}
    memo: Dict[int, int | None] = {}

    def node_cluster(node_id: int) -> int | None:
        if node_id in memo:
            return memo[node_id]
        if node_id < n_leaves:
            result = leaf_cluster[node_id]
        else:
            left, right = int(Z[node_id - n_leaves, 0]), int(Z[node_id - n_leaves, 1])
            c_left, c_right = node_cluster(left), node_cluster(right)
            result = c_left if c_left == c_right else None
        memo[node_id] = result
        return result

    def link_color_func(node_id: int) -> str:
        cid = node_cluster(node_id)
        return cluster_color(cid, k) if cid else "#9e9e9e"

    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=300)
    leaf_labels = [long_label(c, lang) for c in SECTOR_ORDER]
    dendrogram(
        Z,
        labels=leaf_labels,
        leaf_rotation=90,
        leaf_font_size=9,
        color_threshold=0,
        above_threshold_color="#7f7f7f",
        link_color_func=link_color_func,
        ax=ax,
    )
    cut_height = (Z[-k - 1, 2] + Z[-k, 2]) / 2.0
    ax.axhline(cut_height, color="#d62728", linestyle="--", linewidth=1.5)
    ax.text(
        0.99,
        cut_height + 0.02 * ax.get_ylim()[1],
        f"K = {k}" if lang == "en" else f"截断 K = {k}",
        color="#d62728",
        ha="right",
        va="bottom",
        fontsize=10,
        transform=ax.get_yaxis_transform(),
    )
    ax.set_title(
        f"Ward Hierarchical Clustering Dendrogram of 15 Sub-Sectors (K = {k})"
        if lang == "en"
        else f"15 个细分业态 Ward 层次聚类树状图（K = {k}）",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_ylabel("Ward Linkage Distance" if lang == "en" else "Ward 连接距离")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_trajectories(
    raw_index: pd.DataFrame,
    assign_df: pd.DataFrame,
    k: int,
    out_path: Path,
    lang: str,
) -> None:
    set_plot_style(lang)
    months = list(raw_index.columns)
    x = np.arange(len(months))
    tick_idx, tick_labels = month_ticks(pd.Index(months))
    assign_map = dict(zip(assign_df["industry_code"], assign_df["cluster_id"]))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.55, 1]}, dpi=300)

    ax = axes[0]
    for i, code in enumerate(SECTOR_ORDER):
        cid = int(assign_map[code])
        ax.plot(
            x,
            raw_index.iloc[i].values,
            color=cluster_color(cid, k),
            linestyle=cluster_linestyle(cid, k),
            alpha=0.5,
            linewidth=1.3,
        )
    for cid in range(1, k + 1):
        members = [c for c in SECTOR_ORDER if int(assign_map[c]) == cid]
        mean_path = raw_index.loc[members].mean(axis=0).values
        ax.plot(
            x,
            mean_path,
            color=cluster_color(cid, k),
            linestyle=cluster_linestyle(cid, k),
            linewidth=3.2,
            label=cluster_display_name(cid, k, lang),
        )
    base_x = months.index(BASE_MONTH)
    ax.axvline(base_x, color="gray", linestyle=":", linewidth=1.2)
    ax.axhline(100, color="black", linestyle="--", linewidth=0.8, alpha=0.4)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(tick_labels, rotation=35, fontsize=8)
    ax.set_xlim(-0.5, len(months) - 0.5)
    ax.set_ylabel("Real E-Payment Index (2025-01 = 100)" if lang == "en" else "实际电子支付指数（2025-01 = 100）")
    ax.set_title(
        "(a) All 15 Sub-Sectors, Colored by Cluster (bold = cluster mean)"
        if lang == "en"
        else "(a) 15 个细分业态走势（按阵营着色，粗线为阵营均值）",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")

    ax2 = axes[1]
    for cid in range(1, k + 1):
        members = [c for c in SECTOR_ORDER if int(assign_map[c]) == cid]
        mean_path = raw_index.loc[members].mean(axis=0).values
        ax2.plot(
            x,
            mean_path,
            color=cluster_color(cid, k),
            linestyle=cluster_linestyle(cid, k),
            linewidth=2.8,
            marker="o",
            markersize=2.5,
            label=cluster_display_name(cid, k, lang),
        )
    ax2.axvline(base_x, color="gray", linestyle=":", linewidth=1.2)
    ax2.axhline(100, color="black", linestyle="--", linewidth=0.8, alpha=0.4)
    ax2.set_xticks(tick_idx)
    ax2.set_xticklabels(tick_labels, rotation=35, fontsize=8)
    ax2.set_xlim(-0.5, len(months) - 0.5)
    ax2.set_title(
        "(b) Camp Means (with Extreme Sub-case)"
        if lang == "en"
        else "(b) 三阵营 + 极端子类均值走势",
        fontsize=11.5,
        fontweight="bold",
    )
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=9, loc="upper left")

    fig.suptitle(
        "Divergence of Sub-Sector Real E-Payment Consumption in Macao (2024-01–2026-10)"
        if lang == "en"
        else "澳门细分业态实际电子支付消费走势分化（2024-01–2026-10）",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _label_offsets(lang: str) -> Dict[str, Tuple[int, int]]:
    """Hand-tuned label offsets to avoid overlaps in the 15-point portrait scatter."""
    return {
        "retail_cosmetics": (6, 4),
        "retail_watches_jewellery": (6, 4),
        "retail_others": (6, 4),
        "retail_pharmacy": (6, 4),
        "food_cha_chaan_teng": (8, 5),
        "food_jp_kr": (-18, 12),
        "food_others": (8, -14),
        "food_fast_food": (6, 4),
        "food_chinese": (6, 4),
        "food_western": (6, 4),
        "retail_supermarket": (6, 4),
        "retail_clothing": (6, 4),
        "retail_dept_store": (-12, 12),
        "retail_leather": (10, -14),
        "retail_footwear": (8, 4),
    }


def plot_cluster_scatter(assign_df: pd.DataFrame, k: int, out_path: Path, lang: str) -> None:
    set_plot_style(lang)
    offsets = _label_offsets(lang)

    fig, ax = plt.subplots(figsize=(9.5, 6.5), dpi=300)
    for _, row in assign_df.iterrows():
        cid = int(row["cluster_id"])
        is_extreme = k == 4 and cid == 4
        ax.scatter(
            row["cum_change_pct"],
            row["monthly_vol_pct"],
            s=130,
            marker="D" if is_extreme else "o",
            facecolors="white" if is_extreme else cluster_color(cid, k),
            edgecolors=cluster_color(cid, k),
            linewidths=1.8 if is_extreme else 1.0,
            zorder=3,
        )
        ax.annotate(
            short_label(row["industry_code"], lang),
            (row["cum_change_pct"], row["monthly_vol_pct"]),
            xytext=offsets.get(row["industry_code"], (4, 4)),
            textcoords="offset points",
            fontsize=8,
            color="#333333",
        )
    for cid in range(1, k + 1):
        is_extreme = k == 4 and cid == 4
        ax.scatter(
            [],
            [],
            s=130,
            marker="D" if is_extreme else "o",
            facecolors="white" if is_extreme else cluster_color(cid, k),
            edgecolors=cluster_color(cid, k),
            linewidths=1.8 if is_extreme else 1.0,
            label=cluster_display_name(cid, k, lang),
        )
    ax.axvline(0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlabel(
        "Cumulative Real Index Change, 2025-01 to 2026-10 (%)"
        if lang == "en"
        else "实际消费指数累计变动（2025-01 → 2026-10，%）"
    )
    ax.set_ylabel(
        "Monthly Log-Growth Volatility (%)" if lang == "en" else "月度对数增长率波动率（%）"
    )
    ax.set_title(
        "Business Portrait of the Clusters: Growth vs. Volatility"
        if lang == "en"
        else "阵营业务画像：累计增长与波动率",
        fontsize=13,
        fontweight="bold",
    )
    ax.grid(alpha=0.25)
    ax.margins(x=0.08, y=0.10)
    ax.legend(fontsize=9, loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Module 3: sub-sector time-series clustering")
    parser.add_argument("--k", type=int, default=4, help="number of clusters (default: 4)")
    parser.add_argument("--start", type=str, default="2024-01", help="start month (default: 2024-01)")
    args = parser.parse_args()

    if not INDEX_FILE.exists():
        raise FileNotFoundError(f"Run Module 1 first: {INDEX_FILE} not found")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading real-index panel ({args.start} ~ {END_MONTH})...")
    raw_index = load_index_matrix(args.start)
    matrix_log = np.log(raw_index.values.astype(float))
    print(f"      Matrix: {matrix_log.shape[0]} sub-sectors x {matrix_log.shape[1]} months, no missing values.")

    print(f"[2/5] Fitting primary model: Ward hierarchical clustering (K = {args.k})...")
    Z, labels_raw, dist = fit_hierarchical(matrix_log, args.k, metric="euclidean", linkage_method="ward")
    base_idx = list(raw_index.columns).index(BASE_MONTH)
    labels, cluster_mean_change = order_cluster_ids(matrix_log, labels_raw, base_idx, matrix_log.shape[1] - 1)
    names = cluster_names(args.k)
    sil = safe_silhouette(dist, labels)
    print(f"      Silhouette = {sil:.3f}; cluster sizes = {cluster_sizes(labels)}")

    print("[3/5] Evaluating alternative K / distances / algorithms...")
    quality = build_quality_table(matrix_log, labels, args.k, args.start)
    print(quality.to_string(index=False))

    print("[4/5] Building assignment and profile tables...")
    assign_df = build_assignment_table(raw_index, matrix_log, labels, args.k)
    profile_df = build_cluster_profile(assign_df)
    assign_df.to_csv(TABLES_DIR / "tab1_cluster_assignments.csv", index=False, encoding="utf-8-sig")
    quality.to_csv(TABLES_DIR / "tab2_cluster_quality.csv", index=False, encoding="utf-8-sig")
    profile_df.to_csv(TABLES_DIR / "tab3_cluster_profiles.csv", index=False, encoding="utf-8-sig")

    print("[5/5] Generating figures (CN + EN)...")
    plot_dendrogram(Z, labels, args.k, FIGURES_DIR / "fig1_dendrogram.png", lang="cn")
    plot_dendrogram(Z, labels, args.k, FIGURES_DIR / "fig1_dendrogram_en.png", lang="en")
    plot_trajectories(raw_index, assign_df, args.k, FIGURES_DIR / "fig2_cluster_trajectories.png", lang="cn")
    plot_trajectories(raw_index, assign_df, args.k, FIGURES_DIR / "fig2_cluster_trajectories_en.png", lang="en")
    plot_cluster_scatter(assign_df, args.k, FIGURES_DIR / "fig3_cluster_portrait.png", lang="cn")
    plot_cluster_scatter(assign_df, args.k, FIGURES_DIR / "fig3_cluster_portrait_en.png", lang="en")

    print("\n=== Primary solution: cluster members ===")
    for cid in range(1, args.k + 1):
        members = assign_df[assign_df["cluster_id"] == cid]["industry_cn"].tolist()
        label = names[cid - 1][0]
        print(f"  C{cid} {label} (mean change {cluster_mean_change[cid]:+.1f}%): {', '.join(members)}")

    print("\nSaved tables:")
    print(f"  - {TABLES_DIR / 'tab1_cluster_assignments.csv'}")
    print(f"  - {TABLES_DIR / 'tab2_cluster_quality.csv'}")
    print(f"  - {TABLES_DIR / 'tab3_cluster_profiles.csv'}")
    print("Saved figures:")
    for stem in ["fig1_dendrogram", "fig2_cluster_trajectories", "fig3_cluster_portrait"]:
        print(f"  - {FIGURES_DIR / (stem + '.png')} (+ _en.png)")


if __name__ == "__main__":
    main()
