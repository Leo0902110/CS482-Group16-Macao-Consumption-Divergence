"""
Module 1: Data Preparation & Cleaning Pipeline (CS482 Group 16)
-------------------------------------------------------------
1. Parse all 22 monthly DSEC e-payment Excel reports (2025-01 to 2026-10)
   with dynamic header detection, special-symbol handling (e.g. '0#'),
   and disambiguation of '其他' under Food vs. Retail.
2. Reconstruct chain-linked monthly e-payment indices (base 2025-01 = 100)
   using MoM% forward chaining and 2025 YoY% back-casting to cover
   34 months (2024-01 to 2026-10), plus consistency verification against
   official 2026 YoY% values.
3. Merge and engineer features for 10 monthly macro/tourism series
   (2019-01 to 2026-10) and 6 quarterly macro series (2019-Q1 to 2026-Q3).
4. Export standardized datasets to data/04_processed/ and generate a
   diagnostic preview figure to outputs/figures/fig0_data_prep_preview.png.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_MONTHLY_DIR = DATA_DIR / "01_macro_monthly"
RAW_EPAY_DIR = DATA_DIR / "02_e_payment_raw"
RAW_QUARTERLY_DIR = DATA_DIR / "03_macro_quarterly"
PROCESSED_DIR = DATA_DIR / "04_processed"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"


# Canonical mapping from Chinese row label (+ sector context) to clean English code & labels
INDUSTRY_META: Dict[Tuple[str, str], Tuple[str, str, str, bool]] = {
    # (sector_en, raw_cn_prefix): (industry_code, industry_cn, industry_en, is_aggregate)
    ("food", "饮食业"): ("food_total", "饮食业（总计）", "Restaurants Total", True),
    ("food", "中式酒楼饭店"): ("food_chinese", "中式酒楼饭店", "Chinese Restaurant", False),
    ("food", "西式餐厅"): ("food_western", "西式餐厅", "Western Restaurant", False),
    ("food", "日韩餐厅"): ("food_jp_kr", "日韩餐厅", "Japanese & Korean Restaurant", False),
    ("food", "茶餐厅及粥面店"): ("food_cha_chaan_teng", "茶餐厅及粥面店", "Local Cafe, Congee & Noodle", False),
    ("food", "快餐店"): ("food_fast_food", "快餐店", "Fast-food Restaurant", False),
    ("food", "其他"): ("food_others", "饮食业_其他", "Restaurants - Others", False),
    ("retail", "零售业"): ("retail_total", "零售业（总计）", "Retail Trade Total", True),
    ("retail", "超级市场"): ("retail_supermarket", "超级市场", "Supermarket", False),
    ("retail", "药房"): ("retail_pharmacy", "药房", "Pharmacy", False),
    ("retail", "百货"): ("retail_dept_store", "百货", "Department Store", False),
    ("retail", "化妆品及卫生用品"): ("retail_cosmetics", "化妆品及卫生用品", "Cosmetics & Sanitary", False),
    ("retail", "成人服装"): ("retail_clothing", "成人服装", "Adults' Clothing", False),
    ("retail", "鞋类"): ("retail_footwear", "鞋类", "Footwear", False),
    ("retail", "皮具"): ("retail_leather", "皮具", "Leather Goods", False),
    ("retail", "钟表及珠宝"): ("retail_watches_jewellery", "钟表及珠宝", "Watches, Clocks & Jewellery", False),
    ("retail", "其他"): ("retail_others", "零售业_其他", "Retail - Others", False),
}

# Chinese New Year month for 2019-2026 (major seasonal driver in Macao)
CNY_YEAR_MONTHS = {
    "2019-02", "2020-01", "2021-02", "2022-02",
    "2023-01", "2024-02", "2025-01", "2026-02",
}


def clean_numeric(val: object, symbol_log: List[Tuple[str, str, str]], file_label: str, col_label: str) -> float:
    """Parse DSEC numeric cells, handling official symbols like '0#', '-0#', '..', '~'."""
    if val is None:
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if s == "" or s in {"..", "~", "-", "--", "—", "‡", "N/A"}:
        if s != "":
            symbol_log.append((file_label, col_label, f"'{s}' -> NaN"))
        return np.nan
    if s in {"0#", "-0#", "+0#"}:
        symbol_log.append((file_label, col_label, f"'{s}' -> 0.0"))
        return 0.0
    # Strip footnote markers or commas if present
    s_clean = s.replace(",", "").rstrip("#*")
    try:
        return float(s_clean)
    except ValueError:
        symbol_log.append((file_label, col_label, f"unparsed '{s}' -> NaN"))
        return np.nan


def parse_epayment_excels() -> Tuple[pd.DataFrame, List[Tuple[str, str, str]]]:
    """Parse all monthly e-payment Excel files into a clean long DataFrame."""
    xlsx_files = sorted(RAW_EPAY_DIR.glob("e_payment_*.xlsx"))
    if not xlsx_files:
        raise FileNotFoundError(f"No e-payment Excel files found in {RAW_EPAY_DIR}")

    records: List[Dict[str, object]] = []
    symbol_log: List[Tuple[str, str, str]] = []

    for fp in xlsx_files:
        m = re.search(r"e_payment_(\d{4})_(\d{2})\.xlsx$", fp.name)
        if not m:
            continue
        year, month = int(m.group(1)), int(m.group(2))
        ym = f"{year:04d}-{month:02d}"

        wb = openpyxl.load_workbook(fp, data_only=True)
        ws = wb[wb.sheetnames[0]]

        # Dynamically locate header row containing '按年变动' / 'Year-on-year'
        header_row_idx: Optional[int] = None
        col_map: Dict[str, int] = {}
        for r in range(1, min(15, ws.max_row + 1)):
            row_texts = [str(ws.cell(r, c).value or "").strip() for c in range(1, ws.max_column + 1)]
            if any("按年变动" in t or "Year-on-year" in t for t in row_texts):
                header_row_idx = r
                for idx, t in enumerate(row_texts, start=1):
                    if "行业" in t or "Industry" in t:
                        col_map["industry"] = idx
                    elif "累计变动" in t or "Cumulative" in t:
                        col_map["cum_pct"] = idx
                    elif "按年变动" in t or "Year-on-year" in t:
                        col_map["yoy_pct"] = idx
                    elif "按月变动" in t or "Month-on-month" in t:
                        col_map["mom_pct"] = idx
                break

        if header_row_idx is None or "industry" not in col_map:
            raise ValueError(f"Could not locate header row in {fp.name}")

        current_sector: Optional[str] = None
        for r in range(header_row_idx + 1, ws.max_row + 1):
            raw_ind = ws.cell(r, col_map["industry"]).value
            if raw_ind is None:
                continue
            first_line = str(raw_ind).splitlines()[0].strip()
            if not first_line or first_line.startswith(("注", "Nota", "Note", "0#")):
                continue

            if first_line == "饮食业":
                current_sector = "food"
            elif first_line == "零售业":
                current_sector = "retail"

            if current_sector is None:
                continue

            key = (current_sector, first_line)
            if key not in INDUSTRY_META:
                continue

            ind_code, ind_cn, ind_en, is_agg = INDUSTRY_META[key]
            cum_val = (
                clean_numeric(ws.cell(r, col_map["cum_pct"]).value, symbol_log, fp.name, f"{ind_code}.cum")
                if "cum_pct" in col_map
                else np.nan
            )
            yoy_val = (
                clean_numeric(ws.cell(r, col_map["yoy_pct"]).value, symbol_log, fp.name, f"{ind_code}.yoy")
                if "yoy_pct" in col_map
                else np.nan
            )
            mom_val = (
                clean_numeric(ws.cell(r, col_map["mom_pct"]).value, symbol_log, fp.name, f"{ind_code}.mom")
                if "mom_pct" in col_map
                else np.nan
            )

            records.append(
                {
                    "year_month": ym,
                    "year": year,
                    "month": month,
                    "sector": current_sector,
                    "industry_code": ind_code,
                    "industry_cn": ind_cn,
                    "industry_en": ind_en,
                    "is_aggregate": is_agg,
                    "cum_pct": cum_val,
                    "yoy_pct": yoy_val,
                    "mom_pct": mom_val,
                    "is_backcast": False,
                }
            )

    df = pd.DataFrame(records).sort_values(["industry_code", "year_month"]).reset_index(drop=True)
    return df, symbol_log


def reconstruct_chain_index(epay_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Reconstruct chain-linked nominal index (base 2025-01 = 100):
      - Forward chain 2025-01..2026-10 using MoM%.
      - Back-cast 2024-01..2024-12 using 2025 YoY%: I_{t-12} = I_t / (1 + YoY_t / 100).
      - Validate reconstructed 2026 YoY% against official 2026 YoY%.
    """
    all_parts: List[pd.DataFrame] = []
    validation_rows: List[Dict[str, object]] = []

    for ind_code, grp in epay_df.groupby("industry_code", sort=True):
        grp = grp.sort_values("year_month").copy().reset_index(drop=True)
        # Forward chain from 2025-01 = 100.0
        indices = [100.0]
        for i in range(1, len(grp)):
            mom = grp.loc[i, "mom_pct"]
            indices.append(indices[-1] * (1.0 + mom / 100.0))
        grp["nominal_index"] = indices

        # Validate 2026 reconstructed YoY against official 2026 YoY
        idx_lookup = dict(zip(grp["year_month"], grp["nominal_index"]))
        for _, row in grp[grp["year"] == 2026].iterrows():
            prev_ym = f"2025-{int(row['month']):02d}"
            if prev_ym in idx_lookup and pd.notna(row["yoy_pct"]):
                implied_yoy = (row["nominal_index"] / idx_lookup[prev_ym] - 1.0) * 100.0
                validation_rows.append(
                    {
                        "year_month": row["year_month"],
                        "industry_code": ind_code,
                        "industry_cn": row["industry_cn"],
                        "official_yoy_pct": row["yoy_pct"],
                        "reconstructed_yoy_pct": round(implied_yoy, 4),
                        "abs_diff_pp": round(abs(implied_yoy - row["yoy_pct"]), 4),
                    }
                )

        # Back-cast 2024-01..2024-12 using 2025 YoY%
        back_records: List[Dict[str, object]] = []
        for _, row in grp[grp["year"] == 2025].iterrows():
            yoy = row["yoy_pct"]
            idx_2024 = row["nominal_index"] / (1.0 + yoy / 100.0) if pd.notna(yoy) else np.nan
            back_records.append(
                {
                    "year_month": f"2024-{int(row['month']):02d}",
                    "year": 2024,
                    "month": int(row["month"]),
                    "sector": row["sector"],
                    "industry_code": ind_code,
                    "industry_cn": row["industry_cn"],
                    "industry_en": row["industry_en"],
                    "is_aggregate": row["is_aggregate"],
                    "cum_pct": np.nan,
                    "yoy_pct": np.nan,
                    "mom_pct": np.nan,
                    "is_backcast": True,
                    "nominal_index": idx_2024,
                }
            )
        back_df = pd.DataFrame(back_records).sort_values("year_month").reset_index(drop=True)
        # Compute implied MoM% for 2024-02..2024-12
        back_df["mom_pct"] = back_df["nominal_index"].pct_change(fill_method=None) * 100.0

        combined = pd.concat([back_df, grp], ignore_index=True).sort_values("year_month").reset_index(drop=True)
        all_parts.append(combined)

    panel_df = pd.concat(all_parts, ignore_index=True).sort_values(["industry_code", "year_month"]).reset_index(drop=True)
    val_df = pd.DataFrame(validation_rows)
    return panel_df, val_df


def load_monthly_macro() -> pd.DataFrame:
    """Merge all 10 monthly DSEC CSV files and engineer analytical features."""
    file_to_col = {
        "monthly_visitor_arrivals.csv": "visitor_arrivals",
        "monthly_sameday_visitors.csv": "sameday_visitors",
        "monthly_package_tour_visitors.csv": "package_tour_visitors",
        "monthly_hotel_occupancy_rate.csv": "hotel_occupancy_rate",
        "monthly_hotel_guests.csv": "hotel_guests",
        "monthly_avg_length_of_stay.csv": "avg_length_of_stay",
        "monthly_cross_border_vehicle_traffic.csv": "cross_border_vehicles",
        "monthly_outbound_residents_package.csv": "outbound_residents_package",
        "monthly_outbound_residents_nonpackage.csv": "outbound_residents_nonpackage",
        "monthly_cpi.csv": "cpi",
    }

    merged: Optional[pd.DataFrame] = None
    for fname, col_name in file_to_col.items():
        fp = RAW_MONTHLY_DIR / fname
        df = pd.read_csv(fp)
        df = df[["Year", "PeriodID", "Value"]].copy()
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
        df["PeriodID"] = pd.to_numeric(df["PeriodID"], errors="coerce").astype("Int64")
        df[col_name] = pd.to_numeric(df["Value"], errors="coerce")
        df = df.dropna(subset=["Year", "PeriodID"])
        df["year_month"] = df["Year"].astype(int).map("{:04d}".format) + "-" + df["PeriodID"].astype(int).map("{:02d}".format)
        df = df[["year_month", col_name]].drop_duplicates(subset=["year_month"], keep="last")
        merged = df if merged is None else merged.merge(df, on="year_month", how="outer")

    assert merged is not None
    merged = merged.sort_values("year_month").reset_index(drop=True)
    merged["year"] = merged["year_month"].str.slice(0, 4).astype(int)
    merged["month"] = merged["year_month"].str.slice(5, 7).astype(int)
    merged["quarter"] = (merged["month"] - 1) // 3 + 1

    # Filter from 2018-01 first so 2019 YoY can be computed cleanly, then slice 2019-01..2026-10
    merged = merged[(merged["year_month"] >= "2018-01") & (merged["year_month"] <= "2026-10")].copy()
    merged = merged.sort_values("year_month").reset_index(drop=True)

    # Derived structural features
    merged["overnight_visitors"] = merged["visitor_arrivals"] - merged["sameday_visitors"]
    merged["sameday_share_pct"] = (merged["sameday_visitors"] / merged["visitor_arrivals"]) * 100.0
    merged["overnight_share_pct"] = 100.0 - merged["sameday_share_pct"]
    merged["package_tour_share_pct"] = (merged["package_tour_visitors"] / merged["visitor_arrivals"]) * 100.0
    merged["outbound_residents_total"] = (
        merged["outbound_residents_package"].fillna(0) + merged["outbound_residents_nonpackage"].fillna(0)
    )

    # YoY (%) growth rates (12-month lag)
    for col in [
        "visitor_arrivals",
        "sameday_visitors",
        "overnight_visitors",
        "hotel_guests",
        "cross_border_vehicles",
        "outbound_residents_total",
        "cpi",
    ]:
        merged[f"{col}_yoy_pct"] = merged[col].pct_change(12, fill_method=None) * 100.0

    # Rebased CPI (2025-01 = 100) for real e-payment index deflation
    cpi_base = merged.loc[merged["year_month"] == "2025-01", "cpi"].iloc[0]
    merged["cpi_base_202501"] = (merged["cpi"] / cpi_base) * 100.0

    # Calendar / seasonal dummies
    merged["is_cny_month"] = merged["year_month"].isin(CNY_YEAR_MONTHS).astype(int)
    merged["is_golden_week"] = merged["month"].isin([5, 10]).astype(int)
    merged["is_summer_peak"] = merged["month"].isin([7, 8]).astype(int)

    # Final slice: 2019-01 to 2026-10 (94 months)
    merged = merged[merged["year_month"] >= "2019-01"].reset_index(drop=True)
    return merged


def load_quarterly_macro() -> pd.DataFrame:
    """Merge all 6 quarterly DSEC CSV files (2019-Q1 to 2026-Q3)."""
    file_to_col = {
        "quarterly_retail_sales.csv": "retail_sales_mop_mn",
        "quarterly_visitor_per_capita_spending.csv": "visitor_per_capita_spending",
        "quarterly_overnight_visitor_spending.csv": "overnight_visitor_spending",
        "quarterly_sameday_visitor_spending.csv": "sameday_visitor_spending",
        "quarterly_visitor_shopping_spending.csv": "visitor_shopping_spending",
        "quarterly_gaming_revenue.csv": "gaming_revenue_mop_mn",
    }

    merged: Optional[pd.DataFrame] = None
    for fname, col_name in file_to_col.items():
        fp = RAW_QUARTERLY_DIR / fname
        df = pd.read_csv(fp)
        df = df[["Year", "PeriodID", "Value"]].copy()
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
        df["PeriodID"] = pd.to_numeric(df["PeriodID"], errors="coerce").astype("Int64")
        df[col_name] = pd.to_numeric(df["Value"], errors="coerce")
        df = df.dropna(subset=["Year", "PeriodID"])
        # DSEC quarterly PeriodID encodes Q1..Q4 as 21..24
        df["quarter_num"] = df["PeriodID"].astype(int).apply(lambda x: x - 20 if x >= 21 else x)
        df["year_quarter"] = df["Year"].astype(int).astype(str) + "-Q" + df["quarter_num"].astype(str)
        df = df[["year_quarter", col_name]].drop_duplicates(subset=["year_quarter"], keep="last")
        merged = df if merged is None else merged.merge(df, on="year_quarter", how="outer")

    assert merged is not None
    merged = merged.sort_values("year_quarter").reset_index(drop=True)
    merged["year"] = merged["year_quarter"].str.slice(0, 4).astype(int)
    merged["quarter"] = merged["year_quarter"].str.slice(6, 7).astype(int)
    merged = merged[(merged["year"] >= 2019) & (merged["year_quarter"] <= "2026-Q3")].reset_index(drop=True)

    # Derived spending ratios
    merged["overnight_to_sameday_spend_ratio"] = (
        merged["overnight_visitor_spending"] / merged["sameday_visitor_spending"]
    )
    merged["shopping_share_of_spending_pct"] = (
        merged["visitor_shopping_spending"] / merged["visitor_per_capita_spending"]
    ) * 100.0
    return merged


def plot_preview_dashboard(
    panel_df: pd.DataFrame,
    val_df: pd.DataFrame,
    macro_m: pd.DataFrame,
    out_path: Path,
    lang: str = "cn",
) -> None:
    """Generate a 2x2 diagnostic preview figure for Module 1 data preparation (cn or en)."""
    is_en = lang == "en"
    if is_en:
        plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=300)
    fig.suptitle(
        "CS482 Group 16 — Module 1 Data Cleaning & Chain-Linked Index Diagnostics (2024.01–2026.10)"
        if is_en
        else "CS482 Group 16 — Module 1 数据清洗与链式消费指数重构效果检查 (2024.01–2026.10)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    months = sorted(panel_df["year_month"].unique())
    tick_idx = list(range(0, len(months), 3))
    tick_labels = [months[i] for i in tick_idx]

    # Panel A: Food sub-sectors chain-linked real index
    ax = axes[0, 0]
    food_focus = [
        ("food_fast_food", "Fast-food Restaurant" if is_en else "快餐店", "#2ca02c", "-"),
        ("food_cha_chaan_teng", "Local Cafe, Congee & Noodle" if is_en else "茶餐厅及粥面店", "#1f77b4", "-"),
        ("food_western", "Western Restaurant" if is_en else "西式餐厅", "#ff7f0e", "--"),
        ("food_chinese", "Chinese Restaurant" if is_en else "中式酒楼饭店", "#d62728", "-"),
    ]
    for code, label, color, ls in food_focus:
        sub = panel_df[panel_df["industry_code"] == code].sort_values("year_month")
        ax.plot(range(len(sub)), sub["real_index"], label=label, color=color, linestyle=ls, linewidth=2.0)
    ax.axvline(
        12,
        color="gray",
        linestyle=":",
        linewidth=1.2,
        label="Official Series Base (2025-01=100)" if is_en else "官方月报起点 (2025-01=100)",
    )
    ax.axhline(100, color="black", linestyle="--", linewidth=0.8, alpha=0.4)
    ax.set_title(
        "(a) Restaurant Sub-Sectors Real E-Payment Index (CPI-Deflated, 2025-01=100)"
        if is_en
        else "(a) 饮食业细分业态实际消费指数 (CPI平减, 2025-01=100)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(tick_labels, rotation=35, fontsize=8)
    ax.set_ylabel("Real E-Payment Index" if is_en else "实际消费指数")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: Retail sub-sectors chain-linked real index
    ax = axes[0, 1]
    retail_focus = [
        ("retail_cosmetics", "Cosmetics & Sanitary Articles" if is_en else "化妆品及卫生用品", "#e377c2", "-"),
        ("retail_watches_jewellery", "Watches, Clocks & Jewellery" if is_en else "钟表及珠宝", "#ff7f0e", "-"),
        ("retail_supermarket", "Supermarket" if is_en else "超级市场", "#1f77b4", "--"),
        ("retail_dept_store", "Department Store" if is_en else "百货", "#d62728", "-"),
    ]
    for code, label, color, ls in retail_focus:
        sub = panel_df[panel_df["industry_code"] == code].sort_values("year_month")
        ax.plot(range(len(sub)), sub["real_index"], label=label, color=color, linestyle=ls, linewidth=2.0)
    ax.axvline(12, color="gray", linestyle=":", linewidth=1.2)
    ax.axhline(100, color="black", linestyle="--", linewidth=0.8, alpha=0.4)
    ax.set_title(
        "(b) Key Retail Sub-Sectors Real E-Payment Index (Sharp Divergence)"
        if is_en
        else "(b) 零售业重点细分业态实际消费指数 (分化极显著)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(tick_labels, rotation=35, fontsize=8)
    ax.set_ylabel("Real E-Payment Index" if is_en else "实际消费指数")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel C: Chain-linking self-consistency validation (2026 reconstructed YoY vs official YoY)
    ax = axes[1, 0]
    mae = val_df["abs_diff_pp"].mean()
    med_err = val_df["abs_diff_pp"].median()
    corr = val_df["official_yoy_pct"].corr(val_df["reconstructed_yoy_pct"])
    ax.scatter(
        val_df["official_yoy_pct"],
        val_df["reconstructed_yoy_pct"],
        alpha=0.72,
        s=32,
        color="#1f77b4",
        edgecolors="white",
        linewidth=0.5,
    )
    lims = [
        min(val_df["official_yoy_pct"].min(), val_df["reconstructed_yoy_pct"].min()) - 3,
        max(val_df["official_yoy_pct"].max(), val_df["reconstructed_yoy_pct"].max()) + 3,
    ]
    ax.plot(
        lims,
        lims,
        "r--",
        linewidth=1.4,
        label="Perfect Consistency (y = x)" if is_en else "完美一致线 (y = x)",
    )
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(
        f"(c) Chain-Linking Consistency Check (2026, n={len(val_df)} | r={corr:.4f})"
        if is_en
        else f"(c) 链式指数还原精度验证 (2026年共{len(val_df)}点 | r={corr:.4f})",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel(
        "Official DSEC 2026 YoY Change (%)" if is_en else "DSEC 官方公布 2026 按年变动 YoY (%)"
    )
    ax.set_ylabel(
        "Reconstructed 2026 YoY Change from MoM Chaining (%)"
        if is_en
        else "MoM 链式重构推算 2026 按年变动 YoY (%)"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")
    ax.text(
        0.96,
        0.06,
        (
            f"Pearson r = {corr:.4f}\nMedian Abs Diff = {med_err:.2f} pp\nMAE = {mae:.2f} pp\n(Outliers reflect early-2025 base revisions)"
            if is_en
            else f"Pearson r = {corr:.4f}\nMedian Abs Diff = {med_err:.2f} pp\nMAE = {mae:.2f} pp\n(个别离群点源于官方2025初口径修订)"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    # Panel D: Macro drivers aligned (2024.01 - 2026.10)
    ax = axes[1, 1]
    m_sub = macro_m[macro_m["year_month"] >= "2024-01"].sort_values("year_month").reset_index(drop=True)
    l1 = ax.plot(
        range(len(m_sub)),
        m_sub["visitor_arrivals"] / 1e6,
        color="#1f77b4",
        linewidth=2.0,
        label="Visitor Arrivals (Millions, Left)" if is_en else "入境旅客总数 (百万人次, 左轴)",
    )
    l2 = ax.plot(
        range(len(m_sub)),
        m_sub["cross_border_vehicles"] / 1e6,
        color="#d62728",
        linewidth=2.0,
        linestyle="--",
        label="Cross-Border Vehicles (Millions, Left)" if is_en else "跨境汽车流量 (百万架次, 左轴)",
    )
    ax.set_ylabel("Millions (Arrivals / Vehicles)" if is_en else "百万人次 / 百万架次")
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(tick_labels, rotation=35, fontsize=8)
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    l3 = ax2.plot(
        range(len(m_sub)),
        m_sub["sameday_share_pct"],
        color="#2ca02c",
        linewidth=1.8,
        linestyle=":",
        marker="o",
        markersize=3,
        label="Same-Day Visitor Share (%, Right)" if is_en else "不过夜旅客占比 (%, 右轴)",
    )
    ax2.set_ylabel("Same-Day Visitor Share (%)" if is_en else "不过夜旅客占比 (%)", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax.set_title(
        "(d) Aligned Core Macro Drivers (2024.01–2026.10)"
        if is_en
        else "(d) 核心宏观驱动变量同步走势 (2024.01–2026.10)",
        fontsize=11,
        fontweight="bold",
    )

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, fontsize=8, loc="upper left")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Parsing 22 monthly e-payment Excel files...")
    epay_raw_df, symbol_log = parse_epayment_excels()
    print(f"      Parsed {len(epay_raw_df)} raw rows across {epay_raw_df['industry_code'].nunique()} categories.")
    print(f"      Special symbol cleanups: {len(symbol_log)}")
    for item in symbol_log:
        print(f"        - {item[0]} | {item[1]}: {item[2]}")

    print("[2/5] Reconstructing chain-linked indices (2024-01 to 2026-10)...")
    epay_panel, val_df = reconstruct_chain_index(epay_raw_df)
    print(
        f"      Reconstructed panel: {len(epay_panel)} rows "
        f"({epay_panel['year_month'].min()} ~ {epay_panel['year_month'].max()}, "
        f"{epay_panel['year_month'].nunique()} months x {epay_panel['industry_code'].nunique()} categories)."
    )
    print(
        f"      2026 YoY self-consistency check ({len(val_df)} obs): "
        f"r = {val_df['official_yoy_pct'].corr(val_df['reconstructed_yoy_pct']):.4f}, "
        f"MAE = {val_df['abs_diff_pp'].mean():.3f} pp, Max Diff = {val_df['abs_diff_pp'].max():.3f} pp."
    )

    print("[3/5] Merging 10 monthly macro CSVs and engineering features...")
    macro_m = load_monthly_macro()
    print(f"      Monthly macro master: {macro_m.shape[0]} months ({macro_m['year_month'].min()} ~ {macro_m['year_month'].max()}), {macro_m.shape[1]} columns.")

    # Merge macro features into e-payment panel & compute CPI-deflated real index
    panel_merged = epay_panel.merge(
        macro_m.drop(columns=["year", "month"]),
        on="year_month",
        how="left",
    )
    panel_merged["real_index"] = panel_merged["nominal_index"] / (panel_merged["cpi_base_202501"] / 100.0)
    panel_merged["log_nominal_index"] = np.log(panel_merged["nominal_index"])
    panel_merged["log_real_index"] = np.log(panel_merged["real_index"])

    # Create wide tables for clustering (34 months x 17 categories)
    wide_nominal = panel_merged.pivot(index="year_month", columns="industry_code", values="nominal_index").reset_index()
    wide_real = panel_merged.pivot(index="year_month", columns="industry_code", values="real_index").reset_index()

    print("[4/5] Merging 6 quarterly macro CSVs...")
    macro_q = load_quarterly_macro()
    print(f"      Quarterly macro master: {macro_q.shape[0]} quarters ({macro_q['year_quarter'].min()} ~ {macro_q['year_quarter'].max()}), {macro_q.shape[1]} columns.")

    # Export all cleaned datasets
    panel_merged.to_csv(PROCESSED_DIR / "epayment_panel_long.csv", index=False, encoding="utf-8-sig")
    wide_nominal.to_csv(PROCESSED_DIR / "epayment_nominal_index_wide.csv", index=False, encoding="utf-8-sig")
    wide_real.to_csv(PROCESSED_DIR / "epayment_real_index_wide.csv", index=False, encoding="utf-8-sig")
    macro_m.to_csv(PROCESSED_DIR / "macro_monthly_master.csv", index=False, encoding="utf-8-sig")
    macro_q.to_csv(PROCESSED_DIR / "macro_quarterly_master.csv", index=False, encoding="utf-8-sig")
    val_df.to_csv(TABLES_DIR / "tab0_chain_index_validation.csv", index=False, encoding="utf-8-sig")

    print("[5/5] Generating Module 1 diagnostic preview figures (CN & EN)...")
    preview_fig_cn = FIGURES_DIR / "fig0_data_prep_preview.png"
    preview_fig_en = FIGURES_DIR / "fig0_data_prep_preview_en.png"
    plot_preview_dashboard(panel_merged, val_df, macro_m, preview_fig_cn, lang="cn")
    plot_preview_dashboard(panel_merged, val_df, macro_m, preview_fig_en, lang="en")
    print(f"      Saved preview figures -> {preview_fig_cn} & {preview_fig_en}")

    # Print missing-value summary for key processed tables
    print("\n=== Data Quality Summary ===")
    print("epayment_panel_long missing counts (key cols):")
    print(panel_merged[["nominal_index", "real_index", "visitor_arrivals", "sameday_share_pct", "cross_border_vehicles", "cpi"]].isna().sum().to_dict())
    print("macro_monthly_master (2024-01~2026-10) missing counts:")
    m24 = macro_m[macro_m["year_month"] >= "2024-01"]
    print(m24[["visitor_arrivals", "sameday_visitors", "overnight_visitors", "hotel_occupancy_rate", "cross_border_vehicles", "cpi"]].isna().sum().to_dict())


if __name__ == "__main__":
    main()
