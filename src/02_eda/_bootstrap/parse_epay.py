"""Bootstrap: parse the 22 DSEC monthly e-payment workbooks into a tidy CSV.

Layout differs by month:
  * regular months: 4 columns -> cumulative / YoY / MoM
  * January issues: 3 columns -> YoY / MoM (cumulative is not published)
so columns are mapped by their header text rather than by position.

Temporary bridge for Module 2 (EDA). Module 1 owns the canonical ETL; this
parser mirrors the official layout so the EDA module can run standalone.
Output: data/04_processed/epay_sector_monthly.csv
"""
from __future__ import annotations

import os
import re
import sys

import openpyxl
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RAW = os.path.join(ROOT, "data", "02_e_payment_raw")
OUT = os.path.join(ROOT, "data", "04_processed")

SECTORS = {
    "food": ["中式酒楼饭店", "西式餐厅", "日韩餐厅", "茶餐厅及粥面店", "快餐店", "其他"],
    "retail": ["超级市场", "药房", "百货", "化妆品及卫生用品", "成人服装", "鞋类", "皮具",
               "钟表及珠宝", "其他"],
}
SECTOR_CODES = {
    ("food", "中式酒楼饭店"): "F1", ("food", "西式餐厅"): "F2", ("food", "日韩餐厅"): "F3",
    ("food", "茶餐厅及粥面店"): "F4", ("food", "快餐店"): "F5", ("food", "其他"): "F6",
    ("retail", "超级市场"): "R1", ("retail", "药房"): "R2", ("retail", "百货"): "R3",
    ("retail", "化妆品及卫生用品"): "R4", ("retail", "成人服装"): "R5", ("retail", "鞋类"): "R6",
    ("retail", "皮具"): "R7", ("retail", "钟表及珠宝"): "R8", ("retail", "其他"): "R9",
}


def cn(text) -> str:
    if text is None:
        return ""
    first = str(text).split("\n")[0]
    return re.sub(r"\s+", "", first)


def column_map(header_cells: list) -> dict[str, int]:
    mapping = {}
    for i, cell in enumerate(header_cells):
        text = str(cell or "")
        first = text.split("\n")[0]
        if "行业" in first:
            mapping["label"] = i
        elif "累计" in first:
            mapping["cum_change"] = i
        elif "按年" in first:
            mapping["yoy"] = i
        elif "按月" in first:
            mapping["mom"] = i
    return mapping


def parse_file(path: str) -> list[dict]:
    year, month = os.path.splitext(os.path.basename(path))[0].split("-")
    ws = openpyxl.load_workbook(path, data_only=True).worksheets[0]
    rows = list(ws.iter_rows(min_row=1, max_row=ws.max_row, max_col=6, values_only=True))

    header_idx = next(
        i for i, r in enumerate(rows)
        if any(str(c or "").split("\n")[0].strip() == "行业" for c in r))
    cmap = column_map(list(rows[header_idx]))

    out, group = [], None
    for row in rows[header_idx + 1:]:
        label = cn(row[cmap["label"]])
        if not label or "注" in label[:2]:
            if label and "注" in label[:2]:
                break
            continue
        if label in ("饮食业", "饮食业"):
            group = "food"
            continue
        if label in ("零售业", "零售业"):
            group = "retail"
            continue
        if group and label in SECTORS[group]:
            out.append({
                "date": f"{year}-{month}-01",
                "group": group,
                "sector": label,
                "sector_code": SECTOR_CODES[(group, label)],
                "cum_change": row[cmap["cum_change"]] if "cum_change" in cmap else None,
                "yoy": row[cmap["yoy"]] if "yoy" in cmap else None,
                "mom": row[cmap["mom"]] if "mom" in cmap else None,
                "source_file": os.path.basename(path),
            })
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    records = []
    for f in sorted(x for x in os.listdir(RAW) if x.endswith(".xlsx")):
        recs = parse_file(os.path.join(RAW, f))
        assert len(recs) == 15, (f, len(recs))
        records.extend(recs)

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    for c in ("cum_change", "yoy", "mom"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values(["date", "sector_code"]).reset_index(drop=True)

    os.makedirs(OUT, exist_ok=True)
    dest = os.path.join(OUT, "epay_sector_monthly.csv")
    df.to_csv(dest, index=False, encoding="utf-8-sig")
    print("wrote", dest, df.shape)
    print("\nNaN counts:")
    print(df[["cum_change", "yoy", "mom"]].isna().sum().to_string())
    print("\nnull MoM months:", df[df["mom"].isna()]["date"].dt.strftime("%Y-%m").unique())


if __name__ == "__main__":
    main()
