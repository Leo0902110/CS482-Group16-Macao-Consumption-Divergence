"""Bootstrap: download DSEC macro series into the repo's data/ folders.

Temporary bridge for Module 2 (EDA). Module 1 owns data acquisition and the
canonical `data/04_processed/panel_monthly.csv`; this script only exists so the
EDA module can run before Module 1's pipeline lands. Delete it once
`data/04_processed/panel_monthly.csv` is committed by Module 1.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
API = "https://www.dsec.gov.mo/TimeSeriesApi/App/IndicatorValue/LatestSameStartPeriod"

# key, indicator id, period, english label, unit, source node description
MONTHLY = [
    ("visitors_total", 14023, "M", "Total visitor arrivals", "person-trips", "入境旅客 - 入境方式合计"),
    ("visitors_daytrip", 14035, "M", "Same-day visitor arrivals", "person-trips", "不过夜旅客"),
    ("visitors_overnight", 57238, "M", "Overnight visitor arrivals", "person-trips", "留宿旅客"),
    ("visitors_package", 26001, "M", "Package-tour visitors", "person-trips", "参团旅客 - 總数"),
    ("hotel_occupancy", 13005, "M", "Hotel occupancy rate", "%", "酒店业场所入住率"),
    ("hotel_guests", 25034, "M", "Hotel guests", "person-trips", "住客数目 - 總数"),
    ("hotel_los", 25245, "M", "Average length of stay", "nights", "住客平均留宿时间 - 總数"),
    ("cross_border_cars", 12018, "M", "Cross-border car flows", "vehicle-trips", "跨境汽车流量 - 合计"),
    ("residents_out_package", 13010, "M", "Outbound residents via package tours", "person-trips", "随团外游居民"),
    ("residents_out_fit", 26170, "M", "Outbound residents (non-package)", "person-trips", "非随团外游居民"),
    ("cpi_index", 6003, "M", "Composite CPI (total index)", "index", "综合消费物价指数 - 總指数"),
    ("cpi_yoy", 6021, "M", "Composite CPI YoY inflation", "%", "综合消费物价指数按年变动"),
    ("gaming_revenue", 1216, "M", "Gross gaming revenue", "MOP million", "博彩毛收入 - 總数"),
]

QUARTERLY = [
    ("retail_sales", 7002, "Q", "Retail sales value", "MOP million", "零售业销售额 - 總额"),
    ("visitor_spend_pc", 14211, "Q", "Per-capita non-gaming visitor spending", "MOP", "旅客人均非博彩消费 - 總体"),
    ("visitor_spend_pc_overnight", 14417, "Q", "Per-capita spending, overnight visitors", "MOP", "留宿旅客人均非博彩消费 - 總体"),
    ("visitor_spend_pc_daytrip", 14433, "Q", "Per-capita spending, same-day visitors", "MOP", "不过夜旅客人均非博彩消费 - 總体"),
    # 注意：旅客人均购物消费（14146）在时间序列库中仅有 2010 年数据，模块 2 不引用；
    # 若模块 4 需要，请改用「旅客非博彩消费 - 主要购物消费类别明细」下的子项。
]


def fetch(ids: list[int], period: str, num: int = 120) -> dict[int, list[dict]]:
    body = {"language": "zh-cn", "type": "VAL", "year": None, "dataPeriod": period,
            "num": num, "indicator_ids": ids}
    req = urllib.request.Request(
        API, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"}, method="POST")
    with urllib.request.urlopen(req, timeout=180) as r:
        payload = json.loads(r.read().decode("utf-8"))
    out: dict[int, list[dict]] = {}
    for item in payload.get("Value") or []:
        out[int(item["indicatorId"])] = item.get("dsecIndicatorData") or []
    return out


def period_date(year: int, pid: int, period: str) -> str:
    if period == "M":
        return f"{year}-{pid:02d}-01"
    # DSEC encodes quarters as 21..24 in some tables, 1..4 in others
    q = pid - 20 if pid > 20 else pid
    month = q * 3
    return f"{year}-{month:02d}-01"


def write_csv(path: str, rows: list[tuple[str, float]], label: str, unit: str) -> None:
    rows = sorted(rows)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        fh.write(f"date,value,unit,label\n")
        for d, v in rows:
            fh.write(f"{d},{v},{unit},\"{label}\"\n")
    print(f"  {os.path.basename(path)}: {len(rows)} rows ({rows[0][0]} .. {rows[-1][0]})")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    mon_dir = os.path.join(ROOT, "data", "01_macro_monthly")
    q_dir = os.path.join(ROOT, "data", "03_macro_quarterly")
    os.makedirs(mon_dir, exist_ok=True)
    os.makedirs(q_dir, exist_ok=True)

    print("monthly series")
    got = fetch([x[1] for x in MONTHLY], "M")
    for key, iid, _, label, unit, _src in MONTHLY:
        rows = [(period_date(int(r["Year"]), int(r["PeriodID"]), "M"), float(r["IndicatorValue"]))
                for r in got.get(iid, []) if r.get("IndicatorValue") is not None]
        if not rows:
            print(f"  !! empty: {key} ({iid})")
            continue
        write_csv(os.path.join(mon_dir, f"{key}.csv"), rows, label, unit)

    print("quarterly series")
    gotq = fetch([x[1] for x in QUARTERLY], "Q")
    for key, iid, _, label, unit, _src in QUARTERLY:
        rows = [(period_date(int(r["Year"]), int(r["PeriodID"]), "Q"), float(r["IndicatorValue"]))
                for r in gotq.get(iid, []) if r.get("IndicatorValue") is not None]
        if not rows:
            print(f"  !! empty: {key} ({iid})")
            continue
        write_csv(os.path.join(q_dir, f"{key}.csv"), rows, label, unit)


if __name__ == "__main__":
    main()
