"""Minimal client for the DSEC time-series API (used only by bootstrap scripts)."""
from __future__ import annotations

import json
import urllib.request

API = "https://www.dsec.gov.mo/TimeSeriesApi/App/IndicatorValue/LatestSameStartPeriod"


def fetch_values(indicator_ids: list[int], period: str = "M", num: int = 120,
                 value_type: str = "VAL", language: str = "zh-cn") -> dict[int, list[dict]]:
    body = {"language": language, "type": value_type, "year": None,
            "dataPeriod": period, "num": num, "indicator_ids": list(indicator_ids)}
    req = urllib.request.Request(
        API, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
        method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return {int(item["indicatorId"]): item.get("dsecIndicatorData") or []
            for item in payload.get("Value") or []}


def to_series(rows: list[dict], period: str = "M") -> list[tuple[str, float]]:
    out = []
    for r in rows:
        if r.get("IndicatorValue") is None:
            continue
        year, pid = int(r["Year"]), int(r["PeriodID"])
        if period == "M":
            date = f"{year}-{pid:02d}-01"
        else:
            q = pid - 20 if pid > 20 else pid
            date = f"{year}-{q * 3:02d}-01"
        out.append((date, float(r["IndicatorValue"])))
    return sorted(out)
