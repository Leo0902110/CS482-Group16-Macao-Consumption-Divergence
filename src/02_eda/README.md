# Module 2: Exploratory Data Analysis (EDA) and Core Visualisation

> Owner: Yi Zhenming (108380) · CS482 Data Science, Fall 2026 · Group 16
> Report section: **3.1** (`report/drafts/sec3_1_eda.md` / `.docx`)
> Answers RQ1 (measurement of divergence) and provides the evidence base for RQ2; feeds Modules 3 (clustering) and 4 (regression).

---

## 1. What this module delivers

| Task (PROPOSAL §4, Module 2) | Implementation here |
| :-- | :-- |
| Descriptive statistics for the 15 sub-sectors and macro indicators | `outputs/tables/tab1_descriptive_stats.csv` |
| Seasonality and holiday effects | `fig3_seasonality.py` → Figure 3 + `tab4_seasonality_month_effects.csv` |
| "Arrivals growth vs sub-sector divergence" scissors gap | `fig1_divergence.py` → Figure 1 + `tab2_divergence_by_month.csv` |
| Two information-dense core figures | Figure 1 (divergence + scissors gap), Figure 2 (macro–micro correlation heatmap) |
| Section 3.1 draft | `report/drafts/sec3_1_eda.{md,docx}` |

---

## 2. Layout and how to run

```text
src/02_eda/
├── eda_config.py          # paths, sector labels, palette, CJK font and plot style
├── eda_io.py              # load/validate panel_monthly.csv, derive YoY, YTD, macro drivers
├── eda_stats.py           # descriptive stats, cross-sectional dispersion, seasonality, Spearman tests
├── fig1_divergence.py     # Figure 1 + tab1 + tab2
├── fig2_correlation.py    # Figure 2 + tab3 + tab3b
├── fig3_seasonality.py    # Figure 3 (supplementary) + tab4
├── key_findings.py        # every number quoted in the text -> tab5_key_findings.csv
├── run_all.py             # regenerate all figures and tables
└── _bootstrap/            # temporary data bridge (delete once Module 1's panel lands)
    ├── fetch_macro.py         # DSEC time-series API -> data/01_macro_monthly, 03_macro_quarterly
    ├── parse_epay.py          # 22 monthly xlsx -> data/04_processed/epay_sector_monthly.csv
    ├── build_panel.py         # index reconstruction + macro merge -> panel_monthly.csv
    └── dsec_api.py            # DSEC API client
```

```bash
pip install -r requirements.txt
python src/02_eda/_bootstrap/fetch_macro.py    # only if data/01_*, 03_* are missing
python src/02_eda/_bootstrap/parse_epay.py     # only if data/04_processed is missing
python src/02_eda/_bootstrap/build_panel.py
python src/02_eda/run_all.py                   # regenerates every figure and table (~2 s)
```

> **Handover from Module 1.** `run_all.py` depends only on `data/04_processed/panel_monthly.csv`.
> Once Module 1's cleaned panel is on `main`, run `run_all.py` directly and delete `_bootstrap/`.
> If the two index definitions differ (see §4), Module 1's version wins: only `eda_io.load_panel()` needs touching.

---

## 3. Data contract (Module 1 → Module 2)

`data/04_processed/panel_monthly.csv` — **long format**, one row per sub-sector per month:

| Column | Meaning | Type / unit |
| :-- | :-- | :-- |
| `date` | first day of the month | `YYYY-MM-01` |
| `sector_code` | sub-sector code F1–F6 / R1–R9 | str |
| `sector` | official Chinese name | str |
| `group` | `food` / `retail` | str |
| `epay_index` | e-payment transaction index, **Jan 2025 = 100** (2024 back-cast from YoY) | float |
| `mom` / `yoy` / `cum_change` | official month-on-month / year-on-year / year-to-date change | % |
| `visitors_total`, `visitors_daytrip`, `visitors_overnight`, `visitors_package`, `hotel_occupancy`, `hotel_guests`, `hotel_los`, `cross_border_cars`, `residents_out_*`, `cpi_index`, `cpi_yoy`, `gaming_revenue` | macro drivers | persons / % / vehicle trips |
| `overnight_share`, `visitors_yoy`, `cars_yoy`, `cpi_rel` | derived | — |

Required columns are listed in `eda_io.REQUIRED_COLUMNS`; a missing column raises `SchemaError` with an explicit message.

---

## 4. Index reconstruction (agrees with Module 1)

The 22 official monthly workbooks publish **rates only** (MoM / YoY / cumulative, one decimal), never levels. Two estimators:

1. **Chain** (the original PROPOSAL method): `I_t = I_{t-1} × (1 + MoM_t/100)`, Jan 2025 = 100.
2. **Log least squares** (default here): fit `I_t/I_{t-1} = 1+MoM_t` and `I_t/I_{t-12} = 1+YoY_t` jointly, minimising log residuals.

Why not pure chaining: 22 rounded month-on-month rates accumulate error. For small, volatile sub-sectors (leather goods, department stores, western restaurants) the chained path ends up **10–20 pp** away from the published YoY after twelve months (per-sector residuals are in `index_fit_diagnostics.csv`). After reconciliation:

* reconstructed 2026 Jan–Oct cumulative change differs from the published value by **0.06 pp on average, 0.25 pp at most**;
* trajectories are smooth, with no artificial "January jump".

The convention is therefore: **all numeric claims use published values (`cum_change`, `yoy`); the index is used only to describe the path**. Figure 1b and every number in the text are official values.

Switch method with `INDEX_METHOD=chain python src/02_eda/_bootstrap/build_panel.py`.

---

## 5. Outputs

| File | Content | Used for |
| :-- | :-- | :-- |
| `fig1_subsector_divergence.png` | (a) index paths for 15 sub-sectors, Jan 2025 – Oct 2026, CNY windows shaded; (b) 2026 YTD change ranking with the arrivals growth line | Report Figure 1; RQ1 |
| `fig2_macro_micro_correlation.png` | 15 sub-sectors × 8 macro drivers, Spearman ρ with significance stars, 2026 YTD bars on the right | Report Figure 2; RQ2 evidence |
| `fig3_seasonality.png` | (a) 2025 vs 2026 MoM profile (Lunar New Year shifts); (b) MoM distribution by calendar month + Kruskal–Wallis | Supplementary figure |
| `tab1_descriptive_stats.csv` | descriptive statistics + official cumulative change + reconstruction gap | Report Table 1 |
| `tab2_divergence_by_month.csv` | monthly cross-sectional s.d. / range / IQR / Gini / share below arrivals | Report Table 2 |
| `tab3_*.csv` | Spearman ρ and two-sided p-values | data behind Figure 2 |
| `tab4_seasonality_month_effects.csv` | mean MoM by calendar month, by group | data behind Figure 3 |
| `tab5_key_findings.csv` | the 30+ numbers quoted in the text | verification |

All figures are 300 DPI, white background, Microsoft YaHei / Noto Sans SC fallback for CJK source labels.

---

## 6. Key findings (Jan–Oct 2026)

* Arrivals **+8.6%**, but same-day visitors **+14.5%**, overnight **+0.3%**, package tours **−11.9%**, hotel guests **−0.8%**; overnight share 41.7% → **38.5%**.
* Sub-sector cumulative change spans **−5.6% (department stores) to +36.3% (cosmetics & sanitary articles)**: a **41.9 pp** spread, cross-sectional s.d. 12.3 pp; **73%** of sub-sectors grow slower than arrivals.
* Monthly cross-sectional s.d. rises from 9.0 pp (2025) to **14.5 pp** (2026): divergence is widening.
* Correlation structure: Chinese restaurants / fast food co-move with arrivals (ρ ≈ 0.77 / 0.61); luxury retail is negatively correlated with cross-border cars (watches −0.78) and positively with the CPI (0.85); department stores track hotel guests (0.78).
* Seasonality: October MoM **+19.6%**, September **−15.3%**, Kruskal–Wallis p < 0.001; the moving Lunar New Year makes calendar-month effects unstable.

---

## 7. Limitations and handover

**Limitations** (also stated in Section 3.1 and Section 5):

1. Only 22 months (Jan 2025 – Oct 2026); 2024 is back-cast from YoY, so seasonality is descriptive and should not be extrapolated.
2. Correlations use monthly YoY changes; common trends can create spurious association. Causal/elasticity claims belong to Module 4 and Module 5 diagnostics.
3. E-payment data cover the major acquirers only (≈95% of Macao's e-payment value) and exclude cash, so they are not industry revenue.

**To Module 3 (clustering):** `epay_index` in `panel_monthly.csv` is already a comparable series (Jan 2025 = 100); the two ends of Figure 1b are natural anchors for cluster naming.

**To Module 4 (regression):** candidate regressors are `overnight_share`, `visitors_daytrip`, `cross_border_cars`, `hotel_guests`, `cpi_yoy`; **use lunar-aligned holiday dummies**, not calendar-month dummies.

**To Module 5 (evaluation/formatting):** Figures 1 and 2 occupy ≈0.9 A4 pages at 15.8 cm width. If space is tight, shrink Figure 2 to 12 cm or move it to an appendix and cut the 3.1 text to ~0.5 page (it is currently ≈0.7 page).
