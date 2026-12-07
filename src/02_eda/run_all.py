"""Run the whole Module 2 (EDA) pipeline.

Usage
    python src/02_eda/run_all.py

Inputs
    data/04_processed/epayment_panel_long.csv   (Module 1 canonical output)

Outputs
    outputs/figures/fig1_subsector_divergence.png
    outputs/figures/fig2_macro_micro_correlation.png
    outputs/figures/fig3_seasonality.png            (supplementary)
    outputs/tables/tab1_descriptive_stats.csv
    outputs/tables/tab2_divergence_by_month.csv
    outputs/tables/tab3_correlation_spearman.csv
    outputs/tables/tab3b_correlation_pvalues.csv
    outputs/tables/tab4_seasonality_month_effects.csv
    outputs/tables/tab5_key_findings.csv
"""
from __future__ import annotations

import sys
import time

import eda_config


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    eda_config.setup_style()

    import fig1_divergence
    import fig2_correlation
    import fig3_seasonality
    import key_findings

    steps = [
        ("fig1 / tab1 / tab2 - divergence", fig1_divergence.main),
        ("fig2 / tab3 - correlation", fig2_correlation.main),
        ("fig3 / tab4 - seasonality", fig3_seasonality.main),
        ("tab5 - key findings", key_findings.main),
    ]
    for name, fn in steps:
        t0 = time.time()
        print(f"\n=== {name} ===")
        fn()
        print(f"--- {name}: {time.time() - t0:.1f}s")
    print("\nAll Module 2 outputs regenerated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
