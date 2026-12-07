"""Shared configuration for the Module 2 EDA (paths, labels, plotting style)."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# --------------------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA_PROCESSED = os.path.join(ROOT, "data", "04_processed")
PANEL_CSV = os.path.join(DATA_PROCESSED, "epayment_panel_long.csv")
MACRO_CSV = os.path.join(DATA_PROCESSED, "macro_monthly_master.csv")
OUT_FIG = os.path.join(ROOT, "outputs", "figures")
OUT_TAB = os.path.join(ROOT, "outputs", "tables")
DIAG_CSV = os.path.join(OUT_TAB, "tab0_chain_index_validation.csv")

os.makedirs(OUT_FIG, exist_ok=True)
os.makedirs(OUT_TAB, exist_ok=True)

# ------------------------------------------------------------------------- labels
SECTOR_EN = {
    "F1": "Chinese Restaurant",
    "F2": "Western Restaurant",
    "F3": "Japanese & Korean",
    "F4": "Local Cafe & Noodle",
    "F5": "Fast Food",
    "F6": "Food - Others",
    "R1": "Supermarket",
    "R2": "Pharmacy",
    "R3": "Department Store",
    "R4": "Cosmetics & Hygiene",
    "R5": "Adults' Clothing",
    "R6": "Footwear",
    "R7": "Leather Goods",
    "R8": "Watches & Jewellery",
    "R9": "Retail - Others",
}
GROUP_LABEL = {"food": "Food & Beverage", "retail": "Retail Trade"}
GROUP_EN = {"food": "Food & Beverage", "retail": "Retail Trade"}

#: groups of sectors used in narrative / ordering
FOOD_ORDER = ["F1", "F2", "F3", "F4", "F5", "F6"]
RETAIL_ORDER = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9"]

# ------------------------------------------------------------------------ palette
C_FOOD = "#1f6f8b"
C_RETAIL = "#c8553d"
C_GREY = "#9aa5b1"
C_ACCENT_UP = "#d64545"
C_ACCENT_DOWN = "#2f6db3"

FOOD_COLORS = ["#0b3954", "#1f6f8b", "#3f9bb5", "#7fc4d6", "#0f7b6c", "#4cb391"]
RETAIL_COLORS = ["#4a1c1c", "#7f2b1f", "#c8553d", "#e08d5f", "#b8860b", "#8e6c3a",
                 "#a33d6a", "#d64545", "#e07b39"]

# --------------------------------------------------------------------- plot style
FIGSIZE_WIDE = (13.2, 6.6)
DPI = 300


def setup_style() -> None:
    """Register an available CJK font and apply a clean report style."""
    preferred = ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DengXian"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f in available), None)
    if chosen is None:
        # direct file registration as a last resort
        for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\NotoSansSC-VF.ttf"):
            if os.path.exists(path):
                font_manager.fontManager.addfont(path)
                chosen = font_manager.FontProperties(fname=path).get_name()
                break
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ([chosen] if chosen else []) + ["DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 110,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#4a4a4a",
        "axes.linewidth": 0.8,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "grid.color": "#dfe3e8",
        "grid.linewidth": 0.6,
    })
