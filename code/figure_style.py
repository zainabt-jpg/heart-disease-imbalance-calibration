"""Journal-style defaults for matplotlib figures.

Usage:
    from figure_style import apply_style, PALETTE, save_figure, single_column, double_column
    apply_style()
    fig, ax = plt.subplots(figsize=single_column())
    ...
    save_figure(fig, "figures/fig1_name")  # -> .pdf, .svg, .png (600 dpi)
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito colourblind-safe palette (Okabe & Ito, 2008). Order chosen for contrast.
PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#E69F00",  # orange
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow (use sparingly on white)
    "#000000",  # black
]
# Marker cycle so series stay distinguishable in greyscale.
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

MM = 1 / 25.4  # inches per mm


def single_column(width_mm: float = 88, aspect: float = 0.75):
    """Figure size (inches) for a single journal column."""
    return (width_mm * MM, width_mm * MM * aspect)


def double_column(width_mm: float = 178, aspect: float = 0.45):
    """Figure size (inches) for a full-width figure."""
    return (width_mm * MM, width_mm * MM * aspect)


def apply_style(base_fontsize: float = 8, font: str = "DejaVu Sans"):
    """Set clean, consistent rcParams suitable for print."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font, "Arial", "Helvetica", "Liberation Sans"],
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize + 1,
        "axes.labelsize": base_fontsize,
        "xtick.labelsize": base_fontsize - 1,
        "ytick.labelsize": base_fontsize - 1,
        "legend.fontsize": base_fontsize - 1,
        "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "errorbar.capsize": 2,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,  # embed TrueType so text stays editable
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def panel_label(ax, label: str):
    """Bold panel label (a, b, c...) at the top-left outside the axes."""
    ax.text(-0.12, 1.05, label, transform=ax.transAxes,
            fontweight="bold", va="bottom", ha="left")


def save_figure(fig, stem: str, dpi: int = 600, formats=("pdf", "svg", "png")):
    """Save vector and raster versions; returns list of written paths."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        p = stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=dpi if ext in ("png", "tif", "tiff", "jpg") else None)
        paths.append(str(p))
    return paths
