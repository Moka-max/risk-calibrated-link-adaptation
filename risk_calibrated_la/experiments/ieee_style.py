"""
IEEE Publication Plotting Style Configuration.
Ensures all generated figures conform to IEEE Transactions / Communications Letters guidelines:
- Dimensions: 3.5 in (single-column) or 7.16 in (double-column)
- Typography: Times / Serif family with STIX math fonts
- Font sizes: 8-9.5 pt for optimal legibility at 100% column scaling
- Inward tick marks, subtle grid, and distinct grayscale-distinguishable line styles/markers
- High resolution: 300+ DPI with tight bounding boxes
"""

import matplotlib.pyplot as plt

# Standard IEEE Figure Widths (in inches)
IEEE_ONE_COLUMN = (3.5, 2.7)
IEEE_ONE_COLUMN_TALL = (3.5, 3.0)
IEEE_ONE_COLUMN_SQ = (3.5, 3.3)
IEEE_DOUBLE_COLUMN = (7.16, 2.5)
IEEE_DOUBLE_COLUMN_TALL = (7.16, 3.0)

# Colorblind-safe publication palette (distinguishable in color and grayscale)
IEEE_COLORS = {
    "B-1: Fixed MCS":             "#555555",
    "B-2: Instantaneous-CSI":     "#7570b3",
    "B-3: Point-Prediction GRU":  "#d95f02",
    "B-4: Gamma-GRU + Fixed Risk":"#e7298a",
    "B-5: Proposed Method":        "#1b9e77",
    "B-5: Proposed + Drift UCB":   "#005a32",
    "B-6: 3GPP OLLA Baseline":    "#1f78b4",
    "B-7: Naive Fallback Baseline":"#8c564b",
    "Capacity":                   "#111111",
    "Target":                     "#b2182b",
}

IEEE_MARKERS = {
    "B-1: Fixed MCS":             "s",
    "B-2: Instantaneous-CSI":     "^",
    "B-3: Point-Prediction GRU":  "v",
    "B-4: Gamma-GRU + Fixed Risk":"D",
    "B-5: Proposed Method":        "o",
    "B-5: Proposed + Drift UCB":   "p",
    "B-6: 3GPP OLLA Baseline":    "X",
    "B-7: Naive Fallback Baseline":"P",
}

IEEE_LINESTYLES = {
    "B-1: Fixed MCS":             "-",
    "B-2: Instantaneous-CSI":     "-.",
    "B-3: Point-Prediction GRU":  "--",
    "B-4: Gamma-GRU + Fixed Risk":":",
    "B-5: Proposed Method":        "-",
    "B-5: Proposed + Drift UCB":   "--",
    "B-6: 3GPP OLLA Baseline":    "-.",
    "B-7: Naive Fallback Baseline":":",
}


def apply_ieee_style():
    """Applies IEEE publication formatting to matplotlib global rcParams."""
    plt.rcParams.update({
        # Font family: Times New Roman / Serif
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        
        # Font sizes (calibrated for 3.5" column width without downscaling distortion)
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.5,
        "legend.title_fontsize": 8.0,
        "figure.titlesize": 9.5,
        
        # Grid: subtle dotted
        "axes.grid": True,
        "grid.linestyle": ":",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.5,
        "grid.color": "#b0b0b0",
        "axes.axisbelow": True,
        
        # Lines and markers
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "lines.markeredgewidth": 1.0,
        
        # Ticks: inward on all four spines (IEEE standard)
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        
        # Spines
        "axes.linewidth": 0.8,
        
        # Saving
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })
