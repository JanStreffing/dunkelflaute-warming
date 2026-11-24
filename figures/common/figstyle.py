"""
Shared figure settings for the AWI-ESM3 CMIP7 papers: style, sizes, colour roles, PuOr_r levels, saving.

    import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
    import figstyle as fs
    fig = plt.figure(figsize=fs.size("mid", 10))      # 12 cm wide, 10 cm high
    ...
    fs.save(fig, "climate_sensitivity")               # graphics/climate_sensitivity.png (600 dpi)

Rules (skill paper-figures): draw at final size, never scale in LaTeX; use the narrowest width that works;
same colour for the same experiment in every figure of both papers; observations black; biases PuOr_r.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
GRAPHICS = os.path.normpath(os.path.join(HERE, "..", "..", "graphics"))
plt.style.use(os.path.join(HERE, "awiesm3.mplstyle"))

CM = 1 / 2.54
WIDTH_CM = {"single": 8.3, "mid": 12.0, "full": 17.0}   # GMD: one column, intermediate, two columns


def size(width, height_cm):
    """figsize in inches for a named width ('single', 'mid', 'full') or a width in cm."""
    w = WIDTH_CM.get(width, width)
    return (w * CM, height_cm * CM)


# --- colour roles (fixed across both papers) ----------------------------------------------------------------------
# Experiments. abrupt-4xCO2 and 1pctCO2 take the dark ends of PuOr; scenarios follow the IPCC AR6 SSP colours
# of the nearest SSP (provisional until ScenarioMIP publishes CMIP7 colours; notes/ipcc_graphics_research.md).
EXP = {
    "piControl":    "0.6",
    "historical":   "#00008b",    # darkblue, as in Streffing et al. (2022)
    "abrupt4xCO2":  "#e66101",    # PuOr dark orange
    "1pctCO2":      "#5e3c99",    # PuOr dark purple
    "scen7-vl":     "#00add0",    # AR6 SSP1-1.9 (0 173 207)
    "scen7-l":      "#173c66",    # AR6 SSP1-2.6 (23 60 102)
    "scen7-m":      "#f79420",    # AR6 SSP2-4.5 (247 148 32)
    "scen7-h":      "#e71d25",    # AR6 SSP3-7.0 (231 29 37)
    "esm-piControl": "0.6",
    "esm-hist":     "#00008b",
}
OBS = "black"                     # observations and reanalyses
MODEL = "#b2182b"                 # AWI-ESM3 in comparisons with other models (summary markers)
PREDECESSOR = "#2166ac"           # AWI-CM-1-1-MR / AWI-CM3 (open markers)
ENSEMBLE = "0.35"                 # other models (CMIP6 dots)
RANGE = "0.88"                    # assessed ranges (AR6 likely), shading
CONTEXT = "0.6"                   # context lines (piControl variability, zero lines are black)

# Default PuOr_r levels (Streffing et al. 2022): symmetric, non-linear, white band around zero.
LEVELS = {
    "temperature": [0.2, 0.6, 1, 2, 3, 5, 8],          # K
    "precipitation": [0.1, 0.3, 0.5, 1, 2, 4],         # mm d-1 (use reverse=True: wet = purple)
}


def diverging(levels, reverse=False):
    """PuOr_r colormap and norm for symmetric levels; the band between -levels[0] and +levels[0] is white."""
    bounds = [-v for v in levels[::-1]] + list(levels)
    n = len(bounds) - 1                                   # odd number of classes, the middle one is white
    base = plt.get_cmap("PuOr" if reverse else "PuOr_r")
    colours = base(np.linspace(0.05, 0.95, n))
    colours[n // 2] = (1, 1, 1, 1)
    cmap = ListedColormap(colours)
    cmap.set_under(base(0.0))
    cmap.set_over(base(1.0))
    return cmap, BoundaryNorm(bounds, n)


def panel_label(ax, letter):
    """'(a)' in bold at the top left (GMD: lower case in brackets). Uses the left title slot, so constrained
    layout keeps it inside the figure; a short centred title can still go into ax.set_title()."""
    ax.set_title(f"({letter})", loc="left", fontsize=8, fontweight="bold", pad=3)


def stats_box(ax, rmsd, bias, unit=""):
    """Boxed rmsd/bias label in the lower left of a bias map (as in Streffing et al. 2022)."""
    ax.text(0.02, 0.04, f"rmsd = {rmsd:.2f}{unit}\nbias = {bias:+.2f}{unit}", transform=ax.transAxes,
            fontsize=6, va="bottom", ha="left", bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="0.3", lw=0.4))


def save(fig, name):
    """Write graphics/<name>.png at 600 dpi (no PDFs, Jan 2026-10-23). No tight bbox: the size stays as drawn, so
    include it with \\includegraphics[width=<drawn width>cm]{graphics/<name>.png} and the text stays 7 pt."""
    path = os.path.join(GRAPHICS, f"{name}.png")
    fig.savefig(path, dpi=600)
    mb = os.path.getsize(path) / 2**20
    w, h = fig.get_size_inches() / CM
    print(f"{path} ({w:.1f} x {h:.1f} cm -> \\includegraphics[width={w:.1f}cm], {mb:.2f} MB)"
          f"{'  WARNING: GMD limit is 5 MB' if mb > 5 else ''}")
    return path
