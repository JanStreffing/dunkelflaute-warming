"""
fig:regions (Supplementary Fig.) - the 24 Northern-Hemisphere land regions, replacing the coordinate table
tab:regions (Jan 2026-11-09).

  (a) all 24 regions between 20 and 67 N; (b) Europe, with the Germany land polygon.
  Thick outlines: the eight European regions of the regime, gradient and co-occurrence analyses.
  (Until 2026-11-10 six sunny regions were drawn dashed as wind-only; that exclusion was a threshold-grid bug,
  fixed in region_events.extend_up, and all 24 regions now enter both metrics.)
  Each region uses the land cells (land fraction >= 0.5) inside its box; Germany is the national land polygon.

Source of the boxes: analysis repo dunkelflaute/scripts/regions/regions.py (REGION_BOXES, DE_LAND), read directly.
Environment: module load python3/2025.01-gcc-13.3.0 (cartopy 0.24). Output: graphics/regions_map.png
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import figstyle as fs                       # noqa: E402
import dfroles as dr                        # noqa: E402
import cartopy.crs as ccrs                  # noqa: E402
import cartopy.feature as cfeature          # noqa: E402
import matplotlib.pyplot as plt             # noqa: E402
from matplotlib.lines import Line2D         # noqa: E402
from matplotlib.patches import Patch, Rectangle   # noqa: E402
import shapely.geometry as sgeom            # noqa: E402
import matplotlib.patheffects as pe         # noqa: E402

AN = "/work/ab0246/a270092/software/dark-doldrums-project"
sys.path.insert(0, f"{AN}/dunkelflaute/scripts/regions")
import regions as rg                        # noqa: E402

EUROPE = ["FR", "IB", "UK", "PL", "SC", "IT", "BK"]          # plus DE: the eight European regions
WIND_ONLY = []
COL_EU = dr.RUN["9km"]
COL_OTHER = "0.25"
DE_FILL = "#f2b134"
PC = ccrs.PlateCarree()


def germany():
    g = json.load(open(rg.DE_LAND))["features"][0]["geometry"]
    return sgeom.shape(g)


def draw(ax, boxes, label_size, label=True):
    ax.add_feature(cfeature.LAND, facecolor="0.93", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="0.55", zorder=1)
    ax.add_feature(cfeature.BORDERS, linewidth=0.2, edgecolor="0.7", zorder=1)
    ax.add_geometries([germany()], PC, facecolor=DE_FILL, edgecolor="0.2", linewidth=0.4, zorder=2)
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    for k, (la0, la1, lo0, lo1) in boxes.items():
        eu = k in EUROPE
        col = COL_EU if eu else COL_OTHER
        ax.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, transform=PC, fill=False, edgecolor=col,
                               linewidth=1.1 if eu else 0.6,
                               linestyle=(0, (2.5, 1.5)) if k in WIND_ONLY else "-", zorder=3))
        if not label:
            continue
        inside = (lo1 - lo0) >= 7.5
        x, y = (lo0 + lo1) / 2, ((la0 + la1) / 2 if inside else la1 + 0.5)
        ax.text(x, y, k.replace("_", " "), transform=PC, ha="center", va="center" if inside else "bottom",
                fontsize=label_size, color=col, zorder=4, path_effects=halo)


def main():
    boxes = dict(rg.REGION_BOXES)
    assert len(boxes) == 23 and set(EUROPE) <= set(boxes)
    fig = plt.figure(figsize=fs.size("full", 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.75], width_ratios=[1.0, 1.0])
    a = fig.add_subplot(gs[0, :], projection=PC)
    a.set_extent([-128, 146, 18, 68], crs=PC)
    draw(a, {k: v for k, v in boxes.items() if k not in EUROPE}, 4.8)
    draw(a, {k: v for k, v in boxes.items() if k in EUROPE}, 4.8, label=False)
    a.add_patch(Rectangle((-12, 34.5), 42, 31.5, transform=PC, fill=False, edgecolor="0.4", lw=0.5,
                          ls=":", zorder=5))
    fs.panel_label(a, "a")
    b = fig.add_subplot(gs[1, 0], projection=PC)
    b.set_extent([-12, 30, 34.5, 66], crs=PC)
    draw(b, {k: v for k, v in boxes.items() if k in EUROPE}, 6.0)
    b.text(10.4, 51.1, "DE", transform=PC, ha="center", va="center", fontsize=6.0, color="0.1", zorder=5)
    fs.panel_label(b, "b")
    lg = fig.add_subplot(gs[1, 1])
    lg.axis("off")
    h = [Line2D([], [], color=COL_EU, lw=1.1, label="European regions (regimes,\ngradients, co-occurrence)"),
         Line2D([], [], color=COL_OTHER, lw=0.6, label="other regions"),
         Patch(facecolor=DE_FILL, edgecolor="0.2", lw=0.4, label="Germany, national land polygon")]
    lg.legend(handles=h, loc="center left", fontsize=6.5, handlelength=2.0, labelspacing=1.0, frameon=False)
    print("regions:", 1 + len(boxes), "| European:", ["DE"] + EUROPE)
    fs.save(fig, "regions_map")


if __name__ == "__main__":
    main()
