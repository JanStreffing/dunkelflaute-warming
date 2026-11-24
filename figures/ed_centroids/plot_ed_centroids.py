"""
fig:ed_centroids (Extended Data) - the four ERA5 winter weather regimes: mean sea-level pressure anomaly of each
k-means centroid, with the position of its strongest high (H) and low (L).

Regimes (methods_notes Sect. 13): ERA5 Sep-Mar daily msl, winters 1979/80-2024/25, 20-80 N, 80 W-40 E, anomalies
from a smooth seasonal cycle, first 10 EOFs, k-means k = 4 (Michelangeli et al., 1995; Cassou, 2008). The maps show
the mean anomaly of the days in each cluster. Frequencies in the panel titles.
Data: data/ed_centroids.npz from reduce_ed_centroids.py (which also prints the position diagnostics).
Environment: levante, module load python3/2025.01-gcc-13.3.0 (cartopy 0.24).  Output: graphics/ed_centroids.png
"""
import os
import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import figstyle as fs  # noqa: E402
import dfroles as dr  # noqa: E402,F401  (font)

Z = np.load(os.path.join(HERE, "data", "ed_centroids.npz"))
LAT, LON, CEN = Z["lat"], Z["lon"], Z["centroid_hPa"]
NAMES = [str(n) for n in Z["names"]]
TITLE = {"NAO+": "NAO+", "NAO-": "NAO−", "ScBL": "Scandinavian blocking", "AR": "Atlantic ridge"}
LEVELS = [1, 2, 4, 6, 9, 12, 15]                       # hPa, symmetric, white band within +-1 hPa
cmap, norm = fs.diverging(LEVELS)
PC = ccrs.PlateCarree()

fig, axs = plt.subplots(2, 2, figsize=fs.size("mid", 7.6), subplot_kw=dict(projection=PC))   # the domain fills the frame
LONS, LATS = np.meshgrid(LON, LAT)
for k, (ax, n) in enumerate(zip(axs.ravel(), NAMES)):
    c = CEN[k]
    ax.set_extent([-80, 40, 20, 80], PC)
    ax.set_aspect("auto")
    m = ax.contourf(LONS, LATS, c, levels=norm.boundaries, cmap=cmap, norm=norm, extend="both", transform=PC,
                    transform_first=True, zorder=1)
    ax.coastlines(resolution="110m", linewidth=0.3, color="0.3", zorder=2)
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.2, edgecolor="0.45", zorder=2)
    for f, sym in ((np.argmax, "H"), (np.argmin, "L")):
        i, j = np.unravel_index(f(c), c.shape)
        ax.text(LON[j], LAT[i], sym, transform=PC, ha="center", va="center", fontsize=7, fontweight="bold",
                color="black", zorder=3)
    ax.set_title(f"{TITLE[n]} ({100 * Z['freq'][k]:.0f} %)", fontsize=7, pad=3)
    fs.panel_label(ax, "abcd"[k])
    ax.spines["geo"].set_linewidth(0.5)
cb = fig.colorbar(m, ax=axs, orientation="horizontal", shrink=0.6, aspect=35, pad=0.03,
                  ticks=[-v for v in LEVELS[::-1]] + LEVELS)
cb.set_label("Mean sea-level pressure anomaly (hPa)")
cb.ax.tick_params(labelsize=6.5)
fs.save(fig, "ed_centroids")
