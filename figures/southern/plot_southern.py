"""
fig:southern - a test of the mechanism in the Southern Hemisphere: low-wind events change with the sign of the
change in the large-scale pressure gradient, in both hemispheres.

  (a) Change in winter low-wind events per K of global warming against the change in the winter-mean geostrophic
      speed G per K, per CMIP6 model and region: 22 NH regions (Sep-Mar, 1951-1980 against SSP5-8.5 2071-2100) and
      7 SH regions (Apr-Sep, same periods). Large markers: CMIP6 median per region. Lines: least-squares fits
      through the model-region points of each hemisphere.
  (b) CMIP6 median change in SH winter low-wind events per K on 5 x 5 deg land boxes, 25-55 S; dots where the
      CMIP6 median G strengthens.

Method: G = |grad p| / (rho |f|) from daily-mean sea-level pressure on a 2.5 deg grid, region mean over the grid
points in the box (methods notes 13b). Events after Mockert et al. (2023) on the daily onshore wind capacity factor
(log-law 100 m wind from daily-mean 10 m wind), 48 h, threshold matched to 5 events per control winter; per K =
100 (exp(ln ratio / dT) - 1); G per K = 100 ((G_fut / G_ctl)^(1 / dT) - 1).
Data: data/southern.json from reduce_southern.py (analysis repo results/sh/sh_geostrophic_summary.json).
Environment: module load python3/2025.01-gcc-13.3.0 (cartopy 0.24). Output: graphics/southern.png
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import figstyle as fs                       # noqa: E402
import dfroles as dr                        # noqa: E402
import cartopy.crs as ccrs                  # noqa: E402
import cartopy.feature as cfeature          # noqa: E402
import matplotlib.pyplot as plt             # noqa: E402
from matplotlib.lines import Line2D         # noqa: E402
from matplotlib.patches import Rectangle    # noqa: E402

SH_COL = "#b2182b"              # Southern-Hemisphere regions (not a run colour of this paper)
NH_COL = dr.CMIP6
SHORT = {"AU_SE": "SE Australia", "AU_SW": "SW Australia", "ZA": "S Africa", "AR_C": "C Chile and Argentina",
         "PA": "Patagonia", "BR_S": "S Brazil and Uruguay", "NZ": "New Zealand"}
# label offsets in points (dx, dy, ha)
OFF = {"AU_SE": (-6, -7, "right"), "AU_SW": (-6, -1, "right"), "ZA": (-24, -14, "right"), "AR_C": (-14, -16, "right"),
       "PA": (-4, 7, "right"), "BR_S": (26, -14, "center"), "NZ": (6, 2, "left")}
D = json.load(open(os.path.join(HERE, "data", "southern.json")))


def scatter(ax):
    P, M, F = D["points"], D["medians"], D["fits"]
    nh, sh = np.array([p[2:] for p in P["nh"]]), np.array([p[2:] for p in P["sh"]])
    ax.axhline(0, color="k", lw=0.6, zorder=1)
    ax.axvline(0, color="k", lw=0.6, zorder=1)
    ax.scatter(nh[:, 0], nh[:, 1], s=3, color=NH_COL, alpha=0.35, lw=0, zorder=2)
    ax.scatter(sh[:, 0], sh[:, 1], s=4, color=SH_COL, alpha=0.45, lw=0, zorder=3)
    xl = np.array([-3.6, 1.6])
    for k, c, x in (("nh", NH_COL, nh[:, 0]), ("sh", SH_COL, sh[:, 0])):
        f = F[k]
        xx = np.array([x.min(), x.max()])
        ax.plot(xx, f["intercept"] + f["slope"] * xx, color=c, lw=1.0, zorder=4)
    mn = np.array(list(M["nh"].values()))
    ax.scatter(mn[:, 0], mn[:, 1], s=16, facecolor="white", edgecolor=NH_COL, lw=0.8, zorder=5)
    for r, (x, y) in M["sh"].items():
        ax.scatter(x, y, s=22, marker="D", color=SH_COL, edgecolor="white", lw=0.4, zorder=6)
        dx, dy, ha = OFF[r]
        lead = dict(arrowstyle="-", color=SH_COL, lw=0.5, shrinkA=0, shrinkB=2.5) if r in ("ZA", "AR_C", "BR_S") else None
        ax.annotate(SHORT[r], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6, ha=ha, va="center",
                    color=SH_COL, zorder=7, arrowprops=lead)
    ax.set_xlim(*xl)
    ax.set_ylim(-23, 24)
    ax.set_xlabel("Change in mean geostrophic speed G (% K$^{-1}$)")
    ax.set_ylabel("Change in low-wind events (% K$^{-1}$)")
    h = [Line2D([], [], ls="", marker="o", ms=2.6, color=NH_COL, alpha=0.6, mew=0, label="NH, one model and region"),
         Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec=NH_COL, mew=0.8, label="NH region, CMIP6 median"),
         Line2D([], [], ls="", marker="o", ms=2.6, color=SH_COL, alpha=0.7, mew=0, label="SH, one model and region"),
         Line2D([], [], ls="", marker="D", ms=4.2, color=SH_COL, mec="white", mew=0.4, label="SH region, CMIP6 median")]
    ax.legend(handles=h, loc="lower left", fontsize=6, handletextpad=0.3, borderaxespad=0.4)
    for k, c, y in (("nh", NH_COL, 0.97), ("sh", SH_COL, 0.91)):
        f = F[k]
        txt = f"{k.upper()} fit: r = {f['r']:.2f}, slope {f['slope']:.1f}".replace("-", "\u2212")
        ax.text(0.985, y, txt, transform=ax.transAxes, ha="right", va="top", fontsize=6, color=c)
    fs.panel_label(ax, "a")


def maps(fig, rects, cmap, norm):
    g = D["medians"]["sh_grid"]
    B = D["boxes"]
    sectors = [("S America", -77, -45), ("S Africa", 13, 35), ("Australia and New Zealand", 111, 180)]
    axes = []
    for k, (nm, lo0, lo1) in enumerate(sectors):
        ax = fig.add_axes(rects[k], projection=ccrs.PlateCarree())
        ax.set_extent([lo0, lo1, -56, -24], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="0.82", edgecolor="none", zorder=0.5)
        for r, (gx, ev) in g.items():
            la0, la1, lb0, lb1 = B[r]
            ax.add_patch(Rectangle((lb0, la0), 5, 5, facecolor=cmap(norm(ev)), edgecolor="none", zorder=1,
                                   transform=ccrs.PlateCarree()))
        ax.coastlines(linewidth=0.25, color="0.35", zorder=2)
        for r, (gx, ev) in g.items():
            la0, la1, lb0, lb1 = B[r]
            if gx > 0 and lo0 <= lb0 + 2.5 <= lo1:
                ax.plot(lb0 + 2.5, la0 + 2.5, "o", ms=1.6, mfc="k", mec="white", mew=0.3, zorder=3,
                        transform=ccrs.PlateCarree())
        ax.spines["geo"].set_linewidth(0.5)
        axes.append(ax)
    return axes


def main():
    cmap, norm = fs.diverging(dr.LEVELS_PER_K)
    W, H = 12.0, 11.2
    fig = plt.figure(figsize=fs.size("mid", H))
    fig.set_layout_engine("none")          # axes are placed by hand in cm
    ax = fig.add_axes([1.25 / W, 5.75 / H, 10.55 / W, 5.0 / H])
    scatter(ax)
    # map row: one scale for all three sectors (cm per degree), 32 deg of latitude
    lon_w = [32, 22, 69]
    gap, x0, x1 = 0.18, 0.25, 11.8
    cpd = (x1 - x0 - 2 * gap) / sum(lon_w)
    hm, ym = 32 * cpd, 1.2
    rects, x = [], x0
    for w_ in lon_w:
        rects.append([x / W, ym / H, w_ * cpd / W, hm / H])
        x += w_ * cpd + gap
    axes = maps(fig, rects, cmap, norm)
    fs.panel_label(axes[0], "b")
    fig.text(0.5, (ym + hm + 0.12) / H, "CMIP6 median, April\u2013September", ha="center", va="bottom", fontsize=7)
    h = [Line2D([], [], ls="", marker="o", ms=2.2, mfc="k", mec="white", mew=0.3, label="G strengthens")]
    axes[2].legend(handles=h, loc="lower left", fontsize=6, handletextpad=0.2, borderaxespad=0.3, borderpad=0.3)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cax = fig.add_axes([2.4 / W, 0.72 / H, 7.2 / W, 0.2 / H])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="both",
                      ticks=[-x for x in dr.LEVELS_PER_K[::-1]] + dr.LEVELS_PER_K)
    cb.set_label("Change in low-wind events (% K$^{-1}$)", fontsize=7, labelpad=1)
    cb.ax.tick_params(labelsize=6, length=2)
    fs.save(fig, "southern")

    F = D["fits"]
    print("fits (model-region points, CF events):")
    for k in ("nh", "sh", "sh_grid", "pooled", "region_medians_pooled", "grid_medians_sh", "ours_sh"):
        f = F[k]
        print(f"  {k:22s} n {f['n']:4d}  r {f['r']:+.2f}  slope {f['slope']:+.2f}  intercept {f['intercept']:+.2f}  sign opposite {f['sign_agree']:.2f}")
    print("  per-model r", F["per_model_r"], "\n  SH from NH fit", F["sh_from_nh_fit"])
    print("  SH where G up", F["sh_where_G_up"], " where G down", F["sh_where_G_down"])
    for r, (x, y) in D["medians"]["sh"].items():
        print(f"  {r:6s} G {x:+.2f} %/K  events {y:+.1f} %/K")
    g = np.array(list(D["medians"]["sh_grid"].values()))
    print(f"  grid: {len(g)} boxes, G up in {(g[:, 0] > 0).sum()}, events down where G up {(g[g[:, 0] > 0, 1] < 0).sum()}, "
          f"events range {g[:, 1].min():+.1f}..{g[:, 1].max():+.1f}")


if __name__ == "__main__":
    main()
