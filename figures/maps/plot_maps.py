"""
fig:maps - change in winter low-wind events per K of global warming on 5 x 5 deg land boxes, 20-70 N.

  (a) CMIP6 multi-model median (20 models, historical 1951-1980 against SSP5-8.5 2071-2100, daily footing);
      stippled where at least 80 % of the models agree on the sign of the change.
  (b-d) AWI-CM3 9, 31 and 100 km (1950 control against SSP5-8.5), (e) IFS-FESOM 9 km (SSP2-4.5 2041-2070
      against its 1950 control; the historical baseline is in the Supplement only since 2026-11-09), 6-hourly footing; stippled where the change is
      significant after false-discovery-rate control (Benjamini and Hochberg 1995; Wilks 2016, alpha_FDR = 0.10)
      against a block null from the 147-winter TCO95 control that uses the same winters in every box.
  Panel titles carry the cos-lat weighted area mean of the per-box per K.

Method: events after Mockert et al. (2023) on the onshore wind capacity factor (log-law 100 m wind), threshold
matched to 5 events per control winter in every box; per K = 100 (exp(ln ratio / dT) - 1). Methods notes 15
and the field-significance block (analysis repo dunkelflaute/scripts/regions/fieldsig_grid.py).

Data (data/maps.npz, data/maps_summary.json) is reduced from the analysis repository
(/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute) by `python3 plot_maps.py --reduce`:
  results/maps/grid_per_K.npz, grid_per_K_summary.json   (grid_per_K.py, job 28763196)
  results/maps/fieldsig_grid.npz, fieldsig_grid_summary.json (fieldsig_grid.py, job 28790343)
Environment: module load python3/2025.01-gcc-13.3.0 (cartopy 0.24). Output: graphics/maps.png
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

AN = "/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute/results/maps"
DATA = os.path.join(HERE, "data")
OURS = ["9km", "31km", "100km", "eerie_ctl", "eerie_hist"]   # reduced; plotted: dr.RUN_ORDER
LATS = np.arange(20, 70.1, 5)
LONS = np.arange(-180, 180.1, 5)


def reduce():
    G, F = np.load(f"{AN}/grid_per_K.npz"), np.load(f"{AN}/fieldsig_grid.npz")
    gs, fsum = json.load(open(f"{AN}/grid_per_K_summary.json")), json.load(open(f"{AN}/fieldsig_grid_summary.json"))
    assert np.array_equal(G["lat0"], F["lat0"]) and np.array_equal(G["lon0"], F["lon0"])
    a = dict(lat0=G["lat0"], lon0=G["lon0"], cmip6_perK=G["cmip6|wind|perK_median"], cmip6_agree_up=G["cmip6|wind|agree_up"])
    summ = dict(cmip6=dict(area_mean_perK=gs["cmip6"]["cmip6|wind"]["area_mean_perK_median"],
                           frac_boxes_agree_up=fsum["cmip6"]["wind"]["frac_boxes_agree_up"],
                           frac_boxes_agree_down=fsum["cmip6"]["wind"]["frac_boxes_agree_down"]))
    for n in OURS:
        a[f"{n}_perK"] = G[f"6h|{n}|wind|perK"]
        a[f"{n}_sig"] = F[f"6h|{n}|wind|fdr_sig"]
        s = fsum["ours"][f"{n}|wind"]
        summ[n] = dict(area_mean_perK=gs["ours"][f"{n}|wind"]["area_mean_perK"], dT=gs["ours"][f"{n}|wind"]["dT"],
                       **{k: s[k] for k in ("n_boxes", "n_sig", "n_sig_up", "n_sig_down", "frac_area_sig_up", "frac_area_sig_down",
                                            "fdr_p_threshold", "area_mean_ratio", "null_area_mean_ratio_p05_p50_p95",
                                            "p_field_area_mean", "n_placements")})
    np.savez_compressed(f"{DATA}/maps.npz", **a)
    json.dump(summ, open(f"{DATA}/maps_summary.json", "w"), indent=1)
    print(f"wrote {DATA}/maps.npz, maps_summary.json")


def to_grid(z, v):
    g = np.full((len(LATS) - 1, len(LONS) - 1), np.nan)
    g[((z["lat0"] - 20) / 5).round().astype(int), ((z["lon0"] + 180) / 5).round().astype(int)] = v
    return g


def panel(ax, z, v, cmap, norm, stip):
    ax.set_extent([-180, 180, 20, 70], ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="0.82", edgecolor="none", zorder=0.5)
    m = ax.pcolormesh(LONS, LATS, to_grid(z, v), cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), zorder=1)
    ax.coastlines(linewidth=0.25, color="0.35", zorder=2)
    ax.scatter(z["lon0"][stip] + 2.5, z["lat0"][stip] + 2.5, s=1.0, marker="o", facecolor="black", edgecolor="white", lw=0.2,
               transform=ccrs.PlateCarree(), zorder=3)
    ax.spines["geo"].set_linewidth(0.4)
    ax.spines["geo"].set_edgecolor("0.4")
    return m


def main():
    if "--reduce" in sys.argv:
        reduce()
    z = np.load(f"{DATA}/maps.npz")
    s = json.load(open(f"{DATA}/maps_summary.json"))
    cmap, norm = fs.diverging(dr.LEVELS_PER_K)
    a = z["cmip6_agree_up"]
    rows = [("CMIP6 median", z["cmip6_perK"], (a >= 0.8) | (a <= 0.2), s["cmip6"]["area_mean_perK"])]
    for n in dr.RUN_ORDER:
        rows.append((dr.RUN_LABEL[n], z[f"{n}_perK"], z[f"{n}_sig"].astype(bool), s[n]["area_mean_perK"]))
    proj = ccrs.Robinson(central_longitude=10)
    fig, axes = plt.subplots(3, 2, figsize=fs.size("full", 6.6), subplot_kw=dict(projection=proj))
    fig.get_layout_engine().set(h_pad=0.02, w_pad=0.02, hspace=0.02, wspace=0.02)
    for ax, (lab, v, stip, am), letter in zip(axes.flat, rows, "abcdef"):
        m = panel(ax, z, v, cmap, norm, stip)
        fs.panel_label(ax, letter)
        ax.set_title(f"{lab}, {am:+.1f} % K$^{{-1}}$", fontsize=7, pad=3)
        print(f"({letter}) {lab}: area mean {am:+.2f} %/K, stippled {stip.sum()} of {np.isfinite(v).sum()} boxes, "
              f"range {np.nanmin(v):+.1f}..{np.nanmax(v):+.1f}, beyond +-12: {(np.abs(v) > 12).sum()}")
    # five maps: the colour bar takes the sixth slot
    slot = axes.flat[-1]
    slot.remove()
    holder = fig.add_subplot(3, 2, 6)
    holder.axis("off")
    cax = holder.inset_axes([0.04, 0.50, 0.92, 0.10])
    cb = fig.colorbar(m, cax=cax, orientation="horizontal", extend="both",
                      ticks=[-x for x in dr.LEVELS_PER_K[::-1]] + dr.LEVELS_PER_K)
    cb.set_label("Change in low-wind events per K of global warming (% K$^{-1}$)")
    cb.outline.set_linewidth(0.4)
    fs.save(fig, "maps")


if __name__ == "__main__":
    main()
