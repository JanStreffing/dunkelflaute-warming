"""
fig:maps_solar (Extended Data) - change in winter low-solar events per K of global warming on 5 x 5 deg land
boxes, 20-70 N; the solar counterpart of fig:maps (scripts/maps/plot_maps.py), same layout, colours and tests.

  (a) CMIP6 multi-model median (20 models, historical 1951-1980 against SSP5-8.5 2071-2100, daily footing);
      stippled where at least 80 % of the models agree on the sign of the change.
  (b-d) AWI-CM3 9, 31 and 100 km (1950 control against SSP5-8.5), (e) IFS-FESOM 9 km (SSP2-4.5 2041-2070
      against its 1950 control; the historical baseline is in the Supplement only since 2026-11-09), 6-hourly footing; stippled where the change is
      significant after false-discovery-rate control (Benjamini and Hochberg 1995; Wilks 2016, alpha_FDR = 0.10)
      against a block null from the 147-winter TCO95 control that uses the same winters in every box.
  Panel titles carry the cos-lat weighted area mean of the per-box per K.

Metric: the deseasonalized solar capacity factor (solar CF divided by its control calendar-day climatology,
31-day running mean, floored at 5 W m-2; the future divided by the control climatology). Events after Mockert
et al. (2023): 48 h trailing mean, window expansion, threshold matched to 5 events per control winter in every
box; per K = 100 (exp(ln ratio / dT) - 1). Boxes whose climatology falls below the floor on any day (polar
night) are left out. The absolute solar CF is not mapped: 90 % of its event time falls in November-January and
north of about 55 N it never reaches 5 separate events per winter (analysis repo solar_grid_per_K.py, "solar").

Data (data/maps_solar.npz, data/maps_solar_summary.json) is reduced from the analysis repository
(/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute) by `python3 plot_maps_solar.py --reduce`:
  results/regions/solar_grid_per_K.npz, solar_grid_per_K_summary.json
  (scripts/regions/solar_grid_per_K.py, job 28811157; boxes, nulls and FDR as grid_per_K.py / fieldsig_grid.py)
Environment: module load python3/2025.01-gcc-13.3.0 (cartopy 0.24). Output: graphics/maps_solar.png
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

AN = "/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute/results/regions"
DATA = os.path.join(HERE, "data")
OURS = ["9km", "31km", "100km", "eerie_ctl", "eerie_hist"]
KIND = "solar_ds"
LATS = np.arange(20, 70.1, 5)
LONS = np.arange(-180, 180.1, 5)


def reduce():
    G = np.load(f"{AN}/solar_grid_per_K.npz")
    s = json.load(open(f"{AN}/solar_grid_per_K_summary.json"))
    a = dict(lat0=G["lat0"], lon0=G["lon0"], cmip6_perK=G[f"cmip6|{KIND}|perK_median"], cmip6_agree_up=G[f"cmip6|{KIND}|agree_up"],
             cmip6_mean_change_perK=G[f"cmip6|{KIND}|mean_pct_perK_median"])
    c = s["cmip6"][KIND]
    summ = dict(kind=KIND, cmip6={k: c[k] for k in ("area_mean_perK_median_map", "area_mean_perK_models_median",
                                                    "area_mean_perK_models_p10_p90", "n_models_area_mean_up",
                                                    "frac_boxes_80pct_agree_up", "frac_boxes_80pct_agree_down",
                                                    "pattern_corr_with_median", "pattern_corr_single_model_vs_rest_median",
                                                    "corr_boxes_perK_vs_meanchange_median_maps", "corr_boxes_perK_vs_meanchange_ours",
                                                    "area_mean_mean_change_perK_median_map", "zonal_mean_perK_median")})
    summ["cmip6"]["area_mean_perK_absolute_median_map"] = s["cmip6"]["solar"]["area_mean_perK_median_map"]
    for n in OURS:
        a[f"{n}_perK"] = G[f"6h|{n}|{KIND}|perK"]
        a[f"{n}_sig"] = G[f"6h|{n}|{KIND}|fdr_sig"]
        a[f"{n}_mean_change_perK"] = G[f"6h|{n}|{KIND}|mean_pct_perK"]
        r = s["ours"][f"{n}|{KIND}"]
        summ[n] = {k: r[k] for k in ("dT", "area_mean_perK", "area_mean_perK_meanremoved", "n_valid", "n_tested", "n_sig", "n_sig_up",
                                     "n_sig_down", "fdr_p_threshold", "area_mean_ratio_tested", "null_area_mean_ratio_p05_p50_p95",
                                     "p_field_up", "n_placements", "area_mean_mean_change_perK_all", "ndj_share_area_mean")}
        summ[n]["absolute"] = {k: s["ours"][f"{n}|solar"][k] for k in ("area_mean_perK", "n_valid", "n_sig_up", "n_sig_down", "ndj_share_area_mean")}
    np.savez_compressed(f"{DATA}/maps_solar.npz", **a)
    json.dump(summ, open(f"{DATA}/maps_solar_summary.json", "w"), indent=1)
    print(f"wrote {DATA}/maps_solar.npz, maps_solar_summary.json")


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
    z = np.load(f"{DATA}/maps_solar.npz")
    s = json.load(open(f"{DATA}/maps_solar_summary.json"))
    cmap, norm = fs.diverging(dr.LEVELS_PER_K)
    a = z["cmip6_agree_up"]
    rows = [("CMIP6 median", z["cmip6_perK"], (a >= 0.8) | (a <= 0.2), s["cmip6"]["area_mean_perK_median_map"])]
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
    # five maps: the colour bar takes the sixth slot (as in fig:maps)
    axes.flat[-1].remove()
    holder = fig.add_subplot(3, 2, 6)
    holder.axis("off")
    cax = holder.inset_axes([0.04, 0.50, 0.92, 0.10])
    cb = fig.colorbar(m, cax=cax, orientation="horizontal", extend="both",
                      ticks=[-x for x in dr.LEVELS_PER_K[::-1]] + dr.LEVELS_PER_K)
    cb.set_label("Change in low-solar events per K of global warming (% K$^{-1}$)")
    cb.outline.set_linewidth(0.4)
    c = s["cmip6"]
    print(f"pattern r with CMIP6 median: {c['pattern_corr_with_median']}; single model vs rest {c['pattern_corr_single_model_vs_rest_median']}")
    print(f"r(per K, mean CF change) CMIP6 median maps {c['corr_boxes_perK_vs_meanchange_median_maps']:.2f}; ours {c['corr_boxes_perK_vs_meanchange_ours']}")
    print(f"CMIP6 models area mean median {c['area_mean_perK_models_median']:+.2f} (10-90 {c['area_mean_perK_models_p10_p90']}), up in {c['n_models_area_mean_up']}/20; "
          f"agree up {c['frac_boxes_80pct_agree_up']:.0%}, down {c['frac_boxes_80pct_agree_down']:.0%}; mean CF change median map {c['area_mean_mean_change_perK_median_map']:+.2f} %/K")
    for n in OURS:
        x = s[n]
        print(f"  {n}: FDR {x['n_sig']} ({x['n_sig_up']} up, {x['n_sig_down']} down) of {x['n_tested']}, area ratio {x['area_mean_ratio_tested']:.3f} "
              f"vs null p95 {x['null_area_mean_ratio_p05_p50_p95'][2]:.3f}, p {x['p_field_up']:.4f}; mean CF {x['area_mean_mean_change_perK_all']:+.2f} %/K; "
              f"absolute {x['absolute']['area_mean_perK']:+.2f} %/K")
    fs.save(fig, "maps_solar")


if __name__ == "__main__":
    main()
