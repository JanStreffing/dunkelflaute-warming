"""
fig:transfer - why the transfer s/G (10 m wind speed over geostrophic wind speed, i.e. the fraction of the
pressure-gradient-driven flow that reaches 10 m) rises in AWI-CM3 and falls in CMIP6 at fixed pressure gradient.
Axis labels and panel titles reworked 2026-11-07 (Jan: say transfer of what).
Winter (Sep-Mar), field means over the 8 European regions.

(a) AWI-CM3 100 km: change in the transfer sum(s)/sum(G) split into a shift towards weak-G classes (control G
    quintiles), a shift towards less stable classes (joint G x inversion classes minus the G part) and the residual
    within the joint classes; 147-winter control vs 2081-2099, and 1951-1980 vs 2071-2099 of the transient run.
    Total with 90 % winter-bootstrap range.
(b) Transfer change at fixed G (within G quintiles) against the change in crop fraction: CMIP6 models with
    cropFrac output, their fit, our runs (no land-cover change, plotted at zero), and the CMIP6 term without
    land-cover change from the LUMIP per-pp effects (crop and tree; range over all fit variants).
(c) 10 m against about 100 m: change in wind speed and in wind speed / G. CMIP6 sfcWind and 1000 hPa wind (on
    cell-days with 1000 hPa at least 50 m above ground), AWI-CM3 100 km 10 m and native 100 m wind.

Method: methods_notes Sects. 13d (class split; Kennedy-style between/within decomposition with control class
means), 13e (CMIP6 stability and land cover), 13g (LUMIP: historical - hist-noLu, ssp370 - ssp370-ssp126Lu,
ssp126-ssp370Lu - ssp126, esm-ssp585 - esm-ssp585-ssp126Lu; Lawrence et al., 2016), 13h (hub height).
(a) uses the log-law 100 m series and box-mean G of Sect. 13d; (b) and (c) the 10 m wind and bilinear G of
Sects. 13c and 13e (TCO95 at fixed G: +1.54 % in (a)'s footing, +1.42 % in (b)'s).
Data: data/transfer.json from reduce_transfer.py (sources in its header).
Environment: levante, module load python3/2025.01-gcc-13.3.0.  Output: graphics/transfer.png
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import figstyle as fs  # noqa: E402
import dfroles as dr  # noqa: E402

D = json.load(open(os.path.join(HERE, "data", "transfer.json")))
RUNS = dr.RUN_ORDER
GREEN = dr.RUN["100km"]
MS_RUN = 4.2


def leg_frame(leg):
    leg.get_frame().set_linewidth(0.5)          # legend.linewidth is not a key in matplotlib 3.9
    return leg


fig = plt.figure(figsize=fs.size("full", 6.2))
gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.1, 1.1])
ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

# ---------------------------------------------------------------- (a) TCO95 split
A = D["a"]
w = 0.62
for i, s in enumerate(("100km", "hist_fut")):
    r = A[s]
    ax_a.bar(i, r["weaker_G"], w, color=GREEN, alpha=0.4, lw=0, zorder=2)
    ax_a.bar(i, r["stability"], w, bottom=r["weaker_G"], color=GREEN, lw=0, zorder=2)
    ax_a.bar(i, r["residual"], w, color="white", edgecolor="0.4", hatch="//////", lw=0.6, zorder=2)
    xt = i + w / 2 + 0.1
    ax_a.errorbar(xt, r["total"], yerr=[[r["total"] - r["total_ci"][0]], [r["total_ci"][1] - r["total"]]],
                  fmt="_", color="black", ms=7, mew=1.4, elinewidth=0.8, capsize=0, zorder=3)
    lab = i == 0
    ax_a.text(i, r["weaker_G"] / 2, ("weaker G\n" if lab else "") + f"+{r['weaker_G']:.1f}", ha="center",
              va="center", fontsize=6, zorder=4)
    ax_a.text(i, r["weaker_G"] + r["stability"] / 2, ("less stable\n" if lab else "") + f"+{r['stability']:.1f}",
              ha="center", va="center", fontsize=6, color="white", zorder=4)
    ax_a.text(i, r["residual"] - 0.06, ("residual " if lab else "") + f"\u2212{-r['residual']:.1f}", ha="center",
              va="top", fontsize=6, zorder=4)
    if lab:
        ax_a.text(xt + 0.13, r["total"], "total", ha="left", va="center", fontsize=6)
    print(f"(a) {s}: total {r['total']:+.2f} [{r['total_ci'][0]:+.2f}, {r['total_ci'][1]:+.2f}] = weaker G "
          f"{r['weaker_G']:+.2f} [{r['weaker_G_ci'][0]:+.2f}, {r['weaker_G_ci'][1]:+.2f}] + stability {r['stability']:+.2f}"
          f" + residual {r['residual']:+.2f} [{r['residual_ci'][0]:+.2f}, {r['residual_ci'][1]:+.2f}]; at fixed G "
          f"{r['within_G']:+.2f}; G x blh between {r['blh_between']:+.2f} within {r['blh_within']:+.2f}")
ax_a.axhline(0, color="black", lw=0.6, zorder=1)
ax_a.set_xticks([0, 1])
ax_a.set_xticklabels(["control vs\n2081\u20132099", "1951\u20131980 vs\n2071\u20132099"], fontsize=6.5)
ax_a.tick_params(axis="x", length=0)
ax_a.set_xlim(-0.45, 1.55)
ax_a.set_ylim(-0.5, 3.1)
ax_a.set_ylabel("Change in 10 m wind / G (%)")
ax_a.set_title("AWI-CM3 100 km", fontsize=7)
fs.panel_label(ax_a, "a")

# ---------------------------------------------------------------- (b) at fixed G against crop change
B = D["b"]
pts = [(v["d_crop"], v["within_G"]) for v in B["cmip6"].values() if v["d_crop"] is not None]
x, y = np.array(pts).T
ax_b.axhline(0, color="black", lw=0.6, zorder=1)
ax_b.axvline(0, color="0.6", lw=0.5, ls=":", zorder=1)
xx = np.array([-8.0, 0.0])
ax_b.plot(xx, B["fit"]["intercept"] + B["fit"]["slope"] * xx, color=dr.CMIP6, lw=0.8, ls="--", zorder=2)
ax_b.plot(x, y, "o", color=dr.CMIP6, ms=3.0, mew=0, zorder=3)
# LUMIP: from the mean of these models to no land-cover change
x0, y0 = B["subset_crop_mean"], B["subset_mean"]
ax_b.annotate("", xy=(0, B["zero_lc"]), xytext=(x0, y0),
              arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8, shrinkA=3, shrinkB=3, mutation_scale=7), zorder=4)
ax_b.plot(x0, y0, "s", mfc="white", mec="black", mew=0.8, ms=3.6, zorder=5)
lo, hi = sorted(B["zero_lc_range"])
ax_b.errorbar(0, B["zero_lc"], yerr=[[B["zero_lc"] - lo], [hi - B["zero_lc"]]], fmt="o", mfc="white", mec="black",
              mew=0.8, ms=3.6, ecolor="black", elinewidth=0.8, capsize=0, zorder=5)
XOFF = {"9km": 0.0, "31km": 0.0, "100km": -0.3, "eerie_ctl": 0.3, "eerie_hist": 0.0}
for run in RUNS:
    v, ci = B["ours"][run], B["ours_ci"][run]
    ax_b.errorbar(0.55 + XOFF[run], v, yerr=[[v - ci[0]], [ci[1] - v]], fmt="D", color=dr.RUN[run], mec="white",
                  mew=0.4, ms=MS_RUN, elinewidth=0.7, capsize=0, zorder=6)
ax_b.set_xlim(-8, 1.3)
ax_b.set_ylim(-5.8, 2.8)
ax_b.set_xlabel("Change in crop fraction (percentage points)")
ax_b.set_ylabel("Change in 10 m wind / G at fixed G (%)")
ax_b.set_title("CMIP6 and land-cover change", fontsize=7)
fs.panel_label(ax_b, "b")
leg_frame(ax_b.legend(handles=[Line2D([], [], ls="", marker="D", color=dr.RUN[r], mec="white", mew=0.4, ms=MS_RUN,
                                      label=dr.RUN_LABEL[r]) for r in RUNS],
                      loc="upper left", handletextpad=0.3, borderaxespad=0.3, fontsize=6))
ax_b2 = ax_b.twinx()                                   # second key only; the twin axis is hidden
ax_b2.set_axis_off()
leg_frame(ax_b2.legend(handles=[Line2D([], [], ls="", marker="o", color=dr.CMIP6, ms=3.0, mew=0, label="CMIP6"),
                                Line2D([], [], ls="--", color=dr.CMIP6, lw=0.8, label=f"fit, r = {B['fit']['r']:.2f}"),
                                Line2D([], [], ls="", marker="s", mfc="white", mec="black", ms=3.6, label="CMIP6 mean"),
                                Line2D([], [], ls="", marker="o", mfc="white", mec="black", ms=3.6,
                                       label="without land use\n(LUMIP)")],
                       loc="lower right", handletextpad=0.3, borderaxespad=0.3, fontsize=6))
print(f"(b) CMIP6 n = {len(x)} with cropFrac; fit slope {B['fit']['slope']:.2f} %/pp, intercept {B['fit']['intercept']:+.2f}, "
      f"r = {B['fit']['r']:.2f}; 20-model median {B['cmip6_median_20']:+.2f}; subset mean {y0:+.2f} at crop {x0:+.2f} pp; "
      f"LUMIP land-use part {B['lumip_part']:+.2f} [{B['lumip_part_p05_p95'][0]:+.2f}, {B['lumip_part_p05_p95'][1]:+.2f}], "
      f"variants {min(B['lumip_part_variants'].values()):+.2f} to {max(B['lumip_part_variants'].values()):+.2f}; "
      f"CMIP6 at zero land-cover change {B['zero_lc']:+.2f} [{lo:+.2f}, {hi:+.2f}]; ours "
      + ", ".join(f"{r} {B['ours'][r]:+.2f}" for r in RUNS))
print(f"    ours minus LUMIP zero-LC: {min(B['ours'].values()) - B['zero_lc']:+.2f} to {max(B['ours'].values()) - B['zero_lc']:+.2f}")

# ---------------------------------------------------------------- (c) 10 m against ~100 m
C = D["c"]
cols = [("d_sfc", "d_V1000", "d_sfc", "d_V100"), ("d_s10/G", "d_V1000/G", "d_s10/G", "d_V100/G")]
xpos = [0, 1, 2.6, 3.6]
keys_cm = ["d_sfc", "d_V1000", "d_s10/G", "d_V1000/G"]
keys_tc = ["d_sfc", "d_V100", "d_s10/G", "d_V100/G"]
rng = np.random.default_rng(1)
ax_c.axhline(0, color="black", lw=0.6, zorder=1)
for xp, kc, kt in zip(xpos, keys_cm, keys_tc):
    v = np.array([r[kc] for r in C["cmip6"].values() if r[kc] is not None])
    jit = (np.argsort(np.argsort(v)) % 4 - 1.5) * 0.06
    ax_c.plot(xp - 0.12 + jit, v, "o", color=dr.CMIP6, ms=2.6, mew=0, alpha=0.85, zorder=2)
    med = np.median(v)
    ax_c.plot([xp - 0.36, xp + 0.12], [med, med], color=dr.CMIP6, lw=1.4, zorder=3, solid_capstyle="butt")
    ax_c.plot(xp + 0.18, C["ecearth3"][kc], "o", color=dr.ECEARTH3, ms=3.6, mew=0, zorder=4)
    ax_c.plot(xp + 0.3, C["tco95"][kt], "D", color=GREEN, mec="white", mew=0.4, ms=MS_RUN, zorder=4)
    print(f"(c) {kc:10s} CMIP6 median {med:+.2f} [{np.percentile(v, 10):+.2f}, {np.percentile(v, 90):+.2f}] (n = {len(v)}), "
          f"{int((v > 0).sum())} positive; EC-Earth3 {C['ecearth3'][kc]:+.2f}; TCO95 {kt} {C['tco95'][kt]:+.2f}")
ax_c.set_xticks(xpos)
ax_c.set_xticklabels(["10 m", "~100 m", "10 m", "~100 m"])
ax_c.tick_params(axis="x", length=0)
ax_c.text(0.5, -0.17, "wind speed", transform=ax_c.get_xaxis_transform(), ha="center", va="top")
ax_c.text(3.1, -0.17, "wind speed / G", transform=ax_c.get_xaxis_transform(), ha="center", va="top")
ax_c.set_xlim(-0.55, 4.05)
ax_c.set_ylim(-12.8, 4.5)
ax_c.set_ylabel("Change (%)")
ax_c.set_title("10 m against about 100 m", fontsize=7)
fs.panel_label(ax_c, "c")
med0 = np.median([r["d_sfc"] for r in C["cmip6"].values()])
ax_c.text(0.16, med0, "CMIP6\nmedian", color=dr.CMIP6, fontsize=6, va="center", ha="left")
ax_c.text(0.18, C["ecearth3"]["d_sfc"] - 0.6, "EC-Earth3", color=dr.ECEARTH3, fontsize=6, va="top", ha="left")
fs.save(fig, "transfer")
