"""
fig:mechanism - more low-wind events within the same weather regimes, because the pressure gradient weakens
within each regime (replaces fig:regimes and panel c of fig:geostrophic, Jan 2026-11-07).

(a) Winter (Sep-Mar) frequency of the four ERA5 Euro-Atlantic regimes (NAO+, NAO-, Scandinavian blocking,
    Atlantic ridge) in each run, control (open) and future (filled), with ERA5 1979/80-2024/25 (black bar).
(b) Low-wind events per 100 regime days, mean over 8 European regions, control and future.
(c) Change in events per winter per K of global warming (control: 5 per winter), split into a regime-frequency
    term and a within-regime term (methods_notes Sect. 13); the two add up to the total exactly. Per K because
    IFS-FESOM warms by about 2 K against about 5 K in AWI-CM3.
(d) Change in mean geostrophic speed G within each regime per K, 8 European regions: CMIP6 median and 10-90 %
    range, EC-Earth3 (the IFS-based CMIP6 model, strongest weakening of G over Europe), our runs.

Method: msl regimes as in Michelangeli et al. (1995) and Cassou (2008) (EOF + k-means, k = 4) from ERA5 daily msl;
model days assigned to the ERA5 centroids. Decomposition: total = sum_k lam_k^ctl df_k + sum_k f_k^fut dlam_k,
divided by each comparison's global-mean warming dT. G = |grad msl| / (rho f) from daily msl on the 2.5 deg grid
(box-mean msl for our runs, Sect. 13b); per K = 100 (exp(ln(1 + dG/100) / dT) - 1).
Data: data/mechanism.json from reduce_mechanism.py (sources in its header).
Environment: levante, module load python3/2025.01-gcc-13.3.0.  Output: graphics/mechanism.png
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

D = json.load(open(os.path.join(HERE, "data", "mechanism.json")))
REG = D["regimes"]
REG_LABEL = {"NAO+": "NAO+", "NAO-": "NAO−", "ScBL": "ScBL", "AR": "AR"}
RUNS = dr.RUN_ORDER
NR = len(RUNS)
OFF = np.linspace(-0.3, 0.3, NR)
MS_RUN = 4.0


def leg_frame(leg):
    leg.get_frame().set_linewidth(0.5)          # legend.linewidth is not a key in matplotlib 3.9
    return leg


def regime_axis(ax):
    ax.set_xticks(range(len(REG)))
    ax.set_xticklabels([REG_LABEL[n] for n in REG])
    ax.set_xlim(-0.55, len(REG) - 0.45)
    ax.tick_params(axis="x", length=0)


def ctl_fut(ax, key_c, key_f, scale=1.0):
    for j, run in enumerate(RUNS):
        r = D["runs"][run]
        c = dr.RUN[run]
        for k in range(len(REG)):
            x = k + OFF[j]
            yc, yf = scale * r[key_c][k], scale * r[key_f][k]
            ax.plot([x, x], [yc, yf], color=c, lw=0.8, zorder=2)
            ax.plot(x, yc, "o", mfc="white", mec=c, mew=0.8, ms=3.2, zorder=3)
            ax.plot(x, yf, "o", mfc=c, mec=c, mew=0.8, ms=3.2, zorder=3)
    regime_axis(ax)


fig, axs = plt.subplots(2, 2, figsize=fs.size("full", 10.6))
(ax_a, ax_b), (ax_c, ax_d) = axs

# (a) regime frequencies
for k, n in enumerate(REG):
    ax_a.plot([k - 0.42, k + 0.42], [100 * D["era5"]["freq"][n]] * 2, color=dr.OBS, lw=1.4, zorder=1,
              solid_capstyle="butt")
ctl_fut(ax_a, "freq_ctl", "freq_fut", scale=100)
ax_a.set_ylabel("Regime frequency (%)")
ax_a.set_ylim(14, 35)
ax_a.set_yticks([15, 20, 25, 30, 35])
fs.panel_label(ax_a, "a")

# (b) events per 100 regime days
ctl_fut(ax_b, "per100_ctl", "per100_fut")
ax_b.set_ylabel("Events per 100 regime days")
ax_b.set_ylim(0, 5.5)
fs.panel_label(ax_b, "b")
leg_frame(ax_b.legend(handles=[Line2D([], [], color=dr.OBS, lw=1.4, label="ERA5 (a)"),
                               Line2D([], [], ls="", marker="o", mfc="white", mec="0.3", ms=3.2, label="control"),
                               Line2D([], [], ls="", marker="o", mfc="0.3", mec="0.3", ms=3.2, label="future")],
                      loc="upper left", handlelength=1.2, handletextpad=0.4))

# (c) decomposition per K, vertical bars per run
x = np.arange(NR, dtype=float)
x[3:] += 0.5                                     # gap between AWI-CM3 and IFS-FESOM
w = 0.36
for j, run in enumerate(RUNS):
    r = D["runs"][run]
    c = dr.RUN[run]
    ax_c.bar(x[j] - w / 2, r["frequency_perK"], w, color="white", edgecolor=c, lw=0.8, hatch="//////", zorder=2)
    ax_c.bar(x[j] + w / 2, r["within_perK"], w, color=c, edgecolor=c, lw=0.8, zorder=2)
    ax_c.plot([x[j] - w - 0.06, x[j] + w + 0.06], [r["total_perK"]] * 2, color="black", lw=1.4, zorder=3,
              solid_capstyle="butt")
ax_c.axhline(0, color="black", lw=0.6, zorder=1)
ax_c.set_xticks(x)
ax_c.set_xticklabels([dr.RUN_LABEL[run].split(" ", 1)[1] for run in RUNS])   # resolution under the model name
for t, run in zip(ax_c.get_xticklabels(), RUNS):
    t.set_color(dr.RUN[run])
ax_c.tick_params(axis="x", length=0)
ax_c.text(x[:3].mean(), -0.13, "AWI-CM3", transform=ax_c.get_xaxis_transform(), ha="center", va="top")
ax_c.text(x[3:].mean(), -0.13, "IFS-FESOM", transform=ax_c.get_xaxis_transform(), ha="center", va="top")
ax_c.set_xlim(x[0] - 0.6, x[-1] + 0.6)
ax_c.set_ylim(-0.06, 0.3)
ax_c.set_yticks([0, 0.1, 0.2, 0.3])
ax_c.set_ylabel("Change in events per winter per K")
fs.panel_label(ax_c, "c")
leg_frame(ax_c.legend(handles=[Patch(facecolor="white", edgecolor="0.3", hatch="//////", lw=0.8,
                                     label="regime frequency"),
                               Patch(facecolor="0.3", edgecolor="0.3", label="within regime"),
                               Line2D([], [], color="black", lw=1.4, label="total")],
                      loc="upper right", handlelength=1.4, handletextpad=0.5))

# (d) G change per regime per K
R = np.array([v["regime_dG_perK"] for v in D["cmip6"].values()])
EC = D["ecearth3"]
ax_d.axhline(0, color="black", lw=0.6, zorder=1)
for k in range(len(REG)):
    lo, med, hi = np.percentile(R[:, k], [10, 50, 90])
    xc = k - 0.33
    ax_d.plot([xc, xc], [lo, hi], color=dr.CMIP6_BAND, lw=4.5, solid_capstyle="butt", zorder=2)
    ax_d.plot([xc - 0.07, xc + 0.07], [med, med], color=dr.CMIP6, lw=1.4, zorder=3)
    ax_d.plot(xc, EC["regime_dG_perK"][k], "o", color=dr.ECEARTH3, ms=3.6, mew=0, zorder=4)
    for j, run in enumerate(RUNS):
        ax_d.plot(k - 0.18 + 0.11 * j, D["runs"][run]["regime_dG_perK"][k], "D", color=dr.RUN[run], mec="white",
                  mew=0.4, ms=MS_RUN, zorder=4)
regime_axis(ax_d)
ax_d.set_ylabel("Change in mean G within regime (% K$^{-1}$)")
ax_d.set_ylim(-3.2, 0.8)
ax_d.set_yticks([-3, -2, -1, 0])
fs.panel_label(ax_d, "d")
leg_frame(ax_d.legend(handles=[Line2D([], [], color=dr.CMIP6_BAND, lw=4.5, label="CMIP6 10–90 %"),
                               Line2D([], [], color=dr.CMIP6, lw=1.4, label="CMIP6 median"),
                               Line2D([], [], ls="", marker="o", color=dr.ECEARTH3, ms=3.6, mew=0,
                                      label="EC-Earth3 (IFS-based)"),
                               Line2D([], [], ls="", marker="D", color="0.3", mec="white", mew=0.4, ms=MS_RUN,
                                      label="our runs (colours as in c)")],
                      loc="lower left", handlelength=1.2, handletextpad=0.4))

# numbers for the text
print("ERA5 " + " ".join(f"{n} {100 * D['era5']['freq'][n]:.1f}" for n in REG))
for run in RUNS:
    r = D["runs"][run]
    print(f"{run:10s} dT {r['dT']:.2f}  per winter: total {r['total']:+.2f} = freq {r['frequency']:+.2f} + within "
          f"{r['within']:+.2f}  per K: {r['total_perK']:+.3f} = {r['frequency_perK']:+.3f} + {r['within_perK']:+.3f} "
          f"(within share {r['within_perK'] / r['total_perK']:.0%}; within > 0 in {r['within_positive_regions']}/8)")
    print(f"           freq ctl " + " ".join(f"{100 * v:.1f}" for v in r["freq_ctl"]) + "  fut "
          + " ".join(f"{100 * v:.1f}" for v in r["freq_fut"]) + "   per100 ctl " + " ".join(f"{v:.2f}" for v in r["per100_ctl"])
          + "  fut " + " ".join(f"{v:.2f}" for v in r["per100_fut"]) + "   dG %/K " + " ".join(f"{v:+.2f}" for v in r["regime_dG_perK"]))
for k, n in enumerate(REG):
    print(f"G {n}: CMIP6 median {np.median(R[:, k]):+.2f} %/K [{np.percentile(R[:, k], 10):+.2f}, "
          f"{np.percentile(R[:, k], 90):+.2f}], {int((R[:, k] < 0).sum())}/20 negative; EC-Earth3 {EC['regime_dG_perK'][k]:+.2f} "
          f"(below {int((EC['regime_dG_perK'][k] < R[:, k]).sum())}/20)")
fs.save(fig, "mechanism")
