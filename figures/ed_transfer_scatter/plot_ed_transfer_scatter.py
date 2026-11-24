"""
fig:ed_transfer_scatter (Extended Data) - the pressure gradient weakens in every model, the share of it that reaches
10 m does not change consistently (panels a and b of the former fig:geostrophic, 2026-11-07).

(a) Winter (Sep-Mar) change in mean geostrophic speed G against the change in the transfer s/G (the ratio of the
    winter-sum 10 m wind speed s to the winter-sum G), field mean over the 8 European regions: 20 CMIP6 models
    (grey), EC-Earth3 (purple), our runs (colours).
(b) As (a) for the 22 regions between 29 and 80 N.

Method (methods_notes Sect. 13c): G = |grad msl| / (rho f), rho = 1.25 kg m-3, from daily-mean msl interpolated
bilinearly to the same global 2.5 deg grid for every model; s = daily mean 10 m speed (the log-law factor of our
100 m series cancels in relative changes). CMIP6: historical 1951-1980 vs SSP5-8.5 2071-2100. Our comparisons as
in fig:mechanism.
Data: data/ed_transfer_scatter.json from reduce_ed_transfer_scatter.py.
Environment: levante, module load python3/2025.01-gcc-13.3.0.  Output: graphics/ed_transfer_scatter.png
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import figstyle as fs  # noqa: E402
import dfroles as dr  # noqa: E402

D = json.load(open(os.path.join(HERE, "data", "ed_transfer_scatter.json")))
RUNS = dr.RUN_ORDER
CM = D["cmip6"]
EC = D["ecearth3"]
MS_RUN = 4.2


def leg_frame(leg):
    leg.get_frame().set_linewidth(0.5)          # legend.linewidth is not a key in matplotlib 3.9
    return leg


fig = plt.figure(figsize=fs.size("mid", 6.4))
gs = fig.add_gridspec(1, 2)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)


def scatter(ax, reg):
    x = np.array([v[reg]["dG"] for v in CM.values()])
    y = np.array([v[reg]["dtr"] for v in CM.values()])
    ax.axhline(0, color="black", lw=0.6, zorder=1)
    ax.plot(x, y, "o", color=dr.CMIP6, ms=3.0, mew=0, alpha=0.9, zorder=2)
    ax.plot(np.median(x), np.median(y), "+", color=dr.CMIP6, ms=9, mew=1.4, zorder=2)
    ax.plot(EC[reg]["dG"], EC[reg]["dtr"], "o", color=dr.ECEARTH3, ms=3.6, mew=0, zorder=3)
    for run in RUNS:
        o = D["ours"][run][reg]
        ax.plot(o["dG"], o["dtr"], "D", color=dr.RUN[run], mec="white", mew=0.4, ms=MS_RUN, zorder=4)
    ax.set_xlim(-10, 0)
    ax.set_xlabel("Change in mean G (%)")
    r = np.corrcoef(x, y)[0, 1]
    print(f"{reg}: CMIP6 median dG {np.median(x):+.2f} [{np.percentile(x, 10):+.2f}, {np.percentile(x, 90):+.2f}], "
          f"all {int((x < 0).sum())}/20 negative; s/G {np.median(y):+.2f} [{np.percentile(y, 10):+.2f}, "
          f"{np.percentile(y, 90):+.2f}], {int((y > 0).sum())}/20 positive; r(dG, ds/G) = {r:+.2f}; EC-Earth3 "
          f"{EC[reg]['dG']:+.2f} / {EC[reg]['dtr']:+.2f}; ours "
          + ", ".join(f"{q} {D['ours'][q][reg]['dG']:+.2f} / {D['ours'][q][reg]['dtr']:+.2f}" for q in RUNS)
          + "; CMIP6 models at or above the lowest of ours: "
          + str(int((y >= min(D['ours'][q][reg]['dtr'] for q in RUNS)).sum())))


scatter(ax_a, "eu")
scatter(ax_b, "c22")
ax_a.set_ylabel("Change in 10 m wind / G (%)")
ax_a.set_ylim(-7.5, 4.5)
ax_a.set_title("8 European regions", fontsize=7)
ax_b.set_title("22 regions, 29–80° N", fontsize=7)
plt.setp(ax_b.get_yticklabels(), visible=False)
fs.panel_label(ax_a, "a")
fs.panel_label(ax_b, "b")

runs_h = [Line2D([], [], ls="", marker="D", color=dr.RUN[r], mec="white", mew=0.4, ms=MS_RUN, label=dr.RUN_LABEL[r])
          for r in RUNS]
cmip_h = [Line2D([], [], ls="", marker="o", color=dr.ECEARTH3, ms=3.6, mew=0, label="EC-Earth3"),
          Line2D([], [], ls="", marker="o", color=dr.CMIP6, ms=3.0, mew=0, label="CMIP6"),
          Line2D([], [], ls="", marker="+", color=dr.CMIP6, ms=7, mew=1.2, label="CMIP6 median")]
leg_frame(ax_a.legend(handles=cmip_h, loc="upper left", handletextpad=0.3, borderaxespad=0.3, fontsize=6))
leg_frame(ax_b.legend(handles=runs_h, loc="lower left", handletextpad=0.3, borderaxespad=0.3, fontsize=6))
fs.save(fig, "ed_transfer_scatter")
