"""
fig:europe - Europe-wide low-wind spells: the increase per K grows with the aggregation scale, and spells that span
several European regions become more frequent mainly because every region has more events.
Main figure since 2026-11-07 (three panels); the former panels b, c, d are fig:ed_europe (plot_ed_europe.py,
which imports the panel functions below).

  (a) Change in winter low-wind events per K of global warming against the aggregation scale over Europe: 5 deg
      land boxes in Europe (35-70 N, 10 W-30 E), 10 and 20 deg tiles centred in Europe, and Europe as one series.
      Area-weighted mean of ln(future / control) over the aggregates of a scale, per K.
  (b) Change per K of the share of winter time with at least k of the 8 European regions (DE, FR, IB, UK, PL, SC,
      IT, BK) in a low-wind event at once (all events, control thresholds).
  (c) The same with the future thresholds re-matched to 5 events per winter in every region (regional event rates
      held fixed), so only the co-occurrence itself changes.
Our runs on the 6-hourly footing, CMIP6 (20 models, historical 1951-1980 against SSP5-8.5 2071-2100; EC-Earth3
wind only, separately) on the daily footing. Open markers in (b) and (c): inside the 5-95 % range of the TCO95
control block null for that comparison.

Method: events after Mockert et al. (2023), threshold matched to 5 events per control winter in every series;
per K = 100 (exp(ln ratio / dT) - 1). Scale aggregation as grid_per_K.py (methods notes 15).
Data: data/europe.json from reduce_europe.py (sources in its header).
Environment: levante, module load python3/2025.01-gcc-13.3.0.  Output: graphics/europe.png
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

D = json.load(open(os.path.join(HERE, "data", "europe.json")))
RUNS = dr.RUN_ORDER
SC = D["scales"]["Europe"]
XS = np.arange(len(SC["scales"]))
XLAB = ["5°", "10°", "20°", "Europe"]
CO = D["cooccur"]
KM = 5                                            # k = 1..5 (k >= 6: < 1 day per winter in most controls)
K = np.arange(1, KM + 1)
OFF = np.linspace(-0.2, 0.2, len(RUNS))
PERK = "% K$^{-1}$"


def scale_axis(ax):
    ax.set_xticks(XS)
    ax.set_xticklabels(XLAB)
    ax.set_xlim(-0.25, XS[-1] + 0.25)
    ax.set_xlabel("Aggregation scale")


def k_axis(ax):
    ax.set_xticks(K)
    ax.set_xlim(0.5, KM + 0.5)
    ax.set_xlabel("At least k of 8 regions at once")


def band(ax, x, q, **kw):
    ax.fill_between(x, q["p10"], q["p90"], color=dr.CMIP6_BAND, lw=0, zorder=0, **kw)


def per_scale(ax, key):
    band(ax, XS, SC["cmip6"][key])
    ax.plot(XS, SC["cmip6"][key]["median"], color=dr.CMIP6, lw=1.0, zorder=1)
    for r in RUNS:
        ax.plot(XS, SC["runs"][r][key], color=dr.RUN[r], lw=0.9, marker="o", ms=2.6, zorder=3)
    scale_axis(ax)
    ax.set_ylim(0, 14)
    ax.set_yticks(range(0, 15, 2))


def cooccur_change(ax, v):
    """Change per K of P(N >= k); v = 'all' (control thresholds) or 'dept' (each region's share of winter time in
    events held fixed; since 2026-11-17 after Gerrit Lohmann's comment, before 'dep', fixed event counts)."""
    q = CO["cmip6"][v]
    ax.fill_between(K, q["p10"][:KM], q["p90"][:KM], color=dr.CMIP6_BAND, lw=0, zorder=0)
    ax.plot(K, q["median"][:KM], color=dr.CMIP6, lw=1.0, zorder=1)
    ax.axhline(0, color="black", lw=0.6, zorder=1)
    ec = CO["cmip6_models"]["EC-Earth3"]
    ax.scatter(K + 0.3, ec[f"perK_{v}"][:KM], s=9, marker="s", color=dr.ECEARTH3, lw=0, zorder=3)
    for i, r in enumerate(RUNS):
        y = np.array(CO["runs"][r][f"perK_{v}"][:KM])
        sig = np.array(CO["runs"][r][f"sig_{v}"][:KM]) != 0
        col = dr.RUN[r]
        ax.scatter(K + OFF[i], y, s=10, facecolor=np.where(sig, col, "white").tolist(), edgecolor=col, lw=0.7, zorder=4)
    ax.set_ylim(-15, 45)
    ax.set_yticks(range(-10, 45, 10))
    k_axis(ax)


def run_handles():
    return [Line2D([], [], color=dr.RUN[k], lw=0.9, marker="o", ms=2.6, label=dr.RUN_LABEL[k]) for k in RUNS]


def cmip_handles():
    return [Line2D([], [], color=dr.CMIP6, lw=1.0, label="CMIP6 median"),
            Patch(color=dr.CMIP6_BAND, lw=0, label="CMIP6 10–90 %")]


def main():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=fs.size("full", 7.2))

    per_scale(a, "perK")
    a.set_ylabel(f"Change in low-wind events ({PERK})")
    fs.panel_label(a, "a")
    cooccur_change(b, "all")
    b.set_ylabel(f"Change in co-occurrence ({PERK})")
    fs.panel_label(b, "b")
    cooccur_change(c, "dept")
    c.set_ylabel(f"Change at fixed regional time ({PERK})")
    fs.panel_label(c, "c")

    h = run_handles() + cmip_handles()
    h += [Line2D([], [], ls="", marker="s", ms=3, color=dr.ECEARTH3, label="EC-Earth3 (b, c)"),
          Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec="0.3", label="inside control null (b, c)")]
    fig.legend(handles=h, loc="outside lower center", ncol=5, fontsize=6, handletextpad=0.4, columnspacing=1.0,
               labelspacing=0.3, handlelength=1.8)

    # numbers for the text
    print("Europe family, per K all (CMIP6 median [10-90 %]) and our runs:")
    m = SC["cmip6"]
    for i, s in enumerate(SC["scales"]):
        print(f"  CMIP6 {s:7s} {m['perK']['median'][i]:+.1f} [{m['perK']['p10'][i]:+.1f}, {m['perK']['p90'][i]:+.1f}]")
    for r in RUNS:
        print(f"  {r:10s} perK " + " ".join(f"{v:+.1f}" for v in SC["runs"][r]["perK"]))
    for v in ("all", "dep", "dept"):
        q = CO["cmip6"][v]
        print(f"  co-occurrence {v}: CMIP6 median " + " ".join(f"{x:+.1f}" for x in q["median"][:KM])
              + f"  [p10 {q['p10'][3]:+.1f}, p90 {q['p90'][3]:+.1f} at k = 4]  up {q['n_up'][:KM]}  beyond null {q['n_beyond_null'][:KM]}")
        for r in RUNS:
            print(f"    {r:10s} " + " ".join(f"{x:+.1f}" for x in CO["runs"][r][f"perK_{v}"][:KM]) + f"  sig {CO['runs'][r][f'sig_{v}'][:KM]}")
        print(f"    EC-Earth3  " + " ".join(f"{x:+.1f}" for x in CO["cmip6_models"]["EC-Earth3"][f"perK_{v}"][:KM]))
    fs.save(fig, "europe")


if __name__ == "__main__":
    main()
