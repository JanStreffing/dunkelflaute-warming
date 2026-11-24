"""
fig:ed_europe (Extended Data) - why the per-K increase grows with the aggregation scale, and how often several
European regions are in a low-wind event at once (the former panels b, c, d of fig:europe, 2026-11-07).

  (a) Change in winter low-wind events per K against the aggregation scale (as fig:europe a) after rescaling each
      aggregate's future series to its control winter mean (mean removed).
  (b) Coefficient of variation (std / mean) of the 48 h running mean wind CF against the scale: control (solid)
      and future (CMIP6 median, dashed), ERA5 1980-2026 on the daily and the 6-hourly footing.
  (c) Share of winter time with at least k of the 8 European regions (DE, FR, IB, UK, PL, SC, IT, BK) in a low-wind
      event at once, control periods and ERA5, with the value for independent regions at ERA5's daily event rates.
Our runs on the 6-hourly footing, CMIP6 (20 models, historical 1951-1980 against SSP5-8.5 2071-2100) daily.
Method and data as plot_europe.py (whose panel functions are imported); data/europe.json from reduce_europe.py.
Environment: levante, module load python3/2025.01-gcc-13.3.0.  Output: graphics/ed_europe.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_europe as pe  # noqa: E402  (also sets up figstyle and dfroles)
from plot_europe import CO, K, KM, OFF, PERK, RUNS, SC, XS, dr, fs  # noqa: E402


def main():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=fs.size("full", 7.2))

    # (a) per K with the mean removed
    pe.per_scale(a, "perK_mr")
    a.set_ylim(0, 9)                                  # the data stay below 8 % per K
    a.set_yticks(range(0, 9, 2))
    a.set_ylabel(f"Change, mean removed ({PERK})")
    fs.panel_label(a, "a")

    # (b) CV against scale
    pe.band(b, XS, SC["cmip6"]["cv_ctl"])
    b.plot(XS, SC["cmip6"]["cv_ctl"]["median"], color=dr.CMIP6, lw=1.0, zorder=1)
    b.plot(XS, SC["cmip6"]["cv_fut"]["median"], color=dr.CMIP6, lw=1.0, ls=(0, (4, 2)), zorder=1)
    for r in RUNS:
        b.plot(XS, SC["runs"][r]["cv_ctl"], color=dr.RUN[r], lw=0.9, marker="o", ms=2.6, zorder=3)
    b.plot(XS, SC["era5"]["day"]["cv_ctl"], color=dr.OBS, lw=1.0, zorder=4)
    b.plot(XS, SC["era5"]["6h"]["cv_ctl"], color=dr.OBS, lw=1.0, ls=(0, (1, 1.2)), zorder=4)
    pe.scale_axis(b)
    b.set_ylim(0.2, 1.2)
    b.set_ylabel("CV of the 48 h mean wind CF")
    fs.panel_label(b, "b")

    # (c) P(N >= k) in the controls and ERA5
    P = CO["cmip6"]["P_ctl"]
    c.fill_between(K, np.array(P["p10"][:KM]) * 100, np.array(P["p90"][:KM]) * 100, color=dr.CMIP6_BAND, lw=0, zorder=0)
    c.plot(K, np.array(P["median"][:KM]) * 100, color=dr.CMIP6, lw=1.0, zorder=1)
    for i, r in enumerate(RUNS):
        c.scatter(K + OFF[i], np.array(CO["runs"][r]["P_ctl"][:KM]) * 100, s=8, color=dr.RUN[r], lw=0, zorder=3)
    c.plot(K, np.array(CO["era5"]["day"]["P"][:KM]) * 100, color=dr.OBS, lw=1.0, zorder=4)
    c.plot(K, np.array(CO["era5"]["6h"]["P"][:KM]) * 100, color=dr.OBS, lw=1.0, ls=(0, (1, 1.2)), zorder=4)
    c.plot(K, np.array(CO["era5"]["day"]["P_indep"][:KM]) * 100, color=dr.OBS, lw=0.6, ls=(0, (5, 1.5, 1, 1.5)), zorder=4)
    c.set_yscale("log")
    c.set_ylim(0.01, 60)
    c.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10]))
    c.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    c.yaxis.set_minor_locator(NullLocator())
    c.set_ylabel("Winter time in events (%)")
    pe.k_axis(c)
    fs.panel_label(c, "c")

    h = pe.run_handles() + pe.cmip_handles()
    h += [Line2D([], [], color=dr.CMIP6, lw=1.0, ls=(0, (4, 2)), label="CMIP6 future (b)"),
          Line2D([], [], color=dr.OBS, lw=1.0, label="ERA5, daily"),
          Line2D([], [], color=dr.OBS, lw=1.0, ls=(0, (1, 1.2)), label="ERA5, 6-hourly"),
          Line2D([], [], color=dr.OBS, lw=0.6, ls=(0, (5, 1.5, 1, 1.5)), label="ERA5, independent regions (c)")]
    fig.legend(handles=h, loc="outside lower center", ncol=4, fontsize=6, handletextpad=0.4, columnspacing=1.0,
               labelspacing=0.3, handlelength=1.8)

    # numbers for the text
    m = SC["cmip6"]
    for i, s in enumerate(SC["scales"]):
        print(f"  CMIP6 {s:7s} mean removed {m['perK_mr']['median'][i]:+.1f} [{m['perK_mr']['p10'][i]:+.1f}, "
              f"{m['perK_mr']['p90'][i]:+.1f}]; CV {m['cv_ctl']['median'][i]:.2f} -> {m['cv_fut']['median'][i]:.2f}; "
              f"ERA5 CV day {SC['era5']['day']['cv_ctl'][i]:.2f} 6h {SC['era5']['6h']['cv_ctl'][i]:.2f}")
    for r in RUNS:
        x = SC["runs"][r]
        print(f"  {r:10s} mr " + " ".join(f"{v:+.1f}" for v in x["perK_mr"]) + "  CV " + " ".join(f"{v:.2f}" for v in x["cv_ctl"]))
    print("  P(N >= 4) ctl: ours " + " ".join(f"{100 * CO['runs'][r]['P_ctl'][3]:.1f}" for r in RUNS)
          + f"; CMIP6 {100 * P['median'][3]:.1f} [{100 * P['p10'][3]:.1f}, {100 * P['p90'][3]:.1f}]; ERA5 day "
          f"{100 * CO['era5']['day']['P'][3]:.1f}, 6h {100 * CO['era5']['6h']['P'][3]:.1f}, independent "
          f"{100 * CO['era5']['day']['P_indep'][3]:.2f}")
    fs.save(fig, "ed_europe")


if __name__ == "__main__":
    main()
