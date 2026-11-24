"""
fig:ed_meantail (Extended Data) - how much of the increase in low-wind events the mean wind decline explains
(panel b of the former fig:meantail, 2026-11-07; panel a moved into fig:perK, scripts/perK).
Wind only, field means over 24 Northern-Hemisphere land regions.

  Change per K with the mean change removed (future series rescaled to the control mean and events recounted at
  the same threshold) against the change per K for all events, for 20 CMIP6 models (daily footing), EC-Earth3
  (wind only) and our runs (6-hourly footing). Lines: share of ln(ratio) explained by the mean shift (0, 25, 50 %).

Data (data/meantail.csv) is reduced from the analysis repository
(/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute) by `python3 plot_ed_meantail.py --reduce`:
  results/regions/region_per_K_summary.json  (our runs: dT, field_per_K, mean_vs_tail; region_per_K.py)
  results/cmip6/daily_events_summary.json    (CMIP6: dT, pct_per_K, mean_change_pct, share_from_mean; daily_events.py)
The same csv fed panel a of the former fig:meantail (now fig:perK d, which has its own copy in scripts/perK/data).
per K mean removed = 100 (exp((1 - share) ln ratio / dT) - 1).
Environment: module load python3/2025.01-gcc-13.3.0. Output: graphics/ed_meantail.png
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import figstyle as fs                       # noqa: E402
import dfroles as dr                        # noqa: E402
import matplotlib.pyplot as plt             # noqa: E402
from matplotlib.lines import Line2D         # noqa: E402

AN = "/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute"
DATA = os.path.join(HERE, "data", "meantail.csv")
OURS = dr.RUN_ORDER          # since 2026-11-09 without the IFS-FESOM historical baseline (Supplement only)
FIELDS = ["group", "name", "role", "dT", "ratio", "pct_per_K", "pct_per_K_p05", "pct_per_K_p95", "mean_change_pct",
          "mean_change_per_K", "share_from_mean", "pct_per_K_meanremoved"]


def reduce():
    r = json.load(open(f"{AN}/results/regions/region_per_K_summary.json"))
    c = json.load(open(f"{AN}/results/cmip6/daily_events_summary.json"))["comparisons"]
    rows = []
    for n in OURS:
        dT = r["dT"][n]["dT"]
        f, m = r["field_per_K"][n]["wind"], r["mean_vs_tail"][n]["wind"]["field"]
        assert abs(f["mean_ratio"] - m["mean_ratio"]) < 1e-9
        rows.append(dict(group="ours", name=n, role=n, dT=dT, ratio=f["mean_ratio"], pct_per_K=f["pct_per_K"],
                         pct_per_K_p05=f["pct_per_K_p05_p95"][0], pct_per_K_p95=f["pct_per_K_p05_p95"][1],
                         mean_change_pct=m["mean_change_pct"], mean_change_per_K=m["mean_change_pct"] / dT,
                         share_from_mean=m["share_explained_by_mean"],
                         pct_per_K_meanremoved=float(100 * (np.exp(np.log(m["mean_ratio_meanremoved"]) / dT) - 1))))
    for name, v in c.items():
        if v["group"] not in ("cmip6", "cmip6_windonly"):
            continue
        w, dT = v["wind"], v["dT"]
        rows.append(dict(group=v["group"], name=name.split("|")[0], role="ecearth3" if v["group"] == "cmip6_windonly" else "cmip6",
                         dT=dT, ratio=w["mean_ratio"], pct_per_K=w["pct_per_K"], pct_per_K_p05=np.nan, pct_per_K_p95=np.nan,
                         mean_change_pct=w["mean_change_pct"], mean_change_per_K=w["mean_change_pct"] / dT,
                         share_from_mean=w["share_from_mean"],
                         pct_per_K_meanremoved=float(100 * (np.exp((1 - w["share_from_mean"]) * np.log(w["mean_ratio"]) / dT) - 1))))
    with open(DATA, "w", newline="") as fh:
        fh.write("# fig:ed_meantail data (formerly fig:meantail), wind only, reduced by plot_ed_meantail.py --reduce from region_per_K_summary.json and"
                 " daily_events_summary.json (analysis repo, dunkelflaute/results)\n")
        wr = csv.DictWriter(fh, FIELDS)
        wr.writeheader()
        for row in rows:
            wr.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"wrote {DATA} ({len(rows)} rows)")


def load():
    with open(DATA) as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    for row in rows:
        for k in FIELDS[3:]:
            row[k] = float(row[k])
    return rows


def main():
    if "--reduce" in sys.argv:
        reduce()
    rows = load()
    cm = [r for r in rows if r["role"] == "cmip6"]
    ec = [r for r in rows if r["role"] == "ecearth3"]
    ou = [r for r in rows if r["group"] == "ours"]
    get = lambda rr, k: np.array([r[k] for r in rr])                        # noqa: E731

    fig, ax = plt.subplots(figsize=fs.size("mid", 6.4))
    xx = np.linspace(0, 13.5, 100)
    for sh in (0.0, 0.25, 0.5):
        yy = 100 * ((1 + xx / 100) ** (1 - sh) - 1)
        ax.plot(xx, yy, color="0.6" if sh else "black", lw=0.6, ls="-" if sh == 0 else (0, (3, 2)), zorder=1)
        xe = 100 * ((1 + 8 / 100) ** (1 / (1 - sh)) - 1)                  # where the line reaches the top
        if xe < xx[-1]:
            ax.text(xe, 8.1, f"{100 * sh:.0f} %", fontsize=6, color="0.4", ha="center", va="bottom", clip_on=False)
        else:
            ax.text(xx[-1] + 0.2, yy[-1], f"{100 * sh:.0f} %", fontsize=6, color="0.4", ha="left", va="center",
                    clip_on=False)
    ax.scatter(get(cm, "pct_per_K"), get(cm, "pct_per_K_meanremoved"), s=9, color=dr.CMIP6, lw=0, zorder=3)
    for r in ec:
        ax.scatter(r["pct_per_K"], r["pct_per_K_meanremoved"], s=13, marker="s", color=dr.ECEARTH3, lw=0, zorder=3)
    for r in ou:
        ax.scatter(r["pct_per_K"], r["pct_per_K_meanremoved"], s=20, color=dr.RUN[r["role"]], lw=0, zorder=5)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 8)                       # the data stay below 7 % per K; the lines are not 1:1 on paper
    ax.set_xlabel("Change in low-wind events (% K$^{-1}$)")
    ax.set_ylabel("Change with the mean change removed (% K$^{-1}$)")
    h = [Line2D([], [], ls="", marker="o", ms=4, color=dr.RUN[k], label=dr.RUN_LABEL[k]) for k in dr.RUN_ORDER]
    h += [Line2D([], [], ls="", marker="o", ms=3.5, color=dr.CMIP6, label="CMIP6, 20 models"),
          Line2D([], [], ls="", marker="s", ms=3.5, color=dr.ECEARTH3, label="EC-Earth3")]
    fig.legend(handles=h, loc="outside right upper", fontsize=6, handletextpad=0.2,
               labelspacing=0.3).get_frame().set_linewidth(0.5)
    sc, so = get(cm, "share_from_mean"), get(ou, "share_from_mean")
    print(f"share from mean: CMIP6 median {np.median(sc):.0%} (10-90 % {np.percentile(sc, 10):.0%}..{np.percentile(sc, 90):.0%}, "
          f"range {sc.min():.0%}..{sc.max():.0%}); ours " + ", ".join(f"{r['name']} {r['share_from_mean']:.0%}" for r in ou)
          + f"; EC-Earth3 {ec[0]['share_from_mean']:.0%}")
    print(f"per K all: CMIP6 median {np.median(get(cm, 'pct_per_K')):+.2f}; mean removed: CMIP6 median "
          f"{np.median(get(cm, 'pct_per_K_meanremoved')):+.2f} [{np.percentile(get(cm, 'pct_per_K_meanremoved'), 10):+.2f}, "
          f"{np.percentile(get(cm, 'pct_per_K_meanremoved'), 90):+.2f}], ours "
          + ", ".join(f"{r['name']} {r['pct_per_K']:+.2f} -> {r['pct_per_K_meanremoved']:+.2f}" for r in ou))
    fs.save(fig, "ed_meantail")


if __name__ == "__main__":
    main()
