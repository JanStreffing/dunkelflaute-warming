"""
Perfect-model test over the 24 Northern Hemisphere regions (wind part), for panel (d) of fig:perfectmodel.

Source (analysis repository /work/ab0246/a270092/software/dark-doldrums-project, read-only):
  dunkelflaute/data/regions/tco95_{ctl1950g,hi1950g}.npz from dunkelflaute/scripts/regions/extract_tco95.py:
  3-hourly region-mean land CF, wind from the uncalibrated log law (`wind`, the recipe of every run in the paper)
  and from the native 100 m wind (`wind_native`), solar from the native ssrd (`solar`).
Method exactly as dunkelflaute/scripts/regions/region_events.py (its own functions are used): 6-hourly footing,
48 h = 8 steps, window expansion, threshold matched per region, metric and wind source so that the control
(ctl1950g winters 1953-2099) has 5 events per winter; future = hi1950g winters 2081-2099.
Metrics: wind alone, and combined 0.44 solar + 0.56 wind (solar native in both, so only the wind recipe differs).
Check printed: the log-law ratios reproduce region_events_summary.json (comparison "100km").

Output data/perfectmodel_regions.csv: region, metric, ratio_loglaw, ratio_native, control base rates.
Environment: module load python3/2025.01-gcc-13.3.0
Usage:       python3 reduce_perfectmodel_regions.py
"""
import json
import os
import sys

import numpy as np

ROOT = "/work/ab0246/a270092/software/dark-doldrums-project"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ROOT}/dunkelflaute/scripts/regions")
import region_events as re_   # noqa: E402

DATA = f"{ROOT}/dunkelflaute/data/regions"
SUMMARY = f"{ROOT}/dunkelflaute/results/regions/region_events_summary.json"
OUT = os.path.join(HERE, "data", "perfectmodel_regions.csv")
CTL, FUT = ("tco95_ctl1950g", 1953, 2099), ("tco95_hi1950g", 2081, 2099)


def load(name):
    z = np.load(f"{DATA}/{name}.npz")
    assert list(z["regions"]) == re_.rg.REGIONS
    assert json.loads(str(z["meta"]))["dt_h"] == 3
    d = {k: z[k] for k in ("time", "solar", "wind", "wind_native")}
    d["time"] = d["time"].astype("datetime64[s]")
    d = re_.to_6h(d)
    d["winter"] = re_.winter_of(d["time"])
    return d


def main():
    runs = {CTL[0]: load(CTL[0]), FUT[0]: load(FUT[0])}
    summ = json.load(open(SUMMARY))["comparisons"]["100km"]
    rows = []
    for kind in ("wind", "comb"):
        for i, reg in enumerate(re_.rg.REGIONS):
            row = dict(region=reg, metric=kind)
            for src, key in (("loglaw", "wind"), ("native", "wind_native")):
                view = {n: dict(d, wind=d[key]) for n, d in runs.items()}
                thr = re_.matched_threshold(view[CTL[0]], kind, i, CTL[1], CTL[2])
                _, c = re_.per_winter(view[CTL[0]], kind, i, CTL[1], CTL[2], np.array([thr]))
                _, f = re_.per_winter(view[FUT[0]], kind, i, FUT[1], FUT[2], np.array([thr]))
                cm = c[:, 0].mean()
                row[f"ctl_{src}"], row[f"ratio_{src}"] = cm, (f[:, 0].mean() / cm if cm else np.nan)
            ref = summ[kind][reg]["ratio"]
            same = abs(row["ratio_loglaw"] - ref) < 1e-9 or (np.isnan(row["ratio_loglaw"]) and np.isnan(ref))
            assert same, (kind, reg, row["ratio_loglaw"], ref)
            rows.append(row)
    print("log-law ratios reproduce region_events_summary.json (100km)")
    with open(OUT, "w") as fh:
        fh.write("# from reduce_perfectmodel_regions.py; TCO95 future (2081-2099) / control (1953-2099) events, "
                 "6-hourly footing, threshold matched to 5 events per control winter per source\n")
        fh.write("region,metric,ratio_loglaw,ratio_native,ctl_loglaw,ctl_native\n")
        for r in rows:
            fh.write(f"{r['region']},{r['metric']},{r['ratio_loglaw']:.5f},{r['ratio_native']:.5f},"
                     f"{r['ctl_loglaw']:.3f},{r['ctl_native']:.3f}\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
