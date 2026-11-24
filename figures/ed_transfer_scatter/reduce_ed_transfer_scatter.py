"""
Reduce the geostrophic-wind and transfer results of the analysis repository to the small file that
plot_ed_transfer_scatter.py reads (fig:ed_transfer_scatter; panels a and b of the former fig:geostrophic,
moved to Extended Data on 2026-11-07; the per-regime panel c went to fig:mechanism).

Source (analysis repo /work/ab0246/a270092/software/dark-doldrums-project, dunkelflaute/results/regimes/):
  transfer_checks.json (dunkelflaute/scripts/regimes/transfer_checks.py, methods_notes Sect. 13c, job 28773133):
  change in winter-mean G and in the transfer sum(s)/sum(G) for every run and CMIP6 model, on one footing:
  10 m speed s, G = |grad msl| / (rho f) from daily msl interpolated bilinearly to a global 2.5 deg grid (the CMIP6
  way), field means over the 8 European regions ("eu") and the 22 regions between 29 and 80 N ("cmip22").
  Our runs: variant "spd10|bilin_global". CMIP6: 20 models, historical 1951-1980 vs SSP5-8.5 2071-2100;
  EC-Earth3 (wind only) separately.
Note: the 13b table quotes our runs on the 8 European regions with box-mean G (+1.6 to +4.1 %) next to CMIP6 on
22 regions; this file keeps the like-for-like pairs instead.

Run: module load python3/2025.01-gcc-13.3.0; python3 reduce_ed_transfer_scatter.py   -> data/ed_transfer_scatter.json
"""
import json
import os

import numpy as np

RES = "/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute/results/regimes"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ed_transfer_scatter.json")
RUNS = ["9km", "31km", "100km", "eerie_ctl", "eerie_hist"]
VAR = "spd10|bilin_global"

tc = json.load(open(f"{RES}/transfer_checks.json"))
out = dict(source=f"{RES}/transfer_checks.json", ours={}, cmip6={}, ecearth3={})


def pair(v, reg):
    return dict(dG=v[reg]["mean_G_change_pct"], dtr=v[reg]["transfer_change_pct"])


for run in RUNS:
    o = tc["ours"][run][VAR]
    out["ours"][run] = dict(dT=tc["ours"][run]["dT"], eu=pair(o, "eu"), c22=pair(o, "cmip22"))
for m, v in tc["cmip6"]["models"].items():
    rec = dict(dT=v["dT"], eu=pair(v, "eu"), c22=pair(v, "cmip22"))
    if v["group"] == "cmip6":
        out["cmip6"][m] = rec
    else:
        out["ecearth3"] = rec | dict(name=m)

# checks against the stored ensemble numbers
c = out["cmip6"]
assert len(c) == 20 and out["ecearth3"]["name"] == "EC-Earth3"
for reg, key in (("eu", "ensemble_eu"), ("c22", "ensemble_cmip22")):
    med = np.median([x[reg]["dtr"] for x in c.values()])
    assert np.isclose(med, tc["cmip6"][f"{key}_transfer_change_pct"]["median"]), (reg, med)
json.dump(out, open(OUT, "w"), indent=1)
print(f"wrote {OUT}")
