"""
Reduce the regime and geostrophic-wind results of the analysis repository to the small file that
plot_mechanism.py reads (fig:mechanism; replaces the former fig:regimes and fig:geostrophic c, 2026-11-07).

Sources (analysis repo /work/ab0246/a270092/software/dark-doldrums-project, dunkelflaute/results/):
  - regimes/regime_summary.json (dunkelflaute/scripts/regimes/regime_analysis.py, methods_notes Sect. 13; run
    2026-11-05).
      Regimes: k-means (k = 4) on the first 10 EOFs of ERA5 Sep-Mar daily msl anomalies, 20-80 N, 80 W-40 E,
      winters 1979/80-2024/25 (Cassou, 2008; Michelangeli et al., 1995). Model days are projected on the ERA5 EOFs
      and assigned to the nearest ERA5 centroid, anomalies from the comparison's control seasonal cycle
      ("ctlclim"). Events: wind only, 48 h, threshold matched to 5 events per control winter, 8 European regions
      (DE, FR, IB, UK, PL, SC, IT, BK); an event's regime is the most frequent regime over its calendar days.
      Decomposition per region: f_k regime days per winter, lam_k events per regime day,
      total = sum lam_k^ctl df_k (frequency term) + sum f_k^fut dlam_k (within-regime term).
  - regimes/geostrophic_summary.json (dunkelflaute/scripts/regimes/geostrophic.py, Sect. 13b): change in mean
    geostrophic speed G within each ERA5 regime, field over the 8 European regions; our runs with box-mean G,
    CMIP6 (20 models) and EC-Earth3 (cmip6_windonly) from daily msl on the 2.5 deg grid. Also each comparison's dT.
  - regions/region_per_K_summary.json (region_per_K.py): global-mean warming dT of our comparisons (checked
    against the dT stored in geostrophic_summary.json).
Reduction here: means over the 8 regions of the decomposition terms and of lam_k (x 100 = events per 100 regime
days); decomposition terms divided by dT (events per winter per K, additive); G change per regime per K as
100 (exp(ln(1 + dG/100) / dT) - 1), the per-K convention of the paper.
Comparisons: 9 km 1950C 1953-69 vs 2080C 2083-92; 31 km 1953-69 vs SSP5-8.5 2081-99; 100 km 147-winter control vs
2081-99; IFS-FESOM2-SR SSP2-4.5 2041-70 vs control 1972-2050 (ctl) and vs historical 1971-2000 (hist);
CMIP6 historical 1951-1980 vs SSP5-8.5 2071-2100.

Run: module load python3/2025.01-gcc-13.3.0; python3 reduce_mechanism.py   -> data/mechanism.json
"""
import json
import os

import numpy as np

RES = "/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute/results"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "mechanism.json")
RUNS = ["9km", "31km", "100km", "eerie_ctl", "eerie_hist"]
EU8 = ["DE", "FR", "IB", "UK", "PL", "SC", "IT", "BK"]
REG = ["NAO+", "NAO-", "ScBL", "AR"]
PERIODS = {"9km": "1953-1969 vs 2083-2092", "31km": "1953-1969 vs 2081-2099", "100km": "1953-2099 (control) vs 2081-2099",
           "eerie_ctl": "1972-2050 (control) vs 2041-2070", "eerie_hist": "1971-2000 vs 2041-2070"}


def per_k(pct, dT):
    return float(100 * (np.exp(np.log1p(pct / 100) / dT) - 1))


rs = json.load(open(f"{RES}/regimes/regime_summary.json"))
gs = json.load(open(f"{RES}/regimes/geostrophic_summary.json"))
pk = json.load(open(f"{RES}/regions/region_per_K_summary.json"))
assert rs["names"] == REG

out = dict(sources=[f"{RES}/regimes/regime_summary.json", f"{RES}/regimes/geostrophic_summary.json",
                    f"{RES}/regions/region_per_K_summary.json"],
           regimes=REG, era5=rs["era5"], runs={}, cmip6={}, ecearth3={})
for run in RUNS:
    dT = pk["dT"][run]["dT"]
    assert np.isclose(dT, gs["ours"][run]["dT"]), run
    fr = rs["models"][run]["freq"]
    rows = [rs["events"][run][f"wind|{r}"] for r in EU8]
    tot = np.array([r["total_change"] for r in rows])
    fq = np.array([r["frequency_term"] for r in rows])
    wi = np.array([r["within_regime_term"] for r in rows])
    assert np.allclose(tot, fq + wi), run                        # the two terms add up exactly
    for r in rows:                                               # total = future minus control events per winter
        assert np.isclose(sum(r["fut"]["events_per_winter"]) - sum(r["ctl"]["events_per_winter"]), r["total_change"])
    g = gs["ours"][run]["field"]["europe"]["regimes"]
    dG = [g[r]["mean_G_change_pct"] for r in REG]
    out["runs"][run] = dict(
        periods=PERIODS[run], dT=dT,
        n_winters=[rows[0]["ctl"]["n_winters"], rows[0]["fut"]["n_winters"]],
        freq_ctl=[fr["ctlclim"][n]["control"] for n in REG],
        freq_fut=[fr["ctlclim"][n]["future"] for n in REG],
        freq_change_p05_p95=[fr["ctlclim"][n]["change_p05_p95"] for n in REG],
        events_ctl_per_winter=float(np.mean([sum(r["ctl"]["events_per_winter"]) for r in rows])),
        per100_ctl=(100 * np.mean([r["events_per_regime_day_ctl"] for r in rows], axis=0)).tolist(),
        per100_fut=(100 * np.mean([r["events_per_regime_day_fut"] for r in rows], axis=0)).tolist(),
        total=float(tot.mean()), frequency=float(fq.mean()), within=float(wi.mean()),
        total_perK=float(tot.mean() / dT), frequency_perK=float(fq.mean() / dT), within_perK=float(wi.mean() / dT),
        within_perK_regions=(wi / dT).tolist(), frequency_perK_regions=(fq / dT).tolist(),
        within_positive_regions=int((wi > 0).sum()),
        regime_dG=dG, regime_dG_perK=[per_k(v, dT) for v in dG],
    )

for m, v in gs["cmip6"].items():
    e = v["field"]["europe"]["regimes"]
    dG = [e[r]["mean_G_change_pct"] for r in REG]
    out["cmip6"][m] = dict(dT=v["dT"], regime_dG=dG, regime_dG_perK=[per_k(x, v["dT"]) for x in dG])
assert len(out["cmip6"]) == 20
for k, r in enumerate(REG):                                      # check against the stored ensemble medians
    assert np.isclose(np.median([x["regime_dG"][k] for x in out["cmip6"].values()]),
                      gs["cmip6_ensemble"][f"europe_{r}_mean_G_change_pct"]), r
(m, v), = gs["cmip6_windonly"].items()
e = v["field"]["europe"]["regimes"]
dG = [e[r]["mean_G_change_pct"] for r in REG]
out["ecearth3"] = dict(name=m, dT=v["dT"], regime_dG=dG, regime_dG_perK=[per_k(x, v["dT"]) for x in dG])
json.dump(out, open(OUT, "w"), indent=1)
print(f"wrote {OUT}")
