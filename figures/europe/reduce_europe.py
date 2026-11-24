"""
Reduce the analysis-repo results for fig:europe to data/europe.json.

Sources (analysis repo /work/ab0246/a270092/software/dark-doldrums-project, dunkelflaute/):
  results/regions/cooccur_scale_cv.json        scripts/regions/cooccur_scale_cv.py (job 28790631, 2026-11-06):
                                               per K, mean removed, mean only, CV of the 48 h mean, elasticity, per
                                               aggregation scale; NH and Europe families; our runs (6-hourly),
                                               20 CMIP6 models and the EERIE/TCO95 bridges (daily), ERA5 1980-2026
  results/regions/cooccur_events_summary.json  scripts/regions/cooccur_events.py (job 28790567, 2026-11-06):
                                               P(N >= k of 8 European regions in a low-wind event at once), control
                                               and future, per K (all, mean removed, dependence only by event count and,
                                               since 2026-11-17, by time share 'dept'), TCO95 block null
  results/regions/cooccur_generation_check.json  scripts/regions/cooccur_generation_check.py (DE, PL, SE generation)
ERA5 input: data/regions/cooccur_era5_wind.npz from scripts/regions/cooccur_extract_era5.py (job 28790362).

Usage: module load python3/2025.01-gcc-13.3.0; python3 reduce_europe.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AN = "/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute/results/regions"
RUNS = ["9km", "31km", "100km", "eerie_ctl", "eerie_hist"]
KMAX = 6


def main():
    S = json.load(open(f"{AN}/cooccur_scale_cv.json"))
    C = json.load(open(f"{AN}/cooccur_events_summary.json"))
    G = json.load(open(f"{AN}/cooccur_generation_check.json"))
    out = dict(scales={}, cooccur={}, generation=G)
    keys = ("perK", "perK_mr", "perK_mo", "cv_ctl", "cv_fut", "elast", "mean_pct", "lr_mo", "lr_mo_pred", "n")
    for fam, scl in (("NH", S["scales_NH"]), ("Europe", S["scales_Europe"])):
        f = dict(scales=scl, runs={}, cmip6={}, cmip6_models={}, era5={})
        for r in RUNS:
            sc = S["comparisons"][f"6h|{r}"]["scales"][fam]
            f["runs"][r] = {k: [sc[s].get(k) for s in scl] for k in keys}
        for k in ("perK", "perK_mr", "perK_mo", "cv_ctl", "cv_fut", "elast", "mean_pct"):
            f["cmip6"][k] = {q: [S["cmip6_ensemble"][fam][s][k][q] for s in scl] for q in ("median", "p10", "p90")}
        for n, v in S["comparisons"].items():
            if n.startswith("day|cmip6|"):
                f["cmip6_models"][n.split("|")[2]] = {k: [v["scales"][fam][s].get(k) for s in scl] for k in keys}
        for tag in ("6h", "day"):
            sc = S["comparisons"]["era5"]["scales"][tag][fam]
            f["era5"][tag] = {k: [sc[s][k] for s in scl] for k in ("cv_ctl", "elast", "p5_ctl")}
        out["scales"][fam] = f
    # co-occurrence, k = 1..KMAX
    co = dict(k=list(range(1, KMAX + 1)), runs={}, cmip6={}, cmip6_models={}, era5={}, null={})
    for r in RUNS:
        row = C["six_hourly"][r]
        co["runs"][r] = dict(dT=row["dT"], P_ctl=row["ctl"]["P"][:KMAX], P_fut=row["all"]["P"][:KMAX],
                             **{f"perK_{v}": row[v]["perK"][:KMAX] for v in ("all", "mr", "dep", "dept")},
                             **{f"sig_{v}": row[v]["outside_null"][:KMAX] for v in ("all", "mr", "dep", "dept")})
    for n, row in C["daily"].items():
        if row["group"] in ("cmip6", "cmip6_windonly"):
            co["cmip6_models"][n.split("|")[0]] = dict(group=row["group"], dT=row["dT"], P_ctl=row["ctl"]["P"][:KMAX],
                                                       P_fut=row["all"]["P"][:KMAX],
                                                       **{f"perK_{v}": row[v]["perK"][:KMAX] for v in ("all", "mr", "dep", "dept")},
                                                       **{f"sig_{v}": row[v]["outside_null"][:KMAX] for v in ("all", "mr", "dep", "dept")})
    e = C["cmip6_ensemble"]
    for v in ("all", "mr", "dep", "dept"):
        co["cmip6"][v] = {q: e[v][f"perK_{q}"][:KMAX] for q in ("median", "p10", "p90")}
        co["cmip6"][v]["n_up"] = e[v]["n_up"][:KMAX]
        co["cmip6"][v]["n_beyond_null"] = e[v]["n_outside_null_up"][:KMAX]
    co["cmip6"]["P_ctl"] = dict(median=e["ctl_P_median"][:KMAX], p10=e["ctl_P_p10_p90"][0][:KMAX], p90=e["ctl_P_p10_p90"][1][:KMAX])
    for tag in ("6h", "day"):
        x = C["era5"][tag]
        co["era5"][tag] = dict(P=x["P"][:KMAX], P_indep=x["P_indep"][:KMAX], jaccard_mean=x["jaccard_mean"], n_winters=x["n_winters"])
    co["null"] = C["null"]
    out["cooccur"] = co
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "data", "europe.json"), "w"), indent=0)
    print("wrote data/europe.json")


if __name__ == "__main__":
    main()
