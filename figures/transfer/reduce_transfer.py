"""
Reduce the transfer-check results of the analysis repository to the small file that plot_transfer.py reads.
All values: winter (Sep-Mar), field mean over the 8 European regions (DE, FR, IB, UK, PL, SC, IT, BK), in %.

Sources (analysis repo /work/ab0246/a270092/software/dark-doldrums-project, dunkelflaute/results/regimes/):
  (a) transfer_stability.json (dunkelflaute/scripts/regimes/transfer_stability.py, methods_notes Sect. 13d; jobs
      28773134, 28773136). TCO95 rerun, ctl1950g 1953-2099 vs hi1950g 2081-2099 ("100km") and hi1950g 1951-1980 vs
      2071-2099 ("hist_fut"). Transfer = sum(s)/sum(G) with s the log-law 100 m series of Sect. 13b and box-mean G.
      Split of its change into between-class and within-class parts for control quintile classes of G (B2/G_q5)
      and joint 5 x 5 classes of G and the inversion theta(level 85, ~300 m) - theta(2 m) (B2/G_x_inv_q5x5);
      90 % ranges from a 1000-draw winter bootstrap.
      weaker G = between(G); stability = between(G x inv) - between(G); residual = within(G x inv).
  (b) stability_cmip6.json (stability_cmip6_analysis.py, Sect. 13e): CMIP6 at-fixed-G term (within G quintiles,
      sfcWind, bilinear G; reproduces transfer_stability_cmip6.json) and the ssp585 - historical change of
      Lmon cropFrac (10 models); cross-model fit within_G ~ d_cropFrac.
      stability_cmip6_split_ours.json (stability_cmip6_split_ours.py): our runs on the same footing
      (variant spd10|bilin_global|eu8). Our runs have no land-cover change (fixed IFS land cover).
      lumip_landuse.json (lumip_analysis.py, Sect. 13g): land-use part of the CMIP6 term from the LUMIP per-pp
      effects and each model's crop and tree change (attribution 'cropFrac+treeFrac|late' = headline; all fit
      variants give the range), relative to the mean term of the 10 models with crop output.
  (c) hubheight_summary.json (hubheight_analysis.py, Sect. 13h; jobs 28777371, 28777752). CMIP6 per model
      (field, eu8): sfcWind, V1000 (daily 1000 hPa wind on cell-days with 1000 hPa >= 50 m above ground, about
      60-200 m), and their ratios to G. KACE-1-0-G has no valid pressure-level wind. TCO95 (100km, B4): 10 m and
      native 100 m speed and their ratios to G.

Run: module load python3/2025.01-gcc-13.3.0; python3 reduce_transfer.py   -> data/transfer.json
"""
import json
import os

import numpy as np

RES = "/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute/results/regimes"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "transfer.json")
RUNS = ["9km", "31km", "100km", "eerie_ctl", "eerie_hist"]
J = lambda f: json.load(open(f"{RES}/{f}"))  # noqa: E731

ts, st, so, lu, hh = (J("transfer_stability.json"), J("stability_cmip6.json"), J("stability_cmip6_split_ours.json"),
                      J("lumip_landuse.json"), J("hubheight_summary.json"))
out = dict(sources=[f"{RES}/{f}" for f in ("transfer_stability.json", "stability_cmip6.json",
                                           "stability_cmip6_split_ours.json", "lumip_landuse.json",
                                           "hubheight_summary.json")])

# (a) TCO95 split
a = {}
for s in ("100km", "hist_fut"):
    b = ts[s]["B2"]
    g, gi = b["G_q5"], b["G_x_inv_q5x5"]
    a[s] = dict(periods=[ts[s]["ctl"], ts[s]["fut"]], n_winters=ts[s]["n_winters"],
                total=gi["total"]["eu_mean"], total_ci=gi["total"]["ci90"],
                weaker_G=g["between"]["eu_mean"], weaker_G_ci=g["between"]["ci90"],
                stability=gi["between"]["eu_mean"] - g["between"]["eu_mean"],
                residual=gi["within"]["eu_mean"], residual_ci=gi["within"]["ci90"],
                within_G=g["within"]["eu_mean"], within_G_ci=g["within"]["ci90"],
                blh_between=b["G_x_blh_q5x5"]["between"]["eu_mean"], blh_within=b["G_x_blh_q5x5"]["within"]["eu_mean"])
    assert np.isclose(a[s]["weaker_G"] + a[s]["stability"] + a[s]["residual"], a[s]["total"], atol=0.02)
out["a"] = a

# (b) CMIP6 at fixed G against crop change; ours at zero; LUMIP
cm = {m: dict(within_G=v["eu8"]["within_G"], d_crop=v["eu8"].get("d_cropFrac"))
      for m, v in st["models"].items() if not v["wind_only"]}
assert len(cm) == 20
fit = st["correlations"]["eu8"]["within_G~d_cropFrac"]["cmip20"]
att = lu["attribution"]["eu8"]
sub_mean = att["cropFrac"]["within_G_subset_mean"]              # mean term of the 10 models with crop output
crop_mean = att["cropFrac"]["d_lc_mean"]
lu_head = lu["fits"]["eu8"]["cropFrac+treeFrac|late"]
lu_parts = {k: v["lu_part_mean"] for k, v in lu["fits"]["eu8"].items()}
assert np.isclose(lu_head["cmip6_within_G_subset_mean"], sub_mean)
out["b"] = dict(
    cmip6=cm, fit=dict(slope=fit["slope"], intercept=fit["intercept"], r=fit["pearson"], n=fit["n"]),
    cmip6_median_20=float(np.median([v["within_G"] for v in cm.values()])),
    subset_mean=sub_mean, subset_crop_mean=crop_mean,
    lumip_part=lu_head["lu_part_mean"], lumip_part_p05_p95=lu_head["lu_part_mean_p05_p95_boot"],
    lumip_part_variants=lu_parts,
    zero_lc=sub_mean - lu_head["lu_part_mean"],
    zero_lc_range=[sub_mean - min(lu_parts.values()), sub_mean - max(lu_parts.values())],
    ours={r: so["runs"][r]["spd10|bilin_global|eu8"]["within_G"] for r in RUNS},
    ours_ci={r: so["runs"][r]["spd10|bilin_global|eu8"]["within_ci90"] for r in RUNS},
)

# (c) hub height
keys = ["d_sfc", "d_V1000", "d_s10/G", "d_V1000/G"]
c = dict(cmip6={}, ecearth3={})
for m, v in hh["models"].items():
    f = v["field"]["eu8"]
    rec = {k: f.get(k) for k in keys}
    if v["wind_only"]:
        c["ecearth3"] = rec
    else:
        c["cmip6"][m] = rec
for k in keys:                                                   # reproduce the stored ensemble medians
    x = [r[k] for r in c["cmip6"].values() if r[k] is not None]
    assert np.isclose(np.median(x), hh["ensemble"]["eu8"]["field"][k]["median"]), k
t = hh["tco95"]["100km"]
c["tco95"] = {"d_sfc": t["ds10"], "d_V100": None, "d_s10/G": t["B4"]["s10/G"]["change_pct"],
              "d_V100/G": t["B4"]["s100n/G"]["change_pct"]}
# native 100 m speed change from transfer_checks.json (same TCO95 comparison)
tc = J("transfer_checks.json")
c["tco95"]["d_V100"] = tc["ours"]["100km"]["spd100_native|box"]["eu"]["mean_s_change_pct"]
out["c"] = c
json.dump(out, open(OUT, "w"), indent=1)
print(f"wrote {OUT}")
