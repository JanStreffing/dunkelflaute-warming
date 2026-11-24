"""
Reduce the Southern-Hemisphere test of the geostrophic mechanism for fig:southern.

Source (analysis repository /work/ab0246/a270092/software/dark-doldrums-project):
  dunkelflaute/results/sh/sh_geostrophic_summary.json, written by dunkelflaute/scripts/regimes/sh_geostrophic.py
  from the April-September daily series of dunkelflaute/scripts/regions/sh_extract.py (jobs 28811049-28811057,
  2026-11-07); the NH points in it come from results/regimes/geostrophic_summary.json (G, methods notes 13b) and
  results/cmip6/daily_events_summary.json (wind-only events, methods notes 14).
Kept: the CF-space ("cf") points, i.e. wind-only low-wind events of the onshore capacity factor, per CMIP6 model
and region, NH (22 regions, Sep-Mar) and SH (7 regions, Apr-Sep); CMIP6 medians per region and per 5 deg SH grid
box; the fits; our runs' SH numbers.
Usage: python3 reduce_southern.py  ->  data/southern.json
"""
import json
import os

SRC = "/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute/results/sh/sh_geostrophic_summary.json"
HERE = os.path.dirname(os.path.abspath(__file__))

d = json.load(open(SRC))
t = d["cross_hemisphere"]["cf"]
out = dict(source=SRC, kind="cf",
           points=d["points"]["cf"],
           medians=t["region_medians"],
           fits={k: t[k] for k in ("nh", "sh", "sh_grid", "pooled", "region_medians_pooled", "grid_medians_sh",
                                    "per_model_r", "sh_from_nh_fit", "sh_where_G_up", "sh_where_G_down", "ours_sh")},
           boxes={k: v for k, v in d["boxes"].items()},
           named=d["named"], long_names=d["long_names"],
           ours={n: dict(dT=v["dT"], field_named=v["field_named"], field_grid=v["field_grid"],
                         boot_named_cf=v["boot_named_cf"]["field_pct_per_K_p05_p95"]) for n, v in d["ours"].items()},
           cmip6_field=d["cmip6_ensemble_field"])
json.dump(out, open(os.path.join(HERE, "data", "southern.json"), "w"), indent=1)
print("wrote data/southern.json:", len(out["points"]["nh"]), "NH and", len(out["points"]["sh"]), "SH model-region points,",
      len(out["medians"]["sh_grid"]), "grid boxes")
