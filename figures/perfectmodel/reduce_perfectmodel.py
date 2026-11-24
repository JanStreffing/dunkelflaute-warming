"""
Reduce the TCO95 perfect-model series for fig:perfectmodel to per-winter numbers.

Source (analysis repository /work/ab0246/a270092/software/dark-doldrums-project, read-only):
  dunkelflaute/data/tco95/{ctl1950g,hi1950g}_germany_3h.npz
      3-hourly Germany CF (55 land, 10 EEZ cells) from dunkelflaute/scripts/tco95/perfect_model_series.py
      (job dunkelflaute/jobs/perfect_model_tco95.sbatch): native 100 m wind and ssrd, and the 9 km recipes on the
      model's own 10 m wind and clouds (log law with ERA5 z0 and Charnock; the same plus the ERA5 quantile mapping;
      v5 solar with the exact monthly rescale to the model's own monthly ssrd).
Events exactly as dunkelflaute/scripts/tco95/perfect_model_events.py (Mockert et al. 2023: 48 h trailing mean of
the combined CF with weights 0.44/0.50/0.06, window expansion, per Sep-Mar winter, winters with >= 1600 steps),
using its shared functions, but on a finer threshold grid.

Output data/perfectmodel_winters.npz:
  thresholds (13: 0.04-0.10 by 0.005); for run in (ctl, hi): winters_<run>, and per source
  (native, recon_qm, recon_ll) events_<run>_<source> (winters x thresholds) and the winter-mean CF per
  component cf_<run>_<comp>_<variant> (comp on/off/solar; variant native/qm/ll/v5/v5pre).
Checks printed: counts at 0.04-0.10 equal results/tco95/perfect_model_summary.json.

Environment: module load python3/2025.01-gcc-13.3.0
Usage:       python3 reduce_perfectmodel.py
"""
import json
import os
import sys

import numpy as np

ROOT = "/work/ab0246/a270092/software/dark-doldrums-project"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ROOT}/dunkelflaute/scripts/analysis")
from robustness_mockert_events import W_MOCKERT, mockert_events, trailing_mean   # noqa: E402

DATA = f"{ROOT}/dunkelflaute/data/tco95"
SUMMARY = f"{ROOT}/dunkelflaute/results/tco95/perfect_model_summary.json"
OUT = os.path.join(HERE, "data", "perfectmodel_winters.npz")
THR = np.round(np.arange(0.04, 0.1001, 0.005), 3)
WIN = 16
SOURCES = {"native": ("solar_native", "on_native", "off_native"),
           "recon_qm": ("solar_v5", "on_qm", "off_qm"),
           "recon_ll": ("solar_v5", "on_ll", "off_ll")}
CF = {"on_native": "on_native", "on_qm": "on_qm", "on_ll": "on_ll",
      "off_native": "off_native", "off_qm": "off_qm", "off_ll": "off_ll",
      "solar_native": "solar_native", "solar_v5": "solar_v5", "solar_v5pre": "solar_v5_pre"}


def load(run):
    d = dict(np.load(f"{DATA}/{run}_germany_3h.npz"))
    t = d["time"].astype("datetime64[s]") - np.timedelta64(1, "s")       # stamp belongs to month of (t - 1 s)
    m = t.astype("datetime64[M]").astype(int) % 12 + 1
    y = t.astype("datetime64[Y]").astype(int) + 1970
    d["winter"] = np.where(m >= 9, y + 1, y)
    d["sepmar"] = np.isin(m, (9, 10, 11, 12, 1, 2, 3))
    return d


def main():
    out = dict(thresholds=THR)
    for tag, run in (("ctl", "ctl1950g"), ("hi", "hi1950g")):
        d = load(run)
        winters = [w for w in range(1953, 2100) if ((d["winter"] == w) & d["sepmar"]).sum() >= 1600]
        out[f"winters_{tag}"] = np.array(winters)
        for src, (s, on, off) in SOURCES.items():
            comb = W_MOCKERT["solar"] * d[s] + W_MOCKERT["on"] * d[on] + W_MOCKERT["off"] * d[off]
            ev = np.zeros((len(winters), len(THR)), np.int16)
            for i, w in enumerate(winters):
                roll = trailing_mean(comb[(d["winter"] == w) & d["sepmar"]], WIN)
                for j, thr in enumerate(THR):
                    ev[i, j] = len(mockert_events(roll, WIN, thr)[1])
            out[f"events_{tag}_{src}"] = ev
        for name, key in CF.items():
            out[f"cf_{tag}_{name}"] = np.array(
                [d[key][(d["winter"] == w) & d["sepmar"]].mean() for w in winters], np.float32)
        print(f"{run}: {len(winters)} winters {winters[0]}-{winters[-1]}")

    # check against the analysis summary (0.04 ... 0.10)
    summ = json.load(open(SUMMARY))["events"]
    for per, tag, w0, w1 in (("control_all", "ctl", 1953, 2099), ("future_2081_2099", "hi", 2081, 2099),
                             ("future_2083_2092", "hi", 2083, 2092)):
        sel = (out[f"winters_{tag}"] >= w0) & (out[f"winters_{tag}"] <= w1)
        for src in SOURCES:
            for key, ref in summ[per][src].items():
                j = int(np.argmin(np.abs(THR - float(key))))
                mine = out[f"events_{tag}_{src}"][sel, j].mean()
                assert abs(mine - ref) < 1e-9, (per, src, key, mine, ref)
    print("event counts at 0.04-0.10 match perfect_model_summary.json")
    np.savez_compressed(OUT, **out)
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 2**10:.0f} kB)")


if __name__ == "__main__":
    main()
