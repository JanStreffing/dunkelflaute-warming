"""
Reduce the Germany ERA5/SMARD validation series for fig:validation to one small npz.

Sources (analysis repository /work/ab0246/a270092/software/dark-doldrums-project, read-only):
  dunkelflaute/data/germany_era5/combined_cf_2015_2026_sepmar_mockertweights.npz
      3-hourly Germany CF, Sep-Mar winters 2016-2026 (built by
      dunkelflaute/scripts/era5/compute_germany_dunkelflaute_2015_2026_mockert.py):
      solar v5 reconstruction and ERA5 native ssrd, log-law and ERA5 native 100 m wind (onshore, EEZ),
      SMARD generation over interpolated installed capacity.
  wind/data/results/calibration/germany_era5_wind_samples_recent.npz
      per-cell ERA5 samples (log-law and native 100 m speed); the calibrated wind series is rebuilt here with
      the same 2-fold cross-validation by winter as wind/scripts/methods/calibration/calibrate_quantile_mapping.py
      (each half mapped with the table fitted on the other half), using that script's own fit/apply/germany_cf.

Checks printed: the rebuilt CV series reproduces qm_evaluation.json (onshore CF 0.2067, events 6.18 per winter
with v5 solar), and the log-law and native wind CFs from the samples equal those in the combined file.

Environment: module load python3/2025.01-gcc-13.3.0
Usage:       python3 reduce_validation.py     -> data/germany_validation_3h.npz
"""
import os
import sys

import numpy as np

ROOT = "/work/ab0246/a270092/software/dark-doldrums-project"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ROOT}/wind/scripts/methods/calibration")
sys.path.insert(0, f"{ROOT}/dunkelflaute/scripts/analysis")
import calibrate_quantile_mapping as qm                                    # noqa: E402  (chdirs to ROOT)
from robustness_mockert_events import mockert_events, trailing_mean        # noqa: E402

COMBINED = f"{ROOT}/dunkelflaute/data/germany_era5/combined_cf_2015_2026_sepmar_mockertweights.npz"
OUT = os.path.join(HERE, "data", "germany_validation_3h.npz")


def main():
    val = np.load(COMBINED, allow_pickle=True)
    vt = val["time"].astype("datetime64[s]")

    rec = qm.load("recent")
    win = qm.winter_of(rec["time"])
    keep = np.isin(rec["time"], vt)
    tk = ("time", "v10", "v100_ll", "v100_real", "fsr")
    rec = {k: (v[keep] if k in tk else v) for k, v in rec.items()}
    win = win[keep]
    assert np.array_equal(rec["time"], vt)
    assert np.array_equal(win, val["winter"])

    winters = np.unique(win)
    v_cal = np.empty_like(rec["v100_ll"])
    for test in (winters[::2], winters[1::2]):
        tm = np.isin(win, test)
        qx, qy = qm.fit(rec, ~tm)
        part = {k: (v[tm] if k in tk else v) for k, v in rec.items()}
        v_cal[tm] = qm.apply(part, qx, qy)
    on_qm, off_qm = qm.germany_cf(rec, v_cal)
    on_ll, off_ll = qm.germany_cf(rec, rec["v100_ll"])
    on_re, off_re = qm.germany_cf(rec, rec["v100_real"])

    # consistency with the combined file and with qm_evaluation.json
    for a, b, name in ((on_ll, val["cf_on_recon"], "onshore log law"), (off_ll, val["cf_off_recon"], "offshore log law"),
                       (on_re, val["cf_on_real"], "onshore native"), (off_re, val["cf_off_real"], "offshore native")):
        print(f"samples vs combined file, {name}: max |diff| = {np.max(np.abs(a - b)):.2e}")
    print(f"onshore CF calibrated (CV) {on_qm.mean():.4f}  log law {on_ll.mean():.4f}  native {on_re.mean():.4f}")
    comb = 0.44 * val["cf_solar_recon"] + 0.50 * on_qm + 0.06 * off_qm
    n = [len(mockert_events(trailing_mean(comb[win == w], 16), 16, 0.06)[1]) for w in winters]
    print(f"events per winter, calibrated wind + v5 solar, 48 h < 0.06: {np.mean(n):.2f} (qm_evaluation.json: 6.18)")

    f4 = lambda x: np.asarray(x, np.float32)   # noqa: E731
    np.savez_compressed(
        OUT, time=vt, winter=win,
        solar_v5=f4(val["cf_solar_recon"]), solar_era5=f4(val["cf_solar_real"]), solar_smard=f4(val["cf_solar_smard"]),
        on_ll=f4(on_ll), on_qm=f4(on_qm), on_era5=f4(on_re), on_smard=f4(val["cf_onshore_smard"]),
        off_ll=f4(off_ll), off_qm=f4(off_qm), off_era5=f4(off_re), off_smard=f4(val["cf_offshore_smard"]))
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 2**20:.2f} MB)")


if __name__ == "__main__":
    main()
