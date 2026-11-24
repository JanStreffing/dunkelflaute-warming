"""
fig:perfectmodel (appendix) -- perfect-model test of the reconstruction in AWI-CM3 TCO95 (~100 km): Germany (a-c), 24 regions (d).

TCO95 writes what the 9 km slices lack (native 100 m wind, 3-hourly ssrd). The 9 km recipes are applied to the
model's own 10 m wind and clouds and scored against its own native fields:
  native          100u/100v and ssrd, generic power curves at a fixed 100 m hub height
  reconstruction  log law 10 -> 100 m (land z0 = ERA5 fsr climatology, sea z0 = Charnock) plus the ERA5 quantile
                  mapping; v5 solar from the model's tsr and cloud layers, rescaled exactly to its monthly ssrd
  log law         the same without the quantile mapping
Control = ctl1950g (constant 1950 forcing) winters 1953-2099 (147); future = hi1950g (SSP5-8.5) winters 2081-2099 (19).
Events as in the paper (Mockert et al. 2023): 48 h trailing mean of 0.44 solar + 0.50 onshore + 0.06 offshore CF
below the threshold, window expansion, per Sep-Mar winter.

Data: data/perfectmodel_winters.npz from reduce_perfectmodel.py (see its header for the analysis-repository source).
Uncertainty: 5-95 % range of the native future/control ratio from 10,000 resamples of whole winters (control and
future resampled independently); the same resamples, paired across sources, give the range of
(reconstructed ratio / native ratio).

Panels: (a) events per winter against the threshold, native and reconstruction, control and future;
(b) future/control event ratio; (c) winter-mean CF of the reconstruction over native, per component;
(d) the same test over the 24 regions of the paper for the wind recipe used everywhere outside Germany
    (uncalibrated log law; solar native in both), on the paper's 6-hourly footing with the threshold matched
    to 5 control events per winter, from data/perfectmodel_regions.csv (reduce_perfectmodel_regions.py).
    Combined shown for the regions that reach the base rate (region_events_summary.json "valid_regions"; 24 since 2026-11-10).

Environment: module load python3/2025.01-gcc-13.3.0
Usage:       python3 plot_perfectmodel.py    -> graphics/perfectmodel.png
"""
import csv
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import figstyle as fs   # noqa: E402
import dfroles as dr    # noqa: E402

NATIVE = dr.RUN["100km"]
RECON = fs.MODEL           # the reconstruction, as in fig:validation
FUT = (2081, 2099)
N_BOOT = 10000
# read, not hard-coded: since the threshold-grid fix of 2026-11-10 all 24 regions are valid for comb
COMB_VALID = json.load(open("/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute/results/regions/"
                            "region_events_summary.json"))["valid_regions"]["comb"]


def main():
    d = np.load(os.path.join(HERE, "data", "perfectmodel_winters.npz"))
    thr = d["thresholds"]
    fut = (d["winters_hi"] >= FUT[0]) & (d["winters_hi"] <= FUT[1])
    ev = {(p, s): (d[f"events_ctl_{s}"] if p == "ctl" else d[f"events_hi_{s}"][fut]).astype(float)
          for p in ("ctl", "fut") for s in ("native", "recon_qm", "recon_ll")}
    mean = {k: v.mean(0) for k, v in ev.items()}
    ratio = {s: mean["fut", s] / mean["ctl", s] for s in ("native", "recon_qm", "recon_ll")}

    rng = np.random.default_rng(0)
    ic = rng.integers(0, ev["ctl", "native"].shape[0], (N_BOOT, ev["ctl", "native"].shape[0]))
    ih = rng.integers(0, ev["fut", "native"].shape[0], (N_BOOT, ev["fut", "native"].shape[0]))
    boot = {s: ev["fut", s][ih].mean(1) / ev["ctl", s][ic].mean(1) for s in ratio}
    lo, hi = np.percentile(boot["native"], [5, 95], axis=0)

    # ---- key numbers ----------------------------------------------------------------------------------------
    j6 = int(np.argmin(np.abs(thr - 0.06)))
    print(f"control {ev['ctl', 'native'].shape[0]} winters, future {ev['fut', 'native'].shape[0]} winters {FUT}")
    for s in ratio:
        print(f"{s:9s} events/winter at 0.06: control {mean['ctl', s][j6]:.2f}, future {mean['fut', s][j6]:.2f}, "
              f"ratio {ratio[s][j6]:.3f}; ratio over thresholds 0.04-0.10 {ratio[s].min():.2f}-{ratio[s].max():.2f}")
    print(f"native ratio 5-95 % at 0.06: {lo[j6]:.2f}-{hi[j6]:.2f}")
    for s in ("recon_qm", "recon_ll"):
        q = boot[s] / boot["native"]
        p = np.percentile(q, [5, 50, 95], axis=0)
        rr = ratio[s] / ratio["native"]
        print(f"{s}: reconstructed/native ratio at 0.06 {rr[j6]:.3f} (5-95 % {p[0, j6]:.2f}-{p[2, j6]:.2f}); "
              f"over thresholds {rr.min():.2f}-{rr.max():.2f}; undercount control at 0.06 "
              f"{100 * (mean['ctl', s][j6] / mean['ctl', 'native'][j6] - 1):+.0f} %")
        r_c = np.corrcoef(ev["ctl", s][:, j6], ev["ctl", "native"][:, j6])[0, 1]
        r_f = np.corrcoef(ev["fut", s][:, j6], ev["fut", "native"][:, j6])[0, 1]
        print(f"   per-winter r at 0.06: control {r_c:.2f}, future {r_f:.2f}")

    comps = [("onshore, log law", "on", "ll"), ("onshore, calibrated", "on", "qm"),
             ("offshore, log law", "off", "ll"), ("offshore, calibrated", "off", "qm"),
             ("solar, not rescaled", "solar", "v5pre"), ("solar, rescaled", "solar", "v5")]
    bias = {}
    for lab, c, v in comps:
        bc = d[f"cf_ctl_{c}_{v}"].mean() / d[f"cf_ctl_{c}_native"].mean()
        bf = d[f"cf_hi_{c}_{v}"][fut].mean() / d[f"cf_hi_{c}_native"][fut].mean()
        bias[lab] = (bc, bf)
        print(f"CF reconstructed/native {lab:22s} control {bc:.3f} future {bf:.3f}")

    # ---- figure -----------------------------------------------------------------------------------------------
    fig, axs = plt.subplots(2, 2, figsize=fs.size("mid", 10.5))
    axs = axs.ravel()

    # (a) events per winter
    ax = axs[0]
    for s, col, lw in (("native", NATIVE, 1.0), ("recon_qm", RECON, 1.0)):
        ax.plot(thr, mean["ctl", s], color=col, lw=lw, ls="-")
        ax.plot(thr, mean["fut", s], color=col, lw=lw, ls=(0, (3, 1.5)))
    ax.set_xlim(thr[0], thr[-1])
    ax.set_ylim(0, 18)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xlabel("threshold (combined CF)")
    ax.set_ylabel("events per winter")
    keys = [Line2D([], [], color=NATIVE, lw=1.0), Line2D([], [], color=RECON, lw=1.0),
            Line2D([], [], color="0.3", lw=0.8), Line2D([], [], color="0.3", lw=0.8, ls=(0, (3, 1.5)))]
    ax.legend(keys, ["native", "reconstruction", "control", "future"], loc="lower right", handlelength=2.0,
              borderaxespad=0.3)
    fs.panel_label(ax, "a")

    # (b) future/control ratio
    ax = axs[1]
    ax.fill_between(thr, lo, hi, color=NATIVE, alpha=0.18, lw=0)
    ax.axhline(1, color="black", lw=0.5)
    ax.plot(thr, ratio["native"], color=NATIVE, lw=1.0, label="native")
    ax.plot(thr, ratio["recon_qm"], color=RECON, lw=1.0, label="reconstruction")
    ax.plot(thr, ratio["recon_ll"], color=RECON, lw=0.8, ls=":", label="log law, no calibration")
    ax.set_xlim(thr[0], thr[-1])
    ax.set_ylim(0.75, 1.45)
    ax.set_xlabel("threshold (combined CF)")
    ax.set_ylabel("events future / control")
    ax.legend(loc="upper right", handlelength=2.0, borderaxespad=0.3)
    fs.panel_label(ax, "b")

    # (c) mean CF bias, control and future
    ax = axs[2]
    y = np.arange(len(comps))[::-1].astype(float)
    bc = np.array([bias[c[0]][0] for c in comps])
    bf = np.array([bias[c[0]][1] for c in comps])
    ax.axvline(1, color="black", lw=0.5)
    ax.plot(bc, y + 0.12, ls="none", marker="o", ms=3.2, mfc="white", mec=RECON, mew=0.8, label="control")
    ax.plot(bf, y - 0.12, ls="none", marker="o", ms=3.2, mfc=RECON, mec=RECON, mew=0.8, label="future")
    ax.set_yticks(y)
    ax.set_yticklabels([c[0] for c in comps])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(comps) - 0.4)
    ax.set_xlim(0.85, 1.3)
    ax.set_xlabel("mean CF, reconstructed / native")
    ax.legend(loc="lower right", handlelength=1.0, borderaxespad=0.3)
    fs.panel_label(ax, "c")

    # (d) 24 regions, log law against native wind
    with open(os.path.join(HERE, "data", "perfectmodel_regions.csv")) as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    ax = axs[3]
    lim = (0.8, 2.0)
    ax.plot(lim, lim, color="black", lw=0.5)
    for kind, mk, mfc, lab in (("wind", "^", "white", "wind"), ("comb", "o", RECON, "combined")):
        sel = [r for r in rows if r["metric"] == kind and (kind == "wind" or r["region"] in COMB_VALID)]
        xn = np.array([float(r["ratio_native"]) for r in sel])
        yl = np.array([float(r["ratio_loglaw"]) for r in sel])
        ax.plot(xn, yl, ls="none", marker=mk, ms=3.0, mfc=mfc, mec=RECON, mew=0.7, label=f"{lab} ({len(sel)})")
        gx, gy = np.exp(np.log(xn).mean()), np.exp(np.log(yl).mean())
        ax.plot(gx, gy, ls="none", marker=mk, ms=6.0, mfc=mfc, mec="black", mew=0.9)
        print(f"regions {kind} ({len(sel)}): mean ratio native {gx:.3f}, log law {gy:.3f}; "
              f"r of ln ratios {np.corrcoef(np.log(xn), np.log(yl))[0, 1]:.2f}, "
              f"rms difference of ln ratios {np.sqrt(np.mean((np.log(yl) - np.log(xn)) ** 2)):.3f}; "
              f"native {xn.min():.2f}-{xn.max():.2f}, log law {yl.min():.2f}-{yl.max():.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [0.8, 1.0, 1.25, 1.6, 2.0]
    for f in (ax.set_xticks, ax.set_yticks):
        f(ticks)
    labels = ["0.8", "1.0", "1.25", "1.6", "2.0"]
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.minorticks_off()
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("events future / control, native")
    ax.set_ylabel("events future / control, log law")
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], ls="none", marker="o", ms=6.0, mfc="white", mec="black", mew=0.9))
    l.append("mean")
    ax.legend(h, l, loc="lower right", handlelength=1.0, handletextpad=0.5, borderaxespad=0.3)
    fs.panel_label(ax, "d")

    fs.save(fig, "perfectmodel")


if __name__ == "__main__":
    main()
