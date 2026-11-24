"""
fig:validation -- Germany worked example: the reconstruction applied to ERA5 input against ERA5's native fields
and SMARD generation, and the event definition on winter 2024/25.

Data: data/germany_validation_3h.npz from reduce_validation.py (see its header for the analysis-repository files).
  reconstruction  wind: log law 10 -> 100 m (land z0 = ERA5 fsr, sea z0 = Charnock), ERA5 quantile mapping onto
                  ERA5 native 100 m speed, applied out of sample (2-fold cross-validation by winter);
                  solar: v5 (clouds, tsr -> 3-hourly ssrd) with the exact monthly rescale to ERA5's monthly ssrd.
                  Fixed 100 m hub height, generic cubic power curves (onshore 3/12/25, offshore 3/13/25 m s-1).
  ERA5            native 100 m wind and ssrd through the same power curves.
  SMARD           realised generation over installed capacity (Jan-1 anchors interpolated in time), 3-hourly.
Combined CF = 0.44 solar + 0.50 onshore + 0.06 offshore (Germany 2018, Mockert et al. 2023).
Events (Mockert et al. 2023, Sect. 2.4): 48 h trailing mean (16 steps) of the combined CF below the threshold;
every step contributing to a below-threshold mean is flagged (window expansion); contiguous flagged steps form one
event. Per Sep-Mar winter (labelled by the year of its January), never bridging winters.

Panels: (a) 48 h mean combined CF through winter 2024/25 with the events of each source as bars beneath;
(b) the event definition, 25 Oct - 15 Nov 2024, reconstruction only; (c) events per winter against the threshold,
winters 2016-2026, including the uncalibrated log law; (d) events per winter at 0.06, winter by winter.

Environment: module load python3/2025.01-gcc-13.3.0
Usage:       python3 plot_validation.py    -> graphics/validation.png
"""
import os
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import figstyle as fs   # noqa: E402
import dfroles as dr    # noqa: E402

W = dict(solar=0.44, on=0.50, off=0.06)
WIN = 16
THR0 = 0.06
THRS = np.round(np.arange(0.04, 0.1001, 0.005), 3)
EXAMPLE = 2025                                         # Sep 2024 - Mar 2025
ZOOM = (np.datetime64("2024-10-25"), np.datetime64("2024-11-16T03"))

RECON = fs.MODEL                                       # the reconstruction (same role in fig:perfectmodel)
STY = {  # label, colour, linestyle
    "qm": ("reconstruction", RECON, "-"),
    "ll": ("log law, uncalibrated", RECON, ":"),
    "era5": ("ERA5", dr.OBS, "-"),
    "smard": ("SMARD", dr.OBS, (0, (3, 1.5))),
}


def trailing_mean(x, win):
    """As dunkelflaute/scripts/analysis/robustness_mockert_events.py."""
    m = np.full(len(x), np.nan)
    if len(x) >= win:
        c = np.cumsum(np.insert(x, 0, 0.0))
        m[win - 1:] = (c[win:] - c[:-win]) / win
    return m


def mockert_events(roll, win, thr):
    """Window expansion (Mockert Sect. 2.4), as in robustness_mockert_events.py: returns flags and (start, end)."""
    n = len(roll)
    flagged = np.zeros(n, bool)
    for i in np.where(np.nan_to_num(roll, nan=np.inf) < thr)[0]:
        flagged[max(0, i - win + 1):i + 1] = True
    edges = np.diff(np.concatenate([[0], flagged.astype(int), [0]]))
    return flagged, list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def main():
    d = np.load(os.path.join(HERE, "data", "germany_validation_3h.npz"))
    t, winter = d["time"], d["winter"]
    winters = np.unique(winter)
    comb = {"qm": W["solar"] * d["solar_v5"] + W["on"] * d["on_qm"] + W["off"] * d["off_qm"],
            "ll": W["solar"] * d["solar_v5"] + W["on"] * d["on_ll"] + W["off"] * d["off_ll"],
            "era5": W["solar"] * d["solar_era5"] + W["on"] * d["on_era5"] + W["off"] * d["off_era5"],
            "smard": W["solar"] * d["solar_smard"] + W["on"] * d["on_smard"] + W["off"] * d["off_smard"]}
    comb = {k: v.astype(float) for k, v in comb.items()}
    for v in comb.values():
        assert np.isfinite(v).all()

    # events per winter for every source and threshold
    n_ev = {k: np.array([[len(mockert_events(trailing_mean(c[winter == w], WIN), WIN, thr)[1]) for thr in THRS]
                         for w in winters]) for k, c in comb.items()}
    j0 = int(np.argmin(np.abs(THRS - THR0)))
    ref = {"qm": 6.18, "ll": 5.64, "era5": 6.82, "smard": 5.82}      # summary.json and qm_evaluation.json
    for k in comb:
        assert abs(n_ev[k][:, j0].mean() - ref[k]) < 0.01, (k, n_ev[k][:, j0].mean())

    # ---- key numbers ----------------------------------------------------------------------------------------
    print("Winters", winters[0], "-", winters[-1], f"({len(winters)})")
    for k in comb:
        print(f"{k:6s} mean combined CF {comb[k].mean():.3f}; events/winter at 0.06 {n_ev[k][:, j0].mean():.2f}; "
              f"per winter {n_ev[k][:, j0].tolist()}")
    for k in ("qm", "ll", "smard"):
        print(f"  per-winter r at 0.06, {k} vs ERA5 {np.corrcoef(n_ev[k][:, j0], n_ev['era5'][:, j0])[0, 1]:.2f}, "
              f"vs SMARD {np.corrcoef(n_ev[k][:, j0], n_ev['smard'][:, j0])[0, 1]:.2f}")
    roll = {k: np.concatenate([trailing_mean(c[winter == w], WIN) for w in winters]) for k, c in comb.items()}
    ok = np.isfinite(roll["era5"])
    for k in ("qm", "ll", "smard"):
        print(f"  r of 3-hourly combined CF vs ERA5 {k}: {np.corrcoef(comb[k], comb['era5'])[0, 1]:.3f}; "
              f"48 h means vs ERA5 {np.corrcoef(roll[k][ok], roll['era5'][ok])[0, 1]:.3f}, "
              f"vs SMARD {np.corrcoef(roll[k][ok], roll['smard'][ok])[0, 1]:.3f}")
    for comp, keys in (("solar", ("solar_v5", "solar_era5", "solar_smard")), ("onshore", ("on_qm", "on_era5", "on_smard")),
                       ("offshore", ("off_qm", "off_era5", "off_smard"))):
        a, b, s = (d[x].astype(float) for x in keys)
        m = winter >= 2018 if comp == "offshore" else np.ones(len(t), bool)    # 2015-17: offshore capacity steps
        print(f"  {comp:8s} mean CF recon {a[m].mean():.3f} ERA5 {b[m].mean():.3f} SMARD {s[m].mean():.3f}; "
              f"r recon-ERA5 {np.corrcoef(a[m], b[m])[0, 1]:.3f}, recon-SMARD {np.corrcoef(a[m], s[m])[0, 1]:.3f}, "
              f"ERA5-SMARD {np.corrcoef(b[m], s[m])[0, 1]:.3f}")
    for thr in (0.04, 0.05, 0.08, 0.10):
        j = int(np.argmin(np.abs(THRS - thr)))
        print(f"  events/winter at {thr:.2f}: " + ", ".join(f"{k} {n_ev[k][:, j].mean():.2f}" for k in comb))

    # ---- figure -----------------------------------------------------------------------------------------------
    fig = plt.figure(figsize=fs.size("full", 10.0))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 0.24, 1.15], width_ratios=[1.45, 1, 1])
    ax_a = fig.add_subplot(gs[0, :])
    ax_ev = fig.add_subplot(gs[1, :], sharex=ax_a)
    ax_b = fig.add_subplot(gs[2, 0])
    ax_c = fig.add_subplot(gs[2, 1])
    ax_d = fig.add_subplot(gs[2, 2])

    # (a) winter 2024/25, 48 h means
    m = winter == EXAMPLE
    tt = t[m]
    tp = tt.astype("datetime64[m]").astype("O")
    events = {}
    for k in ("smard", "era5", "qm"):
        r = trailing_mean(comb[k][m], WIN)
        lab, col, ls = STY[k]
        ax_a.plot(tp, r, color=col, ls=ls, lw=1.0 if k == "qm" else 0.7, label=lab, zorder=3 if k == "qm" else 2)
        events[k] = mockert_events(r, WIN, THR0)[1]
    ax_a.axhline(THR0, color="0.3", lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    ax_a.text(tp[-1], THR0 - 0.008, "threshold 0.06", fontsize=6, ha="right", va="top", color="0.3")
    ax_a.set_ylim(0, 0.5)
    ax_a.set_ylabel("48 h mean combined CF")
    ax_a.set_xlim(tp[0], tp[-1])
    ax_a.tick_params(labelbottom=False)
    h, l = ax_a.get_legend_handles_labels()
    ax_a.legend(h[::-1], l[::-1], loc="upper left", ncol=3, handlelength=2.2, borderaxespad=0.3)
    fs.panel_label(ax_a, "a")
    ax_a.set_title("Germany, winter 2024/25", fontsize=7, loc="center", pad=3)

    # event bars beneath (a)
    rows = [("qm", "reconstruction"), ("era5", "ERA5"), ("smard", "SMARD")]
    for i, (k, lab) in enumerate(rows):
        y = len(rows) - 1 - i
        for s, e in events[k]:
            ax_ev.add_patch(plt.Rectangle((mdates.date2num(tp[s]), y - 0.32),
                                          mdates.date2num(tp[e - 1]) - mdates.date2num(tp[s]) + 0.125, 0.64,
                                          color=STY[k][1], lw=0))
    ax_ev.set_ylim(-0.6, len(rows) - 0.4)
    ax_ev.set_yticks(range(len(rows)))
    ax_ev.set_yticklabels([lab for _, lab in rows[::-1]], fontsize=6)
    ax_ev.tick_params(axis="y", length=0)
    ax_ev.spines["left"].set_visible(False)
    ax_ev.xaxis.set_major_locator(mdates.MonthLocator())
    ax_ev.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax_ev.set_xlim(tp[0], tp[-1])
    for k in events:
        print(f"winter {EXAMPLE} {k}: {len(events[k])} events, flagged days "
              f"{sum(e - s for s, e in events[k]) / 8:.1f}: "
              + ", ".join(f"{str(tt[s])[5:10]}-{str(tt[e - 1])[5:10]}" for s, e in events[k]))

    # (b) event definition, reconstruction
    z = m & (t >= ZOOM[0]) & (t < ZOOM[1])
    r_full = trailing_mean(comb["qm"][m], WIN)
    flags, _ = mockert_events(r_full, WIN, THR0)
    zi = np.where(z[m])[0]
    tz = tt[zi].astype("datetime64[m]").astype("O")
    rz, cz, fz = r_full[zi], comb["qm"][m][zi], flags[zi]
    edges = np.diff(np.concatenate([[0], fz.astype(int), [0]]))
    spans = list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))
    for s, e in spans:
        ax_b.axvspan(tz[s], tz[min(e, len(tz) - 1)], color=RECON, alpha=0.13, lw=0, zorder=0)
    ax_b.plot(tz, cz, color=RECON, lw=0.5, alpha=0.6, label="3-hourly")
    ax_b.plot(tz, rz, color=RECON, lw=1.0, label="48 h mean")
    below = rz < THR0
    ax_b.plot(np.array(tz)[below], rz[below], ls="none", marker="o", ms=1.6, color="black", mew=0,
              label="mean < 0.06")
    ax_b.axhline(THR0, color="0.3", lw=0.6, ls=(0, (1, 1.5)))
    # 48 h bracket: from the first below-threshold mean back to the event start
    s0 = spans[0][0]
    i_first = s0 + WIN - 1
    yb = 0.215
    ax_b.annotate("", xy=(tz[s0], yb), xytext=(tz[i_first], yb),
                  arrowprops=dict(arrowstyle="<->", lw=0.6, color="black", shrinkA=0, shrinkB=0))
    ax_b.text(tz[s0 + WIN // 2], yb + 0.007, "48 h", fontsize=6, ha="center", va="bottom")
    ax_b.plot([tz[i_first]] * 2, [rz[i_first], yb], color="black", lw=0.4, ls=(0, (1, 1)))
    ax_b.set_ylim(0, 0.3)
    ax_b.set_xlim(tz[0], tz[-1])
    ax_b.set_ylabel("combined CF")
    ax_b.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 8, 15, 25]))
    ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax_b.legend(loc="upper right", handlelength=1.6, borderaxespad=0.3)
    fs.panel_label(ax_b, "b")
    print("zoom events:", [(str(tt[zi][s])[:13], str(tt[zi][min(e, len(zi) - 1)])[:13]) for s, e in spans])

    # (c) events per winter against the threshold
    for k in ("smard", "era5", "ll", "qm"):
        lab, col, ls = STY[k]
        ax_c.plot(THRS, n_ev[k].mean(0), color=col, ls=ls, lw=1.0 if k == "qm" else 0.7, label=lab,
                  zorder=3 if k == "qm" else 2)
    ax_c.set_xlim(THRS[0], THRS[-1])
    ax_c.set_ylim(0, 20)
    ax_c.set_xlabel("threshold (combined CF)")
    ax_c.set_ylabel("events per winter")
    # the other lines share the key of (a); only the uncalibrated log law needs its own
    h, l = ax_c.get_legend_handles_labels()
    ax_c.legend([h[l.index(STY["ll"][0])]], ["log law, no calibration"], loc="lower right", handlelength=2.0,
                borderaxespad=0.3)
    fs.panel_label(ax_c, "c")

    # (d) per winter at 0.06
    for k in ("smard", "era5", "qm"):
        lab, col, ls = STY[k]
        ax_d.plot(winters, n_ev[k][:, j0], color=col, ls=ls, lw=1.0 if k == "qm" else 0.7,
                  marker="o" if k != "smard" else None, ms=2.2, mfc=col, mew=0, label=lab,
                  zorder=3 if k == "qm" else 2)
    ax_d.set_ylim(0, 12)
    ax_d.set_xlim(winters[0] - 0.4, winters[-1] + 0.4)
    ax_d.set_xticks(winters[::2])
    ax_d.set_xlabel("winter")
    ax_d.set_ylabel("events per winter at 0.06")
    r_e = np.corrcoef(n_ev["qm"][:, j0], n_ev["era5"][:, j0])[0, 1]
    r_s = np.corrcoef(n_ev["qm"][:, j0], n_ev["smard"][:, j0])[0, 1]
    ax_d.text(0.97, 0.97, f"r = {r_e:.2f} with ERA5\nr = {r_s:.2f} with SMARD", transform=ax_d.transAxes,
              fontsize=6, ha="right", va="top", color=RECON)
    fs.panel_label(ax_d, "d")

    fs.save(fig, "validation")


if __name__ == "__main__":
    main()
