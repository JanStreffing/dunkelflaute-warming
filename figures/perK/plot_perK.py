"""
fig:perK - the per-K view: field-mean event ratio (future / control, log axis, i.e. ln ratio) against the
global-mean warming dT between the compared periods, for wind, solar and the mix, and what sets the wind spread.

  (a) wind only, 24 Northern-Hemisphere land regions;
  (b) solar only (absolute solar capacity factor, the series that enters the mix), 23 regions for our runs and
      22 for CMIP6 (Scandinavia, and on days also European Russia, never give 5 separate low-solar events per
      winter: the December lows merge);
  (c) 0.44 solar + 0.56 wind, 18 regions for our runs (6-hourly footing) and 24 for CMIP6 (daily footing).
  Our runs: AWI-CM3 9, 31 and 100 km (SSP5-8.5 against the 1950 control; open markers: the 9 km winter
  spans 1953-1969 against 2083-2092 for 31 and 100 km) and IFS-FESOM 9 km (SSP2-4.5 2041-2070 against its
  1950 control; the historical baseline is in the Supplement only since 2026-11-09). CMIP6: 20 models, historical 1951-1980 against SSP5-8.5
  2071-2100; EC-Earth3 (wind only) shown separately. Bars: 5-95 % of a winter bootstrap that resamples the
  same winters in every region (5000 resamples). Lines: least-squares fits of ln ratio on dT through the
  origin, for CMIP6 and for the four main comparisons of our runs; grey wedge: the CMIP6 10-90 % range of
  per-K values (each model's ln ratio / dT).
  (d) wind per K against the change in winter-mean wind CF per K (formerly fig:meantail a): 20 CMIP6 models
      (daily footing) with their least-squares line (methods 14: r = -0.90), EC-Earth3 (outside the fit) and
      our runs (6-hourly footing; bars 5-95 % winter bootstrap).

Method: events after Mockert et al. (2023) (48 h running mean, threshold matched to 5 events per control
winter in every region and comparison); per K = 100 (exp(ln ratio / dT) - 1). Methods notes 10c, 10d, 14 and
the solar-only block (analysis repo solar_region_events.py, solar_daily_events.py).

Data (data/perK.csv, data/perK_meanwind.csv) is reduced from the analysis repository
(/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute) by `python3 plot_perK.py --reduce`:
  results/regions/region_per_K_summary.json        (our runs, wind and comb: dT, field_per_K, mean_vs_tail; region_per_K.py)
  results/regions/solar_region_events_summary.json (our runs, solar: field_per_K; solar_region_events.py)
  results/cmip6/daily_events_summary.json          (CMIP6 wind and comb: dT, mean_ratio, mean_change_pct; daily_events.py)
  results/maps/fieldsig_cmip6_bootstrap.json       (CMIP6 wind and comb 5-95 % winter bootstrap; fieldsig_cmip6_bootstrap.py)
  results/cmip6/solar_daily_events_summary.json    (CMIP6 solar: mean_ratio and its winter bootstrap; solar_daily_events.py)
x of (d) = mean_change_pct / dT (as in methods 14).
Environment: module load python3/2025.01-gcc-13.3.0. Output: graphics/perK.png
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import figstyle as fs                       # noqa: E402
import dfroles as dr                        # noqa: E402
import matplotlib.pyplot as plt             # noqa: E402
from matplotlib.lines import Line2D         # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter   # noqa: E402

AN = "/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute"
DATA = os.path.join(HERE, "data", "perK.csv")
DATA_D = os.path.join(HERE, "data", "perK_meanwind.csv")
# our comparisons: key in region_per_K_summary.json -> (colour role, main comparison?)
OURS = [("9km", "9km", True), ("31km", "31km", True), ("31km_9kmspans", "31km", False),
        ("100km", "100km", True), ("100km_9kmspans", "100km", False),
        ("eerie_ctl", "eerie_ctl", True)]
MAIN = ["9km", "31km", "100km", "eerie_ctl"]
KINDS = ("wind", "solar", "comb")
TITLE = {"wind": "Wind", "solar": "Solar", "comb": "Wind + solar"}
FIELDS = ["group", "name", "role", "main", "kind", "dT", "ratio", "ratio_p05", "ratio_p95", "pct_per_K",
          "pct_per_K_p05", "pct_per_K_p95"]
FIELDS_D = ["group", "name", "role", "dT", "pct_per_K", "pct_per_K_p05", "pct_per_K_p95", "mean_change_pct", "mean_change_per_K"]


def reduce():
    r = json.load(open(f"{AN}/results/regions/region_per_K_summary.json"))
    rs = json.load(open(f"{AN}/results/regions/solar_region_events_summary.json"))
    c = json.load(open(f"{AN}/results/cmip6/daily_events_summary.json"))["comparisons"]
    b = json.load(open(f"{AN}/results/maps/fieldsig_cmip6_bootstrap.json"))
    cs = json.load(open(f"{AN}/results/cmip6/solar_daily_events_summary.json"))["comparisons"]
    rows = []
    for name, role, main in OURS:
        dT = r["dT"][name]["dT"]
        assert abs(rs["comparisons"][name]["dT"] - dT) < 1e-9
        for kind in KINDS:
            f = r["field_per_K"][name][kind] if kind != "solar" else rs["field_per_K"][name]["solar"]
            lo, hi = f["pct_per_K_p05_p95"]
            back = lambda p: float(np.exp(dT * np.log1p(p / 100)))     # noqa: E731
            rows.append(dict(group="ours", name=name, role=role, main=int(main), kind=kind, dT=dT, ratio=f["mean_ratio"],
                             ratio_p05=back(lo), ratio_p95=back(hi), pct_per_K=f["pct_per_K"], pct_per_K_p05=lo, pct_per_K_p95=hi))
    for name, v in c.items():
        if v["group"] not in ("cmip6", "cmip6_windonly"):
            continue
        for kind in KINDS:
            if kind == "solar":
                if v["group"] != "cmip6":
                    continue
                x = cs[name]["solar"]
                assert abs(cs[name]["dT"] - v["dT"]) < 1e-9
                ratio, (p05, p95), (k05, k95), pk = x["mean_ratio"], x["ratio_p05_p95"], x["pct_per_K_p05_p95"], x["pct_per_K"]
            else:
                if kind not in v:
                    continue
                bb = b[name][kind]
                assert abs(np.log(v[kind]["mean_ratio"]) - bb["lnratio"]) < 1e-9
                ratio, pk = v[kind]["mean_ratio"], v[kind]["pct_per_K"]
                p05, p95 = np.exp(bb["lnratio_p05_p95"])
                k05, k95 = bb["pct_per_K_p05_p95"]
            rows.append(dict(group=v["group"], name=name.split("|")[0], role="ecearth3" if v["group"] == "cmip6_windonly" else "cmip6",
                             main=1, kind=kind, dT=v["dT"], ratio=ratio, ratio_p05=float(p05), ratio_p95=float(p95),
                             pct_per_K=pk, pct_per_K_p05=k05, pct_per_K_p95=k95))
    with open(DATA, "w", newline="") as fh:
        fh.write("# fig:perK data (a-c), reduced by plot_perK.py --reduce from region_per_K_summary.json, solar_region_events_summary.json,"
                 " daily_events_summary.json, fieldsig_cmip6_bootstrap.json, solar_daily_events_summary.json (analysis repo, dunkelflaute/results)\n")
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    # (d): wind per K against mean wind CF change per K (the data of the former fig:meantail a)
    rows = []
    for n in MAIN:
        dT = r["dT"][n]["dT"]
        f, m = r["field_per_K"][n]["wind"], r["mean_vs_tail"][n]["wind"]["field"]
        assert abs(f["mean_ratio"] - m["mean_ratio"]) < 1e-9
        rows.append(dict(group="ours", name=n, role=n, dT=dT, pct_per_K=f["pct_per_K"], pct_per_K_p05=f["pct_per_K_p05_p95"][0],
                         pct_per_K_p95=f["pct_per_K_p05_p95"][1], mean_change_pct=m["mean_change_pct"], mean_change_per_K=m["mean_change_pct"] / dT))
    for name, v in c.items():
        if v["group"] not in ("cmip6", "cmip6_windonly"):
            continue
        w_, dT = v["wind"], v["dT"]
        k05, k95 = b[name]["wind"]["pct_per_K_p05_p95"]
        rows.append(dict(group=v["group"], name=name.split("|")[0], role="ecearth3" if v["group"] == "cmip6_windonly" else "cmip6",
                         dT=dT, pct_per_K=w_["pct_per_K"], pct_per_K_p05=k05, pct_per_K_p95=k95,
                         mean_change_pct=w_["mean_change_pct"], mean_change_per_K=w_["mean_change_pct"] / dT))
    with open(DATA_D, "w", newline="") as fh:
        fh.write("# fig:perK data (d), wind only, reduced by plot_perK.py --reduce from region_per_K_summary.json (mean_vs_tail),"
                 " daily_events_summary.json and fieldsig_cmip6_bootstrap.json (analysis repo, dunkelflaute/results)\n")
        w = csv.DictWriter(fh, FIELDS_D)
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"wrote {DATA}, {DATA_D}")


def load(path, fields, nfloat_from):
    with open(path) as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    for row in rows:
        for k in fields[nfloat_from:]:
            row[k] = float(row[k])
        if "main" in row:
            row["main"] = bool(int(row["main"]))
    return rows


def origin_fit(rows):
    x = np.array([r["dT"] for r in rows])
    y = np.log([r["ratio"] for r in rows])
    return float((x * y).sum() / (x * x).sum())


def ratio_panel(ax, rows, kind, letter):
    pk = lambda s: 100 * (np.exp(s) - 1)                                   # noqa: E731
    xs = np.array([0, 6.6])
    cm = [r for r in rows if r["kind"] == kind and r["role"] == "cmip6"]
    ec = [r for r in rows if r["kind"] == kind and r["role"] == "ecearth3"]
    ou = [r for r in rows if r["kind"] == kind and r["group"] == "ours"]
    s = np.log1p(np.array([r["pct_per_K"] for r in cm]) / 100)
    p10, p90 = np.percentile(s, [10, 90])
    ax.fill_between(xs, np.exp(p10 * xs), np.exp(p90 * xs), color=dr.CMIP6_BAND, lw=0, zorder=0)
    b_cm = origin_fit(cm)
    ax.plot(xs, np.exp(b_cm * xs), color=dr.CMIP6, lw=1.0, zorder=1)
    b_ou = origin_fit([r for r in ou if r["main"]])
    ax.plot(xs, np.exp(b_ou * xs), color="0.15", lw=0.8, ls=(0, (4, 2)), zorder=1)
    pkv = np.array([r["pct_per_K"] for r in cm])
    print(f"({letter}) {kind}: through-origin fit CMIP6 {pk(b_cm):+.2f} %/K, ours (4 main) {pk(b_ou):+.2f} %/K; "
          f"CMIP6 per-K 10-90 % {pk(p10):+.1f}..{pk(p90):+.1f}, median {np.median(pkv):+.2f}, up {np.sum(pkv > 0)}/{len(pkv)}; "
          f"r(dT, ln ratio) CMIP6 {np.corrcoef([r['dT'] for r in cm], np.log([r['ratio'] for r in cm]))[0, 1]:.2f}; "
          f"ours per K {min(r['pct_per_K'] for r in ou if r['main']):+.1f}..{max(r['pct_per_K'] for r in ou if r['main']):+.1f}; "
          f"ratio range {min(r['ratio_p05'] for r in cm + ou + ec):.3f}..{max(r['ratio_p95'] for r in cm + ou + ec):.3f}")
    ax.axhline(1, color="black", lw=0.6, zorder=1)
    for r in cm:
        ax.plot([r["dT"]] * 2, [r["ratio_p05"], r["ratio_p95"]], color=dr.CMIP6, lw=0.5, alpha=0.6, zorder=2)
    ax.scatter([r["dT"] for r in cm], [r["ratio"] for r in cm], s=9, color=dr.CMIP6, lw=0, zorder=3)
    for r in ec:
        ax.plot([r["dT"]] * 2, [r["ratio_p05"], r["ratio_p95"]], color=dr.ECEARTH3, lw=0.6, zorder=2)
        ax.scatter(r["dT"], r["ratio"], s=13, marker="s", color=dr.ECEARTH3, lw=0, zorder=3)
    for r in ou:
        col = dr.RUN[r["role"]]
        ax.plot([r["dT"]] * 2, [r["ratio_p05"], r["ratio_p95"]], color=col, lw=0.9, zorder=4)
        ax.scatter(r["dT"], r["ratio"], s=20, marker="o", facecolor=col if r["main"] else "white", edgecolor=col,
                   lw=0.9, zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(0.68, 1.92)
    ax.yaxis.set_major_locator(FixedLocator([0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0, 6.6)
    ax.set_xticks(range(0, 7))
    ax.set_xlabel("Global-mean warming (K)")
    ax.set_ylabel("Event ratio, future / control")
    fs.panel_label(ax, letter)
    ax.set_title(TITLE[kind], fontsize=7)


def mean_panel(ax, rows, letter):
    cm = [r for r in rows if r["role"] == "cmip6"]
    ec = [r for r in rows if r["role"] == "ecearth3"]
    ou = [r for r in rows if r["group"] == "ours"]
    x, y = np.array([r["mean_change_per_K"] for r in cm]), np.array([r["pct_per_K"] for r in cm])
    slope, icpt = np.polyfit(x, y, 1)
    rr = np.corrcoef(x, y)[0, 1]
    xs = np.array([-4.0, 0.3])
    ax.plot(xs, icpt + slope * xs, color=dr.CMIP6, lw=1.0, zorder=1)
    for r in cm:
        ax.plot([r["mean_change_per_K"]] * 2, [r["pct_per_K_p05"], r["pct_per_K_p95"]], color=dr.CMIP6, lw=0.5, alpha=0.6, zorder=2)
    ax.scatter(x, y, s=9, color=dr.CMIP6, lw=0, zorder=3)
    for r in ec:
        ax.plot([r["mean_change_per_K"]] * 2, [r["pct_per_K_p05"], r["pct_per_K_p95"]], color=dr.ECEARTH3, lw=0.6, zorder=2)
        ax.scatter(r["mean_change_per_K"], r["pct_per_K"], s=13, marker="s", color=dr.ECEARTH3, lw=0, zorder=3)
    for r in ou:
        col = dr.RUN[r["role"]]
        ax.plot([r["mean_change_per_K"]] * 2, [r["pct_per_K_p05"], r["pct_per_K_p95"]], color=col, lw=0.9, zorder=4)
        ax.scatter(r["mean_change_per_K"], r["pct_per_K"], s=20, color=col, lw=0, zorder=5)
    ax.text(0.97, 0.97, (f"CMIP6: r = {rr:.2f}".replace("-", "−")), transform=ax.transAxes,
            ha="right", va="top", fontsize=6, color=dr.CMIP6)
    ax.set_xlim(-4.0, 0.3)
    ax.set_ylim(0, 14)
    ax.set_xlabel("Change in winter-mean wind CF (% K$^{-1}$)")
    ax.set_ylabel("Change in low-wind events (% K$^{-1}$)")
    fs.panel_label(ax, letter)
    ax.set_title("Wind: events against mean", fontsize=7)
    print(f"({letter}) CMIP6 fit: per K = {icpt:.2f} + {slope:.3f} x, r = {rr:.3f}, median x {np.median(x):+.2f} %/K; "
          f"y range {min(r['pct_per_K_p05'] for r in rows):+.1f}..{max(r['pct_per_K_p95'] for r in rows):+.1f}")
    for r in ou + ec:
        pred = icpt + slope * r["mean_change_per_K"]
        print(f"    {r['name']:12s} x {r['mean_change_per_K']:+.2f}  per K {r['pct_per_K']:+.2f} "
              f"[{r['pct_per_K_p05']:+.1f}, {r['pct_per_K_p95']:+.1f}]  predicted {pred:+.2f}  above line {r['pct_per_K'] - pred:+.2f}")


def main():
    if "--reduce" in sys.argv:
        reduce()
    rows = load(DATA, FIELDS, 5)
    rows_d = load(DATA_D, FIELDS_D, 3)
    fig, axes = plt.subplots(2, 2, figsize=fs.size("mid", 11.2))
    for ax, kind, letter in zip(axes.flat[:3], KINDS, "abc"):
        ratio_panel(ax, rows, kind, letter)
    mean_panel(axes.flat[3], rows_d, "d")
    h = [Line2D([], [], ls="", marker="o", ms=4, mfc=dr.RUN[k], mec=dr.RUN[k], label=dr.RUN_LABEL[k])
         for k in dr.RUN_ORDER]
    h += [Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec="0.3", label="9 km winter spans"),
          Line2D([], [], ls="", marker="o", ms=3.5, color=dr.CMIP6, label="CMIP6, 20 models"),
          Line2D([], [], ls="", marker="s", ms=3.5, color=dr.ECEARTH3, label="EC-Earth3 (wind only)"),
          Line2D([], [], color=dr.CMIP6, lw=1.0, label="CMIP6 fit"),
          plt.Rectangle((0, 0), 1, 1, color=dr.CMIP6_BAND, label="CMIP6 10–90 % per K"),
          Line2D([], [], color="0.15", lw=0.8, ls=(0, (4, 2)), label="Fit, our runs")]
    fig.legend(handles=h, loc="outside lower center", ncol=4, fontsize=6, handletextpad=0.3, columnspacing=1.0,
               labelspacing=0.3, handlelength=1.6)
    fs.save(fig, "perK")


if __name__ == "__main__":
    main()
