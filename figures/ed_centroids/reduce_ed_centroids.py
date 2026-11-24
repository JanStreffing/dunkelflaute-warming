"""
Reduce the ERA5 regime centroids of the analysis repository to the small file that plot_ed_centroids.py reads
(fig:ed_centroids, 2026-11-07), and print where the blocking high of each regime sits.

Sources (analysis repo /work/ab0246/a270092/software/dark-doldrums-project, dunkelflaute/):
  - results/regimes/regime_patterns.npz (scripts/regimes/regime_analysis.py, methods_notes Sect. 13): ERA5 Sep-Mar
    daily msl anomalies (seasonal cycle = mean + 3 annual harmonics), 20-80 N, 80 W-40 E on 2.5 deg, winters
    1979/80-2024/25, weights sqrt(cos lat), first 10 EOFs, k-means k = 4; centroid_hPa = mean unweighted anomaly
    of the days in each cluster. Clusters are named from their anomaly pattern (regime_analysis.name_clusters).
  - results/regimes/regime_summary.json: ERA5 regime frequencies.
  - data/regimes/msl_era5_-.npz (extract_msl.py): the daily ERA5 msl used for the regimes. Read here only to
    reassign the days with the stored EOFs and centroids (check: the frequencies must match) and to locate the
    daily anomaly maximum on the blocking days (diagnostic printed, not plotted).
Reference regime sets: four winter regimes NAO+, NAO-, Scandinavian blocking, Atlantic ridge (Vautard, 1990;
Michelangeli et al., 1995; Cassou, 2008); seven year-round regimes with European and Scandinavian blocking
separate (Grams et al., 2017), used by Mockert et al. (2023).

Run: module load python3/2025.01-gcc-13.3.0; python3 reduce_ed_centroids.py   -> data/ed_centroids.npz
"""
import json
import os

import numpy as np

AN = "/work/ab0246/a270092/software/dark-doldrums-project/dunkelflaute"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ed_centroids.npz")

p = np.load(f"{AN}/results/regimes/regime_patterns.npz")
rs = json.load(open(f"{AN}/results/regimes/regime_summary.json"))
names = [str(n) for n in p["names"]]
lat, lon, cen = p["lat"], p["lon"], p["centroid_hPa"]
freq = np.array([rs["era5"]["freq"][n] for n in names])

# reassign the ERA5 days (same steps as regime_analysis.py) and check the frequencies
z = np.load(f"{AN}/data/regimes/msl_era5_-.npz")
dates, x = z["dates"].astype("datetime64[D]"), z["msl"].astype(np.float64)
m = (dates.astype("datetime64[M]").astype(int) % 12) + 1
y = dates.astype("datetime64[Y]").astype(int) + 1970
win = np.where(m >= 9, y + 1, y)
keep = (win >= 1980) & (win <= 2025) & ((m >= 9) | (m <= 3))
dates, x = dates[keep], x[keep]
doy = (dates - dates.astype("datetime64[Y]")).astype(int)
w = 2 * np.pi * doy / 365.25
A = np.column_stack([np.ones(len(dates))] + [f(k * w) for k in (1, 2, 3) for f in (np.cos, np.sin)])
an = x.reshape(len(dates), -1) - A @ p["coef"]
pcs = (an * p["wts"].ravel()) @ p["eofs"].T
lab = np.argmin(((pcs[:, None, :] - p["cent"][None]) ** 2).sum(-1), axis=1)
f_re = np.array([(lab == k).mean() for k in range(len(names))])
assert np.allclose(f_re, freq, atol=1e-4), (f_re, freq)
an = an.reshape(len(dates), len(lat), len(lon)) / 100.0                       # hPa


def at(f, la, lo):
    return f[..., np.argmin(abs(lat - la)), np.argmin(abs(lon - lo))]


peak = np.zeros((len(names), 2))
for k, n in enumerate(names):
    c = cen[k]
    i = np.unravel_index(c.argmax(), c.shape)
    j = np.unravel_index(c.argmin(), c.shape)
    peak[k] = lat[i[0]], lon[i[1]]
    print(f"{n:5s} {100 * freq[k]:.1f} %: max {c.max():+.1f} hPa at {lat[i[0]]:.1f} N {lon[i[1]]:+.1f} E, "
          f"min {c.min():+.1f} hPa at {lat[j[0]]:.1f} N {lon[j[1]]:+.1f} E; Germany (50 N, 10 E) {at(c, 50, 10):+.1f}, "
          f"N Scandinavia (65 N, 20 E) {at(c, 65, 20):+.1f}, Iberia (40 N, 5 W) {at(c, 40, -5):+.1f}")

k = names.index("ScBL")
sel = lab == k
d = an[sel]
i = d.reshape(sel.sum(), -1).argmax(1)
la, lo = lat[i // len(lon)], lon[i % len(lon)]
de, ns = at(d, 50, 10), at(d, 65, 20)
print(f"ScBL days {sel.sum()}: daily anomaly maximum at latitude 10/50/90 % {np.percentile(la, [10, 50, 90])}, "
      f"longitude {np.percentile(lo, [10, 50, 90])}; south of 57.5 N on {(la < 57.5).mean():.0%} of the days, north "
      f"of 62.5 N on {(la > 62.5).mean():.0%}; anomaly over Germany larger than over northern Scandinavia on "
      f"{(de > ns).mean():.0%}; Germany anomaly > 0 on {(de > 0).mean():.0%}")
np.savez(OUT, lat=lat, lon=lon, centroid_hPa=cen.astype(np.float32), names=np.array(names), freq=freq, peak=peak)
print(f"wrote {OUT}")
