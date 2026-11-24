# Scripts for the figures of the Dunkelflaute paper

Every file in `../graphics/` is produced by a script in this folder. One folder per figure:

- `plot_*.py` runs on levante with `module load python3/2025.01-gcc-13.3.0` and uses the shared style in `common/`
  (`figstyle.py` and `awiesm3.mplstyle`, identical to the AWI-ESM3 paper repos, plus `dfroles.py` for this paper's
  font and colour roles); it writes `graphics/<name>.png` (600 dpi), included at the width it was drawn;
- `data/` holds the small reduced data (CSV/npz/json) the plot reads;
- the script header says how `data/` was produced from the analysis repository
  (`/work/ab0246/a270092/software/dark-doldrums-project`, scripts under `dunkelflaute/scripts/`).

| Graphic | Label | Script | Status |
|---|---|---|---|
| `maps.png` | fig:maps | `maps/plot_maps.py` (field significance: analysis repo `fieldsig_grid.py`) | draft 2026-11-06, main |
| `perK.png` | fig:perK | `perK/plot_perK.py` (panels a-c ratio vs warming for wind, solar, mix; d per K vs mean wind CF change, formerly fig:meantail a; analysis repo `fieldsig_cmip6_bootstrap.py`, `solar_region_events.py`, `solar_daily_events.py`) | draft 2026-11-07, main |
| `mechanism.png` | fig:mechanism | `mechanism/plot_mechanism.py` (data: `mechanism/reduce_mechanism.py`) | draft 2026-11-07, main, replaces fig:regimes and fig:geostrophic c |
| `southern.png` | fig:southern | `southern/plot_southern.py` (data: `southern/reduce_southern.py`; analysis repo `sh_extract.py`, `sh_geostrophic.py`) | draft 2026-11-07, main |
| `transfer.png` | fig:transfer | `transfer/plot_transfer.py` (data: `transfer/reduce_transfer.py`) | relabelled 2026-11-07, main |
| `europe.png` | fig:europe | `europe/plot_europe.py` (data: `europe/reduce_europe.py`; analysis repo `cooccur_*.py`) | 3 panels 2026-11-07, main |
| `maps_solar.png` | fig:maps_solar | `maps_solar/plot_maps_solar.py` (analysis repo `solar_grid_per_K.py`, job 28811157) | draft 2026-11-07, Extended Data |
| `ed_meantail.png` | fig:ed_meantail | `meantail/plot_ed_meantail.py` (`--reduce` rebuilds data) | 2026-11-07, Extended Data, former fig:meantail b |
| `ed_centroids.png` | fig:ed_centroids | `ed_centroids/plot_ed_centroids.py` (data: `reduce_ed_centroids.py`) | 2026-11-07, Extended Data |
| `ed_transfer_scatter.png` | fig:ed_transfer_scatter | `ed_transfer_scatter/plot_ed_transfer_scatter.py` (data: `reduce_ed_transfer_scatter.py`) | 2026-11-07, Extended Data, former fig:geostrophic a, b |
| `ed_europe.png` | fig:ed_europe | `europe/plot_ed_europe.py` (data: `europe/reduce_europe.py`) | 2026-11-07, Extended Data, former fig:europe b, c, d |
| `validation.png` | fig:validation | `validation/plot_validation.py` (data: `validation/reduce_validation.py`) | draft 2026-11-06, Extended Data |
| `perfectmodel.png` | fig:perfectmodel | `perfectmodel/plot_perfectmodel.py` (data: `reduce_perfectmodel*.py`) | draft 2026-11-06, Extended Data |
