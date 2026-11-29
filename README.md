# dunkelflaute-warming

Code for the paper

> Streffing, J., Wang, J., Chen, Y., Jung, T., and Lohmann, G.: Warming brings more winter wind-and-solar droughts as
> pressure gradients slacken. Submitted to Nature Climate Change (2026).

This repository holds tagged snapshots of the analysis code at the submission and at each review round. Development
happens elsewhere; the snapshots are what the paper's numbers and figures were produced with.

## Contents

- `analysis/scripts/`: the analysis. Wind and solar capacity factors from model and reanalysis output, the event
  detection (spells of at least 48 h below a threshold matched to five events per control winter), the per-kelvin
  changes over 24 Northern Hemisphere regions and the 5° grid, the weather-regime decomposition, the geostrophic and
  transfer analysis, the land-use (LUMIP) and hub-height tests, the Europe-wide co-occurrence, and the checks behind
  the Supplementary Information.
  - `core/`: capacity factors and domain definitions.
  - `regions/`: event detection and per-kelvin changes per region and on the grid.
  - `cmip6/`: extraction and event analysis of the CMIP6 models.
  - `regimes/`: regimes, geostrophic speed, transfer, land use, hub height, and their robustness checks.
  - `era5/`, `dart/`, `tco95/`, `tco319/`: ERA5 validation and the AWI-CM3 9, 100 and 31 km runs.
  - `analysis/`, `plotting/`: shared helpers and diagnostic plots.
- `analysis/wind/`: the 100 m wind reconstruction and its calibration against ERA5 (`scripts/methods/loglaw/`,
  `scripts/methods/calibration/calibrate_quantile_mapping.py`), the ERA5 downloads, roughness checks, and the
  comparison of reconstruction methods, with their job scripts.
- `analysis/solar/`: the surface solar radiation reconstruction from cloud cover (models v1 to v7; the paper uses v5
  for the 9 km runs and v7 for the 31 km runs, while the 100 km runs provide their own solar
  radiation; v6 is the predecessor of v7 with two cloud layers instead of four), its training, evaluation, and ERA5 downloads, with their
  job scripts. The trained models are archived with the derived data at Zenodo.
- `analysis/jobs/`: the Slurm job scripts used on the DKRZ supercomputer Levante.
- `analysis/cmip6_used_files/`: the list of every CMIP6 file the extraction scripts read, by part of the analysis
  (paths relative to the CMIP6 data pool at DKRZ, `/pool/data/CMIP6/data/`).
- `figures/`: one folder per figure of the paper, with the plotting script, the reduction script that builds the
  small data file it reads, and that data file (`data/`). See `figures/README.md` for the mapping of figures to
  scripts.

## Running the code

The scripts were run on Levante (DKRZ) with `module load python3/2025.01-gcc-13.3.0`. They contain the absolute
paths of the input data and of the working directories on Levante, and each script's header documents its inputs,
its method, and its output. The model output itself is not part of this repository; see the paper's Data
availability statement for where it can be obtained. The derived data (event series, per-kelvin fields, figure data)
are archived at Zenodo.

## License

MIT, see `LICENSE`.
