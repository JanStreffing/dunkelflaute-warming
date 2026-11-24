"""
Project-specific additions to the shared house style (figstyle.py stays identical to the AWI-ESM3 paper repos).

    import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
    import figstyle as fs
    import dfroles as dr          # registers the font and defines the colour roles of this paper

Environment on levante: `module load python3/2025.01-gcc-13.3.0` (matplotlib 3.9, cartopy 0.24). Arial is not
installed there, so the metric-compatible TeX Gyre Heros from the TeX Live module is registered instead.

Colour roles (fixed for every figure of this paper; first used in the analysis figures Jan saw on 2026-11-05):
our runs take the categorical palette in fixed order, CMIP6 is grey (median line plus 10-90 % band),
observations and reanalyses black.
"""
import glob
import os

import matplotlib as mpl
from matplotlib import font_manager

import figstyle as fs

# --- font ----------------------------------------------------------------------------------------------------------
_FONTS = sorted(glob.glob("/sw/spack-levante/texlive-live*/texmf-dist/fonts/opentype/public/tex-gyre/texgyreheros-*.otf"))
for _f in _FONTS:
    font_manager.fontManager.addfont(_f)
if _FONTS:
    mpl.rcParams["font.sans-serif"] = ["Arial", "TeX Gyre Heros"] + list(mpl.rcParams["font.sans-serif"])

# --- colour roles --------------------------------------------------------------------------------------------------
RUN = {
    "9km":       "#2a78d6",   # AWI-CM3 TCo1279 (~9 km)
    "31km":      "#eb6834",   # AWI-CM3 TCo319 (~31 km)
    "100km":     "#1baf7a",   # AWI-CM3 TCo95 (~100 km)
    "eerie_ctl": "#eda100",   # EERIE IFS-FESOM (IFS-FESOM2-SR in the EERIE archive), SSP2-4.5 against its 1950 control
    "eerie_hist": "#e87ba4",  # same future against the historical run; Supplement only since 2026-11-09
}
RUN_LABEL = {
    "9km": "AWI-CM3 9 km",
    "31km": "AWI-CM3 31 km",
    "100km": "AWI-CM3 100 km",
    "eerie_ctl": "IFS-FESOM 9 km",
    "eerie_hist": "IFS-FESOM 9 km, against historical",
}
# Jan 2026-11-09: one IFS-FESOM entry in the figures, against its 1950 control like every AWI-CM3 comparison;
# the historical baseline is reported in the Supplement only. Name as in Ghosh et al. (2026).
RUN_ORDER = ["9km", "31km", "100km", "eerie_ctl"]
CMIP6 = fs.ENSEMBLE          # dots and median line
CMIP6_BAND = fs.RANGE        # 10-90 % band
ECEARTH3 = "#7a0177"         # EC-Earth3, the IFS-based CMIP6 model shown separately (wind only)
OBS = fs.OBS                 # ERA5, SMARD, HadISD

# Per-K maps: same discrete diverging levels in every map figure (% per K).
LEVELS_PER_K = [1, 2, 4, 6, 8, 12]
