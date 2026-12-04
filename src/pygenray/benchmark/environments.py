"""
Benchmark environment tiers, ordered by integration difficulty.

All tiers share the same geometry (0-100 km range, 0-5000 m depth, flat bottom
at ``BOTTOM_DEPTH``) so that differences in cost come from the sound speed
field alone.

- ``const``: constant 1500 m/s, coarse grid. Straight rays; cost is dominated by
  boundary bounces.
- ``munk``: range-independent Munk profile on a 5 m depth grid.
- ``gm``: Munk + Garrett-Munk internal-wave perturbation on a 100 m x 5 m grid
  (see :mod:`pygenray.benchmark.gm_field`).
"""

import numpy as np
import xarray as xr

from pygenray.environment import OceanEnvironment2D, munk_ssp
from pygenray.benchmark.gm_field import load_gm_field

TIERS = ("const", "munk", "gm")

R_MAX = 100e3
Z_MAX = 5000.0
BOTTOM_DEPTH = 4800.0

TIER_DESCRIPTIONS = {
    "const": "constant c = 1500 m/s, 11 x 101 grid",
    "munk": "range-independent Munk, 11 x 1001 grid (dz = 5 m)",
    "gm": "Munk + GM81 internal waves, 1001 x 1001 grid (dr = 100 m, dz = 5 m)",
}


def build_environment(tier):
    """
    Build the :class:`OceanEnvironment2D` for a benchmark tier.

    Parameters
    ----------
    tier : str
        one of :data:`TIERS`

    Returns
    -------
    environment : OceanEnvironment2D
    """
    if tier == "const":
        r = np.linspace(0.0, R_MAX, 11)
        z = np.linspace(0.0, Z_MAX, 101)
        c = np.full((len(r), len(z)), 1500.0)
    elif tier == "munk":
        r = np.linspace(0.0, R_MAX, 11)
        z = np.linspace(0.0, Z_MAX, 1001)
        c = np.outer(np.ones(len(r)), munk_ssp(z))
    elif tier == "gm":
        r, z, dc, _ = load_gm_field()
        c = munk_ssp(z)[None, :] + dc.astype(float)
    else:
        raise ValueError(f"Unknown tier {tier!r}, expected one of {TIERS}")

    sound_speed = xr.DataArray(
        c, dims=["range", "depth"], coords={"range": r, "depth": z}
    )
    r_bathy = np.linspace(0.0, R_MAX, 11)
    bathymetry = xr.DataArray(
        np.full(len(r_bathy), BOTTOM_DEPTH), dims=["range"], coords={"range": r_bathy}
    )
    return OceanEnvironment2D(sound_speed=sound_speed, bathymetry=bathymetry)
