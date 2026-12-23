"""
Validation scenarios: fixed environments and geometries that every method is run on.

Each scenario is a full ``get_arrivals`` problem (ray fan, receiver depths, ztol) so a
method is compared on its ray fan end points and on its arrivals. The set covers the
things that tend to break when a solver changes:

- ``const``: constant sound speed. Straight rays between boundaries, so cost and error
  are dominated by surface and bottom reflections.
- ``munk``: range-independent Munk profile. Smooth refraction, turning points.
- ``gm``: Munk + Garrett-Munk internal waves on a 1001 x 1001 grid. The bilinear field
  has kinks at every grid line, so this is the noisiest case numerically.
- ``slope``: Munk with a sloping bottom (4800 m to 3000 m), exercising the bottom-angle
  reflection rule.
- ``backward``: Munk shot from 100 km back to 0 km (mirrored environment).
- ``steep``: Munk with a ±40° fan: many bounces, near-vertical turning near boundaries.

The environments of ``const``, ``munk`` and ``gm`` are the benchmark tiers
(``pygenray.benchmark.environments``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import xarray as xr

from pygenray.benchmark.environments import (
    BOTTOM_DEPTH,
    R_MAX,
    Z_MAX,
    build_environment,
)
from pygenray.environment import OceanEnvironment2D, munk_ssp


@dataclass(frozen=True)
class Scenario:
    """A ``get_arrivals`` problem, defined in user conventions (depths positive down,
    launch angles positive toward the surface)."""

    name: str
    description: str
    build_environment: Callable[[], OceanEnvironment2D]
    source_depth: float
    source_range: float
    receiver_range: float
    launch_angles: np.ndarray
    receiver_depths: np.ndarray
    ztol: float = 10.0

    @property
    def fan_spacing(self) -> float:
        """Launch angle step of the ray fan (degrees)."""
        return float(np.abs(np.diff(self.launch_angles)).min())


def _sloped_munk():
    r = np.linspace(0.0, R_MAX, 11)
    z = np.linspace(0.0, Z_MAX, 1001)
    c = np.outer(np.ones(len(r)), munk_ssp(z))
    sound_speed = xr.DataArray(
        c, dims=["range", "depth"], coords={"range": r, "depth": z}
    )
    r_bathy = np.linspace(0.0, R_MAX, 101)
    h = np.linspace(BOTTOM_DEPTH, 3000.0, len(r_bathy))
    bathymetry = xr.DataArray(h, dims=["range"], coords={"range": r_bathy})
    return OceanEnvironment2D(sound_speed=sound_speed, bathymetry=bathymetry)


_DEPTHS = np.linspace(500.0, 4000.0, 8)

SCENARIOS = {
    s.name: s
    for s in [
        Scenario(
            "const",
            "constant 1500 m/s, flat bottom 4800 m",
            lambda: build_environment("const"),
            1000.0,
            0.0,
            100e3,
            np.linspace(-15, 15, 500),
            _DEPTHS,
        ),
        Scenario(
            "munk",
            "range-independent Munk, flat bottom 4800 m",
            lambda: build_environment("munk"),
            1000.0,
            0.0,
            100e3,
            np.linspace(-15, 15, 1000),
            _DEPTHS,
        ),
        Scenario(
            "gm",
            "Munk + GM81 internal waves (1001 x 1001 grid)",
            lambda: build_environment("gm"),
            1000.0,
            0.0,
            100e3,
            np.linspace(-15, 15, 1000),
            _DEPTHS,
        ),
        Scenario(
            "slope",
            "Munk, bottom sloping 4800 m -> 3000 m",
            _sloped_munk,
            1000.0,
            0.0,
            100e3,
            np.linspace(-15, 15, 1000),
            np.linspace(500.0, 2800.0, 6),
        ),
        Scenario(
            "backward",
            "Munk, shot from 100 km back to 0 km",
            lambda: build_environment("munk"),
            1000.0,
            100e3,
            0.0,
            np.linspace(-15, 15, 1000),
            _DEPTHS,
        ),
        Scenario(
            "steep",
            "Munk, ±40° fan (many bounces)",
            lambda: build_environment("munk"),
            1000.0,
            0.0,
            100e3,
            np.linspace(-40, 40, 1000),
            _DEPTHS,
        ),
    ]
}


def get_scenarios(names=None):
    """Scenarios by name (all, in a fixed order, when ``names`` is None)."""
    if names is None:
        return list(SCENARIOS.values())
    unknown = [n for n in names if n not in SCENARIOS]
    if unknown:
        raise ValueError(
            f"unknown scenario(s) {unknown}; expected some of {list(SCENARIOS)}"
        )
    return [SCENARIOS[n] for n in names]
