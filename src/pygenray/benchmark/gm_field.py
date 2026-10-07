"""
Garrett-Munk (GM81) internal-wave sound-speed perturbation field used by the
``gm`` benchmark tier.

A single frozen 2D (range, depth) realization is generated with a seeded
random-phase sum of WKB internal-wave modes and stored in
``pygenray/data/gm_field.npz``. Regenerate it with::

    uv run python -m pygenray.benchmark.gm_field

Model
-----
Stratification is the canonical exponential profile underlying the Munk sound
speed profile, :math:`N(z) = N_0 e^{-z/B}`. The vertical displacement is

.. math::
    \\zeta(x, z) = \\sum_{j=1}^{j_{max}} W_j(z) \\sum_m a_{jm} \\cos(k_{x,jm} x + \\phi_{jm}),
    \\qquad W_j(z) = \\sqrt{2 N_0 / N(z)} \\, \\sin(j \\pi \\xi(z))

where :math:`\\xi(z) = \\int_0^z N dz' / \\int_0^H N dz'` is the WKB stretched depth.
Each mode carries variance :math:`\\zeta_0^2 H(j)` with
:math:`\\zeta_0^2 = E B^2 / 2` and :math:`H(j) \\propto (j^2 + j_*^2)^{-1}`
(normalized over all :math:`j`, so truncating at :math:`j_{max}` drops variance).
Wave frequencies are drawn from the GM displacement spectrum
:math:`\\propto \\sqrt{\\omega^2 - f^2} / \\omega^3` on :math:`[f, N_0]`, mapped to
horizontal wavenumber with the hydrostatic WKB dispersion relation
:math:`k_h = j \\pi \\sqrt{\\omega^2 - f^2} / \\int_0^H N dz`, and projected onto
the range axis with a uniformly random azimuth (horizontal isotropy). Waves
with horizontal wavelength outside ``[lambda_min, lambda_max]`` are discarded
(spectral truncation, not renormalized). The sound speed perturbation is the
potential sound speed gradient times displacement,
:math:`\\delta c = c \\, (\\mu / g) \\, N^2 \\zeta`.

References
----------
Colosi, J. A. (2016). Sound Propagation through the Stochastic Ocean.
Colosi, J. A. & Brown, M. G. (1998). Efficient numerical simulation of
stochastically perturbed waveguides. JASA 103(4).
"""

import json
from importlib import resources

import numpy as np

from pygenray.environment import munk_ssp

GM_DEFAULTS = {
    "E": 6.3e-5,  # GM energy level (dimensionless)
    "jstar": 3.0,  # mode-number bandwidth
    "N0": 5.2e-3,  # surface-extrapolated buoyancy frequency [rad/s]
    "B": 1300.0,  # thermocline scale depth [m]
    "mu": 24.5,  # potential sound speed gradient factor
    "g": 9.81,  # gravity [m/s^2]
    "lat": 35.0,  # latitude for Coriolis frequency [deg]
    "j_max": 50,  # highest vertical mode retained
    "lambda_min": 1e3,  # shortest horizontal wavelength retained [m]
    "lambda_max": 100e3,  # longest horizontal wavelength retained [m]
    "waves_per_mode": 2000,  # random plane waves drawn per mode
    "r_max": 100e3,  # range extent [m]
    "dr": 100.0,  # range resolution [m]
    "z_max": 5000.0,  # depth extent [m]
    "dz": 5.0,  # depth resolution [m]
    "seed": 20261007,
}

_OMEGA_EARTH = 7.2921e-5  # [rad/s]


def generate_gm_field(**params):
    """
    Generate a frozen GM81 sound speed perturbation field.

    Parameters
    ----------
    **params
        overrides for any key in :data:`GM_DEFAULTS`.

    Returns
    -------
    r : np.ndarray (nr,)
        range coordinate [m]
    z : np.ndarray (nz,)
        depth coordinate [m]
    dc : np.ndarray (nr, nz)
        sound speed perturbation [m/s], float32
    params : dict
        the full parameter set used
    """
    unknown = set(params) - set(GM_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown GM parameters: {sorted(unknown)}")
    p = {**GM_DEFAULTS, **params}
    rng = np.random.default_rng(p["seed"])

    r = np.arange(0.0, p["r_max"] + p["dr"] / 2, p["dr"])
    z = np.arange(0.0, p["z_max"] + p["dz"] / 2, p["dz"])

    N = p["N0"] * np.exp(-z / p["B"])
    N_int = np.concatenate(([0.0], np.cumsum(0.5 * (N[1:] + N[:-1]) * np.diff(z))))
    xi = N_int / N_int[-1]
    f = 2 * _OMEGA_EARTH * np.sin(np.radians(p["lat"]))

    # mode weights normalized over (effectively) all modes
    j_all = np.arange(1, 100_001)
    H = 1.0 / (j_all**2 + p["jstar"] ** 2)
    H /= H.sum()
    zeta0_sq = p["E"] * p["B"] ** 2 / 2

    # inverse CDF of the displacement frequency spectrum on [f, N0]
    w_grid = np.geomspace(f * (1 + 1e-9), p["N0"], 20_000)
    pdf = np.sqrt(w_grid**2 - f**2) / w_grid**3
    cdf = np.concatenate(([0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(w_grid))))
    cdf /= cdf[-1]

    k_min = 2 * np.pi / p["lambda_max"]
    k_max = 2 * np.pi / p["lambda_min"]
    M = p["waves_per_mode"]

    zeta = np.zeros((len(r), len(z)))
    for j in range(1, p["j_max"] + 1):
        w = np.interp(rng.random(M), cdf, w_grid)
        k_h = j * np.pi * np.sqrt(w**2 - f**2) / N_int[-1]
        k_x = k_h * np.cos(rng.uniform(0, 2 * np.pi, M))
        phase = rng.uniform(0, 2 * np.pi, M)
        keep = (np.abs(k_x) >= k_min) & (np.abs(k_x) <= k_max)

        # each cosine carries variance a^2/2, so M waves sum to var_j
        amp = np.sqrt(2 * zeta0_sq * H[j - 1] / M)
        h_j = amp * np.cos(np.outer(r, k_x[keep]) + phase[keep]).sum(axis=1)
        W_j = np.sqrt(2 * p["N0"] / N) * np.sin(j * np.pi * xi)
        zeta += np.outer(h_j, W_j)

    dc = munk_ssp(z) * (p["mu"] / p["g"]) * N**2 * zeta
    return r, z, dc.astype(np.float32), p


def save_gm_field(path):
    """Generate the default GM field and save it as a compressed .npz."""
    r, z, dc, p = generate_gm_field()
    np.savez_compressed(path, range=r, depth=z, dc=dc, params=json.dumps(p))
    return path


def load_gm_field():
    """
    Load the packaged GM field.

    Returns
    -------
    r, z : np.ndarray
        range and depth coordinates [m]
    dc : np.ndarray (nr, nz)
        sound speed perturbation [m/s]
    params : dict
        parameters used to generate the field
    """
    with resources.as_file(resources.files("pygenray") / "data" / "gm_field.npz") as f:
        with np.load(f) as data:
            return (
                data["range"],
                data["depth"],
                data["dc"],
                json.loads(str(data["params"])),
            )


if __name__ == "__main__":  # no cov
    out = resources.files("pygenray") / "data" / "gm_field.npz"
    print(f"wrote {save_gm_field(out)}")
