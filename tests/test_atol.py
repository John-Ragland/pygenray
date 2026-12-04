"""
Tests for the per-variable absolute tolerance (``atol``) of the ray integrator.
"""

import numpy as np
import pytest

import pygenray as pr
from pygenray.launch_rays import DEFAULT_ATOL, _resolve_atol, shoot_ray, shoot_rays

from .test_physics import _munk_env

TIGHT_ATOL = (1e-9, 1e-6, 1e-13)


@pytest.fixture(scope="module")
def munk_env():
    return _munk_env()


def _ray(env, angle=10.0, **kwargs):
    return shoot_ray(1000.0, 0.0, angle, 100e3, 101, env, flatearth=False, **kwargs)


# ---------------------------------------------------------------------------
# _resolve_atol
# ---------------------------------------------------------------------------


def test_resolve_atol_default():
    np.testing.assert_array_equal(_resolve_atol(None), np.asarray(DEFAULT_ATOL))


def test_resolve_atol_scalar_broadcasts():
    np.testing.assert_array_equal(_resolve_atol(1e-8), [1e-8, 1e-8, 1e-8])


def test_resolve_atol_vector_passthrough():
    np.testing.assert_array_equal(_resolve_atol(TIGHT_ATOL), TIGHT_ATOL)


@pytest.mark.parametrize("bad", [(1e-6, 1e-6), [1e-6] * 4, (1e-6, -1.0, 1e-12), 0.0, np.nan])
def test_resolve_atol_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        _resolve_atol(bad)


# ---------------------------------------------------------------------------
# shoot_ray / shoot_rays / find_eigenrays plumbing
# ---------------------------------------------------------------------------


def test_scalar_and_vector_atol_identical(munk_env):
    a = _ray(munk_env, atol=1e-7)
    b = _ray(munk_env, atol=(1e-7, 1e-7, 1e-7))
    np.testing.assert_array_equal(a.z, b.z)
    np.testing.assert_array_equal(a.t, b.t)
    assert a.nfev == b.nfev


def test_none_matches_default(munk_env):
    a = _ray(munk_env)
    b = _ray(munk_env, atol=DEFAULT_ATOL)
    np.testing.assert_array_equal(a.z, b.z)
    assert a.nfev == b.nfev


def test_tight_ray_parameter_atol_changes_integration(munk_env):
    """Tightening atol on the ray parameter alone must take more steps."""
    loose = _ray(munk_env, atol=(1e-6, 1e-6, 1e-6))
    tight = _ray(munk_env, atol=(1e-6, 1e-6, 1e-13))
    assert tight.nfev > loose.nfev


def test_shoot_ray_rejects_bad_atol(munk_env):
    with pytest.raises(ValueError):
        _ray(munk_env, atol=(1e-6, 1e-6))


def test_shoot_rays_serial_passes_atol(munk_env):
    """The serial branch (< 70 rays) must forward atol to the integrator."""
    kw = dict(flatearth=False)
    loose = shoot_rays(1000.0, 0.0, [10.0], 100e3, 101, munk_env, atol=1e-6, **kw)
    tight = shoot_rays(1000.0, 0.0, [10.0], 100e3, 101, munk_env, atol=TIGHT_ATOL, **kw)
    assert tight[0].nfev > loose[0].nfev


def test_shoot_rays_parallel_passes_atol(munk_env):
    """The pool branch (>= 70 rays) must give the same rays as the serial path."""
    angles = np.linspace(-12, 12, 70)
    fan = shoot_rays(
        1000.0, 0.0, angles, 100e3, 101, munk_env,
        atol=TIGHT_ATOL, flatearth=False, n_processes=2,
    )
    ref = _ray(munk_env, angle=angles[5], atol=TIGHT_ATOL)
    np.testing.assert_array_equal(fan[5].z, ref.z)
    assert fan[5].nfev == ref.nfev


def test_shoot_rays_rejects_bad_atol_before_pool(munk_env):
    with pytest.raises(ValueError):
        shoot_rays(
            1000.0, 0.0, np.linspace(-12, 12, 70), 100e3, 101, munk_env,
            atol=(1.0, 2.0), flatearth=False, n_processes=2,
        )


def test_find_eigenrays_passes_atol(munk_env):
    # >= 70 rays: the pool branch of shoot_rays
    angles = np.linspace(-12, 12, 71)
    fan = shoot_rays(
        1000.0, 0.0, angles, 100e3, 101, munk_env,
        flatearth=False, atol=TIGHT_ATOL, n_processes=2,
    )
    erays = pr.find_eigenrays(
        fan, [1000.0], 1000.0, 0.0, 100e3, 101, munk_env,
        ztol=0.1, flatearth=False, atol=TIGHT_ATOL, num_workers=2,
    )
    assert erays.num_eigenrays_found[0] > 0
    np.testing.assert_array_less(np.abs(erays.zs[0][:, -1] + 1000.0), 0.1)
