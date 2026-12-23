"""
Tests for find_eigenrays().

Reference launch angles and travel times were recorded from the pre-refactor
implementation (one pool per receiver depth, pr.shoot_ray per regula falsi
iteration), so these tests check the refactor did not change results.
"""

import numpy as np
import pytest

import pygenray as pr
from pygenray.benchmark.environments import build_environment

SOURCE_DEPTH = 1000.0
RANGE = 60e3
NUM_RANGE_SAVE = 101
ANGLES = np.linspace(-20, 20, 61)
RECEIVER_DEPTHS = [700.0, 1500.0, 3000.0]

# recorded from the pre-refactor implementation
REF_LAUNCH_ANGLES = {
    0: [-19.77906610123005, -18.744125323813904, -12.698543258669803,
        5.765210002618188, 11.245793419391944, 14.86904361437726],
    1: [-18.25948222868891, -14.422869362236865, -10.694820438686401,
        -1.2746968016182365, 13.048335130642101, 15.142158234972932,
        19.655652454312726],
    2: [-17.360323871969925, -14.804806482566713, 15.838095259457422,
        18.679056725990847],
}
REF_TRAVEL_TIMES = {
    0: [41.38239707985157, 41.118114384910626, 39.85258410686906,
        39.969248875084745, 39.932966937727514, 40.12900815250473],
    1: [40.949163314966434, 39.99263324039758, 39.96113722221963,
        39.99662753230288, 39.82062965844833, 40.266788331836246,
        41.336034987956864],
    2: [40.65987615083985, 40.22419838863973, 40.51463520871777,
        41.02293830657413],
}
REF_BACKWARD_LAUNCH_ANGLES = [-19.975217638793502, -18.557612550508498,
                              -12.038509410516154, 3.300013105440552,
                              12.040047215057117, 14.967567470484871,
                              19.975597812228813]
REF_BACKWARD_TRAVEL_TIMES = [41.449552558812556, 41.055033222306626,
                             39.89415478875654, 39.98126425007073,
                             39.894061386255686, 40.179425917760355,
                             41.44968812066909]


@pytest.fixture(scope="module")
def env():
    return build_environment("munk")


@pytest.fixture(scope="module")
def fan(env):
    # < 70 rays: shoot_rays runs serially
    return pr.shoot_rays(
        SOURCE_DEPTH, 0.0, ANGLES, RANGE, NUM_RANGE_SAVE, env, debug=False
    )


def _find(fan, env, **kwargs):
    return pr.find_eigenrays(
        fan, RECEIVER_DEPTHS, SOURCE_DEPTH, 0.0, RANGE, NUM_RANGE_SAVE, env,
        ztol=1, debug=False, **kwargs,
    )


@pytest.fixture(scope="module")
def erays_parallel(fan, env):
    return _find(fan, env, num_workers=2)


@pytest.fixture(scope="module")
def erays_serial(fan, env):
    return _find(fan, env, num_workers=1)


def _assert_matches_reference(erays):
    assert erays.num_eigenrays == {700.0: 8, 1500.0: 8, 3000.0: 4}
    assert erays.num_eigenrays_found == {0: 6, 1: 7, 2: 4}
    for ridx in range(len(RECEIVER_DEPTHS)):
        np.testing.assert_allclose(
            erays.launch_angles[ridx], REF_LAUNCH_ANGLES[ridx], rtol=1e-9
        )
        np.testing.assert_allclose(
            erays.ts[ridx][:, -1], REF_TRAVEL_TIMES[ridx], rtol=1e-9
        )


def test_parallel_matches_reference(erays_parallel):
    _assert_matches_reference(erays_parallel)


def test_serial_matches_reference(erays_serial):
    _assert_matches_reference(erays_serial)


def test_serial_and_parallel_identical(erays_serial, erays_parallel):
    for ridx in range(len(RECEIVER_DEPTHS)):
        for attr in ("rs", "ts", "zs", "ps", "launch_angles", "received_angles"):
            np.testing.assert_array_equal(
                getattr(erays_serial, attr)[ridx], getattr(erays_parallel, attr)[ridx]
            )
    assert (
        erays_serial.failed_eray_theta_brackets
        == erays_parallel.failed_eray_theta_brackets
    )


def test_eigenrays_hit_receiver(erays_parallel):
    for ridx, rd in enumerate(RECEIVER_DEPTHS):
        assert np.all(np.abs(erays_parallel.zs[ridx][:, -1] + rd) < 1)
        assert erays_parallel.rs[ridx].shape[1] == NUM_RANGE_SAVE


def test_eigenray_matches_shoot_ray(erays_parallel, env):
    """Returned Ray equals pr.shoot_ray at the converged angle (sign flipped back)."""
    theta = erays_parallel.launch_angles[1][2]
    ray = pr.shoot_ray(
        SOURCE_DEPTH, 0.0, theta, RANGE, NUM_RANGE_SAVE, env, debug=False
    )
    np.testing.assert_array_equal(ray.r, erays_parallel.rs[1][2])
    np.testing.assert_array_equal(ray.t, erays_parallel.ts[1][2])
    np.testing.assert_array_equal(ray.z, erays_parallel.zs[1][2])
    # shoot_ray stores the internal-convention angle; eigenrays use the user one
    assert -ray.launch_angle == theta


def test_failed_brackets_are_the_failing_brackets(fan, erays_parallel):
    """Each failed bracket is a distinct, real bracket for its receiver depth."""
    thetas = fan.thetas
    for ridx, rd in enumerate(RECEIVER_DEPTHS):
        failed = erays_parallel.failed_eray_theta_brackets[ridx]
        assert len(failed) == (
            erays_parallel.num_eigenrays[rd] - erays_parallel.num_eigenrays_found[ridx]
        )
        assert len(set(failed)) == len(failed)
        for theta1, theta2 in failed:
            i = int(np.where(thetas == theta1)[0][0])
            assert thetas[i + 1] == theta2
            assert np.sign(fan.zs[i, -1] + rd) != np.sign(fan.zs[i + 1, -1] + rd)
    # pre-refactor recorded the stale (last) bracket here; the correct ones are:
    assert erays_parallel.failed_eray_theta_brackets[0] == [
        (pytest.approx(-14.666666666666668), pytest.approx(-14.0)),
        (pytest.approx(14.0), pytest.approx(14.666666666666664)),
    ]


def test_backwards_shot(env):
    fan_b = pr.shoot_rays(
        SOURCE_DEPTH, RANGE, ANGLES, 0.0, NUM_RANGE_SAVE, env, debug=False
    )
    erays = pr.find_eigenrays(
        fan_b, [1000.0], SOURCE_DEPTH, RANGE, 0.0, NUM_RANGE_SAVE, env,
        ztol=1, num_workers=2, debug=False,
    )
    np.testing.assert_allclose(
        erays.launch_angles[0], REF_BACKWARD_LAUNCH_ANGLES, rtol=1e-9
    )
    np.testing.assert_allclose(
        erays.ts[0][:, -1], REF_BACKWARD_TRAVEL_TIMES, rtol=1e-9
    )
    assert np.all(erays.rs[0][:, 0] == RANGE)
    assert np.all(erays.rs[0][:, -1] == 0.0)


def test_unexpected_kwarg_raises(fan, env):
    with pytest.raises(TypeError):
        _find(fan, env, not_a_kwarg=1)
