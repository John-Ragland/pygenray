"""
Tests for get_arrivals() and the Arrivals object (eigenray end-point correction onto the
receiver depth).
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import pygenray as pr

from .test_physics import _range_dependent_env

SOURCE_DEPTH = 1000.0
RECEIVER_RANGE = 40e3
NUM_RANGE_SAVE = 100
ANGLES = np.linspace(-14.0, 14.0, 80)
RECEIVER_DEPTHS = [800.0, 2000.0]
COMMON = {"debug": False, "flatearth": False}


@pytest.fixture(scope="module")
def env():
    return _range_dependent_env()


def _arrivals(env, **kw):
    args = {"ztol": 10, "n_processes": 2, **COMMON}
    args.update(kw)
    return pr.get_arrivals(
        SOURCE_DEPTH,
        RECEIVER_DEPTHS,
        0.0,
        ANGLES,
        RECEIVER_RANGE,
        NUM_RANGE_SAVE,
        env,
        **args,
    )


@pytest.fixture(scope="module")
def arrivals(env):
    return _arrivals(env)


class TestFormulaAndShapes:
    def test_zs_exactly_at_receiver(self, arrivals):
        for ridx, rd in enumerate(RECEIVER_DEPTHS):
            assert np.all(arrivals.zs[ridx] == -rd)

    def test_correction_formula(self, arrivals):
        for ridx, rd in enumerate(RECEIVER_DEPTHS):
            expected = arrivals.t_raw[ridx] - arrivals.ps[ridx] * (
                arrivals.z_raw[ridx] + rd
            )
            np.testing.assert_array_equal(arrivals.ts[ridx], expected)

    def test_raw_values_are_traced_end_state(self, arrivals):
        eigs = arrivals.eigenrays
        for ridx in range(len(RECEIVER_DEPTHS)):
            np.testing.assert_array_equal(arrivals.t_raw[ridx], eigs.ts[ridx][:, -1])
            np.testing.assert_array_equal(arrivals.z_raw[ridx], eigs.zs[ridx][:, -1])
            np.testing.assert_array_equal(arrivals.ps[ridx], eigs.ps[ridx][:, -1])
            np.testing.assert_array_equal(
                arrivals.received_angles[ridx], eigs.received_angles[ridx]
            )
            # the eigenray object itself is left uncorrected
            assert not np.shares_memory(arrivals.t_raw[ridx], eigs.ts[ridx])

    def test_correction_bounded_by_ztol(self, arrivals):
        for ridx, rd in enumerate(RECEIVER_DEPTHS):
            miss = arrivals.z_raw[ridx] + rd
            assert np.all(np.abs(miss) < 10)
            dt = arrivals.ts[ridx] - arrivals.t_raw[ridx]
            assert np.all(np.abs(dt) <= np.abs(arrivals.ps[ridx]) * 10)

    def test_shapes(self, arrivals):
        per_ridx = (
            "rs",
            "ts",
            "zs",
            "t_raw",
            "z_raw",
            "ps",
            "received_angles",
            "launch_angles",
            "n_botts",
            "n_surfs",
            "ray_id",
            "ray_id_int",
        )
        for ridx in range(len(RECEIVER_DEPTHS)):
            m = arrivals.num_eigenrays_found[ridx]
            assert m > 0
            for name in per_ridx:
                assert getattr(arrivals, name)[ridx].shape == (m,), name
            assert np.all(arrivals.rs[ridx] == pytest.approx(RECEIVER_RANGE))

    def test_geometry_attributes(self, arrivals):
        assert arrivals.source_depth == SOURCE_DEPTH
        assert arrivals.source_range == 0.0
        assert arrivals.receiver_range == RECEIVER_RANGE
        assert list(arrivals.receiver_depths) == RECEIVER_DEPTHS


class TestZtolIndependence:
    def test_corrected_times_independent_of_ztol(self, env, arrivals):
        """Corrected times at ztol=10 and ztol=1 agree to <= 10 us; raw times need not."""
        tight = _arrivals(env, ztol=1)
        n_compared = 0
        for ridx in range(len(RECEIVER_DEPTHS)):
            for i, (rid, th) in enumerate(
                zip(arrivals.ray_id[ridx], arrivals.launch_angles[ridx])
            ):
                match = np.where(tight.ray_id[ridx] == rid)[0]
                if len(match) == 0:
                    continue
                j = match[np.argmin(np.abs(tight.launch_angles[ridx][match] - th))]
                assert abs(arrivals.ts[ridx][i] - tight.ts[ridx][j]) <= 10e-6
                n_compared += 1
        assert n_compared > 0


class TestLightweightAndPlotting:
    def test_default_keeps_objects(self, arrivals):
        assert isinstance(arrivals.rayfan, pr.RayFan)
        assert isinstance(arrivals.eigenrays, pr.EigenRays)

    def test_lightweight_drops_objects(self, env, arrivals):
        light = _arrivals(env, lightweight=True)
        assert light.rayfan is None
        assert light.eigenrays is None
        assert light.num_eigenrays == arrivals.num_eigenrays
        assert light.num_eigenrays_found == arrivals.num_eigenrays_found
        assert light.failed_eray_theta_brackets == arrivals.failed_eray_theta_brackets
        for ridx in range(len(RECEIVER_DEPTHS)):
            np.testing.assert_array_equal(light.ts[ridx], arrivals.ts[ridx])

    @pytest.mark.parametrize("ridxs", [None, 0, [0, 1]])
    def test_plot_correction(self, arrivals, ridxs):
        plt.figure()
        arrivals.plot_correction(ridxs=ridxs)
        plt.close("all")

    @pytest.mark.parametrize("ridxs", [None, 1])
    def test_plot_angle_time(self, arrivals, ridxs):
        plt.figure()
        arrivals.plot_angle_time(ridxs=ridxs)
        plt.close("all")


class TestForwarding:
    RTOL = 1e-6

    def test_matches_manual_pipeline(self, env):
        """Tracing options reach both the fan and the eigenray refinement shots."""
        arr = _arrivals(env, rtol=self.RTOL, lightweight=True)

        fan = pr.shoot_rays(
            SOURCE_DEPTH,
            0.0,
            ANGLES,
            RECEIVER_RANGE,
            NUM_RANGE_SAVE,
            env,
            rtol=self.RTOL,
            n_processes=2,
            **COMMON,
        )

        def manual(**kw):
            return pr.find_eigenrays(
                fan,
                RECEIVER_DEPTHS,
                SOURCE_DEPTH,
                0.0,
                RECEIVER_RANGE,
                NUM_RANGE_SAVE,
                env,
                ztol=10,
                num_workers=2,
                **COMMON,
                **kw,
            )

        same = manual(rtol=self.RTOL)
        for ridx in range(len(RECEIVER_DEPTHS)):
            np.testing.assert_array_equal(arr.t_raw[ridx], same.ts[ridx][:, -1])
            np.testing.assert_array_equal(
                arr.launch_angles[ridx], same.launch_angles[ridx]
            )

        # sensitivity check: without forwarding rtol, the eigenray shots differ
        unforwarded = manual()
        assert any(
            not np.array_equal(arr.t_raw[ridx], unforwarded.ts[ridx][:, -1])
            for ridx in range(len(RECEIVER_DEPTHS))
        )


class TestFailedBracketBookkeeping:
    def test_parallel_branch_records_failed_brackets(self, env, arrivals):
        """
        The parallel branch (> 5 brackets) must record the brackets that actually failed,
        not the last bracket repeated.
        """
        fan = arrivals.rayfan
        big = fan + fan[::-1] + fan
        rd = 800.0
        eig = pr.find_eigenrays(
            big,
            [rd],
            SOURCE_DEPTH,
            0.0,
            RECEIVER_RANGE,
            NUM_RANGE_SAVE,
            env,
            ztol=0.1,
            max_iter=0,
            num_workers=2,
            **COMMON,
        )

        starts = np.where(np.diff(np.sign(big.zs[:, -1] + rd)))[0]
        assert len(starts) > 5, "must exercise the parallel branch"
        brackets = [(big.thetas[i], big.thetas[i + 1]) for i in starts]
        found = eig.launch_angles[0]

        def contains_found(b):
            lo, hi = min(b), max(b)
            return np.any((found >= lo) & (found <= hi))

        expected_failed = [b for b in brackets if not contains_found(b)]
        assert 0 < len(expected_failed) < len(brackets), "need a mix of outcomes"
        assert sorted(eig.failed_eray_theta_brackets[0]) == sorted(expected_failed)
