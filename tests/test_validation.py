"""
Validation suite (pygenray.validation): comparison logic on synthetic data, the
reference file format, and the gates:

- ``TestNumbaReference``: today's numba path reproduces the stored references. A
  failure means numba results changed; if that was intended, regenerate the references
  with ``pygenray --validate --regenerate-reference`` and commit them.
- ``TestRegisteredMethods``: every other registered method (e.g. a JAX backend) passes
  the acceptance rule on every scenario.
"""

import pathlib

import numpy as np
import pytest

from pygenray import validation
from pygenray.validation.compare import (
    Acceptance,
    Stats,
    assess,
    compare_arrivals,
    compare_fans,
    match_arrivals,
)
from pygenray.validation.results import (
    ArrivalSet,
    FanEndpoints,
    MethodResult,
    load_results,
    save_results,
)

REFERENCE_DIR = pathlib.Path(__file__).parent / "fixtures" / "reference"
NUMBA_METHODS = {"numba", "numba-tight"}


# ---------------------------------------------------------------------------
# synthetic data
# ---------------------------------------------------------------------------


def make_fan(n=5, dt=0.0, **over):
    thetas = np.linspace(-10, 10, n)
    f = {
        "thetas": thetas,
        "ok": np.ones(n, bool),
        "ts": 66.0 + 0.01 * thetas + dt,
        "zs": -1000.0 - 10 * thetas,
        "ps": 1e-4 * thetas,
        "n_botts": np.zeros(n, int),
        "n_surfs": np.ones(n, int),
    }
    for k, v in over.items():
        f[k] = np.asarray(v)
    return FanEndpoints(**f)


def make_arrivals(depth_idx, angles, nb=None, ns=None, dt=0.0, depths=(500.0, 1000.0)):
    depth_idx = np.asarray(depth_idx, int)
    angles = np.asarray(angles, float)
    a = len(angles)
    depths = np.asarray(depths)
    return ArrivalSet(
        receiver_depths=depths,
        num_brackets=np.bincount(depth_idx, minlength=len(depths)),
        num_found=np.bincount(depth_idx, minlength=len(depths)),
        depth_idx=depth_idx,
        launch_angles=angles,
        ts=66.0 + 0.01 * angles + dt,
        t_raw=66.0 + 0.01 * angles,
        z_raw=-depths[depth_idx] - 1.0,
        ps=1e-4 * angles,
        received_angles=-angles,
        n_botts=np.zeros(a, int) if nb is None else np.asarray(nb),
        n_surfs=np.zeros(a, int) if ns is None else np.asarray(ns),
    )


def make_result(name, fan, arrivals, elapsed=1.0):
    return MethodResult(name, "synthetic", fan, arrivals, {"rtol": 1e-9}, elapsed)


# ---------------------------------------------------------------------------
# comparison logic
# ---------------------------------------------------------------------------


class TestCompareFans:
    def test_identical_is_zero(self):
        c = compare_fans(make_fan(), make_fan())
        for s in c.stats.values():
            assert (s.median, s.p99, s.max) == (0, 0, 0)
        assert c.n_both_ok == 5
        assert len(c.bounce_mismatch) == len(c.only_ref_ok) == len(c.only_cand_ok) == 0

    def test_known_offset(self):
        c = compare_fans(make_fan(), make_fan(dt=1e-6))
        assert c.stats["t"].median == pytest.approx(1e-6, rel=1e-6)
        assert c.stats["t"].max == pytest.approx(1e-6, rel=1e-6)
        assert c.stats["z"].max == 0

    def test_bounce_mismatch_counted_and_excluded(self):
        cand = make_fan()
        cand.n_botts[2] = 1
        cand.ts[2] += 5.0  # a different path: must not pollute the statistics
        c = compare_fans(make_fan(), cand)
        np.testing.assert_array_equal(c.bounce_mismatch, [0.0])
        assert c.stats["t"].max == 0
        assert c.stats["t"].n == 4

    def test_dropped_rays(self):
        ref = make_fan()
        cand = make_fan(ok=[True, False, True, True, True])
        c = compare_fans(ref, cand)
        np.testing.assert_array_equal(c.only_ref_ok, [-5.0])
        assert len(c.only_cand_ok) == 0
        assert c.n_both_ok == 4

    def test_requires_identical_angles(self):
        with pytest.raises(ValueError):
            compare_fans(make_fan(5), make_fan(6))


class TestMatchArrivals:
    def test_one_to_one_closest_first(self):
        ref = make_arrivals([0], [1.0])
        cand = make_arrivals([0, 0], [1.02, 1.001])
        pairs = match_arrivals(ref, cand, max_dtheta=0.1)
        np.testing.assert_array_equal(pairs, [[0, 1]])
        c = compare_arrivals(ref, cand, 0.1)
        np.testing.assert_array_equal(c.extra, [0])
        assert len(c.missing) == 0

    def test_requires_same_depth_and_ray_id(self):
        ref = make_arrivals([0, 0], [1.0, 2.0], nb=[0, 1])
        cand = make_arrivals([1, 0], [1.0, 2.0], nb=[0, 0])  # wrong depth / wrong ID
        c = compare_arrivals(ref, cand, 0.1)
        assert len(c.pairs) == 0
        np.testing.assert_array_equal(c.missing, [0, 1])
        np.testing.assert_array_equal(c.extra, [0, 1])

    def test_angle_limit(self):
        ref = make_arrivals([0], [1.0])
        assert len(match_arrivals(ref, make_arrivals([0], [1.2]), 0.1)) == 0
        assert len(match_arrivals(ref, make_arrivals([0], [1.05]), 0.1)) == 1

    def test_time_difference_statistics(self):
        ref = make_arrivals([0, 1], [1.0, 2.0])
        c = compare_arrivals(ref, make_arrivals([0, 1], [1.0, 2.0], dt=2e-7), 0.1)
        assert c.stats["t"].max == pytest.approx(2e-7, rel=1e-6)
        assert c.stats["launch_angle"].max == 0


class TestAssess:
    def _trio(self, err_numba, err_cand, cand_arrivals=None):
        truth = make_result(
            "numba-tight", make_fan(), make_arrivals([0, 1], [1.0, 2.0])
        )
        numba = make_result(
            "numba",
            make_fan(dt=err_numba),
            make_arrivals([0, 1], [1.0, 2.0], dt=err_numba),
        )
        cand_arr = cand_arrivals or make_arrivals([0, 1], [1.0, 2.0], dt=err_cand)
        cand = make_result("candidate", make_fan(dt=err_cand), cand_arr, elapsed=0.5)
        return assess(numba, truth, cand, max_dtheta=0.1)

    def test_ratio_is_error_over_numba_error(self):
        a = self._trio(1e-6, 2e-6)
        assert a.fan_ratio["t"] == pytest.approx(2.0)
        assert a.arrival_ratio["t"] == pytest.approx(2.0)
        assert a.elapsed == {"candidate": 0.5, "numba": 1.0, "numba-tight": 1.0}
        assert Acceptance().check(a) == []

    def test_too_inaccurate_fails(self):
        failures = Acceptance(max_ratio=3).check(self._trio(1e-6, 5e-6))
        assert any("fan t" in f for f in failures)
        assert any("arrival t" in f for f in failures)

    def test_missing_arrivals_fail_extra_do_not(self):
        extra = make_arrivals([0, 1, 1], [1.0, 2.0, 3.0], dt=1e-6)
        assert Acceptance().check(self._trio(1e-6, 1e-6, extra)) == []
        missing = make_arrivals([0], [1.0], dt=1e-6)
        assert Acceptance(min_slack=0, slack_fraction=0).check(
            self._trio(1e-6, 1e-6, missing)
        )

    def test_stats_ignore_nan(self):
        s = Stats.of([np.nan, 1.0, -3.0])
        assert (s.n, s.median, s.max) == (2, 2.0, 3.0)


def test_results_roundtrip(tmp_path):
    r = make_result("numba", make_fan(), make_arrivals([0, 1], [1.0, 2.0]))
    path = tmp_path / "x.npz"
    save_results(path, {"numba": r}, {"git": "abc"})
    loaded, meta = load_results(path)
    assert meta == {"git": "abc"}
    back = loaded["numba"]
    assert (back.method, back.scenario, back.settings, back.elapsed) == (
        r.method,
        r.scenario,
        r.settings,
        r.elapsed,
    )
    for name in ("thetas", "ok", "ts", "zs", "ps", "n_botts", "n_surfs"):
        np.testing.assert_array_equal(getattr(back.fan, name), getattr(r.fan, name))
    for name in ("depth_idx", "launch_angles", "ts", "n_botts", "received_angles"):
        np.testing.assert_array_equal(
            getattr(back.arrivals, name), getattr(r.arrivals, name)
        )


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------

SCENARIO_NAMES = list(validation.SCENARIOS)


@pytest.mark.validation
class TestNumbaReference:
    """Today's numba reproduces the stored references to far below its own error."""

    #: allowed difference, as a fraction of numba's own error (p99 vs numba-tight).
    #: On the machine that generated the references the difference is exactly 0.
    FRACTION = 1e-3

    @pytest.mark.parametrize("name", SCENARIO_NAMES)
    def test_matches_reference(self, name):
        scenario = validation.SCENARIOS[name]
        try:
            ref, tight, _ = validation.load_reference(scenario, REFERENCE_DIR)
        except FileNotFoundError as e:
            pytest.skip(str(e))
        new = validation.get_method("numba")(scenario)
        floor = assess(ref, tight, ref, 2 * scenario.fan_spacing).floor

        np.testing.assert_array_equal(new.fan.ok, ref.fan.ok)
        np.testing.assert_array_equal(new.fan.n_botts, ref.fan.n_botts)
        np.testing.assert_array_equal(new.fan.n_surfs, ref.fan.n_surfs)
        for attr, q in (("ts", "t"), ("zs", "z"), ("ps", "p")):
            tol = self.FRACTION * floor.fan.stats[q].p99
            np.testing.assert_allclose(
                getattr(new.fan, attr), getattr(ref.fan, attr), rtol=0, atol=tol
            )

        np.testing.assert_array_equal(
            new.arrivals.num_brackets, ref.arrivals.num_brackets
        )
        np.testing.assert_array_equal(new.arrivals.num_found, ref.arrivals.num_found)
        np.testing.assert_array_equal(new.arrivals.n_botts, ref.arrivals.n_botts)
        np.testing.assert_array_equal(new.arrivals.n_surfs, ref.arrivals.n_surfs)
        tol = self.FRACTION * floor.arrivals.stats["t"].p99
        np.testing.assert_allclose(new.arrivals.ts, ref.arrivals.ts, rtol=0, atol=tol)


_OTHER_METHODS = [m for m in validation.available_methods() if m not in NUMBA_METHODS]


@pytest.mark.validation
class TestRegisteredMethods:
    @pytest.mark.parametrize("method", _OTHER_METHODS)
    @pytest.mark.parametrize("name", SCENARIO_NAMES)
    def test_passes_acceptance(self, method, name):
        try:
            (a,) = validation.validate(
                method, [name], REFERENCE_DIR, log=lambda *_: None
            )
        except FileNotFoundError as e:
            pytest.skip(str(e))
        failures = validation.DEFAULT_ACCEPTANCE.check(a)
        assert not failures, f"{method} on {name}: " + "; ".join(failures)


@pytest.mark.validation
def test_cli_validate_writes_report(tmp_path):
    from pygenray.cli import main

    if not (REFERENCE_DIR / "const.npz").exists():
        pytest.skip("no reference for const")
    rc = main(
        [
            "--validate",
            "--scenarios",
            "const",
            "--reference-dir",
            str(REFERENCE_DIR),
            "--out",
            str(tmp_path),
        ]
    )
    assert rc == 0
    text = (tmp_path / "report.md").read_text()
    assert "| const |" in text and "pass" in text
    assert (tmp_path / "results.json").exists()


def test_cli_unknown_scenario(capsys):
    from pygenray.cli import main

    assert main(["--validate", "--scenarios", "nope"]) == 2
    assert "unknown scenario" in capsys.readouterr().err
