"""
Physics correctness tests for pygenray ray tracing.

All tests use flatearth=False to avoid flat-earth correction complicating
the comparison with analytical solutions.
"""

import pathlib

import numpy as np
import pytest
import xarray as xr

from pygenray.environment import OceanEnvironment2D, munk_ssp
from pygenray.launch_rays import shoot_ray, shoot_rays

FIXTURE_DIR = pathlib.Path(__file__).parent / "fixtures"

COUNT_SUFFIXES = ("n_botts", "n_surfs", "n_bottom", "n_surface", "thetas")


def _quantity(key):
    """Map a fixture key to the physical quantity its tolerance is set by."""
    if key.endswith(COUNT_SUFFIXES):
        return "exact"
    suffix = key.rsplit("_", 1)[-1]
    if suffix in ("ts", "t"):
        return "t"
    if suffix in ("ps", "p"):
        return "p"
    if suffix == "angles":
        return "angle"
    if key.startswith("eig") and suffix == "zs":
        return "z_eigenray"
    return "z"  # depths and ranges, m


def _assert_matches_fixture(outputs, ref, tols):
    """
    Compare every array in `outputs` to the golden fixture `ref`.

    Ray counts, launch angles and reflection counts must match exactly; float
    quantities must match to the absolute tolerance in `tols` (keys t, z, p,
    angle, z_eigenray). On failure, reports the worst drift for every quantity
    at once rather than stopping at the first mismatching array.
    """
    assert set(outputs) == set(ref.files), "fixture keys changed"
    worst, problems = {}, []
    for key in ref.files:
        val, ref_val = np.asarray(outputs[key]), ref[key]
        if val.shape != ref_val.shape:
            problems.append(f"{key}: shape {val.shape} != fixture {ref_val.shape}")
            continue
        q = _quantity(key)
        if q == "exact":
            if not np.array_equal(val, ref_val):
                problems.append(f"{key}: differs from fixture (must match exactly)")
            continue
        diff = float(np.nanmax(np.abs(val - ref_val))) if val.size else 0.0
        if diff > worst.get(q, (-1.0, ""))[0]:
            worst[q] = (diff, key)
    for q, (diff, key) in sorted(worst.items()):
        if diff > tols[q]:
            problems.append(f"{q}: max |diff| {diff:.2e} > tol {tols[q]:.0e} (worst: {key})")
    report = ", ".join(f"{q}={d:.1e}" for q, (d, _) in sorted(worst.items()))
    assert not problems, "\n".join(problems + [f"max drift per quantity: {report}"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _const_c_env(
    c0=1500.0, z_max=5000.0, r_max=100e3, bathy_depth=4500.0, nz=200, nr=20
):
    """Build a range-independent constant sound-speed environment."""
    z = np.linspace(0.0, z_max, nz)
    r = np.linspace(0.0, r_max, nr)
    c_2d = np.full((nr, nz), c0)
    ssp = xr.DataArray(c_2d, dims=["range", "depth"], coords={"range": r, "depth": z})
    bathy = xr.DataArray(np.full(nr, bathy_depth), dims=["range"], coords={"range": r})
    return OceanEnvironment2D(
        sound_speed=ssp, bathymetry=bathy, flat_earth_transform=False
    )


def _linear_gradient_env(
    c0=1500.0, g=0.05, z_max=5000.0, r_max=100e3, bathy_depth=4500.0, nz=500, nr=50
):
    """Build a range-independent linear-gradient environment: c(z) = c0 + g*z."""
    z = np.linspace(0.0, z_max, nz)
    r = np.linspace(0.0, r_max, nr)
    c_1d = c0 + g * z
    c_2d = np.outer(np.ones(nr), c_1d)
    ssp = xr.DataArray(c_2d, dims=["range", "depth"], coords={"range": r, "depth": z})
    bathy = xr.DataArray(np.full(nr, bathy_depth), dims=["range"], coords={"range": r})
    return OceanEnvironment2D(
        sound_speed=ssp, bathymetry=bathy, flat_earth_transform=False
    )


def _munk_env(r_max=100e3, nr=50, nz=600, bathy_depth=5000.0):
    """Build a range-independent Munk-profile environment."""
    z = np.linspace(0.0, 6000.0, nz)
    r = np.linspace(0.0, r_max, nr)
    c_1d = munk_ssp(z)
    c_2d = np.outer(np.ones(nr), c_1d)
    ssp = xr.DataArray(c_2d, dims=["range", "depth"], coords={"range": r, "depth": z})
    bathy = xr.DataArray(np.full(nr, bathy_depth), dims=["range"], coords={"range": r})
    return OceanEnvironment2D(
        sound_speed=ssp, bathymetry=bathy, flat_earth_transform=False
    )


# ---------------------------------------------------------------------------
# A.  Snell's invariant in range-independent constant-c medium
# ---------------------------------------------------------------------------


class TestSnellInvariant:
    """
    In a constant sound-speed medium (dc/dz = 0), the ray-parameter
    p = sin(θ)/c satisfies dp/dx = 0 exactly.  The stored value ray.p = -p_ode
    should therefore be constant to within ODE integration error.
    """

    @pytest.mark.parametrize("user_angle", [-5.0, -10.0, -15.0])
    def test_p_constant_along_ray(self, user_angle):
        c0 = 1500.0
        env = _const_c_env(c0=c0)
        ray = shoot_ray(
            200.0,
            0.0,
            user_angle,
            30e3,
            60,
            env,
            rtol=1e-9,
            flatearth=False,
            debug=False,
        )
        assert ray is not None, "shoot_ray returned None unexpectedly"
        # |p| should be constant; sign may flip at boundary reflections
        abs_p = np.abs(ray.p)
        p_std = np.std(abs_p)
        p_mean = np.mean(abs_p)
        assert p_std / p_mean < 1e-5, (
            f"|p| not constant in constant-c medium: std/mean = {p_std / p_mean:.2e}"
        )


# ---------------------------------------------------------------------------
# B.  Constant sound speed — straight-line rays
# ---------------------------------------------------------------------------


class TestConstantSSPStraightLine:
    """
    In a homogeneous medium the ray paths are straight lines.
    Analytical travel time: t = R / (c · cos θ)
    Analytical final depth:  z = z0 + R · tan θ  (positive downward, ODE convention)
    Stored convention:        ray.z = -(ODE z)
    """

    def test_travel_time_analytical(self):
        c0 = 1500.0
        user_angle = -10.0  # downward
        theta_ode = abs(user_angle)  # internal ODE angle (degrees)
        z0 = 200.0  # source depth [m]
        R = 20e3  # receiver range [m]
        env = _const_c_env(c0=c0, r_max=R + 1e3)

        ray = shoot_ray(
            z0, 0.0, user_angle, R, 50, env, rtol=1e-9, flatearth=False, debug=False
        )
        assert ray is not None

        t_analytical = R / (c0 * np.cos(np.radians(theta_ode)))
        assert abs(ray.t[-1] - t_analytical) / t_analytical < 1e-3

    def test_final_depth_analytical(self):
        c0 = 1500.0
        user_angle = -10.0
        theta_ode = abs(user_angle)
        z0 = 200.0
        R = 20e3
        env = _const_c_env(c0=c0, r_max=R + 1e3)

        ray = shoot_ray(
            z0, 0.0, user_angle, R, 50, env, rtol=1e-9, flatearth=False, debug=False
        )
        assert ray is not None

        z_ode_end = z0 + R * np.tan(np.radians(theta_ode))
        z_expected = -z_ode_end  # stored sign convention
        assert abs(ray.z[-1] - z_expected) / abs(z_expected) < 1e-3

    def test_p_constant_in_const_c(self):
        c0 = 1500.0
        user_angle = -10.0
        theta_ode = abs(user_angle)
        z0 = 200.0
        R = 20e3
        env = _const_c_env(c0=c0, r_max=R + 1e3)

        ray = shoot_ray(
            z0, 0.0, user_angle, R, 50, env, rtol=1e-9, flatearth=False, debug=False
        )
        assert ray is not None

        p_expected = -np.sin(np.radians(theta_ode)) / c0  # stored sign
        np.testing.assert_allclose(
            ray.p,
            p_expected,
            rtol=1e-5,
            atol=0,
            err_msg="p not constant in homogeneous medium",
        )


# ---------------------------------------------------------------------------
# C.  Linear gradient — turning depth
# ---------------------------------------------------------------------------


class TestLinearGradientTurningDepth:
    """
    For c(z) = c0 + g·z the Hamiltonian is conserved:
        H = sqrt(1/c(z)² - p_ode²) = sqrt(1/c_source² - p0²)
    At the turning point (ray horizontal, dz/dx = 0) we have p_ode = 0, so:
        c(z_turn) = 1 / sqrt(1/c_source² - p0²)
    where p0 = sin(θ_ode) / c_source.

    Substituting: c_source = c0 + g·z_source, p0 = sin(θ)/c_source
        c(z_turn) = c_source / cos(θ)
        z_turn    = (c_source/cos(θ) − c0) / g
    """

    C0 = 1500.0
    G = 0.05  # m/s/m
    Z_SRC = 200.0  # source depth [m]
    THETA = 20.0  # degrees downward (user passes -20)

    def _z_turn_analytical(self):
        c_source = self.C0 + self.G * self.Z_SRC
        return (c_source / np.cos(np.radians(self.THETA)) - self.C0) / self.G

    def test_turning_depth_approx(self):
        z_turn = self._z_turn_analytical()
        env = _linear_gradient_env(c0=self.C0, g=self.G)

        ray = shoot_ray(
            self.Z_SRC,
            0.0,
            -self.THETA,
            80e3,
            400,
            env,
            rtol=1e-9,
            flatearth=False,
            debug=False,
        )
        assert ray is not None

        # ray.z uses sign convention: negative = deep
        z_turn_numerical = -np.min(ray.z)  # max depth reached
        assert abs(z_turn_numerical - z_turn) < 50.0, (
            f"Turning depth: expected {z_turn:.1f} m, got {z_turn_numerical:.1f} m"
        )

    def test_hamiltonian_conserved_linear_gradient(self):
        """The Hamiltonian H = sqrt(1/c(z)² − p_ode²) is conserved."""
        env = _linear_gradient_env(c0=self.C0, g=self.G)

        ray = shoot_ray(
            self.Z_SRC,
            0.0,
            -self.THETA,
            80e3,
            400,
            env,
            rtol=1e-9,
            flatearth=False,
            debug=False,
        )
        assert ray is not None

        z_ode = -ray.z  # positive depth (ODE convention)
        p_ode = -ray.p  # positive for downward ray
        c_along = self.C0 + self.G * z_ode

        H = np.sqrt(1.0 / c_along**2 - p_ode**2)
        H_std = np.std(H)
        H_mean = np.mean(H)
        assert H_std / H_mean < 1e-4, (
            f"Hamiltonian not conserved: std/mean = {H_std / H_mean:.2e}"
        )


# ---------------------------------------------------------------------------
# D.  Hamiltonian conservation in range-independent Munk profile
# ---------------------------------------------------------------------------


class TestMunkHamiltonianConservation:
    """
    In any range-independent environment the Hamiltonian
        H = sqrt(1/c(z)² − p_ode²)
    is an exact invariant of the ray equations.  Numerical integration
    should preserve it to within ODE tolerance.
    """

    @pytest.mark.parametrize("user_angle", [-5.0, -10.0, -15.0])
    def test_hamiltonian_conserved_munk(self, user_angle):
        env = _munk_env(r_max=100e3)
        z_src = 1000.0  # below SOFAR axis — ray stays in the water column

        ray = shoot_ray(
            z_src,
            0.0,
            user_angle,
            100e3,
            200,
            env,
            rtol=1e-9,
            flatearth=False,
            debug=False,
        )
        assert ray is not None, "shoot_ray returned None; ray may have exited domain"

        z_ode = -ray.z
        p_ode = -ray.p
        c_along = munk_ssp(z_ode)

        arg = 1.0 / c_along**2 - p_ode**2
        # Clamp small negatives from floating-point near turning point
        arg = np.clip(arg, 0.0, None)
        H = np.sqrt(arg)

        # Exclude points at/near the turning point where H → 0
        mask = H > 1e-6 / 1500.0
        if mask.sum() < 5:
            pytest.skip("Too few valid points away from turning point")

        H_valid = H[mask]
        H_std = np.std(H_valid)
        H_mean = np.mean(H_valid)
        assert H_std / H_mean < 1e-3, (
            f"Hamiltonian not conserved in Munk profile: std/mean = {H_std / H_mean:.2e}"
        )


# ---------------------------------------------------------------------------
# E.  Regression / golden-file tests
# ---------------------------------------------------------------------------


def _regenerate_fixture():
    """Run shoot_rays and save regression fixture. Call manually to regenerate."""
    env = _munk_env(r_max=50e3, nr=30, nz=400)
    angles = [-8.0, -4.0, 0.0, 4.0, 8.0]
    rf = shoot_rays(
        1300.0, 0.0, angles, 50e3, 50, env, n_processes=1, debug=False, flatearth=False
    )
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        FIXTURE_DIR / "munk_regression.npz",
        ts=rf.ts,
        zs=rf.zs,
        ps=rf.ps,
        n_botts=rf.n_botts,
        n_surfs=rf.n_surfs,
        thetas=rf.thetas,
    )
    return rf


class TestMunkRegression:
    """
    Golden-file regression: compare shoot_rays output against a saved fixture.

    To regenerate the fixture (e.g., after intentional physics changes):
        python -c "from tests.test_physics import _regenerate_fixture; _regenerate_fixture()"
    or run pytest with --regenerate-physics flag.
    """

    FIXTURE = FIXTURE_DIR / "munk_regression.npz"
    ANGLES = [-8.0, -4.0, 0.0, 4.0, 8.0]
    # Results drift slightly between CPUs (Numba fastmath + adaptive steps).
    # Measured drift vs. this fixture: CI runner dt 3.5e-6 s; local rebuilds
    # (several Numba CPU targets) dt <= 3.3e-6 s, dz <= 0.03 m, dp <= 1.5e-9 s/m.
    # ps is O(1e-4) s/m, so its tolerance must be absolute and small.
    TOLS = dict(t=2e-5, z=0.1, p=1e-8, angle=1e-3, z_eigenray=1.0)

    def _run_rays(self):
        env = _munk_env(r_max=50e3, nr=30, nz=400)
        return shoot_rays(
            1300.0,
            0.0,
            self.ANGLES,
            50e3,
            50,
            env,
            n_processes=1,
            debug=False,
            flatearth=False,
        )

    def test_regression(self, request):
        regenerate = request.config.getoption("--regenerate-physics", default=False)
        if regenerate or not self.FIXTURE.exists():
            rf = self._run_rays()
            self.FIXTURE.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                self.FIXTURE,
                ts=rf.ts,
                zs=rf.zs,
                ps=rf.ps,
                n_botts=rf.n_botts,
                n_surfs=rf.n_surfs,
                thetas=rf.thetas,
            )
            if regenerate:
                pytest.skip("Fixture regenerated; skipping comparison")
            # First-run: fixture just created, nothing to compare
            return

        ref = np.load(self.FIXTURE)
        rf = self._run_rays()

        outputs = {k: getattr(rf, k) for k in ref.files}
        _assert_matches_fixture(outputs, ref, self.TOLS)


def _range_dependent_env():
    """Munk profile plus a range-periodic perturbation, over a sloping bottom."""
    z = np.linspace(0.0, 5000.0, 251)
    r = np.linspace(0.0, 40e3, 41)
    dc = 3.0 * np.sin(2 * np.pi * r / 20e3)[:, None] * np.exp(-z / 1000.0)[None, :]
    c_2d = munk_ssp(z)[None, :] + dc
    ssp = xr.DataArray(c_2d, dims=["range", "depth"], coords={"range": r, "depth": z})
    bathy = xr.DataArray(
        4500.0 - 500.0 * r / r.max(), dims=["range"], coords={"range": r}
    )
    return OceanEnvironment2D(
        sound_speed=ssp, bathymetry=bathy, flat_earth_transform=False
    )


class TestPipelineRegression:
    """
    Golden-file regression for the code paths TestMunkRegression does not reach:
    the multiprocessing branch of shoot_rays (>= 70 rays), a single shoot_ray,
    RayFan indexing / slicing / concatenation, and find_eigenrays, in a
    range-dependent environment with bottom interaction.

    The fixture was verified bit-for-bit identical to the output of the code
    before the benchmark branch (which added Ray.nfev to these paths).
    Regenerate with ``pytest --regenerate-physics`` after intentional physics changes.
    """

    FIXTURE = FIXTURE_DIR / "pipeline_regression.npz"
    SOURCE_DEPTH = 1000.0
    RECEIVER_RANGE = 40e3
    NUM_RANGE_SAVE = 100
    ANGLES = np.linspace(-14.0, 14.0, 80)
    RECEIVER_DEPTHS = [800.0, 2000.0]
    FAN_KEYS = ("thetas", "rs", "ts", "zs", "ps", "n_botts", "n_surfs")
    EIG_KEYS = ("ts", "zs", "ps", "launch_angles", "received_angles", "n_botts", "n_surfs")
    # Bottom interaction in a range-dependent field amplifies CPU-level rounding
    # differences more than the Munk case. Measured drift vs. this fixture: CI
    # runner dt 2.3e-5 s; Numba "generic" target dt 3.2e-5 s, dz 0.20 m,
    # dp 1.8e-8 s/m, eigenray angles 5e-4 deg. Eigenray depths are only
    # converged to find_eigenrays' ztol=1 m.
    TOLS = dict(t=1e-4, z=1.0, p=1e-7, angle=3e-3, z_eigenray=1.0)

    @pytest.fixture(scope="class")
    def outputs(self):
        env = _range_dependent_env()
        common = dict(debug=False, flatearth=False)
        out = {}

        ray = shoot_ray(
            self.SOURCE_DEPTH, 0.0, 7.0, self.RECEIVER_RANGE, self.NUM_RANGE_SAVE, env,
            **common,
        )
        for k in ("r", "t", "z", "p", "n_bottom", "n_surface"):
            out[f"single_{k}"] = np.asarray(getattr(ray, k))

        fan = shoot_rays(
            self.SOURCE_DEPTH, 0.0, self.ANGLES, self.RECEIVER_RANGE,
            self.NUM_RANGE_SAVE, env, n_processes=2, **common,
        )
        assert len(self.ANGLES) >= 70, "must exercise the multiprocessing branch"
        for name, rf in (
            ("fan", fan),
            ("slice", fan[10:40:3]),
            ("add", fan[0:5] + fan[60:70]),
        ):
            for k in self.FAN_KEYS:
                out[f"{name}_{k}"] = np.asarray(getattr(rf, k))
        out["index_z"] = fan[17].z

        from pygenray.eigenrays import find_eigenrays

        eig = find_eigenrays(
            fan, self.RECEIVER_DEPTHS, self.SOURCE_DEPTH, 0.0, self.RECEIVER_RANGE,
            self.NUM_RANGE_SAVE, env, num_workers=2, **common,
        )
        for i in range(len(self.RECEIVER_DEPTHS)):
            for k in self.EIG_KEYS:
                out[f"eig{i}_{k}"] = np.asarray(getattr(eig, k)[i])
        return out

    def test_regression(self, request, outputs):
        regenerate = request.config.getoption("--regenerate-physics", default=False)
        if regenerate or not self.FIXTURE.exists():
            self.FIXTURE.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.FIXTURE, **outputs)
            pytest.skip("Fixture (re)generated; skipping comparison")

        _assert_matches_fixture(outputs, np.load(self.FIXTURE), self.TOLS)


# ---------------------------------------------------------------------------
# F.  Near-vertical ray — regression for ZeroDivisionError in derivsrd
# ---------------------------------------------------------------------------


class TestNearVerticalRay:
    """
    Shooting a ray at or near 90° causes pz = sin(θ)/c ≈ 1/c, making
    1 - c²·pz² → 0 in derivsrd. The vertical_ray event terminates
    integration, but scipy evaluates derivsrd at RK intermediate stages
    before checking events.  These tests verify no ZeroDivisionError is raised.
    """

    def test_near_vertical_no_crash(self):
        """A ray launched at 89.9° (user: -89.9) must not raise ZeroDivisionError."""
        env = _const_c_env(c0=1500.0, z_max=5000.0, r_max=100e3, bathy_depth=4500.0)
        try:
            shoot_ray(
                200.0,
                0.0,
                -89.9,
                10e3,
                50,
                env,
                rtol=1e-6,
                flatearth=False,
                debug=False,
            )
        except ZeroDivisionError:
            pytest.fail("ZeroDivisionError raised for near-vertical ray (θ ≈ 89.9°)")

    def test_exactly_vertical_no_crash(self):
        """A ray launched at exactly 90° must not raise ZeroDivisionError."""
        env = _const_c_env(c0=1500.0, z_max=5000.0, r_max=100e3, bathy_depth=4500.0)
        try:
            shoot_ray(
                200.0,
                0.0,
                -90.0,
                10e3,
                50,
                env,
                rtol=1e-6,
                flatearth=False,
                debug=False,
            )
        except ZeroDivisionError:
            pytest.fail("ZeroDivisionError raised for exactly vertical ray (θ = 90°)")

    @pytest.mark.parametrize("angle", [-85.0, -87.0, -89.0, -89.9, -90.0])
    def test_steep_rays_no_crash(self, angle):
        """Steep rays near-vertical must not crash regardless of launch angle."""
        env = _munk_env(r_max=50e3)
        try:
            shoot_ray(
                1000.0,
                0.0,
                angle,
                10e3,
                50,
                env,
                rtol=1e-6,
                flatearth=False,
                debug=False,
            )
        except ZeroDivisionError:
            pytest.fail(f"ZeroDivisionError raised for steep ray at θ = {angle}°")


# ---------------------------------------------------------------------------
# G.  Backwards shooting (source_range > receiver_range)
# ---------------------------------------------------------------------------


class TestBackwardsShooting:
    """
    `shoot_ray`/`shoot_rays` mirror the environment about the range axis
    when source_range > receiver_range, then un-mirror the result. These
    tests check that the endpoints/physics of a backwards shot are correct,
    and that a backwards shot matches the equivalent shot in a manually
    mirrored environment (the ground truth for what "backwards" should mean).
    """

    def test_endpoints_and_p_constant(self):
        """Backwards shot in a constant-c medium: endpoints exact, |p| constant."""
        c0 = 1500.0
        env = _const_c_env(c0=c0)
        ray = shoot_ray(
            200.0, 30e3, -10.0, 0.0, 60, env, rtol=1e-9, flatearth=False, debug=False
        )
        assert ray is not None
        assert ray.r[0] == 30e3
        assert ray.r[-1] == 0.0

        abs_p = np.abs(ray.p)
        assert np.std(abs_p) / np.mean(abs_p) < 1e-5

    def test_matches_manually_mirrored_environment(self):
        """
        A backwards shot in `env` must match a forward shot over the same
        launch angle in an environment whose sound speed and bathymetry
        have been manually mirrored about the range axis. This is the
        ground-truth definition of "backwards" and exercises a case with
        both bottom and surface bounces.
        """
        z = np.linspace(0.0, 6000.0, 400)
        r = np.linspace(0.0, 100e3, 80)
        # range-dependent perturbation so mirroring is non-trivial
        c_2d = np.array([munk_ssp(z, sofar_depth=1300 + 0.01 * ri) for ri in r])
        bathy_vals = np.linspace(4500.0, 4900.0, len(r))

        ssp = xr.DataArray(
            c_2d, dims=["range", "depth"], coords={"range": r, "depth": z}
        )
        bathy = xr.DataArray(bathy_vals, dims=["range"], coords={"range": r})
        env = OceanEnvironment2D(
            sound_speed=ssp, bathymetry=bathy, flat_earth_transform=False
        )

        ssp_m = xr.DataArray(
            c_2d[::-1, :], dims=["range", "depth"], coords={"range": r, "depth": z}
        )
        bathy_m = xr.DataArray(bathy_vals[::-1], dims=["range"], coords={"range": r})
        env_m = OceanEnvironment2D(
            sound_speed=ssp_m, bathymetry=bathy_m, flat_earth_transform=False
        )

        source_range, receiver_range = 60e3, 10e3
        angle = -15.0

        ray_bwd = shoot_ray(
            200.0,
            source_range,
            angle,
            receiver_range,
            80,
            env,
            rtol=1e-9,
            flatearth=False,
            debug=False,
        )
        ray_fwd_mirrored = shoot_ray(
            200.0,
            100e3 - source_range,
            angle,
            100e3 - receiver_range,
            80,
            env_m,
            rtol=1e-9,
            flatearth=False,
            debug=False,
        )
        assert ray_bwd is not None
        assert ray_fwd_mirrored is not None
        # exercise the bounce-counting path, otherwise this test is too easy
        assert (ray_bwd.n_bottom, ray_bwd.n_surface) == (
            ray_fwd_mirrored.n_bottom,
            ray_fwd_mirrored.n_surface,
        )
        assert (ray_bwd.n_bottom + ray_bwd.n_surface) > 0

        np.testing.assert_allclose(ray_bwd.z, ray_fwd_mirrored.z, rtol=1e-4, atol=1e-2)
        np.testing.assert_allclose(ray_bwd.t, ray_fwd_mirrored.t, rtol=1e-4, atol=1e-6)

    def test_shoot_rays_backwards_matches_shoot_ray(self):
        """shoot_rays() (multiprocessing branch) must agree with shoot_ray()
        for backwards shots."""
        env = _munk_env(r_max=50e3)
        angles = np.linspace(-15.0, 15.0, 80)  # >70 triggers multiprocessing

        rf = shoot_rays(
            200.0, 40e3, angles, 5e3, 60, env, rtol=1e-9, flatearth=False, debug=False
        )
        assert len(rf) == len(angles)
        assert np.allclose(rf.rs[:, 0], 40e3)
        assert np.allclose(rf.rs[:, -1], 5e3)

        idx = np.argmin(np.abs(rf.thetas - 7.0))
        single = shoot_ray(
            200.0,
            40e3,
            rf.thetas[idx],
            5e3,
            60,
            env,
            rtol=1e-9,
            flatearth=False,
            debug=False,
        )
        assert single is not None
        np.testing.assert_allclose(rf.zs[idx], single.z, atol=1e-6)


# ---------------------------------------------------------------------------
# H.  Launch-angle sign convention: serial vs multiprocessing shoot_rays()
# ---------------------------------------------------------------------------


class TestShootRaysLaunchAngleSign:
    """
    shoot_rays() has a serial branch (< 70 rays) and a multiprocessing branch
    (>= 70 rays). Both must launch rays in the user-facing convention
    (positive launch angle = toward the surface) and report the same angle
    in RayFan.thetas. Regression for a double sign flip in the serial branch
    that launched rays in the mirrored direction while still labelling them
    with the requested angle.
    """

    SOURCE_DEPTH = 1000.0
    # asymmetric so a mirrored (theta -> -theta) launch cannot match by chance
    SERIAL_ANGLES = [7.0, -3.0]
    N_SAVE = 31
    KW = dict(debug=False, flatearth=False)

    @staticmethod
    def _ranges(direction):
        return (0.0, 20e3) if direction == "forward" else (20e3, 0.0)

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_serial_matches_multiprocessing(self, direction):
        env = _munk_env(r_max=20e3, nr=20, nz=400)
        src_r, rec_r = self._ranges(direction)

        serial = shoot_rays(
            self.SOURCE_DEPTH, src_r, self.SERIAL_ANGLES, rec_r, self.N_SAVE, env,
            **self.KW,
        )
        pool_angles = np.concatenate(
            [self.SERIAL_ANGLES, np.linspace(-15.0, 15.0, 68)]
        )
        assert len(pool_angles) >= 70  # multiprocessing branch
        pool = shoot_rays(
            self.SOURCE_DEPTH, src_r, pool_angles, rec_r, self.N_SAVE, env,
            n_processes=2, **self.KW,
        )

        assert len(serial) == len(self.SERIAL_ANGLES)
        assert len(pool) == len(pool_angles)
        np.testing.assert_array_equal(serial.thetas, self.SERIAL_ANGLES)
        np.testing.assert_array_equal(pool.thetas[:2], self.SERIAL_ANGLES)

        np.testing.assert_allclose(serial.zs, pool.zs[:2], rtol=0, atol=1e-9)
        np.testing.assert_allclose(serial.ts, pool.ts[:2], rtol=0, atol=1e-12)
        np.testing.assert_allclose(serial.rs, pool.rs[:2], rtol=0, atol=1e-9)

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_serial_matches_shoot_ray(self, direction):
        env = _munk_env(r_max=20e3, nr=20, nz=400)
        src_r, rec_r = self._ranges(direction)
        theta = 10.0

        fan = shoot_rays(
            self.SOURCE_DEPTH, src_r, [theta], rec_r, self.N_SAVE, env, **self.KW
        )
        single = shoot_ray(
            self.SOURCE_DEPTH, src_r, theta, rec_r, self.N_SAVE, env, **self.KW
        )
        assert single is not None
        assert fan.thetas[0] == theta
        np.testing.assert_allclose(fan.zs[0], single.z, rtol=0, atol=1e-9)
        np.testing.assert_allclose(fan.ts[0], single.t, rtol=0, atol=1e-12)

    @pytest.mark.parametrize("theta", [10.0, -10.0])
    def test_positive_angle_goes_toward_surface(self, theta):
        """Ray.z is stored as -depth, so shallower means larger z."""
        env = _munk_env(r_max=20e3, nr=20, nz=400)
        fan = shoot_rays(
            self.SOURCE_DEPTH, 0.0, [theta], 20e3, 21, env, **self.KW
        )
        depth_1km = -fan.zs[0, 1]  # range grid spacing is 1 km
        if theta > 0:
            assert depth_1km < self.SOURCE_DEPTH
        else:
            assert depth_1km > self.SOURCE_DEPTH


class TestFindEigenraysSmallFan:
    """
    find_eigenrays() brackets on RayFan.thetas and re-shoots with shoot_ray(),
    so a fan from the serial shoot_rays() branch must give the same eigenrays
    as one from the multiprocessing branch.
    """

    def test_serial_fan_matches_multiprocessing_fan(self):
        from pygenray.eigenrays import find_eigenrays

        env = _munk_env(r_max=30e3, nr=20, nz=400)
        kw = dict(debug=False, flatearth=False)
        src_d, rec_r, n_save = 1000.0, 30e3, 31
        receiver_depths = [2500.0, 1800.0]

        fans = {
            "serial": shoot_rays(
                src_d, 0.0, np.linspace(-11.0, 13.0, 25), rec_r, n_save, env, **kw
            ),
            "pool": shoot_rays(
                src_d, 0.0, np.linspace(-11.0, 13.0, 73), rec_r, n_save, env,
                n_processes=2, **kw,
            ),
        }
        erays = {
            name: find_eigenrays(
                fan, receiver_depths, src_d, 0.0, rec_r, n_save, env,
                ztol=0.1, num_workers=2, **kw,
            )
            for name, fan in fans.items()
        }

        for ridx, rd in enumerate(receiver_depths):
            s, p = erays["serial"], erays["pool"]
            assert s.num_eigenrays_found[ridx] == p.num_eigenrays_found[ridx] == 2
            so = np.argsort(s.launch_angles[ridx])
            po = np.argsort(p.launch_angles[ridx])
            # one upward- and one downward-launched eigenray for each depth
            assert np.sign(s.launch_angles[ridx][so]).tolist() == [-1, 1]
            np.testing.assert_allclose(
                s.launch_angles[ridx][so], p.launch_angles[ridx][po], atol=5e-3
            )
            np.testing.assert_allclose(
                s.ts[ridx][so, -1], p.ts[ridx][po, -1], atol=1e-5
            )
            np.testing.assert_allclose(-s.zs[ridx][:, -1], rd, atol=0.1)

            # reported launch angles are user-facing: re-shooting reproduces them
            for k in range(len(s.launch_angles[ridx])):
                ray = shoot_ray(
                    src_d, 0.0, s.launch_angles[ridx][k], rec_r, n_save, env, **kw
                )
                np.testing.assert_allclose(ray.z, s.zs[ridx][k], atol=1e-6)
