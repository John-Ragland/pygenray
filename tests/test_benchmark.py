"""
Tests for the benchmark harness (``pygenray --benchmark``) and the integrator
work counter (``Ray.nfev``) it relies on.
"""

import json

import numpy as np
import pytest

import pygenray as pr
from pygenray import cli
from pygenray.benchmark import report
from pygenray.benchmark.environments import build_environment
from pygenray.benchmark.gm_field import GM_DEFAULTS, generate_gm_field, load_gm_field
from pygenray.benchmark.runner import (
    SERIAL,
    BenchmarkConfig,
    default_cpu_counts,
    run_benchmark,
    run_fan,
    summarize_run,
)


@pytest.fixture(scope="module")
def const_env():
    return build_environment("const")


def _tiny_config(**kwargs):
    defaults = dict(
        tiers=("const",),
        cpus=(1, 2),
        repeats=1,
        strong_rays={"const": 8},
        weak_rays_per_cpu=2,
        e2e_rays=80,  # >= 70 so shoot_rays takes its multiprocessing branch
        e2e_receiver_depths=(2000.0,),
    )
    defaults.update(kwargs)
    return BenchmarkConfig(**defaults)


class TestNfev:
    def test_shoot_ray_records_nfev(self, const_env):
        ray = pr.shoot_ray(1000.0, 0.0, 5.0, 100e3, 50, const_env, debug=False)
        assert isinstance(ray.nfev, int) and ray.nfev > 0

    def test_rayfan_propagates_nfev(self, const_env):
        rays = [
            pr.shoot_ray(1000.0, 0.0, a, 100e3, 50, const_env, debug=False)
            for a in (-5.0, 0.0, 5.0)
        ]
        fan = pr.RayFan(rays)
        np.testing.assert_array_equal(fan.nfevs, [r.nfev for r in rays])
        assert fan[1].nfev == rays[1].nfev
        assert list((fan + fan[0:2]).nfevs) == [r.nfev for r in rays + rays[:2]]

    def test_rayfan_without_nfev(self, simple_rayfan):
        assert np.all(np.isnan(simple_rayfan.nfevs))
        assert simple_rayfan[0].nfev is None


class TestGMField:
    def test_small_field_is_deterministic(self):
        kw = dict(r_max=2e3, z_max=500.0, j_max=5, waves_per_mode=50)
        r, z, dc, params = generate_gm_field(**kw)
        assert dc.shape == (len(r), len(z)) == (21, 101)
        assert dc.dtype == np.float32 and np.all(np.isfinite(dc))
        assert np.all(dc[:, 0] == 0)  # rigid lid: sin(0) mode shapes
        np.testing.assert_array_equal(dc, generate_gm_field(**kw)[2])
        assert params["seed"] == GM_DEFAULTS["seed"]

    def test_unknown_parameter_rejected(self):
        with pytest.raises(ValueError):
            generate_gm_field(not_a_param=1)

    def test_packaged_field(self):
        r, z, dc, params = load_gm_field()
        assert dc.shape == (len(r), len(z)) == (1001, 1001)
        assert params == GM_DEFAULTS
        # GM81 sound speed perturbations are O(0.1-1) m/s in the upper ocean
        i_500m = np.argmin(np.abs(z - 500.0))
        assert 0.05 < dc[:, i_500m].std() < 2.0


class TestRunner:
    @pytest.mark.parametrize(
        "n, expected",
        [(1, (1,)), (6, (1, 2, 4, 6)), (64, (1, 2, 4, 8, 16, 32, 64))],
    )
    def test_default_cpu_counts(self, n, expected):
        assert default_cpu_counts(n) == expected

    def test_config_validation(self):
        with pytest.raises(ValueError):
            BenchmarkConfig(tiers=("nope",), cpus=(1,))
        with pytest.raises(ValueError):
            BenchmarkConfig(cpus=(0, 1))
        with pytest.raises(ValueError):
            BenchmarkConfig.for_mode("medium")

    def test_serial_fan_matches_shoot_ray(self, const_env):
        """The benchmark's mirrored fan does the same integration work as shoot_ray."""
        cfg = _tiny_config(num_range_save=50)
        run = run_fan(const_env, 5, SERIAL, cfg)
        angles = np.linspace(-cfg.max_angle, cfg.max_angle, 5)
        expected = [
            pr.shoot_ray(1000.0, 0.0, a, 100e3, 50, const_env, debug=False).nfev
            for a in angles
        ]
        np.testing.assert_array_equal(run["nfev"], expected)

        summary = summarize_run(run)
        assert summary["workers_used"] == 1
        assert summary["load_imbalance"] == pytest.approx(1.0)
        assert 0 < summary["utilization"] <= 1
        assert summary["rhs_eval_us"] > 0

    def test_benchmark_smoke(self, tmp_path):
        logs = []
        results = run_benchmark(_tiny_config(), log=logs.append)
        results["host"] = report.host_info()

        tier = results["tiers"]["const"]
        assert [r["n_processes"] for r in tier["strong"]] == [SERIAL, 1, 2]
        assert tier["strong"][0]["speedup"] == pytest.approx(1.0)
        assert [r["n_rays"] for r in tier["weak"]] == [2, 2, 4]
        assert [r["n_processes"] for r in tier["end_to_end"]] == [1, 2]
        assert all(r["fan_rays"] > 0 for r in tier["end_to_end"])
        assert len(tier["timeline"]["t0"]) == 8

        text = report.format_report(results)
        assert "strong scaling" in text and "end-to-end" in text

        path = report.write_json(results, tmp_path / "results.json")
        assert json.loads(path.read_text())["config"]["cpus"] == [1, 2]
        for fig in report.plot_all(results, tmp_path):
            assert fig.stat().st_size > 0


class TestCLI:
    def test_no_args_prints_help(self, capsys):
        assert cli.main([]) == 0
        assert "--benchmark" in capsys.readouterr().out

    def test_bad_tier_errors(self, capsys):
        assert cli.main(["--benchmark", "--tiers", "nope", "--out", "unused"]) == 2
        assert "Unknown tiers" in capsys.readouterr().err

    def test_bad_cpu_list(self):
        with pytest.raises(SystemExit):
            cli.main(["--benchmark", "--cpus", "1,x"])
