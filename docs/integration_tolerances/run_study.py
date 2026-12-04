"""
Integration-tolerance study: accuracy vs cost of the ray integrator at 150 km.

For three 150 km environments, a set of small ray fans is traced with a range of
(rtol, atol) settings and compared against a high-accuracy reference (DOP853,
rtol = 1e-13). For every ray it records the end time, end depth and end ray
parameter at the receiver range, the bounce counts, the number of right-hand-side
evaluations (nfev) and the wall time.

Run from the repository root:

    uv run python docs/integration_tolerances/run_study.py [--workers 24] [--quick]

Writes ``docs/integration_tolerances/results/rays.csv.gz`` (one row per traced ray) and
``docs/integration_tolerances/results/meta.json``. Figures and summary tables are made by
``make_figures.py``.
"""

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import scipy.integrate
import xarray as xr

HERE = pathlib.Path(__file__).parent
RESULTS = HERE / "results"
GM_CACHE = RESULTS / "gm_field_150km.npz"

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
R_MAX = 150e3  # receiver range [m]
SOURCE_DEPTH = 1000.0  # [m]
BOTTOM_DEPTH = 4800.0  # [m] flat-bottom environments
# fan centres [deg, positive = toward surface] and offsets within each fan [deg]
CENTRES = np.array([-16.0, -12.0, -8.0, -4.0, 4.0, 8.0, 12.0, 16.0])
OFFSETS = np.linspace(-1e-3, 1e-3, 9)

# ---------------------------------------------------------------------------
# Tolerance configurations
# ---------------------------------------------------------------------------
# atol is ordered [travel time (s), depth (m), ray parameter (s/m)]
SCALE = np.array([100.0, 1000.0, 1e-4])  # typical magnitude of [t, z, p]


def _configs():
    cfgs = []

    def add(family, label, rtol, atol, method="RK45"):
        cfgs.append(
            dict(family=family, label=label, rtol=rtol, atol=tuple(map(float, atol)), method=method)
        )

    # A: today's behaviour: scalar atol = 1e-6 (scipy default), sweep rtol
    for r in [1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12]:
        add("A: scalar atol=1e-6, vary rtol", f"rtol={r:.0e}", r, (1e-6, 1e-6, 1e-6))
    # B: rtol = 1e-9 (default), tighten atol on the ray parameter only
    for ap in [1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15]:
        add("B: rtol=1e-9, vary atol_p", f"atol_p={ap:.0e}", 1e-9, (1e-6, 1e-6, ap))
    # C: atol scaled to each variable's magnitude, atol = rtol * SCALE, sweep rtol
    for r in [1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12]:
        add("C: atol = rtol x [100 s, 1000 m, 1e-4 s/m]", f"rtol={r:.0e}", r, r * SCALE)
    # D: does atol_t matter? (rtol = 1e-9, atol_p = 1e-13)
    for at in [1e-3, 1e-9, 1e-12]:
        add("D: rtol=1e-9, atol_p=1e-13, vary atol_t", f"atol_t={at:.0e}", 1e-9, (at, 1e-6, 1e-13))
    # E: does atol_z matter? (rtol = 1e-9, atol_p = 1e-13)
    for az in [1e-3, 1e-9]:
        add("E: rtol=1e-9, atol_p=1e-13, vary atol_z", f"atol_z={az:.0e}", 1e-9, (1e-6, az, 1e-13))
    return cfgs


REFERENCE = dict(
    family="reference", label="DOP853 rtol=1e-13", rtol=1e-13,
    atol=(1e-12, 1e-12, 1e-19), method="DOP853",
)
REFERENCE_CHECK = dict(
    family="reference check", label="DOP853 rtol=1e-12", rtol=1e-12,
    atol=(1e-11, 1e-11, 1e-18), method="DOP853",
)


# ---------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------
def _gm_field():
    """Munk + GM sound speed on a 0-150 km grid (cached; same GM81 parameters and
    seed as the packaged benchmark field, extended to 150 km)."""
    from pygenray.benchmark.gm_field import generate_gm_field
    from pygenray.environment import munk_ssp

    if not GM_CACHE.exists():
        RESULTS.mkdir(parents=True, exist_ok=True)
        out = generate_gm_field(r_max=R_MAX)
        r, z, dc = out[0], out[1], out[2]
        np.savez_compressed(GM_CACHE, r=r, z=z, dc=dc.astype(np.float32))
    d = np.load(GM_CACHE)
    return d["r"], d["z"], munk_ssp(d["z"])[None, :] + d["dc"].astype(float)


def build_environments():
    from pygenray.environment import OceanEnvironment2D, munk_ssp

    envs = {}

    def da_c(c, r, z):
        return xr.DataArray(c, dims=["range", "depth"], coords={"range": r, "depth": z})

    def da_b(b, r):
        return xr.DataArray(b, dims=["range"], coords={"range": r})

    r_flat = np.linspace(0.0, R_MAX, 16)
    flat = da_b(np.full(len(r_flat), BOTTOM_DEPTH), r_flat)

    # munk: range-independent Munk profile, flat bottom
    z = np.linspace(0.0, 5000.0, 1001)
    r = np.linspace(0.0, R_MAX, 16)
    envs["munk"] = OceanEnvironment2D(
        sound_speed=da_c(np.outer(np.ones(len(r)), munk_ssp(z)), r, z), bathymetry=flat
    )

    # gm: Munk + GM internal waves, flat bottom
    r_gm, z_gm, c_gm = _gm_field()
    envs["gm"] = OceanEnvironment2D(sound_speed=da_c(c_gm, r_gm, z_gm), bathymetry=flat)

    # gm_bathy: Munk + GM, variable bathymetry on a 25 m grid: a gentle shoaling
    # (4800 -> 4300 m) plus a few km-scale undulations (deterministic)
    rb = np.arange(0.0, R_MAX + 1.0, 25.0)
    rng = np.random.default_rng(20261204)
    bathy = BOTTOM_DEPTH - 500.0 * rb / R_MAX
    for wl in [3e3, 7e3, 13e3, 29e3]:
        bathy += 40.0 * (wl / 29e3) ** 0.5 * np.sin(2 * np.pi * rb / wl + rng.uniform(0, 2 * np.pi))
    envs["gm_bathy"] = OceanEnvironment2D(sound_speed=da_c(c_gm, r_gm, z_gm), bathymetry=da_b(bathy, rb))
    return envs


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
_W = {}


def _patched_solve_ivp(*args, **kwargs):
    kwargs["method"] = _W["method"]
    return _W["orig_solve_ivp"](*args, **kwargs)


def _init_worker():
    import pygenray.launch_rays as lr

    envs = build_environments()
    _W["arrays"] = {k: lr._unpack_envi(e) for k, e in envs.items()}
    _W["orig_solve_ivp"] = scipy.integrate.solve_ivp
    _W["method"] = "RK45"
    # _shoot_ray_segment calls scipy.integrate.solve_ivp; route the method through
    lr.scipy.integrate.solve_ivp = _patched_solve_ivp
    _W["lr"] = lr


def _trace(task):
    """Trace one ray. ``task`` = (env name, config dict, launch angle [deg])."""
    import pygenray as pr

    env, cfg, angle = task
    lr = _W["lr"]
    cin, cpin, rin, zin, depths, depth_ranges, bottom_angles = _W["arrays"][env]
    _W["method"] = cfg["method"]
    theta = -angle  # internal sign convention (see shoot_ray)
    c = pr.bilinear_interp(0.0, SOURCE_DEPTH, rin, zin, cin)
    y0 = np.array([0.0, SOURCE_DEPTH, np.sin(np.radians(theta)) / c])
    t0 = time.perf_counter()
    sols, full_ray, n_b, n_s = lr._shoot_ray_array(
        y0, SOURCE_DEPTH, 0.0, R_MAX, cin, cpin, rin, zin, depths, depth_ranges,
        bottom_angles, cfg["rtol"], True, False, atol=cfg["atol"],
    )
    wall = time.perf_counter() - t0
    row = dict(env=env, family=cfg["family"], label=cfg["label"], rtol=cfg["rtol"],
               atol_t=cfg["atol"][0], atol_z=cfg["atol"][1], atol_p=cfg["atol"][2],
               method=cfg["method"], angle=angle, wall=wall)
    if full_ray is None:
        row.update(ok=False)
        return row
    yend = sols[-1].y[:, -1]
    row.update(ok=True, r_end=sols[-1].t[-1], t_end=yend[0], z_end=yend[1], p_end=yend[2],
               n_bottom=n_b, n_surface=n_s, nfev=int(sum(s.nfev for s in sols)),
               nsteps=int(sum(len(s.t) - 1 for s in sols)))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--quick", action="store_true", help="2 fans, 3 rays each (smoke test)")
    args = ap.parse_args()

    global CENTRES, OFFSETS
    if args.quick:
        CENTRES, OFFSETS = CENTRES[[2, 5]], OFFSETS[[0, 4, 8]]

    RESULTS.mkdir(parents=True, exist_ok=True)
    _gm_field()  # build cache once before the pool starts

    angles = (CENTRES[:, None] + OFFSETS[None, :]).ravel()
    cfgs = [REFERENCE, REFERENCE_CHECK] + _configs()
    envs = ["munk", "gm", "gm_bathy"]
    tasks = [(e, c, float(a)) for e in envs for c in cfgs for a in angles]
    # longest tasks first for load balance
    tasks.sort(key=lambda t: t[1]["method"] != "DOP853")
    print(f"{len(tasks)} rays, {args.workers} workers", flush=True)

    t0 = time.time()
    rows = []
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker) as pool:
        for k, row in enumerate(pool.imap_unordered(_trace, tasks, chunksize=4)):
            rows.append(row)
            if (k + 1) % 500 == 0:
                print(f"  {k + 1}/{len(tasks)}  {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "rays.csv.gz", index=False)

    # serial wall-time calibration: seconds per RHS evaluation, per environment,
    # measured in this (single) process so pool contention does not enter
    _init_worker()
    calib = {}
    for env in envs:
        cfg = dict(family="calib", label="calib", rtol=1e-9, atol=(1e-6, 1e-6, 1e-13), method="RK45")
        _trace((env, cfg, 8.0))  # warm-up / JIT
        rs = [_trace((env, cfg, float(a))) for a in CENTRES]
        calib[env] = float(sum(r["wall"] for r in rs if r["ok"]) / sum(r["nfev"] for r in rs if r["ok"]))

    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, cwd=HERE).stdout.strip()

    meta = dict(
        r_max=R_MAX, source_depth=SOURCE_DEPTH, centres=CENTRES.tolist(), offsets=OFFSETS.tolist(),
        reference=REFERENCE, reference_check=REFERENCE_CHECK, seconds_per_nfev=calib,
        workers=args.workers, elapsed_s=time.time() - t0, loadavg=os.getloadavg(),
        cpu=platform.processor() or platform.machine(), git_commit=git("rev-parse", "HEAD"),
        date=time.strftime("%Y-%m-%d"),
    )
    (RESULTS / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done in {time.time() - t0:.0f} s; seconds/nfev = {calib}")


if __name__ == "__main__":
    main()
