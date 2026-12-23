"""
Tools and methods for calculating eigenrays for specifed receiver depths.
"""

import inspect
import multiprocessing as mp
from functools import partial

import numpy as np
from tqdm import tqdm

import pygenray as pr
from pygenray.launch_rays import (
    _interpolate_ray,
    _mirror_envi_arrays,
    _resolve_atol,
    _shoot_ray_array,
    _unpack_envi,
)

#: Use a process pool only when the total number of brackets (over all receiver
#: depths) exceeds this.
_PARALLEL_THRESHOLD = 5

#: Keyword arguments of :func:`pygenray.shoot_ray` that ``find_eigenrays`` forwards,
#: with their defaults (read from the signature so the two stay in sync).
_SHOOT_RAY_DEFAULTS = {
    name: param.default
    for name, param in inspect.signature(pr.shoot_ray).parameters.items()
    if param.default is not inspect.Parameter.empty
}


def find_eigenrays(
    rays,
    receiver_depths,
    source_depth,
    source_range,
    receiver_range,
    num_range_save,
    environment,
    ztol=1,
    max_iter=20,
    num_workers=None,
    **kwargs,
):
    """
    Given an initial ray fan, find eigenrays with [regula falsi](https://en.wikipedia.org/wiki/Regula_falsi#The_regula_falsi_(false_position)_method) method of root finding.

    Brackets for all receiver depths are collected first and solved together, in a
    single process pool (or serially when there are few brackets). The environment is
    unpacked once and shared with the workers through shared memory.

    Parameters
    ----------
    rays : pr.RayFan
        RayFan object containing sweep of rays to be used for finding eigenrays. Can be computed with `pr.shoot_rays()`.
    receiver_depths : array like
        one dimensional array, or list containing receiver depths
    source_depth : float
        source depth in meters
    source_range : float
        source range in meters
    receiver_range : float
        receiver range in meters
    num_range_save : int
        number of range values to save the ray state at
    environment : pr.OceanEnvironment2D
        OceanEnvironment2D object containing environment parameters for ray tracing.
    ztol : float, optional
        depth tolerance for eigenrays, by default 1 m
    max_iter : int, optional
        maximum number of root finding iterations, default 20
    num_workers : int, optional
        number of workers for parallel processing, by default None (uses all available cores, i.e. `mp.cpu_count()`)
    kwargs : keyword arguments
        additional keyword arguments accepted by `pr.shoot_ray` (``rtol``, ``atol``,
        ``terminate_backwards``, ``debug``, ``flatearth``)

    Returns
    -------
    erays : dict
        dictionary of eigen rays. Key values are values in `receiver_depths`.
    """
    unexpected = set(kwargs) - set(_SHOOT_RAY_DEFAULTS)
    if unexpected:
        raise TypeError(
            f"find_eigenrays() got unexpected keyword argument(s) {sorted(unexpected)}"
        )
    shoot_kwargs = {**_SHOOT_RAY_DEFAULTS, **kwargs}

    erays_dict = {}
    num_eigenrays = {}
    num_eigenrays_found = {}
    failed_eray_theta_brackets = {}

    ## get initial bracketing rays for every receiver depth
    tasks = []
    for rd_idx, receiver_depth in enumerate(receiver_depths):
        # get indices before sign changes
        depth_sign = np.sign(rays.zs[:, -1] + receiver_depth)
        sign_change = np.diff(depth_sign)
        bracket_idxs_start = np.where(sign_change)[0]

        num_eigenrays[receiver_depth] = len(bracket_idxs_start)

        # Get bracket indices
        bracket_idxs = np.column_stack([bracket_idxs_start, bracket_idxs_start + 1])

        # compute regula falsi launch angles
        z1s = rays.zs[bracket_idxs[:, 0].astype(int), -1]
        z2s = rays.zs[bracket_idxs[:, 1].astype(int), -1]

        theta1s = rays.thetas[bracket_idxs[:, 0].astype(int)]
        theta2s = rays.thetas[bracket_idxs[:, 1].astype(int)]

        erays_dict[rd_idx] = []
        failed_eray_theta_brackets[rd_idx] = []

        regula_falsi_thetas = theta1s - (z1s + receiver_depth) * (theta2s - theta1s) / (
            z2s - z1s
        )

        for k in range(len(regula_falsi_thetas)):
            tasks.append(
                (
                    rd_idx,
                    k,
                    z1s[k],
                    z2s[k],
                    theta1s[k],
                    theta2s[k],
                    regula_falsi_thetas[k],
                    receiver_depth,
                )
            )

    if len(tasks) > 0:
        envi_arrays, settings = _prepare_eigenray_inputs(
            source_depth,
            source_range,
            receiver_range,
            num_range_save,
            environment,
            ztol,
            max_iter,
            shoot_kwargs,
        )

        if num_workers is None:
            num_workers = mp.cpu_count()

        if len(tasks) > _PARALLEL_THRESHOLD and num_workers > 1:
            results = _run_pool(tasks, envi_arrays, settings, num_workers)
        else:
            results = [
                _find_single_eigenray(task, envi_arrays, settings)
                for task in tqdm(tasks, desc="Finding eigenrays")
            ]

        # regroup by receiver depth, preserving bracket order
        for task, ray in zip(tasks, results):
            rd_idx, _, _, _, theta1, theta2, _, _ = task
            if ray is not None:
                erays_dict[rd_idx].append(ray)
            else:
                failed_eray_theta_brackets[rd_idx].append((theta1, theta2))

    for rd_idx, rd_erays in erays_dict.items():
        num_eigenrays_found[rd_idx] = len(rd_erays)

    # Create EigenRays object after processing all receiver depths
    erays = pr.EigenRays(
        receiver_depths,
        erays_dict,
        environment,
        num_eigenrays,
        num_eigenrays_found,
        failed_eray_theta_brackets,
    )
    return erays


def _prepare_eigenray_inputs(
    source_depth,
    source_range,
    receiver_range,
    num_range_save,
    environment,
    ztol,
    max_iter,
    shoot_kwargs,
):
    """
    Unpack (and for backwards shots, mirror) the environment once, as
    :func:`pygenray.shoot_ray` does on every call.

    Returns
    -------
    envi_arrays : tuple
        (cin, cpin, rin, zin, depths, depth_ranges, bottom_angles), in the integration frame
    settings : dict
        scalar settings shared by every regula falsi task
    """
    cin, cpin, rin, zin, depths, depth_ranges, bottom_angles = _unpack_envi(
        environment, flatearth=shoot_kwargs["flatearth"]
    )

    # check that coordinates are monotonically increasing
    if not (np.all(np.diff(rin) >= 0)):
        raise Exception(
            "Sound speed range coordinates must be monotonically increasing."
        )
    if not (np.all(np.diff(zin) >= 0)):
        raise Exception(
            "Sound speed depth coordinates must be monotonically increasing."
        )
    if not (np.all(np.diff(depth_ranges) >= 0)):
        raise Exception(
            "Bathymetry range coordinates must be monotonically increasing."
        )

    # backwards shot (source_range > receiver_range): mirror the environment
    # about the range axis, as shoot_ray() does.
    backwards = receiver_range < source_range
    if backwards:
        cin, cpin, rin, depths, depth_ranges, bottom_angles = _mirror_envi_arrays(
            cin, cpin, rin, depths, depth_ranges, bottom_angles
        )
        source_range_i, receiver_range_i = -source_range, -receiver_range
    else:
        source_range_i, receiver_range_i = source_range, receiver_range

    # sound speed at the source, for the initial ray parameter
    c_source = pr.bilinear_interp(source_range_i, source_depth, rin, zin, cin)

    settings = {
        "source_depth": source_depth,
        "source_range_i": source_range_i,
        "receiver_range_i": receiver_range_i,
        "backwards": backwards,
        "num_range_save": num_range_save,
        "c_source": c_source,
        "ztol": ztol,
        "max_iter": max_iter,
        "rtol": shoot_kwargs["rtol"],
        "atol": _resolve_atol(shoot_kwargs["atol"]),
        "terminate_backwards": shoot_kwargs["terminate_backwards"],
        "debug": shoot_kwargs["debug"],
    }
    envi_arrays = (cin, cpin, rin, zin, depths, depth_ranges, bottom_angles)
    return envi_arrays, settings


def _run_pool(tasks, envi_arrays, settings, num_workers):
    """
    Solve all regula falsi tasks in one spawn pool, with the environment arrays in
    shared memory (same mechanism as the multiprocessing branch of `shoot_rays`).
    """
    array_metadata, shms = pr._init_shared_memory(*envi_arrays)
    try:
        worker = partial(
            _find_single_eigenray_shared,
            array_metadata=array_metadata,
            settings=settings,
        )
        n_processes = min(num_workers, len(tasks))
        with mp.get_context("spawn").Pool(n_processes) as pool:
            results = list(
                tqdm(
                    pool.imap(worker, tasks),
                    total=len(tasks),
                    desc="Finding eigenrays",
                )
            )
    finally:
        # The pool has exited (workers terminated) before we get here, and
        # unlinking a segment that is still mapped is safe on POSIX anyway.
        for var in shms:
            try:
                shms[var].unlink()
                shms[var].close()
            except Exception:
                pass  # ignore cleanup errors
    return results


def _find_single_eigenray_shared(task, array_metadata, settings):
    """
    Pool worker: attach to the shared-memory environment and run
    :func:`_find_single_eigenray`.
    """
    shared_arrays, existing_shms = pr._unpack_shared_memory(array_metadata)
    try:
        envi_arrays = (
            shared_arrays["cin"],
            shared_arrays["cpin"],
            shared_arrays["rin"],
            shared_arrays["zin"],
            shared_arrays["depths"],
            shared_arrays["depth_ranges"],
            shared_arrays["bottom_angle"],
        )
        return _find_single_eigenray(task, envi_arrays, settings)
    finally:
        # drop views into the shared buffers so the handles can be closed
        envi_arrays = None
        shared_arrays = None
        for var in existing_shms:
            try:
                existing_shms[var].close()
            except Exception:
                pass  # ignore cleanup errors


def _trace(theta, envi_arrays, settings):
    """
    Integrate a single ray launched at `theta` (user convention, positive = toward
    surface), exactly as :func:`pygenray.shoot_ray` does, but without building the
    `Ray` object.

    Returns
    -------
    (sols, n_bottom, n_surface), or None if the ray was dropped.
    """
    # flip launch angle to match the internal sign convention
    launch_angle = -theta
    y0 = np.array(
        [
            0,
            settings["source_depth"],
            np.sin(np.radians(launch_angle)) / settings["c_source"],
        ]
    )
    sols, full_ray, n_bottom, n_surface = _shoot_ray_array(
        y0,
        settings["source_depth"],
        settings["source_range_i"],
        settings["receiver_range_i"],
        *envi_arrays,
        settings["rtol"],
        settings["terminate_backwards"],
        settings["debug"],
        atol=settings["atol"],
    )
    if full_ray is None:
        return None
    return sols, n_bottom, n_surface


def _build_ray(theta, sols, n_bottom, n_surface, settings):
    """
    Build the `Ray` that :func:`pygenray.shoot_ray` returns for launch angle
    `theta`, but with ``launch_angle`` in the user convention (positive = toward
    surface), as eigenrays have always been returned.
    """
    range_save = np.linspace(
        settings["source_range_i"],
        settings["receiver_range_i"],
        settings["num_range_save"],
    )
    full_ray = _interpolate_ray(sols, range_save)
    if settings["backwards"]:
        full_ray[0, :] = -full_ray[0, :]
    ray = pr.Ray(
        full_ray[0, :],
        full_ray[1:, :],
        n_bottom,
        n_surface,
        theta,
        settings["source_depth"],
        nfev=sum(sol.nfev for sol in sols),
    )
    return ray


def _find_single_eigenray(task, envi_arrays, settings):
    """
    Find single Eigen ray given the bracketing ray depths, and launch angles.

    Only the ray endpoint is needed while iterating; the full `Ray` is built once,
    for the converged launch angle.
    """
    (
        _rd_idx,
        _k,
        z1,
        z2,
        theta1,
        theta2,
        regula_falsi_theta,
        receiver_depth,
    ) = task
    ztol = settings["ztol"]
    max_iter = settings["max_iter"]

    iter_count = 0
    # Regula Falsi root finding loop
    while True:
        traced = _trace(regula_falsi_theta, envi_arrays, settings)

        if traced is None:
            print(
                f"Failed to find eigen ray for receiver depth {receiver_depth} [m] and approximate launch angle {regula_falsi_theta} [m] ray θ = 90°"
            )
            return None

        sols, n_bottom, n_surface = traced
        # endpoint depth, negative z convention (same value as Ray.z[-1])
        z_end = -sols[-1].y[1, -1]

        if np.abs(z_end + receiver_depth) < ztol:
            return _build_ray(regula_falsi_theta, sols, n_bottom, n_surface, settings)

        # Ray is on z1 side of receiver
        if np.sign(z_end + receiver_depth) == np.sign(z1 + receiver_depth):
            z1 = z_end
            theta1 = regula_falsi_theta
        # Ray is on z2 side of receiver
        else:
            z2 = z_end
            theta2 = regula_falsi_theta

        regula_falsi_theta = theta1 - (z1 + receiver_depth) * (theta2 - theta1) / (
            z2 - z1
        )

        if iter_count > max_iter:
            return None

        iter_count += 1


__all__ = ["find_eigenrays"]
