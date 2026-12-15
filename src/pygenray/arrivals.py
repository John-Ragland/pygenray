"""
Acoustic arrivals: ray fan -> eigenrays -> linear correction onto the receiver depth.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

import pygenray as pr


def get_arrivals(
    source_depth: float,
    receiver_depths: np.array,
    source_range: float,
    launch_angles: np.array,
    receiver_range: float,
    num_range_save: int,
    environment: pr.OceanEnvironment2D,
    rtol: float = 1e-9,
    atol: float | Sequence[float] | None = None,
    terminate_backwards: bool = True,
    n_processes: int | None = None,
    debug: bool = True,
    flatearth: bool = True,
    ztol: float = 10,
    max_iter: int = 20,
    lightweight: bool = False,
    **kwargs,
):
    """
    Given an environment and source / receiver geometry, compute acoustic ray arrivals. The arrivals are computed by:

    1. shooting a ray fan: :func:`pr.shoot_rays`
    2. root finding for eigenrays: :func:`pr.find_eigenrays`. A ray is accepted once its end depth
       is within ``ztol`` of the receiver depth.
    3. sliding each eigenray's end point along the timefront onto the exact receiver depth with a
       first-order (linear) correction.

    The correction uses the eikonal relation ∂τ/∂z = p_z at fixed range:

    .. math::
        t = t_{raw} - p_{raw} \\, (z_{raw} + z_{rx})

    where :math:`z_{raw}` and :math:`p_{raw}` are the traced end depth and ray parameter (stored
    negative-down convention) and :math:`z_{rx}` is the (positive) receiver depth. The neglected
    term is about :math:`\\frac{1}{2} \\frac{\\partial p_z}{\\partial z} \\, \\text{miss}^2`
    (timefront curvature). The correction is not valid if a caustic / cusp of the timefront, or
    a boundary, lies between the traced end depth and the receiver.

    Only travel time and depth are corrected. The ray parameter and received angle of each
    arrival are the traced values at the traced end depth (zeroth order; error ≈ ∂p_z/∂z · miss).

    Parameters
    ----------
    source_depth : float
        source depth in meters
    receiver_depths : array like
        one dimensional array, or list containing receiver depths (meters)
    source_range : float
        source range in meters
    launch_angles : array like
        launch angles (degrees) of the initial ray fan, positive toward the surface
    receiver_range : float
        receiver range in meters
    num_range_save : int
        number of range values to save the ray state at
    environment : pr.OceanEnvironment2D
        OceanEnvironment2D object containing environment parameters for ray tracing.
    rtol : float, optional
        relative tolerance for the ODE solver, default is 1e-9. Used for both the ray fan and the
        eigenray root finding.
    atol : float or array-like of length 3, optional
        absolute tolerance for the ODE solver. A scalar applies to every ray variable; a
        length-3 sequence sets it per variable, in the order [travel time (s), depth (m),
        ray parameter (s/m)]. Default of None uses :data:`DEFAULT_ATOL`. Used for both the ray
        fan and the eigenray root finding.
    terminate_backwards : bool, optional
        whether to terminate ray if it bounces backwards, default is True
    n_processes : int, optional
        number of processes used both for shooting the ray fan and for finding eigenrays, by
        default None (`mp.cpu_count()`)
    debug : bool, optional
        whether to print debug information, default is True
    flatearth : bool, optional
        whether to transform environment to flat earth coordinates, default is True
    ztol : float, optional
        depth window (m) within which an eigenray is accepted and its arrival linearized onto the
        receiver depth, by default 10 m. Because the end point is corrected, ``ztol`` sets the
        size of the linearization (error grows as ztol²), not the accuracy of the arrival time
        directly.
    max_iter : int, optional
        maximum number of root finding iterations, default 20
    lightweight : bool, optional
        if True, the ray fan and eigenray objects are not kept in the returned
        :class:`pr.Arrivals` (``arrivals.rayfan`` and ``arrivals.eigenrays`` are None), to save
        memory. Default False.
    kwargs : keyword arguments
        additional keyword arguments passed to `pr.shoot_rays` and `pr.shoot_ray`

    Returns
    -------
    arrivals : pr.Arrivals
        Arrivals object with corrected arrival times at the exact receiver depths.
    """

    trace_kwargs = {
        "rtol": rtol,
        "atol": atol,
        "terminate_backwards": terminate_backwards,
        "debug": debug,
        "flatearth": flatearth,
        **kwargs,
    }

    rays = pr.shoot_rays(
        source_depth=source_depth,
        source_range=source_range,
        launch_angles=launch_angles,
        receiver_range=receiver_range,
        num_range_save=num_range_save,
        environment=environment,
        n_processes=n_processes,
        **trace_kwargs,
    )

    eigs = pr.find_eigenrays(
        rays=rays,
        receiver_depths=receiver_depths,
        source_depth=source_depth,
        source_range=source_range,
        receiver_range=receiver_range,
        num_range_save=num_range_save,
        environment=environment,
        ztol=ztol,
        max_iter=max_iter,
        num_workers=n_processes,
        **trace_kwargs,
    )

    return pr.Arrivals(
        rayfan=rays,
        eigenrays=eigs,
        receiver_depths=receiver_depths,
        source_depth=source_depth,
        source_range=source_range,
        receiver_range=receiver_range,
        lightweight=lightweight,
    )


__all__ = ["get_arrivals"]
