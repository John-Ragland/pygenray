import numpy as np
from matplotlib import pyplot as plt
import pygenray as pr
from scipy import io


class Ray:
    """
    Single Ray Object - python object that store all parameters associated with a single ray.
    """

    def __init__(
        self,
        r: float,
        y: np.array,
        n_bottom: int,
        n_surface: int,
        launch_angle: float = None,
        source_depth: float = None,
        nfev: int = None,
    ):
        """
        Parameters
        ----------
        r : float
            Range value for ray
        y : np.array
            ray variables (3,:) [travel time, depth, ray parameter (sin(θ)/c)]
        launch_angle : float
            launch angle of ray
        n_bottom : int
            number of bottom reflections for ray
        n_surface : int
            number of surface reflections for ray
        launch_angle : float
            launch angle of ray
        nfev : int
            number of ray equation (RHS) evaluations used by the ODE solver, summed
            over all integration segments. None if unknown.

        Attributes
        ----------
        r : np.array
        t : np.array
        z : np.array
        p : np.array
        n_bottom : np.array
        n_surface : np.array
        launch_angle : np.array
        source_depth : np.array
        nfev : int or None
        """

        self.r = r
        self.t = y[0, :]
        self.z = -y[1, :]  # saving with negative z convention
        self.p = -y[2, :]  # saving with negative z convention
        self.n_bottom = n_bottom
        self.n_surface = n_surface
        if launch_angle is not None:
            self.launch_angle = launch_angle
        if source_depth is not None:
            self.source_depth = source_depth
        self.nfev = nfev
        return

    def plot(self, **kwargs):
        """
        Plot ray in time-depth space
        """

        plot_kwargs = {"c": "k", "lw": 1, "alpha": 0.5}
        plot_kwargs.update(kwargs)
        plt.plot(self.r, self.z, **kwargs)
        plt.xlabel("time [s]")
        plt.ylabel("depth [m]")
        plt.ylim([self.z.min(), self.z.max()])
        return


class RayFan:
    """
    RayFan Object - python object that store all parameters associated with a ray fan.
    """

    def __init__(self, Rays: list):
        """
        Parameters
        ----------
        Rays : list
            List of `Ray` objects

        Attributes
        ----------
        thetas : np.array
            launch angles (M,) of rays in fan
        rs : np.array
            range values of rays. (M,N): M is launch angle dimension, N is range step dimension
        ts : np.array
            travel times of rays. (M,N): M is launch angle dimension, N is range step dimension
        zs : np.array
            depths of rays in fan. (M,N): M is launch angle dimension, N is range step dimension
        ps : np.array
            ray parameters (sin(θ)/c) of rays. (M,N): M is launch angle dimension, N is range step dimension
        n_botts : np.array
            number of bottom reflections for rays. (M,) where M is launch angle dimension
        n_surfs : np.array
            number of surface reflections for rays, (M,) where M is launch angle dimension
        source_depths : np.array
            source depth for each launched ray, (M,) where M is launch angle
        nfevs : np.array
            number of ray equation (RHS) evaluations used to integrate each ray, (M,).
            NaN where unknown.
        """
        # unpack and combine Rays
        thetas = []
        rs = []
        ts = []
        zs = []
        ps = []
        n_botts = []
        n_surfs = []
        source_depths = []
        nfevs = []

        for Ray in Rays:
            thetas.append(Ray.launch_angle)
            rs.append(Ray.r)
            ts.append(Ray.t)
            zs.append(Ray.z)
            ps.append(Ray.p)
            n_botts.append(Ray.n_bottom)
            n_surfs.append(Ray.n_surface)
            source_depths.append(Ray.source_depth)
            nfev = getattr(Ray, "nfev", None)
            nfevs.append(np.nan if nfev is None else nfev)

        self.thetas = np.array(thetas)
        self.rs = np.array(rs)
        self.ts = np.array(ts)
        self.zs = np.array(zs)
        self.ps = np.array(ps)
        self.n_botts = np.array(n_botts)
        self.n_surfs = np.array(n_surfs)
        self.source_depths = np.array(source_depths)
        self.nfevs = np.array(nfevs, dtype=float)

        self.compute_rayids()
        return

    def compute_rayids(self):
        """
        compute the ray IDs for each ray in ray fan.
        """
        ray_ids = np.sum(np.diff(np.sign(self.ps)) != 0, axis=1) * (
            np.sign(self.thetas)
        )
        b_mask = (self.n_botts == 0) & (self.n_surfs == 0)
        ray_ids_str = []

        for i in range(self.rs.shape[0]):
            if b_mask[i]:
                ray_ids_str.append(str(ray_ids[i]))
            else:
                ray_ids_str.append(f"{ray_ids[i]}b")

        self.ray_ids = np.array(ray_ids_str)
        return

    def plot_time_front(
        self,
        include_lines=False,
        range_idx=-1,
        add_colorbar=True,
        ray_id=False,
        **kwargs,
    ):
        """
        plot time front. Key word arguments are passed to plt.scatter.

        Parameters
        ----------
        include_lines : bool
            if True, lines between received rays on time plots are plotted
        range_idx : int
            index of the range to plot the time front for
        add_colorbar : bool
            if True, a colorbar is added to the plot, Default True
        ray_id : bool
            if true, than the colors of the time-front arrivals are the ray IDs
        """

        if include_lines:
            plt.plot(
                self.ts[:, range_idx],
                self.zs[:, range_idx],
                c="#aaaaaa",
                lw=0.5,
                zorder=5,
            )

        scatter_kwargs = {
            "c": self.thetas,
            "cmap": "managua",
            "s": 2,
            "lw": 0,
            "zorder": 6,
        }
        scatter_kwargs.update(kwargs)

        if ray_id:
            # Get unique categories and assign each a color
            unique_categories = np.unique(self.ray_ids)
            colors = plt.cm.tab20(np.linspace(0, 1, len(unique_categories)))

            # Create a color map from category to color
            category_to_color = dict(zip(unique_categories, colors))

            # Map each point's category to its color
            point_colors = [category_to_color[cat] for cat in self.ray_ids]
            scatter_kwargs.update({"c": point_colors})
            add_colorbar = False

            # Add a legend
            for i, cat in enumerate(unique_categories):
                plt.scatter([], [], c=[colors[i]], label=cat)
            plt.legend(ncols=3, loc="lower left")

        plt.scatter(x=self.ts[:, range_idx], y=self.zs[:, range_idx], **scatter_kwargs)
        plt.ylim([self.zs.min(), self.zs.max()])
        if add_colorbar:
            plt.colorbar(label="launch angle [degrees]")
            plt.xlabel("time [s]")
            plt.ylabel("depth [m]")
            plt.title("Time Front")

    def plot_ray_fan(self, **kwargs):
        """
        plot ray fan
        """

        # set alpha value
        if (10 * 1 / len(self.thetas) > 1) | (10 * 1 / len(self.thetas) < 0):
            alpha_val = 1
        else:
            alpha_val = 10 * 1 / len(self.thetas)

        plot_kwargs = {"c": "k", "lw": 1, "alpha": alpha_val}
        plot_kwargs.update(kwargs)
        _ = plt.plot(self.rs.T/1000, self.zs.T, **plot_kwargs)

        plt.xlabel("range [km]")
        plt.ylabel("depth [m]")
        plt.ylim([self.zs.min(), self.zs.max()])
        plt.title("Ray Fan")

        return

    def plot_depth_v_angle(self, include_line=False, **kwargs):

        scatter_kwargs = {
            "c": self.thetas,
            "cmap": "managua",
            "s": 2,
            "lw": 0,
            "zorder": 6,
        }
        scatter_kwargs.update(kwargs)
        if include_line:
            plt.plot(self.thetas, self.zs[:, -1], c="#aaaaaa", lw=0.5, zorder=5)
        plt.scatter(x=self.thetas, y=self.zs[:, -1], **kwargs)

        return

    def save_mat(self, filename):
        """
        Save RayFan object to a .mat file.

        Parameters
        ----------
        filename : str
            Name of the output .mat file to save the RayFan data.

        """

        # Create a dictionary to hold the data
        data = {
            "rayfan": {
                "thetas": self.thetas,
                "xs": self.rs,
                "ts": self.ts,
                "zs": self.zs,
                "ps": self.ps,
                "n_botts": self.n_botts,
                "n_surfs": self.n_surfs,
                "source_depths": self.source_depths,
            }
        }

        # Save the dictionary to a .mat file
        io.savemat(filename, data)

    def __add__(self, other):
        """
        Add two RayFan objects by concatenating along the launch angle dimension (M).

        Parameters
        ----------
        other : RayFan
            Another RayFan object to add to this one

        Returns
        -------
        RayFan
            New RayFan object with concatenated rays

        Raises
        ------
        TypeError
            If other is not a RayFan object
        ValueError
            If the range arrays (rs) are not compatible
        """
        if not isinstance(other, RayFan):
            raise TypeError("Can only add RayFan objects together")

        # Check if range arrays are compatible
        if not np.array_equal(self.rs[0], other.rs[0]):
            raise ValueError("Range arrays (rs) must be equivalent for concatenation")

        # Create combined Ray objects
        combined_rays = []

        # Add rays from self
        for i in range(len(self.thetas)):
            ray = Ray(
                r=self.rs[i],
                y=np.array([self.ts[i], self.zs[i], self.ps[i]]),
                n_bottom=self.n_botts[i],
                n_surface=self.n_surfs[i],
                launch_angle=self.thetas[i],
                source_depth=self.source_depths[i],
                nfev=self._nfev(i),
            )
            combined_rays.append(ray)

        # Add rays from other
        for i in range(len(other.thetas)):
            ray = Ray(
                r=other.rs[i],
                y=np.array([other.ts[i], other.zs[i], other.ps[i]]),
                n_bottom=other.n_botts[i],
                n_surface=other.n_surfs[i],
                launch_angle=other.thetas[i],
                source_depth=other.source_depths[i],
                nfev=other._nfev(i),
            )
            combined_rays.append(ray)

        return RayFan(combined_rays)

    def _nfev(self, idx):
        """nfev of ray `idx` as an int, or None if unknown."""
        nfevs = getattr(self, "nfevs", None)
        if nfevs is None or np.isnan(nfevs[idx]):
            return None
        return int(nfevs[idx])

    def __len__(self):
        """
        Return the number of rays in the RayFan.

        Returns
        -------
        int
            Number of rays (length of launch angle dimension M)
        """
        return len(self.thetas)

    def __getitem__(self, key):
        """
        Slice the RayFan along the launch angle dimension (M).

        Parameters
        ----------
        key : int, slice, or array-like
            Index or slice to select rays. Can be:
            - int: single ray index (returns Ray object)
            - slice: slice object (e.g., 0:10:2, returns RayFan object)
            - array-like: boolean mask or integer indices (returns RayFan object)

        Returns
        -------
        Ray or RayFan
            Single Ray object if key is int, otherwise RayFan object with selected rays
        """
        # Handle single integer index - return Ray object
        if isinstance(key, int):
            # Handle negative indexing
            if key < 0:
                key = len(self.thetas) + key

            # Check bounds
            if key < 0 or key >= len(self.thetas):
                raise IndexError(
                    f"Index {key} is out of bounds for RayFan with {len(self.thetas)} rays"
                )

            # Return single Ray object
            return Ray(
                r=self.rs[key],
                y=np.array([self.ts[key], -self.zs[key], -self.ps[key]]),
                n_bottom=self.n_botts[key],
                n_surface=self.n_surfs[key],
                launch_angle=self.thetas[key],
                source_depth=self.source_depths[key],
                nfev=self._nfev(key),
            )

        # Handle slices and array-like indices - return RayFan object
        selected_rays = []

        # Handle the slicing to get the indices
        if isinstance(key, slice):
            # Use numpy's advanced indexing to handle slices
            selected_indices = np.arange(len(self.thetas))[key]
        else:
            # Handle array-like indices (boolean masks or integer arrays)
            selected_indices = np.asarray(key)
            if selected_indices.dtype == bool:
                selected_indices = np.where(selected_indices)[0]

        # Ensure selected_indices is iterable (handle 0-d arrays and scalars)
        if np.isscalar(selected_indices) or selected_indices.ndim == 0:
            selected_indices = [int(selected_indices)]
        elif selected_indices.ndim == 1:
            selected_indices = selected_indices.tolist()
        else:
            raise ValueError("Invalid indexing array shape")

        # Create Ray objects for selected indices
        for i in selected_indices:
            ray = Ray(
                r=self.rs[i],
                y=np.array([self.ts[i], -self.zs[i], -self.ps[i]]),
                n_bottom=self.n_botts[i],
                n_surface=self.n_surfs[i],
                launch_angle=self.thetas[i],
                source_depth=self.source_depths[i],
                nfev=self._nfev(i),
            )
            selected_rays.append(ray)

        return RayFan(selected_rays)


class EigenRays:
    """
    EigenRays Object - python object that store all parameters associated with eigen rays for given receiver depths

    Parameters
    ----------
    receiver_depths : list
        List of receiver depths for which eigen rays are computed.
    eigenray_dict : dict
        dictionary of eigen rays. Key values are indices of receiver depths, and values are lists of pr.Ray objects.
    environment : pr.OceanEnvironment2D
        OceanEnvironment2D environment used for ray tracing.
    num_eigenrays : dict
        Total number of eigen rays from the RayFan. (i.e. number of zero crossings of (z-rd) and launch angle)
    num_eigenrays_found : dict
        Total number of eigen rays found for each receiver depth.
    failed_eray_theta_brackets : dict
        Dictionary of failed eigen ray theta brackets. Keys are receiver depth indices, and values are lists of tuples (theta1, theta2) that bracket an eigenray from the Ray Fan, but for which an eigen ray wasn't found for the given ztol and iteration limit.

    Attributes
    ----------
    receiver_depths : list
        List of receiver depths for which eigen rays are computed. This is used to index the eigen rays.
    source_depth : float
        source depth for eigen rays.
    rs : dict
        dictionary of eigenray ranges. keys are range depth indices. values are arrays of shape (M,N), where M is number of eigen rays and N is number of range steps
    ts : dict
        dictionary of eigenray times. keys are range depth indices. values are arrays of shape (M,N), where M is number of eigen rays and N is number of range steps
    zs : dict
        dictionary of eigenray depths. keys are range depth indices. values are arrays of shape (M,N), where M is number of eigen rays and N is number of range steps
    ps : dict
        dictionary of eigenray ray parameters (sin(θ)/c). keys are range depth indices. values are arrays of shape (M,N), where M is number of eigen rays and N is number of range steps
    received_angles : dict
        dictionary of eigenray launch angles. keys are range depth indices. values are arrays of shape (M,), where M is number of eigen rays
    launch_angles : dict
        dictionary of eigenray launch angles. keys are range depth indices. values are arrays of shape (M,), where M is number of eigen rays
    n_bottom : dict
        dictionary of number of bottom reflections for eigen rays. keys are range depth indices. values are arrays of shape (M,), where M is number of eigen rays
    n_surface : dict
        dictionary of number of surface reflections for eigen rays. keys are range depth indices. values are arrays of shape (M,), where M is number of eigen rays
    ray_id : string
        Ray ID string with boundary indicator.
    ray_id_int : int
        Ray ID integer with no boundary indicator.
    """

    def __init__(
        self,
        receiver_depths,
        eigenray_dict,
        environment,
        num_eigenrays,
        num_eigenrays_found,
        failed_eray_theta_brackets,
    ):
        self.receiver_depths = receiver_depths

        self.rs = {}
        self.ts = {}
        self.zs = {}
        self.ps = {}
        self.received_angles = {}
        self.launch_angles = {}
        self.n_botts = {}
        self.n_surfs = {}
        self.ray_id = {}
        self.ray_id_int = {}
        self.num_eigenrays = num_eigenrays
        self.num_eigenrays_found = num_eigenrays_found
        self.failed_eray_theta_brackets = failed_eray_theta_brackets

        for ridx in range(len(receiver_depths)):
            # use ray fan concatenation to construct arrays
            eray_fan = RayFan(eigenray_dict[ridx])

            self.rs[ridx] = eray_fan.rs
            self.ts[ridx] = eray_fan.ts
            self.zs[ridx] = eray_fan.zs
            self.ps[ridx] = eray_fan.ps
            self.n_botts[ridx] = eray_fan.n_botts
            self.n_surfs[ridx] = eray_fan.n_surfs

            received_angles_single = []
            ray_ids = []
            ray_ids_int = []
            # compute receive angle
            for eray_idx in range(eray_fan.rs.shape[0]):
                y_last = np.stack(
                    (
                        eray_fan.ts[eray_idx, -1],
                        eray_fan.zs[eray_idx, -1],
                        eray_fan.ps[eray_idx, -1],
                    )
                )
                theta, c = pr.ray_angle(
                    eray_fan.rs[eray_idx, -1],
                    y_last,
                    environment.sound_speed.values,
                    environment.sound_speed.range.values,
                    environment.sound_speed.depth.values,
                )
                received_angles_single.append(theta)
                ray_id_single = np.sum(
                    np.diff(np.sign(eray_fan.ps[eray_idx, :])) != 0
                ) * (np.sign(eray_fan.thetas[eray_idx]))
                if eray_fan.n_botts[eray_idx] == 0 and eray_fan.n_surfs[eray_idx] == 0:
                    boundary_flag = ""
                else:
                    boundary_flag = "b"
                ray_ids.append(f"{ray_id_single}{boundary_flag}")
                ray_ids_int.append(int(ray_id_single))
            self.received_angles[ridx] = np.array(received_angles_single)
            self.launch_angles[ridx] = eray_fan.thetas
            self.ray_id[ridx] = np.array(ray_ids)
            self.ray_id_int[ridx] = np.array(ray_ids_int)

    def plot_angle_time(self, ridxs=None, **kwargs):

        if ridxs is None:
            ridxs = list(self.received_angles.keys())

        for ridx in ridxs:
            plt.scatter(self.ts[ridx][:, -1], self.received_angles[ridx], **kwargs)

        plt.xlabel("time [s]")
        plt.ylabel("received angle [deg]")
        plt.title("Received Angle vs Time")

    def plot(self, ridxs=[0], **kwargs):
        """
        Plot all eigen rays in time-depth space

        Parameters
        ----------
        ridxs : list
            list of receiver depth indices to plot. Default is [0], which plots the first receiver depth.
        """

        # if ridx is int, make list of length 1
        if isinstance(ridxs, int):
            ridxs = [ridxs]

        ray_kwargs = {"c": "k"}
        ray_kwargs.update(kwargs)

        for ridx in ridxs:
            plt.plot(self.rs[ridx].T, self.zs[ridx].T, **ray_kwargs)

        plt.xlabel("range [m]")
        plt.ylabel("depth [m]")
        plt.title("Eigen Rays")
        plt.ylim([self.zs[ridx].min(), self.zs[ridx].max()])

    def plot_ducted(self, **kwargs):
        """
        Plot all eigen rays that don't interact with boundaries
        """

        ray_kwargs = {"c": "k"}
        ray_kwargs.update(kwargs)

        for ridx in self.ray_id.keys():
            # Select rays that don't interact with boundaries
            mask = (self.n_botts[ridx] == 0) & (self.n_surfs[ridx] == 0)
            plt.plot(self.rs[ridx][mask].T, -self.zs[ridx][mask].T, **ray_kwargs)

        plt.xlabel("range [m]")
        plt.ylabel("depth [m]")
        plt.title("Ducted Eigen Rays")

    def save_mat(self, filename):
        """
        Save EigenRays object to a .mat file.

        Parameters
        ----------
        filename : str
            Name of the output .mat file to save the EigenRays data.
        """

        data = {}
        for ridx, rdepth in enumerate(self.receiver_depths):
            data[f"receiver_depth_{ridx}"] = {
                "receiver_depth": rdepth,
                "xs": self.rs[ridx],
                "ts": self.ts[ridx],
                "zs": self.zs[ridx],
                "ps": self.ps[ridx],
                "received_angles": self.received_angles[ridx],
                "launch_angles": self.launch_angles[ridx],
                "ray_id": self.ray_id[ridx],
                "ray_id_int": self.ray_id_int[ridx],
                "n_bottom": self.n_botts[ridx] if hasattr(self, "n_botts") else np.nan,
                "n_surface": self.n_surfs[ridx] if hasattr(self, "n_surfs") else np.nan,
                "source_depth": self.source_depths[ridx]
                if hasattr(self, "source_depths")
                else np.nan,
                "num_eigenrays": self.num_eigenrays,
                "num_eigenrays_found": self.num_eigenrays_found,
            }

        # Save the dictionary to a .mat file
        io.savemat(filename, {"eigenrays": data})


class Arrivals:
    """
    Arrivals Object - store all parameters associated with acoustic ray arrivals.

    Usually constructed by :func:`pr.get_arrivals`. Each eigenray's end point is slid along the
    timefront onto the exact receiver depth with a first-order correction:

    .. math::
        t = t_{raw} - p_{raw} \\, (z_{raw} + z_{rx})

    where :math:`t_{raw}, z_{raw}, p_{raw}` are the traced end time, depth and ray parameter
    (negative-down convention) and :math:`z_{rx}` is the positive receiver depth. Only ``ts`` and
    ``zs`` are corrected; ``ps`` and ``received_angles`` are the traced values at ``z_raw``.

    Parameters
    ----------
    rayfan : pr.RayFan
        RayFan object containing all rays shot from the source to find the arrivals
    eigenrays : pr.EigenRays
        EigenRays object containing all eigen rays found
    receiver_depths : list
        List of receiver depths (positive, meters) for which eigen rays are computed.
    source_depth : float
        source depth (meters)
    source_range : float
        source range (meters)
    receiver_range : float
        receiver range (meters)
    lightweight : bool, optional
        if True, ``rayfan`` and ``eigenrays`` are not stored (set to None). Default False.

    Attributes
    ----------
    receiver_depths : list
        List of receiver depths for which eigen rays are computed. This is used to index the arrivals.
    source_depth : float
        source depth for eigen rays.
    source_range : float
        source range
    receiver_range : float
        receiver range
    rs : dict
        dictionary of arrival ranges. keys are receiver depth indices. values are arrays of shape (M,), where M is number of eigen rays
    ts : dict
        dictionary of arrival times, corrected to the receiver depth. keys are receiver depth indices. values are arrays of shape (M,), where M is number of eigen rays
    zs : dict
        dictionary of arrival depths (negative-down convention, exactly ``-receiver_depth``). keys are receiver depth indices. values are arrays of shape (M,), where M is number of eigen rays
    t_raw : dict
        dictionary of uncorrected (traced) eigenray end times. keys are receiver depth indices. values are arrays of shape (M,)
    z_raw : dict
        dictionary of uncorrected (traced) eigenray end depths (negative-down convention). keys are receiver depth indices. values are arrays of shape (M,)
    ps : dict
        dictionary of arrival ray parameters (sin(θ)/c), traced values at ``z_raw`` (not corrected). keys are receiver depth indices. values are arrays of shape (M,), where M is number of eigen rays
    received_angles : dict
        dictionary of arrival angles, traced values at ``z_raw`` (not corrected). keys are receiver depth indices. values are arrays of shape (M,), where M is number of eigen rays
    launch_angles : dict
        dictionary of eigen launch angles. keys are receiver depth indices. values are arrays of shape (M,), where M is number of eigen rays
    n_botts : dict
        dictionary of number of bottom reflections. keys are receiver depth indices. values are arrays of shape (M,)
    n_surfs : dict
        dictionary of number of surface reflections. keys are receiver depth indices. values are arrays of shape (M,)
    ray_id : dict
        Ray ID strings with boundary indicator. keys are receiver depth indices. values are arrays of shape (M,)
    ray_id_int : dict
        Ray ID integers with no boundary indicator. keys are receiver depth indices. values are arrays of shape (M,)
    num_eigenrays : dict
        number of eigenray brackets found in the ray fan, per receiver depth (see :class:`EigenRays`)
    num_eigenrays_found : dict
        number of eigenrays found, per receiver depth (see :class:`EigenRays`)
    failed_eray_theta_brackets : dict
        launch angle brackets for which no eigenray was found (see :class:`EigenRays`)
    rayfan : pr.RayFan or None
        the ray fan used to find the arrivals; None if ``lightweight``
    eigenrays : pr.EigenRays or None
        the uncorrected eigenrays (full paths); None if ``lightweight``
    """

    def __init__(
        self,
        rayfan,
        eigenrays,
        receiver_depths,
        source_depth,
        source_range,
        receiver_range,
        lightweight=False,
    ):
        self.receiver_depths = receiver_depths
        self.source_depth = source_depth
        self.source_range = source_range
        self.receiver_range = receiver_range

        self.num_eigenrays = eigenrays.num_eigenrays
        self.num_eigenrays_found = eigenrays.num_eigenrays_found
        self.failed_eray_theta_brackets = eigenrays.failed_eray_theta_brackets

        self.rs = {}
        self.ts = {}
        self.zs = {}
        self.t_raw = {}
        self.z_raw = {}
        self.ps = {}
        self.received_angles = {}
        self.launch_angles = {}
        self.n_botts = {}
        self.n_surfs = {}
        self.ray_id = {}
        self.ray_id_int = {}

        for ridx, rd in enumerate(receiver_depths):
            t_raw = _last_sample(eigenrays.ts[ridx])
            z_raw = _last_sample(eigenrays.zs[ridx])
            p_raw = _last_sample(eigenrays.ps[ridx])

            self.t_raw[ridx] = t_raw
            self.z_raw[ridx] = z_raw
            
            # slide along the timefront onto the receiver depth (∂τ/∂z = p)
            self.ts[ridx] = t_raw - p_raw * (z_raw + rd)
            self.zs[ridx] = np.full(len(t_raw), -float(rd))
            self.rs[ridx] = _last_sample(eigenrays.rs[ridx])
            self.ps[ridx] = p_raw

            self.received_angles[ridx] = np.asarray(eigenrays.received_angles[ridx])
            self.launch_angles[ridx] = np.asarray(eigenrays.launch_angles[ridx])
            self.n_botts[ridx] = np.asarray(eigenrays.n_botts[ridx])
            self.n_surfs[ridx] = np.asarray(eigenrays.n_surfs[ridx])
            self.ray_id[ridx] = np.asarray(eigenrays.ray_id[ridx])
            self.ray_id_int[ridx] = np.asarray(eigenrays.ray_id_int[ridx])

        if lightweight:
            self.rayfan = None
            self.eigenrays = None
        else:
            self.rayfan = rayfan
            self.eigenrays = eigenrays

    def _ridx_list(self, ridxs):
        if ridxs is None:
            return list(range(len(self.receiver_depths)))
        if isinstance(ridxs, (int, np.integer)):
            return [int(ridxs)]
        return list(ridxs)

    def plot_angle_time(self, ridxs=None, **kwargs):
        """
        Plot received angle vs. (corrected) arrival time.

        Parameters
        ----------
        ridxs : int or list, optional
            receiver depth indices to plot. Default None plots all receiver depths.
        kwargs : keyword arguments
            passed to `plt.scatter`
        """
        for ridx in self._ridx_list(ridxs):
            plt.scatter(self.ts[ridx], self.received_angles[ridx], **kwargs)

        plt.xlabel("time [s]")
        plt.ylabel("received angle [deg]")
        plt.title("Received Angle vs Time")

    def plot_correction(self, ridxs=None, **kwargs):
        """
        Stem plot of the time correction applied to each arrival, ``ts - t_raw``, in ms, against
        the corrected arrival time. Arrivals are coloured by ray ID.

        Parameters
        ----------
        ridxs : int or list, optional
            receiver depth indices to plot. Default None plots all receiver depths.
        kwargs : keyword arguments
            passed to `plt.scatter` (stem heads)
        """
        ridxs = self._ridx_list(ridxs)
        all_ids = np.concatenate([self.ray_id[ridx] for ridx in ridxs]) if ridxs else []
        unique_ids = np.unique(all_ids)
        colors = plt.cm.tab20(np.linspace(0, 1, max(len(unique_ids), 1)))
        id_to_color = dict(zip(unique_ids, colors))

        scatter_kwargs = {"s": 12, "zorder": 3}
        scatter_kwargs.update(kwargs)

        for ridx in ridxs:
            t = self.ts[ridx]
            dt_ms = (self.ts[ridx] - self.t_raw[ridx]) * 1e3
            point_colors = [id_to_color[i] for i in self.ray_id[ridx]]
            plt.vlines(t, 0, dt_ms, colors=point_colors, lw=1, zorder=2)
            plt.scatter(t, dt_ms, c=point_colors, **scatter_kwargs)

        plt.axhline(0, c="#aaaaaa", lw=0.5, zorder=1)
        for rid in unique_ids:
            plt.scatter([], [], color=id_to_color[rid], label=rid)
        if len(unique_ids) > 0:
            plt.legend(ncols=3, fontsize="small")
        plt.xlabel("arrival time [s]")
        plt.ylabel("time correction [ms]")
        plt.title("Arrival Time Correction to Receiver Depth")


def _last_sample(a):
    """Last range sample of an (M, N) eigenray array as an (M,) float array (empty if M = 0)."""
    a = np.asarray(a, dtype=float)
    if a.ndim < 2:
        return np.zeros(0)
    return a[:, -1].copy()


__all__ = ["Arrivals", "EigenRays", "Ray", "RayFan"]
