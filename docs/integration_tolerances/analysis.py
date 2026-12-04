"""Load study results and compute per-ray errors against the reference."""
import json, pathlib
import numpy as np, pandas as pd

RESULTS = pathlib.Path(__file__).parent / "results"
ILL_CONDITIONED_M = 1.0


def load():
    df = pd.read_csv(RESULTS / "rays.csv.gz")
    meta = json.loads((RESULTS / "meta.json").read_text())
    ref = df[df.family == "reference"].set_index(["env", "angle"])
    key = pd.MultiIndex.from_arrays([df.env, df.angle])
    r = ref.reindex(key)
    df["t_err"] = df.t_end.values - r.t_end.values
    df["z_err"] = df.z_end.values - r.z_end.values
    # time error along the timefront: compare at the reference end depth, using
    # dtau/dz = p (ray parameter) at fixed range
    df["tf_err"] = df.t_err - r.p_end.values * df.z_err
    df["same_path"] = (df.n_bottom.values == r.n_bottom.values) & (df.n_surface.values == r.n_surface.values)
    df["fan"] = np.round(df.angle).astype(int)
    # within-fan jitter: residual of z_err after a linear fit in launch angle
    def detrend(g):
        if g.z_err.notna().sum() < 3:
            return pd.Series(np.nan, index=g.index)
        c = np.polyfit(g.angle - g.fan, g.z_err, 1)
        return g.z_err - np.polyval(c, g.angle - g.fan)
    # ill-conditioned fans: the two references (DOP853 rtol 1e-13 vs 1e-12) disagree
    # by more than ILL_CONDITIONED_M somewhere in the fan; the reference itself is
    # not converged there, so errors against it are not meaningful
    chk = df[df.family == "reference check"].groupby(["env", "fan"]).z_err.apply(lambda x: np.nanmax(np.abs(x)))
    bad = set(chk[chk > ILL_CONDITIONED_M].index)
    df["ill_conditioned"] = [(e, f) in bad for e, f in zip(df.env, df.fan)]
    df["z_jit"] = df.groupby(["env", "label", "family", "fan"], group_keys=False)[["angle", "fan", "z_err"]].apply(detrend)
    return df, meta


def summary(df, meta):
    g = df[df.ok & ~df.ill_conditioned].groupby(["env", "family", "label"], sort=False)
    s = g.agg(
        rtol=("rtol", "first"), atol_t=("atol_t", "first"), atol_z=("atol_z", "first"), atol_p=("atol_p", "first"),
        nfev=("nfev", "median"),
        z95=("z_err", lambda x: np.nanpercentile(np.abs(x), 95)),
        t95=("t_err", lambda x: np.nanpercentile(np.abs(x), 95)),
        tf95=("tf_err", lambda x: np.nanpercentile(np.abs(x), 95)),
        jit=("z_jit", lambda x: np.nanstd(x)),
        path_mismatch=("same_path", lambda x: int((~x).sum())),
        n=("ok", "size"),
    ).reset_index()
    s["ms_per_ray"] = s.nfev * s.env.map(meta["seconds_per_nfev"]) * 1e3
    return s
