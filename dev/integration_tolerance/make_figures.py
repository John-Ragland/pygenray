"""
Figures and tables for the integration-tolerance study (see run_study.py).

    uv run python dev/integration_tolerance/make_figures.py

Writes ``frontier.png``, ``fan_errors.png`` and ``tables.md`` in ``docs/design/integration_tolerance/``.
"""

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analysis

HERE = pathlib.Path(__file__).parent
DOCS = HERE.parents[1] / "docs" / "design" / "integration_tolerance"

# categorical slots 1-4 of the reference palette, fixed order
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

FAM_A = "A: scalar atol=1e-6, vary rtol"
FAM_B = "B: rtol=1e-9, vary atol_p"
FAM_C = "C: atol = rtol x [100 s, 1000 m, 1e-4 s/m]"
FAMILIES = [
    (FAM_A, BLUE, "o", "today: atol = 1e-6 (all), vary rtol"),
    (FAM_B, ORANGE, "s", "rtol = 1e-9, vary atol_p only"),
    (FAM_C, AQUA, "D", "atol = rtol × [100 s, 1000 m, 1e-4 s/m], vary rtol"),
]
ENVS = [
    ("munk", "Munk, flat bottom"),
    ("gm", "Munk + GM, flat bottom"),
    ("gm_bathy", "Munk + GM, variable bathymetry"),
]
TODAY = (FAM_A, "rtol=1e-09")
PROPOSED = (FAM_C, "rtol=1e-09")

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
})


def _style(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=3)


def frontier(s):
    metrics = [
        ("z95", "end-depth error, 95th pct [m]", 1.0),
        ("tf95", "travel-time error at fixed\ndepth (along timefront), 95th pct [µs]", 1e6),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True)
    for j, (env, title) in enumerate(ENVS):
        se = s[s.env == env]
        chk = se[se.family == "reference check"].iloc[0]
        for i, (col, ylabel, scale) in enumerate(metrics):
            ax = axes[i, j]
            _style(ax)
            for fam, color, marker, label in FAMILIES:
                f = se[se.family == fam].sort_values("nfev")
                ax.plot(f.nfev, f[col] * scale, color=color, lw=2, marker=marker, ms=5,
                        mec="white", mew=1.2, label=label, zorder=3)
            for (fam, lbl), name in [(TODAY, "today"), (PROPOSED, "proposed")]:
                p = se[(se.family == fam) & (se.label == lbl)].iloc[0]
                ax.plot(p.nfev, p[col] * scale, "o", ms=13, mfc="none", mec=INK, mew=1.2, zorder=4)
                ax.annotate(name, (p.nfev, p[col] * scale), xytext=(8, 7), textcoords="offset points",
                            color=INK, fontsize=8)
            ax.axhline(chk[col] * scale if chk[col] > 0 else np.nan, color=INK2, lw=1, ls="--", zorder=2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            if i == 0:
                ax.set_title(title, color=INK, fontsize=10)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel("RHS evaluations per ray (median)")
    axes[0, 0].plot([], [], color=INK2, lw=1, ls="--", label="reference vs. check reference (floor)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Accuracy vs. cost at 150 km: 72 rays per point (63 for variable bathymetry, one "
                 "ill-conditioned fan excluded); lower-left is better", color=INK, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(DOCS / "frontier.png", dpi=150, facecolor="white")
    plt.close(fig)


def fan_errors(df):
    panels = [
        ("gm", -12, "Munk + GM, −12° fan (refracted)"),
        ("gm", -16, "Munk + GM, −16° fan (4 bottom bounces)"),
        ("gm_bathy", -16, "var. bathymetry, −16° fan (5 bottom bounces)"),
    ]
    series = [
        (FAM_A, "rtol=1e-09", BLUE, "o", "today (rtol 1e-9, atol 1e-6)"),
        (FAM_B, "atol_p=1e-13", ORANGE, "s", "rtol 1e-9, atol_p 1e-13"),
        (FAM_C, "rtol=1e-09", AQUA, "D", "proposed (atol = rtol × scale, rtol 1e-9)"),
        ("reference check", "DOP853 rtol=1e-12", INK2, "^", "check reference (DOP853 rtol 1e-12)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (env, fan, title) in zip(axes, panels):
        _style(ax)
        for fam, lbl, color, marker, label in series:
            d = df[(df.env == env) & (df.fan == fan) & (df.family == fam) & (df.label == lbl)].sort_values("angle")
            ax.plot((d.angle - fan) * 1e3, d.z_err, color=color, lw=1.5, marker=marker, ms=5,
                    mec="white", mew=1.0, label=label)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(title, color=INK, fontsize=9.5)
        ax.set_xlabel("launch-angle offset [millidegrees]")
    axes[0].set_ylabel("end depth − reference [m]")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(DOCS / "fan_errors.png", dpi=150, facecolor="white")
    plt.close(fig)


def tables(df, s, meta):
    out = []
    spn = meta["seconds_per_nfev"]
    # main table
    keep = [(FAM_A, f"rtol={r:.0e}") for r in [1e-6, 1e-9, 1e-12]]
    keep += [(FAM_B, f"atol_p={a:.0e}") for a in [1e-11, 1e-12, 1e-13, 1e-14]]
    keep += [(FAM_C, f"rtol={r:.0e}") for r in [1e-8, 1e-9, 1e-10, 1e-11]]
    keep += [("reference check", "DOP853 rtol=1e-12")]
    base = s[(s.family == TODAY[0]) & (s.label == TODAY[1])].set_index("env")
    out.append("| settings | env | RHS evals / ray | cost vs today | end depth err (95%) | "
               "time err at end (95%) | time err along timefront (95%) | z jitter (rms) |")
    out.append("|---|---|---|---|---|---|---|---|")
    fam_short = {FAM_A: "A", FAM_B: "B", FAM_C: "C", "reference check": "ref"}
    for fam, lbl in keep:
        for env, _ in ENVS:
            r = s[(s.env == env) & (s.family == fam) & (s.label == lbl)].iloc[0]
            out.append(
                f"| {fam_short[fam]}: {lbl} | {env} | {r.nfev:,.0f} | {r.nfev / base.loc[env, 'nfev']:.1f}× | "
                f"{r.z95:.3g} m | {r.t95 * 1e3:.3g} ms | {r.tf95 * 1e6:.3g} µs | {r.jit:.3g} m |"
            )
    out.append("")
    out.append(f"Wall time per RHS evaluation (serial, this machine): "
               + ", ".join(f"{k} {v * 1e6:.1f} µs" for k, v in spn.items()))
    out.append("")
    # atol_t / atol_z sensitivity
    out.append("| settings (rtol = 1e-9, atol_p = 1e-13) | env | RHS evals / ray | end depth err (95%) |")
    out.append("|---|---|---|---|")
    for fam, lbls in [("B: rtol=1e-9, vary atol_p", ["atol_p=1e-13"]),
                      ("D: rtol=1e-9, atol_p=1e-13, vary atol_t", ["atol_t=1e-03", "atol_t=1e-09", "atol_t=1e-12"]),
                      ("E: rtol=1e-9, atol_p=1e-13, vary atol_z", ["atol_z=1e-03", "atol_z=1e-09"])]:
        for lbl in lbls:
            for env in ["gm"]:
                r = s[(s.env == env) & (s.family == fam) & (s.label == lbl)].iloc[0]
                name = "atol_t = atol_z = 1e-6" if fam.startswith("B") else lbl.replace("=", " = ")
                out.append(f"| {name} | {env} | {r.nfev:,.0f} | {r.z95:.3g} m |")
    out.append("")
    # per-fan conditioning
    out.append("| env | fan | bottom / surface bounces | reference: end-depth spread across fan | "
               "largest jump between neighbouring rays | today: max end-depth err | proposed: max end-depth err | "
               "check reference: max end-depth err |")
    out.append("|---|---|---|---|---|---|---|---|")
    for env in ["gm", "gm_bathy"]:
        d = df[df.env == env]
        ref = d[d.family == "reference"]
        for fan, g in ref.groupby("fan"):
            z = g.sort_values("angle").z_end.values

            def mx(fam, lbl):
                x = d[(d.fan == fan) & (d.family == fam) & (d.label == lbl)]
                return np.nanmax(np.abs(x.z_err))

            out.append(
                f"| {env} | {fan:+d}° | {g.n_bottom.median():.0f} / {g.n_surface.median():.0f} | {np.ptp(z):.3g} m | "
                f"{np.max(np.abs(np.diff(z))):.3g} m | {mx(*TODAY):.3g} m | {mx(*PROPOSED):.3g} m | "
                f"{mx('reference check', 'DOP853 rtol=1e-12'):.3g} m |"
            )
    (DOCS / "tables.md").write_text("\n".join(out) + "\n")


def main():
    df, meta = analysis.load()
    s = analysis.summary(df, meta)
    s.to_csv(HERE / "results" / "summary.csv", index=False)
    frontier(s)
    fan_errors(df)
    tables(df, s, meta)


if __name__ == "__main__":
    main()
