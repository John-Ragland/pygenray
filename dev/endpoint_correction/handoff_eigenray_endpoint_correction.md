# Handoff: correct eigenray end-point times to the receiver depth

**Status:** not started. **Written:** 2026-12-04 by a Claude session, for a future implementing agent.
**Human-facing explanation (read it first):** `dev/endpoint_correction/eigenray_endpoint_correction.md` (same folder).
**Repo:** `~/Code/python_packages/pygenray` (GitHub `John-Ragland/pygenray`). Read `CLAUDE.md`
(use `uv`, sign conventions, Numba/multiprocessing notes).
**Do not push, merge or tag** unless the author asks. Work on a new local branch.

## 0. Branch base and coordination

- The NESCAFE23 workspace currently pins pygenray to `711fdcb` (in `~/Code/NESMA/NESCAFE23/uv.lock`).
  Local `main` is at `a0115f6` (adds the `ray_bbox` work, among other changes), and the checked-out branch is
  `benchmark` @ `6c0e02b`.
- Branch from `main`: `git switch -c fix/eigenray-endpoint-correction main`.
- **Before changing anything,** check whether `main` differs from `711fdcb` on the NESCAFE23
  benchmark trace (section 5, step 1). The workspace pin bump will bring in both changes, and
  the author needs to know which change moved what.
- Another pending handoff, `dev/endpoint_correction/handoff_find_eigenrays_parallel.md`, also edits
  `src/pygenray/eigenrays.py` (parallel scaling). Keep this change small and self-contained so
  the two can be rebased onto each other. Don't restructure the pool code.

## 1. Problem (short)

`find_eigenrays` (regula falsi on launch angle, `src/pygenray/eigenrays.py`) accepts a ray when
`abs(ray.z[-1] + receiver_depth) < ztol` and returns it unchanged. The ray's end-depth map
z_end(θ) is noisy at the 1e-5° scale (±100 m between neighbouring rays), so the accepted miss is
effectively random within ±ztol. Callers read `eigs.ts[ridx][:, -1]` as the arrival time, which
carries an error of p_z · miss (0.11–0.39 ms/m; ±1–4 ms at ztol = 10 m). This was verified on
NESCAFE23 tx 0. The (t, z_end) pairs lie on a smooth timefront to sub-µs, so a first-order
correction along the timefront removes the error. After correction the noise is 1–3 µs, rigid
bottom offsets reproduce 2·Σ sin θ_g / c_b to ~1%, and identical retraces stay bit-exact.

## 2. Conventions (verify, don't assume)

- `Ray.z = -y[1, :]` and `Ray.p = -y[2, :]` (`src/pygenray/ray_objects.py:55-57`). The eigenray
  acceptance test is `abs(ray.z[-1] + receiver_depth) < ztol`, with `receiver_depth` positive, so
  the stored `z` is negative-down at the receiver.
- **Validated formula** (scratch `bathy_sens/common.py::t_corr`, also used by
  `lm_test/lm_driver.py --miss-correct`, both checked against physics):

  ```
  miss  = -z_end - receiver_depth        # = -(ray.z[-1] + receiver_depth)
  t_rx  = t_end + p_end * miss           # p_end = ray.p[-1] (stored convention)
  ```

  This is equivalent to `t_rx = t_end - ray.p[-1] * (ray.z[-1] + receiver_depth)`.
- The section 4 tests pin the sign independently. A wrong sign roughly doubles the error
  instead of removing it, so the rigid-offset and ztol-independence tests will fail.

## 3. Changes

### 3a. `src/pygenray/eigenrays.py`

1. Add `correct_endpoint: bool = True` to `find_eigenrays` (document it). Pass it through to
   `_find_single_eigenray` in both the parallel args tuple and the sequential call. Keep
   `**kwargs` going to `shoot_ray` unchanged, so `correct_endpoint` must not leak into it.
2. Add `fallback_ztol: float | None = None` (default `2 * ztol` when None; `0` disables the
   fallback).
3. In `_find_single_eigenray`:
   - Track the best ray seen (smallest `abs(ray.z[-1] + receiver_depth)`) across iterations,
     including the first shot.
   - On acceptance (`< ztol`), and on hitting `max_iter` when the best miss is
     `< fallback_ztol`, return the best ray after applying the correction (if
     `correct_endpoint`).
   - Otherwise return None, as today.
   - Correction, applied to a copy of the ray's last sample:
     ```python
     miss = ray.z[-1] + receiver_depth            # signed, stored convention
     ray.t_end_raw = float(ray.t[-1])
     ray.z_end_raw = float(ray.z[-1])
     ray.depth_miss = float(miss)
     ray.endpoint_corrected = True
     ray.t[-1] = ray.t[-1] - ray.p[-1] * miss
     ray.z[-1] = -receiver_depth
     ```
     Check that `ray.t` and `ray.z` are not views shared with another object before writing in
     place. Copy them if in doubt.
   - Set `ray.depth_miss` even when `correct_endpoint=False`, so callers can monitor it.
   - Keep the existing `ray.launch_angle = -ray.launch_angle` sign flip exactly once on
     whichever ray is returned. Don't flip twice when returning a ray retained from an earlier
     iteration.
4. **Bug fix:** the parallel branch records failures with a stale `k` after the loop
   (`failed_eray_theta_brackets[rd_idx].append((theta1s[k], theta2s[k]))`). Iterate
   `for k, result in enumerate(results)`.
5. Rays that were *not* accepted are left exactly as today.

### 3b. `src/pygenray/ray_objects.py` (`EigenRays.__init__`)

- Collect per-eigenray arrays: `self.depth_miss[ridx]`, `self.t_end_raw[ridx]` and
  `self.endpoint_corrected[ridx]` (NaN / False where the attribute is missing, e.g. rays built
  elsewhere).
- `RayFan` concatenation (`RayFan(eigenray_dict[ridx])`) must carry the corrected `t[-1]` and
  `z[-1]` into `ts`/`zs`. It should, since it stacks `ray.t` and `ray.z`; confirm with a test.
- `received_angles` keeps using the traced end state, as today. Don't recompute it at the
  corrected depth. Document that the angle and `ps[..., -1]` are the traced ray's, at
  `z_end_raw`.
- If `save_mat` is used, include the new fields.

### 3c. Docs

- Docstrings of `find_eigenrays` and `EigenRays`: state that `ts[..., -1]` / `zs[..., -1]` are
  corrected to the receiver depth by default, give the formula, and give its validity (first
  order; error ≈ ½ ∂p_z/∂z · miss²; invalid across a caustic/cusp or a boundary).
- README/CHANGELOG entry if the repo keeps one. Bump the version per the repo's convention
  (hatch-vcs: a tag the author makes; don't tag).

## 4. Tests (`tests/`, add `tests/test_eigenray_endpoint.py`)

Use small, fast environments: `munk_ssp()` range-independent, flat bottom deep enough to avoid
bounces for the refracted test, plus one bottom-bouncing case. Keep runtime to seconds (few
receiver depths, `num_workers=1` or ≤ 5 brackets so the sequential path runs). Add one test that
forces the parallel path with a small pool.

1. **Sign/magnitude:** for each returned eigenray, `abs(ts[:, -1] - (t_end_raw - p_end*miss)) ==
   0` and `zs[:, -1] == -rd`.
2. **ztol independence:** corrected times at `ztol=10` vs `ztol=1` agree to ≤ 10 µs for every
   common ray id. Raw times are allowed (expected) to differ by ms.
3. **Physics of a rigid bottom offset** (bottom-bouncing case): shift the bathymetry by +1 mm and
   +1 m, **rebuilding `OceanEnvironment2D`** each time (mutating `.bathymetry` does not update
   slopes). Δt_corrected ≈ 2·Σ_bounces sin θ_g / c_b · Δh within a few %, and the 1 mm Δt is in
   µs (assert < 50 µs), not ms.
4. **Determinism:** two identical calls give bit-identical `ts`.
5. **Fallback:** with `max_iter` tiny (e.g. 1), rays are returned with
   `abs(depth_miss) < fallback_ztol` and corrected. With `fallback_ztol=0`, behaviour matches
   the old drop-on-fail.
6. **`correct_endpoint=False`:** reproduces the pre-change `ts` exactly (bit-identical to `main`
   for the same inputs) and still populates `depth_miss`.
7. **Failed-bracket bookkeeping:** the recorded brackets are the ones that failed.
8. Existing tests: `tests/test_physics.py::test_regression` uses stored fixtures. If it covers
   eigenray times, regenerate with `uv run pytest --regenerate-physics tests/` **only after**
   confirming that the change is the expected correction. Say which fixtures changed and by how
   much.

Run `uv run pytest tests/` and the repo's lint (ruff/pylint per its config).

## 5. Validation against NESCAFE23 (read-only there)

Do this from the workspace `~/Code/NESMA/NESCAFE23` **without editing its lock**. Use a throwaway
venv or `uv run --with-editable ~/Code/python_packages/pygenray ...` from the scratch dir. Never
`uv sync` bare in the workspace. Don't write under `~/Data`.

1. Baseline: trace NESCAFE23 tx 0 at the saved E12 θ0 with pygenray `711fdcb`, then `main`.
   Report the max per-arrival difference. Expect bit-exact or µs; anything larger is a separate
   change the author must know about.
2. With the fix: corrected times should match the scratch reference corrected times
   (`/tmp/claude-17558/-home-john-ragland-Code-NESMA-NESCAFE23/ed72492e-636f-4722-82a4-5db9ce704489/scratchpad/bathy_sens/exp1.pkl`,
   `exp2_offsets.pkl`, if the scratchpad still exists) to ~µs. Otherwise recompute with
   `bathy_sens/common.py`.
3. Bathymetry v2 vs v3 profiles: reference-arrival `+6_b3s3` change ≈ +2.4 µs (was −1.785 ms raw).

## 6. Out of scope here (note in the hand-back, don't do)

- **Workspace pin bump** (`uv.lock`) and the NESCAFE23 cache-key change (add pygenray version to
  `n23_inversion_ragland` forward/eigenray caches). These are in the NESCAFE23 release plan
  (`projects/n23_inversion_ragland/public_release_audit_agent.md`, task A1e).
- **Downstream fixes:**
  - the same-id eigenray collision rule in `acoustic_inversion` (`enumerate_disambiguated_arrivals`, smallest |launch angle|);
  - the wrong `bottom_depth` Jacobian column (`_ray_jacobian_bottom_depth`, should be 2·Σ sin θ_g / c_b).
- **Default on vs off:** implement default `True`. The author still has to decide whether
  NESCAFE23's `n23_fluctuations_ragland` (public, submitted) must be shielded. Flag it, don't
  decide it.
- **The root cause of the z_end(θ) noise** (integration error vs. sensitive dynamics vs. ±1 step
  event functions / linear-vs-cubic bottom inconsistency in `launch_rays.py`) is unexplained.
  Don't attempt it here. You may add one diagnostic: the spread of `depth_miss` per call.

## 7. Hand-back

Report: branch name and commits (unpushed), files changed, test results (including the old→new
regression fixture deltas), the section 5 validation numbers, and any deviation from this note
with its reason.
