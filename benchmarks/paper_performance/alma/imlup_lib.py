"""Pure helpers of the IM Lup MaxEnt speed comparison (numpy and stdlib only; no virgil, no torch, no jax at import).

Everything both environments need lives here, so the MPoL environment (torch, mpol; no virgil, no jax) and the virgil
environment (jax; no torch) run the same definitions:

* the common problem (``Problem``): grid, MPoL's entropy constants, lambda_M, the shared flat start;
* the layout map between MPoL's packed image (Jy/arcsec^2) and virgil's pixel flux (Jy/pixel, row 0 North): ``pack`` / ``unpack``;
* the synthetic and decimated data of the ``--tiny`` smoke path;
* time-to-target extraction (``time_to_target``), the matched target (``make_target``) and the row (``build_row``).

Conventions are those of ``virgil_bridge/mpol.py`` and ``docs/alma_conventions.md`` ("MPoL and virgil.radio"); the tests check
this module's map against an exact numpy DFT, so no environment has to import another's code to trust it.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ARCSEC = np.pi / 180.0 / 3600.0
MAS = ARCSEC / 1000.0

# MPoL's own numbers (the IM Lup example's sgd.py): entropy prior_intensity and tot_flux, lambda_M, grid. virgil_bridge.alma.MPOL
# holds the same values (``test_constants_match_virgil_bridge`` checks them where that module imports).
NPIX, PIXEL_MAS = 1028, 5.0
PRIOR, F_TOT, LAM_M = 1e-4, 0.253, 1e-9
BASE_CUBE_INIT = -3.0          # MPoL's BaseCube fills base_cube with -3, mapped through softplus
BATCH, LR = 40000, 1e-2        # sgd.py: --batch-size default, and the paper run's --lr


def softplus(x):
    x = np.asarray(x, float)
    return np.logaddexp(0.0, x)


def softplus_inverse(y):
    y = np.asarray(y, float)
    return y + np.log(-np.expm1(-y))


def pack(sky):
    """virgil layout (row 0 North, column 0 East) -> MPoL packed layout (``virgil_bridge.mpol.pack``)."""
    return np.fft.ifftshift(np.asarray(sky)[::-1, ::-1])


def unpack(packed):
    """MPoL packed layout -> virgil layout (``virgil_bridge.mpol.unpack``)."""
    return np.fft.fftshift(np.asarray(packed))[::-1, ::-1]


@dataclass
class Problem:
    """One IM Lup problem, shared by both codes (written to each run's ``run.json`` and compared by the scorer)."""

    npix: int = NPIX
    pixel_mas: float = PIXEL_MAS
    lam_m: float = LAM_M
    n_vis: int = 0
    start_flux_jy: float | None = None    # None: MPoL's own start, softplus(-3) in every pixel
    shat: str | None = None
    data: str | None = None
    tiny: bool = False

    @property
    def cell_arcsec(self) -> float:
        return self.pixel_mas / 1000.0

    @property
    def start_jy_arcsec2(self) -> float:
        """The shared flat start, Jy/arcsec^2 per pixel: MPoL's softplus(-3) unless ``start_flux_jy`` overrides."""
        if self.start_flux_jy is None:
            return float(softplus(BASE_CUBE_INIT))
        return float(self.start_flux_jy / (self.npix**2 * self.cell_arcsec**2))

    @property
    def start_flux(self) -> float:
        return self.start_jy_arcsec2 * self.npix**2 * self.cell_arcsec**2

    @property
    def start_base_cube(self) -> float:
        """The base-cube value whose softplus is the start (exactly -3 for MPoL's own)."""
        return BASE_CUBE_INIT if self.start_flux_jy is None else float(softplus_inverse(self.start_jy_arcsec2))

    @property
    def lam_r(self) -> float:
        """C4: MPoL's batch loss -lnL_b/(2 n_b) + lambda_M S_M has the stationary points of -lnL + 2 N lambda_M S_M."""
        return 2.0 * self.n_vis * self.lam_m

    @property
    def q_prime(self) -> float:
        """MPoL's prior intensity in pixel flux: p dx^2 (Jy per pixel)."""
        return PRIOR * self.cell_arcsec**2

    @property
    def q_skilling(self) -> float:
        """The default image q of virgil's Skilling-form entropy sum[f ln(f/q) - f + q] that equals MPoL's sum f ln(f/q') up to the constant n q:
        its gradient c ln(f/q) must equal c (ln(f/q') + 1), so q = q' / e."""
        return self.q_prime / float(np.e)

    def same_problem(self, other: dict) -> list[str]:
        """Keys on which ``other`` (another run's ``problem`` dict) differs from this one; the scorer refuses a pair that differs."""
        mine = asdict(self)
        return [k for k in mine if k not in ("data",) and mine[k] != other.get(k)]


def f_to_packed(f, npix):
    """virgil pixel flux (Jy/pixel, flat or 2-D) -> MPoL's packed image in Jy/arcsec^2 given the pixel size ``cell`` arcsec (caller divides)."""
    return pack(np.asarray(f, float).reshape(npix, npix))


def mpol_entropy_term(f, problem: Problem) -> float:
    """``lam_R S_M`` for pixel flux ``f`` (Jy/pixel): MPoL's entropy (1/F_tot) sum I ln(I / p), I = f / dx^2 in Jy/arcsec^2, at lam_R = 2 N lambda_M.
    The common objective's regulariser, written once and used to score both codes. Zero pixels contribute zero (x ln x -> 0)."""
    f = np.asarray(f, float).ravel()
    q = problem.q_prime
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(f > 0, f * np.log(np.where(f > 0, f, 1.0) / q), 0.0)
    return problem.lam_r / (F_TOT * problem.cell_arcsec**2) * float(s.sum())


def entropy_coefficient(problem: Problem) -> float:
    """c = lam_R / (F_tot dx^2): the coefficient of sum f ln(f / q') in ``mpol_entropy_term`` (and virgil's ``w / F`` of the same objective)."""
    return problem.lam_r / (F_TOT * problem.cell_arcsec**2)


# ----------------------------------------------------------------------------------------------------------------
# tiny data
# ----------------------------------------------------------------------------------------------------------------


def exact_vis(f, u, v, npix, pixel_mas):
    """V(u, v) = sum f exp(-2 pi i (u x + v y)) for pixel flux ``f`` in virgil's layout with virgil's half-pixel map (``dra = ddec = -dx/2``): pixel
    (r, c) sits ``((n-2)/2 - c) dx`` East and ``((n-2)/2 - r) dx`` North. Exact, O(n_vis n_pix); the reference of the tests."""
    n = npix
    dx = pixel_mas * MAS
    k = ((n - 2) / 2.0 - np.arange(n)) * dx
    x, y = np.meshgrid(k, k)            # x[r, c] East, y[r, c] North
    f = np.asarray(f, float).reshape(n, n)
    out = np.empty(len(u), complex)
    for i in range(0, len(u), 2000):
        ui, vi = np.asarray(u[i:i + 2000])[:, None], np.asarray(v[i:i + 2000])[:, None]
        out[i:i + 2000] = (np.exp(-2j * np.pi * (ui * x.ravel() + vi * y.ravel())) * f.ravel()).sum(axis=1)
    return out


def tiny_truth(npix, pixel_mas, flux=0.25):
    """A bright inclined ring with a faint blob and a floor, pixel flux in virgil's layout (unit sum times ``flux``)."""
    k = ((npix - 2) / 2.0 - np.arange(npix)) * pixel_mas
    east, north = np.meshgrid(k, k)
    r = np.hypot(east, north / 0.7)
    img = np.exp(-0.5 * ((r - 0.30 * npix * pixel_mas / 2) / (0.06 * npix * pixel_mas / 2)) ** 2)
    img += 0.3 * np.exp(-0.5 * ((east - 0.1 * npix * pixel_mas) ** 2 + (north + 0.15 * npix * pixel_mas) ** 2) / (0.05 * npix * pixel_mas) ** 2)
    img += 1e-3
    return flux * img / img.sum()


def make_tiny_data(out_dir, *, npix=32, pixel_mas=25.0, n_per_ddid=1500, sigma=0.01, seed=0):
    """Synthetic ``ddid_NN.npz`` files (the keys ``virgil_bridge.alma.load_npz`` reads: u, v in lambda, re, im, weight, freq, ddid, obsid): three
    ddids in two observations, baselines inside 0.6 of the grid's Nyquist limit, V from ``tiny_truth`` plus complex noise. Returns the directory."""
    rng = np.random.default_rng(seed)
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    truth = tiny_truth(npix, pixel_mas)
    qmax = 0.6 / (2 * pixel_mas * MAS)
    for i, obs in enumerate((0, 0, 1)):
        u, v = rng.uniform(-qmax, qmax, (2, n_per_ddid))
        vis = exact_vis(truth, u, v, npix, pixel_mas) + sigma * (rng.standard_normal(n_per_ddid) + 1j * rng.standard_normal(n_per_ddid))
        np.savez(d / f"ddid_{i:02d}.npz", u=u, v=v, re=vis.real, im=vis.imag, weight=np.full(n_per_ddid, 1.0 / sigma**2),
                 freq=np.full(n_per_ddid, 230e9), ddid=np.int64(i), obsid=np.int64(obs))
    return d


def decimate_data(src, out_dir, *, npix=64, pixel_mas=25.0, max_per_ddid=4000, nyquist_fraction=0.6):
    """A small cropped and decimated copy of the real per-ddid npz files for the tiny path: points inside ``nyquist_fraction`` of the coarse grid's Nyquist
    limit (so the coarse grid sees the data it can represent), every k-th so at most ``max_per_ddid`` remain. Returns ``(directory, n_points)``."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    qmax = nyquist_fraction / (2 * pixel_mas * MAS)
    total = 0
    for p in sorted(Path(src).glob("ddid_*.npz")):
        z = dict(np.load(p))
        keep = np.flatnonzero((np.abs(z["u"]) < qmax) & (np.abs(z["v"]) < qmax))
        keep = keep[:: max(1, int(np.ceil(len(keep) / max_per_ddid)))]
        out = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(z["u"]) else v) for k, v in z.items()}
        if not len(keep):
            continue
        np.savez(d / p.name, **out)
        total += len(keep)
    return d, total


# ----------------------------------------------------------------------------------------------------------------
# time to target, target, row
# ----------------------------------------------------------------------------------------------------------------


def time_to_target(records, target):
    """First record at or below ``target``. ``records``: dicts with ``t`` (seconds on the code's own training clock, scoring and snapshot writing excluded) and
    ``J`` (the common objective), in any order. Returns ``dict(reached, t_hit, t_interp, J_hit, index, J_best, t_best, n)``: ``t_hit`` is the time of the first
    record at or below the target (a conservative figure, the one used as the timing); ``t_interp`` is the linear interpolation of J in t between the previous
    record and that one (equal to ``t_hit`` for a hit on the first record); ``J_best`` the lowest J seen. Not reached: ``t_hit`` is None."""
    recs = sorted(records, key=lambda r: r["t"])
    if not recs:
        raise ValueError("no records")
    best = min(recs, key=lambda r: r["J"])
    out = dict(reached=False, t_hit=None, t_interp=None, J_hit=None, index=None, J_best=float(best["J"]), t_best=float(best["t"]), n=len(recs))
    for i, r in enumerate(recs):
        if r["J"] <= target:
            out.update(reached=True, t_hit=float(r["t"]), J_hit=float(r["J"]), index=i)
            if i == 0 or recs[i - 1]["J"] <= r["J"]:
                out["t_interp"] = float(r["t"])
            else:
                a, b = recs[i - 1], r
                out["t_interp"] = float(a["t"] + (target - a["J"]) / (b["J"] - a["J"]) * (b["t"] - a["t"]))
            break
    return out


def converged_objective(records):
    """A run's converged objective: the lowest common objective over its iterates."""
    return float(min(r["J"] for r in records))


def make_target(converged: dict, j_start: float, *, tol_frac=1e-3, tol_abs=0.0, fixed=None):
    """The matched target (``converged``: code -> converged objective). ``target = max(converged) + tol``, the worse of the codes' converged objectives plus a
    declared tolerance ``tol = max(tol_abs, tol_frac * (j_start - max(converged)))`` (a fraction of the objective drop from the shared start to the worse
    converged value). ``fixed`` overrides the target with a declared value (tolerance reported as 0)."""
    worst = max(converged.values())
    if fixed is not None:
        return dict(target=float(fixed), tol=0.0, worse_converged=float(worst), worse_code=max(converged, key=converged.get), j_start=float(j_start),
                    converged={k: float(v) for k, v in converged.items()}, rule="declared", tol_frac=None, tol_abs=None)
    tol = max(float(tol_abs), float(tol_frac) * (float(j_start) - worst))
    out = dict(target=float(worst + tol), tol=float(tol), worse_converged=float(worst), worse_code=max(converged, key=converged.get), j_start=float(j_start),
               converged={k: float(v) for k, v in converged.items()}, rule="worse converged + tol", tol_frac=float(tol_frac), tol_abs=float(tol_abs))
    if not worst < j_start:           # a code that never went below the shared start would make the target its own t = 0 iterate
        out.update(valid=False, why_invalid=f"{out['worse_code']} never went below J_start ({worst:.9g} >= {j_start:.9g})")
    return out


EMITTED_FLAGS = ("single_run", "target_set_by_budget", "target_invalid")      # every flag build_row can emit; main() checks them against common.FLAGS at the start of a run
BUDGET_TAIL = 0.1                     # the worse code's best iterate in the last 10 % of its run: still descending when the budget ended
TOL_FRACS = (1e-2, 1e-3, 1e-4)        # the declared tolerances the sensitivity of the time to target is reported at


def set_by_budget(scored, wall_s):
    """True when the run's lowest objective came in the last ``BUDGET_TAIL`` of its wall time, i.e. it was still descending when
    it stopped, so a target set from it moves with the budget (the time to that target is then conditioned on the budget)."""
    t_best = min(scored, key=lambda r: r["J"])["t"]
    return bool(wall_s and t_best >= (1.0 - BUDGET_TAIL) * wall_s)


def times_at_tolerances(scored, target, fracs=TOL_FRACS):
    """Time to target at each declared ``tol_frac`` (same worse converged value): how the timing moves with the tolerance."""
    if target.get("rule") != "worse converged + tol":
        return {}
    drop = target["j_start"] - target["worse_converged"]
    return {f"{f:g}": time_to_target(scored, target["worse_converged"] + f * drop)["t_hit"] for f in fracs}


def build_row(*, code, size, run, scored, target, device, provenance=None, settings=None):
    """The ``common.new_row`` of one code. ``run``: its ``run.json`` (timings, settings), ``scored``: its scored records (``t``, ``J``, ``chi2_per_n``, ``steps``,
    ...), ``target``: ``make_target``'s dict. ``t_warm`` is [time to the first iterate at or below the target] on the code's own clock (compile and one-off set-up
    excluded, see README); ``t_cold`` adds the problem build and the compile / warm-up. A target not reached is status ``timeout`` with what was reached."""
    import common

    ttt = time_to_target(scored, target["target"])
    reached = ttt["reached"]
    valid = target.get("valid", True)
    hit = scored[ttt["index"]] if reached else min(scored, key=lambda r: r["J"])
    recs = sorted(scored, key=lambda r: r["t"])
    acc = dict(
        objective_target=target["target"], objective_reached=ttt["J_hit"] if reached else ttt["J_best"], matched_objective=bool(reached and valid),
        target_valid=valid, target_why_invalid=target.get("why_invalid"), target_set_by_budget=target.get("set_by_budget"),
        evaluator_check=target.get("evaluator_check"), target_source=target.get("source"), t_at_tol_frac=times_at_tolerances(scored, target),
        t_resolution_s=(float(recs[ttt["index"]]["t"] - recs[ttt["index"] - 1]["t"]) if reached and ttt["index"] else 0.0),
        chi2_per_n=hit.get("chi2_per_n"), chi2_raw=hit.get("chi2_raw"), n_vis=run.get("n_vis"), steps=hit.get("steps"), optimiser=run.get("optimiser"),
        objective_best=ttt["J_best"], t_interp=ttt["t_interp"], t_best=ttt["t_best"], tol=target["tol"], target_rule=target["rule"],
        worse_converged=target["worse_converged"], worse_code=target["worse_code"], j_start=target["j_start"], converged_objective=target["converged"].get(code),
        n_scored=ttt["n"], objective="0.5 chi2 + lam_R S_M (MPoL entropy), constants of -ln L dropped; float64 direct NUFFT at eps 1e-12",
    )
    t_init, t_compile = run.get("t_init"), run.get("t_compile")
    t_hit = ttt["t_hit"]
    row = common.new_row(
        case="IM-Lup", comparison="alma", code=code, config="maxent", threads=1, size=size, status="ok" if reached else "timeout",
        t_load=run.get("t_load"), t_init=t_init, t_import=run.get("t_import"),
        t_cold=(None if not reached else (t_compile or 0.0) + t_hit),       # the schema's first call: compile + the timed run (t_init is separate)
        t_warm=[t_hit] if reached else [], n_data=run.get("n_vis"), n_param=run.get("n_param"),
        iterations=dict(steps=hit.get("steps"), **({"geq": hit.get("geq")} if hit.get("geq") is not None else {})),
        accuracy=acc, flags=["single_run"] + (["target_set_by_budget"] if target.get("set_by_budget") else []) + ([] if valid else ["target_invalid"]),
        threads_held=None,
        peak_footprint_mb=run.get("peak_gpu_gb") * 1e3 if run.get("peak_gpu_gb") is not None else None,
        settings={"task": "maxent", "case_id": "IM-Lup", "device": device, "t_compile": t_compile, "run": os.environ.get("BENCH_RUN_ID", "r1"),
                  "slurm_job_id": os.environ.get("SLURM_JOB_ID"), **({"gpu": run.get("gpu") or os.environ.get("BENCH_GPU_NAME", "")} if device == "gpu" else {}),
                  **(settings or {})},
        provenance=provenance or {},
    )
    if not reached:
        row["settings"]["reached_after_s"] = ttt["t_best"]
    assert set(row["flags"]) <= set(EMITTED_FLAGS), f"flags {row['flags']} not in EMITTED_FLAGS: add them there and to common.FLAGS"
    return row


def read_json(path):
    return json.loads(Path(path).read_text())


def fresh_run_dir(d):
    """Empty a code's run directory's snapshots and score cache before a run, so a repeat in the same ``--out`` cannot mix in a
    longer earlier run's snapshots or stale scores."""
    import shutil

    d = Path(d)
    shutil.rmtree(d / "snaps", ignore_errors=True)
    for name in ("scored.json", "final_image.npz"):
        (d / name).unlink(missing_ok=True)
    (d / "snaps").mkdir(parents=True, exist_ok=True)


def save_final_image(path, f, problem, *, code, wall_s, steps):
    """The code's final full-field image as ``final_image.npz``, for figures (it travels with the run's json; the snapshots stay node-local).

    ``image`` is pixel flux in Jy/pixel, shape (npix, npix), virgil's layout: row 0 North, column 0 East, so pixel (r, c) sits
    ``(phase_centre_pix - c) * pixel_mas`` East and ``(phase_centre_pix - r) * pixel_mas`` North of the visibilities' phase centre,
    with ``phase_centre_pix = (npix - 2) / 2`` (virgil's half-pixel map, as ``exact_vis``). The phase centre is the measurement set's
    phase direction (the ddid npz carry no RA/Dec)."""
    img = np.asarray(f, float).reshape(problem.npix, problem.npix)
    np.savez_compressed(path, image=img, unit="Jy/pixel", npix=problem.npix, pixel_mas=problem.pixel_mas, phase_centre_pix=(problem.npix - 2) / 2.0,
                        layout="row 0 North, column 0 East; offset East = (phase_centre_pix - col) * pixel_mas, North = (phase_centre_pix - row) * pixel_mas",
                        phase_centre="the measurement set's phase direction (IMLup_continuum.ms)", code=code, wall_s=float(wall_s), steps=int(steps),
                        flux_jy=float(img.sum()), lam_m=float(problem.lam_m))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=float) + "\n")
