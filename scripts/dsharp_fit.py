"""The production virgil MaxEnt fit of one DSHARP / HL Tau target (GPU), PR-A of ``reports/dsharp-convergence-plan.md`` (virgil-paper, rev 2).

    dsharp_fit.py MODE --target KEY --data DIR --out DIR [--info info.json] [--shat DIR] [--probe probe.json] [options]

MODE is ``probe`` (stage S1: no image fit; the gate G1 numbers), or one of the run modes ``s3`` (certification pilot), ``s4`` (diagnosis) and ``s5``
(production). ``--data`` holds ``ddid_NN.npz`` (the vv format of ``external_bridge/alma_worker.py read``).

The production model (plan section 3, 5.1): ``virgil.LinearImage`` in sqrt-pixels, the pixels own the flux (``fit_flux=False``), classic MEM
(``MaxEntropy`` on the unblurred pixels, flat default), a flat start, fitted per-observation gains and spread offsets, error scales fixed at 1 on weights
rescaled by the model-free pair scatter, the spectral index fixed (decision 8), and the chi^2 engine set explicitly to ``toeplitz`` and read back from the term.
Never ``chi2="auto"``: it falls back to the direct engine with fitted offsets and would change the cost silently.

``probe`` writes ``probe.json``: the weights (s^2 per window, and per window x baseline bin where it varies by more than 20%), the model-free spectral
index, each observation's model-free shift against an offsets-only fit and the pre-alignment rule's verdict, the agreement of the Toeplitz and direct
engines on the production model, and the timings. The run modes read it (``--probe``) and apply its weights and shifts, so one record decides everything.

Run modes fit the lambda ladder (strongest first, each rung warm-started from the last), the held-out folds (fold 0 is the test fold and tunes nothing;
folds 1-3 tune, one left out each) and pick lambda by the one-standard-error rule. Every round checkpoints (``values.npz``) and the result records both commits.
Certification (the tests of plan section 5.3 and checks C1-C6) is PR-B's ``alma_certify``: ``--certify module:function`` plugs it in; without it a result says
``certified: null``. The optimiser is behind ``OPTIMISERS`` (``--optimiser name`` or ``module:function``); the default is G2's pick, truncated Newton-CG (``alma_optim.newton_cg``, run to the stop test by ``alma_certify.production_optimiser``; ``lbfgsb_newton`` is C4's runner-up, ``lbfgs`` virgil's L-BFGS).
S3 and S5 certify by default (``--certify`` omitted: ``alma_certify:certify``).
"""

import argparse
import json
import os
import pathlib
import pkgutil
import re
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crosscheck import dsharp as ds  # noqa: E402

# ---------------------------------------------------------------------------------------------------- constants (plan sections 3, 5.2, decisions 1-3, 8)
LADDER = (1e6, 3e5, 1e5, 3e4, 1e4, 3e3)  # w/s^2, strongest first; s = 1 after the rescale, so this is w. The last is about the inherited value
K_FOLDS, TEST_FOLD, TUNING_FOLDS = 4, 0, (1, 2, 3)
BOX_MAS = 20.0  # the Toeplitz offsets' box
AGREE_MAS = 5.0  # model-free shift and offsets-only fit agree within this: pre-align
BOX_EDGE = 0.05  # a residual offset within this fraction of the box is reported as near it (alma_certify C6)
BIN_VARIATION = 0.20  # s^2 varying by more than this across baseline bins of a window: rescale per bin
N_BINS = 4
ALPHA_SIGMA = 2.0  # decision 8: fix alpha at the model-free value when it differs from 0 by more than this many sigma
SHIFT_QCUT = 4e5  # wavelengths: below this a 50 mas shift is under 0.5 rad of phase, so the phase slope needs no unwrapping
SHIFT_CELL = 5e3  # wavelengths: the uv cell in which two observations' visibilities are compared
MAS = np.pi / 180.0 / 3600.0 / 1000.0  # radians per mas
PRODUCTION_OPTIMISER, RUNNER_UP = "newton_cg", "lbfgsb_newton"  # gate G2 (S2 tier A, ~/data/alma_optim_s2/g2-readout.md): production and C4's independent path
CERTIFY = "virgil_bridge.alma_certify:certify"
CONVERGED_WHY = ("c8", "converged")  # an optimiser stop that is not a cap; any other stop is a failed fit
CHI2_ENGINES = ("direct", "toeplitz")  # never "auto"
GATE_LOSS_REL, GATE_GRAD_REL, GATE_HVP_COST = 1e-10, 1e-8, 4.0  # G1


def say(*a):
    print(*a, flush=True)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def heaviest_obs(obs, weight):
    """The observation with the largest total weight: the gauge (gain 1, offset 0) of the fit."""
    ids = np.unique(obs)
    return int(ids[np.argmax([float(weight[obs == o].sum()) for o in ids])])


def provenance(env=None):
    """The commits under test, as AGENTS.md requires of a result: virgil's (the read-only snapshot a job pinned, whose directory is named for the commit,
    else the installed one) and virgil-validation's (the checkout's, else the job's ``PIN_COMMIT``)."""
    from evidence import meta

    env = os.environ if env is None else env
    src = dict(meta.virgil_source())
    pinned = env.get("PIN_VIRGIL_SRC")
    if pinned and re.fullmatch(r"[0-9a-f]{40}", pathlib.Path(pinned).parent.name):
        src = dict(commit=pathlib.Path(pinned).parent.name, url=pinned, dirty=False)  # a snapshot is read-only
    return dict(virgil_commit=src.get("commit"), virgil_dirty=src.get("dirty"), virgil_source=src.get("url"),
                validation_commit=meta.own_commit() or env.get("PIN_COMMIT"), pins=env.get("PIN_DESC"))


# ---------------------------------------------------------------------------------------------------- the data: one dict per ddid file
def load_arrays(directory):
    """The ``ddid_NN.npz`` files of ``directory`` as dicts (the form ``virgil_bridge.alma.load_npz`` takes), so weights and visibilities can be
    adjusted before virgil sees them."""
    files = sorted(pathlib.Path(directory).expanduser().glob("ddid_*.npz"))
    if not files:
        raise FileNotFoundError(f"no ddid_*.npz in {directory}")
    return [dict(np.load(f)) for f in files]


def _vis(z):
    return np.asarray(z["vis"]) if "vis" in z else np.asarray(z["re"], float) + 1j * np.asarray(z["im"], float)


def _set_vis(z, vis):
    if "vis" in z:
        z["vis"] = vis
    else:
        z["re"], z["im"] = vis.real, vis.imag


def obs_of(zs):
    """The observation id of each file."""
    return np.array([int(z["obsid"]) for z in zs])


def pair_scatter(z):
    """The time-adjacent pair differences of one ddid file: ``(q, z2)`` per pair, with ``q`` the baseline length (wavelengths) and
    ``z2 = (dRe^2 + dIm^2) / (2 (1/w_i + 1/w_j))``, whose mean is the model-free s^2 (virgil ``sigma_scale``). Samples of one baseline, channel and scan are
    paired in time order without overlap; the result needs ``time``, ``ant1`` and ``ant2`` (``chan`` and ``scan`` are used when present), else None."""
    if any(k not in z for k in ("time", "ant1", "ant2", "scan")) or ("chan" not in z and "freq" not in z):
        return None  # without the scan and a channel key, pairs could straddle scans or channels
    n = len(z["u"])
    zeros = np.zeros(n, int)
    chan = np.asarray(z["chan"]) if "chan" in z else np.round(np.asarray(z["freq"], float) / 1e3).astype(np.int64)  # the channel from its frequency (1 kHz)
    keys = [np.asarray(z["ant1"]), np.asarray(z["ant2"]), chan, np.asarray(z["scan"])]
    order = np.lexsort((np.asarray(z["time"]), keys[3], keys[2], keys[1], keys[0]))
    key = np.stack(keys)[:, order]
    first = np.concatenate([[True], np.any(key[:, 1:] != key[:, :-1], axis=0)])
    gid = np.cumsum(first) - 1
    pos = np.arange(n) - np.flatnonzero(first)[gid]
    i = np.flatnonzero((pos % 2 == 0) & (np.arange(n) + 1 < n))
    i = i[gid[np.minimum(i + 1, n - 1)] == gid[i]]
    a, b = order[i], order[i + 1]
    if "t_int_s" in z:  # the successive-difference rule of crosscheck.alma: only integrations one dump apart pair (a strided subsample does not)
        dt = np.asarray(z["time"], float)[b] - np.asarray(z["time"], float)[a]
        keep = (dt > 0) & (dt <= 1.5 * float(np.asarray(z["t_int_s"]).ravel()[0]))
        a, b = a[keep], b[keep]
    if len(a) == 0:
        return None
    vis, w = _vis(z), np.asarray(z["weight"], float)
    d = vis[a] - vis[b]
    z2 = (d.real**2 + d.imag**2) / (2.0 * (1.0 / w[a] + 1.0 / w[b]))
    q = np.hypot(np.asarray(z["u"], float)[a], np.asarray(z["v"], float)[a])
    return q, z2, np.asarray(z["scan"])[a]


def weight_plan(zs, shat=None, n_bins=N_BINS, variation=BIN_VARIATION):
    """The model-free weight scales: per window (ddid) s^2 from the pair scatter, and its spread over ``n_bins`` baseline bins (equal pair counts).
    Where the bins differ by more than ``variation`` (max - min over mean) ``per_bin`` is set and the rescale is per (window, bin). Without the pair columns
    the window's ``shat`` (``--shat``: ``ddid_NN.json``) stands in and nothing is binned. ŝ^2 is an upper bound (sky or phase changing inside a pair
    adds to it), exact for constant signal."""
    plan = {}
    for z in zs:
        d = int(z["ddid"])
        ps = pair_scatter(z)
        if ps is None:
            if shat is None or d >= len(shat):
                raise ValueError(f"ddid {d}: no time/ant1/ant2 in its npz and no --shat to take the model-free scale from")
            plan[d] = dict(s2=float(shat[d]) ** 2, n_pairs=None, source="shat", per_bin=False, edges=[], s2_bins=[], by_scan={})
            continue
        q, z2, scan = ps
        edges = np.quantile(q, np.linspace(0, 1, n_bins + 1)[1:-1])
        b = np.searchsorted(edges, q)
        s2_bins = np.array([z2[b == k].mean() if np.any(b == k) else np.nan for k in range(n_bins)])
        s2 = float(z2.mean())
        spread = float(np.nanmax(s2_bins) - np.nanmin(s2_bins)) / s2
        by_scan = {int(s): float(z2[scan == s].mean()) for s in np.unique(scan)}
        plan[d] = dict(s2=s2, n_pairs=int(len(z2)), source="pairs", per_bin=bool(spread > variation), bin_spread=spread, edges=edges.tolist(),
                       s2_bins=s2_bins.tolist(), by_scan=by_scan)
    return plan


def apply_weights(zs, plan):
    """Rescale each window's weights by its s^2 (per bin where ``plan`` says): ``w' = w / s^2``, so the fit takes s = 1."""
    out = []
    for z in zs:
        z = dict(z)
        p = plan[int(z["ddid"])]
        w = np.asarray(z["weight"], float)
        if p["per_bin"]:
            b = np.searchsorted(np.asarray(p["edges"]), np.hypot(np.asarray(z["u"], float), np.asarray(z["v"], float)))
            z["weight"] = w / np.asarray(p["s2_bins"])[b]
        else:
            z["weight"] = w / p["s2"]
        out.append(z)
    return out


# ---------------------------------------------------------------------------------------------------- spectral index (decision 8)
def short_baseline_flux(z, fraction=0.01, qmax=None):
    """``(flux, error)`` of one window: the weighted mean of Re V on the baselines shorter than ``qmax`` wavelengths (default: the shortest ``fraction`` of
    them) and its standard error. ``spectral_index`` passes one ``qmax`` for every window, so each selects the same angular scale of a resolved source."""
    q = np.hypot(np.asarray(z["u"], float), np.asarray(z["v"], float))
    k = np.argsort(q)[: max(1, int(len(q) * fraction))] if qmax is None else np.flatnonzero(q <= qmax)
    if len(k) == 0:
        k = np.argsort(q)[:1]
    w = np.asarray(z["weight"], float)[k]
    return float(np.sum(w * _vis(z).real[k]) / w.sum()), float(1.0 / np.sqrt(w.sum()))


def spectral_index(zs):
    """The model-free spectral index alpha (flux ~ nu^alpha) and its error from the windows' short-baseline fluxes, with a free level per observation
    (the gains differ between observations): a weighted least squares of ln F on ln(nu / nu0) with one intercept per observation. Needs two windows in
    one observation. Returns ``dict(alpha, sigma, n_windows, windows, used, alpha_fixed)``; ``alpha_fixed`` is alpha when it differs from 0 by more than
    ``ALPHA_SIGMA`` sigma, else 0.0 (decision 8)."""
    rows = []
    # one q range in wavelengths for every window of an observation (the largest of its windows' shortest-1% cuts): Re V falls with q on a resolved disc, and a cut that follows
    # each window's own baselines would turn any trend of q with frequency into a spurious slope (review of PR 293)
    # (per observation: each has its own free level, so only its own windows must sample the same angular scale; a long-baseline observation's cut must not
    # force a compact one to average over its resolved baselines)
    qmax = {}
    for z in zs:
        o = int(z["obsid"])
        qmax[o] = max(qmax.get(o, 0.0), float(np.quantile(np.hypot(np.asarray(z["u"], float), np.asarray(z["v"], float)), 0.01)))
    for z in zs:
        f, e = short_baseline_flux(z, qmax=qmax[int(z["obsid"])])
        nu = float(np.average(np.asarray(z["freq"], float), weights=np.asarray(z["weight"], float)))
        rows.append((int(z["obsid"]), int(z["ddid"]), nu, f, e))
    nu0 = float(np.mean([r[2] for r in rows]))
    obs = sorted({r[0] for r in rows})
    ok = [r for r in rows if r[3] > 0]
    windows = [dict(obs=r[0], ddid=r[1], freq_hz=r[2], flux_jy=r[3], error_jy=r[4]) for r in rows]
    if not any(sum(x[0] == o for x in ok) > 1 for o in obs):
        return dict(alpha=None, sigma=None, n_windows=len(rows), windows=windows, nu0_hz=nu0, used=False, alpha_fixed=0.0, note="no observation has two windows")
    X = np.zeros((len(ok), 1 + len(obs)))
    y, s = np.zeros(len(ok)), np.zeros(len(ok))
    for k, r in enumerate(ok):
        X[k, 0], X[k, 1 + obs.index(r[0])] = np.log(r[2] / nu0), 1.0
        y[k], s[k] = np.log(r[3]), r[4] / r[3]
    W = 1.0 / s**2
    A = X.T @ (X * W[:, None])
    cov = np.linalg.pinv(A)
    beta = cov @ (X.T @ (W * y))
    alpha, sigma = float(beta[0]), float(np.sqrt(cov[0, 0]))
    dof = len(y) - X.shape[1]
    if dof > 0:  # windows scatter more than their errors say (self-calibration, resolution): inflate sigma by max(sqrt(chi2_red), 1)
        sigma *= max(float(np.sqrt(np.sum(W * (y - X @ beta) ** 2) / dof)), 1.0)
    use = abs(alpha) > ALPHA_SIGMA * sigma
    return dict(alpha=alpha, sigma=sigma, n_windows=len(rows), windows=windows, nu0_hz=nu0, used=bool(use), alpha_fixed=alpha if use else 0.0)


# ---------------------------------------------------------------------------------------------------- offsets (plan section 3)
def model_free_shift(zs, obs, ref, qcut=SHIFT_QCUT, cell=SHIFT_CELL):
    """Observation ``obs``'s phase-centre shift against ``ref`` in mas ``(dra, ddec)`` and its error, in virgil's convention (the model is
    ``exp(-2 pi i (dra u + ddec v))`` times the sky's visibility), from the phase slope of ``V_obs conj(V_ref)`` over uv cells that both observations fill, below
    ``qcut`` wavelengths. It is the first moment of the cross-power, which is what the centroid of one dirty image against another measures, and needs no image.
    Returns ``dict(shift_mas, error_mas, n_cells)``; ``shift_mas`` is None when fewer than 3 cells overlap."""
    def gridded(sel):
        u = np.concatenate([np.asarray(z["u"], float) for z in zs if int(z["obsid"]) == sel])
        v = np.concatenate([np.asarray(z["v"], float) for z in zs if int(z["obsid"]) == sel])
        vis = np.concatenate([_vis(z) for z in zs if int(z["obsid"]) == sel])
        w = np.concatenate([np.asarray(z["weight"], float) for z in zs if int(z["obsid"]) == sel])
        keep = np.hypot(u, v) < qcut
        u, v, vis, w = u[keep], v[keep], vis[keep], w[keep]
        flip = (v < 0) | ((v == 0) & (u < 0))  # Hermitian partners share a cell: V(-u, -v) = conj V(u, v)
        u, v, vis = np.where(flip, -u, u), np.where(flip, -v, v), np.where(flip, np.conj(vis), vis)
        ci, cj = np.round(u / cell).astype(np.int64), np.round(v / cell).astype(np.int64)
        key = ci * 100003 + cj
        uk, inv = np.unique(key, return_inverse=True)
        sw = np.bincount(inv, w, len(uk))
        sv = np.bincount(inv, w * vis.real, len(uk)) + 1j * np.bincount(inv, w * vis.imag, len(uk))
        su = np.bincount(inv, w * u, len(uk)) / sw
        sv_ = np.bincount(inv, w * v, len(uk)) / sw
        return dict(zip(uk.tolist(), zip(sv / sw, sw, su, sv_)))
    a, b = gridded(obs), gridded(ref)
    common = sorted(set(a) & set(b))
    if len(common) < 3:
        return dict(shift_mas=None, error_mas=None, n_cells=len(common))
    va = np.array([a[k][0] for k in common])
    vb = np.array([b[k][0] for k in common])
    snr2a = np.abs(va) ** 2 * np.array([a[k][1] for k in common])
    snr2b = np.abs(vb) ** 2 * np.array([b[k][1] for k in common])
    u = np.array([0.5 * (a[k][2] + b[k][2]) for k in common])
    v = np.array([0.5 * (a[k][3] + b[k][3]) for k in common])
    phase = np.angle(va * np.conj(vb))
    var = 1.0 / snr2a + 1.0 / snr2b  # a weight is 1/sigma^2 of each of Re and Im, so the phase variance of a cell is 1/(|V|^2 sum w)
    X = -2.0 * np.pi * np.stack([u, v], axis=1)
    W = 1.0 / var
    cov = np.linalg.pinv(X.T @ (X * W[:, None]))
    beta = cov @ (X.T @ (W * phase))
    chi2 = float(np.sum(W * (phase - X @ beta) ** 2) / max(len(common) - 2, 1))
    err = np.sqrt(np.diag(cov) * max(chi2, 1.0))  # the scatter beyond the noise (gain phases) inflates it
    return dict(shift_mas=(beta / MAS).tolist(), error_mas=(err / MAS).tolist(), n_cells=len(common), phase_chi2=chi2)


def prealign(zs, shifts_mas):
    """Undo each observation's phase-centre shift: ``V' = V exp(+2 pi i (dra u + ddec v))`` for ``shifts_mas = {obs: (dra, ddec)}`` (mas, the convention of
    ``model_free_shift``). Observations not in the dict are untouched."""
    out = []
    for z in zs:
        z = dict(z)
        s = shifts_mas.get(int(z["obsid"]))
        if s is not None:
            ph = 2.0 * np.pi * (s[0] * MAS * np.asarray(z["u"], float) + s[1] * MAS * np.asarray(z["v"], float))
            _set_vis(z, _vis(z) * np.exp(1j * ph))
        out.append(z)
    return out


def offset_plan(model_free, fitted, ref, box=BOX_MAS, agree=AGREE_MAS, edge=BOX_EDGE):
    """The rule of plan section 3 for each observation but the reference. ``model_free`` and ``fitted`` map observation -> (dra, ddec) in mas (the
    model-free shift and the offsets-only fit with the image held). If they agree within ``agree`` mas on both axes the observation is **pre-aligned** by the
    model-free shift and its residual (fitted minus the shift) is fitted in ``box``; otherwise the offset was a runaway: **no pre-alignment**, the box
    stays. A residual outside the box (here estimated by the offsets-only fit) puts the disc in ``drop``: it leaves the Toeplitz route and is reported,
    never run direct without Ben's word. Returns ``dict(per_obs, shifts_mas, drop, near_box, box_mas)``."""
    per, shifts, drop, near = {}, {}, [], []
    for o, f in fitted.items():
        if o == ref:
            continue
        f = np.asarray(f, float)
        m = None if model_free.get(o) is None else np.asarray(model_free[o], float)
        ok = m is not None and bool(np.all(np.abs(m - f) <= agree))
        resid = f - m if ok else f
        outside = bool(np.any(np.abs(resid) > box))
        close = bool(np.any(np.abs(resid) > (1.0 - edge) * box)) and not outside
        per[int(o)] = dict(action="prealign" if ok else "none", model_free_mas=None if m is None else m.tolist(), fitted_mas=f.tolist(),
                           residual_mas=resid.tolist(), outside_box=outside, near_box=close)
        if ok:
            shifts[int(o)] = m.tolist()
        if outside:
            drop.append(int(o))
        if close:
            near.append(int(o))
    return dict(per_obs=per, shifts_mas=shifts, drop=drop, near_box=near, box_mas=float(box), agree_mas=float(agree))


# ---------------------------------------------------------------------------------------------------- the lambda rule (decision 1)
def one_se_pick(rungs, scores, n_heldout, fold_scores=None):
    """The one-standard-error rule: of the rungs ``rungs`` (the weights) with summed held-out chi^2 ``scores``, the largest weight whose score is within one
    standard error of the minimum. It prefers the smoother image among those the data cannot tell apart. ``fold_scores`` (rungs x folds, the per-fold held-out
    chi^2) gives the standard error of the summed difference to the best rung from the spread of the per-fold differences, ``sqrt(K) std(d)`` (the usual
    cross-validation rule; rungs are scored on the same points, so this is far tighter than a single chi^2's spread). Without it, or with fewer than two folds,
    the fallback is the spread of one chi^2 under the null, ``2 sqrt(n_heldout)`` (``n_heldout`` points, two components each: 2n degrees of freedom).
    ``flat`` is true when the pick is the strongest rung (the data did not choose)."""
    rungs, scores = np.asarray(rungs, float), np.asarray(scores, float)
    best = int(np.argmin(scores))
    if fold_scores is not None and np.asarray(fold_scores).shape[1] >= 2:
        f = np.asarray(fold_scores, float)
        d = f - f[best]
        tol = np.sqrt(f.shape[1]) * np.std(d, axis=1, ddof=1)
        basis = "folds"
    else:
        tol = np.full(len(rungs), 2.0 * np.sqrt(n_heldout))
        basis = "null"
    ok = scores <= scores.min() + tol
    ok[best] = True
    pick = int(np.argmax(np.where(ok, rungs, -np.inf)))
    return dict(pick=pick, weight=float(rungs[pick]), best=best, tolerance=float(tol[pick]) if basis == "null" else tol.tolist(), basis=basis,
                flat=bool(pick == int(np.argmax(rungs))))


# ---------------------------------------------------------------------------------------------------- optimiser interface (PR-B plugs in here)
def lbfgs_optimiser(prob, init, *, max_steps, time_limit, log, on_round):
    """The default: virgil's L-BFGS through ``alma.run_fit_c8`` (restarts until the loss plateau, safety caps only). Returns ``(values, info, traj, why)``.
    An optimiser is any callable of this signature; ``alma_optim`` of PR-B provides the S2 candidates, and S2's winner replaces this default."""
    import virgil_bridge.alma as va

    return va.run_fit_c8(prob, init, max_steps=max_steps, time_limit=time_limit, log=log, on_round=on_round)


def s2_optimiser(method, **kw):
    """G2's production optimiser (``newton_cg``) or its runner-up (``lbfgsb_newton``): the S2 implementations of ``alma_optim``, run to the section 5.3 stop test by ``alma_certify``."""

    def optimiser(prob, init, **run):
        import virgil_bridge.alma_certify as ac

        return ac.production_optimiser(method, **kw)(prob, init, **run)

    optimiser.__name__ = f"{method}_optimiser"
    return optimiser


OPTIMISERS = {"lbfgs": lbfgs_optimiser, "newton_cg": s2_optimiser("newton_cg"), "lbfgsb_newton": s2_optimiser("lbfgsb_newton")}


def resolve_callable(spec, table=None):
    """``name`` from ``table``, or ``module:function`` imported."""
    if table and spec in table:
        return table[spec]
    if ":" not in spec:
        raise ValueError(f"{spec!r} is neither a known name ({sorted(table or {})}) nor module:function")
    return pkgutil.resolve_name(spec)  # "module:function"; not importlib.import_module, which the trust graph cannot resolve statically


# ---------------------------------------------------------------------------------------------------- the production problem (needs virgil)
def engine_of(term):
    """The chi^2 engine a ``fit`` term actually uses, read from the term (the old driver recorded the request, not the engine)."""
    c = type(term)
    return "toeplitz" if "toeplitz" in f"{c.__module__}.{c.__name__}".lower() else "direct"


def flat_pixels(npix, flux):
    """The flat start in sqrt-pixels: every pixel flux/npix^2 (strictly positive; x = 0 is stationary)."""
    return np.full((npix, npix), np.sqrt(flux / npix**2))


def gaussian_floor_pixels(npix, pixel_mas, flux, fwhm_mas=1000.0, floor=1e-4):
    """The old start, for the S4 comparison: a Gaussian of FWHM ``fwhm_mas`` and flux ``flux`` raised to ``floor`` Jy/arcsec^2, as sqrt-pixels of flux
    ``flux`` in total (renormalised)."""
    x = (np.arange(npix) - (npix // 2 - 1)) * pixel_mas  # the phase-centre cell of the repository's layout, crosscheck.alma_maxent.phase_centre_cell
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    g = np.exp(-4.0 * np.log(2.0) * r2 / fwhm_mas**2)
    area = (pixel_mas / 1000.0) ** 2
    img = np.maximum(g / (g.sum() * area) * flux, floor)  # Jy/arcsec^2
    f = img * area
    return np.sqrt(f * flux / f.sum())


def build_production_problem(data, *, npix, pixel_mas, weight, ref_obs, alpha=0.0, box_mas=BOX_MAS, mask=None, blur_mas=None, flux=None, chi2="toeplitz",
                             start=None, hold_pixels=None):
    """The production model on ``data`` (weights already rescaled): ``LinearImage`` sqrt-pixels owning the flux, ``MaxEntropy(weight)`` on the unblurred
    pixels with a flat default, fitted gains and spread offsets in ``box_mas``, ``sigmas=False`` (s = 1), alpha fixed at ``alpha``, the engine ``chi2`` named
    explicitly. ``blur_mas`` puts a Gaussian kernel in the forward model (the ICF arm; the entropy stays on the unblurred pixels). ``start`` is the sqrt-pixel
    start (default flat); ``hold_pixels`` (sqrt-pixels) holds the image: no pixel site and no entropy, only the nuisances move (the offsets-only fit). Returns a namespace with the attributes ``alma.run_fit_c8`` and ``alma.score`` use, and ``engine`` read from the term."""
    if chi2 not in CHI2_ENGINES:
        raise ValueError(f"chi2 must be one of {CHI2_ENGINES}: the production driver never uses 'auto'")
    import types

    import jax.numpy as jnp
    import numpyro.distributions as dist
    import virgil_bridge.alma as va
    from virgil import CalibrationNuisance, LinearImage
    from virgil.imaging import MaxEntropy

    if flux is None:
        flux = ds.auto_flux(np.asarray(data.u), np.asarray(data.v), np.asarray(data.vis), np.asarray(data.weight))
    nuis = CalibrationNuisance(data, ref_obs=ref_obs, alpha=float(alpha), sigmas=False, fit_flux=False, blur_fwhm_mas=blur_mas or None)
    shift = -pixel_mas / 2.0  # the half-pixel map of docs/alma_conventions.md, as grid_scene

    held = None if hold_pixels is None else jnp.asarray(hold_pixels)

    def scene(values):
        return LinearImage(values["pixels"] if held is None else held, pixel_scale_mas=pixel_mas, parametrization="sqrt", reference_flux=float(flux), dra=shift, ddec=shift, ft="nufft")

    if chi2 == "toeplitz":
        term, info = va.toeplitz_term(data, scene, nuis, npix=npix, pixel_mas=pixel_mas, mask=mask, max_offset_mas=float(box_mas))
    else:
        term, info = data.term(scene, nuis, mask=None if mask is None else np.asarray(mask, bool), chi2="direct", chunk_size=va.CHUNK), dict(engine="direct")
    engine = engine_of(term)
    say(f"data term: {type(term).__module__}.{type(term).__qualname__} -> engine {engine} (asked {chi2}; the Toeplitz term comes from ComplexVisData.toeplitz, which raises rather than falling back)")
    if engine != chi2:
        raise RuntimeError(f"asked for the {chi2} engine, the term is {engine}")
    priors, init, bound = va.nuisance_sites(nuis, data, offset_bound_mas=float(box_mas), ref_obs=ref_obs)
    if held is None:
        priors["pixels"] = dist.ImproperUniform(dist.constraints.real, (), (npix, npix))
        init = dict(init, pixels=jnp.asarray(flat_pixels(npix, flux) if start is None else start))
    return types.SimpleNamespace(npix=npix, pixel_mas=pixel_mas, scene=scene, nuis=nuis, priors=priors, init=init, terms=[term],
                                 regs=[] if held is not None else [MaxEntropy(float(weight))], model=lambda **values: scene(values), lam=float(weight), engine=engine, chi2_info=info,
                                 offset_bound_mas=float(bound.max()), offset_bound_obs=bound, offset_bound_requested=float(box_mas), flux=float(flux),
                                 blur_mas=blur_mas)


def image_jy_arcsec2(values, pixel_mas):
    """The image in Jy/arcsec^2 (virgil layout) of fitted sqrt-pixels."""
    return np.asarray(values["pixels"], float) ** 2 / (pixel_mas / 1000.0) ** 2


# ---------------------------------------------------------------------------------------------------- S1 probe
def _perturbed(prob, seed=0):
    """A point away from any optimum for the engine comparison: smooth multiplicative noise on the pixels, gains off 1 by 2%, offsets of a few mas."""
    import jax.numpy as jnp

    rng = np.random.default_rng(seed)
    v = {k: jnp.asarray(x) for k, x in prob.init.items()}
    n = prob.npix
    noise = rng.normal(size=(n, n))
    k = np.fft.fftfreq(n)
    smooth = np.fft.ifft2(np.fft.fft2(noise) * np.exp(-0.5 * (k[:, None] ** 2 + k[None, :] ** 2) / 0.02**2)).real
    v["pixels"] = v["pixels"] * jnp.asarray(np.exp(0.3 * smooth / smooth.std()))
    for key in ("cal.gain", "cal.offset"):
        if key in v:
            x = np.asarray(v[key], float)
            v[key] = jnp.asarray(x * (1.0 + 0.02 * rng.normal(size=x.shape)) if key == "cal.gain" else rng.uniform(-3.0, 3.0, size=x.shape))
    return v


def engine_agreement(data, kw, log=say):
    """G1 item 1 and 5: the production model's loss and gradient on the Toeplitz and the direct engine at a perturbed point (the loss is half the sum of the
    squared residuals of the term), the cost of one value-and-gradient and one Hessian-vector product on the Toeplitz engine, and the precompute time."""
    import equinox as eqx
    import jax

    import virgil_bridge.alma as va

    t0 = time.time()
    pt = build_production_problem(data, chi2="toeplitz", **kw)
    t_pre = time.time() - t0
    pd = build_production_problem(data, chi2="direct", **kw)
    v = _perturbed(pt)

    def loss(term, x):  # the data term's loss, half chi^2 plus log norm, constants included: both engines have it (the Toeplitz term has no residual vector)
        chi2, log_norm = term.full_chi2_and_log_norm(x)
        return 0.5 * chi2 + log_norm

    out = {}
    with va.ft_eps(va.EPS_SCORE):
        ld, gd = jax.value_and_grad(loss, argnums=1)(pd.terms[0], v)
    tt = pt.terms[0]
    vg = eqx.filter_jit(jax.value_and_grad(loss, argnums=1))  # the term goes in as an argument: its multi-GB arrays are not closed over and constant-folded
    lt, gt = vg(tt, v)
    jax.block_until_ready(gt)
    t0 = time.time()
    for _ in range(3):
        jax.block_until_ready(vg(tt, v)[1])
    t_vg = (time.time() - t0) / 3
    grad_fn = jax.grad(loss, argnums=1)
    hvp = eqx.filter_jit(lambda term, x, d: jax.jvp(lambda y: grad_fn(term, y), (x,), (d,))[1])
    jax.block_until_ready(hvp(tt, v, gt))
    t0 = time.time()
    for _ in range(3):
        jax.block_until_ready(hvp(tt, v, gt))
    t_hvp = (time.time() - t0) / 3
    rel_loss = abs(float(lt) - float(ld)) / abs(float(ld))
    rel_grad = {k: float(np.max(np.abs(np.asarray(gt[k]) - np.asarray(gd[k]))) / max(float(np.max(np.abs(np.asarray(gd[k])))), 1e-300)) for k in gd}
    try:
        peak = max(float(d.memory_stats().get("peak_bytes_in_use", 0)) for d in jax.local_devices()) / 1e9
    except Exception:  # noqa: BLE001 - CPU devices have no stats
        peak = None
    out.update(engine_toeplitz=pt.engine, engine_direct=pd.engine, loss_toeplitz=float(lt), loss_direct=float(ld), loss_rel=rel_loss, grad_rel=rel_grad,
               precompute_s=t_pre, toeplitz_info=pt.chi2_info, value_and_grad_s=t_vg, hvp_s=t_hvp, hvp_over_vg=t_hvp / t_vg, peak_gpu_gb=peak,
               pass_loss=bool(rel_loss < GATE_LOSS_REL), pass_grad=bool(max(rel_grad.values()) < GATE_GRAD_REL), pass_hvp=bool(t_hvp / t_vg <= GATE_HVP_COST))
    log(f"engines: loss rel {rel_loss:.2e}, gradient rel {max(rel_grad.values()):.2e}; vg {t_vg*1e3:.0f} ms, hvp {t_hvp*1e3:.0f} ms ({t_hvp / t_vg:.1f} vg), precompute {t_pre:.1f} s")
    return out


def offsets_only_fit(data, kw, log=say):
    """The model-based offset estimate of S1 item 2: a short joint fit of the image and the offsets (direct engine, a wide box 3 x the plan's, the weakest rung,
    300 L-BFGS steps) from a centred Gaussian start. The image has to move for the offsets to be measurable: held at a flat field its visibility is ~0 beyond
    the first null (4e4 wavelengths), so the offsets would have no gradient and stay at their start (review of PR 293). The reference observation fixes the
    frame, so only differences between observations are measured. Returns ``{obs: (dra, ddec)}`` for every observation but the reference, in mas."""
    import virgil_bridge.alma as va

    wide = dict(kw, box_mas=3.0 * kw["box_mas"])
    prob = build_production_problem(data, chi2="direct", start=gaussian_floor_pixels(kw["npix"], kw["pixel_mas"], kw["flux"]), **wide)
    vals, info, traj, why = va.run_fit_c8(prob, dict(prob.init), max_steps=300, log=log)
    off = np.asarray(vals["cal.offset"], float).reshape(-1, 2)
    obs = [o for o in range(len(data.obs_ids)) if o != kw["ref_obs"]]
    return {o: off[i].tolist() for i, o in enumerate(obs)}, dict(stop=why, steps=info.get("steps"))


def run_probe(args, zs, out):
    """Stage S1: the checks of plan section 3 items 1-5 and gate G1; writes ``probe.json``. No image is fitted."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import virgil_bridge.alma as va

    t = ds.target(args.target)
    npix, px = args.npix or t["npix"], args.pixel_mas or t["pixel_mas"]
    shat = va.read_shat(args.shat, int(max(int(z["ddid"]) for z in zs)) + 1) if args.shat else None
    wplan = weight_plan(zs, shat)
    say("weights (model-free s^2): " + ", ".join(f"ddid {d}: {p['s2']:.4g}{' per-bin' if p['per_bin'] else ''}" for d, p in sorted(wplan.items())))
    zw = apply_weights(zs, wplan)
    alpha = spectral_index(zw)  # on the rescaled weights, so sigma is not 50x too small where the MS errors are
    say(f"spectral index: {alpha['alpha']} +- {alpha['sigma']} -> fixed at {alpha['alpha_fixed']}")
    obs = sorted({int(z["obsid"]) for z in zs})
    wsum = {o: float(sum(np.asarray(z["weight"], float).sum() for z in zw if int(z["obsid"]) == o)) for o in obs}
    ref_pos = int(np.argmax([wsum[o] for o in obs])) if args.ref_obs == "auto" else int(args.ref_obs)
    free = [o for o in obs if o != obs[ref_pos]]
    mf = {o: model_free_shift(zw, o, obs[ref_pos]) for o in free}
    say("model-free shifts (mas): " + ", ".join(f"obs {o}: {None if mf[o]['shift_mas'] is None else np.round(mf[o]['shift_mas'], 2).tolist()}" for o in free))
    data = va.load_npz(zw)
    flux0 = ds.auto_flux(np.asarray(data.u), np.asarray(data.v), np.asarray(data.vis), np.asarray(data.weight))
    kw = dict(npix=npix, pixel_mas=px, weight=LADDER[-1], ref_obs=ref_pos, alpha=alpha["alpha_fixed"], box_mas=BOX_MAS, flux=flux0)
    fitted, fit_info = ({}, None)
    if len(obs) > 1:
        fitted, fit_info = offsets_only_fit(data, kw)
        say("offsets-only fit (mas): " + ", ".join(f"obs {o}: {np.round(v, 2).tolist()}" for o, v in fitted.items()))
    # obs ids vs positions: virgil indexes observations by position in data.obs_ids
    ids = list(data.obs_ids)
    assert [int(i) for i in ids] == obs, f"virgil orders observations {ids}, not {obs}"
    plan = offset_plan({ids.index(o): mf[o]["shift_mas"] for o in free}, fitted, ref_pos) if fitted else dict(per_obs={}, shifts_mas={}, drop=[], near_box=[], box_mas=BOX_MAS)
    shifts_by_id = {int(ids[o]): s for o, s in plan["shifts_mas"].items()}
    # the engine comparison runs on the data as the production fits will see it: pre-aligned
    zp = prepared_arrays(zs, dict(weights=wplan, shifts_mas=shifts_by_id))
    data = va.load_npz(zp)
    eng = engine_agreement(data, kw)
    gate = dict(G1_loss=eng["pass_loss"], G1_grad=eng["pass_grad"], G1_hvp=eng["pass_hvp"], G1_offsets_in_box=not plan["drop"])
    gate["G1"] = all(gate.values())
    say("G1: " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in gate.items()))
    if not gate["G1"]:
        say("G1 FAILED: stop and return to Ben (plan section 3).")
    res = dict(mode="probe", target=args.target, n=int(len(data.u)), weights=wplan, alpha=alpha, ref_obs=ref_pos, obs_ids=[int(i) for i in ids],
               model_free_shifts=mf, offsets_only=dict(fit=fitted, info=fit_info), offset_plan=plan, shifts_mas=shifts_by_id, engines=eng, gate=gate,
               ladder=list(LADDER), provenance=provenance(), args=vars(args))
    (out / "probe.json").write_text(json.dumps(jsonable(res), indent=1))
    say(f"wrote {out / 'probe.json'}")
    return res


def prepared_arrays(zs, probe):
    """The data a production fit sees: the probe's weight rescale, then its pre-alignment shifts (``probe['shifts_mas']`` keyed by observation id)."""
    wplan = {int(k): v for k, v in probe["weights"].items()}
    shifts = {int(k): v for k, v in probe.get("shifts_mas", {}).items()}
    return prepare(apply_weights(zs, wplan), shifts)


def prepare(zs, shifts):
    return prealign(zs, shifts) if shifts else zs


# ---------------------------------------------------------------------------------------------------- run modes
def release_memory():
    """Free what a finished rung holds: the problem, objective and evaluator (cycles through the optimiser's closures) and the compiled executables, which carry the data as constants, in
    jit's caches. Without this a ladder grows device and host memory rung by rung until the next compile fails (S3 job 22115580, IM Lup task job 22116770: the fifth rung died in ``CUDA_ERROR_OUT_OF_MEMORY``)."""
    import gc

    import jax

    gc.collect()
    jax.clear_caches()
    gc.collect()


def fit_rung(prob_kw, data, init, mask, optimiser, args, log, on_round):
    """One fit of the production problem at ``prob_kw['weight']`` on the points of ``mask`` from ``init``. Returns ``(prob, values, info, why, wall)``."""
    release_memory()  # whatever the caller still holds of the last rung is its own; the cycles and executables are ours
    kw = dict(prob_kw)
    if mask is not None:  # the regulariser is not scaled by the mask: on a fraction f of the points a weight w would act as w / f, so the rung's weight is w f
        kw["weight"] = float(prob_kw["weight"]) * float(np.asarray(mask, bool).sum()) / len(data.u)
    prob = build_production_problem(data, mask=mask, start=None if init is None else init["pixels"], **kw)
    start = dict(prob.init)
    if init is not None:
        start.update({k: v for k, v in init.items() if k in start})
    t0 = time.time()
    vals, info, traj, why = optimiser(prob, start, max_steps=args.max_steps, time_limit=args.time_limit, log=log, on_round=on_round)
    return prob, {k: np.asarray(v) for k, v in vals.items()}, info, traj, why, time.time() - t0


class RungStore:
    """The finished rungs of a run, persisted under ``<out>/rungs`` so a task killed by its walltime keeps them and a split run can be put together again.
    One ``<ladder>.json`` per ladder (``full``, ``fold1``-``fold3``, ``test``, ``restarts``) holds each finished rung's record (weight, stop reason, capped flag, chi^2,
    held-out chi^2, wall) and one ``<ladder>_<key>.npz`` its fitted values, so a disc leaves at most six json and about thirty npz files (the /fred inode cap).
    Every write is atomic (a temporary file, then a rename), and only the task of a ladder writes that ladder's files.
    ``stamp`` (virgil's commit and dirty flag, virgil-validation's commit and the arguments that change a fit) is written into each ladder's json and checked on every read: a ladder
    fitted at another commit or with other settings is refused, so a combined result never names one commit for numbers that came from another (AGENTS.md: one commit per evidence set)."""

    def __init__(self, out, stamp=None):
        self.dir = pathlib.Path(out) / "rungs"
        self.stamp = None if stamp is None else jsonable(stamp)

    def _json(self, ladder):
        return self.dir / f"{ladder}.json"

    def records(self, ladder):
        path = self._json(ladder)
        if not path.exists():
            return {}
        saved = json.loads(path.read_text())
        if self.stamp is not None and saved.get("stamp") != self.stamp:
            old = saved.get("stamp") or {}
            diff = sorted(k for k in set(old) | set(self.stamp) if old.get(k) != self.stamp.get(k))
            raise SystemExit(f"{path}: the ladder was fitted with other settings or at another commit ({', '.join(f'{k}: {old.get(k)!r} vs now {self.stamp.get(k)!r}' for k in diff)}): "
                             f"rerun that ladder without --resume (or into a new --out), never mix it into this result")
        return saved["rungs"]

    def reset(self, ladder):
        self._json(ladder).unlink(missing_ok=True)

    def put(self, ladder, key, record, values=None):
        self.dir.mkdir(parents=True, exist_ok=True)
        fname = None
        if values is not None:
            fname = f"{ladder}_{key}.npz"
            tmp = self.dir / f".{fname[:-4]}.tmp.npz"
            np.savez(tmp, **{k: np.asarray(v) for k, v in values.items()})
            os.replace(tmp, self.dir / fname)
        recs = self.records(ladder)
        recs[key] = dict(record=jsonable(record), values_file=fname)
        tmp = self.dir / f".{ladder}.tmp.json"
        tmp.write_text(json.dumps(dict(ladder=ladder, stamp=self.stamp, rungs=recs), indent=1))
        os.replace(tmp, self._json(ladder))

    def get(self, ladder, key):
        """The finished rung ``key`` of ``ladder`` as the row ``run_ladder`` returns (with ``values`` when it kept them), or None."""
        ent = self.records(ladder).get(key)
        if ent is None:
            return None
        row = dict(ent["record"])
        if ent["values_file"]:
            path = self.dir / ent["values_file"]
            if not path.exists():
                return None
            with np.load(path) as z:
                row["values"] = {k: z[k] for k in z.files}
        return row

    def load_ladder(self, ladder, rungs):
        rows = [self.get(ladder, f"{w:g}") for w in rungs]
        missing = [f"{w:g}" for w, r in zip(rungs, rows) if r is None]
        if missing:
            raise SystemExit(f"{ladder}: no finished rung for w = {', '.join(missing)} under {self.dir}: run that ladder first (--ladders {ladder}; --resume continues it)")
        return rows


def run_ladder(prob_kw, data, mask, optimiser, args, log, on_round, start=None, rungs=LADDER, score_mask=None, store=None, ladder="full", resume=False):
    """The lambda ladder on the points of ``mask`` (strongest first, each rung warm from the last). Returns a list of dicts, one per rung, with ``values``.
    ``score_mask`` (held-out points) gives each rung's held-out chi^2 at the fixed rescaled weights. With a ``store`` each finished rung is persisted as ladder
    ``ladder``; with ``resume`` a rung already there is not refitted and the next one warm-starts from it (a rung killed in flight left no record, so it is refitted from
    the last finished one); without ``resume`` the ladder's old records are cleared first."""
    import virgil_bridge.alma as va

    if store is not None and not resume:
        store.reset(ladder)
    out, init, refit = [], start, False
    for w in rungs:
        done = store.get(ladder, f"{w:g}") if store is not None and resume and not refit else None
        if done is not None and done["capped"]:  # a rung that hit its cap is not a result: refit it (perhaps with a larger --time-limit), warm from the last good rung
            say(f"  rung w={w:g}: stored fit stopped at its cap ({done['stop']}): refitting")
            done = None
        if done is None:
            refit = True  # every later rung was warm-started from this one's old values: refit those too
        else:
            say(f"  rung w={w:g}: resumed from {store.dir} (stop {done['stop']}, chi2 {done['chi2']:.6g}, {done['wall_s']:.0f} s)")
            out.append(done)
            init = done["values"]
            continue
        prob, vals, info, traj, why, wall = fit_rung(dict(prob_kw, weight=w), data, init, mask, optimiser, args, log, lambda *a, w=w: on_round(w, *a))
        sc = va.score(data, prob.scene, vals, prob.nuis, mask=mask)
        row = dict(weight=w, values=vals, steps=info.get("steps"), stop=why, capped=why not in CONVERGED_WHY, wall_s=wall,
                   chi2=sc["chi2_raw"], n=sc["n"], engine=prob.engine)
        if score_mask is not None:
            ho = va.score(data, prob.scene, vals, prob.nuis, mask=score_mask)
            row.update(heldout_chi2=ho["chi2_raw"], heldout_n=ho["n"])
        say(f"  rung w={w:g}: {row['steps']} steps, stop {why}, chi2 {row['chi2']:.6g}, {wall:.0f} s" + (f", held-out chi2 {row['heldout_chi2']:.6g}" if score_mask is not None else ""))
        if store is not None:
            store.put(ladder, f"{w:g}", {k: v for k, v in row.items() if k != "values"}, values=vals)
        out.append(row)
        init = vals
        del prob  # the next rung builds its own: never two problems (and their executables) alive at once
        release_memory()
    return out


def tuning_summary(by_rows, rungs):
    """The held-out chi^2 of each rung from the fold ladders' rows (``by_rows``: fold ``j`` to its rows), summed over the folds: ``(scores, n, by_fold)``."""
    total, n_total, by_fold = np.zeros(len(rungs)), 0, {}
    for j in TUNING_FOLDS:
        rows = by_rows[j]
        by_fold[j] = [dict(weight=r["weight"], heldout_chi2=r["heldout_chi2"], n=r["heldout_n"], stop=r["stop"], capped=r["capped"]) for r in rows]
        total += np.array([r["heldout_chi2"] for r in rows])
        n_total += rows[0]["heldout_n"]
    return total, n_total, by_fold


def fold_ladder(prob_kw, data, folds, j, optimiser, args, log, on_round, rungs=LADDER, **store_kw):
    """The ladder of tuning fold ``j``: a fresh ladder on the other two tuning folds (fold 0 never enters), scored on fold ``j``."""
    train = np.isin(folds, [f for f in TUNING_FOLDS if f != j])
    return run_ladder(prob_kw, data, train, optimiser, args, log, lambda *a: on_round(f"fold{j}", *a), rungs=rungs, score_mask=folds == j, ladder=f"fold{j}", **store_kw)


def tuning_scores(prob_kw, data, folds, optimiser, args, log, on_round, rungs=LADDER, **store_kw):
    """The held-out chi^2 of each rung: fold ``j`` in 1-3 is left out of the training set (folds 1-3 minus ``j``; fold 0 never enters) and scored; summed over ``j``."""
    return tuning_summary({j: fold_ladder(prob_kw, data, folds, j, optimiser, args, log, on_round, rungs=rungs, **store_kw) for j in TUNING_FOLDS}, rungs)


def restart_key(name, weight, ref_chi2):
    """The store key of a C3 restart: its name, the selected weight and the chi^2 of the reference rung it started from (a refitted ladder or a moved pick must not reuse it)."""
    return f"{name}_{weight:g}_{'none' if ref_chi2 is None else format(float(ref_chi2), '.12g')}"


def run_stamp(args, probe):
    """What every persisted ladder must share for the ladders to belong in one result: virgil's and virgil-validation's commits (and virgil's dirty flag), the optimiser, the
    problem and start, and the probe (its weights, shifts and alpha). The per-call limit and step cap are not in it: a converged rung does not depend on them and a capped one is refitted."""
    import hashlib

    pv = provenance()
    return dict(virgil_commit=pv["virgil_commit"], virgil_dirty=pv["virgil_dirty"], validation_commit=pv["validation_commit"], optimiser=args.optimiser, optimiser_opts=json.dumps(json.loads(args.optimiser_opts), sort_keys=True) if getattr(args, "optimiser_opts", None) else None, npix=args.npix, pixel_mas=args.pixel_mas,
                arm=args.arm, start=args.start, taper_mas=args.taper_mas, probe_sha256=hashlib.sha256(json.dumps(jsonable(probe), sort_keys=True).encode()).hexdigest())


def ladder_names(args):
    """The ladders a run does, from ``--ladders`` or ``--combine``. ``test`` is the finish: the held-out table and one-SE pick from the stored fold ladders, the test-fold fit,
    the restarts and the certification, i.e. everything after the ladders (``--combine`` is ``--ladders test``). Default: every ladder and the finish, the serial run."""
    every = ("full", "fold1", "fold2", "fold3", "test") if args.mode in ("s3", "s5") else ("full", "test")
    if args.combine:
        if args.ladders:
            raise SystemExit("--combine and --ladders are exclusive (--combine is --ladders test)")
        return {"test"}
    names = set(args.ladders.split(",")) if args.ladders else set(every)
    if not names <= set(every):
        raise SystemExit(f"--ladders for {args.mode} takes a comma-separated subset of {','.join(every)} (got {args.ladders!r})")
    return names


def run_mode(args, zs, probe, out):
    """The run modes s3, s4 and s5. s3 and s5: the full-data ladder, the tuning-fold ladders, the one-SE pick and the test-fold fit at the pick (s5 also the
    restarts); s4: the full-data ladder from ``--start`` (flat or gaussian) with the ``--arm`` (``mem`` classic MEM, ``icf`` a 30 mas kernel in the model,
    ``r`` MPoL's R objective, the illustration arm)."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import virgil_bridge.alma as va

    if probe.get("gate", {}).get("G1") is not True:
        raise SystemExit(f"{args.target}: the probe's gate G1 did not pass ({probe.get('gate')}): stop and return to Ben (plan section 3)")
    if probe["offset_plan"]["drop"]:
        raise SystemExit(f"{args.target}: the probe's offsets leave the Toeplitz box for observations {probe['offset_plan']['drop']}: the disc is dropped, not run direct without Ben's word")
    t = ds.target(args.target)
    npix, px = args.npix or t["npix"], args.pixel_mas or t["pixel_mas"]
    data = va.load_npz(prepared_arrays(zs, probe))
    flux0 = ds.auto_flux(np.asarray(data.u), np.asarray(data.v), np.asarray(data.vis), np.asarray(data.weight))
    blur = args.taper_mas if args.arm == "icf" else None
    if args.arm == "r":
        raise SystemExit("--arm r (MPoL's R, the labelled illustration) runs through alma_imlup_maxent.py's R objective, not the production model; see the plan's section 5.1")
    optimiser = resolve_callable(args.optimiser, OPTIMISERS)
    if getattr(args, "optimiser_opts", None) is not None:  # JSON object laid over alma_certify.TUNED[method]: e.g. {"line_search": "quadratic"}
        import virgil_bridge.alma_certify as ac

        if args.optimiser not in ("newton_cg", "lbfgsb_newton"):
            raise SystemExit("--optimiser-opts applies to --optimiser newton_cg or lbfgsb_newton")
        try:
            optimiser = s2_optimiser(args.optimiser, options=ac.tuned_options(args.optimiser, args.optimiser_opts))
        except (ValueError, json.JSONDecodeError) as e:
            raise SystemExit(f"--optimiser-opts: {e}")
    certify = resolve_callable(args.certify, {}) if args.certify else None
    prob_kw = dict(npix=npix, pixel_mas=px, ref_obs=probe["ref_obs"], alpha=probe["alpha"]["alpha_fixed"], box_mas=BOX_MAS, blur_mas=blur, flux=flux0)
    say(f"{t['name']}: {len(data.u):,} points, mode {args.mode}, arm {args.arm}, start {args.start}, optimiser {args.optimiser}, engine toeplitz, alpha {prob_kw['alpha']:g}, "
        f"ref obs {prob_kw['ref_obs']}, offsets ±{BOX_MAS:g} mas; flux start {flux0:.4f} Jy")
    ra = dec = 0.0
    if args.info:
        pc = json.loads(pathlib.Path(args.info).read_text())["phase_centre"]
        ra, dec = pc["ra_deg"], pc["dec_deg"]
    else:
        say("warning: no --info: image.fits is on the sky position (0, 0)")
    start = None
    if args.start == "gaussian":
        start = dict(pixels=gaussian_floor_pixels(npix, px, flux0))

    def on_round(tag, w, vals, info, traj, rnd):  # a checkpoint after every round, so a walltime kill keeps the last point
        np.savez(out / f"values_{tag}_w{w:g}.npz", **{k: np.asarray(v) for k, v in vals.items()})
        say(f"[{tag} w={w:g}] round {rnd}: {info['steps']} steps, stop {info['stop']}, loss {info['loss']:.3f}")

    t0 = time.time()
    rungs = tuple(args.rungs) if args.rungs else LADDER
    tuning = args.mode in ("s3", "s5")
    names = ladder_names(args)
    store = RungStore(out, stamp=run_stamp(args, probe))
    skw = dict(store=store, resume=args.resume)
    full = run_ladder(prob_kw, data, None, optimiser, args, say, lambda w, *a: on_round("full", w, *a), start=start, rungs=rungs, ladder="full", **skw) if "full" in names \
        else store.load_ladder("full", rungs) if "test" in names else None
    folds = va.make_folds(data, k=K_FOLDS)[0] if tuning else None
    by_rows = {}
    for j in TUNING_FOLDS if tuning else ():
        if f"fold{j}" in names:
            by_rows[j] = fold_ladder(prob_kw, data, folds, j, optimiser, args, say, on_round, rungs=rungs, **skw)
        elif "test" in names:
            by_rows[j] = store.load_ladder(f"fold{j}", rungs)
    if "test" not in names:  # a ladder task of a split run: its rungs are in the store, the combine run does the rest
        say(f"ladders {sorted(names)} done: {sum(len(store.records(n)) for n in names)} rungs under {store.dir}; --combine puts the run together")
        return dict(mode=f"{args.mode}-ladders", target=args.target, ladders=sorted(names), wall_s=time.time() - t0)
    res = dict(mode=args.mode, arm=args.arm, start=args.start, target=args.target, name=t["name"], n=int(len(data.u)), npix=npix, pixel_mas=px, ladder=list(rungs),
               engine="toeplitz", alpha=prob_kw["alpha"], ref_obs=prob_kw["ref_obs"], probe=str(args.probe), weights_rescaled=True,
               full=[{k: v for k, v in r.items() if k != "values"} for r in full], any_capped=any(r["capped"] for r in full), provenance=provenance(), args=vars(args))
    sel = None
    if tuning:
        scores, n_ho, by_fold = tuning_summary(by_rows, rungs)
        fold_matrix = np.array([[by_fold[j][i]["heldout_chi2"] for j in TUNING_FOLDS] for i in range(len(rungs))])
        usable = [i for i in range(len(rungs)) if np.all(np.isfinite(fold_matrix[i])) and not any(by_fold[j][i]["capped"] for j in TUNING_FOLDS)]
        if not usable:
            raise SystemExit(f"{args.target}: no rung converged in every tuning fold (stops: {[[by_fold[j][i]['stop'] for j in TUNING_FOLDS] for i in range(len(rungs))]}): no one-SE pick")
        sub_pick = one_se_pick([rungs[i] for i in usable], fold_matrix[usable].sum(axis=1), n_ho, fold_matrix[usable])
        sel = dict(sub_pick, pick=usable[sub_pick["pick"]], best=usable[sub_pick["best"]], excluded=[rungs[i] for i in range(len(rungs)) if i not in usable])
        sel["flat"] = bool(sel["pick"] == 0)
        say(f"held-out chi2 {np.round(scores, 1).tolist()}; one-SE pick w={sel['weight']:g}{' (flat: the data did not choose)' if sel['flat'] else ''}")
        tkey = f"{sel['weight']:g}"
        test_row = store.get("test", tkey) if args.resume else None
        if test_row is None:
            train = folds != TEST_FOLD
            prob, vals, info, traj, why, wall = fit_rung(dict(prob_kw, weight=sel["weight"]), data, start, train, optimiser, args, say,
                                                         lambda *a: on_round("test", sel["weight"], *a))
            test = va.score(data, prob.scene, vals, prob.nuis, mask=folds == TEST_FOLD)
            del prob
            release_memory()
            test_row = dict(weight=sel["weight"], chi2=test["chi2_raw"], n=test["n"], stop=why, capped=why not in CONVERGED_WHY, wall_s=wall)
            store.reset("test")
            store.put("test", tkey, test_row)
        else:
            say(f"test-fold fit at w={sel['weight']:g}: resumed from {store.dir}")
        res.update(folds=dict(k=K_FOLDS, test=TEST_FOLD, tuning=list(TUNING_FOLDS), sha256=va.folds_sha256({0: folds})), heldout=dict(rungs=list(rungs), scores=scores.tolist(), n=n_ho,
                   by_fold=by_fold), selection=sel, test_fold=dict(weight=sel["weight"], chi2=test_row["chi2"], n=test_row["n"], stop=test_row["stop"], capped=test_row["capped"]))
        res["restarts"] = run_restarts(prob_kw, data, sel, full[sel["pick"]]["values"], optimiser, args, on_round, store=store, ref_chi2=full[sel["pick"]]["chi2"])  # C3's restarts belong to the certification pilot too (plan section 6)
    pick = full[sel["pick"]] if sel else full[-1]
    vals = pick["values"]
    prob = build_production_problem(data, **dict(prob_kw, weight=pick["weight"]))
    base = image_jy_arcsec2(vals, px)
    from crosscheck import alma_maxent as cx

    sky = va.tapered_image(base, px, args.taper_mas) if args.taper_mas else base
    np.savez(out / "values.npz", **vals)
    np.save(out / "image_base.npy", base.astype(np.float32))
    np.save(out / "image_tapered.npy", sky.astype(np.float32))
    failed = bool(pick["capped"])  # plan section 5.3: a run that hits a cap is failed and its image is not shown as a result
    if not failed:
        cx.write_fits(out / "image.fits", sky, px, ra, dec, OBJECT=t["name"], ORIGIN=f"virgil production {args.mode} {args.arm}, {args.target}", TAPERMAS=float(args.taper_mas))
    res["failed"] = failed
    res.update(selected_weight=pick["weight"], flux_jy=float(np.sum(np.asarray(vals["pixels"]) ** 2)), gain=vals.get("cal.gain"), offset_mas=vals.get("cal.offset"),
               at_bound=va.at_bound_report(vals, prob.priors),
               offset_bound=va.offset_bound_report(vals.get("cal.offset"), prob.offset_bound_mas, prob.offset_bound_requested, bound_obs=prob.offset_bound_obs, ref_obs=prob.nuis.ref_obs),
               image_fits="the base image convolved with --taper-mas for display only; image_base.npy is the fitted image", wall_s=time.time() - t0)
    res["certified"] = None if certify is None else certify(prob=prob, values=vals, data=data, result=res, out=out)
    (out / "result.json").write_text(json.dumps(jsonable(res), indent=1))
    say(f"selected w {pick['weight']:g}; certified {res['certified'] if certify else 'null (no --certify: PR-B pending)'}; capped {res['any_capped']}; wrote {out}")
    if failed:
        raise SystemExit(f"{args.target}: the selected rung hit a cap ({pick['stop']}): FAILED, no image.fits written (plan section 5.3); values and result.json are in {out}")
    return res


def run_restarts(prob_kw, data, sel, ref_values, optimiser, args, on_round, store=None, ref_chi2=None):
    """C3's restarts at the selected rung (recorded; the pass/fail test is ``alma_certify``'s): the 1 arcsec Gaussian with floor image start, and two nuisance
    starts (offsets ±10 mas, gains ±5%, opposite signs). Each runs to the same caps as the main fit."""
    import jax.numpy as jnp
    import virgil_bridge.alma as va

    px, npix = prob_kw["pixel_mas"], prob_kw["npix"]
    starts = {"image_gaussian": dict(ref_values, pixels=gaussian_floor_pixels(npix, px, prob_kw["flux"]))}
    for name, sgn in (("nuisance_plus", 1.0), ("nuisance_minus", -1.0)):
        if "cal.offset" not in ref_values and "cal.gain" not in ref_values:
            break  # a single-observation target has no fitted nuisances to restart
        s = dict(ref_values)
        if "cal.offset" in s:
            s["cal.offset"] = np.full_like(np.asarray(s["cal.offset"], float), sgn * 10.0)
        if "cal.gain" in s:
            s["cal.gain"] = np.asarray(s["cal.gain"], float) * (1.0 + sgn * 0.05)
        starts[name] = s
    out = {}
    if store is not None and not args.resume:
        store.reset("restarts")
    for name, init in starts.items():
        key = restart_key(name, sel["weight"], ref_chi2)  # a stored restart is reused only for the same weight and the same reference fit it started from
        done = store.get("restarts", key) if store is not None and args.resume else None
        if done is not None:
            say(f"restart {name}: resumed from {store.dir}")
            out[name] = done
            continue
        init = {k: jnp.asarray(v) for k, v in init.items()}
        prob, vals, info, traj, why, wall = fit_rung(dict(prob_kw, weight=sel["weight"]), data, init, None, optimiser, args, say, lambda *a, n=name: on_round(n, sel["weight"], *a))
        sc = va.score(data, prob.scene, vals, prob.nuis)
        out[name] = dict(stop=why, steps=info.get("steps"), chi2=sc["chi2_raw"], flux_jy=float(np.sum(vals["pixels"] ** 2)), gain=vals.get("cal.gain"), offset_mas=vals.get("cal.offset"),
                         wall_s=wall)
        np.savez(pathlib.Path(args.out) / f"values_restart_{name}.npz", **vals)
        if store is not None:
            store.put("restarts", key, out[name])
        del prob
        release_memory()
    return out


def g3_exit(res):
    """Gate G3 (plan section 6): an s3 fit whose C1 does not pass exits 4 after writing its result, so the next stage (afterok) does not start. Anything else exits 0."""
    cert = res.get("certified") if isinstance(res, dict) and res.get("mode") == "s3" else None
    return 4 if isinstance(cert, dict) and not (cert.get("C1") or {}).get("passed") else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("probe", "s3", "s4", "s5"))
    p.add_argument("--target", required=True, choices=ds.CAMPAIGN)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--info", default=None, help="dsharp_ms_info.py's JSON: the phase centre of the image's WCS (omitted: 0, 0 and a warning)")
    p.add_argument("--shat", default=None, help="directory of ddid_NN.json (alma_imlup_read): the window scales, used only where the npz has no time/antenna columns")
    p.add_argument("--probe", default=None, help="probe.json of the S1 probe (required by s3, s4 and s5)")
    p.add_argument("--npix", type=int, default=None)
    p.add_argument("--pixel-mas", type=float, default=None)
    p.add_argument("--taper-mas", type=float, default=30.0, help="ICF kernel (--arm icf) and the display convolution of image.fits")
    p.add_argument("--arm", choices=("mem", "icf", "r"), default="mem")
    p.add_argument("--start", choices=("flat", "gaussian"), default="flat")
    p.add_argument("--rungs", type=float, nargs="*", default=None, help="the weights of the ladder (default: the plan's six)")
    p.add_argument("--ref-obs", default="auto")
    p.add_argument("--optimiser", default=PRODUCTION_OPTIMISER, help="name in OPTIMISERS or module:function (default: G2's pick, truncated Newton-CG)")
    p.add_argument("--optimiser-opts", default=None, help="JSON object of options for newton_cg / lbfgsb_newton (alma_optim.run), laid over alma_certify.TUNED; e.g. {\"line_search\": \"quadratic\"} (cg_precision=float32 needs hvp_lowprec_jax, which the production objective lacks)")
    p.add_argument("--certify", default=None, help=f"module:function of alma_certify (default for s3 and s5: {CERTIFY}; ALMA_CERTIFY_RUNNER_UP names C4's optimiser, G2's {RUNNER_UP})")
    p.add_argument("--ladders", default=None, help="comma-separated subset of full,fold1,fold2,fold3,test (default: all, the serial run). A subset runs only those ladders, "
                   "persisting each finished rung under <out>/rungs, and writes no result; test is the finish (pick, test-fold fit, restarts, certification), which reads the other ladders from <out>/rungs")
    p.add_argument("--combine", action="store_true", help="the finish alone (--ladders test): put the persisted ladders of a split run together, exactly as the serial run does")
    p.add_argument("--resume", action="store_true", help="skip rungs (and the test-fold fit and restarts) already persisted under <out>/rungs; a ladder warm-starts from its last finished rung")
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--time-limit", type=float, default=18000.0)
    args = p.parse_args(argv)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zs = load_arrays(args.data)
    if args.mode == "probe":
        return run_probe(args, zs, out)
    if not args.probe:
        raise SystemExit(f"mode {args.mode} needs --probe (the S1 probe.json): it holds the weights, the shifts and alpha")
    if args.certify is None and args.mode in ("s3", "s5"):
        args.certify = CERTIFY
    res = run_mode(args, zs, json.loads(pathlib.Path(args.probe).read_text()), out)
    return res


if __name__ == "__main__":
    res = main()
    # a failed G1 stops the afterok chain of the next stages (plan section 3: stop and return to Ben)
    raise SystemExit(3 if isinstance(res, dict) and res.get("mode") == "probe" and not res["gate"]["G1"] else g3_exit(res))
