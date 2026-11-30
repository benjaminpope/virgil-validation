"""Time to a target goodness of fit from an optimiser's iterate history (the ``maxent`` task). NumPy only; imported by both
workers (virgil's and eht-imaging's environments) and by ``compare.py``.

An ``IterateRecorder`` is called once per iterate of the optimiser (scipy's L-BFGS-B ``callback``) and stores the
``perf_counter`` stamp and, for the iterates asked for, the parameter vector. Nothing is scored while the clock runs: a
fit is timed as it would be without the recorder (one timestamp and one array copy per iterate, microseconds against an
iteration of ``O(N_data N_pix)``), and the neutral ``J`` of the stored iterates is computed afterwards
(``first_iterate_reaching``). Time to target = the stamp of the first iterate whose neutral ``J`` is at or below the
target, measured from the start of the fit call; no interpolation (iterates are 1 step apart).
"""

from __future__ import annotations

import time

import numpy as np


class IterateRecorder:
    """Stamps (seconds since ``t0``) of every iterate and the parameter vectors of the iterates in ``keep`` (1-based
    iterate numbers; None keeps all), stored as ``dtype``.

    ``wall_limit``: seconds of fit time after which the next iterate raises ``StopIteration`` (scipy's L-BFGS-B stops
    cleanly on it); ``stop_reason`` says why. ``check = (every, fn)``: every ``every`` iterates ``fn(x)`` is called, and a
    true result stops the fit (``stop_reason == "targets"``); the time spent in ``fn`` is taken off all later stamps, so the
    stamps are the fit's own. The check is for the cold fit, which is only read for which iterates reach the targets."""

    def __init__(self, t0, keep=None, wall_limit=None, check=None, dtype=float):
        self.t0, self.keep = t0, None if keep is None else set(keep)
        self.wall_limit, self.check, self.dtype = wall_limit, check, dtype
        self.t, self.x, self.paused, self.stop_reason = [], {}, 0.0, None

    def add(self, x):
        now = time.perf_counter()
        n = len(self.t) + 1
        elapsed = now - self.t0 - self.paused
        self.t.append(elapsed)
        if self.keep is None or n in self.keep:
            self.x[n] = np.array(x, dtype=self.dtype)       # a copy: the optimiser reuses its buffer
        if self.wall_limit is not None and elapsed > self.wall_limit:
            self.stop_reason = "wall"
            raise StopIteration
        if self.check is not None and n % int(self.check[0]) == 0:
            hit = bool(self.check[1](x))
            self.paused += time.perf_counter() - now
            if hit:
                self.stop_reason = "targets"
                raise StopIteration

    def __len__(self):
        return len(self.t)


def first_iterate_reaching(objective, xs, target, chunk=128):
    """The first (1-based) iterate whose ``J`` is at or below ``target``, scoring ``xs`` (iterate number -> image or
    logits already mapped to an image) in order, ``chunk`` at a time, and stopping at the first chunk that reaches it.

    ``objective``: function of an array of images (n x npix**2) returning ``J`` per image (``neutral.ImageScorer.objective``).
    Returns ``(index or None, J of every iterate scored)``."""
    keys = sorted(xs)
    scored = []
    for a in range(0, len(keys), chunk):
        ks = keys[a:a + chunk]
        j = np.asarray(objective(np.stack([xs[k] for k in ks])))
        scored.extend(j.tolist())
        hit = np.flatnonzero(j <= target)
        if hit.size:
            return ks[int(hit[0])], scored
    return None, scored


def time_to_target(stamps, j, target):
    """``(iterate, time)`` of the first iterate with ``J <= target`` in a history (``stamps[i]``, ``j[i]`` for iterate
    ``i + 1``), or ``(None, None)``."""
    for i, (t, v) in enumerate(zip(stamps, j)):
        if v <= target:
            return i + 1, float(t)
    return None, None


def tol_key(f):
    """The key of a ``tol_frac`` in rows and the gate file (as in ``alma/imlup_lib.times_at_tolerances``): ``0.001``, ``1e-05``."""
    return f"{f:g}"


def target_from_converged(j_converged, tol_frac, j_start):
    """Neutral ``J`` to reach: ``max(J_conv) + tol_frac * (J_start - max(J_conv))``, the worse converged ``J`` plus a
    fraction of the objective drop (the rule of ``alma/imlup_lib.make_target``)."""
    top = max(j_converged.values())
    return top + tol_frac * (j_start - top)


def first_iterates_reaching(objective, xs, to_image, targets, chunk=128):
    """For each target (key -> J) the first (1-based) iterate of ``xs`` (number -> stored vector, ``to_image`` maps one to
    an image) whose ``J`` is at or below it, or None; scores ``chunk`` at a time and stops once every target is reached.
    Returns ``({key: iterate or None}, J of every iterate scored)``."""
    keys, scored, found = sorted(xs), [], {k: None for k in targets}
    for a in range(0, len(keys), chunk):
        ks = keys[a:a + chunk]
        j = np.asarray(objective(np.stack([to_image(xs[k]) for k in ks])))
        scored.extend(j.tolist())
        for name, goal in targets.items():
            hit = np.flatnonzero(j <= goal)
            if found[name] is None and hit.size:
                found[name] = ks[int(hit[0])]
        if all(v is not None for v in found.values()):
            break
    return found, scored


def run_protocol(args, scorer, fit, to_image, sw, images):
    """The ``maxent`` timed protocol, shared by both workers. ``fit(max_steps, rec)`` runs one fit with the recorder ``rec``
    attached and returns ``(final image, wall seconds, info dict)``; ``to_image`` maps an iterate vector to the unit-flux
    image; ``args``: ``targets`` (tol_frac key -> neutral J), ``primary`` (its key), ``cap_steps``, ``wall_limit_s``,
    ``check_every``, ``reps``.

    Cold fit: up to ``cap_steps`` steps or ``wall_limit_s`` seconds, ended early (the check is off the clock) once the
    tightest target is reached; the first iterate under each target is found from the stored iterates (float32, scored
    afterwards). Warm fits then run to ``ceil(1.02 K) + 5`` steps, ``K`` the largest of those iterates, and each target's
    time is the stamp of its own iterate, median over the repeats. Returns the ``accuracy`` dict and the primary's iterate."""
    import math

    targets = {k: float(v) for k, v in args["targets"].items()}
    primary, cap, reps = args["primary"], int(args["cap_steps"]), int(args["reps"])
    wall = None if args.get("wall_limit_s") is None else float(args["wall_limit_s"])
    tight = min(targets.values())

    def check(x):
        return float(scorer.objective(np.asarray(to_image(x))[None])[0]) <= tight

    rec = IterateRecorder(0.0, None, wall, (int(args["check_every"]), check), dtype=np.float32)
    img, t_fit, info = fit(cap, rec)
    ks, scored = first_iterates_reaching(scorer.objective, rec.x, to_image, targets)
    k_main = ks[primary]
    acc = {"objective_target": targets[primary], "objective_targets": targets, "primary_tol_frac": primary,
           "t_to_target_basis": "warm, JIT excluded", "target_iterate": k_main, "target_iterates": ks, "cap_steps": cap,
           "wall_limit_s": wall, "n_iterates_cold": len(rec), "cold_stop": rec.stop_reason or "fit ended", "t_cold_fit_total": t_fit,
           "best_objective_cold": min(scored),
           "target_reached": {k: v is not None for k, v in ks.items()},
           "t_at_tol_frac_cold": {k: (rec.t[v - 1] if v is not None else None) for k, v in ks.items()}}
    final = float(scorer.objective(img[None])[0])
    last = float(scorer.objective(np.asarray(to_image(rec.x[len(rec)]))[None])[0])
    acc["iterate_image_check_rel"] = abs(last - final) / last     # the last iterate (float32) against the returned image: the x -> image mapping
    reached = {k: v for k, v in ks.items() if v is not None}
    if not reached:     # the cold fit never reached any target: no warm repeats, the row says so
        sw.times["t_cold"] = t_fit
        images.append(img)
        acc.update(matched_objective=False, objective_reached=acc["best_objective_cold"], objective_final=final,
                   t_at_tol_frac={k: None for k in targets}, reason="no target reached within cap_steps / wall_limit_s")
        return acc, None
    sw.times["t_cold"] = rec.t[k_main - 1] if k_main is not None else t_fit
    k_max = max(reached.values())
    times = {k: [] for k in reached}
    ok = {k: [] for k in reached}
    j_at = {k: [] for k in reached}
    n_ok = 0
    for _ in range(reps):
        rec, img, _ = fit_warm(fit, math.ceil(1.02 * k_max) + 5, set(reached.values()), wall)
        if len(rec) < k_max:
            continue
        n_ok += 1
        for k, v in reached.items():
            times[k].append(rec.t[v - 1])
            j_at[k].append(float(scorer.objective(np.asarray(to_image(rec.x[v]))[None])[0]))
            ok[k].append(j_at[k][-1] <= targets[k])
    images.append(img)
    full = {k: bool(times[k]) and n_ok == reps and all(ok[k]) for k in reached}
    acc["t_at_tol_frac"] = {k: (_median(times[k]) if full.get(k) else None) for k in targets}
    acc["t_warm_by_tol_frac"] = {k: times.get(k, []) for k in targets}
    prim = primary in reached
    sw.lists["t_warm"] = times[primary] if prim else []
    acc.update(matched_objective=bool(prim and full[primary]), j_at_target_iterate=j_at.get(primary, []),
               objective_reached=(j_at[primary][-1] if prim and j_at[primary] else None),
               objective_final=float(scorer.objective(img[None])[0]), n_iterates_warm=len(rec))
    return acc, k_main


def fit_warm(fit, max_steps, keep, wall):
    """One warm fit with a recorder keeping only the ``keep`` iterates: ``(recorder, image, info)``."""
    rec = IterateRecorder(0.0, keep, wall, None, dtype=float)
    img, _, info = fit(max_steps, rec)
    return rec, img, info


def _median(v):
    import statistics

    return statistics.median(v)


