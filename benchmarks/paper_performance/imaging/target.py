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
    iterate numbers; None keeps all)."""

    def __init__(self, t0, keep=None):
        self.t0, self.keep = t0, None if keep is None else set(keep)
        self.t, self.x = [], {}

    def add(self, x):
        now = time.perf_counter()
        n = len(self.t) + 1
        self.t.append(now - self.t0)
        if self.keep is None or n in self.keep:
            self.x[n] = np.array(x, dtype=float)       # a copy: the optimiser reuses its buffer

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


def target_from_converged(j_converged, rel_tol):
    """Neutral ``J`` to reach: the larger of the codes' converged ``J`` times ``1 + rel_tol``."""
    return max(j_converged.values()) * (1.0 + rel_tol)
