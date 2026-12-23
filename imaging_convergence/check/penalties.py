"""MEM, TSV and TV as virgil's regularizer docstrings define them, on a flux-unit image ``beta``.

``beta`` is the unit-sum image of a softmax ``Image``, or ``pixels / reference_flux`` of a
``LinearImage``. ``Dx``, ``Dy`` are the steps between neighbouring pixels, with zeros beyond the
edges, so that every step, the edge steps included, is counted once.

- MEM: ``w sum(beta ln(beta/q) - beta + q)``, flat ``q = 1/n`` (Skilling 1989).
- TSV: ``w sum((Dx)^2 + (Dy)^2) / (p/B)^4`` (Kuramochi et al. 2018, ApJ 858, 56).
- TV: ``w sum(sqrt((Dx)^2 + (Dy)^2 + e^2)) / (p/B)``, averaged over the four flips of the
  image, ``e = epsilon / n`` (Rudin, Osher & Fatemi 1992).

``p`` is the pixel scale and ``B`` the beam.
"""

from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.special import xlogy


@lru_cache(maxsize=8)
def differences(npix):
    """Sparse ``(Dx, Dy)`` of shape ``((npix+1)^2, npix^2)``: forward steps of the zero-padded image."""
    pad = npix + 2
    inner = np.zeros((pad, pad), int) - 1
    inner[1:-1, 1:-1] = np.arange(npix * npix).reshape(npix, npix)
    here = inner[:-1, :-1].ravel()
    rows = np.arange(here.size)

    def steps(there):
        there = there.ravel()
        r = np.concatenate([rows[there >= 0], rows[here >= 0]])
        c = np.concatenate([there[there >= 0], here[here >= 0]])
        v = np.concatenate([np.ones((there >= 0).sum()), -np.ones((here >= 0).sum())])
        return sparse.csr_matrix((v, (r, c)), shape=(here.size, npix * npix))

    return steps(inner[:-1, 1:]), steps(inner[1:, :-1])


@lru_cache(maxsize=8)
def flipped_differences(npix):
    """``(Dx, Dy)`` for the image and its three flips."""
    index = np.arange(npix * npix).reshape(npix, npix)
    Dx, Dy = differences(npix)
    out = []
    for flipped in (index, index[::-1], index[:, ::-1], index[::-1, ::-1]):
        perm = sparse.csr_matrix(
            (np.ones(index.size), (np.arange(index.size), flipped.ravel())), shape=(index.size, index.size)
        )
        out.append((Dx @ perm, Dy @ perm))
    return out


class Penalty:
    """One regularizer: ``value``, ``gradient`` and dense ``hessian`` with respect to ``beta``."""

    def __init__(self, kind, weight, npix, pixel_mas=None, beam_mas=None, epsilon=1e-2):
        self.kind, self.weight, self.npix = kind, float(weight), npix
        self.n = npix * npix
        if kind == "tsv":
            self.scale = self.weight / (pixel_mas / beam_mas) ** 4
        elif kind == "tv":
            self.scale = self.weight / (pixel_mas / beam_mas)
            self.floor = epsilon / self.n
        elif kind == "mem":
            self.scale = self.weight
        else:
            raise ValueError(f"unknown regularizer {kind!r}")

    def value(self, beta):
        if self.kind == "mem":
            q = 1.0 / self.n
            return float(self.scale * np.sum(xlogy(beta, beta / q) - beta + q))
        if self.kind == "tsv":
            Dx, Dy = differences(self.npix)
            return float(self.scale * (np.sum((Dx @ beta) ** 2) + np.sum((Dy @ beta) ** 2)))
        total = 0.0
        for Dx, Dy in flipped_differences(self.npix):
            total += np.sum(np.sqrt((Dx @ beta) ** 2 + (Dy @ beta) ** 2 + self.floor**2))
        return float(self.scale * total / 4.0)

    def gradient(self, beta):
        if self.kind == "mem":
            return self.scale * np.log(beta * self.n)
        if self.kind == "tsv":
            Dx, Dy = differences(self.npix)
            return 2.0 * self.scale * (Dx.T @ (Dx @ beta) + Dy.T @ (Dy @ beta))
        g = np.zeros(self.n)
        for Dx, Dy in flipped_differences(self.npix):
            a, b = Dx @ beta, Dy @ beta
            s = np.sqrt(a**2 + b**2 + self.floor**2)
            g += Dx.T @ (a / s) + Dy.T @ (b / s)
        return self.scale * g / 4.0

    def hessian(self, beta):
        if self.kind == "mem":
            return np.diag(self.scale / beta)
        if self.kind == "tsv":
            Dx, Dy = differences(self.npix)
            return (2.0 * self.scale * (Dx.T @ Dx + Dy.T @ Dy)).toarray()
        H = 0
        for Dx, Dy in flipped_differences(self.npix):
            a, b = Dx @ beta, Dy @ beta
            s3 = np.sqrt(a**2 + b**2 + self.floor**2) ** 3
            cross = Dx.T @ sparse.diags(-a * b / s3) @ Dy
            H = H + Dx.T @ sparse.diags((b**2 + self.floor**2) / s3) @ Dx
            H = H + Dy.T @ sparse.diags((a**2 + self.floor**2) / s3) @ Dy + cross + cross.T
        return (self.scale * H / 4.0).toarray()
