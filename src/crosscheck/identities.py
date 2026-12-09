"""Fourier identities that any correct visibility function obeys, and direct quadrature of a brightness.

Nothing here imports virgil, and nothing here says how any model computes its visibility. Each function takes a
callable ``vis(qu, qv)`` (complex visibility at spatial frequencies in cycles per radian, ``qu`` East, ``qv`` North)
and returns the largest absolute residual of one identity; the caller decides what is small enough.

Conventions (roots: mathematics and standards, not any package):

* sky offsets ``(dra, ddec)`` are in milliarcseconds, East and North positive (OIFITS: ``u`` East, ``v`` North);
* the visibility is the Fourier transform of the brightness normalised to one at zero spacing,
  ``V(q) = ∫ I(x) exp(-2πi q·x) d²x / ∫ I d²x`` (Thompson, Moran & Swenson; the OIFITS 2 standard, Duvert et al. 2017,
  takes the same sign), so a unit point source at ``x`` has ``V = exp(-2πi q·x)``;
* a position angle runs from North through East, so a sky rotation by ``θ`` sends a point at position angle ``ψ`` to
  ``ψ + θ``.

The identities, for ``I'`` derived from ``I``:

* zero spacing: ``V(0) = 1``;
* Hermitian symmetry (``I`` is real): ``V(-q) = conj V(q)``;
* shift theorem: ``I'(x) = I(x - d)`` gives ``V'(q) = V(q) exp(-2πi q·d)``;
* similarity theorem: ``I'(x) = I(x / s)`` gives ``V'(q) = V(s q)``;
* rotation theorem: rotating ``I`` by ``θ`` (North through East) gives ``V'(q) = V(Rᵀ q)`` with ``Rᵀ q = (u cos θ - v sin θ,
  u sin θ + v cos θ)``;
* quadrature: ``V(q)`` agrees with the sum of ``w_k exp(-2πi q·x_k)`` over a quadrature rule for the documented brightness.

A :class:`Convention` carries the three things a bug could get wrong (the sign of the shift phase, which of ``u`` and ``v``
multiplies which offset, the unit of an angle). The default is correct; the controls in the test file pass a wrong one
and require the identities to fail.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAS = np.pi / 180.0 / 3600.0 / 1000.0  # one milliarcsecond in radians


@dataclass(frozen=True)
class Convention:
    shift_sign: int = -1  # V' = V exp(shift_sign * 2πi q·d); the standard gives -1
    swap_uv: bool = False  # True multiplies v by dra and u by ddec (wrong)
    angle_unit: str = "deg"  # "deg": angles in degrees, converted to radians; "rad": the number is used as radians (wrong)


DEFAULT = Convention()


def _angle(theta, conv):
    return np.deg2rad(theta) if conv.angle_unit == "deg" else float(theta)


def shift_factor(qu, qv, dra, ddec, conv=DEFAULT):
    """exp(∓2πi q·d) for a shift (dra, ddec) in mas; q in cycles per radian."""
    a, b = (qv, qu) if conv.swap_uv else (qu, qv)
    return np.exp(conv.shift_sign * 2j * np.pi * (a * dra * MAS + b * ddec * MAS))


def rotate_uv(qu, qv, theta_deg, conv=DEFAULT):
    """``Rᵀ q`` for a sky rotation by ``theta_deg`` from North towards East."""
    if conv.swap_uv:
        qu, qv = qv, qu
    t = _angle(theta_deg, conv)
    c, s = np.cos(t), np.sin(t)
    return c * qu - s * qv, s * qu + c * qv


def rotate_offsets(dra, ddec, theta_deg):
    """The sky position (dra, ddec) rotated by ``theta_deg`` North through East (always the correct convention: it describes the sky
    the model is built for, not the check)."""
    t = np.deg2rad(theta_deg)
    return dra * np.cos(t) + ddec * np.sin(t), -dra * np.sin(t) + ddec * np.cos(t)


def unit_vector(pa_deg):
    """(East, North) components of the unit vector at position angle ``pa_deg``."""
    t = np.deg2rad(pa_deg)
    return np.sin(t), np.cos(t)


# --- identities: each returns the largest absolute residual -------------------------------------------------------------


def _max(a):
    return float(np.max(np.abs(a)))


def zero_spacing(vis):
    """|V(0) - 1|."""
    z = np.zeros(1)
    return _max(np.asarray(vis(z, z)) - 1.0)


def hermitian(vis, qu, qv):
    """|V(-q) - conj V(q)|."""
    return _max(np.asarray(vis(-qu, -qv)) - np.conj(np.asarray(vis(qu, qv))))


def shift(vis_base, vis_shifted, qu, qv, dra, ddec, conv=DEFAULT):
    """|V'(q) - V(q) exp(-2πi q·d)|, ``vis_shifted`` being the model built with its centre moved by (dra, ddec)."""
    return _max(np.asarray(vis_shifted(qu, qv)) - np.asarray(vis_base(qu, qv)) * shift_factor(qu, qv, dra, ddec, conv))


def similarity(vis_base, vis_scaled, qu, qv, s):
    """|V'(q) - V(s q)|, ``vis_scaled`` being the model with every size multiplied by ``s``."""
    return _max(np.asarray(vis_scaled(qu, qv)) - np.asarray(vis_base(s * qu, s * qv)))


def rotation(vis_base, vis_rotated, qu, qv, theta_deg, conv=DEFAULT):
    """|V'(q) - V(Rᵀ q)|, ``vis_rotated`` being the model rotated by ``theta_deg`` North through East."""
    ru, rv = rotate_uv(qu, qv, theta_deg, conv)
    return _max(np.asarray(vis_rotated(qu, qv)) - np.asarray(vis_base(ru, rv)))


# --- direct quadrature of a brightness ----------------------------------------------------------------------------------


def gauss_legendre(lo, hi, n):
    """Nodes and weights of the n-point Gauss-Legendre rule on [lo, hi] (SciPy)."""
    from scipy.special import roots_legendre

    x, w = roots_legendre(n)
    return 0.5 * (hi - lo) * x + 0.5 * (hi + lo), 0.5 * (hi - lo) * w


def periodic_nodes(n):
    """n equally spaced angles on [0, 2π) and their weights: the trapezoid rule, spectrally accurate for a periodic integrand
    (its error is the Fourier coefficient of order n of the integrand)."""
    return np.arange(n) * (2 * np.pi / n), np.full(n, 2 * np.pi / n)


def quadrature_vis(x, y, w, qu, qv, sign=-1):
    """Σ w exp(-2πi q·x) / Σ w for sky positions (x East, y North, mas) and weights w (flux in each cell); x, y, w broadcast to one shape."""
    x, y, w = (np.ravel(a) for a in np.broadcast_arrays(x, y, w))
    qu = np.asarray(qu, float)[..., None]
    qv = np.asarray(qv, float)[..., None]
    phase = np.exp(sign * 2j * np.pi * (qu * x * MAS + qv * y * MAS))
    return (phase * w).sum(axis=-1) / w.sum()


def quadrature_agreement(build, vis, qu, qv, n, sign=-1):
    """Largest |V(q) - quadrature| over the draws, and the quadrature's own convergence bound.

    ``build(n)`` returns ``(x, y, w)`` for a rule of size n. The bound is the largest change between size n and size 2n, which
    for the spectrally convergent rules used here overestimates the error of the size-2n rule, so the quadrature is trusted
    to the second number and the first is judged against it plus the model's own documented accuracy.
    """
    q_n = quadrature_vis(*build(n), qu, qv, sign)
    q_2n = quadrature_vis(*build(2 * n), qu, qv, sign)
    return _max(np.asarray(vis(qu, qv)) - q_2n), _max(q_2n - q_n)
