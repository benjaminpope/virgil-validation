"""V25: Fourier identities for every brightness-distribution transform (the `transform` kind of design/node_kinds.yml).

No second formula. Each case builds a virgil model from parameters read from virgil's documentation, evaluates it, and
holds it to identities any correct visibility obeys (src/crosscheck/identities.py, which does not import virgil):

  zero spacing   V(0) = 1 (the documented normalisation: the total flux is divided out);
  Hermitian      V(-q) = conj V(q);
  shift          moving the centre by (dra, ddec) multiplies V by exp(-2πi q·d) (OIFITS: u East, v North);
  similarity     multiplying every size by s maps V(u, v) to V(s u, s v);
  rotation       rotating the model by θ, North through East, rotates the uv plane: V'(q) = V(Rᵀ q);
  quadrature     V agrees with direct two-dimensional quadrature of the documented brightness (SciPy Gauss-Legendre in
                 radius, the trapezoid rule in azimuth).

The test holds nothing about how any model computes its visibility. The brightness functions below are the documented
definitions (docstrings and docs/ of the virgil tag, never its source): the sky position of a disk-plane point, and I(r).

Tolerances. The four exact identities involve no quadrature, so the only error is floating point in float64: a sum of at
most a few hundred terms each good to 1e-16, passed through Bessel functions good to about 1e-13, so ``TOL_EXACT = 1e-8`` is
four orders above the roundoff and far below any convention error (a flipped sign or a swapped axis changes V by O(1)).
The quadrature check has two numbers per case: the quadrature's own convergence bound (the change when the rule is
doubled; the rules are spectrally convergent, so this overestimates the error of the doubled rule), required below
``QUAD_BOUND``; and the agreement with virgil, judged against ``quad_tol`` of the case, which is the documented accuracy of
virgil's own rule at the ``n_r`` used (spectral for the Gauss-Legendre profiles, so 1e-6 covers the 6σ and 8σ truncation
the docs state; 1e-4 for a Gauss-Laguerre tail, which the docs give as good to 4e-5 at its node cap).

Listed, not driven (the PR repeats this table): see ``LISTED_NODES`` (whole nodes) and each case's ``na`` (a check that
does not apply to that case, with the reason). Every transform or formula node of trust/node_kinds.json is either claimed
by a case or listed; ``test_every_node_is_exercised_or_listed`` fails otherwise.

Controls: a flipped shift sign, swapped u and v, and degrees used as radians each make the identities fail.
"""

import json
import pathlib
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pytest

from crosscheck import identities as I  # noqa: E741
from evidence.plugin import record

import virgil.models as vm  # a hard dependency of vv: no skip

pytestmark = pytest.mark.x64

MAS = I.MAS
WL = 1.65e-6  # metres; virgil takes baselines in metres and divides by the wavelength
TOL_EXACT = 1e-8
QUAD_BOUND = 1e-9
S_FACTOR = 1.3  # size scaling
THETA = 37.0  # rotation, degrees North through East
SHIFT = (6.3, -3.1)  # mas; unequal components so swapping u and v is visible
_UNIT = np.random.default_rng(20261208).uniform(-1.0, 1.0, size=(2, 16))  # fixed draws, shared by all cases
ROOTS = ["mathematics", "standards"]
KIND_FILE = pathlib.Path(__file__).resolve().parents[1] / "trust" / "node_kinds.json"
M = "virgil.models."


def _vis_of(component):
    def vis(qu, qv):
        qu, qv = np.atleast_1d(np.asarray(qu, float)), np.atleast_1d(np.asarray(qv, float))
        return np.asarray(component.model(qu * WL, qv * WL, WL))

    return vis


def _vis_fn(fn):
    """A virgil visibility function that takes spatial frequencies (cycles/rad) directly."""

    def vis(qu, qv):
        return np.asarray(fn(np.atleast_1d(np.asarray(qu, float)), np.atleast_1d(np.asarray(qv, float))))

    return vis


def _dirac_ring(u, v, r0, az_amps, az_phis):
    """Thin azimuthally modulated ring at spatial frequencies in cycles/rad.

    virgil 0.5 removes ``cvis_radial_dirac_delta_modulated``; its replacement takes u, v in metres,
    so it is evaluated at a wavelength of 1 m.
    """
    if hasattr(vm, "cvis_radial_dirac_delta_modulated"):
        return vm.cvis_radial_dirac_delta_modulated(u, v, r0, az_amps, az_phis)
    rim = vm.ModulatedGaussianRim(diam=2 * r0, fwhm=0, inc=0, pa=0, az_amps=az_amps, az_pas=az_phis)
    return rim.model(u, v, 1.0)


@dataclass
class Case:
    id: str
    nodes: tuple
    params: dict
    make: Callable  # params -> vis(qu, qv)
    sizes: tuple = ()  # parameters (lengths, mas) multiplied by s
    angles: tuple = ()  # parameters (degrees) increased by θ under a sky rotation
    bright: Callable = None  # (params, n) -> (x, y, w): quadrature cells of the documented brightness
    n_quad: int = 64
    quad_tol: float = 1e-6
    qmax: float = 0.25  # cycles per mas
    rotate: Callable = None  # custom (params, θ) -> params
    scale: Callable = None  # custom (params, s) -> params
    also: tuple = ()  # graph nodes the case exercises that are not in node_kinds.json (claimed in the evidence marker only)
    exact_sum: bool = False  # the brightness is a finite sum of documented cells (bright ignores n): no convergence to test
    circular: bool = False  # rotation does nothing to a circular model, so the rotation control cannot bite
    na: dict = field(default_factory=dict)  # check -> reason it does not apply

    def q(self):
        return self.qmax / MAS * _UNIT[0], self.qmax / MAS * _UNIT[1]

    def scaled(self, s):
        if self.scale:
            return self.scale(self.params, s)
        return {k: (v * s if k in self.sizes else v) for k, v in self.params.items()}

    def rotated(self, theta):
        if self.rotate:
            return self.rotate(self.params, theta)
        return {k: (v + theta if k in self.angles else v) for k, v in self.params.items()}

    def shifted(self, dra, ddec):
        return {**self.params, "dra": dra, "ddec": ddec}


# --- documented brightness of a disk-plane model --------------------------------------------------------------------------


def _disk_cells(p, r, wr, n, harmonic=None, height=None):
    """Cells of a disk-plane brightness. r, wr: radii and weights (I(r) r dr folded in). The disk plane is inclined by ``inc``
    (the minor axis shortened by cos inc) with the major axis at position angle ``pa``; the in-plane azimuth α runs from the
    major axis in the sense of position angle, so the point (r, α) lies at r cos α along pa and r sin α cos(inc) along pa + 90
    (docs/api/models/notes.md, MultipoleDisk and ArchimedeanSpiral). A ring at height h above the plane moves by h sin(inc)
    towards pa + 90 (Cone and PowerLawHeight docstrings). ``harmonic(α)`` is the azimuthal factor, ``height(r)`` the height."""
    a, wa = I.periodic_nodes(2 * n)
    inc = np.deg2rad(p["inc"])
    ex, ey = I.unit_vector(p["pa"])
    fx, fy = I.unit_vector(p["pa"] + 90.0)
    r2, a2 = np.meshgrid(r, a, indexing="ij")
    major = r2 * np.cos(a2)
    minor = r2 * np.sin(a2) * np.cos(inc)
    if height is not None:
        minor = minor + height(r2) * np.sin(inc)
    w = wr[:, None] * wa[None, :] * (1.0 if harmonic is None else harmonic(a2))
    x = major * ex + minor * fx + p.get("dra", 0.0)
    y = major * ey + minor * fy + p.get("ddec", 0.0)
    return x, y, w


def _radial(fn, lo, hi, n):
    r, w = I.gauss_legendre(lo, hi, n)
    return r, w * fn(r) * r


def _disk_bright(profile_fn, rng_fn, harmonic_fn=None, height_fn=None):
    """bright(p, n) for a MultipoleDisk: profile_fn(p, r) is I(r), rng_fn(p) the radial support (lo, hi)."""

    def bright(p, n):
        if profile_fn is None:  # a delta ring: one node, the whole weight
            r, wr = np.array([p["radius"]]), np.array([1.0])
        else:
            lo, hi = rng_fn(p)
            r, wr = _radial(lambda rr: profile_fn(p, rr), lo, hi, 2 * n)
        return _disk_cells(
            p, r, wr, n,
            None if harmonic_fn is None else (lambda al: harmonic_fn(p, al)),
            None if height_fn is None else (lambda rr: height_fn(p, rr)),
        )

    return bright


def _gauss_ring_I(p, r):
    return np.exp(-0.5 * ((r - p["radius"]) / p["sigma"]) ** 2)


def _gauss_ring_range(p):
    return max(p["radius"] - 8 * p["sigma"], 0.0), p["radius"] + 8 * p["sigma"]


def _disk_case(id, nodes, profile, profile_I, rng, extra_sizes=(), n_r=128, harmonics=None, harmonic_fn=None,
               height=None, height_fn=None, quad_tol=1e-6, n_quad=48, base=None, **kw):
    """A MultipoleDisk with the given profile. profile(p) builds the radial profile, profile_I(p, r) is its documented I(r)."""
    params = {"inc": 40.0, "pa": 25.0, "dra": 0.0, "ddec": 0.0, **(base or {})}

    def make(p):
        return _vis_of(vm.MultipoleDisk(
            profile(p),
            harmonics=None if harmonics is None else harmonics(p),
            height=None if height is None else height(p),
            inc=p["inc"], pa=p["pa"], dra=p["dra"], ddec=p["ddec"], n_r=n_r,
        ))

    return Case(
        id, nodes, params, make, sizes=tuple(extra_sizes), angles=("pa",),
        bright=_disk_bright(profile_I, rng, harmonic_fn, height_fn), n_quad=n_quad, quad_tol=quad_tol, **kw,
    )


# --- the cases ---------------------------------------------------------------------------------------------------------------


def _polar_disk_bright(radius_fn, I_fn, sky_fn):
    """Cells of a one-piece disk: radii on [0, R] (or a substitution), azimuth periodic. sky_fn(p, rho, phi) -> (x, y)."""

    def bright(p, n):
        rho, w = I.gauss_legendre(0.0, 1.0, n)
        phi, wphi = I.periodic_nodes(2 * n)
        r2, f2 = np.meshgrid(rho, phi, indexing="ij")
        x, y = sky_fn(p, r2, f2)
        return x + p.get("dra", 0.0), y + p.get("ddec", 0.0), (w * I_fn(p, rho) * radius_fn(p, rho))[:, None] * wphi[None, :]

    return bright


def _limb_cells(p, n, coeff_fn, sky_fn):
    """Limb-darkened disk by the substitution ρ = sin t, μ = cos t (the brightness has a square-root edge in ρ, so Gauss-Legendre
    in ρ would converge only algebraically; in t it is analytic). coeff_fn(p, mu) is I(μ)."""
    t, wt = I.gauss_legendre(0.0, 0.5 * np.pi, n)
    phi, wphi = I.periodic_nodes(2 * n)
    t2, f2 = np.meshgrid(t, phi, indexing="ij")
    rho, mu = np.sin(t2), np.cos(t2)
    x, y = sky_fn(p, rho, f2)
    w = (wt * 1.0)[:, None] * wphi[None, :] * coeff_fn(p, mu) * rho * mu
    return x + p.get("dra", 0.0), y + p.get("ddec", 0.0), w


def _ld_I(p, mu):
    out = np.ones_like(mu)
    for n, u in enumerate(p["u"], start=1):
        out = out - u * (1.0 - mu) ** n
    return out


def _round_sky(p, rho, phi):
    R = 0.5 * p["diam"]
    return R * rho * np.cos(phi), R * rho * np.sin(phi)


def _ellipse_sky(p, rho, phi):
    R = 0.5 * p["diam"]
    ex, ey = I.unit_vector(p["pa"])
    fx, fy = I.unit_vector(p["pa"] + 90.0)
    a, b = R * rho * np.cos(phi), R * p["ratio"] * rho * np.sin(phi)
    return a * ex + b * fx, a * ey + b * fy


def _ring_cells(p, n, amps, phis_deg):
    th, w = I.periodic_nodes(8 * n)
    mod = np.ones_like(th)
    for m, (a, ph) in enumerate(zip(amps, phis_deg), start=1):
        mod = mod + a * np.cos(m * (th - np.deg2rad(ph)))
    return p["r0"] * np.sin(th), p["r0"] * np.cos(th), w * mod


def _binary_rotate(p, theta):
    x, y = I.rotate_offsets(p["dra"], p["ddec"], theta)
    return {**p, "dra": x, "ddec": y}


_R_NODES = np.linspace(2.0, 14.0, 12)
_W_NODES = np.array([1.0, 2.5, 4.0, 3.0, 2.0, 1.5, 1.0, 0.8, 1.2, 2.0, 1.4, 0.6])
_C_NODES = np.array([[0.30] * 12, [0.10] * 12])  # c_m(r): m = 1, 2
_S_NODES = np.array([[-0.15] * 12, [0.05] * 12])
_H_NODES = np.linspace(-1.0, 2.0, 12)


def _mp_cvis_cells(p, n):
    r, w = p["r"], p["w"] / np.sum(p["w"])
    a, wa = I.periodic_nodes(4 * n)
    inc = np.deg2rad(p["inc"])
    ex, ey = I.unit_vector(p["pa"])
    fx, fy = I.unit_vector(p["pa"] + 90.0)
    r2, a2 = np.meshgrid(r, a, indexing="ij")
    fac = np.ones_like(a2)
    for m in (1, 2):
        fac = fac + p["c"][m - 1][:, None] * np.cos(m * a2) + p["s"][m - 1][:, None] * np.sin(m * a2)
    major, minor = r2 * np.cos(a2), r2 * np.sin(a2) * np.cos(inc) + p["h"][:, None] * np.sin(inc)
    return major * ex + minor * fx, major * ey + minor * fy, w[:, None] * wa[None, :] * fac


def _make_mp_cvis(p):
    return _vis_fn(lambda qu, qv: vm.multipole_disk_cvis(
        qu, qv, p["r"], p["w"], inc=p["inc"], pa=p["pa"], c=p["c"], s=p["s"], height=p["h"]))


def _scale_mp(p, s):
    return {**p, "r": p["r"] * s, "h": p["h"] * s}


_NO_SHIFT_CENTRED = "no centre parameter: the function is centred by construction"

CASES = [
    Case(
        "UniformDisk", (M + "Component", M + "SourceModel"),
        {"diam": 3.0, "dra": 0.0, "ddec": 0.0}, lambda p: _vis_of(vm.UniformDisk(diam=p["diam"], dra=p["dra"], ddec=p["ddec"])),
        sizes=("diam",), circular=True, n_quad=64, qmax=0.3,
        bright=_polar_disk_bright(lambda p, rho: 0.25 * p["diam"] ** 2 * rho, lambda p, rho: np.ones_like(rho), _round_sky),
    ),
    Case(
        "GaussianDisk", (M + "Component", M + "SourceModel"),
        {"sigma": 2.0, "dra": 0.0, "ddec": 0.0}, lambda p: _vis_of(vm.GaussianDisk(sigma=p["sigma"], dra=p["dra"], ddec=p["ddec"])),
        sizes=("sigma",), circular=True, n_quad=64,
        bright=_polar_disk_bright(
            lambda p, rho: (8 * p["sigma"]) ** 2 * rho,
            lambda p, rho: np.exp(-0.5 * (8 * rho) ** 2),
            lambda p, rho, phi: (8 * p["sigma"] * rho * np.cos(phi), 8 * p["sigma"] * rho * np.sin(phi)),
        ),
    ),
    Case(
        "LimbDarkenedDisk", (M + "LimbDarkenedDisk",),
        {"diam": 3.0, "u": (0.4, 0.25), "dra": 0.0, "ddec": 0.0},
        lambda p: _vis_of(vm.LimbDarkenedDisk(diam=p["diam"], u=list(p["u"]), dra=p["dra"], ddec=p["ddec"])),
        sizes=("diam",), circular=True, n_quad=40, qmax=0.3,
        bright=lambda p, n: _limb_cells(p, n, _ld_I, _round_sky),
    ),
    Case(
        "EllipticalLimbDarkenedDisk", (M + "EllipticalLimbDarkenedDisk",),
        {"diam": 4.0, "ratio": 0.6, "pa": 30.0, "u": (0.5, 0.1), "dra": 0.0, "ddec": 0.0},
        lambda p: _vis_of(vm.EllipticalLimbDarkenedDisk(
            diam=p["diam"], ratio=p["ratio"], pa=p["pa"], u=list(p["u"]), dra=p["dra"], ddec=p["ddec"])),
        sizes=("diam",), angles=("pa",), n_quad=40, qmax=0.2,
        bright=lambda p, n: _limb_cells(p, n, _ld_I, _ellipse_sky),
    ),
    Case(
        "cvis_uniform_disk", (M + "cvis_uniform_disk",),
        {"diam": 3.0, "dra": 0.0, "ddec": 0.0},
        lambda p: _vis_fn(lambda qu, qv: vm.cvis_uniform_disk(qu, qv, p["diam"], p["dra"], p["ddec"])),
        sizes=("diam",), circular=True, n_quad=64, qmax=0.3,
        bright=_polar_disk_bright(lambda p, rho: 0.25 * p["diam"] ** 2 * rho, lambda p, rho: np.ones_like(rho), _round_sky),
    ),
    Case(
        "cvis_limb_darkened_disk", (M + "cvis_limb_darkened_disk",),
        {"diam": 3.0, "coeffs": (0.5, 0.3, 0.2), "powers": (0.0, 2.0, 3.5), "dra": 0.0, "ddec": 0.0},
        lambda p: _vis_fn(lambda qu, qv: vm.cvis_limb_darkened_disk(
            qu, qv, p["diam"], np.array(p["coeffs"]), tuple(p["powers"]), p["dra"], p["ddec"])),
        sizes=("diam",), circular=True, n_quad=40, qmax=0.3,
        bright=lambda p, n: _limb_cells(
            p, n, lambda pp, mu: sum(a * mu ** nu for a, nu in zip(pp["coeffs"], pp["powers"])), _round_sky),
    ),
    Case(
        "cvis_binary", (M + "cvis_binary",),
        {"dra": 7.0, "ddec": -4.5, "flux": 0.3},
        lambda p: _vis_fn(lambda qu, qv: vm.cvis_binary(qu, qv, p["dra"], p["ddec"], p["flux"])),
        rotate=_binary_rotate, scale=lambda p, s: {**p, "dra": p["dra"] * s, "ddec": p["ddec"] * s}, n_quad=1, exact_sum=True,
        bright=lambda p, n: (np.array([0.0, p["dra"]]), np.array([0.0, p["ddec"]]), np.array([1.0, p["flux"]])),
        na={"shift": "the primary is fixed at the origin: there is no centre to move (separation scaling and rotation of the "
                     "separation are exercised instead)"},
    ),
    Case(
        "cvis_radial_dirac_delta_modulated", (M + "cvis_radial_dirac_delta_modulated",),
        {"r0": 6.0, "amps": (0.4, 0.2), "phis": (25.0, 70.0)},
        lambda p: _vis_fn(lambda qu, qv: _dirac_ring(
            qu, qv, p["r0"], np.array(p["amps"]), np.array(p["phis"]))),
        sizes=("r0",), rotate=lambda p, th: {**p, "phis": tuple(np.array(p["phis"]) + th)}, n_quad=32,
        bright=lambda p, n: _ring_cells(p, n, p["amps"], p["phis"]),
        na={"shift": _NO_SHIFT_CENTRED},
    ),
    Case(
        "multipole_disk_cvis", (M + "multipole_disk_cvis",),
        {"r": _R_NODES, "w": _W_NODES, "inc": 50.0, "pa": 30.0, "c": _C_NODES, "s": _S_NODES, "h": _H_NODES},
        _make_mp_cvis, scale=_scale_mp, angles=("pa",), bright=_mp_cvis_cells, n_quad=24, qmax=0.2,
        na={"shift": _NO_SHIFT_CENTRED},
    ),
    _disk_case(
        "ThinRing", (M + "ThinRing",), lambda p: vm.ThinRing(radius=p["radius"]),
        None, None, base={"radius": 8.0}, extra_sizes=("radius",), n_quad=48,
    ),
    _disk_case(
        "GaussianRing", (M + "GaussianRing",), lambda p: vm.GaussianRing(radius=p["radius"], sigma=p["sigma"]),
        _gauss_ring_I, _gauss_ring_range, base={"radius": 10.0, "sigma": 1.5}, extra_sizes=("radius", "sigma"),
    ),
    _disk_case(
        "RadialPowerLaw sharp edges", (M + "RadialPowerLaw",),
        lambda p: vm.RadialPowerLaw(r_in=p["r_in"], r_out=p["r_out"], index=-1.0),
        lambda p, r: r ** -1.0, lambda p: (p["r_in"], p["r_out"]),
        base={"r_in": 4.0, "r_out": 12.0}, extra_sizes=("r_in", "r_out"),
    ),
    _disk_case(
        "RadialPowerLaw soft edges", (M + "RadialPowerLaw",),
        lambda p: vm.RadialPowerLaw(r_in=p["r_in"], r_out=p["r_out"], index=-0.5, edge_sigma=p["es"]),
        lambda p, r: r ** -0.5 * 0.5 * (_erf((r - p["r_in"]) / (np.sqrt(2) * p["es"])) - _erf((r - p["r_out"]) / (np.sqrt(2) * p["es"]))),
        lambda p: (max(p["r_in"] - 8 * p["es"], 0.05), p["r_out"] + 8 * p["es"]),
        base={"r_in": 4.0, "r_out": 12.0, "es": 0.4}, extra_sizes=("r_in", "r_out", "es"), n_quad=64, n_r=160,
    ),
    _disk_case(
        "ExpTail with cutoff", (M + "ExpTail",),
        lambda p: vm.ExpTail(r_in=p["r_in"], scale_length=p["L"], cutoff=30),
        lambda p, r: np.exp(-(r - p["r_in"]) / p["L"]), lambda p: (p["r_in"], p["r_in"] + 30 * p["L"]),
        base={"r_in": 3.0, "L": 2.5}, extra_sizes=("r_in", "L"), n_quad=64, n_r=160, qmax=0.1,
    ),
    _disk_case(
        "ExpTail whole tail", (M + "ExpTail",),
        lambda p: vm.ExpTail(r_in=p["r_in"], scale_length=p["L"]),
        lambda p, r: np.exp(-(r - p["r_in"]) / p["L"]), lambda p: (p["r_in"], p["r_in"] + 40 * p["L"]),
        base={"r_in": 3.0, "L": 2.5}, extra_sizes=("r_in", "L"), n_quad=64, n_r=150, qmax=0.04, quad_tol=1e-4,
    ),
    _disk_case(
        "Gap", (M + "Gap",),
        lambda p: vm.Gap(vm.GaussianRing(radius=p["radius"], sigma=p["sigma"]), radius=p["g_r"], sigma=p["g_s"], depth=0.7),
        lambda p, r: _gauss_ring_I(p, r) * (1.0 - 0.7 * np.exp(-0.5 * ((r - p["g_r"]) / p["g_s"]) ** 2)),
        _gauss_ring_range, base={"radius": 10.0, "sigma": 3.0, "g_r": 10.0, "g_s": 0.8},
        extra_sizes=("radius", "sigma", "g_r", "g_s"), n_quad=64, n_r=160,
    ),
    _disk_case(
        "RadialSum", (M + "RadialSum",),
        lambda p: vm.RadialSum(
            inner=vm.GaussianRing(radius=p["r1"], sigma=p["s1"]),
            outer=(vm.GaussianRing(radius=p["r2"], sigma=p["s2"]), 0.5)),
        lambda p, r: _ring_share(p["r1"], p["s1"], r) + 0.5 * _ring_share(p["r2"], p["s2"], r),
        lambda p: (max(p["r1"] - 8 * p["s1"], 0.0), p["r2"] + 8 * p["s2"]),
        base={"r1": 3.0, "s1": 0.5, "r2": 8.0, "s2": 1.0}, extra_sizes=("r1", "s1", "r2", "s2"), n_quad=64, n_r=128,
    ),
    _disk_case(
        "VonMises harmonics", (M + "VonMises",),
        lambda p: vm.GaussianRing(radius=p["radius"], sigma=p["sigma"]), _gauss_ring_I, _gauss_ring_range,
        harmonics=lambda p: vm.VonMises(kappa=2.0, theta0=40.0),
        harmonic_fn=lambda p, al: np.exp(2.0 * np.cos(al - np.deg2rad(40.0))) / _mean_exp(2.0),
        base={"radius": 10.0, "sigma": 1.5}, extra_sizes=("radius", "sigma"),
        rotate=None,
    ),
    _disk_case(
        "Cone height", (M + "Cone",),
        lambda p: vm.GaussianRing(radius=p["radius"], sigma=p["sigma"]), _gauss_ring_I, _gauss_ring_range,
        height=lambda p: vm.Cone(alpha=35.0, tip=p["tip"]),
        height_fn=lambda p, r: r / np.tan(np.deg2rad(35.0)) - p["tip"],
        base={"radius": 10.0, "sigma": 1.5, "tip": 1.0}, extra_sizes=("radius", "sigma", "tip"), n_quad=64, n_r=160,
    ),
    _disk_case(
        "PowerLawHeight", (M + "PowerLawHeight",),
        lambda p: vm.GaussianRing(radius=p["radius"], sigma=p["sigma"]), _gauss_ring_I, _gauss_ring_range,
        height=lambda p: vm.PowerLawHeight(h_ref=p["h_ref"], r_ref=p["r_ref"], psi=1.3),
        height_fn=lambda p, r: p["h_ref"] * (r / p["r_ref"]) ** 1.3,
        base={"radius": 10.0, "sigma": 1.5, "h_ref": -1.5, "r_ref": 10.0},
        extra_sizes=("radius", "sigma", "h_ref", "r_ref"), n_quad=64, n_r=160,
    ),
    Case(
        "TruncatedCone", (M + "TruncatedCone",),
        {"tip": 5.0, "alpha": 30.0, "s0": 4.0, "length": 10.0, "width": 1.0, "tilt": 25.0, "pa": 40.0, "ratio": 0.8,
         "dra": 0.0, "ddec": 0.0},
        lambda p: _vis_of(vm.TruncatedCone(
            tip=p["tip"], alpha=p["alpha"], s0=p["s0"], length=p["length"], width=p["width"], tilt=p["tilt"], pa=p["pa"],
            ratio=p["ratio"], dra=p["dra"], ddec=p["ddec"], n_rings=96)),
        sizes=("tip", "s0", "length", "width"), angles=("pa",), qmax=0.1,
        na={"quadrature": "the cross-section across the shell is described only as a rings stack in the notes: quadrature of it "
                          "would be a second implementation of the model, which this harness avoids"},
    ),
    Case(
        "FlaredDiskGaussian", (M + "FlaredDisk",),
        {"sigma_theta": 60.0, "radius": 40.0, "fwhm": 25.0, "inc": 40.0, "pa": 30.0, "pixel_scale_mas": 2.0, "skew": 0.2,
         "aspect": 0.05, "rotation_deg": 0.0, "dra": 0.0, "ddec": 0.0},
        lambda p: _vis_of(vm.FlaredDiskGaussian(
            sigma_theta=p["sigma_theta"], radius=p["radius"], fwhm=p["fwhm"], inc=p["inc"], pa=p["pa"], npix=96,
            pixel_scale_mas=p["pixel_scale_mas"], skew=p["skew"], aspect=p["aspect"], rotation_deg=p["rotation_deg"],
            dra=p["dra"], ddec=p["ddec"], ft="dft")),
        sizes=("radius", "fwhm", "pixel_scale_mas"), angles=("pa", "rotation_deg"), qmax=0.02, also=(M + "FlaredDiskGaussian",),
        na={"quadrature": "an empirical brightness on a pixel grid (Blakely et al. 2024): quadrature of it would be a second "
                          "implementation of the model, which this harness avoids"},
    ),
]


def _erf(x):
    from scipy.special import erf

    return erf(x)


def _ring_share(r0, sig, r):
    """A Gaussian ring normalised to unit total light in the disk plane, ∫ I r dr = 1 (RadialSum docstring), by quadrature."""
    lo, hi = max(r0 - 8 * sig, 0.0), r0 + 8 * sig
    rr, w = I.gauss_legendre(lo, hi, 400)
    norm = np.sum(w * rr * np.exp(-0.5 * ((rr - r0) / sig) ** 2))
    return np.exp(-0.5 * ((r - r0) / sig) ** 2) / norm


def _mean_exp(kappa):
    a, w = I.periodic_nodes(4096)
    return float(np.mean(np.exp(kappa * np.cos(a))))


# --- pixel images (documented: pixel fluxes at pixel centres; row 0 North, column 0 East) ----------------------------------

_PIX = np.random.default_rng(7).uniform(0.2, 1.0, size=(6, 8))
_LOG = np.log(_PIX)


def _pixel_cells(p, flux, rotation):
    nrow, ncol = flux.shape
    i, j = np.meshgrid(np.arange(nrow), np.arange(ncol), indexing="ij")
    x = ((ncol - 1) / 2 - j) * p["pixel_scale_mas"]
    y = ((nrow - 1) / 2 - i) * p["pixel_scale_mas"]
    x, y = I.rotate_offsets(x, y, rotation)
    return x + p["dra"], y + p["ddec"], flux


def _softmax(a):
    e = np.exp(a - a.max())
    return e / e.sum()


_IMG_BASE = {"pixel_scale_mas": 2.0, "rotation_deg": 0.0, "dra": 0.0, "ddec": 0.0}

_FLOOR = 1e-20  # passed to from_model: pixels fainter than floor x the brightest are raised to it (from_brightness docstring)
_FM_BASE = {"sigma": 3.0, "pixel_scale_mas": 1.5, "dra": 0.0, "ddec": 0.0}


def _from_model_cells(p, n):
    """Pixels sample the model's brightness at the pixel centres (Image.from_model docstring); the model is a circular Gaussian."""
    x, y, _ = _pixel_cells({**p, "pixel_scale_mas": p["pixel_scale_mas"], "dra": 0.0, "ddec": 0.0}, np.ones((24, 24)), 0.0)
    g = np.exp(-0.5 * (x ** 2 + y ** 2) / p["sigma"] ** 2)
    return x + p["dra"], y + p["ddec"], np.maximum(g, _FLOOR * g.max())  # from_brightness raises faint pixels to floor x brightest


CASES += [
    Case(
        "LinearImage", (M + "LinearImage",), dict(_IMG_BASE),
        lambda p: _vis_of(vm.LinearImage(
            _PIX, pixel_scale_mas=p["pixel_scale_mas"], dra=p["dra"], ddec=p["ddec"], rotation_deg=p["rotation_deg"], ft="dft")),
        sizes=("pixel_scale_mas",), angles=("rotation_deg",), n_quad=1, exact_sum=True, qmax=0.1,
        bright=lambda p, n: _pixel_cells(p, _PIX, p["rotation_deg"]),
    ),
    Case(
        "Image.from_model", (M + "Image.from_model",), dict(_FM_BASE),
        lambda p: _vis_of(vm.Image.from_model(
            vm.GaussianDisk(sigma=p["sigma"]), 24, p["pixel_scale_mas"], dra=p["dra"], ddec=p["ddec"], ft="dft", floor=_FLOOR)),
        sizes=("sigma", "pixel_scale_mas"), n_quad=1, exact_sum=True, qmax=0.1, circular=True, bright=_from_model_cells,
        na={"rotation": "the source is circular and sampled on a grid, so rotating the grid changes the sampling error: the "
                        "identity would hold only to the pixelisation error, which is not a bound this harness can state"},
    ),
]


LISTED_NODES = {
    M + "Attached": "needs a KeplerOrbit; the placement is validated by the orbit tests, and the brightness is the wrapped component's, "
                    "driven above",
    M + "OrbitalBinary": "needs a KeplerOrbit; a point-source pair whose position is the orbit's, validated by the orbit tests",
    M + "HarmonixModel": "a pass-through to an external source's own visibility method; virgil documents no brightness of its own",
    M + "Image.model_on_grid": "the lattice path needs an OIData uv grid from the data layer, and off the lattice it is the plain model, "
                               "whose Fourier sum is checked in the Image.from_model case",
}
_NOT_VIS = ("not a component or a visibility function ({what}): no Fourier identity applies")
# The `formula` nodes of trust/node_kinds.json, frozen by name: a node added later fails the guard until someone classifies it here.
LISTED_FORMULA = {
    **{n: _NOT_VIS.format(what="a statistic or estimator") for n in (
        "virgil.crossval.fold_masks", "virgil.detection.local_nsigma", "virgil.epochs.PrimaryDiameter",
        "virgil.epochs.estimate_primary_diameter", "virgil.grid_fit.Gaussian", "virgil.grid_fit.linear_flux_grid",
        "virgil.inference.fisher", "virgil.inference.hessian_matrix", "virgil.inference.laplace_covariance",
        "virgil.inference.objective_laplace_covariance", "virgil.inference.observed_information",
        "virgil.likelihood.group_outlier_mixture", "virgil.limits.delta_mag_to_flux", "virgil.limits.flux_to_delta_mag",
        "virgil.limits.ruffio_upperlimit", "virgil.metrics.align", "virgil.metrics.ncc", "virgil.metrics.rms_convolved",
        "virgil.mode_search.logmeanexp", "virgil.orbit_cells.position_leg", "virgil.orbit_cells.search_cell")},
    **{n: _NOT_VIS.format(what="a spectrum") for n in (
        "virgil.spectra.BlackBody", "virgil.spectra.GaussianLine", "virgil.spectra.LorentzianLine")},
    **{n: _NOT_VIS.format(what="an image or image-prior generator with no visibility function of its own") for n in (
        "virgil.fields.GaussianField", "virgil.scenes.gaussian_blob", "virgil.scenes.ring", "virgil.imaging.clean",
        "virgil.imaging.convolve_beam")},
}


def _kinds():
    data = json.loads(KIND_FILE.read_text())["nodes"]
    return {n: v["kind"] for n, v in data.items() if v["kind"] in ("transform", "formula")}


def _claimed():
    return {n for c in CASES for n in c.nodes}


@pytest.mark.validates("crosscheck.identities", roots=["self-consistency"], kind="guard")
def test_every_node_is_exercised_or_listed():
    """Every transform node of trust/node_kinds.json is claimed by a case or listed with a reason, and the formula nodes are the
    frozen set LISTED_FORMULA (a new formula node, or one that disappears, fails here until classified)."""
    kinds = _kinds()
    assert len(kinds) >= 50, "node_kinds.json is not the V20 output"
    transform = {n for n, k in kinds.items() if k == "transform"}
    formula = {n for n, k in kinds.items() if k == "formula"}
    assert formula == set(LISTED_FORMULA), (sorted(formula - set(LISTED_FORMULA)), sorted(set(LISTED_FORMULA) - formula))
    missing = sorted(n for n in transform if n not in _claimed() and n not in LISTED_NODES)
    assert not missing, f"neither exercised nor listed: {missing}"
    assert _claimed() | set(LISTED_NODES) <= set(kinds), sorted((_claimed() | set(LISTED_NODES)) - set(kinds))
    assert all(len(r) > 20 for r in {**LISTED_NODES, **LISTED_FORMULA}.values())


# --- the identities, one test per (check, case) that applies ----------------------------------------------------------------

CHECKS = ("zero_spacing", "hermitian", "shift", "similarity", "rotation", "quadrature")
# Zero spacing, Hermitian symmetry and similarity hold under either Fourier sign and either axis assignment, so only
# mathematics is exercised; the shift phase (OIFITS sign, u East, v North), the rotation sense (North through East) and the
# quadrature of a documented brightness in sky coordinates also use the standards.
CHECK_ROOTS = {"zero_spacing": ["mathematics"], "hermitian": ["mathematics"], "similarity": ["mathematics"],
               "shift": ROOTS, "rotation": ROOTS, "quadrature": ROOTS}
# The five relational identities compare a model with a transform of itself: they catch a broken transform, not a consistently
# wrong absolute brightness. Only the quadrature check ties a model to its documented brightness.


def _pairs(check):
    out = []
    for c in CASES:
        if check in c.na or (check == "quadrature" and c.bright is None):
            continue
        out.append(pytest.param(c, id=c.id, marks=pytest.mark.validates(*c.nodes, *c.also, roots=CHECK_ROOTS[check])))
    return out


@pytest.mark.validates("crosscheck.identities", roots=["self-consistency"], kind="guard")
def test_inapplicable_checks_are_listed_with_a_reason():
    for c in CASES:
        for chk, reason in c.na.items():
            assert chk in CHECKS and len(reason) > 20, (c.id, chk)
        assert c.bright is not None or "quadrature" in c.na, c.id


@pytest.mark.parametrize("case", _pairs("zero_spacing"))
def test_zero_spacing_is_total_flux(case):
    assert record("residual", I.zero_spacing(case.make(case.params))) < TOL_EXACT


@pytest.mark.parametrize("case", _pairs("hermitian"))
def test_hermitian_symmetry(case):
    qu, qv = case.q()
    assert record("residual", I.hermitian(case.make(case.params), qu, qv)) < TOL_EXACT


@pytest.mark.parametrize("case", _pairs("shift"))
def test_shift_theorem(case):
    qu, qv = case.q()
    res = I.shift(case.make(case.params), case.make(case.shifted(*SHIFT)), qu, qv, *SHIFT)
    assert record("residual", res) < TOL_EXACT


@pytest.mark.parametrize("case", _pairs("similarity"))
def test_similarity_theorem(case):
    qu, qv = case.q()
    s = S_FACTOR
    assert record("residual", I.similarity(case.make(case.params), case.make(case.scaled(s)), qu, qv, s)) < TOL_EXACT


@pytest.mark.parametrize("case", _pairs("rotation"))
def test_rotation_theorem(case):
    qu, qv = case.q()
    assert record("residual", I.rotation(case.make(case.params), case.make(case.rotated(THETA)), qu, qv, THETA)) < TOL_EXACT


@pytest.mark.parametrize("case", _pairs("quadrature"))
def test_matches_direct_quadrature_of_the_documented_brightness(case):
    qu, qv = case.q()
    err, bound = I.quadrature_agreement(lambda n: case.bright(case.params, n), case.make(case.params), qu, qv, case.n_quad)
    record("quad_err", err)
    record("quad_bound", bound)
    record("quad_tol", case.quad_tol)
    if case.exact_sum:  # a finite sum of documented cells (pixels, point sources): the rule does not depend on n, so there is no
        assert bound == 0.0  # convergence to test; the agreement below is the whole check
    else:
        assert bound < QUAD_BOUND, f"the quadrature itself has not converged: {bound:.2e}"
    assert err < case.quad_tol


# --- controls: a wrong convention must fail the harness ------------------------------------------------------------------

WRONG = {
    "flipped shift sign": I.Convention(shift_sign=+1),
    "swapped u and v": I.Convention(swap_uv=True),
    "degrees for radians": I.Convention(angle_unit="rad"),
}


def _failures(conv):
    """Cases whose identities fail under ``conv``, by check, with the cases where the check could be insensitive removed."""
    out = {"shift": [], "rotation": []}
    for c in CASES:
        qu, qv = c.q()
        base = c.make(c.params)
        if "shift" not in c.na:
            out["shift"].append((c.id, I.shift(base, c.make(c.shifted(*SHIFT)), qu, qv, *SHIFT, conv=conv)))
        if not c.circular:
            out["rotation"].append((c.id, I.rotation(base, c.make(c.rotated(THETA)), qu, qv, THETA, conv=conv)))
    return out


@pytest.mark.validates("crosscheck.identities", roots=ROOTS, kind="control")
@pytest.mark.parametrize("name", list(WRONG))
def test_a_wrong_convention_fails_the_harness(name):
    """Control. Every case the check applies to fails: the shift check under a flipped sign or swapped axes, the rotation check
    under swapped axes or degrees read as radians (a circular model has no rotation to get wrong, so it is left out there)."""
    conv = WRONG[name]
    fails = _failures(conv)
    checks = {"flipped shift sign": ["shift"], "swapped u and v": ["shift", "rotation"],
              "degrees for radians": ["rotation"]}[name]
    for chk in checks:
        assert fails[chk], chk
        record(f"min_residual_{chk}", min(r for _, r in fails[chk]))
        bad = [(i, r) for i, r in fails[chk] if r < 100 * TOL_EXACT]
        assert not bad, f"{name} slipped through the {chk} check on: {bad}"


# Quadrature controls: a mirrored or sign-flipped brightness must disagree with virgil by far more than quad_tol. The documented
# brightness is changed after it is built (x -> -x, or the sky mirrored about the major axis, which flips the azimuth sense and
# the sign of a height), and the Fourier sign of the quadrature itself is flipped.


def _mirror_x(x, y, w, p):
    return -x, y, w


def _mirror_major(x, y, w, p):
    ex, ey = I.unit_vector(p["pa"])
    fx, fy = I.unit_vector(p["pa"] + 90.0)
    a, b = x * ex + y * ey, x * fx + y * fy
    return a * ex - b * fx, a * ey - b * fy, w


QUAD_CONTROLS = {
    "VonMises harmonics, azimuth sense flipped": ("VonMises harmonics", _mirror_major, -1),
    "Cone, height sign flipped": ("Cone height", _mirror_major, -1),
    "PowerLawHeight, height sign flipped": ("PowerLawHeight", _mirror_major, -1),
    "multipole_disk_cvis, azimuth and height flipped": ("multipole_disk_cvis", _mirror_major, -1),
    "EllipticalLimbDarkenedDisk, East-West mirrored": ("EllipticalLimbDarkenedDisk", _mirror_x, -1),
    "LinearImage, East-West mirrored": ("LinearImage", _mirror_x, -1),
    "cvis_binary, Fourier sign flipped": ("cvis_binary", None, +1),
    "multipole_disk_cvis, Fourier sign flipped": ("multipole_disk_cvis", None, +1),
}


@pytest.mark.validates("crosscheck.identities", roots=ROOTS, kind="control")
@pytest.mark.parametrize("name", list(QUAD_CONTROLS))
def test_a_wrong_brightness_fails_the_quadrature_check(name):
    cid, tweak, sign = QUAD_CONTROLS[name]
    c = next(c for c in CASES if c.id == cid)
    qu, qv = c.q()

    def build(n):
        cells = c.bright(c.params, n)
        return cells if tweak is None else tweak(*cells, c.params)

    err, _ = I.quadrature_agreement(build, c.make(c.params), qu, qv, c.n_quad, sign=sign)
    record("control_err", err)
    assert err > 1000 * c.quad_tol, f"{name}: the quadrature check did not notice (err {err:.2e})"
