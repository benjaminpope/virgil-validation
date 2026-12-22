"""``crosscheck.identities`` against closed forms (design/trust_specs/tc6_small_nodes.md).

A uniform disk, a circular Gaussian and a point, each at an offset, have textbook visibilities. The quadrature of
``crosscheck.identities`` must match them and each of its identities must hold for them; wrong versions of the harness, and
wrong models given to the correct harness, must show. No random inputs; virgil is not used.
"""

import numpy as np
import pytest
from scipy.special import j1

from crosscheck import identities as I  # noqa: E741
from evidence.plugin import record

NODE = "crosscheck.identities"
ROOTS = ["mathematics", "standards"]
MAS = np.pi / 180.0 / 3600.0 / 1000.0

TOL_EXACT = 1e-12  # float64 roundoff on phases of tens of radians
TOL_QUAD = 1e-10  # spectrally convergent rules; a Gaussian cut at 8 sigma loses 1e-14 of its flux
WRONG = 1e-2  # a wrong convention changes V by order one

# 40 frequencies on a spiral out to 0.25 cycles per mas, cycles per radian
_K = np.arange(1, 41)
QU = 0.25 / MAS * (_K / 40) * np.cos(2.399963 * _K)
QV = 0.25 / MAS * (_K / 40) * np.sin(2.399963 * _K)

DIAM, FWHM = 3.0, 2.0  # mas
OFFSET = (6.3, -3.1)  # mas East, North
D = (-1.7, 2.2)  # a further shift
OTHER = (2.0, 5.5)  # a second offset, not along OFFSET
S, THETA = 1.3, 37.0


# --- closed forms -----------------------------------------------------------------------------------------------------


def phase(qu, qv, dra, ddec):
    return np.exp(-2j * np.pi * (qu * dra + qv * ddec) * MAS)


def vis_disk(qu, qv, size, dra, ddec):
    x = np.pi * size * MAS * np.hypot(qu, qv)
    safe = np.where(x == 0, 1.0, x)
    return np.where(x == 0, 1.0, 2 * j1(safe) / safe) * phase(qu, qv, dra, ddec)


def vis_gauss(qu, qv, size, dra, ddec):
    return np.exp(-((np.pi * size * MAS * np.hypot(qu, qv)) ** 2) / (4 * np.log(2))) * phase(qu, qv, dra, ddec)


def vis_point(qu, qv, size, dra, ddec):
    return phase(qu, qv, dra, ddec)


FORMS = {"disk": (vis_disk, DIAM), "gaussian": (vis_gauss, FWHM), "point": (vis_point, 0.0)}


def model(name, size=None, offset=OFFSET):
    fn, s0 = FORMS[name]
    return lambda qu, qv: fn(qu, qv, s0 if size is None else size, *offset)


def cells(name, n):
    """Quadrature cells (x East, y North, weight) of the brightness."""
    dra, ddec = OFFSET
    if name == "point":
        return np.array(dra), np.array(ddec), np.array(3.7)  # any flux: the sum is normalized
    if name == "disk":
        r, wr = I.gauss_legendre(0.0, DIAM / 2, n)
        wr = wr * r
    else:
        sigma = FWHM / (2 * np.sqrt(2 * np.log(2)))
        r, wr = I.gauss_legendre(0.0, 8 * sigma, n)
        wr = wr * r * np.exp(-0.5 * (r / sigma) ** 2)
    a, wa = I.periodic_nodes(2 * n)
    r2, a2 = np.meshgrid(r, a, indexing="ij")
    return r2 * np.sin(a2) + dra, r2 * np.cos(a2) + ddec, wr[:, None] * wa[None, :]


def residuals(name, I):  # noqa: E741  (the harness under test, so that a broken copy can be passed)
    """Every identity on the closed form ``name``."""
    fn, s0 = FORMS[name]
    base = model(name)
    shifted = model(name, offset=(OFFSET[0] + D[0], OFFSET[1] + D[1]))
    scaled = model(name, size=S * s0, offset=(S * OFFSET[0], S * OFFSET[1]))
    # the sky rotated by THETA, North through East: position angle psi -> psi + THETA
    sep, pa = np.hypot(*OFFSET), np.arctan2(*OFFSET) + np.deg2rad(THETA)
    rotated = model(name, offset=(sep * np.sin(pa), sep * np.cos(pa)))
    return {
        "zero_spacing": I.zero_spacing(base),
        "hermitian": I.hermitian(base, QU, QV),
        "shift": I.shift(base, shifted, QU, QV, *D),
        "similarity": I.similarity(base, scaled, QU, QV, S),
        "rotation": I.rotation(base, rotated, QU, QV, THETA),
    }


def check_identities(name, harness=I):
    res = residuals(name, harness)
    for key, value in res.items():
        record(f"residual_{key}", value)
        assert value < TOL_EXACT, f"{name}: {key} {value:.2e}"


# --- checks -----------------------------------------------------------------------------------------------------------


@pytest.mark.validates(NODE, roots=ROOTS, kind="reference")
@pytest.mark.parametrize("name", list(FORMS))
def test_identities_hold_for_the_closed_form(name):
    check_identities(name)


@pytest.mark.validates(NODE, roots=ROOTS, kind="reference")
@pytest.mark.parametrize("name", list(FORMS))
def test_quadrature_matches_the_closed_form(name):
    err, bound = I.quadrature_agreement(lambda n: cells(name, n), model(name), QU, QV, 64)
    record("quad_err", err)
    record("quad_bound", bound)
    assert err < TOL_QUAD and bound < TOL_QUAD
    qu, qv = QU.reshape(5, 8), QV.reshape(5, 8)  # any shape of q is kept
    got = I.quadrature_vis(*cells(name, 64), qu, qv)
    assert got.shape == (5, 8)
    assert np.max(np.abs(got - model(name)(qu, qv))) < TOL_QUAD


@pytest.mark.validates(NODE, roots=ROOTS, kind="reference")
def test_the_helpers_are_their_definitions():
    for pa in (0.0, 90.0, 217.0):
        east, north = I.unit_vector(pa)
        assert abs(east - np.sin(np.deg2rad(pa))) < TOL_EXACT and abs(north - np.cos(np.deg2rad(pa))) < TOL_EXACT
        x, y = I.rotate_offsets(*OFFSET, pa)
        turned = np.arctan2(x, y) - np.arctan2(*OFFSET) - np.deg2rad(pa)
        assert abs(np.angle(np.exp(1j * turned))) < TOL_EXACT and abs(np.hypot(x, y) - np.hypot(*OFFSET)) < TOL_EXACT
    for pa in (37.0, 217.0):  # East goes to position angle 90 + pa, North to pa: a rotation, not a reflection
        for start, offset in ((90.0, (1.0, 0.0)), (0.0, (0.0, 1.0))):
            want = np.sin(np.deg2rad(start + pa)), np.cos(np.deg2rad(start + pa))
            assert np.max(np.abs(np.subtract(I.rotate_offsets(*offset, pa), want))) < TOL_EXACT
    r, w = I.gauss_legendre(1.5, 4.0, 4)  # exact up to degree 7, on an interval away from [0, 1]
    for k in range(8):
        exact = (4.0 ** (k + 1) - 1.5 ** (k + 1)) / (k + 1)
        assert abs(np.sum(w * r**k) / exact - 1) < TOL_EXACT, k
    a, wa = I.periodic_nodes(12)
    assert abs(wa.sum() - 2 * np.pi) < TOL_EXACT and abs(np.sum(wa * np.cos(a - 0.4) ** 2) - np.pi) < TOL_EXACT


def rotation_residual(name, offset):
    sep, pa = np.hypot(*offset), np.arctan2(*offset) + np.deg2rad(THETA)
    rotated = model(name, offset=(sep * np.sin(pa), sep * np.cos(pa)))
    return I.rotation(model(name, offset=offset), rotated, QU, QV, THETA)


@pytest.mark.validates(NODE, roots=ROOTS, kind="reference")
@pytest.mark.parametrize("name", list(FORMS))
def test_rotation_holds_at_a_second_offset(name):
    assert rotation_residual(name, OTHER) < TOL_EXACT


# --- controls ---------------------------------------------------------------------------------------------------------


def _wrong_shift_sign(mp):
    real = I.shift_factor
    mp.setattr(I, "shift_factor", lambda qu, qv, dra, ddec, conv=I.DEFAULT: np.conj(real(qu, qv, dra, ddec, conv)))


def _scale_not_in_uv(mp):
    mp.setattr(I, "similarity", lambda base, scaled, qu, qv, s: float(np.max(np.abs(scaled(qu, qv) - base(qu, qv)))))


def _wrong_rotation_sense(mp):
    real = I.rotate_uv
    mp.setattr(I, "rotate_uv", lambda qu, qv, theta, conv=I.DEFAULT: real(qu, qv, -theta, conv))


BROKEN = {"shift": _wrong_shift_sign, "similarity": _scale_not_in_uv, "rotation": _wrong_rotation_sense}


@pytest.mark.validates(NODE, roots=ROOTS, kind="control")
@pytest.mark.parametrize("key", list(BROKEN))
@pytest.mark.parametrize("name", list(FORMS))
def test_a_broken_harness_fails_the_check(monkeypatch, key, name):
    """The point has no size, but its offset is scaled and rotated, so every broken copy shows on all three."""
    BROKEN[key](monkeypatch)
    value = residuals(name, I)[key]
    record("control_residual", value)
    assert value > WRONG
    with pytest.raises(AssertionError):
        check_identities(name)


@pytest.mark.validates(NODE, roots=ROOTS, kind="control")
@pytest.mark.parametrize("name", list(FORMS))
def test_a_wrong_model_fails_the_correct_harness(name):
    """The same three mistakes made in the model: a harness that returned zero for everything would be caught here."""
    fn, s0 = FORMS[name]
    base = model(name)
    wrong_sign = model(name, offset=(OFFSET[0] - D[0], OFFSET[1] - D[1]))  # the base moved by -d
    assert I.shift(base, wrong_sign, QU, QV, *D) > WRONG
    # the image scaled the wrong way, by 1/S; the point has no size, so only its offset moves
    wrong_scale = model(name, size=s0 / S, offset=(OFFSET[0] / S, OFFSET[1] / S))
    assert I.similarity(base, wrong_scale, QU, QV, S) > WRONG
    wrong_way = model(name, offset=I.rotate_offsets(*OFFSET, -THETA))
    assert I.rotation(base, wrong_way, QU, QV, THETA) > WRONG
    assert I.hermitian(lambda u, v: 1j * base(u, v), QU, QV) > WRONG  # an imaginary brightness
    assert I.zero_spacing(lambda u, v: 2.0 * base(u, v)) > WRONG  # a flux that is not normalized
    assert I.zero_spacing(lambda u, v: 1j * base(u, v)) > WRONG  # a zero spacing with the right modulus and the wrong phase
    err, _ = I.quadrature_agreement(lambda n: cells(name, n), base, QU, QV, 64, sign=+1)
    assert err > WRONG


@pytest.mark.validates(NODE, roots=ROOTS, kind="control")
@pytest.mark.parametrize("name", ["disk", "gaussian"])
def test_a_coarse_rule_shows_in_its_bound(name):
    _, bound = I.quadrature_agreement(lambda n: cells(name, n), model(name), QU, QV, 2)
    record("coarse_bound", bound)
    assert bound > 1e3 * TOL_QUAD


@pytest.mark.validates(NODE, roots=ROOTS, kind="control")
@pytest.mark.parametrize("name", list(FORMS))
def test_a_reflection_for_a_rotation_fails_at_the_second_offset(monkeypatch, name):
    """The reflection across position angle psi + THETA / 2 sends OFFSET where the rotation does, so one offset cannot see it."""
    a = 2 * np.arctan2(*OFFSET) + np.deg2rad(THETA)

    def reflect(qu, qv, theta, conv=I.DEFAULT):
        return -np.cos(a) * qu + np.sin(a) * qv, np.sin(a) * qu + np.cos(a) * qv

    monkeypatch.setattr(I, "rotate_uv", reflect)
    assert rotation_residual(name, OFFSET) < TOL_EXACT  # the premise
    assert rotation_residual(name, OTHER) > WRONG
