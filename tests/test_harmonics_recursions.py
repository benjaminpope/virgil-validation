"""Ten ``virgil.harmonics`` nodes against a blind reference (design/trust_specs/tc4_harmonics.md).

The expected values come from ``_harmonics_reference.py``, written from the TC4 reference spec alone: direct routes (the defining
order update, dense solves, quadrature, ``numpy.roots``, ``scipy.special.ive``). Each node has one check, which takes the function
under test as an argument, so that the controls can put a wrong version in its place and require the same check to fail.

Every check returns the largest error divided by its tolerance. Round trips through virgil come after the comparison with the
reference, as extra evidence only.
"""

import ast
import pathlib
import warnings

import jax
import numpy as np
import pytest

import _harmonics_reference as reference
from evidence.plugin import record
from virgil import harmonics

pytestmark = pytest.mark.x64

ROOT = ["mathematics"]
DEGREES = (1, 2, 5, 20)
BATCHES = ((), (2, 3))  # trailing batch shape
N_FFT = 512  # von Mises: the documented aliasing error I_{512-m}/I_0 is negligible for m <= 100 and kappa <= 200
KAPPAS = np.array([0.0, 1e-3, 0.5, 1.0, 5.0, 20.0, 50.0, 200.0])
THETAS = np.array([0.3, -2.5, 0.0, 0.7, 8.0, -0.4, 3.0, 1.1])


# ------------------------------------------------------------------ helpers


def close(got, want, tol):
    """Assert ``|got - want| <= tol`` elementwise; return the largest error over its tolerance."""
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape, f"shape {got.shape}, not {want.shape}"
    error, tol = np.abs(got - want), np.broadcast_to(tol, want.shape)
    assert np.all(error <= tol), f"largest error {np.max(error):.3g}, tolerance there {tol.flat[np.argmax(error)]:.3g}"
    return float(np.max(error / np.where(tol > 0, tol, 1.0), initial=0.0))


def random_complex(rng, shape, largest):
    """Modulus uniform up to ``largest``, phase uniform."""
    return rng.uniform(0, largest, shape) * np.exp(2j * np.pi * rng.uniform(size=shape))


def columns(function, *arrays):
    """The reference's 1-D ``function`` applied down the first axis, for any trailing batch shape."""
    batch = arrays[0].shape[1:]
    if not batch:
        return function(*arrays)
    out = [function(*(a[(slice(None), *i)] for a in arrays)) for i in np.ndindex(batch)]
    return np.stack(out, axis=-1).reshape(out[0].shape + batch)


def near_circle(k, angle=1.9):
    """A minimum-phase polynomial of degree ``len(k)`` with one root at |z| = 1.01: the reference's polynomial of the first
    ``len(k) - 1`` coefficients times (1 - z/z_0)."""
    return np.convolve(reference.h_from_k(k[:-1]), [1.0, -np.exp(-1j * angle) / 1.01])


# ------------------------------------------------------------- reference


@pytest.mark.validates(
    "virgil.harmonics.reflection_coefficients",
    "virgil.harmonics.latents_from_reflection",
    "virgil.harmonics.step_up",
    "virgil.harmonics.step_down",
    "virgil.harmonics.image_harmonics_from_h",
    "virgil.harmonics.linear_from_image",
    "virgil.harmonics.image_from_linear",
    "virgil.harmonics.von_mises_image_harmonics",
    "virgil.harmonics.auto_von_mises_degree",
    "virgil.harmonics.spectral_factor",
    roots=ROOT,
    kind="reference",
)
def test_the_reference_matches_closed_forms_and_imports_only_numpy_and_scipy():
    """The reference against closed forms and plain quadrature, at fixed inputs (no random draws), and its imports: it
    stands outside ``src/crosscheck``, which is all that ``test_independence.py`` looks at."""
    imported = set()
    for node in ast.walk(ast.parse(pathlib.Path(reference.__file__).read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or ".").split(".")[0])
    assert imported == {"numpy", "scipy"}
    k1, k2 = 0.3 + 0.4j, -0.2 + 0.5j
    k, h = np.array([k1, k2]), np.array([1.0, k1 + k2 * np.conj(k1), k2])
    close(reference.h_from_k(k), h, 1e-15)
    close(reference.k_from_h(h), k, 1e-14)
    close(reference.k_from_h_toeplitz(h), k, 1e-14)
    close(reference.k_from_w(np.array([3 + 4j])), np.array([(0.6 + 0.8j) * np.tanh(5.0)]), 1e-15)
    close(reference.w_from_k(np.array([(0.6 + 0.8j) * np.tanh(5.0)])), np.array([3 + 4j]), 1e-11)
    b = 0.5 - 0.3j
    close(reference.I_from_h(np.array([1.0, b])), np.array([1.0, b / (1 + abs(b) ** 2)]), 1e-15)
    image = np.array([1.0, 0.1 + 0.2j])
    c, s = reference.cs_from_I(image)
    close(c, np.array([0.2]), 1e-15)
    close(s, np.array([-0.4]), 1e-15)
    close(reference.I_from_cs(c, s), image, 1e-15)
    theta = 2 * np.pi * np.arange(256) / 256  # von Mises: the mean of f(theta) exp(-i m theta) over a fine grid
    f = np.exp(3.0 * np.cos(theta - 1.1))
    quadrature = np.array([np.mean(f * np.exp(-1j * m * theta)) for m in range(40)]) / f.mean()
    close(reference.von_mises_I(3.0, 1.1, 39), quadrature, 1e-14)
    assert reference.truncation_degree(3.0, 1e-6) == np.max(np.nonzero(np.abs(quadrature) >= 1e-6)[0])
    close(reference.h_from_I(reference.I_from_h(h)), h, 1e-13)
    close(reference.h_from_I(np.append(reference.I_from_h(h), [0, 0])), np.append(h, [0, 0]), 1e-13)


# ----------------------------------------------- reflection coefficients


def check_reflection_coefficients(function, degree, batch):
    rng = np.random.default_rng(100 + degree)
    small = np.array([0, 1e-12, 1e-8, 1e-4, 0.0099, 0.0101, 0.1, 5.0]) * np.exp(2j * np.pi * rng.uniform(size=8))
    worst = 0.0
    for w in (random_complex(rng, (degree, *batch), 5.0), small):
        want = reference.k_from_w(w)
        worst = max(worst, close(function(w.real, w.imag), want, 1e-12 * np.abs(want)))
    # k = w (1 - |w|^2 / 3 + ...), so at w = 0: dk/d(re w) = 1 and dk/d(im w) = i.
    slope = jax.jacfwd(lambda p: function(p[0], p[1]))(np.zeros(2))
    worst = max(worst, close(slope, np.array([1.0, 1.0j]), 1e-15))

    def parts(p):
        k = function(p[0], p[1])
        return jax.numpy.stack([jax.numpy.real(k), jax.numpy.imag(k)])

    # reverse mode too: an unsafe square root gives a NaN there, and not in forward mode
    return max(worst, close(jax.jacrev(parts)(np.zeros(2)), np.eye(2), 1e-15))


@pytest.mark.validates("virgil.harmonics.reflection_coefficients", roots=ROOT)
@pytest.mark.parametrize("batch", BATCHES, ids=["single", "batch"])
@pytest.mark.parametrize("degree", DEGREES)
def test_reflection_coefficients(degree, batch):
    record("error_over_tolerance", check_reflection_coefficients(harmonics.reflection_coefficients, degree, batch))


def check_latents_from_reflection(function, degree, batch):
    rng = np.random.default_rng(200 + degree)
    w = random_complex(rng, (degree, *batch), 3.0)
    k = np.abs(np.tanh(np.abs(w))) * np.exp(1j * np.angle(w))
    small = np.array([0, 1e-13, 1e-11, 1e-6, np.tanh(3.0)]) * np.exp(2j * np.pi * rng.uniform(size=5))
    middle = np.array([1e-4, 0.0099, 0.0101, 0.1]) * np.exp(1j * np.array([0.3, 2.0, -1.1, -2.6]))  # fixed
    worst = 0.0
    for x in (k, small, middle):
        want = reference.w_from_k(x)
        worst = max(worst, close(function(x), want, 1e-12 * np.abs(want)))
    there_and_back = function(harmonics.reflection_coefficients(w.real, w.imag))
    return max(worst, close(there_and_back, w, 1e-11 * np.abs(w)))


@pytest.mark.validates("virgil.harmonics.latents_from_reflection", roots=ROOT)
@pytest.mark.parametrize("batch", BATCHES, ids=["single", "batch"])
@pytest.mark.parametrize("degree", DEGREES)
def test_latents_from_reflection(degree, batch):
    record("error_over_tolerance", check_latents_from_reflection(harmonics.latents_from_reflection, degree, batch))


# ------------------------------------------------------- step up and down


def check_step_up(function, degree, batch):
    k = random_complex(np.random.default_rng(300 + degree), (degree, *batch), 0.9)
    want = columns(reference.h_from_k, k)
    return close(function(k), want, 1e-12 * np.sum(np.abs(want), axis=0, keepdims=True))


@pytest.mark.validates("virgil.harmonics.step_up", roots=ROOT)
@pytest.mark.parametrize("batch", BATCHES, ids=["single", "batch"])
@pytest.mark.parametrize("degree", DEGREES)
def test_step_up(degree, batch):
    record("error_over_tolerance", check_step_up(harmonics.step_up, degree, batch))


def step_down_tolerance(k):
    """The backward recursion divides by 1 - |k_j|^2 at every order, so this is how much a rounding error can grow."""
    return max(1e-12, 1e-15 * np.prod((1 + np.abs(k)) / (1 - np.abs(k))))


def step_down_cases(degree):
    """(h, the k that made it or None): random |k| <= 0.6, the same with h_0 != 1, and a root at |z| = 1.01."""
    k = random_complex(np.random.default_rng(400 + degree), (degree,), 0.6)
    h = reference.h_from_k(k)
    return [(h, k), ((1.7 - 0.4j) * h, k), (near_circle(k), None)]


def check_step_down(function, degree):
    worst = 0.0
    for h, made_from in step_down_cases(degree):
        unit = h / h[0]
        want = reference.k_from_h(unit)
        tol = step_down_tolerance(want)
        k, clipped = function(h)
        assert not clipped, "clipped a minimum-phase polynomial"
        # The reference's second route needs every root more than about 1e-5 outside the circle (its docstring); random
        # |k| <= 0.6 at degree 20 comes closer in a few draws in a thousand. np.roots(h) gives the reciprocal roots.
        in_domain = np.max(np.abs(np.roots(unit))) < 1 - 2e-5
        second = reference.k_from_h_toeplitz(unit) if in_domain else None
        for expected in (want, second, made_from):
            if expected is not None:
                worst = max(worst, close(k, expected, tol))
    return worst


def check_step_down_clips(function):
    """A top coefficient on or outside the unit circle is pulled to modulus 1 - clip with its phase, and flagged."""
    rng = np.random.default_rng(450)
    worst = 0.0
    for degree, modulus, clip in [(1, 1.5, 1e-6), (1, 1.0, 1e-6), (5, 1.3, 1e-6), (5, 1.0, 1e-6), (3, 0.95, 0.1)]:
        k = random_complex(rng, (degree,), 0.6)
        k[-1] = modulus * np.exp(0.7j)
        got, clipped = function(reference.h_from_k(k), clip=clip)
        assert clipped, f"|k_{degree}| = {modulus} was not flagged"
        worst = max(worst, close(got[-1], (1 - clip) * np.exp(0.7j), 1e-12))
    return worst


def check_step_down_clips_at_any_order(function):
    """|k_1| > 1 under smaller higher orders: only k_1 is pulled in, and every other k_j comes back. Fixed inputs."""
    worst = 0.0
    for degree in (2, 5, 20):
        k = 0.3 * np.exp(1.7j * np.arange(1, degree + 1))
        k[0] = 1.3 * np.exp(0.7j)
        got, clipped = function(reference.h_from_k(k))
        assert clipped, "|k_1| = 1.3 was not flagged"
        want = np.append((1 - 1e-6) * np.exp(0.7j), k[1:])
        grow = np.prod((1 + np.abs(k)) / np.abs(1 - np.abs(k)))  # |1 - |k_j||: k_1 is outside the circle
        worst = max(worst, close(got, want, max(1e-12, 1e-15 * grow)))
    return worst


def check_step_down_default_clip(function):
    """Without ``clip``: |k| = 1 - 1e-5 is kept, and 1 - 1e-7 is pulled to 1 - 1e-6."""
    phase = np.exp(0.7j)
    got, clipped = function(np.array([1.0, (1 - 1e-5) * phase]))
    assert not clipped, "clipped |k| = 1 - 1e-5"
    worst = close(got, np.array([(1 - 1e-5) * phase]), 1e-12)
    got, clipped = function(np.array([1.0, (1 - 1e-7) * phase]))
    assert clipped, "|k| = 1 - 1e-7 was not flagged"
    return max(worst, close(got, np.array([(1 - 1e-6) * phase]), 1e-12))


@pytest.mark.validates("virgil.harmonics.step_down", roots=ROOT)
@pytest.mark.parametrize("check", [check_step_down_clips_at_any_order, check_step_down_default_clip], ids=["low order", "default"])
def test_step_down_clips_at_any_order_and_by_default(check):
    record("error_over_tolerance", check(harmonics.step_down))


@pytest.mark.validates("virgil.harmonics.step_down", roots=ROOT)
@pytest.mark.parametrize("degree", DEGREES)
def test_step_down(degree):
    record("error_over_tolerance", check_step_down(harmonics.step_down, degree))
    k = random_complex(np.random.default_rng(460 + degree), (degree,), 0.6)
    close(harmonics.step_down(harmonics.step_up(k))[0], k, step_down_tolerance(k))


@pytest.mark.validates("virgil.harmonics.step_down", roots=ROOT)
def test_step_down_clips_and_says_so():
    record("error_over_tolerance", check_step_down_clips(harmonics.step_down))


# ------------------------------------------------------- image harmonics


def check_image_harmonics_from_h(function, degree, batch):
    rng = np.random.default_rng(500 + degree)
    k = random_complex(rng, (degree,), 0.6)
    worst = 0.0
    for h in (random_complex(rng, (degree + 1, *batch), 2.0), reference.h_from_k(k), near_circle(k)):
        worst = max(worst, close(function(h), columns(reference.I_from_h, h), 1e-12))
    return worst


@pytest.mark.validates("virgil.harmonics.image_harmonics_from_h", roots=ROOT)
@pytest.mark.parametrize("batch", BATCHES, ids=["single", "batch"])
@pytest.mark.parametrize("degree", DEGREES)
def test_image_harmonics_from_h(degree, batch):
    record("error_over_tolerance", check_image_harmonics_from_h(harmonics.image_harmonics_from_h, degree, batch))


def random_image(rng, degree, batch):
    image = random_complex(rng, (degree + 1, *batch), 1.0)
    image[0] = 1.0
    return image


def check_linear_from_image(function, degree, batch):
    image = random_image(np.random.default_rng(600 + degree), degree, batch)
    want_c = columns(lambda x: reference.cs_from_I(x)[0], image)
    want_s = columns(lambda x: reference.cs_from_I(x)[1], image)
    c, s = function(image)
    tol = 1e-14 * max(np.abs(want_c).max(), np.abs(want_s).max())
    return max(close(c, want_c, tol), close(s, want_s, tol))


@pytest.mark.validates("virgil.harmonics.linear_from_image", roots=ROOT)
@pytest.mark.parametrize("batch", BATCHES, ids=["single", "batch"])
@pytest.mark.parametrize("degree", DEGREES)
def test_linear_from_image(degree, batch):
    record("error_over_tolerance", check_linear_from_image(harmonics.linear_from_image, degree, batch))


def check_image_from_linear(function, degree, batch):
    rng = np.random.default_rng(700 + degree)
    c, s = rng.uniform(-2, 2, (degree, *batch)), rng.uniform(-2, 2, (degree, *batch))
    want = columns(reference.I_from_cs, c, s)
    image = function(c, s)
    worst = close(image, want, 1e-14 * np.abs(want).max())
    for got, expected in zip(harmonics.linear_from_image(image), (c, s)):
        worst = max(worst, close(got, expected, 1e-14 * np.abs(expected).max()))
    return worst


@pytest.mark.validates("virgil.harmonics.image_from_linear", roots=ROOT)
@pytest.mark.parametrize("batch", BATCHES, ids=["single", "batch"])
@pytest.mark.parametrize("degree", DEGREES)
def test_image_from_linear(degree, batch):
    record("error_over_tolerance", check_image_from_linear(harmonics.image_from_linear, degree, batch))


# -------------------------------------------------------------- von Mises


def dropped_power(kappa, degree):
    """The documented sum_{m > M} |I_m|^2 / sum_{m != 0} |I_m|^2, from the Bessel ratios."""
    power = np.abs(reference.von_mises_I(kappa, 0.0, 600)[1:]) ** 2
    return np.sum(power[degree:]) / np.sum(power)


def check_von_mises(function, degree):
    worst = 0.0
    # all kappa at once, one kappa and theta0, and a two-dimensional batch with one theta0 broadcast against it
    for kappa, theta0 in [(KAPPAS, THETAS), (np.float64(5.0), np.float64(-7.0)), (KAPPAS.reshape(2, 4), np.float64(2.0))]:
        image, dropped = function(kappa, theta0, degree, N_FFT)
        angle = np.broadcast_to(theta0, np.shape(kappa))
        want = np.stack([reference.von_mises_I(k, t, degree) for k, t in zip(np.ravel(kappa), np.ravel(angle))], axis=-1)
        worst = max(worst, close(image, want.reshape((degree + 1, *np.shape(kappa))), 1e-12))
        assert np.shape(dropped) == np.shape(kappa)
        assert np.all(np.isfinite(dropped)), "the dropped power is not finite"
        some = np.ravel(kappa) > 0  # at kappa = 0 the documented ratio is 0/0
        want_dropped = np.array([dropped_power(k, degree) for k in np.ravel(kappa)[some]])
        worst = max(worst, close(np.ravel(dropped)[some], want_dropped, 1e-12))
    return worst


@pytest.mark.validates("virgil.harmonics.von_mises_image_harmonics", roots=ROOT)
@pytest.mark.parametrize("degree", [*DEGREES, 100])
def test_von_mises_image_harmonics(degree):
    record("error_over_tolerance", check_von_mises(harmonics.von_mises_image_harmonics, degree))


@pytest.mark.validates("virgil.harmonics.von_mises_image_harmonics", roots=ROOT)
@pytest.mark.parametrize("kappa, n_fft", [(2000.0, 512), (1e4, 2056)])
def test_von_mises_image_harmonics_at_large_kappa(kappa, n_fft):
    """Large concentrations, where the exponent must be kept below 1 and ``n_fft`` must be the one asked for."""
    image, _ = harmonics.von_mises_image_harmonics(np.float64(kappa), np.float64(0.3), 100, n_fft)
    record("error_over_tolerance", close(image, reference.von_mises_I(kappa, 0.3, 100), 1e-12))


def expected_degree(kappa, tol):
    """The reference's degree, at least 1 (the signature's default ``minimum``); no |I_m| may sit so close to ``tol`` that
    rounding decides."""
    size = np.abs(reference.von_mises_I(kappa, 0.0, 600))
    assert np.min(np.abs(size / tol - 1.0)) > 1e-6, (kappa, tol)
    return max(reference.truncation_degree(kappa, tol), 1)


def check_auto_degree(function):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing here is truncated
        for kappa in KAPPAS:
            want = expected_degree(kappa, 1e-6)
            assert function(float(kappa)) == want, f"wrong degree at kappa={kappa}, not {want}"  # the default tol and cap
            assert function(float(kappa), cap=None) == want, f"wrong degree at kappa={kappa}, cap=None"
            assert function(float(kappa), cap=want) == want, f"wrong degree at kappa={kappa}, cap={want}"
            for tol in (1e-3, 1e-9):
                assert function(float(kappa), tol=tol) == expected_degree(kappa, tol), f"wrong degree at kappa={kappa}, tol={tol}"
        several = np.array([[0.5, 50.0], [5.0, 1.0]])
        assert function(several) == expected_degree(50.0, 1e-6), "wrong degree for several kappa"  # the largest
        assert reference.truncation_degree(0.5, 1e-6) < 7
        assert function(0.5, minimum=7) == 7, "wrong degree with minimum=7"
        assert function(5.0, minimum=2) == expected_degree(5.0, 1e-6), "wrong degree with minimum=2"
        large = reference.truncation_degree(3e5, 1e-6)  # about 2900: needs a finer grid than the small kappa do
        size = np.abs(reference.von_mises_I(3e5, 0.0, large + 1))[-2:]
        assert np.min(np.abs(size / 1e-6 - 1.0)) > 1e-6, "rounding would decide the degree at kappa = 3e5"
        assert function(3e5, cap=None) == large, f"wrong degree at kappa=3e5, not {large}"
    return 0.0


@pytest.mark.validates("virgil.harmonics.auto_von_mises_degree", roots=ROOT)
def test_auto_von_mises_degree():
    check_auto_degree(harmonics.auto_von_mises_degree)


@pytest.mark.validates("virgil.harmonics.auto_von_mises_degree", roots=ROOT)
@pytest.mark.parametrize("kappa, cap, given", [(200.0, 10, {"cap": 10}), (1e4, 256, {})], ids=["cap=10", "default cap"])
def test_auto_von_mises_degree_warns_at_the_cap(kappa, cap, given):
    assert reference.truncation_degree(kappa, 1e-6) > cap
    with pytest.warns(UserWarning):
        assert harmonics.auto_von_mises_degree(kappa, **given) == cap


# ---------------------------------------------------- spectral factor


def spectral_cases(degree):
    """(image, h): from random |k| <= 0.6 and from a root at |z| = 1.01, each also with I_0 != 1 and with three more orders
    than the true degree."""
    k = random_complex(np.random.default_rng(800 + degree), (degree,), 0.6)
    cases = []
    for h in (reference.h_from_k(k), near_circle(k)):
        image = reference.I_from_h(h)
        cases += [(image, h), (3.7 * image, h), (np.append(image, np.zeros(3)), np.append(h, np.zeros(3)))]
    return cases


def check_spectral_factor(function, degree):
    worst = 0.0
    for image, h in spectral_cases(degree):
        got = function(image)
        tol = 1e-8 * np.abs(h).max()
        worst = max(worst, close(got, reference.h_from_I(image), tol), close(got, h, tol))
        worst = max(worst, close(harmonics.image_harmonics_from_h(got), image / image[0], 1e-8))
    return worst


@pytest.mark.validates("virgil.harmonics.spectral_factor", roots=ROOT)
@pytest.mark.parametrize("degree", DEGREES)
def test_spectral_factor(degree):
    record("error_over_tolerance", check_spectral_factor(harmonics.spectral_factor, degree))


# the profile is 1.06 - 0.06 F(theta - 0.4), F the Fejer kernel of order 20 (peak 21): a narrow dip with minimum -0.2
NARROW_DIP = [1.0, *(-0.06 * (1 - np.arange(1, 21) / 21) * np.exp(-0.4j * np.arange(1, 21)))]


@pytest.mark.validates("virgil.harmonics.spectral_factor", roots=ROOT)
def test_spectral_factor_accepts_a_dip_within_negative_tol():
    """A minimum of -5e-7 is within the default ``negative_tol`` of 1e-6. virgil warns that the roots are nearly degenerate,
    as it documents for a profile that touches zero."""
    h = harmonics.spectral_factor(np.array([1.0, 0.5 * (1 + 5e-7)]))
    assert h.shape == (2,) and np.all(np.isfinite(h))


@pytest.mark.validates("virgil.harmonics.spectral_factor", roots=ROOT)
def test_spectral_factor_keeps_small_top_harmonics():
    """The von Mises profile is |exp(a e^(i theta))|^2 with a = kappa e^(-i theta0) / 2, so h_j = a^j / j!; I_10 is about
    3e-10 and must not be trimmed. Cutting the image at order 10 moves h by about 1e-11."""
    got = harmonics.spectral_factor(reference.von_mises_I(1.0, 0.7, 10))
    want = np.cumprod(np.append(1.0, 0.5 * np.exp(-0.7j) / np.arange(1, 11)))
    record("error_over_tolerance", close(got, want, 1e-8))


@pytest.mark.validates("virgil.harmonics.spectral_factor", roots=ROOT)
@pytest.mark.parametrize(
    "image",
    [[1.0, 0.6 * np.exp(0.4j)], [1.0, 0.5005], [0.0, 0.1], [-1.0, 0.1], [1.0, 0.5 * (1 + 2e-6)], NARROW_DIP],
    ids=["min -0.2", "min -0.001", "I_0 = 0", "I_0 < 0", "min -2e-6", "narrow dip"],
)
def test_spectral_factor_refuses(image):
    with pytest.raises(ValueError):
        harmonics.spectral_factor(np.array(image, dtype=complex))


# ------------------------------------------------------------- controls


def step_up_without_conjugate(k):
    h = np.ones((1, *k.shape[1:]), dtype=complex)
    for kj in k:
        prev = np.concatenate([h, np.zeros_like(h[:1])])
        h = prev + kj * prev[::-1]
    return h


def step_down_without_conjugate(h):
    current = h / h[0]
    k = np.zeros(len(h) - 1, dtype=complex)
    for j in range(len(h) - 1, 0, -1):
        k[j - 1] = current[j]
        lower = (current[:j] - current[j] * current[j:0:-1]) / (1 - np.abs(current[j]) ** 2)
        current = lower / lower[0]
    return k, False


def harmonics_without_conjugate(h):
    norm = np.sum(np.abs(h) ** 2, axis=0)
    return np.stack([np.sum(h[m:] * h[: len(h) - m], axis=0) / norm if m else np.ones_like(norm) for m in range(len(h))])


def one_order_down(image):
    """I_m returned in the place of I_{m-1}; the top order is left empty and I_0 is kept."""
    image = np.asarray(image)
    return np.concatenate([image[:1], image[2:], np.zeros_like(image[:1])])


def one_order_up(image):
    """I_{m-1} returned in the place of I_m, for m >= 2; order 1 is left empty."""
    image = np.asarray(image)
    return np.concatenate([image[:1], np.zeros_like(image[:1]), image[1:-1]])


def roots_inside(image):
    """The factor built from the M roots inside the unit circle: the same |h|^2 up to scale, but maximum phase."""
    image = np.asarray(image, dtype=complex)
    image = image / image[0]
    top = len(image) - 1
    roots = np.roots(np.concatenate([np.conj(image[:0:-1]), image])[::-1])
    h = np.ones(1, dtype=complex)
    for root in roots[np.argsort(np.abs(roots))[:top]]:
        h = np.convolve(h, [1.0, -1.0 / root])
    return h


def conjugated_coefficients(re, im):
    return harmonics.reflection_coefficients(re, -im)


def tanh_of_parts(re, im):
    return jax.lax.complex(jax.numpy.tanh(re), jax.numpy.tanh(im))


def conjugated_latents(k):
    return np.conj(harmonics.latents_from_reflection(k))


def artanh_of_parts(k):
    return np.arctanh(np.real(k)) + 1j * np.arctanh(np.imag(k))


def linear(c_factor, s_factor):
    def wrong(image):
        c, s = harmonics.linear_from_image(image)
        return c_factor * np.asarray(c), s_factor * np.asarray(s)

    return wrong


def von_mises_one_order_down(kappa, theta0, degree, n_fft):
    image, dropped = harmonics.von_mises_image_harmonics(kappa, theta0, degree + 1, n_fft)
    image = np.asarray(image)
    return np.concatenate([image[:1], image[2:]]), dropped


REFLECTION = pytest.mark.validates("virgil.harmonics.reflection_coefficients", roots=ROOT, kind="control")
LATENTS = pytest.mark.validates("virgil.harmonics.latents_from_reflection", roots=ROOT, kind="control")
STEP_UP = pytest.mark.validates("virgil.harmonics.step_up", roots=ROOT, kind="control")
STEP_DOWN = pytest.mark.validates("virgil.harmonics.step_down", roots=ROOT, kind="control")
IMAGE = pytest.mark.validates("virgil.harmonics.image_harmonics_from_h", roots=ROOT, kind="control")
LINEAR = pytest.mark.validates("virgil.harmonics.linear_from_image", roots=ROOT, kind="control")
FROM_LINEAR = pytest.mark.validates("virgil.harmonics.image_from_linear", roots=ROOT, kind="control")
SPECTRAL = pytest.mark.validates("virgil.harmonics.spectral_factor", roots=ROOT, kind="control")
VON_MISES = pytest.mark.validates("virgil.harmonics.von_mises_image_harmonics", roots=ROOT, kind="control")
AUTO_DEGREE = pytest.mark.validates("virgil.harmonics.auto_von_mises_degree", roots=ROOT, kind="control")


def wrong(name, mark, check):
    return pytest.param(check, id=name, marks=mark)


# these draw their inputs from a seeded generator
WRONG_ON_RANDOM_INPUTS = [
    wrong(
        "reflection_coefficients: conj(k)",
        REFLECTION,
        lambda: check_reflection_coefficients(conjugated_coefficients, 5, ()),
    ),
    wrong(
        "reflection_coefficients: tanh of the parts",
        REFLECTION,
        lambda: check_reflection_coefficients(tanh_of_parts, 5, ()),
    ),
    wrong("latents_from_reflection: conj(k)", LATENTS, lambda: check_latents_from_reflection(conjugated_latents, 5, ())),
    wrong(
        "latents_from_reflection: artanh of the parts",
        LATENTS,
        lambda: check_latents_from_reflection(artanh_of_parts, 5, ()),
    ),
    wrong("step_up: missing conjugate", STEP_UP, lambda: check_step_up(step_up_without_conjugate, 5, ())),
    wrong("step_down: missing conjugate", STEP_DOWN, lambda: check_step_down(step_down_without_conjugate, 5)),
    wrong(
        "image_harmonics_from_h: missing conjugate",
        IMAGE,
        lambda: check_image_harmonics_from_h(harmonics_without_conjugate, 5, ()),
    ),
    wrong(
        "image_harmonics_from_h: off by one order",
        IMAGE,
        lambda: check_image_harmonics_from_h(lambda h: one_order_down(harmonics.image_harmonics_from_h(h)), 5, ()),
    ),
    wrong("linear_from_image: sine sign", LINEAR, lambda: check_linear_from_image(linear(1, -1), 5, ())),
    wrong("linear_from_image: missing factor 2", LINEAR, lambda: check_linear_from_image(linear(0.5, 0.5), 5, ())),
    wrong(
        "linear_from_image: off by one order",
        LINEAR,
        # keeps I_0 and drops I_M, instead of the reverse
        lambda: check_linear_from_image(lambda i: harmonics.linear_from_image(np.concatenate([i[:1], i[:-1]])), 5, ()),
    ),
    wrong(
        "image_from_linear: sine sign",
        FROM_LINEAR,
        lambda: check_image_from_linear(lambda c, s: harmonics.image_from_linear(c, -s), 5, ()),
    ),
    wrong(
        "image_from_linear: missing factor 2",
        FROM_LINEAR,
        lambda: check_image_from_linear(lambda c, s: harmonics.image_from_linear(2 * c, 2 * s), 5, ()),
    ),
    wrong(
        "image_from_linear: off by one order",
        FROM_LINEAR,
        lambda: check_image_from_linear(lambda c, s: one_order_up(harmonics.image_from_linear(c, s)), 5, ()),
    ),
    wrong("spectral_factor: roots inside the circle", SPECTRAL, lambda: check_spectral_factor(roots_inside, 5)),
]

# these have fixed inputs
WRONG_ON_FIXED_INPUTS = [
    wrong(
        "von_mises: exp(+i m theta0)",
        VON_MISES,
        lambda: check_von_mises(lambda k, t, m, n: harmonics.von_mises_image_harmonics(k, -t, m, n), 5),
    ),
    wrong("von_mises: off by one order", VON_MISES, lambda: check_von_mises(von_mises_one_order_down, 5)),
    wrong(
        "auto degree: one order low",
        AUTO_DEGREE,
        lambda: check_auto_degree(lambda k, **given: harmonics.auto_von_mises_degree(k, **given) - 1),
    ),
    wrong(
        "auto degree: one order high",
        AUTO_DEGREE,
        lambda: check_auto_degree(lambda k, **given: harmonics.auto_von_mises_degree(k, **given) + 1),
    ),
]


def rejected(check):
    """The node's own check, with the wrong version in the function's place, fails on the numbers: on the comparison of
    values ("largest error", from ``close``) or of degrees ("wrong degree"), not on a shape or a premise."""
    with pytest.raises(AssertionError, match="largest error|wrong degree"):
        check()


@pytest.mark.parametrize("check", WRONG_ON_RANDOM_INPUTS)
def test_a_wrong_version_is_rejected(check):
    rejected(check)


@pytest.mark.parametrize("check", WRONG_ON_FIXED_INPUTS)
def test_a_wrong_von_mises_version_is_rejected(check):
    rejected(check)
