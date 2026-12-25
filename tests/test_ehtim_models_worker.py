"""``external_bridge.ehtim_models_worker`` against textbook transforms (``design/trust_specs/tc12_ehtim_models.md``).

Expected values are written here with mpmath; neither eht-imaging's nor virgil's code is used for them.
"""

from __future__ import annotations

import mpmath as mp
import numpy as np
import pytest

from evidence.plugin import record
from external_bridge import _subprocess as ext_sp

NODE = "external_bridge.ehtim_models_worker"
MAS = np.pi / (180.0 * 3600.0 * 1000.0)
EPS = np.finfo(float).eps
F0 = 2.7
X0, Y0 = 1.3 * MAS, -2.9 * MAS
SHAPES = {
    "disk": {"d": 9.0 * MAS},
    "ring": {"d": 7.0 * MAS},
    "thick_ring": {"d": 8.0 * MAS, "alpha": 1.7 * MAS},
    "circ_gauss": {"FWHM": 2.5 * MAS},
}


def _uv():
    rng = np.random.default_rng(1224)
    uv = rng.uniform(-1.7e8, 1.7e8, (32, 2))
    special = [(0.0, 0.0), (9.0e7, 0.0), (-4.0e7, 0.0), (0.0, 6.0e7), (0.0, -1.1e8)]
    uv = np.vstack([uv, special])
    rng.shuffle(uv)
    return uv[:, 0], uv[:, 1]


U, V = _uv()


@pytest.fixture(scope="module")
def vis():
    """``vis(shape, offset)``: the worker's visibilities, one subprocess per (shape, offset)."""
    cache = {}

    def get(shape, offset):
        if (shape, offset) not in cache:
            if not ext_sp.available("ehtim"):
                raise RuntimeError("eht-imaging is not installed: bash scripts/setup_external.sh ehtim")
            kwargs = {"F0": F0, **SHAPES[shape]}
            if offset:
                kwargs.update(x0=X0, y0=Y0)
            task = {"shape": shape, "kwargs": kwargs, "u": U.tolist(), "v": V.tolist()}
            out = ext_sp.run("ehtim", "ehtim_models_worker.py", task)
            cache[shape, offset] = np.array(out["re"]) + 1j * np.array(out["im"])
        return cache[shape, offset]

    return get


def textbook(shape, offset, *, size_factor=1.0, width_factor=1.0, sign=1, swap=False):
    """Textbook visibilities at (U, V); the keyword arguments make the wrong readings of the controls."""
    p = SHAPES[shape]
    x0, y0 = (X0, Y0) if offset else (0.0, 0.0)
    if swap:
        x0, y0 = y0, x0
    out = []
    with mp.workdps(30):
        for u, v in zip(U, V):
            u, v = mp.mpf(float(u)), mp.mpf(float(v))
            q = mp.sqrt(u * u + v * v)
            amp = mp.mpf(1)
            if "d" in p:
                a = mp.pi * mp.mpf(float(p["d"])) * mp.mpf(size_factor) * q
                if shape == "disk":
                    amp = 2 * mp.besselj(1, a) / a if a else mp.mpf(1)
                else:
                    amp = mp.besselj(0, a)
            width = p.get("alpha", p.get("FWHM"))
            if width is not None:
                z = mp.pi * mp.mpf(float(width)) * mp.mpf(width_factor) * q
                amp *= mp.exp(-z * z / (4 * mp.log(2)))
            phase = 2 * mp.pi * (u * mp.mpf(float(x0)) + v * mp.mpf(float(y0)))
            out.append(complex(mp.mpf(F0) * amp * mp.expj(sign * phase)))
    return np.array(out)


def tolerance(shape, offset):
    a = np.pi * SHAPES[shape].get("d", 0.0) * np.hypot(U, V)
    phi = np.abs(2 * np.pi * (U * X0 + V * Y0)) if offset else 0.0
    return F0 * EPS * (32 + 8 * (a + phi))


def assert_matches(got, shape, offset, name):
    assert got.shape == U.shape
    assert np.all(np.isfinite(got)), f"{shape}: non-finite at (u, v) = {[(U[i], V[i]) for i in np.flatnonzero(~np.isfinite(got))]}"
    err = np.abs(got - textbook(shape, offset))
    worst = int(np.argmax(err / tolerance(shape, offset)))
    record(name, float(np.max(err)))
    assert np.all(err <= tolerance(shape, offset)), f"{shape}: {err[worst]:.3g} at (u, v) = ({U[worst]!r}, {V[worst]!r})"


@pytest.mark.external
@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="max_abs_err")
@pytest.mark.parametrize("shape", SHAPES)
def test_amplitude_matches_textbook(vis, shape):
    assert_matches(vis(shape, False), shape, False, "max_abs_err")


@pytest.mark.external
@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="max_abs_err")
@pytest.mark.parametrize("shape", SHAPES)
def test_offset_phase_matches_textbook(vis, shape):
    assert_matches(vis(shape, True), shape, True, "max_abs_err")


@pytest.mark.external
@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference", headline="max_zero_spacing_err")
@pytest.mark.parametrize("shape", SHAPES)
def test_zero_spacing_order_and_length(vis, shape):
    got = vis(shape, True)
    assert len(got) == len(U)
    zero = np.flatnonzero((U == 0) & (V == 0))
    assert len(zero) == 1
    assert np.isfinite(got[zero[0]])
    assert record("max_zero_spacing_err", float(abs(got[zero[0]] - F0))) <= 32 * EPS * F0
    assert_matches(got, shape, True, "max_abs_err")


@pytest.mark.external
@pytest.mark.validates(NODE, roots=["mathematics"], kind="control")
@pytest.mark.parametrize("shape", SHAPES)
def test_wrong_readings_are_rejected(vis, shape):
    centred, offset = vis(shape, False), vis(shape, True)
    assert np.all(np.isfinite(centred)) and np.all(np.isfinite(offset))
    wrong = {
        "opposite phase sign": (offset, textbook(shape, True, sign=-1)),
        "x0 and y0 exchanged": (offset, textbook(shape, True, swap=True)),
    }
    if "d" in SHAPES[shape]:
        wrong["diameter read as radius"] = (centred, textbook(shape, False, size_factor=2.0))
    if shape in ("thick_ring", "circ_gauss"):
        sigma_to_fwhm = 2 * np.sqrt(2 * np.log(2))
        wrong["FWHM read as sigma"] = (centred, textbook(shape, False, width_factor=sigma_to_fwhm))
    for reading, (got, ref) in wrong.items():
        assert np.max(np.abs(got - ref)) > 0.05 * F0, f"{shape}: not rejected: {reading}"
