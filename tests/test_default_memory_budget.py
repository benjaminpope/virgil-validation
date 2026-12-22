"""``virgil.epochs.default_memory_budget`` (design/trust_specs/tc6_small_nodes.md).

On the CPU the default is the 1 GiB of virgil's ``docs/pipeline.md``, and a budget only sets batch sizes, so the position grids
give the same numbers with it and with 10^6 bytes. The budget is read only for data with gains or closure offsets,
so the data are two nights, one with each. No random inputs.

virgil documents the CPU value. The value off the CPU cannot be checked on CI, which has no accelerator, and is not.
"""

import jax
import numpy as np
import pytest
from scipy.special import j1

import virgil.epochs as ve
from evidence.plugin import record
from virgil.oidata import OIData

pytestmark = pytest.mark.x64

NODE = "virgil.epochs.default_memory_budget"
ROOTS = ["self-consistency"]  # virgil against its own docs and against itself: nothing outside virgil
CPU_BYTES = 2**30  # "1 GiB on a CPU" (virgil docs/pipeline.md at v0.4.2)
SMALL = 10**6  # small enough to split every pass
POINTS = 243  # of the grid
TOL = 1e-9  # the same operations in different batches

MAS = np.pi / 180.0 / 3600.0 / 1000.0
WL = np.linspace(2.05e-6, 2.35e-6, 5)
UTS = np.array([[-9.9, -20.3], [14.9, 30.5], [44.9, 66.2], [103.3, 44.0]])
AXIS = np.linspace(-6.0, 6.0, 9)
GRID = {"dra": AXIS, "ddec": AXIS, "flux": np.array([0.05, 0.1, 0.2])}  # 243 points
COMPANION = (3.0, -1.5, 0.1)  # mas East, North, flux ratio


def night(mjd, turn):
    """A uniform disk and a companion, four telescopes, three frames, with errors of 0.01 on V^2 and 1 degree on closure
    phases, and a sin pattern of one error on the data."""
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    tris = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    rows, cols = [], []
    for f in range(3):
        a = turn + 0.4 * f
        pos = UTS @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        base = len(rows)
        rows += [pos[j] - pos[i] for i, j in pairs]
        cols += [[base + pairs.index((i, j)), base + pairs.index((j, k)), base + pairs.index((i, k))] for i, j, k in tris]
    uv = np.repeat(np.array(rows), WL.size, axis=0)
    wavel = np.tile(WL, len(rows))
    u, v = uv[:, 0], uv[:, 1]
    x = np.pi * 0.8 * MAS * np.hypot(u, v) / wavel
    dra, ddec, flux = COMPANION
    cvis = (2 * j1(x) / x + flux * np.exp(-2j * np.pi * (u * dra + v * ddec) / wavel * MAS)) / (1 + flux)
    cps = [np.ravel([np.arange(row * WL.size, (row + 1) * WL.size) for row in col]) for col in np.array(cols).T]
    phi = np.angle(cvis[cps[0]] * cvis[cps[1]] * np.conj(cvis[cps[2]]))
    wiggle = np.sin(7.0 * np.arange(u.size) + 1.0)
    frame = np.repeat(np.arange(3), len(pairs) * WL.size)
    return OIData({
        "u": u, "v": v, "wavel": wavel, "vis": np.abs(cvis) ** 2 + 0.01 * wiggle, "d_vis": np.full(u.size, 0.01),
        "phi": np.rad2deg(phi) + wiggle[: phi.size], "d_phi": np.full(phi.size, 1.0),
        "i_cps1": cps[0], "i_cps2": cps[1], "i_cps3": cps[2], "v2_flag": True, "cp_flag": True,
        "frame": frame, "stations": np.tile(np.repeat(np.array(pairs) + 1, WL.size, axis=0), (3, 1)),
        "mjd": mjd + frame / 24.0,
    })


@pytest.fixture(scope="module")
def nights():
    return {"gains": night(60000.0, 0.0).with_gains(baseline=0.05),
            "offsets": night(60030.0, 0.3).with_closure_offsets(triangle=0.05)}


def numbers(nights, path, budget):
    """The numbers of one way through a grid: ``path`` is epoch_positions or broad_loglike, with its default coarse pass or
    ("full") every point scored in full or ("narrow") a 2-nat cut, under which points that keep their coarse score
    still count in the result. broad_loglike returns the grid's own mean; epoch_positions returns refined peaks, which
    depend on the grid through the choice of peaks."""
    kw = {} if budget is None else {"memory_budget": budget}
    if path.endswith("full"):
        kw["coarse_nats"] = None
    if path.endswith("narrow"):
        kw.update(coarse_nats=2.0, coarse_margin=0)
    if path.startswith("broad"):
        return {"broad": np.asarray(ve.broad_loglike(
            list(nights.values()), [np.ones(2)] * 2, a_max=6.0, flux_range=(0.05, 0.2), step=1.5, n_flux=3, **kw))}
    got = ve.epoch_positions(ve.Epochs(dict(nights)), GRID, n_peaks=2, **kw)
    out = {name: np.asarray(getattr(got, name)) for name in ("mjd", "dra", "ddec", "cov", "flux", "gap_marginal",
                                                            "exact_fraction")}
    for name in ("chi2_raw", "scale"):
        for night_no, per_block in enumerate(getattr(got, name)):
            out.update({f"{name} {night_no} {block}": np.asarray(value) for block, value in per_block.items()})
    return out


def differences(one, two):
    assert one.keys() == two.keys() and len(one) > 0
    worst = 0.0
    for key, a in one.items():
        b = two[key]
        assert a.shape == b.shape
        assert np.array_equal(np.isfinite(a), np.isfinite(b)), key
        a, b = np.where(np.isfinite(a), a, 0).astype(float), np.where(np.isfinite(b), b, 0).astype(float)
        worst = max(worst, float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1.0), initial=0.0)))
    return worst


def watched(monkeypatch, nights, path, budget):
    """The numbers, the batch sizes the grid took and the number of times it asked for the default budget."""
    batches, asked = [], []
    batch, default = ve._grid_batch, ve.default_memory_budget

    def recording(*args, **kw):
        batches.append(batch(*args, **kw))
        return batches[-1]

    def counting():
        asked.append(default())
        return asked[-1]

    with monkeypatch.context() as mp:
        mp.setattr(ve, "_grid_batch", recording)
        mp.setattr(ve, "default_memory_budget", counting)
        out = numbers(nights, path, budget)
    return out, batches, len(asked)


def check_value(function):
    assert jax.default_backend() == "cpu"  # the premise: the accelerator value is not tested
    value = function()
    record("bytes", float(value))
    assert value == CPU_BYTES


def check_grid(monkeypatch, nights, path):
    plain, big_batches, asked = watched(monkeypatch, nights, path, None)
    explicit, explicit_batches, unasked = watched(monkeypatch, nights, path, CPU_BYTES)
    small, small_batches, _ = watched(monkeypatch, nights, path, SMALL)
    # premises: leaving the budget out reads the default, and the small budget gives smaller batches
    assert asked > 0 and unasked == 0
    assert big_batches == explicit_batches and len(big_batches) == len(small_batches)
    assert all(s <= b for s, b in zip(small_batches, big_batches)) and min(small_batches) < min(big_batches)
    assert max(small_batches) < POINTS, small_batches
    record("smallest_batch", min(small_batches))
    worst = max(differences(plain, explicit), differences(plain, small))
    record("max_rel_diff", worst)
    assert worst < TOL, worst


@pytest.mark.validates(NODE, roots=ROOTS)
def test_the_cpu_default_is_the_documented_gibibyte():
    check_value(ve.default_memory_budget)


@pytest.mark.validates(NODE, roots=ROOTS)
@pytest.mark.parametrize("path", ["positions", "positions full", "broad", "broad full", "broad narrow"])
def test_a_grid_does_not_depend_on_the_budget(monkeypatch, nights, path):
    check_grid(monkeypatch, nights, path)


@pytest.mark.validates(NODE, roots=ROOTS, kind="control")
@pytest.mark.parametrize("wrong", [2**33, 10**9], ids=["eight gibibytes", "a decimal gigabyte"])
def test_another_default_fails_the_value_check(wrong):
    with pytest.raises(AssertionError):
        check_value(lambda: wrong)


@pytest.mark.validates(NODE, roots=ROOTS, kind="control")
def test_a_grid_that_depends_on_the_batch_size_fails(monkeypatch, nights):
    scores = ve._grid_scores

    def depends(points, data, surface, batch_size, *args):
        quoted, chi2 = scores(points, data, surface, batch_size, *args)
        return quoted, chi2 * (1 + 1e-7 * batch_size)

    monkeypatch.setattr(ve, "_grid_scores", depends)
    with pytest.raises(AssertionError):
        check_grid(monkeypatch, nights, "broad full")


@pytest.mark.validates(NODE, roots=ROOTS, kind="control")
def test_a_coarse_pass_that_depends_on_the_batch_size_fails(monkeypatch, nights):
    fixed = ve._grid_fixed

    def depends(points, data, surface, batch_size, *args):
        return fixed(points, data, surface, batch_size, *args) * (1 + 1e-7 * batch_size)

    monkeypatch.setattr(ve, "_grid_fixed", depends)
    with pytest.raises(AssertionError):
        check_grid(monkeypatch, nights, "broad narrow")
