"""Checks for inputs and branches that the other tests of these nodes leave at
their defaults (an audit of the trust graph, December 2026). Every expected
value comes from virgil's documentation and an independent route.

* PositionData and RVData with a ``t_ref`` other than the orbit's: our
  textbook Kepler code (``crosscheck.orbits``) and SciPy's Gaussian density.
* tempering.estimate_factors with one anticorrelated block: the documented
  chain sums, written as matrix sums.
* imaging.MaxEntropy.residuals, which least-squares fits minimise: SciPy's
  ``kl_div`` (``x ln(x/y) - x + y``).
* radio.CalibrationNuisance with a reference observation other than the
  first: the documented forward equation in NumPy, and ``sigmas="profile"``
  against a numerical maximisation of SciPy's Gaussian density.
* models.ExpTail with a short ``cutoff``: our quadrature of the truncated tail
  (``crosscheck.radial``).
* ensemble.EnsembleSpec: its documented validation, and the members that
  ``combine`` keeps under non-default selection settings, picked by hand.
"""

import types
import warnings

import numpy as np
import pytest
from astropy import units as u
from scipy import optimize, special, stats

from crosscheck import orbits as co
from crosscheck import radial as R
from evidence.plugin import record
from virgil import coverage, ensemble, imaging, orbits, radio, tempering
from virgil import models as vm

pytestmark = pytest.mark.x64

MAS = np.pi / 180.0 / 3600.0 / 1000.0

# ----------------------------------------------- orbits: the two reference times

# period (d), t_peri - t_ref (d), e, inc, omega, Omega (deg), a (mas)
ELEMENTS = (800.0, 120.0, 0.3, 60.0, 40.0, 110.0, 25.0)
ORBIT_T_REF = 59000.0
MJD = np.linspace(59010.0, 59700.0, 7)
# the data's t_ref: later than the orbit's, earlier, and the default (first epoch)
DATA_T_REFS = [59137.0, 58863.0, None]


@pytest.mark.parametrize("t_ref", DATA_T_REFS)
@pytest.mark.validates("virgil.orbits.PositionData", roots=["mathematics"])
def test_position_likelihood_when_the_data_and_orbit_reference_times_differ(t_ref):
    """``dt_peri`` counts from the orbit's ``t_ref``; the data's ``t_ref`` only says
    how the data store their times, so it must not move the prediction."""
    orbit = orbits.KeplerOrbit(*ELEMENTS, t_ref=ORBIT_T_REF)
    dra0, ddec0 = co.position(MJD - ORBIT_T_REF, *ELEMENTS)
    rng = np.random.default_rng(11)
    dra, ddec = dra0 + rng.normal(0, 0.5, 7), ddec0 + rng.normal(0, 0.5, 7)
    cov = np.array([[[0.3, 0.1], [0.1, 0.5 + 0.1 * k]] for k in range(7)])
    data = orbits.PositionData(MJD, dra, ddec, cov, t_ref=t_ref)

    model = np.array(data.model(orbit))
    # 1e-10 mas: rounding of positions of 25 mas in float64 (Kepler solved to machine precision in both codes)
    assert np.abs(model - np.array([dra0, ddec0])).max() < 1e-10
    want = sum(stats.multivariate_normal([dra[k], ddec[k]], cov[k]).logpdf([dra0[k], ddec0[k]]) for k in range(7))
    got = float(data.loglike(orbit))
    record("dloglike", abs(got - want))
    assert abs(got - want) < 1e-8  # both are sums of 14 float64 terms of order unity


Q, GAMMA, DIST = 0.4, -7.5, 48.0
D_RV = np.array([0.5, 1.2, 3.0, 0.8, 2.0, 0.6, 1.5])


def _rv_truth(star):
    period, t_peri, ecc, inc, omega, _, a = ELEMENTS
    kms = (1 * u.mas / u.day * DIST * u.pc).to(u.km / u.s, equivalencies=u.dimensionless_angles()).value
    share = -Q / (1 + Q) if star == "primary" else 1 / (1 + Q)
    return GAMMA + share * kms * co.radial_velocity(MJD - ORBIT_T_REF, period, t_peri, ecc, inc, omega, a)


@pytest.mark.parametrize("t_ref", DATA_T_REFS)
@pytest.mark.parametrize("star", ["primary", "secondary"])
@pytest.mark.validates("virgil.orbits.RVData", roots=["mathematics"])
def test_rv_curve_and_jitter_likelihood_when_the_reference_times_differ(t_ref, star):
    """The curve against the textbook, and ``loglike`` and the fit's likelihood term
    (with and without jitter, unequal errors) against SciPy's normal density, whose
    normalisation ``-sum ln sigma`` is what stops a fitted jitter running away."""
    orbit = orbits.KeplerOrbit(*ELEMENTS, t_ref=ORBIT_T_REF)
    truth = _rv_truth(star)
    rv = truth + np.random.default_rng(12).normal(0, D_RV)
    data = orbits.RVData(MJD, rv, D_RV, star=star, t_ref=t_ref)

    # 1e-9 km/s: rounding, on velocities of some km/s (the au and day in km/s come from astropy here)
    assert np.abs(np.asarray(data.model(orbit, Q, GAMMA, DIST)) - truth).max() < 1e-9
    term = data.term(lambda values: (orbit, Q, GAMMA, DIST), jitter="s")
    diffs = []
    for jitter in (0.0, 2.5):
        want = stats.norm.logpdf(rv, truth, np.hypot(D_RV, jitter)).sum()
        got = float(data.loglike(orbit, Q, GAMMA, DIST, jitter=jitter))
        values = {"s": jitter}
        # fit's loss is half the squared residuals plus log_norm: minus the log density, without (N/2) ln 2 pi
        loss = 0.5 * np.sum(np.asarray(term(values)) ** 2) + float(term.log_norm(values))
        diffs += [got - want, float(term.loglike(values)) - want, loss + 0.5 * len(rv) * np.log(2 * np.pi) + want]
    worst = np.max(np.abs(diffs))  # NaN propagates, so a NaN likelihood fails
    record("max_dloglike", worst)
    assert worst < 1e-8  # float64 sums of 7 terms, chi-squared of order 10


# ----------------------------------------- tempering: one anticorrelated block


def _chain_index(n_chains, length):
    return [np.arange(length * i, length * (i + 1)) for i in range(n_chains)]


def _sums(z):
    """(sum over chains of (sum z)^2, sum of z^2) for chains in the rows of ``z``."""
    return np.sum(z.sum(axis=1) ** 2), np.sum(z**2)


@pytest.mark.validates("virgil.tempering.estimate_factors",
                       roots=["mathematics"])
def test_f_raw_is_the_lowest_block_not_the_pooled_value():
    """A positively correlated block hides an anticorrelated one in the pooled sum;
    ``f_raw`` is documented as the lowest unfloored f, which keeps the flag. Also
    ``n_chains``, ``n_channels`` (mean chain length) and the fallback of a block with
    fewer than MIN_CHAINS = 10 chains, over two datasets."""
    rng = np.random.default_rng(21)
    vis = rng.normal(size=(40, 8)) + 1.5 * rng.normal(size=(40, 1))  # common mode: f about 6
    alternate = 2.0 * (-1.0) ** np.arange(6)
    phi = 0.5 * rng.normal(size=(30, 6)) + alternate  # anticorrelated: the chain sum nearly cancels
    extra = rng.normal(size=(4, 3))
    datasets = [(vis[:25], phi[:10], extra), (vis[25:], phi[10:], None)]
    residuals, chains = [], []
    for v, p, e in datasets:
        r = {"vis": v.ravel(), "phi": p.ravel()}
        c = {"vis": _chain_index(len(v), 8), "phi": _chain_index(len(p), 6)}
        if e is not None:
            r["extra[0]"], c["extra[0]"] = e.ravel(), _chain_index(len(e), 3)
        residuals.append(r)
        chains.append(c)
    got = tempering.estimate_factors(residuals, chains)

    sums = [_sums(z) for z in (vis, phi, extra)]
    raw_vis, raw_phi = (a / b for a, b in sums[:2])
    pooled = sum(a for a, _ in sums) / sum(b for _, b in sums)
    assert raw_phi < 0.5 < 1.0 < pooled < raw_vis  # the case that tells the two apart
    # 1e-12: the same float64 sums in another order
    exact = lambda x: pytest.approx(x, rel=1e-12)  # noqa: E731
    assert got.f_raw == exact(raw_phi)
    assert got.raw["pooled"] == exact(pooled) and got.f == exact(pooled)
    assert got.blocks["vis"] == exact(raw_vis) and got.blocks["phi"] == 1.0  # never sharpens
    assert got.blocks["extra[0]"] == exact(pooled) and tuple(got.fallback) == ("extra[0]",)
    assert got.f_max == exact(raw_vis)
    assert tempering.out_of_range(got.f, got.f_raw)
    assert got.n_chains == {"vis": 40, "phi": 30, "extra[0]": 4, "pooled": 74}
    assert got.n_channels == {"vis": exact(8), "phi": exact(6), "extra[0]": exact(3),
                              "pooled": exact((320 + 180 + 12) / 74)}
    record("f_raw", got.f_raw)


@pytest.mark.validates("virgil.tempering.estimate_factors", roots=["self-consistency"])
def test_a_common_mode_is_flagged_when_no_block_has_enough_chains():
    """Two blocks of 6 chains each take the pooled f, so neither is judged alone; a
    common mode (lag-2 correlation far above lag-1 squared) must still be flagged,
    and the same layout of white noise must not be."""
    rng = np.random.default_rng(22)
    shift = (-1.0) ** np.arange(6)[:, None]  # one common offset of +-1 per chain: rho1 = rho2 = 1/2
    blocks = [rng.normal(size=(6, 240)) + shift for _ in range(2)]
    got = tempering.estimate_factors(
        [{"vis": blocks[0].ravel(), "phi": blocks[1].ravel()}],
        [{"vis": _chain_index(6, 240), "phi": _chain_index(6, 240)}])
    z = np.vstack(blocks)
    rho = {k: np.sum(z[:, :-k] * z[:, k:]) / (0.5 * np.sum(z[:, :-k] ** 2 + z[:, k:] ** 2)) for k in (1, 2)}
    assert rho[2] - rho[1] ** 2 > max(0.15, 3 / np.sqrt(12 * 238))  # the documented threshold
    assert got.rho["pooled"] == pytest.approx(rho[1], rel=1e-12)
    assert got.rho2["pooled"] == pytest.approx(rho[2], rel=1e-12)
    assert set(got.fallback) == {"vis", "phi"}
    assert tuple(got.flat) == ("pooled",)  # no block has enough chains of its own, so all are judged together
    white = tempering.estimate_factors(
        [{"vis": rng.normal(size=1440), "phi": rng.normal(size=1440)}],
        [{"vis": _chain_index(6, 240), "phi": _chain_index(6, 240)}])
    assert tuple(white.flat) == ()  # rho2 - rho1^2 scatters by 0.02, the threshold is 0.15


# ---------------------------------------- MaxEntropy: residuals against value

N_PIX, WEIGHT = 8, 3.7


def _entropy_images(case):
    """(model, b, q, prior) for one case; ``b`` is what the penalty acts on."""
    rng = np.random.default_rng(31)
    n = N_PIX * N_PIX
    prior = rng.uniform(0.5, 2.0, (N_PIX, N_PIX))
    q = prior / prior.sum()
    if case == "image-support":  # the default q is flat over the support, zero outside it
        y, x = np.indices((N_PIX, N_PIX)) - (N_PIX - 1) / 2
        inside = np.hypot(x, y - 1) < 3.0
        eta = rng.normal(size=(N_PIX, N_PIX))
        b = special.softmax(np.where(inside, eta, -np.inf))
        return vm.Image(eta, 1.0, support=inside), b, inside / inside.sum(), None
    if case in ("image-flat-prior", "image-custom-prior"):
        eta = rng.normal(size=(N_PIX, N_PIX))
        if case == "image-flat-prior":
            prior, q = None, np.full((N_PIX, N_PIX), 1 / n)
        return vm.Image(eta, 1.0), special.softmax(eta), q, prior
    if case == "image-near-default":  # every |b/q - 1| < 0.01: the branch near b = q
        eta = np.log(q) + 0.004 * rng.uniform(-1, 1, (N_PIX, N_PIX))
        return vm.Image(eta, 1.0), special.softmax(eta), q, prior
    reference = 2.5
    if case == "linear":
        b = q * rng.uniform(0.2, 3.0, q.shape)
    else:  # linear-near-default: b/q - 1 all +0.008, so odd terms in t cannot cancel
        b = 1.008 * q
    model = vm.LinearImage(np.sqrt(b * reference), 1.0, parametrization="sqrt", reference_flux=reference)
    return model, b, q, prior


@pytest.mark.parametrize("case", ["image-flat-prior", "image-custom-prior", "image-near-default",
                                  "image-support", "linear", "linear-near-default"])
@pytest.mark.validates("virgil.imaging.MaxEntropy", roots=["mathematics"], headline="max_rel_pixel_error")
def test_max_entropy_residuals_square_to_the_entropy(case):
    """``0.5 r^2`` is, pixel by pixel, ``w (b ln(b/q) - b + q)`` (SciPy's kl_div), and
    their sum is ``value``: Levenberg-Marquardt minimises the residuals, so both
    must be the documented penalty. On a LinearImage ``b`` need not sum to 1.

    Not covered, because of a known fault: pixels with b = 0 where q > 0 (an exactly
    zero pixel of a sqrt LinearImage, or a prior positive outside the support), where
    the residual is zero although ``value`` counts w q."""
    model, b, q, prior = _entropy_images(case)
    reg = imaging.MaxEntropy(WEIGHT, prior=prior)
    want = WEIGHT * special.kl_div(b, q)
    r = np.asarray(reg.residuals(model))
    # 1e-9 of the total: near b = q the residuals use the series of phi = kl_div / (q t^2), whose first
    # dropped term is t^4/30, a relative error t^4/15 < 3e-10 for |t| < 0.008; elsewhere only rounding
    tol = 1e-9 * want.sum()
    pixel = np.abs(0.5 * r**2 - want.ravel()).max()
    record("max_rel_pixel_error", pixel / want.sum())
    assert pixel < tol
    assert abs(0.5 * np.sum(r**2) - want.sum()) < tol
    assert abs(float(reg.value(model)) - want.sum()) < tol


# ------------------------------- CalibrationNuisance: another reference observation

N_PT = 600
OBS_OF_DDID = np.array([0, 0, 1, 2])
FREQ_OF_DDID = np.array([224e9, 240e9, 230e9, 236e9])
NU0 = 230e9
SOURCE = (13.0, -21.0)  # a point source, mas East and North
GAINS = np.array([1.15, 0.85])  # of the two observations that are not the reference
OFFSETS = np.array([[3.0, -2.0], [-1.5, 4.0]])  # mas, likewise
FLUX, ALPHA = 0.8, 1.7
S_TRUE = np.array([1.3, 0.7, 2.0, 1.0])


def _radio_points():
    rng = np.random.default_rng(41)
    ddid = np.arange(N_PT) % 4
    obs = OBS_OF_DDID[ddid]
    reach = np.array([3e6, 1e6, 5e6])[obs]  # each observation's longest baseline differs (wavelengths)
    q, angle = reach * rng.uniform(0.05, 1.0, N_PT), rng.uniform(0, 2 * np.pi, N_PT)
    return dict(u=q * np.cos(angle), v=q * np.sin(angle), ddid=ddid, obs=obs,
                freq=FREQ_OF_DDID[ddid], weight=10 ** rng.uniform(2.0, 3.0, N_PT))


def _forward(z, ref_obs):
    """M = F g (nu/nu0)^alpha exp(-2 pi i (dra u + ddec v)) V_point (docs, Radio interferometry)."""
    others = [k for k in range(3) if k != ref_obs]
    gain, offset = np.ones(3), np.zeros((3, 2))
    gain[others], offset[others] = GAINS, OFFSETS
    east = (SOURCE[0] + offset[z["obs"], 0]) * MAS
    north = (SOURCE[1] + offset[z["obs"], 1]) * MAS
    return FLUX * gain[z["obs"]] * (z["freq"] / NU0) ** ALPHA * np.exp(-2j * np.pi * (z["u"] * east + z["v"] * north))


def _radio_problem(ref_obs, vis=None, **options):
    z = _radio_points()
    vis = np.zeros(N_PT, complex) if vis is None else vis
    data = radio.ComplexVisData.from_arrays(z["u"], z["v"], vis, z["weight"], z["freq"], ddid=z["ddid"], obs=z["obs"])
    nuis = radio.CalibrationNuisance(data, ref_obs=ref_obs, nu0_hz=NU0, **options)
    values = {"cal.flux": FLUX, "cal.gain": GAINS, "cal.offset": OFFSETS, "cal.alpha": ALPHA}
    scene = vm.PointSource(dra=SOURCE[0], ddec=SOURCE[1])
    return z, data, nuis, values, scene


@pytest.mark.parametrize("ref_obs", [1, 2])
@pytest.mark.validates("virgil.radio.CalibrationNuisance", roots=["mathematics"], headline="max_rel_model_error")
def test_gains_and_offsets_skip_the_reference_observation_wherever_it_is(ref_obs):
    """The two entries of cal.gain and cal.offset belong, in order, to the two
    observations other than ``ref_obs``, which has gain 1 and no offset."""
    z, data, nuis, values, scene = _radio_problem(ref_obs)
    values["cal.sigma"] = S_TRUE
    got = np.asarray(data.model(scene, values, nuis))
    want = _forward(z, ref_obs)
    err = record("max_rel_model_error", np.abs(got / want - 1).max())
    assert err < 1e-10  # float64 rounding, on phases of order a radian
    assert np.abs(got / _forward(z, 0) - 1).max() > 0.05  # the first observation as reference would differ


@pytest.mark.parametrize("ref_obs", [1, 2])
@pytest.mark.validates("virgil.radio.CalibrationNuisance", roots=["self-consistency"])
def test_default_offset_box_is_three_beams_of_each_non_reference_observation(ref_obs):
    """One beam of observation k is 1/q_max,k radians (2 pi b_k in the docs)."""
    z, _, nuis, _, _ = _radio_problem(ref_obs)
    q = np.hypot(z["u"], z["v"])
    half = np.array([3.0 / q[z["obs"] == k].max() / MAS for k in range(3) if k != ref_obs])
    box = nuis.priors()["cal.offset"]
    want = np.repeat(half[:, None], 2, axis=1)
    np.testing.assert_allclose(np.asarray(box.high), want, rtol=1e-12)  # the same float64 arithmetic
    np.testing.assert_allclose(np.asarray(box.low), -want, rtol=1e-12)


@pytest.mark.parametrize("ref_obs", [2])
@pytest.mark.validates("virgil.radio.CalibrationNuisance", roots=["mathematics"])
def test_profiled_error_scales_maximise_the_gaussian_likelihood(ref_obs):
    """``sigmas="profile"``: each ddid's s is the one that maximises SciPy's normal
    density of our own residuals, and the fit's loss there is that density."""
    z = _radio_points()
    model = _forward(z, ref_obs)
    rng = np.random.default_rng(42)
    sd = S_TRUE[z["ddid"]] / np.sqrt(z["weight"])
    vis = model + sd * (rng.normal(size=N_PT) + 1j * rng.normal(size=N_PT))
    z, data, nuis, values, scene = _radio_problem(ref_obs, vis=vis, sigmas="profile")
    assert "cal.sigma" not in nuis.priors()

    def minus_loglike(log_s, rows):
        sigma = np.exp(log_s) / np.sqrt(z["weight"][rows])
        return -sum(stats.norm.logpdf(part(vis[rows]), part(model[rows]), sigma).sum() for part in (np.real, np.imag))

    best = [optimize.minimize_scalar(minus_loglike, bounds=(-4, 4), args=(z["ddid"] == d,), method="bounded",
                                     options={"xatol": 1e-10}) for d in range(4)]
    want = np.exp([b.x for b in best])
    got = np.asarray(data.sigma_hat(scene, values, nuis))
    record("max_rel_sigma_error", np.abs(got / want - 1).max())
    # 1e-6: a bounded scalar search finds a flat minimum to about the square root of rounding
    np.testing.assert_allclose(got, want, rtol=1e-6)
    term = data.term(lambda values: scene, nuis)
    loss = 0.5 * np.sum(np.asarray(term(values)) ** 2) + float(term.log_norm(values))
    constant = np.sum(np.log(2 * np.pi) - np.log(z["weight"]))  # (1/2) ln(2 pi / w) for Re and for Im
    assert loss + constant == pytest.approx(sum(b.fun for b in best), rel=1e-10)  # second order in the s error


# ------------------------------------------------------- ExpTail with a cutoff


@pytest.mark.parametrize("r_in", [0.0, 2.0])
@pytest.mark.validates("virgil.models.ExpTail", roots=["mathematics"], headline="max_abs_dV")
def test_exp_tail_with_a_short_cutoff_drops_the_light_beyond_it(r_in):
    """``cutoff = 3`` scale lengths, beyond which lies 14 % of the light of the whole
    tail (20 % for r_in = 0), against our quadrature of the truncated brightness."""
    scale, inc, pa, wl = 3.0, 50.0, 30.0, 1.65e-6
    uu, vv = R.baselines(200, q_max=5e7, seed=51)
    disk = vm.MultipoleDisk(vm.ExpTail(r_in, scale, cutoff=3.0), inc=inc, pa=pa, n_r=96)
    got = np.asarray(disk.model(uu * wl, vv * wl, wl))
    want = R.disk_visibility(R.exp_tail(r_in, scale, n_scales=3.0), uu, vv, inc, pa)
    whole = R.disk_visibility(R.exp_tail(r_in, scale), uu, vv, inc, pa)
    assert np.abs(want - whole).max() > 0.02  # the cutoff is visible here
    err = record("max_abs_dV", np.abs(got - want).max())
    assert err < 1e-10  # both rules are converged for an exponential over 9 mas and under 3 fringes


# ------------------------------------------- EnsembleSpec: validation and selection


@pytest.mark.validates("virgil.ensemble.EnsembleSpec", roots=["self-consistency"])
def test_the_spec_refuses_what_its_documentation_excludes():
    both = {"tv": (1.0, 2.0), "laplace": (1.0, 2.0)}  # so that only the unknown family is at fault
    for bad in (dict(families=("tv", "laplace"), weight_ranges=both),
                dict(families=("tv",), weight_ranges={"tsv": (1.0, 2.0)}),
                dict(n_weights=2), dict(starts=("moments", "random"))):
        with pytest.raises(ValueError):
            ensemble.EnsembleSpec(**bad)
    # the documented edge of each rule is accepted; "gp" needs no weight range
    ensemble.EnsembleSpec(families=("tv", "tsv", "maxent", "starlet", "gp"), n_weights=3,
                          starts=("moments", "dirty", "flat"))
    ensemble.EnsembleSpec(families=("gp",), weight_ranges={})
    with pytest.warns(FutureWarning):
        ensemble.EnsembleSpec(max_chi2_red=5.0)


@pytest.fixture(scope="module")
def nrm():
    return coverage.nrm_oidata()


def _member(chi2, n_data=36):
    """A fit result with stated chi-squared per point on each dataset. All members
    share one image, so the running mean rejects none of them."""
    scene = vm.System(star=vm.PointSource(), env=vm.Image(np.zeros((8, 8)), 2.0, flux=0.5))
    return types.SimpleNamespace(model=scene, info={"chi2": [c * n_data for c in chi2], "ndata": [n_data] * len(chi2)})


def _combine(data, chi2, weights=None, corner=None, **spec):
    """``combine`` one group with a stated L-curve corner; returns each member's
    ``"kept"`` or reason for being dropped."""
    weights = [1.0] * len(chi2) if weights is None else weights
    curve = types.SimpleNamespace(weights=np.array(weights), results=[_member(c) for c in chi2], corner=lambda: corner)
    draw = ensemble.Draw(0, "tv", 8, 2.0, "flat", tuple(weights))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # few members
        out = ensemble.combine([data] * len(chi2[0]), [ensemble.Group(draw, curve)],
                               spec=ensemble.EnsembleSpec(**spec))
    return ["kept" if m.kept else m.reason for m in out.members]


@pytest.mark.parametrize("window_dex, inside", [
    (1.0, [False, True, True, False, False]),
    (2.0, [False, True, True, True, False]),
    (0.5, [False, True, False, False, False]),
])
@pytest.mark.validates("virgil.ensemble.EnsembleSpec", "virgil.ensemble.combine", roots=["self-consistency"])
def test_window_keeps_weights_from_the_corner_down_by_window_dex(nrm, window_dex, inside):
    """Weights 1000, 100 (the corner), 10, 1, 0.1: documented window
    corner / 10**window_dex up to the corner."""
    got = _combine(nrm, [[1.0]] * 5, weights=[1000.0, 100.0, 10.0, 1.0, 0.1], corner=100.0, window_dex=window_dex)
    assert got == ["kept" if k else "window" for k in inside]


@pytest.mark.parametrize("spec, dropped", [
    ({}, {2, 3}),                      # the documented default ratio is 2
    ({"chi2_ratio": 3.0}, set()),
    ({"chi2_ratio": 1.5}, {1, 2, 3}),
])
@pytest.mark.validates("virgil.ensemble.EnsembleSpec", "virgil.ensemble.combine", roots=["self-consistency"])
def test_chi2_ratio_is_against_the_best_member_on_any_dataset(nrm, spec, dropped):
    """Two datasets with best values 1 and 3, each the yardstick for its own: member 2
    fails only on the second, member 3 only on the first. A diverged member is dropped
    first and does not set the best."""
    chi2 = [[1.0, 3.0], [1.9, 3.0], [1.0, 6.3], [2.5, 3.0], [np.nan, 0.01]]
    got = _combine(nrm, chi2, mad_cut=1e6, **spec)
    assert got == ["chi2" if i in dropped else "kept" for i in range(4)] + ["diverged"]


@pytest.mark.validates("virgil.ensemble.EnsembleSpec", "virgil.ensemble.combine", roots=["self-consistency"])
def test_mad_cut_counts_robust_standard_deviations_above_the_median(nrm):
    """The robust standard deviation is SciPy's normal-scaled median absolute
    deviation; the last two members sit about 4 and 10 of them above the median."""
    base = [1.00, 1.02, 1.04, 1.06, 1.08]
    step = 1.4826 * 0.04  # median 1.06 and median absolute deviation 0.04 of all seven
    total = np.array(base + [1.06 + 4 * step, 1.06 + 10 * step])
    median, sigma = np.median(total), stats.median_abs_deviation(total, scale="normal")
    above = (total - median) / sigma
    assert 3.0 < above[5] < 5.0 < above[6] < 20.0  # computed here, not assumed
    for spec, cut in (({}, 5.0), ({"mad_cut": 3.0}, 3.0), ({"mad_cut": 20.0}, 20.0)):
        got = _combine(nrm, [[c] for c in total], **spec)
        assert got == ["outlier" if a > cut else "kept" for a in above], spec


@pytest.mark.validates("virgil.ensemble.EnsembleSpec", "virgil.ensemble.combine", roots=["self-consistency"])
def test_combine_warns_below_min_kept(nrm):
    results = [_member([1.0]) for _ in range(3)]
    curve = types.SimpleNamespace(weights=np.ones(3), results=results, corner=lambda: None)
    group = ensemble.Group(ensemble.Draw(0, "tv", 8, 2.0, "flat", (1.0, 1.0, 1.0)), curve)
    with pytest.warns(UserWarning, match="min_kept=4"):
        ensemble.combine(nrm, [group], spec=ensemble.EnsembleSpec(min_kept=4))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ensemble.combine(nrm, [group], spec=ensemble.EnsembleSpec(min_kept=3))
