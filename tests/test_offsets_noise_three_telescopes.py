"""``virgil.gains.offsets_noise`` with three telescopes (design/trust_specs/tc3_offsets_noise.md).

Three telescopes give one closure phase per frame and channel, so the data carry no correlated-noise structure and virgil builds
one to whiten closure-phase offsets with. It must hold every closure phase as a group of its own. The expected covariance and
Gaussian density are a blind reference (``_offsets_noise_reference.py``, written from the TC3 reference spec alone); the model
closure phases are computed from ``crosscheck.sky``.

The checks, on a simulated three-station file (four frames on two nights, five channels, a different error on every phase), and
on a second one with a V² baseline stored reversed and some closure phases flagged:

* the structure itself: every closure phase its own group, unit correlation, whitening by its own σ;
* the covariance it gives with closure offsets (triangle and baseline widths), frame by frame;
* differences in log likelihood between models with small closure residuals, through ``OIData.with_closure_offsets``;
* the same on a subset of frames and of channels, selected before and after the offsets are added;
* on the second file, the difference in log likelihood between two offset widths, and both widths given at once.

virgil's documented likelihood for these data is a small-offset form (sines of the residuals in the Gaussian, plus a periodic
penalty), so it differs from the Gaussian reference at fourth order in the residuals: see ``small_residual_bound``.

The reference's own checks run here too, so that it is checked on every pull request.

The controls require the checks to fail for each wrong version the spec lists. For the first three, ``offsets_noise`` itself is
replaced (and, for merged frames, the frame labels as well). The fourth, lost stations or wavelengths, takes two forms. An
``offsets_noise`` that only forgets to pass them on changes no likelihood on these files, but one that passes wrong ones does
where virgil has reversed baselines to pair, which only the second file does: two controls there replace ``offsets_noise``. Two
more leave it alone and lose the labels in the data that a later selection and the offsets read.

What these tests don't cover: virgil's OIFITS reader beyond the files used here. It reads them, one instrument table each, and
the baseline indices it assigns are taken as given (the controls hand them to ``ClosureNoise.from_indices`` themselves). In
particular, not a file with two tables at the same times and wavelengths, such as GRAVITY's two polarizations, where virgil
0.4.2's reader can give triangle legs of both tables the same baseline sample.
"""

import ast
import pathlib
import warnings

import equinox as eqx
import numpy as np
import pytest
from astropy.io import fits

import _offsets_noise_reference as reference
import virgil.models as vm
import virgil.oidata
from crosscheck import chi2 as ours, simulate, sky
from evidence.plugin import record
from virgil import gains
from virgil.likelihood import model_loglike
from virgil.oidata import OIData

pytestmark = pytest.mark.x64

NODE = "virgil.gains.offsets_noise"
UTS = np.array([[-9.925, -20.335], [14.887, 30.502], [44.915, 66.183], [103.306, 43.999]])
WL = np.linspace(1.6e-6, 2.4e-6, 5)
HOUR_ANGLES = [-2.0, -1.0, 1.0, 2.0]
MJDS = [60000.0, 60000.04, 60002.0, 60002.04]  # two nights of two frames
TAU, B = 0.05, 0.02  # triangle and baseline offset widths, radians
WIDTHS = {"triangle": dict(triangle=TAU), "baseline": dict(baseline=B)}
# (diameter mas, companion flux, dra mas, ddec mas); the first is the truth the data are made from
MODELS = [(1.5, 0.05, 6.0, -4.0), (1.5, 0.05065, 6.0, -4.0), (1.5, 0.05, 6.01, -3.99)]
SIGMA_DEG = np.linspace(0.8, 2.5, 20)  # one closure-phase error each, in a seeded order
JITTER = 5e-5  # bound of the closure-phase jitter, radians
REVERSED = (1, 3)  # the V² baseline the second file stores as (3, 1)
FLAGGED = ((0, 1), (2, 0), (2, 3), (3, 2))  # (frame, channel) of the second file's flagged closure phases
NARROW = {"triangle": dict(triangle=0.02), "baseline": dict(baseline=0.008)}  # against WIDTHS, for the log determinant
NIGHT2 = (2, 3)  # frames kept by the frame selection
CHANNELS = (1, 3, 4)  # channels kept by the channel selection


# --------------------------------------------------------------------- data


def visibility(params):
    diam, flux, dra, ddec = params

    def vis(u, v, w):
        return (sky.vis_uniform_disk(u, v, w, diam) + flux * sky.vis_point(u, v, w, dra, ddec)) / (1.0 + flux)

    return vis


def virgil_model(params):
    diam, flux, dra, ddec = params
    return vm.System(star=vm.UniformDisk(diam), comp=vm.PointSource(flux, dra, ddec))


def make_file(path, n_tel, reversed_pair=None, flagged=()):
    """Our simulator's noise-free file, then: an error of its own, 0.8 to 2.5 degrees, on every closure phase, jitter within
    ``JITTER`` on the closure phases, four frames on two nights, and V² errors so large that V² says nothing about the model.
    The bounds are what make the premises of ``check_loglike`` hold at any seed (the spec has the argument). ``reversed_pair``
    stores that V² baseline as (b, a) with u and v negated; ``flagged`` is (frame, channel) of the closure phases to flag."""
    simulate.observe(path, visibility(MODELS[0]), UTS[:n_tel], hour_angles_h=HOUR_ANGLES, wavelengths=WL, dec_deg=-50.0,
                     sigma_v2=0.01, sigma_cp_deg=1.0)
    rng = np.random.default_rng(11)
    with fits.open(path, mode="update") as h:
        first = np.sort(np.unique(h["OI_VIS2"].data["MJD"]))
        for name in ("OI_VIS2", "OI_T3"):
            table = h[name].data
            table["MJD"] = np.asarray(MJDS)[np.argmin(np.abs(table["MJD"][:, None] - first[None, :]), axis=1)]
        t3 = h["OI_T3"].data
        shape = t3["T3PHIERR"].shape
        errors = SIGMA_DEG if n_tel == 3 else np.resize(SIGMA_DEG, np.prod(shape))  # four telescopes: repeats are harmless
        t3["T3PHIERR"] = rng.permutation(errors).reshape(shape)
        t3["T3PHI"] = t3["T3PHI"] + np.rad2deg(rng.uniform(-JITTER, JITTER, shape))
        h["OI_VIS2"].data["VIS2ERR"] = 1e6
        if reversed_pair is not None:
            v2 = h["OI_VIS2"].data
            rows = np.all(v2["STA_INDEX"] == reversed_pair, axis=1)
            assert rows.sum() == len(MJDS)
            v2["STA_INDEX"][rows] = v2["STA_INDEX"][rows][:, ::-1]
            v2["UCOORD"][rows] *= -1.0
            v2["VCOORD"][rows] *= -1.0
        for row, channel in flagged:  # one OI_T3 row per frame
            t3["FLAG"][row, channel] = True
        flags = np.array(t3["FLAG"], bool)
    d = ours.load(path)
    d["flagged"] = flags  # our loader does not read FLAG
    return d, OIData(str(path))


@pytest.fixture(scope="module")
def obs(tmp_path_factory):
    d, data = make_file(tmp_path_factory.mktemp("offsets_noise") / "three.fits", 3)
    assert data.cp_noise is None  # the premise: virgil has to build the structure
    assert len(np.unique(d["dcp"])) == d["dcp"].size  # every error differs, so a phase is known by its error
    return d, data


@pytest.fixture(scope="module")
def second(tmp_path_factory):
    """The file with a reversed baseline and flagged phases."""
    d, data = make_file(tmp_path_factory.mktemp("offsets_noise") / "second.fits", 3, reversed_pair=REVERSED, flagged=FLAGGED)
    pairs = {tuple(p) for p in np.asarray(data.stations).tolist()}
    assert {REVERSED, REVERSED[::-1]} <= pairs  # the premise: virgil holds both orientations, so its pairing code acts
    assert data.cp_noise is None and data.phi.size == 20 - len(FLAGGED)
    return d, data


@pytest.fixture(scope="module", params=["forward", "second"])
def either(request):
    return request.getfixturevalue({"forward": "obs", "second": "second"}[request.param])


def one_width(width):
    """(kind, value) of the reference's offset. Independent triangle and baseline offsets add in the covariance, a baseline one
    three times over (H·H), so both together are one triangle offset."""
    if len(width) == 2:
        return "triangle", float(np.hypot(width["triangle"], np.sqrt(3.0) * width["baseline"]))
    ((kind, value),) = width.items()
    return kind, value


class Truth:
    """Our side, one entry per closure phase in the file's order (row, channel), flagged ones included but never selected."""

    def __init__(self, d):
        n_row, n_channel = d["cp"].shape
        self.sigma = d["dcp"].ravel()
        self.flagged = d["flagged"].ravel()
        self.frame = np.repeat(np.searchsorted(np.unique(d["t3_mjd"]), d["t3_mjd"]), n_channel)
        self.channel = np.tile(np.arange(n_channel), n_row)
        residuals = []
        for params in MODELS:
            vis = visibility(params)
            model = (np.angle(vis(d["u1"], d["v1"], d["wl3"])) + np.angle(vis(d["u2"], d["v2_"], d["wl3"]))
                     - np.angle(vis(d["u1"] + d["u2"], d["v1"] + d["v2_"], d["wl3"])))
            residuals.append(np.angle(np.exp(1j * (model - d["cp"]))).ravel())
        self.residuals = np.array(residuals)

    def subset(self, frames=None, channels=None):
        keep = ~self.flagged
        if frames is not None:
            keep &= np.isin(self.frame, frames)
        if channels is not None:
            keep &= np.isin(self.channel, channels)
        return np.flatnonzero(keep)

    def covariance(self, index, **width):
        kind, value = one_width(width)
        covariance = {"triangle": reference.covariance_closure_offset, "baseline": reference.covariance_baseline_offset}[kind]
        return covariance(self.frame[index], self.sigma[index], value)

    def loglikes(self, index, **width):
        """The reference's log density of each model's residuals (data minus model)."""
        kind, value = one_width(width)
        density = {"triangle": reference.log_density_closure_offset, "baseline": reference.log_density_baseline_offset}[kind]
        return np.array([density(-r[index], self.frame[index], self.sigma[index], value) for r in self.residuals])


def phases_of(data, truth):
    """Which of our closure phases each of virgil's is, by its error (all distinct)."""
    distance = np.abs(np.asarray(data.d_phi)[:, None] - truth.sigma[None, :])
    index = np.argmin(distance, axis=1)
    assert distance.min(axis=1).max() < 1e-7 and len(set(index)) == index.size
    return index


# ------------------------------------------------------------------- checks


def check_structure(noise, sigma):
    """Every closure phase its own group, uncorrelated, whitened by its own σ."""
    assert noise is not None, "no closure-phase noise structure"
    n = sigma.size
    mask, groups = np.asarray(noise.mask), np.asarray(noise.groups)
    assert np.all(mask.sum(axis=1) == 1), "a group holds more than one closure phase"
    order = groups[mask]
    assert sorted(order.tolist()) == list(range(n)), "the groups do not cover each closure phase once"
    assert noise.size == n, "fewer independent combinations than closure phases"
    dcorr = np.max(np.abs(np.asarray(noise.correlation(n)) - np.eye(n)))
    x = sigma * np.random.default_rng(5).standard_normal(n)
    white, errors = (np.asarray(a) for a in noise.whiten(x, sigma))
    dwhite = np.max(np.abs(np.abs(white) - np.abs(x / sigma)[order]))
    derr = np.max(np.abs(errors / sigma[order] - 1.0))
    record("max_abs_dcorrelation", dcorr)
    record("max_abs_dwhitened", dwhite)
    record("max_rel_derror", derr)
    assert max(dcorr, dwhite, derr) < 1e-14


def covariance_of(data, width):
    """The closure-phase covariance virgil whitens with: the noise structure's correlation and the offset modes, those the data
    carry if they have them (``width`` is then the one they were added with)."""
    offsets = data.phase_offsets
    if offsets is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # three telescopes: baseline offsets are folded into the triangle's
            offsets = gains.closure_offsets(data, **width)
    noise = gains.offsets_noise(data)
    n = data.phi.size
    sigma = np.asarray(data.d_phi)
    modes = np.asarray(offsets.modes(noise, n))
    return sigma[:, None] * np.asarray(noise.correlation(n)) * sigma[None, :] + modes @ modes.T


def covariance_error(data, truth, index, width):
    """The largest difference from the reference, over the largest entry: each frame's block, then the blocks between frames."""
    ours_index = phases_of(data, truth)
    assert sorted(ours_index.tolist()) == sorted(index.tolist()), "not the closure phases selected"
    mine = truth.covariance(ours_index, **width)
    theirs = covariance_of(data, width)
    frame = truth.frame[ours_index]
    scale = np.max(np.abs(mine))
    within = max(np.max(np.abs(theirs - mine)[np.ix_(frame == f, frame == f)]) for f in np.unique(frame))
    between = np.max(np.abs(theirs - mine)[frame[:, None] != frame[None, :]], initial=0.0)
    return max(within, between) / scale


def check_covariance(data, truth, index, width):
    err = record("max_rel_dcov", covariance_error(data, truth, index, width))
    assert err < 1e-12


def with_offsets(data, width):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return data.with_closure_offsets(**width)


def small_residual_bound(residuals, sigma):
    """How far virgil's small-offset form may be from the Gaussian density, for one model.

    With s = sin Δ for Δ, |s - Δ| <= |Δ|³/6 and C >= diag(σ²), so ½|sᵀC⁻¹s - ΔᵀC⁻¹Δ| <= n max|Δ|⁴ / (6 min σ²); the periodic
    penalty ½Σ((1 - cos Δ)/σ')², σ' >= σ, is at most n max|Δ|⁴ / (8 min σ²). Together 7/24."""
    return 7.0 / 24.0 * residuals.size * np.max(np.abs(residuals)) ** 4 / np.min(sigma) ** 2


def loglike_differences(data_with_offsets, truth, index, width):
    """(virgil's, the reference's, the tolerance) for each model's log likelihood minus the first's."""
    virgil_side = np.array([float(model_loglike(virgil_model(p), data_with_offsets)) for p in MODELS])
    mine = truth.loglikes(index, **width)
    bound = np.array([small_residual_bound(r[index], truth.sigma[index]) for r in truth.residuals])
    return virgil_side[1:] - virgil_side[0], mine[1:] - mine[0], bound[1:] + bound[0] + 1e-10


def check_loglike(data_with_offsets, truth, index, width):
    theirs, mine, tolerance = loglike_differences(data_with_offsets, truth, index, width)
    assert sorted(phases_of(data_with_offsets, truth).tolist()) == sorted(index.tolist()), "not the closure phases selected"
    for k, (a, b, tol) in enumerate(zip(theirs, mine, tolerance), start=1):
        record(f"abs_ddloglike_{k}", abs(a - b))
        record(f"tolerance_{k}", tol)
        record(f"abs_dloglike_reference_{k}", abs(b))
        record("ddloglike_over_tolerance", abs(a - b) / tol)
        assert abs(b) > 100.0 * tol  # the comparison can tell the models apart
        assert abs(a - b) < tol


def select_frames(data):
    nights = data.split_by_epoch()
    assert len(nights) == 2
    return nights[1]


def select_channels(data):
    half = 0.4 * (WL[1] - WL[0])
    return data.select(WL[1] - half, WL[4] + half, exclude=[(WL[2] - half, WL[2] + half)])


SELECTIONS = {
    "all": (lambda data: data, {}),
    "frames": (select_frames, dict(frames=NIGHT2)),
    "channels": (select_channels, dict(channels=CHANNELS)),
    "both": (lambda data: select_channels(select_frames(data)), dict(frames=NIGHT2, channels=CHANNELS)),
}


@pytest.mark.parametrize("selection", list(SELECTIONS))
@pytest.mark.validates(NODE, roots=["mathematics"], headline="max_rel_dcov")
def test_every_closure_phase_is_its_own_group(either, selection):
    d, data = either
    truth = Truth(d)
    select, kept = SELECTIONS[selection]
    sub = select(data)
    index = truth.subset(**kept)
    assert sub.cp_noise is None and sub.phi.size == index.size
    check_structure(gains.offsets_noise(sub), np.asarray(sub.d_phi))
    for width in WIDTHS.values():
        check_covariance(sub, truth, index, width)


@pytest.mark.parametrize("kind", list(WIDTHS))
@pytest.mark.parametrize("selection, order", [("all", "select_then_offsets")] + [
    (name, order) for name in SELECTIONS if name != "all" for order in ("select_then_offsets", "offsets_then_select")])
@pytest.mark.validates(NODE, roots=["mathematics"], headline="ddloglike_over_tolerance")
def test_likelihood_differences_match_the_dense_gaussian(either, selection, kind, order):
    d, data = either
    truth = Truth(d)
    select, kept = SELECTIONS[selection]
    width = WIDTHS[kind]
    if order == "select_then_offsets":
        used = with_offsets(select(data), width)
    else:
        used = select(with_offsets(data, width))
    index = truth.subset(**kept)
    # with offsets added the data carry the structure and the modes, subset by virgil when the selection comes second
    assert gains.offsets_noise(used) is used.cp_noise and used.phase_offsets is not None
    check_structure(used.cp_noise, np.asarray(used.d_phi))
    check_covariance(used, truth, index, width)
    assert np.max(np.abs(truth.residuals)) < 6e-3
    check_loglike(used, truth, index, width)


@pytest.mark.parametrize("kind", list(WIDTHS))
@pytest.mark.validates(NODE, roots=["mathematics"], headline="ddloglike_over_tolerance")
def test_the_log_likelihood_between_two_offset_widths(second, kind):
    """One model at two widths: the offsets' log determinant, which differences between models cancel."""
    d, data = second
    truth = Truth(d)
    index = truth.subset()
    widths = (WIDTHS[kind], NARROW[kind])
    theirs = [float(model_loglike(virgil_model(MODELS[1]), with_offsets(data, w))) for w in widths]
    mine = [truth.loglikes(index, **w)[1] for w in widths]
    tolerance = 2.0 * small_residual_bound(truth.residuals[1][index], truth.sigma[index]) + 1e-10
    difference, expected = theirs[0] - theirs[1], mine[0] - mine[1]
    record("abs_ddloglike", abs(difference - expected))
    record("tolerance", tolerance)
    record("ddloglike_over_tolerance", abs(difference - expected) / tolerance)
    assert abs(expected) > 100.0 * tolerance
    assert abs(difference - expected) < tolerance


@pytest.mark.validates(NODE, roots=["mathematics"], headline="ddloglike_over_tolerance")
def test_both_offset_widths_at_once(second):
    d, data = second
    truth = Truth(d)
    index = truth.subset()
    width = dict(triangle=TAU, baseline=B)
    used = with_offsets(data, width)
    check_covariance(used, truth, index, width)
    check_loglike(used, truth, index, width)


@pytest.mark.validates(NODE, roots=["self-consistency"])
def test_four_telescopes_hand_back_the_data_s_own_structure(tmp_path):
    _, data = make_file(tmp_path / "four.fits", 4)
    assert data.cp_noise is not None and gains.offsets_noise(data) is data.cp_noise


# ---------------------------------------------------------------- reference


@pytest.mark.validates(NODE, roots=["mathematics"], kind="reference")
def test_the_reference_passes_its_own_checks_and_does_not_import_virgil():
    """The reference's self-checks (Monte Carlo of the offsets as drawn on the baselines, limits, closed form), and its imports:
    it stands outside ``src/crosscheck``, which is all that ``test_independence.py`` looks at.

    The Monte Carlo checks ask for |z| < 5, which can fail by chance: about 3e-5 per seed."""
    imported = set()
    for x in ast.walk(ast.parse(pathlib.Path(reference.__file__).read_text())):
        if isinstance(x, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in x.names}
        elif isinstance(x, ast.ImportFrom):
            imported.add((x.module or ".").split(".")[0])
    assert imported == {"numpy", "scipy"}
    rng = np.random.default_rng(20261222)  # the reference's own seed
    reference._check_limits(rng)
    reference._check_covariance_mc(rng)
    reference._check_density_mc(rng)


# ----------------------------------------------------------------- controls


def patch(monkeypatch, wrong):
    """Put ``wrong`` where virgil looks ``offsets_noise`` up."""
    monkeypatch.setattr(gains, "offsets_noise", wrong)
    monkeypatch.setattr(virgil.oidata, "offsets_noise", wrong)


def shared_legs(partner):
    """A wrong structure: closure phase t uses the baseline samples of closure phase ``partner(frame)[t]``, so the two are one
    correlated group."""

    def wrong(data):
        legs = [np.asarray(i) for i in (data.i_cps1, data.i_cps2, data.i_cps3)]
        other = partner(np.asarray(data.frame)[legs[0]])
        return gains.ClosureNoise.from_indices(*(leg[other] for leg in legs), force=True)

    return wrong


def channels_of_a_frame(frame):
    """Every phase of a frame takes the legs of the frame's first."""
    first = {f: np.flatnonzero(frame == f)[0] for f in np.unique(frame)}
    return np.array([first[f] for f in frame])


def two_frames(frame):
    """Each phase of the second frame takes the legs of the same channel in the first."""
    out = np.arange(frame.size)
    a, b = np.unique(frame)[:2]
    out[frame == b] = np.flatnonzero(frame == a)
    return out


def assert_rejected(data, truth):
    """Every check fails, by a wide margin, on the data as ``offsets_noise`` now stands."""
    index = truth.subset()
    with pytest.raises(AssertionError):
        check_structure(gains.offsets_noise(data), np.asarray(data.d_phi))
    for kind, width in WIDTHS.items():
        cov = record(f"max_rel_dcov_{kind}", covariance_error(data, truth, index, width))
        assert cov > 100 * 1e-12
        theirs, mine, tolerance = loglike_differences(with_offsets(data, width), truth, index, width)
        worst = record(f"max_ddloglike_over_tolerance_{kind}", np.max(np.abs(theirs - mine) / tolerance))
        assert worst > 100.0


@pytest.mark.validates(NODE, roots=["mathematics"], kind="control")
def test_control_no_structure_is_rejected(obs, monkeypatch):
    d, data = obs
    patch(monkeypatch, lambda data: None)
    with pytest.raises(AssertionError, match="no closure-phase noise structure"):
        check_structure(gains.offsets_noise(data), np.asarray(data.d_phi))
    for width in WIDTHS.values():
        with pytest.raises(AttributeError, match="NoneType"):
            with_offsets(data, width)


@pytest.mark.validates(NODE, roots=["mathematics"], kind="control")
def test_control_channels_of_a_frame_in_one_group_are_rejected(obs, monkeypatch):
    d, data = obs
    patch(monkeypatch, shared_legs(channels_of_a_frame))
    assert_rejected(data, Truth(d))


@pytest.mark.validates(NODE, roots=["mathematics"], kind="control")
def test_control_two_merged_frames_are_rejected(obs, monkeypatch):
    d, data = obs
    truth = Truth(d)
    with monkeypatch.context() as m:
        patch(m, shared_legs(two_frames))
        assert_rejected(data, truth)
    # the other place two frames can merge: their labels, which the offsets are built per
    frame = np.asarray(data.frame)
    merged = eqx.tree_at(lambda x: x.frame, data, np.where(frame == 1, 0, frame))
    err = record("max_rel_dcov_merged_labels", covariance_error(merged, truth, truth.subset(), WIDTHS["triangle"]))
    assert err > 100 * 1e-12


def relabelled(name, relabel):
    """A wrong structure: virgil's builder given wrong ``name`` labels, so that it pairs a sample with one that is not its
    reverse."""

    def wrong(data):
        labels = dict(stations=data.stations, frame=data.frame, wavel=data.wavel)
        labels[name] = relabel(np.asarray(labels[name]))
        return gains.ClosureNoise.from_indices(data.i_cps1, data.i_cps2, data.i_cps3, force=True, **labels)

    return wrong


LOST = {"frame": np.zeros_like, "wavel": lambda wavel: np.full_like(wavel, wavel.ravel()[0])}


@pytest.mark.parametrize("name", list(LOST))
@pytest.mark.validates(NODE, roots=["mathematics"], kind="control")
def test_control_labels_lost_inside_offsets_noise_are_rejected(second, monkeypatch, name):
    d, data = second
    patch(monkeypatch, relabelled(name, LOST[name]))
    assert_rejected(data, Truth(d))


@pytest.mark.validates(NODE, roots=["mathematics"], kind="control")
def test_control_lost_wavelength_labels_make_a_later_selection_pick_the_wrong_phases(obs):
    """The loss is in the data a later selection reads; ``offsets_noise`` is virgil's own (see the module docstring)."""
    d, data = obs
    truth = Truth(d)
    wavel = np.asarray(data.wavel)
    labels = np.unique(wavel)
    # the channel order reversed on every baseline, so the three legs of a closure phase still share a label
    wrong = eqx.tree_at(lambda x: x.wavel, data, labels[::-1][np.searchsorted(labels, wavel)])
    index = truth.subset(channels=CHANNELS)
    for width in WIDTHS.values():
        used = select_channels(with_offsets(wrong, width))
        assert used.phi.size == index.size  # as many phases as asked for, but not those phases
        with pytest.raises(AssertionError, match="not the closure phases selected"):
            check_loglike(used, truth, index, width)


@pytest.mark.validates(NODE, roots=["mathematics"], kind="control")
def test_control_stations_lost_between_channels_are_rejected(obs):
    """The loss is in the data the offsets are built from; ``offsets_noise`` is virgil's own (see the module docstring)."""
    d, data = obs
    truth = Truth(d)
    stations = np.asarray(data.stations)
    channel = np.searchsorted(np.unique(np.asarray(data.wavel)), np.asarray(data.wavel))
    wrong = eqx.tree_at(lambda x: x.stations, data, stations + 10 * channel[:, None])
    index = truth.subset()
    for kind, width in WIDTHS.items():
        cov = record(f"max_rel_dcov_{kind}", covariance_error(wrong, truth, index, width))
        assert cov > 100 * 1e-12
        theirs, mine, tolerance = loglike_differences(with_offsets(wrong, width), truth, index, width)
        assert record(f"max_ddloglike_over_tolerance_{kind}", np.max(np.abs(theirs - mine) / tolerance)) > 100.0
