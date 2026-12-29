"""The end-to-end data simulators (``crosscheck.e2e_simulate``), checked without virgil.

Every expectation is written here from the textbook definition or taken from the criteria files
(``design/e2e/*.yml``); PMOIRED is the outside check of the conventions. Trial seeds only."""

import io

import numpy as np
import pytest
from astropy.io import fits

from crosscheck import array, e2e_simulate as e2e
from evidence.plugin import record
from external_bridge.pmoired_models import model_minus_data

SEED = 11  # a trial seed
FAMILIES = ("binary_pipeline", "star_pipeline", "gaussian_field")
MAS = np.pi / 180.0 / 3600.0e3

mathematics = pytest.mark.validates("crosscheck.e2e_simulate", roots=["mathematics"], kind="reference")
standards = pytest.mark.validates("crosscheck.e2e_simulate", roots=["standards"], kind="reference")
statistics = pytest.mark.validates("crosscheck.e2e_simulate", roots=["statistics"], kind="reference")
pmoired = pytest.mark.validates("crosscheck.e2e_simulate", roots=["pmoired"], kind="reference")


def _open(blob):
    return fits.open(io.BytesIO(blob))


def _clean(family, arm, case=0):
    return e2e.draw(family, arm, np.random.default_rng([SEED, 2, 0, case]), noise=False)


def _grid_sum(u, v, wavel, image, east, north):
    """Direct sum over a rectangular pixel grid (``image[row, column]`` at ``north[row]``, ``east[column]``)."""
    out = np.empty(u.shape + (wavel.size,), complex)
    for index in np.ndindex(out.shape):
        fu, fv = u[index[:-1]] / wavel[index[-1]] * MAS, v[index[:-1]] / wavel[index[-1]] * MAS
        out[index] = np.exp(-2j * np.pi * fv * north) @ (image @ np.exp(-2j * np.pi * fu * east))
    return out / image.sum()


# --------------------------------------------------------------------------------------------- geometry and scenes


@mathematics
def test_geometry_gives_the_criteria_numbers():
    """u, v against ``crosscheck.array`` (written separately), and the figures the criteria quote: finest fringe
    2.40 mas, coarsest 22.3 mas, first null 2.93 mas, 108 V2 and 72 closure phases (216 and 144 for the images)."""
    for family, n_v2, n_cp in (("binary_pipeline", 108, 72), ("star_pipeline", 108, 72), ("gaussian_field", 216, 144)):
        u, v, wavel = e2e.geometry(family)
        for k, ha in enumerate(e2e.HOUR_ANGLES_H[family]):
            other = array.snapshot_uv(e2e.STATIONS_ENU, ha, e2e.DEC_DEG, e2e.LATITUDE_DEG)
            # 1e-9 m: rounding only
            np.testing.assert_allclose(u[k], other[0], atol=1e-9)
            np.testing.assert_allclose(v[k], other[1], atol=1e-9)
        assert u.size * wavel.size == n_v2 and len(u) * len(e2e.TRIANGLES) * wavel.size == n_cp
    u, v, wavel = e2e.geometry("binary_pipeline")
    finest = wavel.min() / np.hypot(u, v).max() / MAS
    # the criteria quote three figures: half a unit of the last
    assert abs(finest - 2.40) < 0.005
    assert abs(e2e.box_half_width_mas() - 22.3) < 0.05
    assert abs(1.2197 * finest - 2.93) < 0.005


@mathematics
def test_binary_against_a_pixel_grid():
    u, v, wavel = e2e.geometry("binary_pipeline")
    step = 0.05
    east = north = step * np.arange(-200, 201)
    image = np.zeros((401, 401))
    image[200, 200] = 1.0
    image[200 - 46, 200 + 73] = 0.3  # north -2.30, east +3.65: both on the grid
    dv = np.abs(e2e.vis_binary(u, v, wavel, 3.65, -2.30, 0.3) - _grid_sum(u, v, wavel, image, east, north))
    assert dv.max() < 1e-12  # the same finite sum: rounding only


@pytest.mark.parametrize("law", [None, (0.4, 0.25), (0.9, -0.2)])
@mathematics
def test_disks_against_a_pixel_grid(law):
    """Uniform and quadratic limb-darkened disks against a direct sum on 2000 pixels across the diameter."""
    diam, n = 2.5, 2000
    u, v, wavel = e2e.geometry("star_pipeline")
    x = (np.arange(n) - (n - 1) / 2) * diam / n
    r2 = (x[None, :] ** 2 + x[:, None] ** 2) / (diam / 2) ** 2
    mu = np.sqrt(np.clip(1.0 - r2, 0.0, None))
    u1, u2 = law or (0.0, 0.0)
    image = np.where(r2 < 1.0, 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2, 0.0)
    model = (e2e.vis_uniform_disk(u, v, wavel, diam) if law is None
             else e2e.vis_limb_darkened(u, v, wavel, diam, u1, u2))
    error = np.abs(model - _grid_sum(u, v, wavel, image, x, x)).max()
    # the pixelised edge is the only error, of order (pixel / diameter)^1.5 ~ 1e-5; the two laws differ by > 1e-2
    record("max_dV", error)
    assert error < 1e-4


@mathematics
def test_pixel_scene_against_a_fine_grid_and_orientation():
    """The 16 x 16 pixels placed on a 0.5 mas grid, East towards column 0 and North towards row 0."""
    u, v, wavel = e2e.geometry("gaussian_field")
    image = np.random.default_rng(SEED).random((16, 16))
    fine = np.zeros((31, 31))
    fine[::2, ::2] = image[::-1, ::-1]  # ascending north and east
    x = 0.5 * np.arange(-15, 16)
    env = _grid_sum(u, v, wavel, fine, x, x)
    dv = np.abs(e2e.vis_star_image(u, v, wavel, image) - (1.0 + 0.5 * env) / 1.5)
    assert dv.max() < 1e-12  # rounding only
    corner = np.zeros((16, 16))
    corner[0, 0] = 1.0  # north-east corner
    values = e2e.image_parameters(corner)
    assert values["east_minus_west"] == 1.0 and values["north_minus_south"] == 1.0 and values["central_2p6_mas"] == 0.0


@mathematics
def test_image_prior_matches_the_criteria():
    """The prior standard deviations the criteria quote from their author's own 20000 draws (0.259, 0.260, 0.105)
    tie the covariance, the template and the three parameters to an independent implementation."""
    from crosscheck import noise_imaging  # here: at the top it would be stamped on every check in this file

    xi = np.random.default_rng(SEED).standard_normal((20000, 256))
    images = e2e.images_from_latents(xi)
    for name, expected in (("east_minus_west", 0.259), ("north_minus_south", 0.260), ("central_2p6_mas", 0.105)):
        std = e2e.image_parameters(images)[name].std()
        record(f"std_{name}", std)
        assert abs(std / expected - 1.0) < 0.03  # two sets of 20000 draws: 0.7 % per 1-sigma, so 3 % is 4 sigma
    # one image against the functions of the noise-scale check, to rounding
    eta = noise_imaging.field(e2e.IMAGE, xi[0])
    np.testing.assert_allclose(images[0], noise_imaging.brightness(e2e.IMAGE, eta), rtol=1e-10)


@statistics
def test_truths_follow_the_criteria():
    """2000 truths per arm: inside the stated ranges, and with the stated prior widths where the criteria give one."""
    rng = np.random.default_rng([SEED, 2])
    scene = {name: [e2e.SCENES[family](arm, rng)[0] for _ in range(2000)] for name, family, arm in (
        ("binary_pipeline", "binary_pipeline", "matched"), ("companion", "binary_pipeline", "realistic"),
        ("star_pipeline", "star_pipeline", "matched_uniform"), ("darkened", "star_pipeline", "realistic"))}
    get = {name: {key: np.array([t[key] for t in truths]) for key in truths[0]} for name, truths in scene.items()}
    # 2000 draws of a uniform variable: the standard deviation is good to 1 % (1 sigma), so 4 %
    for name, key, prior_std in (("binary_pipeline", "dra", 12.9), ("binary_pipeline", "ddec", 12.9), ("binary_pipeline", "ln_flux", 3.32),
                                 ("star_pipeline", "ln_diam_uniform", 0.449)):
        assert abs(get[name][key].std() / prior_std - 1.0) < 0.04, (name, key)
    half = e2e.box_half_width_mas()
    assert np.abs([get["binary_pipeline"]["dra"], get["binary_pipeline"]["ddec"]]).max() <= half
    for name, key, low, high in (
            ("binary_pipeline", "flux", 1e-5, 1.0), ("companion", "sep_mas", 2.4, 17.8), ("companion", "flux", 0.02, 0.5),
            ("star_pipeline", "diam_mas", 0.59, 2.78), ("darkened", "diam_mas", 1.17, 2.78), ("darkened", "q1", 0.03, 0.25),
            ("darkened", "q2", 0.2, 0.5)):
        values = get[name][key]
        assert low <= values.min() and values.max() <= high, (name, key)
        if key in ("flux", "diam_mas"):  # log-uniform
            values, low, high = np.log(values), np.log(low), np.log(high)
        # reaching both ends: 2000 uniform draws all miss 2 % of the range with probability 3e-18
        edge = 0.02 * (high - low)
        assert values.min() < low + edge and values.max() > high - edge, (name, key)
    c = get["companion"]
    np.testing.assert_allclose(c["dra"], c["sep_mas"] * np.sin(np.deg2rad(c["pa_deg"])))  # East of North
    np.testing.assert_allclose(c["ddec"], c["sep_mas"] * np.cos(np.deg2rad(c["pa_deg"])))


# ----------------------------------------------------------------------------------------------------- the file


@pytest.mark.parametrize("family", FAMILIES)
@standards
def test_file_read_back(family):
    truth, data = _clean(family, e2e.ARMS[family][0])
    with _open(e2e.to_oifits(data)) as h:
        h.verify("exception")
        for key in ("ORIGIN", "DATE", "DATE-OBS", "CONTENT", "TELESCOP", "INSTRUME", "OBSERVER", "OBJECT", "INSMODE"):
            assert key in h[0].header
        assert h[0].header["CONTENT"] == "OIFITS2"
        assert [x.name for x in h[1:]] == ["OI_TARGET", "OI_ARRAY", "OI_WAVELENGTH", "OI_VIS2", "OI_T3"]
        assert all(x.header["OI_REVN"] == 2 for x in h[1:])
        wavel = np.asarray(h["OI_WAVELENGTH"].data["EFF_WAVE"], float)
        np.testing.assert_array_equal(wavel, data["wavel"])
        v2, t3 = h["OI_VIS2"].data, h["OI_T3"].data
        xyz = h["OI_ARRAY"].data["STAXYZ"]
        # the stations keep their separations in the geocentric frame
        np.testing.assert_allclose(np.linalg.norm(xyz[1] - xyz[0]),
                                   np.linalg.norm(e2e.STATIONS_ENU[1] - e2e.STATIONS_ENU[0]), rtol=1e-12)
        np.testing.assert_array_equal(v2["UCOORD"], data["u"].ravel())
        np.testing.assert_array_equal(v2["VCOORD"], data["v"].ravel())
        np.testing.assert_array_equal(v2["VIS2DATA"], data["v2"].reshape(-1, 6))
        assert np.all(v2["VIS2ERR"] == 0.02) and np.all(t3["T3PHIERR"] == 1.0)
        assert np.all(np.isnan(t3["T3AMP"])) and not v2["FLAG"].any() and not t3["FLAG"].any()
        # each closure triangle is the legs ab, bc and the reverse of ac of the same MJD's baselines
        rows = {(m, *s): (u, v, x) for m, s, u, v, x in
                zip(v2["MJD"], v2["STA_INDEX"], v2["UCOORD"], v2["VCOORD"], v2["VIS2DATA"])}
        for row in t3:
            a, b, c = row["STA_INDEX"]
            ab, bc, ac = rows[row["MJD"], a, b], rows[row["MJD"], b, c], rows[row["MJD"], a, c]
            assert (row["U1COORD"], row["V1COORD"], row["U2COORD"], row["V2COORD"]) == (ab[0], ab[1], bc[0], bc[1])
            # 1e-9 m: rounding of the sum
            np.testing.assert_allclose([ab[0] + bc[0], ab[1] + bc[1]], ac[:2], atol=1e-9)


@pytest.mark.parametrize("family", FAMILIES)
@standards
def test_same_seed_same_file(family):
    for arm in e2e.ARMS[family]:
        first, again = (e2e.simulate(family, arm, 3, SEED) for _ in range(2))
        assert first == again
        other_case, other_seed = e2e.simulate(family, arm, 4, SEED), e2e.simulate(family, arm, 3, SEED + 1)
        assert first[1] != other_case[1] and first[1] != other_seed[1] and first[0] != other_case[0]


@pytest.mark.parametrize("family", FAMILIES)
@standards
def test_file_holds_no_truth(family):
    """Cases of different arms, numbers and seeds differ in VIS2DATA and T3PHI only: every header card and every
    other column is the same, so nothing about the truth, the seed or the arm is written."""
    files = [e2e.simulate(family, arm, case, seed)[1]
             for arm in e2e.ARMS[family] for case, seed in ((0, SEED), (7, SEED + 5))]
    with _open(files[0]) as first:
        for blob in files[1:]:
            with _open(blob) as other:
                assert len(other) == len(first)
                for a, b in zip(first, other):
                    assert a.header.tostring() == b.header.tostring()
                    for name in (a.columns.names if a.data is not None else []):
                        if name in ("VIS2DATA", "T3PHI"):
                            assert not np.array_equal(a.data[name], b.data[name])
                        else:
                            np.testing.assert_array_equal(a.data[name], b.data[name], err_msg=name)


@standards
def test_registered_seeds_are_refused(monkeypatch):
    for seed in (2026122501, 2026122502, 2026122504):
        for family in FAMILIES:
            with pytest.raises(ValueError, match="registered"):
                e2e.simulate(family, e2e.ARMS[family][0], 0, seed)
        # nor through draw: a bare generator, or the scored stream
        for key in (seed, [seed, 1, 0, 0]):
            with pytest.raises(ValueError, match="registered"):
                e2e.draw("binary_pipeline", "matched", np.random.default_rng(key))
    with pytest.raises(ValueError, match="registered seed"):
        e2e.simulate("binary_pipeline", "matched", 0, SEED, scored=True)
    # the flag's path, on a stand-in for the registered seed: stream 1, not the trial stream
    monkeypatch.setitem(e2e.REGISTERED_SEEDS, "binary_pipeline", SEED)
    with pytest.raises(ValueError, match="registered"):
        e2e.draw("binary_pipeline", "matched", np.random.default_rng([SEED, 1, 0, 0]))
    truth, _ = e2e.simulate("binary_pipeline", "matched", 0, SEED, scored=True)
    assert truth == e2e.draw("binary_pipeline", "matched", np.random.default_rng([SEED, 1, 0, 0]), scored=True)[0]
    assert truth != e2e.draw("binary_pipeline", "matched", np.random.default_rng([SEED, 2, 0, 0]))[0]


# ----------------------------------------------------------------------------------------------------- the noise


@statistics
def test_noise_has_the_stated_size():
    """V2 noise against 0.02, closure noise against the closed form ``sigma^2 T T^T / 3``."""
    d_v2, d_cp = [], []
    for case in range(300):
        _, noisy = e2e.draw("binary_pipeline", "matched", np.random.default_rng([SEED, 2, 0, case]))
        _, clean = _clean("binary_pipeline", "matched", case)
        d_v2.append(noisy["v2"] - clean["v2"])
        d_cp.append((noisy["cp"] - clean["cp"] + 180.0) % 360.0 - 180.0)
    d_v2 = np.concatenate(d_v2, axis=0)  # (frame, baseline, channel)
    d_cp = np.concatenate(d_cp, axis=0).transpose(0, 2, 1).reshape(-1, 4)  # one row per frame and channel
    # 32400 values: the standard deviation is good to 0.4 % and the mean to 0.02 / 180 (1 sigma); about 4 sigma
    assert abs(d_v2.std() / 0.02 - 1.0) < 0.016 and abs(d_v2.mean()) < 4.5e-4
    incidence = np.zeros((4, 6))
    for k, (ab, bc, ac) in enumerate(e2e.LEGS):
        incidence[k, [ab, bc, ac]] = 1.0, 1.0, -1.0
    closed = incidence @ incidence.T / 3.0  # deg^2
    measured = np.cov(d_cp, rowvar=False)
    record("max_dcov", np.abs(measured - closed).max())
    # 5400 rows: an element of the covariance is good to sqrt(2 / 5400) = 0.019 deg^2 (1 sigma); 0.08 is 4 sigma
    assert np.abs(measured - closed).max() < 0.08
    v2_cp = np.corrcoef(d_v2.transpose(0, 2, 1).reshape(-1, 6), d_cp, rowvar=False)[:6, 6:]
    assert np.abs(v2_cp).max() < 0.06  # independent: 1 / sqrt(5400) = 0.014 (1 sigma), 4 sigma


@pytest.mark.parametrize("family", ("binary_pipeline", "star_pipeline", "gaussian_field"))
@statistics
def test_gains(family):
    """Realistic arms: one gain of 1 % on |V| per telescope and frame, the same in every channel, none in closure
    phase; no gains in the matched arms."""
    arm = e2e.ARMS[family][1]
    gains = []
    for case in range(200):
        _, data = _clean(family, arm, case)
        g = data["gains"]
        gains.append(g)
        pair = np.stack([g[:, i] + g[:, j] for i, j in e2e.BASELINES], axis=1)[..., None]
        if case < 3:
            np.testing.assert_allclose(data["v2"] / np.abs(data["vis"]) ** 2, np.exp(2.0 * pair) * np.ones(6), rtol=1e-12)
            _, cp = e2e.observe(data["vis"])
            np.testing.assert_allclose((data["cp"] - cp + 180.0) % 360.0 - 180.0, 0.0, atol=1e-9)
    gains = np.concatenate(gains).ravel()
    # at least 2400 values: the standard deviation is good to 1.5 % (1 sigma)
    assert abs(gains.std() / 0.01 - 1.0) < 0.06 and abs(gains.mean()) < 8e-4
    assert _clean(family, e2e.ARMS[family][0])[1]["gains"] is None


# --------------------------------------------------------------------------------------------- the outside check


def _write(tmp_path, data):
    path = tmp_path / "case.fits"
    path.write_bytes(e2e.to_oifits(data))
    return path


def _data(family, vis_fn):
    u, v, wavel = e2e.geometry(family)
    v2, cp = e2e.observe(vis_fn(u, v, wavel))
    return {"u": u, "v": v, "wavel": wavel, "v2": v2, "cp": cp, "hour_angles_h": np.asarray(e2e.HOUR_ANGLES_H[family])}


@pytest.mark.external
@pmoired
def test_pmoired_binary(tmp_path):
    """East of North, companion-to-primary flux and the closure sign; mirrored East must fail."""
    path = _write(tmp_path, _data("binary_pipeline", lambda u, v, w: e2e.vis_binary(u, v, w, 3.0, 1.2, 0.2)))
    params = {"A,ud": 0.0, "A,f": 1.0, "B,ud": 0.0, "B,f": 0.2, "B,x": 3.0, "B,y": 1.2}
    dv2, dcp, cp_max = model_minus_data(path, params)
    record("max_dV2", dv2), record("max_dcp_deg", dcp)
    assert cp_max > 10 and dv2 < 1e-10 and dcp < 1e-8  # both analytic: rounding only
    assert model_minus_data(path, {**params, "B,x": -3.0})[1] > 10
    assert model_minus_data(path, {**params, "B,y": -1.2})[1] > 10


@pytest.mark.external
@pmoired
def test_pmoired_disks(tmp_path):
    diam, q1, q2 = 2.6, 0.22, 0.45
    path = _write(tmp_path, _data("star_pipeline", lambda u, v, w: e2e.vis_uniform_disk(u, v, w, diam)))
    dv2, dcp, _ = model_minus_data(path, {"ud": diam})
    assert dv2 < 1e-10 and dcp < 1e-8  # both analytic

    def darkened(a, b):
        u1, u2 = e2e.quadratic_from_kipping(a, b)
        return {"diam": diam, "profile": f"1 - ({u1})*(1-$MU) - ({u2})*(1-$MU)**2"}

    u1, u2 = e2e.quadratic_from_kipping(q1, q2)
    path = _write(tmp_path, _data("star_pipeline", lambda u, v, w: e2e.vis_limb_darkened(u, v, w, diam, u1, u2)))
    dv2, _, _ = model_minus_data(path, darkened(q1, q2), {"Nr": 3000})
    record("max_dV2", dv2)
    # PMOIRED integrates a sampled radial profile (error ~ Nr^-2 at the limb, where the law has a square-root edge)
    assert dv2 < 2e-5
    assert model_minus_data(path, darkened(q2, q1), {"Nr": 3000})[0] > 2e-3  # q1 and q2 swapped


@pytest.mark.external
@pmoired
def test_pmoired_image(tmp_path):
    """The star and the 256 pixels as 257 point components; mirrored East or North must fail."""
    image = e2e.images_from_latents(np.random.default_rng(SEED).standard_normal(256))
    path = _write(tmp_path, _data("gaussian_field", lambda u, v, w: e2e.vis_star_image(u, v, w, image)))
    east, north = e2e.pixel_positions()

    def params(sign_east, sign_north):
        out = {"S,ud": 0.0, "S,f": 1.0}
        for k, (f, x, y) in enumerate(zip(image.ravel(), east.ravel(), north.ravel())):
            out |= {f"p{k},ud": 0.0, f"p{k},f": 0.5 * f, f"p{k},x": sign_east * x, f"p{k},y": sign_north * y}
        return out

    dv2, dcp, cp_max = model_minus_data(path, params(1, 1))
    record("max_dV2", dv2), record("max_dcp_deg", dcp)
    assert cp_max > 5 and dv2 < 1e-10 and dcp < 1e-8  # both direct sums of points: rounding only
    assert model_minus_data(path, params(-1, 1))[1] > 2
    assert model_minus_data(path, params(1, -1))[1] > 2


# ------------------------------------------------------------------------------------------------ planted faults


def _results(family, n=40):
    rng = np.random.default_rng(SEED)
    arms = e2e.ARMS[family]
    out = {f"{arm}-{i:04d}": {"draws": {k: (0.1 * i + 0.01 * rng.standard_normal(500)).tolist()
                                        for k in e2e.prior_draws(family, 1, rng)}, "flags": [], "diam_mas": 1.0 + i,
                                  "diagnostics": {"checks": {"detection": "pass", "grid_edge": "warn"}}}
           for arm in arms for i in range(n)}
    out[f"{arms[0]}-9999"] = {"error": "crash"}
    return out


@pytest.mark.parametrize("family", FAMILIES)
@statistics
def test_planted_faults(family):
    before = _results(family)
    keep = _results(family)
    name = next(iter(before))
    for fault in e2e.FAULTS[family]:
        after = e2e.plant(fault, before, family=family)
        assert before == keep and set(after) == set(before) and after[f"{e2e.ARMS[family][0]}-9999"] == {"error": "crash"}
        assert after != before
        old, new = before[name]["draws"], after[name]["draws"]
        key = next(iter(old))
        if fault == "small_bars":
            np.testing.assert_allclose(np.std(new[key]) * 1.5, np.std(old[key]))
            np.testing.assert_allclose(np.mean(new[key]), np.mean(old[key]), atol=1e-12)
        elif fault == "east_flipped":
            flipped = e2e.EAST_PARAMETER[family]
            np.testing.assert_allclose(new[flipped], -np.asarray(old[flipped]))
            assert all(new[k] == old[k] for k in old if k != flipped)
        elif fault == "diameter_off":
            np.testing.assert_allclose(np.subtract(new[key], old[key]), np.log(1.2))
            assert after[name]["diam_mas"] == pytest.approx(1.2 * before[name]["diam_mas"])
        elif fault == "always_flagged":
            good = [r for r in after.values() if "draws" in r]
            assert all(r["flags"] and r["diagnostics"]["checks"]["detection"] == "fail" for r in good) and new == old
        elif fault == "shuffled":
            for case, result in after.items():
                if "draws" in result:
                    assert result != before[case]  # a single cycle per arm: nobody keeps their own
                    assert any(result == before[c] for c in before if c.split("-")[0] == case.split("-")[0])
        elif fault == "prior_only":
            assert all(set(r["diagnostics"]["checks"].values()) == {"pass"} for r in after.values() if "draws" in r)
            prior = e2e.prior_draws(family, 4000, np.random.default_rng(SEED + 1))
            for k in new:  # 500 draws: the width is good to a few per cent
                assert abs(np.std(new[k]) / prior[k].std() - 1.0) < 0.15
    with pytest.raises(ValueError):
        e2e.plant("diameter_off" if family != "star_pipeline" else "east_flipped", before, family=family)
