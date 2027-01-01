"""VR-1 package V22 (core track): virgil's textbook-formula nodes against code other people wrote.

``design/external_equivalents.yml`` lists every ``formula`` node from V20 (``trust/node_kinds.json``)
with its disposition: matched and tested here, cited (a ``Source:`` line in its docstring), neither, or
extended track and not attempted. ``scripts/match_external.py`` produces the candidate table
mechanically; the first half of this file keeps the table honest, the second half is the comparisons.

Each mapping below was written from virgil's *documentation* (docstrings) and from the other package's
documentation, pinned on ``docs/method/external_equivalents.md``; never from virgil's source. Each
comparison has a wrong-mapping control that must fail:

* eht-imaging ``disk``, ``ring``, ``thick_ring``: sizes are diameters in radians (``ehtim_models_worker``).
* PMOIRED ``ud``, point components, ``ring`` with a radial ``profile`` formula and ``az ampN`` /
  ``az projangN`` harmonics: observables on a carrier OIFITS file (``external_bridge.pmoired_models``).
* ``astropy.modeling.models`` (root ``golden:astropy``, listed in trust/golden.yml: values from astropy, the registry has no astropy root) ``BlackBody`` (B_nu, converted to B_lambda), ``Gaussian1D`` (standard
  deviation, not FWHM) and ``Lorentz1D`` (FWHM).
"""

import importlib
import pathlib
import sys

import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import match_external as me  # noqa: E402

TABLE = yaml.safe_load((ROOT / "design" / "external_equivalents.yml").read_text())


# ------------------------------------------------------------------- the table is complete and honest


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_every_formula_node_has_a_disposition():
    nodes = me.formula_nodes(ROOT)
    assert len(nodes) == 42, "V20's sort changed: re-run scripts/match_external.py"
    assert set(TABLE["nodes"]) == set(nodes), (set(TABLE["nodes"]) ^ set(nodes))
    for node, row in TABLE["nodes"].items():
        assert row["disposition"] in TABLE["dispositions"], node
        assert row["track"] in ("core", "extended"), node
        assert (row["track"] == "extended") == (row["disposition"] == "extended, not attempted"), node
        if row["disposition"] == "matched":
            assert row["tests"] and row["package"] and row["conventions"], node
        if row["disposition"] in ("cited", "neither"):
            assert row["reason"], node


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_matched_nodes_name_tests_and_controls_that_exist():
    names = {n for n in dir(sys.modules[__name__]) if n.startswith("test_")}
    for node, row in TABLE["nodes"].items():
        if row["disposition"] != "matched":
            continue
        for t in row["tests"]:
            assert t in names, (node, t)
        assert any(t.endswith("_control") for t in row["tests"]), f"{node} has no wrong-mapping control"


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_cited_nodes_carry_a_source_line():
    """A cited node's reference (``reference`` in the table, a function in ``crosscheck``) has a `Source:`
    line in its docstring; no outside source, no citation."""

    from crosscheck import limb

    for node, row in TABLE["nodes"].items():
        if row["disposition"] != "cited":
            continue
        mod, func = row["reference"].rsplit(".", 1)
        assert mod == "crosscheck.limb", f"{node}: cited references live in crosscheck.limb"
        doc = getattr(limb, func).__doc__ or ""
        assert "Source:" in doc, f"{node}: the docstring of {row['reference']} has no Source: line"


@pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
def test_regex_table_matches_the_candidates_it_documents():
    cands = me.candidates(ROOT)
    for node, row in TABLE["nodes"].items():
        if row["disposition"] == "matched":
            assert cands[node]["rules"], f"{node} is matched but no regex row of the table finds it"
    # a name a row targets is matched; unrelated names and near misses are not
    assert me.match_rules(TABLE["rules"], "logmeanexp", "")[0]["id"] == "logmeanexp"
    assert me.match_rules(TABLE["rules"], "frobnicate", "Does nothing in particular.") == []
    # near misses: a name-only row ignores the docstring line; `ring` is a word, not a substring
    assert not [r for r in me.match_rules(TABLE["rules"], "smooth_field", "A gaussian field.") if r["id"] == "gaussian"]
    assert not me.match_rules(TABLE["rules"], "stringify", "Formatting helper.")


# --------------------------------------------------------------------------------- shared grids

MAS = np.pi / 180 / 3600 / 1000
RNG = np.random.default_rng(20261209)
# 300 baselines, 3-250 Mlambda (sub-mas to 70 mas), random directions
_Q = np.sort(RNG.uniform(3e5, 2.5e8, 300))
_A = RNG.uniform(0, 2 * np.pi, 300)
U, V = _Q * np.sin(_A), _Q * np.cos(_A)


def _vm():
    return importlib.import_module("virgil.models")


def _ehtim(shape, u, v, **kwargs):
    from external_bridge import _subprocess as sp

    if not sp.available("ehtim"):
        raise RuntimeError("eht-imaging is not installed: bash scripts/setup_external.sh ehtim")
    out = sp.run("ehtim", "ehtim_models_worker.py", {"shape": shape, "kwargs": kwargs, "u": list(u), "v": list(v)})
    return np.array(out["re"]) + 1j * np.array(out["im"])


def _virgil(fn, *args, **kwargs):
    return np.asarray(fn(U, V, *args, **kwargs))


# ---------------------------------------------------------------- eht-imaging: disk, ring, thick_ring


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.cvis_uniform_disk", roots=["ehtim"], headline="max_abs_dV")
@pytest.mark.parametrize("diam", [0.4, 3.0, 11.0])
def test_uniform_disk_vs_ehtim_disk(diam):
    from evidence.plugin import record

    ref = _ehtim("disk", U, V, F0=1.0, d=diam * MAS)  # ehtim: d is the diameter, radians
    got = _virgil(_vm().cvis_uniform_disk, diam)
    assert record("max_abs_dV", np.max(np.abs(got - ref))) < 1e-9


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.cvis_uniform_disk", roots=["ehtim"], kind="control")
def test_uniform_disk_vs_ehtim_disk_control():
    ref = _ehtim("disk", U, V, F0=1.0, d=3.0 * MAS)
    for wrong in (3.0 / 2, 3.0 * 2):  # the radius read as a diameter, and the reverse
        assert np.max(np.abs(_virgil(_vm().cvis_uniform_disk, wrong) - ref)) > 0.05


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.ThinRing", roots=["ehtim"], headline="max_abs_dV")
@pytest.mark.parametrize("radius,blur", [(2.0, None), (4.5, None), (4.5, 2.0)])
def test_thin_ring_vs_ehtim_ring(radius, blur):
    """ThinRing (radius, in a MultipoleDisk) against ehtim ``ring`` (diameter); with ``blur_fwhm``,
    against ``thick_ring`` (a thin ring convolved with a Gaussian of FWHM ``alpha``)."""
    from evidence.plugin import record

    vm = _vm()
    got = np.asarray(vm.MultipoleDisk(vm.ThinRing(radius), blur_fwhm=blur).model(U, V, 1.0))
    if blur is None:
        ref = _ehtim("ring", U, V, F0=1.0, d=2 * radius * MAS)
    else:
        ref = _ehtim("thick_ring", U, V, F0=1.0, d=2 * radius * MAS, alpha=blur * MAS)
    assert record("max_abs_dV", np.max(np.abs(got - ref))) < 1e-9


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.ThinRing", roots=["ehtim"], kind="control")
def test_thin_ring_vs_ehtim_thick_ring_control():
    """``alpha`` is a FWHM: virgil's ``blur_fwhm`` read as a standard deviation (times 2.3548, or divided by it)
    must disagree with ehtim's ``thick_ring``."""
    vm = _vm()
    radius, blur = 4.5, 2.0
    ref = _ehtim("thick_ring", U, V, F0=1.0, d=2 * radius * MAS, alpha=blur * MAS)
    for wrong in (blur * 2.3548, blur / 2.3548):
        got = np.asarray(vm.MultipoleDisk(vm.ThinRing(radius), blur_fwhm=wrong).model(U, V, 1.0))
        assert np.max(np.abs(got - ref)) > 0.05


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.ThinRing", roots=["ehtim"], kind="control")
def test_thin_ring_vs_ehtim_ring_control():
    vm = _vm()
    ref = _ehtim("ring", U, V, F0=1.0, d=2 * 4.5 * MAS)
    for wrong in (4.5 / 2, 4.5 * 2):  # radius and diameter confused
        got = np.asarray(vm.MultipoleDisk(vm.ThinRing(wrong)).model(U, V, 1.0))
        assert np.max(np.abs(got - ref)) > 0.05


# ---------------------------------------------------------------- PMOIRED on a carrier OIFITS file

UTS = np.array([[-9.925, -20.335], [14.887, 30.502], [44.915, 66.183], [103.306, 43.999]])


@pytest.fixture(scope="module")
def carrier(tmp_path_factory):
    """A VLTI-like file (4 UTs, 5 hour angles, 6 channels = 30 samples per baseline: PMOIRED's rings are
    exact only up to 30). Its values do not matter: both codes are evaluated at its uv samples."""
    from crosscheck import simulate

    path = tmp_path_factory.mktemp("v22") / "carrier.fits"
    simulate.observe(
        path, lambda u, v, w: np.ones(np.broadcast(u, v, w).shape, complex), UTS,
        hour_angles_h=np.linspace(-3, 3, 5), wavelengths=np.linspace(1.5e-6, 2.4e-6, 6),
        dec_deg=-50.0, sigma_v2=0.01, sigma_cp_deg=0.5,
    )
    return path


def _pmoired(path, params, setup=None):
    importlib.import_module("pmoired")  # the `external` extra; the tests need it
    from external_bridge.pmoired_models import model_samples

    return model_samples(path, params, setup)


def _vis_at(fn, s):
    """V^2 and closure phase (deg) of a virgil complex-visibility function ``fn(u, v)`` (wavelengths) at
    the uv samples PMOIRED used (``u``, ``v`` in m/um, i.e. 1e6 wavelengths)."""
    M = 1e6
    v2 = np.abs(np.asarray(fn(s["u"] * M, s["v"] * M))) ** 2
    t3 = (np.asarray(fn(s["u1"] * M, s["v1"] * M)) * np.asarray(fn(s["u2"] * M, s["v2_"] * M))
          * np.conj(np.asarray(fn((s["u1"] + s["u2"]) * M, (s["v1"] + s["v2_"]) * M))))
    return v2, np.rad2deg(np.angle(t3))


def _dcp(cp, s):
    return np.max(np.abs((cp - s["t3phi"] + 180.0) % 360.0 - 180.0))


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.cvis_uniform_disk", roots=["pmoired"], headline="max_abs_dV2")
def test_uniform_disk_vs_pmoired_ud(carrier):
    from evidence.plugin import record

    s = _pmoired(carrier, {"A,ud": 3.0, "A,f": 1.0, "A,x": 0.0, "A,y": 0.0})
    v2, _ = _vis_at(lambda u, v: _vm().cvis_uniform_disk(u, v, 3.0), s)
    assert record("max_abs_dV2", np.max(np.abs(v2 - s["v2"]))) < 1e-6  # PMOIRED's Bessel is numerical


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.cvis_uniform_disk", roots=["pmoired"], kind="control")
def test_uniform_disk_vs_pmoired_ud_control(carrier):
    s = _pmoired(carrier, {"A,ud": 3.0, "A,f": 1.0, "A,x": 0.0, "A,y": 0.0})
    for wrong in (1.5, 6.0):
        v2, _ = _vis_at(lambda u, v: _vm().cvis_uniform_disk(u, v, wrong), s)
        assert np.max(np.abs(v2 - s["v2"])) > 0.01


def _pm_point(name, flux, x, y):
    return {f"{name},ud": 0.0, f"{name},f": flux, f"{name},x": x, f"{name},y": y}


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.cvis_binary", roots=["pmoired"], headline="max_abs_dV2")
def test_binary_vs_pmoired_points(carrier):
    """cvis_binary (dra East, ddec North, flux ratio) against two PMOIRED point components (``x`` East,
    ``y`` North in the same sense, ``f`` the flux)."""
    from evidence.plugin import record

    dra, ddec, f = 4.97, -3.36, 0.3
    s = _pmoired(carrier, {**_pm_point("A", 1.0, 0.0, 0.0), **_pm_point("B", f, dra, ddec)})
    v2, cp = _vis_at(lambda u, v: _vm().cvis_binary(u, v, dra, ddec, f), s)
    assert np.max(np.abs(s["t3phi"])) > 5, "the file is sensitive to closure phase"
    assert record("max_abs_dV2", np.max(np.abs(v2 - s["v2"]))) < 1e-10
    assert record("max_abs_dCP_deg", _dcp(cp, s)) < 1e-7


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.cvis_binary", roots=["pmoired"], kind="control")
def test_binary_vs_pmoired_points_control(carrier):
    dra, ddec, f = 4.97, -3.36, 0.3
    s = _pmoired(carrier, {**_pm_point("A", 1.0, 0.0, 0.0), **_pm_point("B", f, dra, ddec)})
    for a, b, g in ((ddec, dra, f), (-dra, -ddec, f), (dra, ddec, 1.0 / f)):  # E/N swapped, flipped, flux inverted
        v2, cp = _vis_at(lambda u, v: _vm().cvis_binary(u, v, a, b, g), s)
        assert _dcp(cp, s) > 5 or np.max(np.abs(v2 - s["v2"])) > 0.01, (a, b, g)


def _pm_annulus(r_in, r_out, index):
    # diamin/diamout: diameters; the radial profile is a formula in $R (the radius, mas)
    return {"A,diamin": 2 * r_in, "A,diamout": 2 * r_out, "A,profile": f"$R**{index}",
            "A,f": 1.0, "A,x": 0.0, "A,y": 0.0}


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.RadialPowerLaw", roots=["pmoired"], headline="max_abs_dV2")
@pytest.mark.parametrize("index", [0.0, -1.0, 2.0])
def test_radial_power_law_vs_pmoired_annulus(carrier, index):
    """RadialPowerLaw(r_in, r_out, index) in a MultipoleDisk against PMOIRED's ring from ``diamin`` to
    ``diamout`` with profile ``$R**index``; PMOIRED integrates on ``Nr`` radial nodes, set to 3000."""
    from evidence.plugin import record

    vm = _vm()
    s = _pmoired(carrier, _pm_annulus(2.0, 5.0, index), {"Nr": 3000})
    disk = vm.MultipoleDisk(vm.RadialPowerLaw(2.0, 5.0, index), n_r=128)
    v2, _ = _vis_at(lambda u, v: disk.model(u, v, 1.0), s)
    assert record("max_abs_dV2", np.max(np.abs(v2 - s["v2"]))) < 1e-6


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.RadialPowerLaw", roots=["pmoired"], kind="control")
def test_radial_power_law_vs_pmoired_annulus_control(carrier):
    vm = _vm()
    s = _pmoired(carrier, _pm_annulus(2.0, 5.0, -1.0), {"Nr": 3000})
    for index in (1.0, 0.0):  # the sign of the index flipped, and ignored
        disk = vm.MultipoleDisk(vm.RadialPowerLaw(2.0, 5.0, index), n_r=128)
        v2, _ = _vis_at(lambda u, v: disk.model(u, v, 1.0), s)
        assert np.max(np.abs(v2 - s["v2"])) > 1e-3


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.ThinRing", roots=["pmoired"], headline="max_abs_dV2")
def test_thin_ring_vs_pmoired_thin_ring(carrier):
    """PMOIRED's thinnest ring is ``thick`` = 1e-5 of the diameter, so the comparison is good to ~4e-6."""
    from evidence.plugin import record

    vm = _vm()
    s = _pmoired(carrier, {"A,diam": 8.0, "A,thick": 1e-5, "A,f": 1.0, "A,x": 0.0, "A,y": 0.0})
    disk = vm.MultipoleDisk(vm.ThinRing(4.0))
    v2, _ = _vis_at(lambda u, v: disk.model(u, v, 1.0), s)
    assert record("max_abs_dV2", np.max(np.abs(v2 - s["v2"]))) < 1e-5


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.ThinRing", roots=["pmoired"], kind="control")
def test_thin_ring_vs_pmoired_thin_ring_control(carrier):
    vm = _vm()
    s = _pmoired(carrier, {"A,diam": 8.0, "A,thick": 1e-5, "A,f": 1.0, "A,x": 0.0, "A,y": 0.0})
    for radius in (2.0, 8.0):  # radius and diameter confused
        disk = vm.MultipoleDisk(vm.ThinRing(radius))
        v2, _ = _vis_at(lambda u, v: disk.model(u, v, 1.0), s)
        assert np.max(np.abs(v2 - s["v2"])) > 0.01


_HARMONICS = [(1, 0.5, 40.0), (2, 0.4, 25.0), (3, 0.3, 10.0)]


def _sensitive(m, amp, phi, s):
    """The case can tell the sense of ``phi`` apart: closure phases are large (m = 1, 3), or V^2 differs
    between +phi and -phi by more than 0.005 (m = 2, whose closure phases are 0 or 180 degrees)."""
    if m != 2:
        return np.max(np.abs(s["t3phi"])) > 100
    v2_plus, _ = _vis_at(_modulated(m, amp, phi), s)
    v2_minus, _ = _vis_at(_modulated(m, amp, -phi), s)
    return np.max(np.abs(v2_plus - v2_minus)) > 0.005


def _dirac_ring(u, v, r0, az_amps, az_phis):
    """Thin azimuthally modulated ring at spatial frequencies in cycles/rad.

    virgil 0.5 removes ``cvis_radial_dirac_delta_modulated``; its replacement takes u, v in metres,
    so it is evaluated at a wavelength of 1 m.
    """
    vm = _vm()
    if hasattr(vm, "cvis_radial_dirac_delta_modulated"):
        return vm.cvis_radial_dirac_delta_modulated(u, v, r0, az_amps, az_phis)
    rim = vm.ModulatedGaussianRim(diam=2 * r0, fwhm=0, inc=0, pa=0, az_amps=az_amps, az_pas=az_phis)
    return rim.model(u, v, 1.0)


def _modulated(m, amp, phi):
    amps, phis = np.zeros(m), np.zeros(m)
    amps[-1], phis[-1] = amp, phi
    return lambda u, v: _dirac_ring(u, v, 4.0, amps, phis)


def _pm_modulated(m, amp, phi):
    return {"A,diam": 8.0, "A,thick": 1e-5, "A,f": 1.0, "A,x": 0.0, "A,y": 0.0,
            f"A,az amp{m}": amp, f"A,az projang{m}": phi}


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.cvis_radial_dirac_delta_modulated", roots=["pmoired"], headline="max_abs_dV2")
@pytest.mark.parametrize("m,amp,phi", _HARMONICS)
def test_modulated_ring_vs_pmoired_az_harmonics(carrier, m, amp, phi):
    """The m-th harmonic of amplitude ``amp`` and phase ``phi`` (degrees, North through East) against
    PMOIRED's ``az amp<m>`` and ``az projang<m>`` on its thinnest ring. Closure phases are the test of
    the sense of ``phi`` for m = 1 and 3; for m = 2 V^2 also differs between +phi and -phi (guard below)."""
    from evidence.plugin import record

    s = _pmoired(carrier, _pm_modulated(m, amp, phi), {"Nr": 10})
    v2, cp = _vis_at(_modulated(m, amp, phi), s)
    assert _sensitive(m, amp, phi, s)
    assert record("max_abs_dV2", np.max(np.abs(v2 - s["v2"]))) < 1e-5
    assert record("max_abs_dCP_deg", _dcp(cp, s)) < 0.05


@pytest.mark.x64
@pytest.mark.external
@pytest.mark.validates("virgil.models.cvis_radial_dirac_delta_modulated", roots=["pmoired"], kind="control")
@pytest.mark.parametrize("m,amp,phi", _HARMONICS)
def test_modulated_ring_vs_pmoired_az_harmonics_control(carrier, m, amp, phi):
    s = _pmoired(carrier, _pm_modulated(m, amp, phi), {"Nr": 10})
    v2, cp = _vis_at(_modulated(m, amp, -phi), s)  # the sense of the phase reversed (East through North)
    assert np.max(np.abs(v2 - s["v2"])) > 0.005 or _dcp(cp, s) > 5


# ------------------------------------------------------------------------------- astropy.modeling

WL = np.linspace(1.2e-6, 4.6e-6, 400)


def _record_astropy_version():
    """astropy is not pinned in this repository, so the version that produced the reference values goes into
    the evidence: recorded as major + minor / 100 (8.01 for 8.1), the patch level is dropped."""
    from evidence.plugin import record

    import astropy

    major, minor = (int(x) for x in astropy.__version__.split(".")[:2])
    return record("astropy_version", major + minor / 100)


@pytest.mark.x64
@pytest.mark.validates("virgil.spectra.BlackBody", roots=["golden:astropy"], headline="max_rel_diff")
@pytest.mark.parametrize("T,wavel0", [(1500.0, 1.65e-6), (5800.0, 2.2e-6), (400.0, 3.8e-6)])
def test_blackbody_vs_astropy(T, wavel0):
    """virgil: ``ratio * B_lambda(T, lambda) / B_lambda(T, wavel0)``. astropy's BlackBody returns B_nu;
    B_lambda follows from ``spectral_density`` (B_lambda = B_nu c / lambda^2)."""
    from evidence.plugin import record

    _record_astropy_version()

    u = importlib.import_module("astropy.units")
    models = importlib.import_module("astropy.modeling.models")
    bb = models.BlackBody(temperature=T * u.K)
    unit = u.erg / u.s / u.cm**2 / u.AA / u.sr

    def b_lambda(w):
        w = np.atleast_1d(w) * u.m
        return bb(w).to(unit, u.spectral_density(w)).value

    ref = 0.2 * b_lambda(WL) / b_lambda(wavel0)[0]
    got = np.asarray(importlib.import_module("virgil.spectra").BlackBody(0.2, T, wavel0=wavel0)(WL))
    assert record("max_rel_diff", np.max(np.abs(got / ref - 1))) < 5e-8  # virgil carries hc/k to ~10 digits


@pytest.mark.x64
@pytest.mark.validates("virgil.spectra.BlackBody", roots=["golden:astropy"], kind="control")
def test_blackbody_vs_astropy_control():
    u = importlib.import_module("astropy.units")
    models = importlib.import_module("astropy.modeling.models")
    T, wavel0 = 1500.0, 1.65e-6
    bb = models.BlackBody(temperature=T * u.K)
    b_nu = lambda w: bb(np.atleast_1d(w) * u.m).value  # noqa: E731 - B_nu, the wrong density
    ref_nu = 0.2 * b_nu(WL) / b_nu(wavel0)[0]
    got = np.asarray(importlib.import_module("virgil.spectra").BlackBody(0.2, T, wavel0=wavel0)(WL))
    assert np.max(np.abs(got / ref_nu - 1)) > 0.5  # F_nu and F_lambda ratios differ by (lambda/lambda0)^2


_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


@pytest.mark.x64
@pytest.mark.validates("virgil.spectra.GaussianLine", roots=["golden:astropy"], headline="max_abs_diff")
def test_gaussian_line_vs_astropy_gaussian1d():
    """virgil's FWHM against astropy ``Gaussian1D(amplitude, mean, stddev)``, stddev = fwhm / 2.3548."""
    from evidence.plugin import record

    _record_astropy_version()

    models = importlib.import_module("astropy.modeling.models")
    line, fwhm = 2.1661e-6, 3.0e-8
    w = np.linspace(line - 5 * fwhm, line + 5 * fwhm, 501)
    ref = models.Gaussian1D(amplitude=0.7, mean=line, stddev=fwhm * _FWHM_TO_SIGMA)(w)
    got = np.asarray(importlib.import_module("virgil.spectra").GaussianLine(0.7, line, fwhm)(w))
    assert record("max_abs_diff", np.max(np.abs(got - ref))) < 1e-12


@pytest.mark.x64
@pytest.mark.validates("virgil.spectra.GaussianLine", roots=["golden:astropy"], kind="control")
def test_gaussian_line_vs_astropy_gaussian1d_control():
    models = importlib.import_module("astropy.modeling.models")
    line, fwhm = 2.1661e-6, 3.0e-8
    w = np.linspace(line - 5 * fwhm, line + 5 * fwhm, 501)
    got = np.asarray(importlib.import_module("virgil.spectra").GaussianLine(0.7, line, fwhm)(w))
    wrong = models.Gaussian1D(amplitude=0.7, mean=line, stddev=fwhm)(w)  # FWHM read as sigma
    assert np.max(np.abs(got - wrong)) > 0.1


@pytest.mark.x64
@pytest.mark.validates("virgil.spectra.LorentzianLine", roots=["golden:astropy"], headline="max_abs_diff")
def test_lorentzian_line_vs_astropy_lorentz1d():
    """virgil's FWHM against astropy ``Lorentz1D(amplitude, x_0, fwhm)``."""
    from evidence.plugin import record

    _record_astropy_version()

    models = importlib.import_module("astropy.modeling.models")
    line, fwhm = 2.1661e-6, 1.0e-8
    w = np.linspace(line - 50 * fwhm, line + 50 * fwhm, 1001)
    ref = models.Lorentz1D(amplitude=0.4, x_0=line, fwhm=fwhm)(w)
    got = np.asarray(importlib.import_module("virgil.spectra").LorentzianLine(0.4, line, fwhm)(w))
    assert record("max_abs_diff", np.max(np.abs(got - ref))) < 1e-12


@pytest.mark.x64
@pytest.mark.validates("virgil.spectra.LorentzianLine", roots=["golden:astropy"], kind="control")
def test_lorentzian_line_vs_astropy_lorentz1d_control():
    models = importlib.import_module("astropy.modeling.models")
    line, fwhm = 2.1661e-6, 1.0e-8
    w = np.linspace(line - 50 * fwhm, line + 50 * fwhm, 1001)
    got = np.asarray(importlib.import_module("virgil.spectra").LorentzianLine(0.4, line, fwhm)(w))
    wrong = models.Lorentz1D(amplitude=0.4, x_0=line, fwhm=2 * fwhm)(w)  # the HWHM passed as the FWHM
    assert np.max(np.abs(got - wrong)) > 0.05
