"""scripts/postagb_imaging.py: the pinned azimuthal length (--length-theta) and the core-halo GP mean (--mean core-halo)."""

import pathlib
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
try:
    import postagb_imaging as P  # noqa: E402
except ImportError:
    P = None
pytestmark = [
    pytest.mark.skipif(P is None, reason="needs virgil main (MultipoleField) and virgil-vlti (install the postagb extra)"),
    pytest.mark.validates("evidence", roots=["mathematics"], kind="guard"),
]


def _parts(fn):
    return lambda f, d: dict(log_z=fn(f, d), chi2_sum=0.0, log_norm=0.0, z2=0.0, logdet=0.0, n_eff=1.0)


def _run_cells(monkeypatch, length_theta, m_max=8):
    def fake_fit(scene, priors, data, init=None, progress=None, **kw):
        info = dict(steps=1, stop="gtol", converged=True, loss=0.0, grad_norm=0.0, chi2_red=1.0)
        return types.SimpleNamespace(info=info, model=None, vals=scene)

    monkeypatch.setattr(P, "fit", fake_fit)
    monkeypatch.setattr(P, "evidence_parts", _parts(lambda f, d: -f.vals[2]))  # prefers the SHORTEST l_theta: an edge pick unless pinned
    monkeypatch.setattr(P, "polar_scene_fn", lambda *a: (lambda sg, lr, lt: (lr, sg, lt)))
    monkeypatch.setattr(P, "image_priors", lambda sc: {})
    monkeypatch.setattr(P, "compare_beam", lambda d: types.SimpleNamespace(minor_mas=1.0))
    args = types.SimpleNamespace(smoke=False, length_theta=length_theta)
    return P.polar_cells({}, None, types.SimpleNamespace(pixel_scale_mas=0.25), None, {}, None, args, {}, 1.0, m_max=m_max)


def test_length_theta_pins_the_azimuthal_axis_and_is_never_extended(monkeypatch):
    _, axes, best, _, extended = _run_cells(monkeypatch, (0.5,))
    assert axes[1] == [0.5] and best[1] == 0.5
    assert not [e for e in extended if e[0] == 1]
    _, axes, best, _, _ = _run_cells(monkeypatch, (0.25, 0.5))
    assert axes[1] == [0.25, 0.5] and best[1] == 0.25  # a short list: the evidence picks within it, with no lower extension


def test_without_length_theta_the_grid_is_unchanged(monkeypatch):
    _, axes, _, _, _ = _run_cells(monkeypatch, None)
    assert axes[1][:5] == list(P.POLAR_LT_UNCAPPED)[:5] and min(axes[1]) <= 0.125


def test_length_theta_is_tagged_validated_and_gp_polar_only():
    base = dict(target="AI_Sco", stage="image", strategy="gp-polar", noise="current", binary="paper", white=None, geometry=None,
                hole_scale=None, companion=None, companion_start=None, companion_box=None, min_length_r=None, m_max=None,
                n_theta=P.POLAR_N_THETA, report_corner=False, polar_rmax=None, fstar="free", fstar_night=False, binary_v_sigma=None,
                inject=None, inject_noise=None, inject_fstar_sine=None, seed=0, drop_nights=None)
    ns = lambda **kw: types.SimpleNamespace(**(base | kw))  # noqa: E731
    assert P.option_suffix(ns()) == ""
    assert P.option_suffix(ns(length_theta=(0.5,))) == "_lt0.5"
    assert P.option_suffix(ns(length_theta=(0.25, 0.5))) == "_lt0.25-0.5"
    P.check_options(ns(length_theta=(0.5,), m_max=8))
    for bad in (dict(length_theta=(0.0,)), dict(length_theta=(-1.0,)), dict(length_theta=(0.5,), strategy="mem")):
        with pytest.raises(SystemExit):
            P.check_options(ns(**bad))


def test_core_halo_env_has_the_summed_flux_and_is_more_concentrated_than_one_gaussian():
    scale, n = 0.5, 96
    env = P.core_halo_env([(0.02, 1.0), (0.10, 8.0)], n, scale)
    b = np.asarray(env.brightness)
    assert float(np.asarray(env.flux)) == pytest.approx(0.12) and b.sum() == pytest.approx(1.0, rel=1e-3)
    yy, xx = np.indices(b.shape)
    r = np.hypot(yy - n // 2, xx - n // 2) * scale  # the Gaussians are centred on a pixel as the start image's is
    assert abs(np.unravel_index(b.argmax(), b.shape)[0] - n // 2) <= 1
    core = b[r < 2.0].sum()
    one = np.asarray(P.core_halo_env([(0.12, 8.0)], n, scale).brightness)[r < 2.0].sum()
    assert core > 5 * one  # 1/6 of the light sits in the core Gaussian


def test_core_halo_fit_recovers_a_compact_core_and_a_halo():
    import jax
    from virgil.coverage import ami_grid_record
    from virgil.oidata import OIData

    scene = P.System(star=P.PointSource(), core=P.GaussianDisk(2.0, flux=0.15), halo=P.GaussianDisk(12.0, flux=0.25))
    data = OIData(ami_grid_record(pitch_m=0.5)).with_model(scene, key=jax.random.PRNGKey(3))
    (f1, s1), (f2, s2) = P.core_halo_components(data)
    assert s1 < s2 and f1 > 0 and f2 > 0
    assert f1 + f2 == pytest.approx(0.40, rel=0.5)


def test_hole_beams_sets_the_hole_radius_in_beams_and_zeroes_the_support(monkeypatch):
    monkeypatch.setattr(P, "compare_beam", lambda d: types.SimpleNamespace(minor_mas=1.2))
    env = types.SimpleNamespace(log_brightness=np.zeros((41, 41)), pixel_scale_mas=0.3, support=None)
    cfg = dict(ud_fix=0.1, hole_mas=0.37, mask_mas=6.0)
    _, r0 = P.hole_mask(cfg, env, None)
    assert r0 == pytest.approx(0.37)
    for f in (0.5, 1.0):
        mask, r = P.hole_mask(cfg | dict(hole_beams=f), env, None)
        assert r == pytest.approx(f * 1.2)
        yy, xx = np.mgrid[:41, :41]
        rad = np.hypot(xx - 20, yy - 20) * 0.3
        assert not mask[rad <= r - 0.3].any() and mask[(rad > r + 0.3) & (rad < 5.5)].all()


def test_hole_beams_option_is_tagged_and_validated():
    base = dict(target="PS_Gem", stage="image", strategy="gp-polar", noise="current", binary="paper", white=None, geometry=None,
                hole_scale=None, companion=None, companion_start=None, companion_box=None, min_length_r=None, m_max=None,
                n_theta=P.POLAR_N_THETA, report_corner=False, polar_rmax=None, fstar="free", fstar_night=False, binary_v_sigma=None,
                inject=None, inject_noise=None, inject_fstar_sine=None, seed=0, drop_nights=None)
    ns = lambda **kw: types.SimpleNamespace(**(base | kw))  # noqa: E731
    assert P.option_suffix(ns(hole_beams=0.5)) == "_holeb0.5"
    P.check_options(ns(hole_beams=1.0, m_max=8))
    for bad in (dict(hole_beams=0.0), dict(hole_beams=1.0, hole_scale=0.5)):
        with pytest.raises(SystemExit):
            P.check_options(ns(**bad))


def test_ncc_outside_masks_the_core_out_of_both_images():
    n = 33
    yy, xx = np.mgrid[:n, :n]
    rad = np.hypot(xx - 16, yy - 16) * 0.5
    ring = np.exp(-0.5 * ((rad - 5.0) / 1.0) ** 2)
    a, b = ring + 50.0 * (rad < 1.0), ring + 50.0 * (rad < 1.0) * (xx > 16)  # same ring, a core that differs only inside 1 mas
    mask = rad < 8.0
    out = P.ncc_outside(a, b, mask, rad, (0.5, 1.0), 1.5)  # beam 1.5 mas: 0.75 and 1.5 mas
    assert P.ncc(a, b, mask) < 0.9 and out[1.0] > 0.999 and out[0.5] > 0.999
