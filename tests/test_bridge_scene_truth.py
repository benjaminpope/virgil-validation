"""The scene definitions in ``virgil_bridge``, our only code that imports virgil.

Each ``Scene`` pairs our own truth (``crosscheck.sky`` and ``crosscheck.limb``) with the virgil model
fitted to it. If that pairing were wrong, every fit that uses a scene would be checking virgil against
a different object, so we check the pairing directly, with no fit and no noise: the scene's three
parameter tables name the same paths, the template holds ``scene.truth`` as constructed, and the
template with ``scene.truth`` applied through ``.set`` (the route ``fit_scene`` takes) gives the same
visibilities as the truth function. The scene's ``start`` is applied first and must move the
visibilities, so the restore to ``scene.truth`` is a real test.

This checks the pairing, not virgil. The truth side is ``crosscheck`` (closed forms and quadrature,
checked in ``tests/test_reference_limb.py`` and elsewhere); the scene fits, fitting helpers and the
``alma_*`` modules of ``virgil_bridge`` have their own checks.
"""

import numpy as np
import pytest

from evidence.plugin import record

import virgil_bridge as vb

pytestmark = pytest.mark.x64

TOL = 1e-12  # observed worst case ~1e-14 (the limb-darkened truth is a quadrature), 1e-12 leaves round-off headroom
WAVELS = (1.65e-6, 2.2e-6)


def _baselines():
    rng = np.random.default_rng(20261119)
    return rng.uniform(-100.0, 100.0, (2, 60))


@pytest.mark.validates("virgil_bridge", roots=["mathematics"], kind="reference", headline="max_abs_template_minus_truth")
def test_bridge_scene_templates_reproduce_their_truth_at_the_truth_parameters():
    """Every ``virgil_bridge`` scene (the four VLTI scenes, the limb-darkened scene and the four
    aperture-masking scenes) has matching ``truth``/``start``/``priors`` paths, a template that holds
    ``scene.truth``, and, after ``scene.start`` and then ``scene.truth`` are applied with ``.set``, a complex
    visibility equal to the ``crosscheck`` truth visibility to 1e-12, at two wavelengths (4.8 um for the
    masking scenes) and 60 random baselines."""
    u, v = _baselines()
    cases = [(f(), WAVELS) for f in vb.SCENES + vb.LIMB_SCENES] + [(s, (4.8e-6,)) for s in vb.masking_scenes()]
    worst = 0.0
    n = 0
    for scene, wavels in cases:
        assert set(scene.truth) == set(scene.start) == set(scene.priors), scene.name
        for path, value in scene.truth.items():
            held = np.asarray(scene.template.get(path), float)
            np.testing.assert_allclose(held, np.asarray(value, float), rtol=0, atol=1e-12, err_msg=f"{scene.name}:{path}")
        displaced = scene.template
        for path, value in scene.start.items():
            displaced = displaced.set(path, np.asarray(value, float))
        restored = displaced
        for path, value in scene.truth.items():
            restored = restored.set(path, np.asarray(value, float))
        for w in wavels:
            ww = np.full_like(u, w)
            want = np.asarray(scene.vis(u, v, ww), complex)
            moved = np.asarray(displaced.model(u, v, ww), complex)
            assert np.max(np.abs(moved - want)) > 1e-4, f"{scene.name}: scene.start does not move the visibilities"
            got = np.asarray(restored.model(u, v, ww), complex)
            worst = max(worst, float(np.max(np.abs(got - want))))
            n += 1
    assert n == 2 * 5 + 4
    record("max_abs_template_minus_truth", worst)
    assert worst < TOL


@pytest.mark.validates(
    "virgil_bridge", roots=["mathematics"], kind="reference", headline="min_per_parameter_visibility_shift"
)
def test_bridge_scene_truth_at_each_scene_own_baseline_scale_and_every_start_path_moves_it():
    """Each scene is also evaluated where it is resolved, and every path in ``scene.start`` is tested alone.

    The aperture-masking scenes scale their angular sizes up (an envelope FWHM of 160 mas, a rim of
    240 mas) for a pupil of a few metres at 4.8 um, so on the 100 m baselines above their extended
    components are resolved out (the visibility is the constant primary fraction) and only their flux
    paths are tested. Here the masking scenes use baselines 0.05 times those of the VLTI scenes (within
    +-5 m), so every component is resolved and sets the visibility. Then each ``(path, value)`` of
    ``scene.start`` is applied alone to the truth template and must move the visibilities by more than
    1e-4, so a ``.set`` of that path that did nothing would be caught; the truth template itself
    must still match ``scene.vis`` to 1e-12."""
    u0, v0 = _baselines()
    cases = [(f(), WAVELS, 1.0) for f in vb.SCENES + vb.LIMB_SCENES] + [(s, (4.8e-6,), 0.05) for s in vb.masking_scenes()]
    worst = 0.0
    smallest_shift = np.inf
    for scene, wavels, scale in cases:
        u, v = scale * u0, scale * v0
        for w in wavels:
            ww = np.full_like(u, w)
            want = np.asarray(scene.vis(u, v, ww), complex)
            worst = max(worst, float(np.max(np.abs(np.asarray(scene.template.model(u, v, ww), complex) - want))))
            for path, value in scene.start.items():
                moved = np.asarray(scene.template.set(path, np.asarray(value, float)).model(u, v, ww), complex)
                shift = float(np.max(np.abs(moved - want)))
                assert shift > 1e-4, f"{scene.name}: setting {path} alone does not move the visibilities ({shift:.2e})"
                smallest_shift = min(smallest_shift, shift)
    record("max_abs_template_minus_truth_at_scene_baselines", worst)
    record("min_per_parameter_visibility_shift", smallest_shift)
    assert worst < TOL
