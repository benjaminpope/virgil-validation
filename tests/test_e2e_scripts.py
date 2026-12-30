"""The committed end-to-end criteria and the scripts that carry them out (``design/e2e``, ``scripts/e2e_*.py``).

No virgil fit is run. The rehearsal takes the counts, limits and faults of each criteria file with a stand-in fit that is
exactly calibrated; the small functions of the fit scripts are checked against hand-made cases and the simulator."""

import importlib.util
import json
import pathlib

import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
FAMILIES = ("binary_pipeline", "star_pipeline", "gaussian_field")
TRIAL_SEED = 111111

pytestmark = pytest.mark.validates("evidence", roots=["mathematics", "statistics"], kind="guard")


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def criteria(family):
    return yaml.safe_load((ROOT / "design" / "e2e" / f"{family}.yml").read_text())


@pytest.mark.parametrize("family", FAMILIES)
def test_the_committed_criteria_pass_a_perfect_fit_and_catch_every_fault(family):
    from crosscheck import sealed

    cli, crit = script("e2e_sealed"), criteria(family)
    found = sealed.rehearse(ROOT / "design" / "e2e" / f"{family}.yml", cli.simulator(family, False), TRIAL_SEED,
                            faults=cli.faults(crit), suffix=cli.SUFFIX)
    assert found["passed"], {arm: result["reasons"] for arm, result in found["arms"].items()}
    assert set(found["faults"]) == set(crit["faults"])
    assert all(fault["caught"] is True for fault in found["faults"].values())


@pytest.mark.parametrize("family", FAMILIES)
def test_every_scored_arm_limits_its_flags_and_its_wide_cases(family):
    """Fits that fail the pipeline's own checks are flags, not failed fits: an arm without a limit would pass them all."""
    crit = criteria(family)
    for arm in (spec for spec in crit["arms"].values() if isinstance(spec, dict)):
        limited = arm.get("max_flag_rate", crit.get("max_flag_rate")) is not None
        assert limited or (arm.get("ranks_on") == "unflagged" and arm["min_unflagged"] > 0)
        assert crit["max_wide_rate"] < 1


def test_fit_commands_carry_the_registered_settings():
    cli = script("e2e_sealed")
    commands = {family: cli.fit_commands(criteria(family)) for family in FAMILIES}

    def settings(family, arm):
        command = commands[family][arm]
        assert pathlib.Path(command[1]) == ROOT / "scripts" / f"e2e_fit_{family}.py"
        return json.loads(command[command.index("--settings") + 1])

    assert set(commands["binary_pipeline"]) == {"matched", "realistic"}
    assert set(commands["gaussian_field"]) == {"matched", "realistic"}  # not the prose among the arms
    for arm in ("matched", "realistic"):
        assert settings("binary_pipeline", arm) == {"n_null": 43, "detection_sigma": 2.0}
        assert settings("gaussian_field", arm) == {"sigma": 1.0, "length_mas": 2.0, "order": 2, "env_flux": 0.5,
                                                   "warmup": 500, "samples": 500, "chains": 4}
    assert settings("star_pipeline", "matched_uniform") == {"diam_range_mas": [0.59, 2.78]}
    assert settings("star_pipeline", "realistic") == {}
    # the rival-peak check belongs to the matched binary arm alone
    asked = {(family, arm) for family in FAMILIES for arm, command in commands[family].items() if "--rival-peak" in command}
    assert asked == {("binary_pipeline", "matched")}


def test_the_image_fractions_of_the_fit_are_those_of_the_truth():
    """Written twice, in the fit script and in the simulator; random images have no symmetry to hide a flip."""
    from crosscheck import e2e_simulate

    images = np.random.default_rng(TRIAL_SEED).random((5, 16, 16)) ** 4
    ours, theirs = script("e2e_fit_gaussian_field").fractions(images), e2e_simulate.image_parameters(images)
    assert set(ours) == set(theirs) == set(criteria("gaussian_field")["parameters"])
    for name in theirs:
        np.testing.assert_allclose(ours[name], theirs[name], rtol=0, atol=1e-13)  # the same sums: rounding only


def search_map(*peaks, hole=False):
    """A search map on a 0.3 mas grid with Gaussian peaks ``(dra, ddec, height)`` 0.45 mas wide, zero elsewhere."""
    dra, ddec = 0.3 * np.arange(-30, 31), 0.3 * np.arange(-25, 26)  # not square: a transposed map would be refused
    chi2 = np.zeros((dra.size, ddec.size))
    for x, y, height in peaks:
        r2 = (dra[:, None] - x) ** 2 + (ddec[None, :] - y) ** 2
        chi2 = np.maximum(chi2, np.where(r2 < 2.0**2, height * np.exp(-0.5 * r2 / 0.45**2), 0.0))
    if hole:
        chi2[3, 4] = np.nan
    return {"axes": {"dra": dra, "ddec": ddec}, "delta_chi2": chi2}


@pytest.mark.parametrize("peaks,hole,status", [
    ([(3.0, -1.5, 100.0)], False, "pass"),  # one peak on a plateau of zeros
    ([(3.0, -1.5, 5.0)], False, "pass"),  # so weak that the zeros lie within 12 of it
    ([(3.0, -1.5, 100.0), (-3.0, 1.5, 89.0)], False, "warn"),  # a rival 11 below
    ([(3.0, -1.5, 100.0), (-3.0, 1.5, 87.0)], False, "pass"),  # 13 below: beyond the limit
    ([(3.0, -1.5, 100.0), (3.9, -1.5, 95.0)], False, "pass"),  # a shoulder 0.9 mas away
    ([(3.0, -1.5, 100.0), (4.5, -1.5, 95.0)], False, "warn"),  # 1.5 mas away: a rival
    ([(3.0, -1.5, 100.0)], True, "warn"),  # a hole could hide one
])
def test_a_rival_peak_is_a_distant_maximum_within_twelve(peaks, hole, status):
    assert script("e2e_fit_binary_pipeline").rival_peak(search_map(*peaks, hole=hole)) == status


def test_a_transposed_search_map_is_refused():
    grid = search_map((3.0, -1.5, 100.0))
    with pytest.raises(ValueError, match="shape"):
        script("e2e_fit_binary_pipeline").rival_peak({**grid, "delta_chi2": grid["delta_chi2"].T})
