"""F39: ``virgil.imaging.unscalable_nuisances`` lists a block that holds no data (design/trust_specs/tc6_findings.md).

The data and the chi-squared are those of ``test_unscalable_nuisances``. No random inputs.
"""

import inspect

import pytest
from test_unscalable_nuisances import FAILS, SCALES, TOL, chi2, load, phase_modes, tables

from evidence.plugin import record
from virgil.imaging import error_scale, unscalable_nuisances
from virgil.oifits import write_oifits

pytestmark = pytest.mark.x64

NODE = "virgil.imaging.unscalable_nuisances"
ROOTS = ["mathematics"]
# virgil#896 skips empty blocks; the same change gave error_scale its ``full`` argument
BEFORE_896 = "full" not in inspect.signature(error_scale).parameters
EMPTY, FULL = [(2.40e-6, 2.50e-6)], [(2.10e-6, 2.30e-6)]  # line windows beyond and inside the data's wavelengths
NUISANCES = {"prior width": lambda d: {"prior_width": 0.05}, "modes": lambda d: {"modes": phase_modes(d)}}


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    root = tmp_path_factory.mktemp("f39")
    return {s: str(write_oifits(tables(s, signal=("slope", "curve")), root / f"{s}.fits")) for s in (1.0, *SCALES)}


def block(path, lines, nuisance):
    d = load(path, ("visphi",))
    return d.with_continuum(lines=lines, **NUISANCES[nuisance](d))


def measured(paths, lines, nuisance):
    """(samples in the block, departures of chi2(s) s^2 from chi2(1), the list)."""
    d = block(paths[1.0], lines, nuisance)
    one = chi2(d)
    departures = [abs(chi2(block(paths[s], lines, nuisance)) * s**2 / one - 1) for s in SCALES]
    return d.extras[0].data().size, departures, unscalable_nuisances(d)


@pytest.mark.validates(NODE, roots=ROOTS, kind="finding")
@pytest.mark.xfail(BEFORE_896, strict=True, raises=AssertionError,
                   reason="F39: a block with no data is listed as unscalable; fixed by virgil#896")
@pytest.mark.parametrize("nuisance", list(NUISANCES))
def test_f39_a_block_with_no_data_is_not_listed(paths, nuisance):
    size, departures, reasons = measured(paths, EMPTY, nuisance)
    if size != 0 or not max(departures) < TOL:  # the premises: not the expected failure
        raise RuntimeError(f"samples {size}, departures {departures}")
    record("max_departure", max(departures))
    assert reasons == [], reasons


@pytest.mark.validates(NODE, roots=ROOTS)
@pytest.mark.parametrize("nuisance", list(NUISANCES))
def test_the_same_block_with_data_is_listed(paths, nuisance):
    size, departures, reasons = measured(paths, FULL, nuisance)
    record("min_departure", min(departures))
    assert size > 0 and reasons and min(departures) > FAILS, (size, departures, reasons)
