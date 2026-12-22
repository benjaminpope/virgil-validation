"""Two instrument tables must not share closure-phase noise (design/trust_specs/f37_reader_shared_noise.md, ledger F37).

Three telescopes, two ``INSNAME``s at the same times and identical wavelengths, independent errors: no closure phase of one
table shares a measurement with one of the other, so their correlation in ``OIData.cp_noise`` is 0. virgil 0.4.2's reader can
give a triangle leg of one table the baseline sample of the other, and the correlation is then 1/3.
"""

import numpy as np
import pytest
from astropy.io import fits

from crosscheck import simulate, sky
from evidence.plugin import record
from virgil.oidata import OIData

NODE = "virgil.oifits.read_oifits"
UTS = np.array([[-9.925, -20.335], [14.887, 30.502], [44.915, 66.183]])
WL = np.linspace(2.0e-6, 2.4e-6, 3)
HOUR_ANGLES = [-1.0, 1.0]
INSNAMES = ("GRAVITY_SC_P1", "GRAVITY_SC_P2")
CP_ERR_DEG = (1.0, 2.0)  # one per table: a closure phase's error says which table it came from
N_PHASE = len(HOUR_ANGLES) * len(WL)  # one triangle: closure phases per table
TOL = 1e-12  # the expected value is 0 by construction; the known wrong one is 1/3


def require(condition, message):
    """A premise of the check. Not AssertionError, which the findings' xfail would take for the finding itself."""
    if not condition:
        raise RuntimeError(message)


def visibility(u, v, w):
    return (sky.vis_uniform_disk(u, v, w, 1.5) + 0.05 * sky.vis_point(u, v, w, 6.0, -4.0)) / 1.05


def write_file(path, reverse_13_in=None, drop_13_in=None):
    """Our one-table file with a second copy of its data tables under another INSNAME. ``reverse_13_in`` and ``drop_13_in``
    are the table (0 or 1) whose V² rows for baseline (1, 3) are stored as (3, 1), or left out."""
    one = path.with_name("one.fits")
    simulate.observe(one, visibility, UTS, hour_angles_h=HOUR_ANGLES, wavelengths=WL, dec_deg=-50.0, sigma_v2=0.01,
                     sigma_cp_deg=1.0)
    with fits.open(one) as h:
        out = [h["PRIMARY"].copy(), h["OI_TARGET"].copy(), h["OI_ARRAY"].copy()]
        for k, insname in enumerate(INSNAMES):
            wave, v2, t3 = (h[name].copy() for name in ("OI_WAVELENGTH", "OI_VIS2", "OI_T3"))
            for table in (wave, v2, t3):
                table.header["INSNAME"] = insname
            t3.data["T3PHIERR"] = CP_ERR_DEG[k]
            is_13 = np.all(v2.data["STA_INDEX"] == (1, 3), axis=1)
            require(is_13.sum() == len(HOUR_ANGLES), "the file has not the V² rows of (1, 3) to change")
            if reverse_13_in == k:
                v2.data["STA_INDEX"][is_13] = v2.data["STA_INDEX"][is_13][:, ::-1]
                v2.data["UCOORD"][is_13] *= -1.0
                v2.data["VCOORD"][is_13] *= -1.0
            if drop_13_in == k:
                v2.data = v2.data[~is_13]
            out += [wave, v2, t3]
        fits.HDUList(out).writeto(path)


def between_tables(path, **change):
    """The largest |correlation| virgil gives a closure phase of one table with one of the other."""
    write_file(path, **change)
    try:
        data = OIData(str(path))
        noise = data.cp_noise
        correlation = None if noise is None else np.asarray(noise.correlation(data.phi.size))
    except AssertionError as error:
        raise RuntimeError("virgil could not read the file") from error
    errors = np.rad2deg(np.asarray(data.d_phi))
    first, second = (np.flatnonzero(np.isclose(errors, e, rtol=1e-4)) for e in CP_ERR_DEG)
    require(data.phi.size == 2 * N_PHASE and len(first) == len(second) == N_PHASE,
            f"both tables were not read: {data.phi.size} closure phases, {len(first)} and {len(second)} by table")
    largest = 0.0 if correlation is None else float(np.abs(correlation[np.ix_(first, second)]).max())
    require(np.isfinite(largest), f"virgil's correlation between tables is not finite: {largest}")
    record("correlation between tables", largest)
    return largest


@pytest.mark.validates(NODE, roots=["mathematics"], kind="control")
def test_two_complete_forward_tables_share_no_noise(tmp_path):
    assert between_tables(tmp_path / "two.fits") <= TOL


@pytest.mark.validates(NODE, roots=["mathematics"], kind="finding")
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="F37: a baseline reversed in one table is borrowed from the other; correlation 1/3")
def test_f37_reversed_baseline_shares_no_noise_between_tables(tmp_path):
    assert between_tables(tmp_path / "two.fits", reverse_13_in=0) <= TOL


@pytest.mark.validates(NODE, roots=["mathematics"], kind="finding")
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="F37: a baseline missing from one table is borrowed from the other; correlation 1/3")
def test_f37_missing_baseline_shares_no_noise_between_tables(tmp_path):
    assert between_tables(tmp_path / "two.fits", drop_13_in=1) <= TOL
