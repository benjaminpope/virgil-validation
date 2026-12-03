import gc
import warnings

import jax
import pytest

warnings.filterwarnings("ignore", category=SyntaxWarning)

# float64 from import time, so that module- and session-scoped fixtures (built
# before the function-scoped context below) are in float64 too; tests marked
# float32 switch it off locally.
jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def _precision(request):
    """float64 for tests marked x64 (and any unmarked test that simulates
    with dLux); float32 only where asked."""
    if request.node.get_closest_marker("float32"):
        with jax.enable_x64(False):
            yield
    else:
        with jax.enable_x64(True):
            yield


@pytest.fixture(autouse=True, scope="module")
def _release_memory_after_module():
    """Drop JAX's compilation caches and collect garbage after each test
    module. One pytest process runs the whole suite, and compiled XLA
    executables and their buffers otherwise accumulate for its lifetime
    (CI runners with 7 GB were being lost late in the run)."""
    yield
    jax.clear_caches()
    gc.collect()


@pytest.fixture
def fake_zenodo(monkeypatch):
    """A stand-in for the published ORGANIC FITS images (``~/data/postagb_pionier/literature/obs_logs_and_images/fits``, local only, not in
    the repo or CI) that ``postagb_imaging.cfg_of`` reads its grid, secondary and spectral indices from: a 32 px Gaussian with a SPARCO
    header. ``TARGETS`` is copied, since ``cfg_of`` fills the target's entry in place. Returns the module."""
    import numpy as np
    import postagb_imaging as P  # tests that use this put scripts/ on sys.path and skip without the postagb extra

    n = 32
    yy, xx = np.mgrid[:n, :n]
    im = np.exp(-0.5 * (np.hypot(xx - n / 2, yy - n / 2) / 3.0) ** 2)
    hdr = dict(CDELT1=-0.5, CDELT2=0.5, CRPIX1=n // 2, CRPIX2=n // 2, SUD1=0.5, SFLU1=0.6, SFLU2=0.05, SDEX2=1.0, SDEY2=-0.5,
               SIND0=0.0, SIND1=-3.0, SIND2=0.0, SWAVE0=1.65)
    monkeypatch.setattr(P, "zenodo_header", lambda cfg: (dict(hdr), im.copy(), 0.01 * im))
    monkeypatch.setattr(P, "TARGETS", {k: dict(v) for k, v in P.TARGETS.items()})
    return P
