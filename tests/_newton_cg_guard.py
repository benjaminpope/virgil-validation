"""Guard for the checks that need ``virgil.newton_cg``, which is not in virgil v0.4.2 (it is in virgil main from virgil#812/#813, the PIN of ``tests.yml``).

``trust/expected_skips.yml`` lists each guarded test under the category ``not-in-TAG`` and the message ``virgil.newton_cg``. The skip is evidence of nothing at TAG: the same tests run
at PIN, and the record shows them as "not in 0.4.2" (VR-1 rules N10 and Q1). The guard looks the module up without importing it, so a virgil that has it runs the tests unchanged."""

import importlib.util

import pytest


def _has_newton_cg():
    try:
        return importlib.util.find_spec("virgil.newton_cg") is not None
    except ModuleNotFoundError:  # no virgil at all
        return False


def needs_newton_cg_for(**params):
    """The same guard for one parameter of a parametrized test: ``@needs_newton_cg_for(name="lbfgsb_newton")`` skips the call whose keyword arguments include those values.
    It leaves the test's own ``parametrize`` call untouched (a changed call re-classes every hunk of the file under the change freeze)."""
    import functools

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not _has_newton_cg() and all(kwargs.get(k) == v for k, v in params.items()):
                pytest.skip("needs virgil.newton_cg (not in virgil v0.4.2; virgil#812, virgil#813)")
            return fn(*args, **kwargs)

        return wrapper

    return deco


needs_newton_cg = pytest.mark.skipif(not _has_newton_cg(), reason="needs virgil.newton_cg (not in virgil v0.4.2; virgil#812, virgil#813)")
