"""Guard for the checks that need ``virgil.newton_cg``, which is not in virgil v0.4.2 (it is in virgil main from virgil#812/#813, the PIN of ``tests.yml``).

``trust/expected_skips.yml`` lists each guarded test under the category ``not-in-TAG`` and the message ``virgil.newton_cg``. The skip is evidence of nothing at TAG: the same tests run
at PIN, and the record shows them as "not in 0.4.2" (VR-1 rules N10 and Q1). The guard looks the module up without importing it, so a virgil that has it runs the tests unchanged."""

import importlib.util

import pytest


TAG_SHA = "1ef68e715b90675cc8018523470a8a81d8d89115"  # virgil v0.4.2


def _installed_is_the_tag():
    """True for the v0.4.2 tag installed from git (commit 1ef68e7) or for virgil-astro 0.4.2 from an index; False for any other commit, so that a newer virgil without the module fails loudly."""
    import importlib.metadata as md
    import json

    try:
        dist = md.distribution("virgil-astro")
    except md.PackageNotFoundError:
        return False
    raw = dist.read_text("direct_url.json")
    if raw is None:
        return dist.version == "0.4.2"
    if "vcs_info" in json.loads(raw):
        return json.loads(raw)["vcs_info"].get("commit_id") == TAG_SHA
    # a local or editable checkout has no vcs_info: take its HEAD, as the evidence record does, and refuse a dirty tree
    from evidence.meta import virgil_source

    src = virgil_source()
    return src.get("commit") == TAG_SHA and not src.get("dirty")


def _skip_here():
    """Skip only when the module is missing and the installed virgil is the tag. At PIN or main a missing or moved ``virgil.newton_cg`` is a failure, not a skip."""
    try:
        missing = importlib.util.find_spec("virgil.newton_cg") is None
    except ModuleNotFoundError:
        return False
    return missing and _installed_is_the_tag()


def needs_newton_cg_for(**params):
    """The same guard for one parameter of a parametrized test: ``@needs_newton_cg_for(name="lbfgsb_newton")`` skips the call whose keyword arguments include those values.
    It leaves the test's own ``parametrize`` call untouched (a changed call re-classes every hunk of the file under the change freeze)."""
    import functools

    import inspect

    def deco(fn):
        unknown = set(params) - set(inspect.signature(fn).parameters)
        if unknown:  # a misspelt name would never skip at TAG and be invisible at PIN
            raise TypeError(f"needs_newton_cg_for: {fn.__name__} has no parameter {sorted(unknown)}")

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if _skip_here() and all(kwargs.get(k) == v for k, v in params.items()):
                pytest.skip("needs virgil.newton_cg (not in virgil v0.4.2; virgil#812, virgil#813)")
            return fn(*args, **kwargs)

        return wrapper

    return deco


needs_newton_cg = pytest.mark.skipif(_skip_here(), reason="needs virgil.newton_cg (not in virgil v0.4.2; virgil#812, virgil#813)")
