"""pytest plugin (`-p vv_float32_plugin`, with PYTHONPATH=scripts): run the whole selection in float32 without editing a test.

tests/conftest.py turns x64 on at import and in an autouse fixture. This plugin loads first and makes every request to
enable x64 a request to disable it, so tests that assume float64 may fail: that is the result this report-only job records.
"""
import jax

_update, _ctx = jax.config.update, jax.enable_x64


def _update_f32(name, value):
    return _update(name, False if name == "jax_enable_x64" else value)


jax.config.update = _update_f32
jax.enable_x64 = lambda new_val=True: _ctx(False)
jax.config.update("jax_enable_x64", False)

# Per-test check, inside the test's own x64 context: counts tests whose default float dtype really is float32. The job writes
# float32_check.json into platform_record.json; any `other` > 0, or a missing file, means the run was not float32.
import json  # noqa: E402

import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402

_seen = {"float32": 0, "other": 0}


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _seen["float32" if jnp.asarray(1.0).dtype == jnp.float32 else "other"] += 1
    yield


def pytest_sessionfinish(session):
    json.dump(_seen, open("float32_check.json", "w"))
