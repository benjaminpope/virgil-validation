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
