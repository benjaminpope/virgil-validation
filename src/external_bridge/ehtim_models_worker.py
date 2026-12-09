"""Run inside eht-imaging's own environment (.venv-ehtim), not ours.

    python ehtim_models_worker.py task.json result.json

Visibilities of one of eht-imaging's analytic models (``ehtim.model``) at spatial
frequencies ``u``, ``v`` in wavelengths (VR-1 package V22). ``shape`` is ``disk``,
``ring``, ``thick_ring`` or ``circ_gauss``; ``kwargs`` are the ``add_<shape>``
arguments as eht-imaging documents them (sizes in radians, ``F0`` the flux).
Evaluated one model at a time with ``sample_1model_uv``: ``Model.sample_uv`` sums
a generator, which NumPy 2 rejects (the P6 workaround).
"""

import contextlib
import io
import json
import sys

import numpy as np


def analytic_vis(task):
    with contextlib.redirect_stdout(io.StringIO()):
        from ehtim.model import Model, sample_1model_uv

        model = getattr(Model(), f"add_{task['shape']}")(**task["kwargs"])
        vis = sample_1model_uv(np.asarray(task["u"], float), np.asarray(task["v"], float),
                               model.models[0], model.params[0])
    vis = np.asarray(vis, complex)
    return {"re": vis.real.tolist(), "im": vis.imag.tolist()}


if __name__ == "__main__":
    task = json.load(open(sys.argv[1]))
    result = analytic_vis(task)
    import importlib.metadata as m

    result["ehtim_version"] = m.version("ehtim")
    json.dump(result, open(sys.argv[2], "w"))
