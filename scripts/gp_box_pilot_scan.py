"""Pilot scan of the Laplace evidence at lengths below the registered box (before NUTS).

Used once, to choose the single widening the criteria allow when a pilot dense grid puts more
than 5% of its weight on an edge. Prints log Z over a (length, sigma) strip; nothing here is a
result of the comparison.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gp_hyper_weights_vs_nuts as m  # noqa: E402
import numpy as onp  # noqa: E402
from virgil.fitting import fit  # noqa: E402
from virgil.imaging import log_evidence  # noqa: E402

sc = m.build()
low, high = float(sys.argv[1]), float(sys.argv[2])
n_len = int(sys.argv[3])
ls = onp.geomspace(low, high, n_len)
ss = [1.0, 2.0, 4.0, 8.0]
print("pixel scale mas", sc["h"], "beam minor", sc["minor"])
for length in ls:
    previous, row = None, []
    for sigma in ss:
        scene = sc["gp_scene"](sigma, float(length))
        priors = sc["image_priors"](scene) | sc["flux_prior"]
        r = fit(scene, priors, sc["data"], init=None if previous is None else previous.values)
        previous = r
        row.append(float(log_evidence(r, sc["data"], priors=priors)))
    print(f"length {length:8.3f}  logZ(sigma=1,2,4,8) = " + "  ".join(f"{x:9.2f}" for x in row), flush=True)
