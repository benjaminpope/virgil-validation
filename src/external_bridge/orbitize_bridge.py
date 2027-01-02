"""Call orbitize! (Blunt et al. 2020, AJ 159, 89; Blunt et al. 2024, JOSS 9,
6756; github.com/sblunt/orbitize) in its own environment, and map its
orbital elements to virgil's documented ones.

orbitize! is BSD-3-Clause, but it has a C extension and a long dependency
list (astropy, h5py, ptemcee, rebound, dynesty, pymultinest...), so like
CANDID it lives in .venv-orbitize (scripts/setup_external.sh, pinned
version) and runs in a subprocess (orbitize_worker.py), JSON in and out.
It is called, never vendored. Set ORBITIZE_PYTHON to use another
interpreter.

The mapping (docs/method/orbitize.md, with sources): orbitize!'s standard
basis (sma au, ecc, inc, aop, pan, tau, plx mas, mtot M_sun) gives virgil's
KeplerOrbit as

* ``a_mas = sma * plx``;
* ``period`` = orbitize!'s own period of (sma, mtot), in days;
* ``t_ref = tau_ref_epoch`` and ``dt_peri = tau * period``;
* ``inc``, ``omega = aop``, ``Omega = pan``, in degrees, unchanged: both
  codes' argument of periastron is the companion's, and both ascending
  nodes are the node where the companion recedes;
* ``distance_pc = 1000 / plx``; RV mass ratio ``q = m1 / m0``.

Nothing here imports virgil: the mapping returns plain numbers.
"""

import math
import os
import re

from . import _subprocess

NAME = "orbitize"


def available():
    return _subprocess.available(NAME)


def version():
    return _subprocess.version(NAME)


def num_threads_from_env(environ=os.environ):
    """orbitize!'s MCMC ``num_threads``: the environment variable
    ``ORBITIZE_NUM_THREADS``, a positive integer, 1 if unset; anything else
    is an error."""
    value = environ.get("ORBITIZE_NUM_THREADS", "1")
    if not re.fullmatch(r"[0-9]+", value) or int(value) < 1:
        raise ValueError(f"ORBITIZE_NUM_THREADS must be a positive integer, got {value!r}")
    return int(value)


def run(task, timeout=3600):
    """Run one worker task and return its result (see orbitize_worker.py)."""
    return _subprocess.run(NAME, "orbitize_worker.py", task, timeout=timeout)


def batch(tasks, timeout=3600):
    """Run several worker tasks (a dict name -> task) in one orbitize!
    process, since importing orbitize! takes ~10 s; results by name."""
    return run({"task": "batch", "tasks": tasks}, timeout=timeout)["results"]


def ephemeris_task(orbits, epochs, tau_ref_epoch, tolerance=1e-14):
    """The worker task of :func:`ephemeris`, for :func:`batch`."""
    return {"task": "ephemeris", "orbits": list(orbits), "epochs": [float(t) for t in epochs],
            "tau_ref_epoch": float(tau_ref_epoch), "tolerance": tolerance}


def periods(cases):
    """orbitize!'s periods (days) of a list of (sma au, mtot M_sun)."""
    return [r["period_day"] for r in run({"task": "period", "cases": [list(c) for c in cases]})["results"]]


def ephemeris(orbits, epochs, tau_ref_epoch, tolerance=1e-14):
    """orbitize!'s calc_orbit for each element dict at ``epochs`` (MJD).
    ``tolerance`` is the Kepler solver's absolute tolerance on E (radians;
    orbitize!'s default is 1e-9)."""
    return run(ephemeris_task(orbits, epochs, tau_ref_epoch, tolerance))["results"]


def to_virgil(el, period_day, tau_ref_epoch):
    """virgil KeplerOrbit keyword arguments for orbitize! elements ``el``
    (angles in radians) with orbitize!'s period ``period_day``."""
    return {
        "period": float(period_day),
        "dt_peri": float(el["tau"]) * float(period_day),
        "ecc": float(el["ecc"]),
        "inc": math.degrees(el["inc"]),
        "omega": math.degrees(el["aop"]),
        "Omega": math.degrees(el["pan"]),
        "a_mas": float(el["sma"]) * float(el["plx"]),
        "t_ref": float(tau_ref_epoch),
    }
