"""The files of one run: written whole or not at all, so that a lost task is simply rerun.

Layout under the run's directory: ``manifest.json``, ``datasets/``, ``wd/``, ``fits/``,
``rereport/``, ``h2/``, ``checked/`` and ``score.json``.
"""

import json
import os
import pathlib

import numpy as np

from . import cases
from .check import data as obs


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=1, default=_plain) + "\n")
    os.replace(tmp, path)


def _plain(x):
    if isinstance(x, (np.generic, np.ndarray)) or hasattr(x, "__array__"):
        return np.asarray(x).tolist()
    return str(x)


def write_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(tmp, **{key: np.asarray(value) for key, value in arrays.items()})
    os.replace(tmp, path)


def read_json(path):
    return json.loads(path.read_text())


class Run:
    """One run's directory."""

    def __init__(self, root):
        self.root = pathlib.Path(root)

    @property
    def manifest(self):
        return read_json(self.root / "manifest.json")

    def record_path(self, name, folder="fits"):
        return self.root / folder / f"{name}.json"

    def values(self, name):
        with np.load(self.root / "fits" / f"{name}.npz") as f:
            return {key: f[key] for key in f.files}

    def dataset(self, table, spec):
        """``(data, pixel_mas, unit_mas)``: simulated once, saved, and read by every fit of it."""
        path = self.root / "datasets" / f"{spec.name}.npz"
        meta = path.with_suffix(".json")
        entropy = self.manifest["entropy"]
        if not meta.exists():
            data, pixel_mas, unit = cases.make_dataset(table, spec, entropy)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.stem}.{os.getpid()}.npz")
            obs.save(tmp, data)
            os.replace(tmp, path)
            write_json(meta, {"entropy": entropy, "pixel_mas": pixel_mas, "unit_mas": unit})
        info = read_json(meta)
        if info["entropy"] != entropy:
            raise RuntimeError(f"{spec.name} was simulated with entropy {info['entropy']}, not {entropy}")
        return obs.load(path), info["pixel_mas"], info["unit_mas"]

    def w_d(self, table, spec, reg):
        """Morozov's weight of one dataset and regularizer, found once."""
        path = self.root / "wd" / f"{spec.name}.{reg}.json"
        if not path.exists():
            data, pixel_mas, unit = self.dataset(table, spec)
            write_json(path, cases.find_w_d(table, data, spec, pixel_mas, unit, reg, self.manifest["entropy"]))
        return read_json(path)
