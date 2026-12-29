"""The virgil calls of the held-out imaging test: ``fit``, ``kkt_report`` and the public models.

Also runs on virgil 0.4.2 (the baselines of H4), whose ``fit`` has no ``certify`` and whose results
carry no certificate.
"""

import dataclasses
import gc
import importlib.metadata
import inspect
import json
import pathlib
import subprocess
import time

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import virgil  # noqa: E402
from scipy.special import softmax  # noqa: E402
from virgil import fitting, imaging, models, radio  # noqa: E402
from virgil.oidata import OIData  # noqa: E402

BASELINE_VERSION = "0.4.2"
# The LinearImage option that shows the regularizers the unit-sum image (virgil 0.4.3, K4)
UNIT_SUM = {"regularize_unit_sum": True}
# A gradient tolerance that any start meets: SciPy's L-BFGS-B tests its step limit only after a first step, so
# ``max_steps=0`` alone moves the image.
NO_STEP = 1e30


def installed_commit():
    """``(commit, dirty)`` of the virgil imported here; ``(None, None)`` where neither git nor pip says."""
    folder = pathlib.Path(virgil.__file__).parent
    git = ["git", "-C", str(folder)]
    # tracked: an install inside some other repository must not take that repository's commit
    if not subprocess.run([*git, "ls-files", "--error-unmatch", "__init__.py"], capture_output=True).returncode:
        head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        changes = subprocess.run([*git, "status", "--porcelain", "--", "."], capture_output=True, text=True, check=True)
        return head.stdout.strip(), bool(changes.stdout.strip())
    try:
        installed = importlib.metadata.distribution("virgil-astro")
    except importlib.metadata.PackageNotFoundError:
        return None, None
    # only of the package imported: a PYTHONPATH can put another virgil in front of it
    if pathlib.Path(installed.locate_file("virgil")).resolve() != folder.resolve():
        return None, None
    commit = json.loads(installed.read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
    return (commit, False) if commit else (None, None)  # pip built it from that commit


def environment():
    commit, dirty = installed_commit()
    return {
        "virgil_commit_installed": commit,
        "virgil_dirty": dirty,
        "virgil": virgil.__version__,
        "virgil_path": virgil.__file__,
        "jax": jax.__version__,
        "x64": bool(jax.config.jax_enable_x64),
        "device": jax.devices()[0].device_kind,
        "certifies": certifies(),
    }


def certifies():
    """Whether this virgil's ``fit`` has the certificate."""
    return "certify" in inspect.signature(fitting.fit).parameters


def can_polish():
    """Whether this virgil has ``newton_polish``."""
    return hasattr(imaging, "newton_polish")


def has_unit_sum():
    """Whether this virgil's ``LinearImage`` takes the ``UNIT_SUM`` option."""
    return set(UNIT_SUM) <= set(inspect.signature(models.LinearImage.__init__).parameters)


def release():
    """Free what JAX compiled for the calls so far; drop the ``Call`` first. Each new one compiles again, so without
    this a long process only gains mapped memory regions, towards Linux's limit (``vm.max_map_count``, 65530)."""
    jax.clear_caches()
    gc.collect()


def to_virgil(data):
    """The checker's saved arrays as virgil's data object."""
    if data.kind == "radio":
        return radio.ComplexVisData.from_arrays(data.u, data.v, data.vis, data.weight, data.freq)
    return OIData(
        {
            "u": data.u, "v": data.v, "wavel": data.wavel, "frame": data.frame,
            "vis": data.vis2, "d_vis": data.d_vis2, "phi": data.cp, "d_phi": data.d_cp,
            "i_cps1": data.i1, "i_cps2": data.i2, "i_cps3": data.i3,
        }
    )  # fmt: skip


def regularizer(name, weight, settings):
    cls = {"mem": imaging.MaxEntropy, "tsv": imaging.TSV, "tv": imaging.TV}[name]
    return cls(weight, **settings)


class Call:
    """The arguments of one fit and of the report on it.

    ``image`` is "softmax", "sqrt", "linear", or "normalized" (linear with ``UNIT_SUM``); ``flux`` is the
    starting image, unit sum for a softmax image and flux per pixel on a ``LinearImage``. Optical data are fitted
in two steps unless ``one_step`` (the bare shapes).
    """

    def __init__(self, data, pixel_mas, reg, weight, settings, image, flux, reference_flux=None, one_step=False,
                 method=None):  # fmt: skip
        self.method = method
        self.image, self.radio = image, data.kind == "radio"
        self.staged = not (self.radio or one_step)
        observed = to_virgil(data)
        if image == "softmax":
            self.name, value = "log_brightness", np.log(flux)
            template = models.Image(value, pixel_scale_mas=pixel_mas)
        else:
            self.name, value = "pixels", np.sqrt(flux) if image == "sqrt" else np.asarray(flux, float)
            options = dict(UNIT_SUM) if image == "normalized" else {}
            template = models.LinearImage(
                value,
                pixel_scale_mas=pixel_mas,
                parametrization="sqrt" if image == "sqrt" else "linear",
                reference_flux=reference_flux,
                **options,
            )
        self.template = template
        self.priors = dict(imaging.image_priors(template))
        self.init = {self.name: value}
        self.regularizers = [regularizer(reg, weight, settings)]
        self.model, self.data, self.likelihoods = template, observed, ()
        if self.radio:
            flux_fit = {} if image == "softmax" else {"fit_flux": False}  # a LinearImage carries its own flux
            nuisance = radio.CalibrationNuisance(
                observed, gains=False, offsets=False, sigmas=False, alpha=False, **flux_fit
            )
            self.priors.update(nuisance.priors())
            self.init.update(nuisance.defaults())
            name = self.name

            def scene(values):
                return template.set(name, values[name])

            self.scene, self.data = scene, ()
            self.likelihoods = (observed.term(scene, nuisance),)
            if image == "softmax":
                self.model = lambda **values: scene(values)

    def fit(self, init=None, data=None, **kwargs):
        """virgil's default method (L-BFGS-B for non-negative pixels) and step limit, in float64."""
        if self.method or self.image in ("linear", "normalized"):
            kwargs.setdefault("method", self.method or "lbfgsb")
        return fitting.fit(
            self.model,
            self.priors,
            self.data if data is None else data,
            self.regularizers,
            init=self.init if init is None else init,
            likelihoods=list(self.likelihoods),
            dtype="float64",
            **kwargs,
        )

    def staged_fit(self):
        """Optical data: V^2 alone from the start, then all the data from that fit's model; ``(result, first)``."""
        kwargs = {"certify": False} if certifies() else {}
        first = self.fit(data=self.data.select(observables="vis"), **kwargs)
        return self.fit(init=first.values), first

    def objective(self, values):
        """J at ``values``: the loss of a fit that takes no step, refused if it moved the image."""
        kwargs = {"certify": False} if certifies() else {}
        out = self.fit(init=values, max_steps=0, gtol=NO_STEP, **kwargs)
        for key, x in values.items():
            if not np.allclose(np.asarray(out.values[key], float), np.asarray(x, float), rtol=1e-10, atol=1e-14):
                raise RuntimeError(f"the zero-step fit moved {key}: its loss is not J of the image given")
        return float(out.info["loss"])

    def polish(self, result, max_steps):
        """``newton_polish`` of a fit of this call, to Level 2."""
        return imaging.newton_polish(result, self.priors, self.data, self.regularizers,
                                     likelihoods=list(self.likelihoods), level=2, max_steps=max_steps)  # fmt: skip

    def report(self, result, level=1):
        """What ``kkt_report`` says of a result, or why it could not.

        A softmax image fitted through a function (radio, with ``cal.flux``) is reported with that
        function as the result's model, as ``kkt_report`` asks.
        """
        try:
            if self.model is not self.template:
                result = dataclasses.replace(result, model=self.model)
            asked = {} if level == 1 else {"level": level}
            raw = imaging.kkt_report(
                result, self.priors, self.data, self.regularizers, likelihoods=list(self.likelihoods), **asked
            )
        except Exception as err:  # noqa: BLE001 - recorded, and failed by the scorer
            return {"error": f"{type(err).__name__}: {err}"[:500]}
        keys = ("certified", "converged", "z_max", "guard", "decrement_lower", "decrement_upper",
                "path", "approximate", "level", "guard_convex", "kappa_est")  # fmt: skip
        out = {key: raw[key] for key in keys if key in raw}
        out["dead_fraction"] = max((image["dead_fraction"] for image in raw["images"].values()), default=None)
        return out

    def result_at(self, values, method=None):
        """A result at given values, for reports on images no fit returned (H2 and the 0.4.2 fits).

        ``kkt_report`` takes the coordinate of ``cal.flux`` from the method, so a saved fit passes its own.
        """
        method = method or ("lbfgsb" if self.image in ("linear", "normalized") else "lbfgs")
        model = self.template.set(self.name, values[self.name])
        return fitting.FitResult(model=model, values=values, info={"method": method})

    def image_and_flux(self, values):
        """``(b, scale)`` as the checker takes them: flux per pixel, and ``cal.flux`` where fitted."""
        x = np.asarray(values[self.name], np.float64)
        if self.image == "softmax":
            return softmax(x.ravel()), float(values.get("cal.flux", 1.0))
        return (x.ravel() ** 2 if self.image == "sqrt" else x.ravel().copy()), 1.0


def timed_fit(call):
    """``(result, seconds, first)``: the judged fit, the time of every ``fit`` call, compilation included,
    and the V^2 stage (None for a fit in one call)."""
    start = time.perf_counter()
    result, first = call.staged_fit() if call.staged else (call.fit(), None)
    jax.block_until_ready(result.values)
    return result, time.perf_counter() - start, first


def timed_polish(call, result, max_steps):
    """``(polished, seconds)``, compilation included."""
    start = time.perf_counter()
    out = call.polish(result, max_steps)
    jax.block_until_ready(out.values)
    return out, time.perf_counter() - start
