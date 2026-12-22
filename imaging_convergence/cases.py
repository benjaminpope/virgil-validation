"""The case table: datasets and fits by name, and each dataset simulated once with its w_D."""

import pathlib
import tomllib
from dataclasses import dataclass

import numpy as np

from .check import data as obs
from .check import morozov, simulate

TABLE_PATH = pathlib.Path(__file__).with_name("cases.toml")
ROOT = pathlib.Path(__file__).parents[1]
ARMS_RUN1 = ("main", "oversampling", "baseline", "flat")
ARMS = ARMS_RUN1 + ("polish",)
RADIO = (2, 3)


def load_table(path=TABLE_PATH):
    with open(path, "rb") as f:
        return tomllib.load(f)


def regularizers(table):
    return table["regularizers"]["order"]


@dataclass(frozen=True)
class DataSpec:
    """One dataset: the criteria's spawn key."""

    data: int
    morphology: int
    sampling: int
    seed: int
    npix: int

    @property
    def name(self):
        return f"d{self.data}.m{self.morphology}.n{self.sampling}.s{self.seed}.p{self.npix}"

    @property
    def radio(self):
        return self.data in RADIO


@dataclass(frozen=True)
class FitSpec:
    """One fit of an arm: a dataset, a regularizer and a weight in units of w_D."""

    arm: str
    dataset: DataSpec
    reg: str
    factor: float

    @property
    def name(self):
        d = self.dataset
        n = f".n{d.sampling}" if self.arm == "oversampling" else ""
        return f"{self.arm}.d{d.data}.m{d.morphology}{n}.s{d.seed}.{self.reg}.w{self.factor:g}"

    @property
    def image(self):
        """'softmax' in run 1; 'sqrt' (MEM) in the polish arm."""
        return "sqrt" if self.arm == "polish" else "softmax"

    @property
    def start(self):
        return "flat" if self.arm == "flat" else "moments"


def arm_fits(table, arm):
    """Every fit of one arm, in a fixed order."""
    grid, factors = table["grid"], table["weights"]["factors"]
    datas, morphs, samplings, regs = range(4), range(5), [grid["n_main"]], regularizers(table)
    if arm == "oversampling":
        names = [m["name"] for m in table["morphology"]]
        morphs, samplings = [names.index("ring"), names.index("field_disc")], grid["n_oversampling"]
    elif arm == "flat":
        datas = RADIO
    elif arm == "polish":
        regs, factors = ["mem"], [0.1, 0.01]
    elif arm not in ("main", "baseline"):
        raise ValueError(f"unknown arm {arm!r}")
    return [
        FitSpec(arm, DataSpec(d, m, n, s, grid["npix"]), reg, factor)
        for d in datas
        for m in morphs
        for n in samplings
        for reg in regs
        for factor in factors
        for s in grid["seeds"]
    ]


def all_fits(table, arms=ARMS_RUN1):
    return [fit for arm in arms for fit in arm_fits(table, arm)]


def fit_by_name(table, name):
    arm = name.split(".", 1)[0]
    for fit in arm_fits(table, arm):
        if fit.name == name:
            return fit
    raise KeyError(name)


def h2_optima(table):
    """The 360 convex cells of H2 as (dataset, reg, factor), in the order the trial draw indexes them."""
    grid = table["grid"]
    return [
        (DataSpec(d, m, grid["n_main"], s, grid["npix_h2"]), reg, factor)
        for d in RADIO
        for m in range(5)
        for reg in regularizers(table)
        for factor in table["weights"]["factors"]
        for s in grid["seeds"]
    ]


def stations(entry):
    if entry["kind"] != "radio_y":
        return np.array(entry["stations_enu_m"], float)
    k = entry["antennas_per_arm"]
    r = entry["arm_radius_m"] * (np.arange(1, k + 1) / k) ** entry["radius_power"]
    arms = [np.c_[r * np.sin(a), r * np.cos(a), 0 * r] for a in np.radians(entry["arm_azimuths_deg"])]
    return np.concatenate(arms)


def layout(entry):
    """The (u, v, ...) tuple of one data type."""
    if entry["kind"] == "oi_mask":
        return simulate.mask_layout(np.array(entry["holes_m"]), entry["rolls_deg"], entry["wavel_m"][0])
    args = (stations(entry), entry["hour_angles_h"], entry["dec_deg"], entry["latitude_deg"])
    if entry["kind"] == "oi_track":
        return simulate.track_layout(*args, entry["wavel_m"])
    return simulate.radio_layout(*args, entry["freq_hz"])


def unit_mas(entry, uvw):
    """lambda / B_max in mas of a layout, the smallest over its samples."""
    u, v = uvw[0], uvw[1]
    if entry["kind"].startswith("oi"):
        u, v = u / uvw[2], v / uvw[2]
    return float(1.0 / np.hypot(u, v).max() / obs.MAS)


def make_dataset(table, spec, entropy):
    """Simulate one dataset; returns (data, pixel scale in mas, lambda/B_max in mas)."""
    entry = table["data"][spec.data]
    uvw = layout(entry)
    unit = unit_mas(entry, uvw)
    sky = simulate.scene(table["morphology"][spec.morphology]["components"], unit)
    generator = simulate.rng(entropy, spec.data, spec.morphology, spec.sampling, spec.seed, spec.npix)
    if spec.radio:
        data = simulate.simulate_radio(uvw, sky, entry["total_flux_jy"], entry["sigma_jy"], generator)
    else:
        data = simulate.simulate_oi(uvw, sky, entry["sigma_vis2"], np.radians(entry["sigma_cp_deg"]), generator)
    return data, unit / spec.sampling, unit


def regularizer_settings(table, reg, unit):
    """The penalty constants on a dataset with lambda/B_max = ``unit`` mas."""
    entry = table["regularizers"][reg]
    out = {}
    if "beam_units" in entry:
        out["beam_mas"] = entry["beam_units"] * unit
    if "epsilon" in entry:
        out["epsilon"] = entry["epsilon"]
    return out


def start_image(table, spec, pixel_mas, unit, kind="moments"):
    """The starting image, unit sum, shape (npix, npix)."""
    n = spec.npix
    if kind == "flat":
        return np.full((n, n), 1.0 / n**2)
    return morozov.moments_image(n, pixel_mas, table["start"]["fwhm_units"] * unit).reshape(n, n)


def find_w_d(table, data, spec, pixel_mas, unit, reg):
    """Morozov's weight of one dataset and regularizer, with its chi2/N and flag."""
    from .check.data import Response

    settings = table["morozov"]
    starts = [
        morozov.moments_image(spec.npix, pixel_mas, width * unit) for width in settings["start_widths_units"]
    ]
    out = morozov.morozov_weight(
        Response(data, spec.npix, pixel_mas),
        reg,
        np.stack(starts),
        bracket=tuple(settings["bracket"]),
        tolerance=settings["tolerance"],
        max_iter=settings["max_iter"],
        **regularizer_settings(table, reg, unit),
    )
    return {"w_D": out.weight, "chi2_red": out.chi2_red, "flagged": out.flagged, "evaluations": out.evaluations, "failures": out.failures}


def planned(manifest, table, arms=ARMS_RUN1):
    """The fits of a run: all of the arms', or a pilot's selection."""
    fits = all_fits(table, arms)
    if manifest.get("only"):
        fits = [fit for fit in fits if fit.name in manifest["only"]]
    return fits


def planned_optima(manifest, table):
    """H2's 360 optima, or the cells of a pilot's selected radio fits."""
    optima = h2_optima(table)
    if manifest.get("only"):
        chosen = {(f.dataset.data, f.dataset.morphology, f.reg, f.factor, f.dataset.seed) for f in planned(manifest, table)}
        optima = [o for o in optima if (o[0].data, o[0].morphology, o[1], o[2], o[0].seed) in chosen]
    return optima
