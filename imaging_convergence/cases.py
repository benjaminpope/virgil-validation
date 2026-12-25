"""The case table: datasets and fits by name, and each dataset simulated once with its w_D."""

import pathlib
import tomllib
from dataclasses import dataclass

import numpy as np

from .check import data as obs
from .check import morozov, simulate
from .check.data import RadioData, Response

TABLE_PATH = pathlib.Path(__file__).with_name("cases.toml")
ROOT = pathlib.Path(__file__).parents[1]
ARMS_RUN1 = ("main", "oversampling", "baseline", "flat", "bare")
ARMS = ARMS_RUN1 + ("polish",)
RADIO = (2, 3)
OPTICAL = (0, 1)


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
    bare: bool = False  # optical: the shape without its star, only to check that virgil refuses it

    @property
    def name(self):
        bare = ".bare" if self.bare else ""
        return f"d{self.data}.m{self.morphology}.n{self.sampling}.s{self.seed}.p{self.npix}{bare}"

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
        """MEM: 'softmax' ('sqrt' in the polish arm). TSV and TV: non-negative pixels, 'linear' for radio and
        'normalized' (the penalty on the unit-sum image) for optical; 0.4.2 has no such option, so the optical
        baselines stay 'softmax'."""
        if self.arm == "polish":
            return "sqrt"
        if self.reg == "mem":
            return "softmax"
        if self.dataset.radio:
            return "linear"
        return "softmax" if self.arm == "baseline" else "normalized"

    @property
    def start(self):
        return "flat" if self.arm == "flat" else "moments"


def arm_fits(table, arm):
    """Every fit of one arm, in a fixed order."""
    grid, factors = table["grid"], table["weights"]["factors"]
    datas, morphs, samplings, regs = range(4), range(5), [grid["n_main"]], regularizers(table)
    seeds = grid["seeds"]
    if arm == "oversampling":
        names = [m["name"] for m in table["morphology"]]
        morphs, samplings = [names.index("ring"), names.index("field_disc")], grid["n_oversampling"]
    elif arm == "flat":
        datas = RADIO
    elif arm == "polish":
        regs, factors = ["mem"], [0.1, 0.01]
    elif arm == "bare":
        names = [m["name"] for m in table["morphology"]]
        datas, morphs = OPTICAL, [names.index(name) for name in table["bare"]["morphologies"]]
        factors, seeds = [table["bare"]["factor"]], [table["bare"]["seed"]]
    elif arm not in ("main", "baseline"):
        raise ValueError(f"unknown arm {arm!r}")
    return [
        FitSpec(arm, DataSpec(d, m, n, s, grid["npix"], arm == "bare"), reg, factor)
        for d in datas
        for m in morphs
        for n in samplings
        for reg in regs
        for factor in factors
        for s in seeds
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


def components(table, spec):
    """The sky of one dataset: optical data see ``components_optical`` where a morphology has one."""
    morphology = table["morphology"][spec.morphology]
    if spec.radio or spec.bare:
        return morphology["components"]
    return morphology.get("components_optical", morphology["components"])


def make_dataset(table, spec, entropy):
    """Simulate one dataset; returns (data, pixel scale in mas, lambda/B_max in mas)."""
    entry = table["data"][spec.data]
    uvw = layout(entry)
    unit = unit_mas(entry, uvw)
    sky = simulate.scene(components(table, spec), unit)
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


def stand_in(table, spec, entropy):
    """The data of the fallback weight on an optical cell, which no fit sees.

    The same sky on the same baselines as complex visibilities of a unit-flux image, with noise in Re and in Im
    of ``sigma_V2 / (2 max(|V|, sqrt(sigma_V2)))``, ``V`` the true visibility, since ``sigma(V^2)`` is about
    ``2 |V| sigma_V``. The draw is the dataset's spawn key with a 1 after it; a bare shape has its starred
    twin's.
    """
    entry = table["data"][spec.data]
    uvw = layout(entry)
    u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
    sky = simulate.scene(components(table, spec), unit_mas(entry, uvw))
    key = (spec.data, spec.morphology, spec.sampling, spec.seed, spec.npix, 1)
    noise = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=key)).standard_normal((2, len(u)))
    true = sky(u, v)
    error = entry["sigma_vis2"]  # the error on V^2
    sigma = error / (2.0 * np.maximum(np.abs(true), np.sqrt(error)))
    return RadioData(u=u, v=v, vis=true + sigma * (noise[0] + 1j * noise[1]), weight=sigma**-2.0,
                     freq=np.zeros(len(u)))  # fmt: skip


def weak_cell(table, entry):
    """Whether a cell's recorded w_D is one of the near-unpenalized kind.

    Either it is a stand-in's whose target is above 1, or it sits at the bracket's low end. A pilot counts no
    certification in such a cell.
    """
    floor = table["morozov"]["bracket"][0] * (1.0 + 1e-6)
    c0 = entry.get("c0")
    above = c0 is not None and stand_in_target(table, c0) > 1.0
    return bool(entry.get("flagged")) and (above or entry["w_D"] <= floor)


def stand_in_target(table, c0):
    """The chi^2/N a stand-in is solved for, ``c0`` being the lowest non-negative pixels reach."""
    return max(1.0, c0 + table["morozov"]["stand_in_excess"])


def find_w_d(table, data, spec, pixel_mas, unit, reg, entropy):
    """Morozov's weight of one dataset and regularizer, with its chi2/N and flag.

    An optical cell whose solve fails takes the weight of its ``stand_in``, a convex problem, and is
    flagged; a radio cell has none. The stand-in is solved for ``stand_in_target``.
    """
    settings = table["morozov"]
    starts = [
        morozov.moments_image(spec.npix, pixel_mas, width * unit) for width in settings["start_widths_units"]
    ]

    def solve(response, target=1.0):
        return morozov.morozov_weight(
            response,
            reg,
            np.stack(starts),
            bracket=tuple(settings["bracket"]),
            tolerance=settings["tolerance"],
            max_iter=settings["max_iter"],
            target=target,
            **regularizer_settings(table, reg, unit),
        )

    reason = c0 = None
    try:
        out = solve(Response(data, spec.npix, pixel_mas))
    except morozov.SolveFailed as error:
        if spec.radio:
            raise
        reason = str(error)
        proxy = morozov.UnitFlux(stand_in(table, spec, entropy), spec.npix, pixel_mas)
        c0 = morozov.lowest_chi2_red(proxy)
        out = solve(proxy, stand_in_target(table, c0))
    return {"w_D": out.weight, "chi2_red": out.chi2_red, "flagged": out.flagged or reason is not None,
            "fallback": reason, "c0": c0, "evaluations": out.evaluations, "failures": out.failures}  # fmt: skip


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
        picked = planned(manifest, table, ARMS)  # the polish arm's cells too: run 2 judges H2 at Level 2
        chosen = {(f.dataset.data, f.dataset.morphology, f.reg, f.factor, f.dataset.seed) for f in picked}
        optima = [o for o in optima if (o[0].data, o[0].morphology, o[1], o[2], o[0].seed) in chosen]
    return optima
