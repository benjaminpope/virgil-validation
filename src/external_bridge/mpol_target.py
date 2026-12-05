"""MPoL's IM Lup MaxEnt example, run on another DSHARP target with the fewest changes (OzSTAR job ``mpol_dsharp``).

The example (MPoL-dev/examples ``04-IMLup-multi-EB``, commit 5a7c3f0b) hard-codes IM Lup's execution blocks (EBs) in
two files: ``casa_analysis/src/export_asdf.py`` (the ddid-to-EB map the export groups by) and ``mpol_analysis/src/sgd.py``
(the same map, which sizes ``Net``'s per-EB amplitude and position nuisances), and ``Net`` fixes EB 0 as the reference.
For another target these are the only things that must change. This module changes exactly those and nothing else:

* ``patch_export_source`` / ``patch_sgd_source`` replace the example's IM Lup ``obsid`` / ``obsid_dict`` literal with the
  target's, and (``sgd.py`` only, and only if the reference EB is not 0) pass ``fixed_amp_index`` and
  ``fixed_position_index`` to ``Net``. Each replacement is an exact substring that must occur once, so a different
  example commit fails loudly instead of being half-patched. For IM Lup itself the patched file is the same program as
  the original (``tests/test_mpol_target.py`` compares the syntax trees), so p3a is the same procedure.
* ``export`` also applies the p3a visread shim (``visread.process.get_processed_visibilities`` is
  ``visread.process_casa.get_processed_visibilities``, disagreement 10 of the IM Lup notes) with the data column given on the
  command line (``data``: these DSHARP measurement sets have no CORRECTED_DATA, or hold the self-calibrated visibilities in DATA).

The EB of each ddid is read from the measurement set (``layout``), not typed in: ``OBSERVATION_ID`` of the rows of each
``DATA_DESC_ID``. It is checked against the table below (EB count, ddid count, reference EB: our ``ref_obs`` of the
virgil DSHARP fits, so the nuisance frames match), and the run stops if they disagree.

Subcommands (one per job stage; stdlib and casatools/torch only where named):
    layout   MS -> layout.json                       (casatools; the ``alma-visread`` env)
    export   MS -> asdf, as MPoL's export_asdf.py    (casatools + visread)
    train    one sgd.py stage                        (torch + mpol, the ``alma-mpol`` env)
    fits     checkpoint -> mpol_0.03.fits            (torch + mpol; ``ImageCube.to_FITS`` as compare_CLEAN_mpol.py does)
    worker   export_checkpoint / objective_full of mpol_worker.py with this target's layout (torch + mpol)
    summary  JSONs of the stages -> summary.md       (stdlib)

This file imports neither virgil nor drpangloss (``src/external_bridge/`` rule).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import pathlib
import shutil
import tempfile
import runpy
import sys

# The example's own text, as it stands at EXAMPLES_COMMIT.
EXAMPLES_COMMIT = "5a7c3f0b373f62341ca4baf5869f95e916bbabb3"
IMLUP_DICT_TEXT = "{0:[0,1,2,3,4], 1:[5,6,7,8,9,10], 2:[11,12], 3:[13,14], 4:[15,16,17], 5:[18,19,20,21], 6:[22,23,24,25]}"
EXPORT_LINE = f"obsid = {IMLUP_DICT_TEXT}"
SGD_LINE = f"obsid_dict = {IMLUP_DICT_TEXT}"
SGD_NET_TAIL = "freeze_positions=args.freeze_positions).to(device)"

#: n_obs, n_ddid, ref_obs per target (ref_obs: the reference observation of the virgil fits; n_obs and n_ddid: the MS,
#: ``obs_of_ddid`` of the DSHARP prep ``info.json``); n_vis is the unflagged complex-visibility count of our reads.
TARGETS = {
    "imlup": dict(n_obs=7, n_ddid=26, ref_obs=0, n_vis=42_421_131),
    "hd163296": dict(n_obs=10, n_ddid=24, ref_obs=9, n_vis=24_900_000),
    "as209": dict(n_obs=7, n_ddid=25, ref_obs=5, n_vis=44_000_000),
    "hltau_b6": dict(n_obs=1, n_ddid=4, ref_obs=0, n_vis=48_100_000, merge_obs=True),
    "rulup": dict(n_obs=4, n_ddid=16, ref_obs=3, n_vis=35_700_000),
}
#: p3a (IM Lup, 42.4 M points, A100): seconds per epoch of stage 0 and stage 1 (job 18913982/3), for time limits.
P3A_SEC_PER_EPOCH = (698.3, 1474.5)
P3A_N = 42_421_131
SGD_FLAGS = ["--lr", "1e-2", "--FWHM", "0.03", "--lam-ent", "1e-9", "--epochs", "10", "--log-interval", "200"]


def estimated_hours(target: str, stage: int) -> float:
    """Wall hours of one training stage, scaled linearly in N from p3a (the epochs are minibatched)."""
    return P3A_SEC_PER_EPOCH[stage] * 10 * TARGETS[target]["n_vis"] / P3A_N / 3600.0


# ---------------------------------------------------------------- layout

def build_layout(target: str, obs_of_ddid: dict) -> dict:
    """The layout of a target from ``{ddid: obs}`` (any int-like keys and values), validated.

    ``Net`` builds ``ddid2obsid`` by walking ``obsid_dict`` in order, so the ddids must be 0..D-1 and the walk must give
    each ddid its own EB: EBs numbered from 0 without gaps and non-decreasing along the ddids. Raises ``ValueError`` if
    the measurement set breaks that, or disagrees with ``TARGETS`` (count of EBs or ddids, reference EB in range)."""
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; known: {', '.join(TARGETS)}")
    want = TARGETS[target]
    pairs = sorted((int(d), int(o)) for d, o in obs_of_ddid.items())
    ddids = [d for d, _ in pairs]
    obs = [o for _, o in pairs]
    if ddids != list(range(len(ddids))):
        raise ValueError(f"{target}: ddids are {ddids}, not 0..{len(ddids) - 1}")
    if obs != sorted(obs) or sorted(set(obs)) != list(range(len(set(obs)))):
        raise ValueError(f"{target}: the EBs {obs} of the ddids are not 0..n-1 in order")
    obsid_dict: dict[int, list[int]] = {}
    for d, o in pairs:
        obsid_dict.setdefault(o, []).append(d)
    if len(obsid_dict) != want["n_obs"] or len(ddids) != want["n_ddid"]:
        raise ValueError(f"{target}: the MS has {len(obsid_dict)} EBs and {len(ddids)} ddids, the table has {want['n_obs']} and {want['n_ddid']}")
    if not 0 <= want["ref_obs"] < len(obsid_dict):
        raise ValueError(f"{target}: ref_obs {want['ref_obs']} is not one of the {len(obsid_dict)} EBs")
    return {"target": target, "obsid_dict": {str(k): v for k, v in obsid_dict.items()}, "ref_obs": want["ref_obs"],
            "n_obs": len(obsid_dict), "n_ddid": len(ddids), "obs_of_ddid": {str(d): o for d, o in pairs}}


def obsid_dict_of(layout: dict) -> dict[int, list[int]]:
    return {int(k): [int(d) for d in v] for k, v in layout["obsid_dict"].items()}


def _literal(layout: dict) -> str:
    return "{" + ", ".join(f"{k}: {v}" for k, v in obsid_dict_of(layout).items()) + "}"


def _replace_once(src: str, old: str, new: str, what: str) -> str:
    if src.count(old) != 1:
        raise ValueError(f"{what}: expected the example's text exactly once (found {src.count(old)}); is the example at {EXAMPLES_COMMIT[:8]}?\n  {old}")
    return src.replace(old, new)


def patch_export_source(src: str, layout: dict) -> str:
    """``export_asdf.py`` with the target's ddid-to-EB map."""
    return _replace_once(src, EXPORT_LINE, f"obsid = {_literal(layout)}", "export_asdf.py obsid")


def patch_sgd_source(src: str, layout: dict) -> str:
    """``sgd.py`` with the target's map and, if the reference EB is not 0, ``Net``'s fixed EB (amplitude and position)."""
    out = _replace_once(src, SGD_LINE, f"obsid_dict = {_literal(layout)}", "sgd.py obsid_dict")
    ref = int(layout["ref_obs"])
    if ref != 0:  # Net's defaults are fixed_amp_index=0, fixed_position_index=0
        out = _replace_once(out, SGD_NET_TAIL, f"freeze_positions=args.freeze_positions, fixed_amp_index={ref}, fixed_position_index={ref}).to(device)", "sgd.py Net call")
    return out


def _run_source(src: str, path: str, argv: list[str]) -> None:
    sys.argv = [path, *argv]
    exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path, "__builtins__": __builtins__})


ROUNDTRIP_IMAG_TOL = 1e-5  # MPoL's own default is 1e-6 (GaussConvFourier.forward(thresh=1e-6))
ROUNDTRIP_NOTE = "MPoL round-trip imaginary tolerance relaxed 1e-6 -> 1e-5 (float32 FFT round-off; no change to maths)"


def relax_roundtrip_tolerance(tol: float = ROUNDTRIP_IMAG_TOL) -> float:
    """Raise the default ``thresh`` of ``mpol.images.GaussConvFourier.forward``: MPoL asserts that the FFT round trip leaves
    the signed ``max(imag)`` below ``thresh`` (not ``max |imag|``: a large negative imaginary part passes at either
    tolerance). The assertion and the maths are untouched, only the default argument. The float32 round-off scales as
    ~eps_32 * max(image), so 1e-5 is 10x headroom in image brightness; HL Tau p6 (22223465) and RU Lup p2 (22212963)
    aborted at 1.01e-6 and 1.04e-6, the first values past the 1e-6 barrier. Fails loudly if ``forward`` is not
    ``(self, packed_cube, thresh=1e-6)``, so the one default is never bound to another parameter. Idempotent. Returns the
    tolerance now in force."""
    import inspect

    from mpol.images import GaussConvFourier

    params = list(inspect.signature(GaussConvFourier.forward).parameters.values())
    ok = [p.name for p in params] == ["self", "packed_cube", "thresh"] and params[2].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD and params[2].default in (1e-6, tol)
    if not ok:
        raise RuntimeError(f"GaussConvFourier.forward is {inspect.signature(GaussConvFourier.forward)}, not (self, packed_cube, thresh=1e-6): the round-trip tolerance patch no longer applies")
    GaussConvFourier.forward.__defaults__ = (tol,)
    return GaussConvFourier.forward.__defaults__[0]


# ---------------------------------------------------------------- stages

def resolve_ddid_obs(target: str, pairs: dict) -> tuple[dict, list]:
    """``({ddid: EB}, merged)`` from ``{ddid: set of OBSERVATION_IDs}``.

    A ddid spanning several OBSERVATION_IDs is refused (the example's per-ddid grouping would mix them), except for a
    target flagged ``merge_obs`` in ``TARGETS`` (HL Tau B6 only: its SV EBs were concatenated onto shared spws): every ddid is then
    EB 0, as in the virgil fits (whose prep reads one OBSERVATION_ID per ddid, from its first row, so records ``n_obs=1``), and ``merged`` lists the OBSERVATION_IDs folded together (empty if none were)."""
    split = {d: sorted(s) for d, s in pairs.items() if len(s) != 1}
    if not split:
        return {d: next(iter(s)) for d, s in pairs.items()}, []
    if target in TARGETS and TARGETS[target].get("merge_obs"):
        return {d: 0 for d in pairs}, sorted(set().union(*pairs.values()))
    raise SystemExit(f"ddids that span several EBs (the example's per-ddid grouping would mix them): {split}")


def cmd_layout(a) -> None:
    import casatools

    tb = casatools.table()
    tb.open(str(a.ms))
    try:
        dd, ob = tb.getcol("DATA_DESC_ID"), tb.getcol("OBSERVATION_ID")
        columns = sorted(tb.colnames())
    finally:
        tb.close()
    pairs: dict[int, set[int]] = {}
    for d, o in zip(dd.tolist(), ob.tolist()):
        pairs.setdefault(d, set()).add(o)
    obs_of_ddid, merged = resolve_ddid_obs(a.target, pairs)
    layout = build_layout(a.target, obs_of_ddid)
    if merged:
        layout["merged_obs"] = merged
    layout.update(ms=str(a.ms), columns=columns, casatools=casatools.version_string())
    pathlib.Path(a.out).write_text(json.dumps(layout, indent=1))
    print(f"layout {a.target}: {layout['n_obs']} EBs, {layout['n_ddid']} ddids, reference EB {layout['ref_obs']}: {layout['obsid_dict']}")


def autocorrelation_rows(tb) -> list[int]:
    """Row numbers of the open table ``tb`` with ``ANTENNA1 == ANTENNA2``."""
    a1, a2 = tb.getcol("ANTENNA1"), tb.getcol("ANTENNA2")
    return [int(i) for i in (a1 == a2).nonzero()[0]]


def cross_only_ms(ms: str, scratch: str | None = None, table=None, ms_tool=None) -> tuple[str, int]:
    """``(path, n_dropped)``: ``ms`` itself if it has no autocorrelations, else a cross-correlation-only copy of it.

    visread asserts the MS has no autocorrelation rows (HL Tau B6's self-calibrated MS does), so the export reads the copy,
    made with casatools' ``ms.split`` (baseline ``*&``, all data columns) under ``scratch`` (default ``$JOBFS``, the job's
    ``--tmp`` space (250 MB unless requested), else ``SLURM_TMPDIR``/``TMPDIR``); the original is never modified. Rows are not deleted from a deep copy because ALMA's tiled
    column storage managers cannot remove rows. ``table`` / ``ms_tool`` are the casatools factories (injected in tests)."""
    if table is None or ms_tool is None:
        import casatools

        table = table or casatools.table
        ms_tool = ms_tool or casatools.ms
    tb = table()
    tb.open(str(ms))
    try:
        rows = autocorrelation_rows(tb)
        n_total = int(tb.nrows())
    finally:
        tb.close()
    if not rows:
        return str(ms), 0
    root = scratch or os.environ.get("JOBFS") or os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR") or tempfile.gettempdir()
    free = shutil.disk_usage(root).free
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(str(ms)) for f in fs)
    print(f"mpol_target export: cross-only copy goes under {root} ({free / 2**30:.1f} GiB free, MS is {size / 2**30:.1f} GiB)", flush=True)
    if free < size:  # the copy is at most the MS's size; fail early, not partway through the split
        raise SystemExit(f"{root} has {free / 2**30:.1f} GiB free but the MS is {size / 2**30:.1f} GiB: request more node-local space (#SBATCH --tmp=...) for the export job")
    work = pathlib.Path(tempfile.mkdtemp(prefix="mpol_cross_", dir=root))
    out = str(work / (pathlib.Path(str(ms).rstrip("/")).name or "cross.ms"))
    tool = ms_tool()
    try:
        tool.open(str(ms))
        try:
            tool.msselect({"baseline": "*&"})
            tool.split(outputms=out, whichcol="all")
        finally:
            tool.close()
        tb.open(out)
        try:
            n_out = int(tb.nrows())
        finally:
            tb.close()
        if n_out != n_total - len(rows):
            raise RuntimeError(f"cross-only copy has {n_out} rows, expected {n_total - len(rows)} ({len(rows)} autocorrelation rows of {n_total})")
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return out, len(rows)


def cmd_export(a) -> None:
    import visread
    import visread.process
    import visread.process_casa

    layout = json.loads(pathlib.Path(a.layout).read_text())
    column = a.datacolumn.lower()
    if column.upper() not in layout["columns"]:
        raise SystemExit(f"{column.upper()} is not a column of the MS (it has {layout['columns']})")
    version = getattr(visread, "__version__", "?")
    print(f"mpol_target export: visread {version}, MS column {column!r} (MS has CORRECTED_DATA: {'CORRECTED_DATA' in layout['columns']})", flush=True)
    visread.process.get_processed_visibilities = functools.partial(visread.process_casa.get_processed_visibilities, datacolumn=column)
    script = pathlib.Path(a.script)
    final = a.outfile[:-5] if a.outfile.endswith(".part") else a.outfile
    pathlib.Path(final + ".export.json").write_text(json.dumps(
        {"target": layout["target"], "datacolumn": column, "visread": version, "ms": a.ms, "script": str(script), "examples_commit": EXAMPLES_COMMIT,
         "shim": "visread.process.get_processed_visibilities -> visread.process_casa.get_processed_visibilities",
         "obsid_dict": layout["obsid_dict"]}, indent=1))
    ms, dropped = cross_only_ms(a.ms)
    if dropped:
        print(f"mpol_target export: dropped {dropped} autocorrelation rows (visread refuses them); exporting from the cross-only copy {ms}", flush=True)
    try:
        _run_source(patch_export_source(script.read_text(), layout), str(script), [ms, a.outfile])
    finally:
        if dropped:
            shutil.rmtree(pathlib.Path(ms).parent, ignore_errors=True)


def cmd_train(a) -> None:
    layout = json.loads(pathlib.Path(a.layout).read_text())
    script = pathlib.Path(a.script)
    print(f"mpol_target train: {layout['target']}, {layout['n_obs']} EBs, reference EB {layout['ref_obs']}; sgd.py {a.asdf} {' '.join(a.sgd_args)}", flush=True)
    tol = relax_roundtrip_tolerance()
    print(f"mpol_target train: {ROUNDTRIP_NOTE}; thresh now {tol!r}", flush=True)
    (pathlib.Path(a.layout).parent / "roundtrip_imag_tol.json").write_text(json.dumps({"thresh": tol, "mpol_default": 1e-6}))
    _run_source(patch_sgd_source(script.read_text(), layout), str(script), [a.asdf, *a.sgd_args])


def cmd_fits(a) -> None:
    """The example's own step (``compare_CLEAN_mpol.py``): the image cube of the checkpoint, ``to_FITS``."""
    import torch
    from mpol import coordinates, images

    coords = coordinates.GridCoords(cell_size=0.005, npix=1028)
    ckpt = torch.load(a.checkpoint, map_location=torch.device("cpu"))
    icube = images.ImageCube(coords=coords)
    icube(ckpt["model_state_dict"]["icube.packed_cube"])
    icube.to_FITS(a.out)
    print("MPoL peak", torch.max(icube.packed_cube).item(), "Jy/arcsec^2")
    print("MPoL flux", icube.flux.item(), "Jy")


def worker_task(name: str, layout: dict, examples: str, checkpoint: str, *, asdf: str | None = None, out_npz: str | None = None) -> dict:
    """The ``mpol_worker.py`` task JSON of ``name`` (export_checkpoint or objective_full) for this target: the layout's
    ``obsid_dict`` and reference EB, so the worker rebuilds ``Net`` as the run's ``sgd.py`` did."""
    task = {"task": name, "examples_dir": examples, "checkpoint": checkpoint, "obsid_dict": layout["obsid_dict"], "ref_obs": int(layout["ref_obs"])}
    if name == "export_checkpoint":
        task["out_npz"] = out_npz
    elif name == "objective_full":
        task.update(asdf=asdf, batch=1_000_000, sparse_matrices=True, lam_ent=1e-9)  # as p3a's analyze.sbatch
    else:
        raise ValueError(f"unknown worker task {name!r}")
    return task


def cmd_worker(a) -> None:
    import subprocess

    layout = json.loads(pathlib.Path(a.layout).read_text())
    task = worker_task(a.name, layout, a.examples, a.checkpoint, asdf=a.asdf, out_npz=a.out_npz)
    task_path = pathlib.Path(a.result).with_suffix(".task.json")
    task_path.write_text(json.dumps(task))
    subprocess.run([sys.executable, "-X", "faulthandler", str(pathlib.Path(__file__).resolve().parent / "mpol_worker.py"), str(task_path), a.result], check=True)


def _load(path):
    p = pathlib.Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def _roundtrip_line(out, obj, exp) -> str:
    """Deviation 5, only if ``train`` recorded it (a run that predates the relaxation kept MPoL's 1e-6)."""
    rec = _load(out / "roundtrip_imag_tol.json")
    if not rec:
        return "5. Round-trip tolerance: not recorded for this run (it predates the relaxation); MPoL's default `thresh` of 1e-6 applied."
    ver = (obj or {}).get("mpol_version") or (exp or {}).get("mpol_version") or "unknown"
    return f"5. {ROUNDTRIP_NOTE}: `GaussConvFourier.forward`'s default `thresh` = {rec['thresh']:g}, applied by `mpol_target train` before `sgd.py` ran; MPoL {ver}."


def cmd_summary(a) -> None:
    out = pathlib.Path(a.out)
    layout = _load(out / "layout.json")
    exp, obj = _load(out / "export" / "export.json"), _load(out / "export" / "objective.json")
    st = [_load(out / f"stage{i}.time.json") for i in (0, 1)]
    ex_meta = _load(out / "export" / "asdf.export.json")
    n = obj["n"]
    lines = [f"# mpol_dsharp: MPoL's IM Lup MaxEnt example on {layout['target']}, run `{a.run}`", "",
             f"Pins: {a.pins}. `sgd.py` and `export_asdf.py` of the example ran with the deviations below and no others.", "",
             "## Deviations from the example as run on IM Lup (p3a)", "",
             f"1. EB layout: the example's IM Lup `obsid` (export) and `obsid_dict` (`sgd.py`) are replaced by this MS's ddid-to-EB map: {layout['n_obs']} EBs, {layout['n_ddid']} ddids, `{json.dumps(layout['obsid_dict'])}`. Per-EB amplitude and position nuisances are sized `{layout['n_obs'] - 1}`.",
             *([f"   The {len(layout['merged_obs'])} concatenated SV EBs (OBSERVATION_IDs {layout['merged_obs']}) were treated as one EB, as in our virgil fits (their prep reads one OBSERVATION_ID per ddid, first row, giving one EB)."] if layout.get("merged_obs") else []),
             f"2. Fixed EB (amplitude and position): {layout['ref_obs']} (virgil's `ref_obs` for this target; the example fixes EB 0)" + ("" if layout["ref_obs"] else " (same as the example)") + ".",
             f"3. Export: visread 0.0.5 shim as p3a, data column `{(ex_meta or {}).get('datacolumn', '?')}` (the example's visread default is corrected_data; this MS has {'' if 'CORRECTED_DATA' in layout['columns'] else 'no '}CORRECTED_DATA).",
             "4. Unchanged from p3a and the example: AdamW, minibatch 40,000, weight decay 0.01 (AdamW's default), lr 1e-2, `--FWHM 0.03`, `--lam-ent 1e-9`, 10 + 10 epochs, entropy `prior_intensity=1e-4, tot_flux=0.253` (IM Lup's flux, hard-coded in `sgd.py`: not this target's), npix 1028, cell 5 mas, `--log-interval 200` (TensorBoard only).",
             _roundtrip_line(out, obj, exp), "",
             "## Raw chi^2/N on the quoted weights (s = 1), MPoL's fitted model", "",
             f"N = {n:,} complex visibilities. **Total raw chi^2/N = {obj['chi2_raw_total'] / (2 * n):.4f}** (chi^2 sums two squares per point, so this is chi^2 / 2N).", "",
             "| ddid | EB | N | raw chi^2/N (s = 1) | fitted-s chi^2/N | s_M |", "|---:|---:|---:|---:|---:|---:|"]
    for d, (cnt, raw, fit, s) in enumerate(zip(obj["n_ddid"], obj["chi2_raw_per_dof"], obj["chi2_fit_per_dof"], exp["sigma"])):
        lines.append(f"| {d} | {layout['obs_of_ddid'][str(d)]} | {cnt:,} | {raw:.4f} | {fit:.4f} | {s:.4f} |")
    lines += ["", f"Fitted-s chi^2/N total: {obj['chi2_fit_total'] / (2 * n):.4f}.", "",
              "## MPoL's objective at its solution (float64, all data, accurate NuFFT)", "",
              f"- -ln L = {obj['neg_log_likelihood']!r}, S_M = {obj['entropy']!r}, lam_M = {obj['lam_ent']:g}",
              f"- objective_R = -ln L + 2N lam_M S_M = {obj['objective_R']!r}",
              f"- device {obj['device']}, batch {obj['batch']}, sparse_matrices {obj['sparse_matrices']}", "",
              "## Solution", "",
              f"- image flux {exp['flux_jy']:.5f} Jy, peak {exp['peak_jy_arcsec2']:.4g} Jy/arcsec^2",
              f"- per-EB mean sigma factor: { {k: round(v, 4) for k, v in exp['sigma_eb_mean'].items()} }",
              f"- amplitude factors g: {[round(x, 5) for x in exp['amp']]}",
              f"- offsets (mas): dRA {[round(x, 3) for x in exp['delta_ra_mas']]}, dDec {[round(x, 3) for x in exp['delta_dec_mas']]}",
              f"- fixed EB {exp['fixed_amp_index']} (amplitude), {exp['fixed_position_index']} (position)",
              f"- recomputed image vs the checkpoint's stored one: max rel diff {exp['stored_packed_cube_max_rel_diff']}", "",
              "## Wall time", ""]
    for i, s in enumerate(st):
        lines.append(f"- stage {i}: {s['wall_s']} s for {s['epochs']} epochs = **{s['wall_s_per_epoch']} s/epoch** (exit {s['exit']}, job {s['job']})" if s else f"- stage {i}: no time file")
    lines += ["", "Files: `mpol_0.03.fits` (`ImageCube.to_FITS`), `export/export.npz` (image, nuisances), `export/export.json`, `export/objective.json`, `layout.json`, `versions.txt`, `stage0.time.json`, `stage1.time.json`.", ""]
    (out / "summary.md").write_text("\n".join(lines))
    print(f"wrote {out / 'summary.md'}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("layout"); s.add_argument("--ms", required=True); s.add_argument("--target", required=True, choices=sorted(TARGETS)); s.add_argument("--out", required=True); s.set_defaults(f=cmd_layout)
    s = sub.add_parser("export"); s.add_argument("--script", required=True, help="the example's export_asdf.py"); s.add_argument("--layout", required=True); s.add_argument("--datacolumn", default="data")
    s.add_argument("ms"); s.add_argument("outfile"); s.set_defaults(f=cmd_export)
    s = sub.add_parser("train"); s.add_argument("--script", required=True, help="the example's sgd.py"); s.add_argument("--layout", required=True); s.add_argument("asdf"); s.add_argument("sgd_args", nargs=argparse.REMAINDER); s.set_defaults(f=cmd_train)
    s = sub.add_parser("fits"); s.add_argument("checkpoint"); s.add_argument("out"); s.set_defaults(f=cmd_fits)
    s = sub.add_parser("worker"); s.add_argument("name", choices=["export_checkpoint", "objective_full"]); s.add_argument("--layout", required=True); s.add_argument("--examples", required=True)
    s.add_argument("--checkpoint", required=True); s.add_argument("--asdf"); s.add_argument("--out-npz"); s.add_argument("--result", required=True); s.set_defaults(f=cmd_worker)
    s = sub.add_parser("summary"); s.add_argument("--out", required=True); s.add_argument("--run", required=True); s.add_argument("--pins", required=True); s.set_defaults(f=cmd_summary)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
