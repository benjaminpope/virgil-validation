"""MPoL's IM Lup example on the other DSHARP targets (``external_bridge.mpol_target``, OzSTAR job ``mpol_dsharp``).

The example hard-codes IM Lup's execution blocks (EBs) in ``export_asdf.py`` and ``sgd.py``. The job changes exactly those
two literals and ``Net``'s fixed EB. These tests check, without a GPU or CASA:

* the layout of each target, from the ddid-to-EB maps of the DSHARP measurement sets (``obs_of_ddid`` of the prep
  ``info.json``), and that a measurement set that disagrees with the table, or that the example's ``Net`` cannot walk, is refused;
* the source patches: the replaced text must occur once, for IM Lup the patched files are the same programs as the
  example's (syntax trees equal), and for the others undoing the replacement gives the example's text back, so nothing else changed;
* ``Net``, sized from each layout, has ``n_obs - 1`` amplitude and position nuisances and fixes the reference EB: its
  ``adjust_amplitudes`` leaves the fixed EB's model visibilities alone and scales the others by their own factor. One EB
  (HL Tau Band 6) gives zero-length nuisance vectors, which the example's ``hsplit``/``cat`` must carry.

The last two need MPoL-dev/examples at the pinned commit (``MPOL_EXAMPLES``) and, for ``Net``, MPoL (`.venv-mpol`).
"""

import ast
import json
import os
import pathlib
import subprocess
import textwrap

import pytest

from external_bridge import _subprocess as sp
from external_bridge import mpol_target as mt

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXAMPLES = pathlib.Path(os.environ.get("MPOL_EXAMPLES", ROOT / ".external" / "mpol-examples"))
WORKER_DIR = ROOT / "src" / "external_bridge"
EX = EXAMPLES / "04-IMLup-multi-EB"


def _commit():
    try:
        out = subprocess.run(["git", "-C", str(EXAMPLES), "rev-parse", "HEAD"], capture_output=True, text=True)
    except OSError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


needs_examples = pytest.mark.skipif(_commit() != mt.EXAMPLES_COMMIT, reason=f"MPoL-dev/examples not cloned at {mt.EXAMPLES_COMMIT[:8]} in {EXAMPLES}")
needs_mpol = pytest.mark.skipif(not sp.available("mpol", "mpol"), reason="MPoL not installed (scripts/setup_external.sh mpol)")

# DATA_DESC_ID -> OBSERVATION_ID of the four measurement sets (prep job, casatools 6.7.0-31: the first row of each ddid).
# HL Tau B6 is the merged map: its ddids really span OBSERVATION_IDs 0-8 (9 concatenated SV EBs), treated as one EB.
OBS_OF_DDID = {
    "hd163296": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9],
    "as209": [0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6],
    "hltau_b6": [0, 0, 0, 0],
    "rulup": [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
    "imlup": [0] * 5 + [1] * 6 + [2] * 2 + [3] * 2 + [4] * 3 + [5] * 4 + [6] * 4,
}
REF = {"hd163296": 9, "as209": 5, "hltau_b6": 0, "rulup": 3, "imlup": 0}


def layout_of(target):
    return mt.build_layout(target, dict(enumerate(OBS_OF_DDID[target])))


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="reference")
@pytest.mark.parametrize("target", sorted(OBS_OF_DDID))
def test_layout_matches_the_table_and_the_example_for_imlup(target):
    lay = layout_of(target)
    assert lay["ref_obs"] == REF[target]
    assert lay["n_obs"] == mt.TARGETS[target]["n_obs"] and lay["n_ddid"] == mt.TARGETS[target]["n_ddid"]
    walked = [o for o, ddids in mt.obsid_dict_of(lay).items() for _ in ddids]  # what Net's ddid2obsid is built from
    assert walked == OBS_OF_DDID[target]
    if target == "imlup":
        assert mt._literal(lay).replace(" ", "") == mt.IMLUP_DICT_TEXT.replace(" ", "")


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="control")
def test_layout_refuses_a_measurement_set_that_disagrees():
    good = dict(enumerate(OBS_OF_DDID["rulup"]))
    with pytest.raises(ValueError, match="4 and 16|has 3 EBs"):
        mt.build_layout("rulup", {d: min(o, 2) for d, o in good.items()})  # one EB fewer than the table
    with pytest.raises(ValueError, match="not 0..n-1 in order"):
        mt.build_layout("rulup", {d: (o if o != 1 else 5) for d, o in good.items()})  # a gap in the EB numbers
    with pytest.raises(ValueError, match="not 0..n-1 in order"):
        mt.build_layout("rulup", {d: 3 - o for d, o in good.items()})  # Net's walk of obsid_dict would permute the ddids
    with pytest.raises(ValueError, match="ddids are"):
        mt.build_layout("rulup", {d + 1: o for d, o in good.items()})
    with pytest.raises(ValueError, match="unknown target"):
        mt.build_layout("hltau_b7", good)


SNIPPET_EXPORT = f"    {mt.EXPORT_LINE}\n    other = 1\n"
SNIPPET_SGD = f"    {mt.SGD_LINE}\n    model = Net(coords, obsid_dict=obsid_dict, {mt.SGD_NET_TAIL}\n"


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="reference")
def test_patch_replaces_each_literal_once_and_nothing_else():
    lay = layout_of("hd163296")
    ex = mt.patch_export_source(SNIPPET_EXPORT, lay)
    assert ex.endswith("    other = 1\n") and "5:[18" not in ex and "{0: [0, 1], 1: [2, 3]" in ex
    sg = mt.patch_sgd_source(SNIPPET_SGD, lay)
    assert "fixed_amp_index=9, fixed_position_index=9).to(device)" in sg
    sg0 = mt.patch_sgd_source(SNIPPET_SGD, layout_of("hltau_b6"))  # reference EB 0: Net's own defaults, no new keywords
    assert "fixed_" not in sg0
    for bad in ("", SNIPPET_EXPORT + SNIPPET_EXPORT):
        with pytest.raises(ValueError, match="exactly once"):
            mt.patch_export_source(bad, lay)
    with pytest.raises(ValueError, match="exactly once"):
        mt.patch_sgd_source(SNIPPET_SGD.replace(mt.SGD_NET_TAIL, "freeze_positions=False)"), lay)


@pytest.mark.validates("external_bridge.mpol_target", roots=["mpol"], kind="reference")
@needs_examples
def test_patched_example_is_the_same_program_for_imlup_and_differs_only_in_the_literals_otherwise():
    for name, patch, line in (("casa_analysis/src/export_asdf.py", mt.patch_export_source, mt.EXPORT_LINE), ("mpol_analysis/src/sgd.py", mt.patch_sgd_source, mt.SGD_LINE)):
        src = (EX / name).read_text()
        lay = layout_of("imlup")
        assert ast.dump(ast.parse(patch(src, lay))) == ast.dump(ast.parse(src))  # IM Lup: the generalisation is a no-op
        for target in ("hd163296", "as209", "hltau_b6", "rulup"):
            lay = layout_of(target)
            new = patch(src, lay)
            undone = new.replace(f"{line.split(' = ')[0]} = {mt._literal(lay)}", line)
            undone = undone.replace(f", fixed_amp_index={lay['ref_obs']}, fixed_position_index={lay['ref_obs']}", "")
            assert undone == src, f"{name}: {target} changed more than the layout"


NET_CHECK = """
    import sys, json, torch, mpol_worker as w
    examples, layout = sys.argv[1], json.loads(sys.argv[2])
    obsid_dict = {int(k): v for k, v in layout["obsid_dict"].items()}
    ref, n_obs, n_ddid = layout["ref_obs"], layout["n_obs"], layout["n_ddid"]
    net, _ = w._net(dict(examples_dir=examples, npix=64, obsid_dict=obsid_dict, ref_obs=ref))
    assert net.log10_amp_factors.shape == (n_obs - 1,) and net.delta_ra.shape == (n_obs - 1,) and net.delta_dec.shape == (n_obs - 1,)
    assert net.log10_sigma_factors.shape == (n_ddid,)
    assert net.fixed_amp_index == ref and net.fixed_position_index == ref
    with torch.no_grad():
        net.log10_amp_factors.copy_(torch.linspace(0.01, 0.05, n_obs - 1))
        ddid = torch.arange(n_ddid)
        vis, weight = torch.ones(n_ddid, dtype=torch.complex128), torch.ones(n_ddid, dtype=torch.float64)
        out, _ = net.adjust_amplitudes(ddid, vis, weight)
    others = [o for o in range(n_obs) if o != ref]
    factor = {o: 10.0 ** (0.01 + 0.04 * i / max(n_obs - 2, 1)) for i, o in enumerate(others)}
    want = [1.0 if net.ddid2obsid[d].item() == ref else factor[net.ddid2obsid[d].item()] for d in range(n_ddid)]
    got = out.real.tolist()
    assert all(abs(g - w_) < 1e-12 for g, w_ in zip(got, want)), (got, want)
    assert [net.ddid2obsid[d].item() for d in range(n_ddid)] == [int(layout["obs_of_ddid"][str(d)]) for d in range(n_ddid)]
    print("ok")
"""


@pytest.mark.validates("external_bridge.mpol_target", roots=["mpol"], kind="reference", tier="B")
@needs_examples
@needs_mpol
@pytest.mark.parametrize("target", ["hd163296", "as209", "hltau_b6", "rulup", "imlup"])
def test_net_nuisance_layout_fixes_the_reference_eb(target):
    code = f"import sys; sys.path.insert(0, {str(WORKER_DIR)!r})\n" + textwrap.dedent(NET_CHECK)
    out = subprocess.run([sp.python("mpol"), "-c", code, str(EXAMPLES), json.dumps(layout_of(target))], capture_output=True, text=True, env=sp._env("mpol"), cwd=WORKER_DIR)
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.strip().endswith("ok")


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="reference")
def test_worker_task_carries_the_layout_and_the_reference_eb():
    lay = layout_of("as209")
    t = mt.worker_task("objective_full", lay, "/ex", "/c.pt", asdf="/a.asdf")
    assert t["ref_obs"] == 5 and set(t["obsid_dict"]) == {str(i) for i in range(7)} and t["asdf"] == "/a.asdf" and t["lam_ent"] == 1e-9
    assert mt.worker_task("export_checkpoint", lay, "/ex", "/c.pt", out_npz="/o.npz")["out_npz"] == "/o.npz"
    with pytest.raises(ValueError):
        mt.worker_task("asdf_vs_npz", lay, "/ex", "/c.pt")


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="reference")
def test_summary_reports_every_ddid_the_deviations_and_the_stage_times(tmp_path):
    lay = layout_of("hltau_b6")
    lay.update(columns=["DATA"], ms="x.ms", merged_obs=list(range(9)))
    n_dd = lay["n_ddid"]
    (tmp_path / "export").mkdir()
    (tmp_path / "layout.json").write_text(json.dumps(lay))
    (tmp_path / "export" / "asdf.export.json").write_text(json.dumps({"datacolumn": "data"}))
    (tmp_path / "export" / "export.json").write_text(json.dumps(dict(
        sigma=[1.0 + 0.1 * d for d in range(n_dd)], flux_jy=0.7, peak_jy_arcsec2=3.0, sigma_eb_mean={"0": 1.15}, amp=[1.0], delta_ra_mas=[0.0], delta_dec_mas=[0.0],
        fixed_amp_index=0, fixed_position_index=0, stored_packed_cube_max_rel_diff=1e-4)))
    (tmp_path / "export" / "objective.json").write_text(json.dumps(dict(
        n=400, n_ddid=[100] * n_dd, chi2_raw_per_dof=[3.0] * n_dd, chi2_fit_per_dof=[1.0] * n_dd, chi2_raw_total=2400.0, chi2_fit_total=800.0,
        neg_log_likelihood=-1.0, entropy=2.0, lam_ent=1e-9, objective_R=-3.0, device="cuda", batch=10**6, sparse_matrices=True)))
    (tmp_path / "roundtrip_imag_tol.json").write_text(json.dumps({"thresh": 1e-5, "mpol_default": 1e-6}))
    obj_p = tmp_path / "export" / "objective.json"
    obj_p.write_text(json.dumps({**json.loads(obj_p.read_text()), "mpol_version": "0.3.1"}))
    for i in (0, 1):
        (tmp_path / f"stage{i}.time.json").write_text(json.dumps(dict(stage=i, exit=0, epochs=10, wall_s=100 * (i + 1), wall_s_per_epoch=10.0 * (i + 1), job="1")))
    mt.main(["summary", "--out", str(tmp_path), "--run", "t", "--pins", "vv@abc+mpol-examples@5a7c3f0"])
    text = (tmp_path / "summary.md").read_text()
    assert "Total raw chi^2/N = 3.0000" in text and "Fitted-s chi^2/N total: 1.0000" in text
    assert text.count("\n| ") == n_dd + 1  # header + one row per ddid
    assert "reference EB" not in text and "Fixed EB (amplitude and position): 0" in text and "same as the example" in text
    assert "treated as one EB" in text and "[0, 1, 2, 3, 4, 5, 6, 7, 8]" in text
    assert "10.0 s/epoch" in text and "20.0 s/epoch" in text and "`data`" in text
    assert "relaxed 1e-6 -> 1e-5" in text and "`thresh` = 1e-05" in text and "MPoL 0.3.1" in text
    (tmp_path / "roundtrip_imag_tol.json").unlink()
    mt.main(["summary", "--out", str(tmp_path), "--run", "t", "--pins", "p"])
    assert "relaxed" not in (tmp_path / "summary.md").read_text() and "predates the relaxation" in (tmp_path / "summary.md").read_text()


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="reference")
def test_ddids_spanning_several_obs_ids_merge_only_for_a_flagged_target():
    spanning = {d: {0, 1, 2} for d in range(4)}
    obs, merged = mt.resolve_ddid_obs("hltau_b6", spanning)
    assert obs == {d: 0 for d in range(4)} and merged == [0, 1, 2]
    assert mt.build_layout("hltau_b6", obs)["n_obs"] == 1
    assert mt.resolve_ddid_obs("hltau_b6", {d: {0} for d in range(4)}) == ({d: 0 for d in range(4)}, [])
    assert mt.TARGETS["hltau_b6"]["merge_obs"] and not any(v.get("merge_obs") for k, v in mt.TARGETS.items() if k != "hltau_b6")


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="control")
def test_ddids_spanning_several_obs_ids_are_refused_for_other_targets():
    for target in ("rulup", "imlup"):
        with pytest.raises(SystemExit, match="span several EBs"):
            mt.resolve_ddid_obs(target, {d: {0, 1} for d in range(16)})


class _FakeTable:
    """Stands in for casatools.table over an in-memory MS (``store``: path -> list of (ant1, ant2))."""

    def __init__(self, store):
        self.store, self.cur = store, None

    def open(self, path, nomodify=True):
        self.cur = path

    def close(self):
        self.cur = None

    def getcol(self, name):
        import numpy as np

        i = 0 if name == "ANTENNA1" else 1
        return np.array([r[i] for r in self.store[self.cur]])

    def nrows(self):
        return len(self.store[self.cur])


class _FakeMs:
    """Stands in for casatools.ms: ``split`` writes the baseline-selected rows."""

    def __init__(self, store, bad=False):
        self.store, self.bad, self.cur, self.sel = store, bad, None, None

    def open(self, path):
        self.cur = path

    def close(self):
        self.cur = None

    def msselect(self, sel):
        self.sel = sel

    def split(self, outputms, whichcol):
        assert self.sel == {"baseline": "*&"}
        rows = [r for r in self.store[self.cur] if r[0] != r[1]]
        self.store[outputms] = rows[:-1] if self.bad else rows


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="reference")
def test_cross_only_ms_drops_autocorrelations_into_a_copy(tmp_path):
    store = {"in.ms": [(0, 0), (0, 1), (1, 1), (1, 2)]}
    out, n = mt.cross_only_ms("in.ms", str(tmp_path), table=lambda: _FakeTable(store), ms_tool=lambda: _FakeMs(store))
    assert n == 2 and out != "in.ms" and out.startswith(str(tmp_path))
    assert store[out] == [(0, 1), (1, 2)]
    assert len(store["in.ms"]) == 4  # original untouched


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="control")
def test_cross_only_ms_makes_no_copy_without_autocorrelations(tmp_path):
    store = {"in.ms": [(0, 1), (1, 2)]}
    out, n = mt.cross_only_ms("in.ms", str(tmp_path), table=lambda: _FakeTable(store), ms_tool=lambda: _FakeMs(store))
    assert (out, n) == ("in.ms", 0) and list(store) == ["in.ms"] and not list(tmp_path.iterdir())


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="control")
def test_cross_only_ms_refuses_a_copy_with_the_wrong_row_count(tmp_path):
    store = {"in.ms": [(0, 0), (0, 1), (1, 2)]}
    with pytest.raises(RuntimeError, match="expected 2"):
        mt.cross_only_ms("in.ms", str(tmp_path), table=lambda: _FakeTable(store), ms_tool=lambda: _FakeMs(store, bad=True))
    assert not list(tmp_path.iterdir())  # scratch cleaned up


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="control")
def test_cross_only_ms_refuses_early_when_the_scratch_is_too_small(tmp_path, monkeypatch):
    ms = tmp_path / "in.ms"
    ms.mkdir()
    (ms / "table.f16").write_bytes(b"x" * 1000)
    monkeypatch.setattr(mt.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    store = {str(ms): [(0, 0), (0, 1)]}
    with pytest.raises(SystemExit, match="--tmp"):
        mt.cross_only_ms(str(ms), str(tmp_path), table=lambda: _FakeTable(store), ms_tool=lambda: _FakeMs(store))
    assert [p.name for p in tmp_path.iterdir()] == ["in.ms"]  # nothing was started


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="guard")
def test_cross_only_ms_prefers_jobfs_over_tmpdir(tmp_path, monkeypatch):
    jobfs, other = tmp_path / "jobfs", tmp_path / "tmp"
    jobfs.mkdir(), other.mkdir()
    monkeypatch.setenv("JOBFS", str(jobfs))
    monkeypatch.setenv("TMPDIR", str(other))
    store = {"in.ms": [(0, 0), (0, 1)]}
    out, n = mt.cross_only_ms("in.ms", table=lambda: _FakeTable(store), ms_tool=lambda: _FakeMs(store))
    assert n == 1 and out.startswith(str(jobfs)) and not list(other.iterdir())


ROUNDTRIP_CODE = textwrap.dedent("""
    import json, torch
    from mpol.coordinates import GridCoords
    from mpol.images import GaussConvFourier
    from external_bridge import mpol_target as mt

    layer = GaussConvFourier(GridCoords(cell_size=0.005, npix=8), 0.03, 0.03)  # real layer, float32
    cube = torch.rand(1, 8, 8)
    real_ifftn = torch.fft.ifftn

    def run(imag):
        # the round trip leaves a chosen imaginary part; the real part is MPoL's own
        torch.fft.ifftn = lambda x, dim=None: torch.complex(real_ifftn(x, dim=dim).real, torch.full(x.shape, imag))
        try:
            out = layer(cube)
            return "ok" if torch.equal(out, real_ifftn(torch.fft.fftn(cube, dim=(1, 2)) * layer.taper_2D, dim=(1, 2)).real) else "wrong real part"
        except AssertionError as e:
            return "raised: " + str(e)

    before = run(2e-6)
    assert mt.relax_roundtrip_tolerance() == 1e-5
    print(json.dumps([before, run(2e-6), run(2e-5)]))
""")


@needs_mpol
@pytest.mark.validates("external_bridge.mpol_target", roots=["mpol"], kind="reference")
def test_roundtrip_tolerance_relaxed():
    """MPoL's round-trip assertion rejects 2e-6 imaginary round-off by default, passes it once relaxed, and still raises above 1e-5."""
    out = subprocess.run([sp.python("mpol"), "-c", ROUNDTRIP_CODE], capture_output=True, text=True, env={**sp._env("mpol"), "PYTHONPATH": str(ROOT / "src")}, cwd=WORKER_DIR)
    assert out.returncode == 0, out.stderr[-2000:]
    before, after_ok, after_big = json.loads(out.stdout.strip().splitlines()[-1])
    assert before.startswith("raised") and after_ok == "ok" and after_big.startswith("raised") and "max imaginary value" in after_big


# ---------------------------------------------------------------- the changed objective (weight decay, matched entropy)

def _virgil_maxent(f, w, F):
    """virgil's MaxEntropy on a sqrt LinearImage (flat default): w sum [b ln(b/q) - b + q], b = f/F, q = 1/n."""
    import numpy as np

    b, q = f / F, 1.0 / f.size
    return w * float(np.sum(b * np.log(b / q) - b + q))


def _mpol_penalty(f, lam, prior, tot_flux, n_vis, omega):
    """MPoL's full-data entropy penalty 2 N lam S_M, S_M = (1/F_M) sum I ln(I/p), I = f/Omega (losses.entropy)."""
    import numpy as np

    i = f / omega
    return 2 * n_vis * lam * float(np.sum(i * np.log(i / prior)) / tot_flux)


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="reference")
def test_matched_entropy_is_virgils_penalty_up_to_a_constant():
    import numpy as np

    rng = np.random.default_rng(3)
    npix, cell, w, F, N = 16, 0.005, 3e4, 0.62, 24_855_945
    m = mt.matched_entropy(w, F, N, cell_arcsec=cell, npix=npix)
    assert m["tot_flux"] == F and np.isclose(m["lam_ent"], w * cell**2 / (2 * N)) and np.isclose(m["prior_intensity"], np.e * F / (npix**2 * cell**2))
    images = [F * rng.dirichlet(np.ones(npix**2)) * rng.uniform(0.5, 2.0) for _ in range(4)]
    diff = [_mpol_penalty(f, m["lam_ent"], m["prior_intensity"], m["tot_flux"], N, cell**2) - _virgil_maxent(f, w, F) for f in images]
    assert np.ptp(diff) < 1e-9 * max(abs(_virgil_maxent(f, w, F)) for f in images)  # the same function of the image
    # and the example's settings are not: 6x weaker per Jy at HD 163296's flux and N, with a 640x fainter default
    ex = mt.EXAMPLE_OBJECTIVE
    d_ex = [_mpol_penalty(f, ex["lam_ent"], ex["prior_intensity"], ex["tot_flux"], N, cell**2) - _virgil_maxent(f, w, F) for f in images]
    assert np.ptp(d_ex) > 1e-3 * max(abs(_virgil_maxent(f, w, F)) for f in images)
    with pytest.raises(ValueError):
        mt.matched_entropy(0.0, F, N)


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="reference")
def test_start_flux_is_crosschecks_auto_flux():
    import numpy as np
    from crosscheck import dsharp as ds

    rng = np.random.default_rng(0)
    u, v = rng.normal(size=5000) * 1e5, rng.normal(size=5000) * 1e5
    vis, wt = rng.normal(0.6, 0.1, 5000) + 1j * rng.normal(size=5000), rng.uniform(0.5, 2, 5000)
    assert mt.start_flux(u, v, vis, wt) == ds.auto_flux(u, v, vis, wt)


SNIPPET_OBJ = f"    {mt.SGD_LINE}\n    loss = a + lam_ent * losses.entropy(\n            model.icube.packed_cube, {mt.SGD_ENTROPY_TEXT}\n        )\n    {mt.SGD_OPTIMIZER_LINE}\n"


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="reference")
def test_patch_sets_weight_decay_and_entropy_only_when_changed():
    lay = layout_of("hltau_b6")
    plain = mt.patch_sgd_source(SNIPPET_OBJ, lay)
    assert mt.patch_sgd_source(SNIPPET_OBJ, lay, mt.objective_config()) == plain  # the example's objective: no change
    wd0 = mt.patch_sgd_source(SNIPPET_OBJ, lay, mt.objective_config(weight_decay=0.0))
    assert "AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)" in wd0 and mt.SGD_ENTROPY_TEXT in wd0
    cfg = mt.objective_config(weight_decay=0.0, match_weight=3e4, ref_flux=0.75, n_vis=48_100_000)
    full = mt.patch_sgd_source(SNIPPET_OBJ, lay, cfg)
    assert f"prior_intensity={cfg['prior_intensity']!r}, tot_flux=0.75" in full and mt.SGD_ENTROPY_TEXT not in full
    assert full.replace(", weight_decay=0.0", "").replace(f"prior_intensity={cfg['prior_intensity']!r}, tot_flux=0.75", mt.SGD_ENTROPY_TEXT) == plain
    with pytest.raises(ValueError, match="exactly once"):
        mt.patch_sgd_source(SNIPPET_OBJ.replace(mt.SGD_OPTIMIZER_LINE, ""), lay, cfg)
    with pytest.raises(ValueError):
        mt.objective_config(weight_decay=-1.0)
    with pytest.raises(ValueError):
        mt.objective_config(match_weight=3e4)  # no flux or N


@pytest.mark.validates("external_bridge.mpol_target", roots=["mpol"], kind="reference")
@needs_examples
def test_patched_example_with_the_changed_objective_differs_only_there():
    src = (EX / "mpol_analysis/src/sgd.py").read_text()
    lay = layout_of("imlup")
    cfg = mt.objective_config(weight_decay=0.0, match_weight=3e4, ref_flux=0.2375, n_vis=42_421_131)
    new = mt.patch_sgd_source(src, lay, cfg)
    undone = new.replace(", weight_decay=0.0)", ")").replace(f"prior_intensity={cfg['prior_intensity']!r}, tot_flux={cfg['tot_flux']!r}", mt.SGD_ENTROPY_TEXT)
    assert ast.dump(ast.parse(undone)) == ast.dump(ast.parse(src))


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="reference")
def test_with_lam_ent_replaces_or_appends():
    assert mt.with_lam_ent(["--lr", "1e-2", "--lam-ent", "1e-9", "--epochs", "10"], 2.5e-8) == ["--lr", "1e-2", "--lam-ent", "2.5e-08", "--epochs", "10"]
    assert mt.with_lam_ent(["--lr", "1e-2"], 1e-8)[-2:] == ["--lam-ent", "1e-08"]


def _train_args(**kw):
    import types

    base = dict(weight_decay=None, match_virgil_weight=None, ref_flux=None, script="sgd.py", asdf="x.asdf", sgd_args=[])
    return types.SimpleNamespace(**{**base, **kw})


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="control")
def test_resolve_objective_records_stage0_and_holds_stage1_to_it(tmp_path):
    calls = []

    def measure():
        calls.append(1)
        return 0.6222, 24_855_945

    assert mt.resolve_objective(_train_args(), tmp_path, measure) is None and not (tmp_path / mt.OBJECTIVE_FILE).exists()
    cfg = mt.resolve_objective(_train_args(weight_decay=0.0, match_virgil_weight=3e4), tmp_path, measure)
    rec = json.loads((tmp_path / mt.OBJECTIVE_FILE).read_text())
    assert rec == cfg and cfg["mode"] == "changed" and cfg["weight_decay"] == 0.0 and cfg["ref_flux"] == 0.6222 and cfg["n_vis"] == 24_855_945 and len(calls) == 1
    again = mt.resolve_objective(_train_args(weight_decay=0.0, match_virgil_weight=3e4), tmp_path, measure)
    assert again == cfg and len(calls) == 1  # stage 1 reuses the record, does not re-measure
    for bad in (_train_args(), _train_args(weight_decay=0.01, match_virgil_weight=3e4), _train_args(weight_decay=0.0, match_virgil_weight=1e5), _train_args(weight_decay=0.0)):
        with pytest.raises(SystemExit):
            mt.resolve_objective(bad, tmp_path, measure)
    other = tmp_path / "given"
    cfg2 = mt.resolve_objective(_train_args(weight_decay=0.0, match_virgil_weight=3e4, ref_flux=0.7), other, measure)
    assert cfg2["ref_flux"] == 0.7 and cfg2["tot_flux"] == 0.7
    with pytest.raises(SystemExit):
        mt.resolve_objective(_train_args(ref_flux=0.7), tmp_path / "x", measure)


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="reference")
def test_worker_task_and_summary_carry_the_changed_objective(tmp_path):
    lay = layout_of("as209")
    cfg = mt.objective_config(weight_decay=0.0, match_weight=3e4, ref_flux=0.26, n_vis=44_044_146)
    t = mt.worker_task("objective_full", lay, "/ex", "/c.pt", asdf="/a.asdf", objective=cfg)
    assert t["lam_ent"] == cfg["lam_ent"] and t["entropy_prior"] == cfg["prior_intensity"] and t["entropy_tot_flux"] == 0.26 and t["weight_decay"] == 0.0
    t0 = mt.worker_task("objective_full", lay, "/ex", "/c.pt", asdf="/a.asdf")
    assert (t0["lam_ent"], t0["entropy_prior"], t0["entropy_tot_flux"], t0["weight_decay"]) == (1e-9, 1e-4, 0.253, 0.01)
    assert (t["match_virgil_weight"], t["ref_flux"], t["n_vis"]) == (3e4, 0.26, 44_044_146)
    # the summary's input is what the worker returns: the provenance keys come from the task
    lines = mt._objective_lines({k: t[k] for k in ("lam_ent", "entropy_prior", "entropy_tot_flux", "weight_decay", "match_virgil_weight", "ref_flux", "n_vis")})
    assert len(lines) == 2 and "weight decay 0 " in lines[1] and "w = 30000" in lines[1] and "--lam-ent 1e-9" not in lines[0]
    assert len(mt._objective_lines({})) == 1 and "weight decay 0.01" in mt._objective_lines({})[0]


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="reference")
def test_lam_ent_in():
    assert mt._lam_ent_in(["--lam-ent", "1e-8", "--FWHM", "0.03"]) == 1e-8 and mt._lam_ent_in(["--FWHM", "0.03"]) is None


@pytest.mark.validates("external_bridge.mpol_target", roots=["mathematics"], kind="control")
def test_stage_consistency_and_finite_inputs(tmp_path):
    with pytest.raises(SystemExit):  # stage 1 asks for a changed objective but stage 0 recorded none
        mt.resolve_objective(_train_args(match_virgil_weight=3e4, sgd_args=["--load-checkpoint", "chk0.pt"]), tmp_path, measure=lambda: (0.26, 10))
    mt.resolve_objective(_train_args(match_virgil_weight=3e4, ref_flux=0.7), tmp_path, measure=lambda: (0.26, 10))
    with pytest.raises(SystemExit):  # stage 0 gave --ref-flux, stage 1 omits it
        mt.resolve_objective(_train_args(match_virgil_weight=3e4), tmp_path, measure=lambda: (0.26, 10))
    assert mt.resolve_objective(_train_args(match_virgil_weight=3e4, ref_flux=0.7), tmp_path)["ref_flux"] == 0.7
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mt.matched_entropy(bad, 0.26, 10)
        with pytest.raises(ValueError):
            mt.matched_entropy(3e4, bad, 10)
        with pytest.raises(ValueError):
            mt.objective_config(weight_decay=bad)
