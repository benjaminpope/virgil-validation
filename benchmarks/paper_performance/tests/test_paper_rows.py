"""paper_rows.py: the results file the paper's macro generator reads (schema, ratios, validity)."""

import common
import paper_rows


def _row(tmp, code, warm, *, device="cpu", held=True, comparison="binary", case="B-sim-6", task="T3", acc=None,
         threads=1, job="100"):
    r = common.new_row(case=case, comparison=comparison, code=code, config="matched", threads=threads, t_cold=1.0,
                       t_warm=warm, threads_held=None if device == "gpu" else held, accuracy=acc or {},
                       settings={"task": task, "case_id": case, "device": device, "run": "r3", "slurm_job_id": job},
                       flags=["threads_not_held"] if held is False and device != "gpu" else [])
    common.write_row(r, out_dir=tmp)


def test_cpu_and_gpu_ratios_and_validity(tmp_path):
    _row(tmp_path, "virgil", [1.0, 1.0, 1.0])
    _row(tmp_path, "pmoired", [10.0, 10.0, 10.0])
    _row(tmp_path, "virgil", [0.5, 0.5, 0.5], device="gpu")
    res = paper_rows.build(tmp_path, "r3")
    assert res["schema_version"].startswith("1.")
    keys = {"task", "case", "package", "hardware", "threads_held", "t_warm_median", "t_cold_median", "t_fresh_median",
            "matched_objective", "script"}
    assert all(keys <= set(r) for r in res["rows"])
    c = {x["id"]: x for x in res["comparisons"]}
    assert c["binary-T3-B-sim-6-matched-cpu1-warm"]["ratio"] == 10.0
    gpu = c["binary-T3-B-sim-6-matched-gpu"]
    assert gpu["ratio"] == 20.0 and gpu["numerator"]["hardware"] == "cpu" and gpu["denominator"]["hardware"] == "gpu"
    assert gpu["valid"] and c["binary-T3-B-sim-6-matched-virgil-cpu-over-gpu"]["ratio"] == 2.0


def test_unheld_threads_invalidate(tmp_path):
    _row(tmp_path, "virgil", [1.0], held=False)
    _row(tmp_path, "pmoired", [10.0])
    res = paper_rows.build(tmp_path, "r3")
    row = next(r for r in res["rows"] if r["package"] == "virgil")
    assert row["threads_held"] is False
    cmp = next(x for x in res["comparisons"] if x["basis"] == "warm")
    assert cmp["valid"] is False and "threads" in cmp["why_invalid"]


def test_unmatched_objective_invalidates_and_mpol_gpu_pairs_gpu(tmp_path):
    hit = {"matched_objective": True, "objective_target": -1.0, "objective_reached": -1.0}
    _row(tmp_path, "virgil", [100.0], device="gpu", comparison="alma", case="IM-Lup", task="maxent", acc=hit)
    _row(tmp_path, "mpol", [300.0], device="gpu", comparison="alma", case="IM-Lup", task="maxent",
         acc={**hit, "matched_objective": False})
    res = paper_rows.build(tmp_path, "r3")
    cmp = next(x for x in res["comparisons"] if x["id"].endswith("-gpu"))
    assert cmp["numerator"] == {"package": "mpol", "hardware": "gpu", "threads": 1, "variant": None}
    assert cmp["ratio"] == 3.0 and cmp["valid"] is False and "matched objective" in cmp["why_invalid"]


def test_unknown_threads_invalidate_on_cpu(tmp_path):
    """A CPU comparison needs threads_held confirmed True; None (rows from before pinning) is not enough."""
    _row(tmp_path, "virgil", [1.0], held=None)
    _row(tmp_path, "pmoired", [10.0])
    cmp = next(x for x in paper_rows.build(tmp_path, "r3")["comparisons"] if x["basis"] == "warm")
    assert cmp["valid"] is False and "threads_held None" in cmp["why_invalid"]


def test_zero_or_missing_time_and_uncounted_tasks_invalidate(tmp_path):
    _row(tmp_path, "virgil", [0.0])
    _row(tmp_path, "pmoired", [10.0])
    cmp = next(x for x in paper_rows.build(tmp_path, "r3")["comparisons"] if x["basis"] == "warm")
    assert cmp["ratio"] is None and cmp["valid"] is False and "positive warm" in cmp["why_invalid"]
    other = tmp_path / "ladder"
    _row(other, "virgil", [1.0], comparison="imaging", case="I-sim-48", task="ladder")
    _row(other, "ehtim", [10.0], comparison="imaging", case="I-sim-48", task="ladder")
    cmp = next(x for x in paper_rows.build(other, "r3")["comparisons"] if x["basis"] == "warm")
    assert cmp["valid"] is False and "equal-work" in cmp["why_invalid"]


def test_a_failed_process_unmatches_the_group(tmp_path):
    hit = {"matched_objective": True, "objective_target": -1.0, "objective_reached": -1.0}
    for status in ("ok", "timeout"):
        r = common.new_row(case="IM-Lup", comparison="alma", code="mpol", config="maxent", threads=1, t_cold=1.0,
                           t_warm=[5.0] if status == "ok" else [], status=status, accuracy=hit if status == "ok" else
                           {**hit, "matched_objective": False}, settings={"task": "maxent", "device": "gpu", "run": "r3", "slurm_job_id": "100"})
        common.write_row(r, out_dir=tmp_path)
    row = paper_rows.build(tmp_path, "r3")["rows"][0]
    assert row["n_ok"] == 1 and row["n_processes"] == 2 and row["matched_objective"] is False


def test_time_to_tolerance_fields_pass_through(tmp_path):
    acc = {"t_at_tol_frac": {"0.001": 0.5, "0.0001": 2.0, "1e-05": None}, "j_start": 2.8e6, "j_conv": {"virgil": 2152.8, "ehtim": 2156.8},
           "j_target": {"0.001": 5000.0}, "tol_frac": "0.001", "target_reached": {"0.001": True}, "objective_target": 5000.0}
    _row(tmp_path, "virgil", [1.0], acc=acc)
    _row(tmp_path, "pmoired", [10.0])
    res = paper_rows.build(tmp_path, "r3")
    row = next(r for r in res["rows"] if r["package"] == "virgil")
    assert row["t_at_tol_frac"] == acc["t_at_tol_frac"] and row["j_conv"] == acc["j_conv"] and row["j_start"] == 2.8e6
    assert row["j_target"] == acc["j_target"] and row["tol_frac"] == "0.001"
    other = next(r for r in res["rows"] if r["package"] == "pmoired")
    assert "t_at_tol_frac" not in other


# ---- row selection: one run, one job per cell, one row per process, rows with provenance ----

def _write(tmp, name, **kw):
    """A virgil binary row written under an explicit file name (as ingest_rows.py names them)."""
    r = common.new_row(case="B-sim-6", comparison="binary", code="virgil", config="matched", threads=1, t_cold=1.0,
                       t_warm=kw.pop("warm", [1.0]), threads_held=True,
                       settings={"task": "T3", "case_id": "B-sim-6", "device": "cpu", "run": kw.pop("run", "r3"),
                                 **({"slurm_job_id": kw.pop("job")} if "job" in kw else {})},
                       provenance={"vv_commit": kw.pop("commit", "aaaaaaa1")})
    (tmp / name).write_text(__import__("json").dumps(r))




def test_clean_selection_gives_the_same_median_as_before(tmp_path):
    for i, w in enumerate((3.0, 1.0, 2.0)):
        _write(tmp_path, f"binary__B-sim-6__virgil__matched__t1__p{i}__r3.json", warm=[w], job="200")
    row = paper_rows.build(tmp_path, "r3")["rows"][0]
    assert row["t_warm_median"] == 2.0 and row["n_processes"] == 3
    assert paper_rows.build(tmp_path, "r3", select_jobs=["200"])["rows"][0]["t_warm_median"] == 2.0
    assert paper_rows.build(tmp_path, "r3")["run"]["slurm_job_ids"] == ["200"]


def test_a_stale_unsuffixed_row_from_another_job_raises(tmp_path):
    """The IM Lup hazard: a hand-rebuilt ``..__p0.json`` (older job) next to the new job's ``..__p1__r3gpu.json``."""
    _write(tmp_path, "binary__B-sim-6__virgil__matched__t1__p0.json", warm=[100.0], job="22286010", commit="bbbbbbb2")
    _write(tmp_path, "binary__B-sim-6__virgil__matched__t1__p1__r3.json", warm=[1.0], job="22340327")
    import pytest
    with pytest.raises(paper_rows.RowSelectionError, match="mixes jobs .*22286010.*22340327"):
        paper_rows.build(tmp_path, "r3")
    # an explicit job selection drops the stale row and pools only the intended job
    res = paper_rows.build(tmp_path, "r3", select_jobs=["22340327"])
    assert res["rows"][0]["t_warm_median"] == 1.0 and res["rows"][0]["n_processes"] == 1


def test_a_different_commit_in_one_cell_raises(tmp_path):
    _write(tmp_path, "binary__B-sim-6__virgil__matched__t1__p0__r3.json", job="200", commit="aaaaaaa1")
    _write(tmp_path, "binary__B-sim-6__virgil__matched__t1__p1__r3.json", job="200", commit="ccccccc3")
    import pytest
    with pytest.raises(paper_rows.RowSelectionError, match="vv commits"):
        paper_rows.build(tmp_path, "r3")


def test_the_same_process_twice_raises(tmp_path):
    _write(tmp_path, "binary__B-sim-6__virgil__matched__t1__p0.json", job="200")
    _write(tmp_path, "binary__B-sim-6__virgil__matched__t1__p0__r3.json", job="200")
    import pytest
    with pytest.raises(paper_rows.RowSelectionError, match="duplicate rows .* p0"):
        paper_rows.build(tmp_path, "r3")


def test_rows_of_another_run_raise_unless_allowed(tmp_path):
    _write(tmp_path, "binary__B-sim-6__virgil__matched__t1__p0__r3.json", job="200")
    _write(tmp_path, "binary__B-sim-6__virgil__matched__t1__p0__r2.json", job="100", run="r2")
    import pytest
    with pytest.raises(paper_rows.RowSelectionError, match="run.*r2.*selected for run 'r3'"):
        paper_rows.build(tmp_path, "r3")
    assert paper_rows.build(tmp_path, "r3", allow_other_runs=True)["rows"][0]["n_processes"] == 1


def test_rows_without_run_or_job_raise(tmp_path):
    _write(tmp_path, "binary__B-sim-6__virgil__matched__t1__p0__r3.json", job="200")
    _write(tmp_path, "binary__B-sim-6__virgil__matched__t1__p1__r3.json")           # no slurm_job_id
    import pytest
    with pytest.raises(paper_rows.RowSelectionError, match="lack settings.run or settings.slurm_job_id.*p1"):
        paper_rows.build(tmp_path, "r3")


def test_cells_of_one_run_may_come_from_different_jobs(tmp_path):
    _write(tmp_path, "binary__B-sim-6__virgil__matched__t1__p0__r3.json", job="200")
    r = common.new_row(case="B-sim-6", comparison="binary", code="pmoired", config="matched", threads=1, t_cold=1.0,
                       t_warm=[5.0], threads_held=True, settings={"task": "T3", "case_id": "B-sim-6", "device": "cpu",
                                                                    "run": "r3", "slurm_job_id": "300"})
    (tmp_path / "binary__B-sim-6__pmoired__matched__t1__p0__r3.json").write_text(__import__("json").dumps(r))
    assert paper_rows.build(tmp_path, "r3")["run"]["slurm_job_ids"] == ["200", "300"]


def test_appledouble_files_are_ignored(tmp_path):
    _write(tmp_path, "binary__B-sim-6__virgil__matched__t1__p0__r3.json", job="200")
    (tmp_path / "._binary__B-sim-6__virgil__matched__t1__p0__r3.json").write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        \xff\xfe")
    assert paper_rows.build(tmp_path, "r3")["rows"][0]["n_processes"] == 1


def test_run_is_a_required_cli_option(tmp_path, capsys):
    import pytest
    with pytest.raises(SystemExit) as e:
        paper_rows.main(["--raw", str(tmp_path), "--out", str(tmp_path / "o.json")])
    assert e.value.code == 2 and "--run" in capsys.readouterr().err
    _write(tmp_path, "binary__B-sim-6__virgil__matched__t1__p0.json", job="1", run="r2")
    with pytest.raises(SystemExit) as e:
        paper_rows.main(["--raw", str(tmp_path), "--run", "r3", "--out", str(tmp_path / "o.json")])
    assert "paper_rows:" in str(e.value) and "r2" in str(e.value)
