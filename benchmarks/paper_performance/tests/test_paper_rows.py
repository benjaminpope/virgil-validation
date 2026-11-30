"""paper_rows.py: the results file the paper's macro generator reads (schema, ratios, validity)."""

import common
import paper_rows


def _row(tmp, code, warm, *, device="cpu", held=True, comparison="binary", case="B-sim-6", task="T3", acc=None,
         threads=1):
    r = common.new_row(case=case, comparison=comparison, code=code, config="matched", threads=threads, t_cold=1.0,
                       t_warm=warm, threads_held=None if device == "gpu" else held, accuracy=acc or {},
                       settings={"task": task, "case_id": case, "device": device, "run": "r3"},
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
                           {**hit, "matched_objective": False}, settings={"task": "maxent", "device": "gpu", "run": "r3"})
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
