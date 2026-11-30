"""paper_rows.py: the results file the paper's macro generator reads (schema, ratios, validity)."""

import common
import paper_rows


def _row(tmp, code, warm, *, device="cpu", held=True, comparison="binary", case="B-sim-6", task="T3", acc=None,
         threads=1):
    r = common.new_row(case=case, comparison=comparison, code=code, config="matched", threads=threads, t_cold=1.0,
                       t_warm=warm, threads_held=None if device == "gpu" else held, accuracy=acc or {},
                       settings={"task": task, "case_id": case, "device": device, "run": "r3"},
                       flags=[] if held or device == "gpu" else ["threads_not_held"])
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
