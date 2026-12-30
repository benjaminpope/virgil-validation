"""Gate and summary for the binary comparison. Imports neither virgil, PMOIRED nor fouriever.

    $BENCH_PYTHON binary/compare.py --gate [--out gate_results.json]    run both gate workers, apply cases.yml thresholds
    $BENCH_PYTHON binary/compare.py --rows DIR                           pair virgil / PMOIRED rows, print the table;
                                                                          T4: virgil / fouriever, time per effective sample

Gate (plan section 4): both codes' model V2 and closure phase at the truth, on B-sim-6 and B-sim-ud, against the
noise-free file written by crosscheck (1e-8 in V2, 1e-6 deg in closure phase); chi2 at the truth against
``neutral.chi2_v2_cp`` (PMOIRED to 1e-6 relative; virgil's difference is recorded as ``likelihood_mismatch``, not gated).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _shared as sh  # noqa: E402

common = sh.common
G = sh.CASES["gate"]
V2_TOL = G["model_vs_crosscheck_noise_free"]["v2_abs_max"]
CP_TOL = G["model_vs_crosscheck_noise_free"]["cp_abs_max_deg"]
CHI2_TOL = G["chi2_at_truth_vs_neutral"]["pmoired_rel"]
# cases.yml, tasks.T4.agreement
T4_MEAN_MAX = 0.5                 # |difference of posterior means| in pooled posterior sd
T4_SD_RATIO = (0.8, 1.25)         # virgil sd / fouriever sd, real data
T4_SD_RATIO_SIM = (1.0, 1.2)      # the same on the simulated cases, where the direction is known


def run_gate(out=None):
    res = {}
    for code in ("virgil", "pmoired"):
        script = sh.HERE / f"run_{code}.py"
        r = common.timed_process([sys.executable, str(script), "--worker", "--task", "gate", "--case", "B-sim-6",
                                  "--config", "matched", "--size", "full", "--threads", "1"], threads=1)
        if r["status"] != "ok":
            raise SystemExit(f"{code} gate worker {r['status']}:\n{r['stderr_tail']}")
        res[code] = r["inner"]["accuracy"]
    summary = {"thresholds": {"v2_abs": V2_TOL, "cp_abs_deg": CP_TOL, "pmoired_chi2_rel": CHI2_TOL}, "cases": {}}
    failed = []
    for case in ("B-sim-6", "B-sim-ud"):
        row = {}
        for code in ("virgil", "pmoired"):
            a = res[code][case]
            ok = a["v2_max_abs_diff"] <= V2_TOL and a["cp_max_abs_diff_deg"] <= CP_TOL
            row[code] = {**a, "model_gate_pass": bool(ok)}
            if not ok:
                failed.append(f"{code} {case} model")
        p = row["pmoired"]
        p["chi2_gate_pass"] = bool(abs(p["chi2_rel_diff"]) <= CHI2_TOL)
        if not p["chi2_gate_pass"]:
            failed.append(f"pmoired {case} chi2")
        summary["cases"][case] = row
    summary["failed"] = failed
    summary["status"] = "pass" if not failed else "gate_failed"
    text = json.dumps(summary, indent=1)
    if out:
        Path(out).write_text(text + "\n")
    print(text)
    return summary


def load_rows(d):
    return [json.loads(p.read_text()) for p in sorted(Path(d).glob("binary__*.json"))]


def agreement(v, f, sd_ratio=T4_SD_RATIO):
    """Do two posteriors ({name: {mean, sd}}) agree in mean and width (cases.yml, tasks.T4.agreement)?"""
    out = {}
    for k in sh.T4_NAMES:
        pooled = np.sqrt((v[k]["sd"] ** 2 + f[k]["sd"] ** 2) / 2)
        d = float(abs(v[k]["mean"] - f[k]["mean"]) / pooled)
        r = float(v[k]["sd"] / f[k]["sd"])
        out[k] = {"mean_diff_sd": d, "sd_ratio": r,
                  "agrees": bool(d <= T4_MEAN_MAX and sd_ratio[0] <= r <= sd_ratio[1])}
    return out


def _per_ess(rows, clock):
    """Median cold and warm seconds per effective sample over the processes' rows of one code."""
    cold = [r["iterations"]["runs"][0][f"{clock}_s_per_ess"] for r in rows]
    warm = [x[f"{clock}_s_per_ess"] for r in rows for x in r["iterations"]["runs"][1:]]
    return float(np.median(cold)), float(np.median(warm)) if warm else None


def _per_ensemble_ess(rows, clock):
    """As ``_per_ess``, with fouriever's ensemble-mean effective sample size (``ess_min_ensemble``)."""
    cold = [r["iterations"]["runs"][0][f"{clock}_s"] / r["iterations"]["runs"][0]["ess_min_ensemble"] for r in rows]
    warm = [x[f"{clock}_s"] / x["ess_min_ensemble"] for r in rows for x in r["iterations"]["runs"][1:]]
    return float(np.median(cold)), float(np.median(warm)) if warm else None


def _diagnostics(rows):
    """What says whether a code's chains can be trusted, over all the runs of its processes."""
    runs = [x for r in rows for x in r["iterations"]["runs"]]
    rhat = [x["rhat_max"] for x in runs if "rhat_max" in x]
    return {"rhat_max": max(rhat) if rhat else None,
            "divergences": sum(x.get("divergences", 0) for x in runs),
            "fit_not_converged": sum(not x.get("fit_converged", True) for x in runs),
            "ess_min_below_wanted": any(r["iterations"].get("ess_min_below_wanted", False) for r in rows),
            "flags": sorted({flag for r in rows for flag in r.get("flags") or []})}


def summarise_mcmc(rows):
    """T4: virgil against fouriever by (case, threads, virgil's device; fouriever runs on the CPU): milliseconds per
    effective sample (CPU and wall, cold and warm), the ratio fouriever / virgil, and whether the posteriors agree."""
    by = {}
    for r in rows:
        # cold times are those of an empty compile cache: processes run with a filled one do not enter (cases.yml)
        if not r["case"].endswith("-T4") or r["status"] != "ok" or r["settings"].get("jax_cache") == "populated":
            continue
        # fouriever only runs on the CPU, whatever BENCH_DEVICE said when its row was written
        device = "cpu" if r["code"] == "fouriever" else r["settings"].get("device", "cpu")
        by.setdefault((r["case"], r["threads"]), {}).setdefault((r["code"], device), []).append(r)
    out = []
    for (case, thr), d in sorted(by.items()):
        f = d.get(("fouriever", "cpu"))
        for (code, device), v in sorted(d.items()):
            if code != "virgil" or not f:
                continue
            row = {"case": case, "threads": thr, "virgil_device": device, "processes": [len(v), len(f)]}
            for clock in ("cpu", "wall"):
                for name, a, b in zip(("cold", "warm"), _per_ess(v, clock), _per_ess(f, clock)):
                    row[f"virgil_{clock}_{name}_ms"] = None if a is None else 1e3 * a
                    row[f"fouriever_{clock}_{name}_ms"] = None if b is None else 1e3 * b
                    row[f"ratio_{clock}_{name}"] = None if None in (a, b) else b / a
                for name, a, b in zip(("cold", "warm"), _per_ess(v, clock), _per_ensemble_ess(f, clock)):
                    row[f"fouriever_{clock}_{name}_ensemble_ms"] = None if b is None else 1e3 * b
                    row[f"ratio_{clock}_{name}_ensemble"] = None if None in (a, b) else b / a
            row["agreement"] = agreement(v[0]["accuracy"]["posterior"], f[0]["accuracy"]["posterior"],
                                         T4_SD_RATIO_SIM if case.startswith("B-sim") else T4_SD_RATIO)
            row["posteriors_agree"] = all(x["agrees"] for x in row["agreement"].values())
            row["ess_min"] = {"virgil": min(x["ess_min"] for r in v for x in r["iterations"]["runs"]),
                              "fouriever": min(x["ess_min"] for r in f for x in r["iterations"]["runs"])}
            row["diagnostics"] = {"virgil": _diagnostics(v), "fouriever": _diagnostics(f)}
            out.append(row)
    return out


def mcmc_table(summary):
    fmt = lambda x: "-" if x is None else f"{x:.3g}"  # noqa: E731
    lines = ["case | thr | virgil device | clock | virgil cold/warm [ms/ESS] | fouriever cold/warm [ms/ESS] | "
             "fouriever/virgil cold/warm | the same, fouriever ensemble-mean ESS | posteriors agree | "
             "virgil and fouriever diagnostics"]
    for r in summary:
        for c in ("cpu", "wall"):
            lines.append(f"{r['case']} | {r['threads']} | {r['virgil_device']} | {c} | "
                         f"{fmt(r[f'virgil_{c}_cold_ms'])}/{fmt(r[f'virgil_{c}_warm_ms'])} | "
                         f"{fmt(r[f'fouriever_{c}_cold_ms'])}/{fmt(r[f'fouriever_{c}_warm_ms'])} | "
                         f"{fmt(r[f'ratio_{c}_cold'])}/{fmt(r[f'ratio_{c}_warm'])} | "
                         f"{fmt(r[f'ratio_{c}_cold_ensemble'])}/{fmt(r[f'ratio_{c}_warm_ensemble'])} | "
                         f"{'yes' if r['posteriors_agree'] else 'NO ' + json.dumps(r['agreement'])} | "
                         f"{json.dumps(r['diagnostics'])}")
    return "\n".join(lines)


def summarise(rows):
    """Pair rows by (case, config, threads); warm and cold times, ratio other/virgil, accuracy differences."""
    by = {}
    for r in rows:
        by.setdefault((r["case"], r["config"], r["threads"]), {})[r["code"]] = r
    lines = ["case | config | thr | virgil cold/warm [s] | pmoired cold/warm [s] | ratio warm | ratio cold | max |dbest| [combined sigma]"]
    for (case, config, thr), d in sorted(by.items()):
        v, p = d.get("virgil"), d.get("pmoired")
        if not v or not p:
            continue
        wv, wp = common.warm_stats(v["t_warm"]), common.warm_stats(p["t_warm"])
        rw = common.ratio_with_spread(wp, wv)
        rc = None if None in (v["t_cold"], p["t_cold"]) or v["t_cold"] == 0 else p["t_cold"] / v["t_cold"]
        dmax = None
        av, ap = v["accuracy"].get("best"), p["accuracy"].get("best")
        if av and ap:
            sv, sp = v["accuracy"]["sigma"], p["accuracy"]["sigma"]
            dmax = max(abs(av[k] - ap[k]) / np.hypot(sv[k], sp[k]) for k in av)
        fmt = lambda x, n=3: "-" if x is None else f"{x:.{n}g}"  # noqa: E731
        lines.append(f"{case} | {config} | {thr} | {fmt(v['t_cold'])}/{fmt(wv['median'])} | "
                     f"{fmt(p['t_cold'])}/{fmt(wp['median'])} | {fmt(rw['ratio'])} | {fmt(rc)} | {fmt(dmax)}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--rows", default=None)
    ap.add_argument("--mcmc-out", default=None, help="with --rows: also write the T4 summary as JSON here")
    a = ap.parse_args()
    if a.gate:
        s = run_gate(a.out)
        sys.exit(0 if s["status"] == "pass" else 1)
    if a.rows:
        rows = load_rows(a.rows)
        print(summarise(rows))
        mcmc = summarise_mcmc(rows)
        if mcmc:
            print("\n" + mcmc_table(mcmc))
        if a.mcmc_out:
            Path(a.mcmc_out).write_text(json.dumps(mcmc, indent=1) + "\n")
        return
    ap.print_help()


if __name__ == "__main__":
    main()
