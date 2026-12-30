#!/usr/bin/env python
"""Run, resume, abandon, score or rehearse one end-to-end family: the simulators of ``crosscheck.e2e_simulate`` in the
sealed harness of ``crosscheck.sealed``, with one fit script per family (``scripts/e2e_fit_<family>.py``).

    e2e_sealed.py rehearse design/e2e/binary_pipeline.yml --trial-seed 111111 --out rehearsal.json
    e2e_sealed.py run      design/e2e/binary_pipeline.yml --run-dir DIR --log FILE [--mode scored]
    e2e_sealed.py resume   design/e2e/binary_pipeline.yml --run-dir DIR --log FILE --run-id ID
    e2e_sealed.py abandon  design/e2e/binary_pipeline.yml --log FILE --run-id ID --why "..."
    e2e_sealed.py score    design/e2e/binary_pipeline.yml --run-dir DIR --log FILE --run-id ID --out summary.json

The run folder and the log go outside the repository: a scored run needs an unmodified one. The fits use this
interpreter, so it needs virgil.
"""

import argparse
import functools
import json
import pathlib
import sys

import yaml

from crosscheck import e2e_simulate, sealed

ROOT = pathlib.Path(__file__).resolve().parents[1]
SUFFIX = ".fits"


def simulator(family, scored):
    """``simulate`` of the harness. Only a scored run may draw a registered seed off the trial stream."""
    def simulate(rng, arm, path):
        truth, data = e2e_simulate.draw(family, arm, rng, scored=scored)
        path.write_bytes(e2e_simulate.to_oifits(data))
        return truth

    return simulate


def fit_commands(crit):
    """``{arm: command}``: the family's fit script with the settings the criteria register for the arm."""
    script = ROOT / "scripts" / f"e2e_fit_{crit['family']}.py"
    commands = {}
    for arm, spec in crit["arms"].items():
        if not isinstance(spec, dict):  # prose may sit among arms
            continue
        settings = {**crit.get("fit_setting", {}), **spec.get("fit_setting", {})}
        if isinstance(crit.get("fit"), dict):  # gaussian_field: the held values and the sampler
            nuts = crit["fit"]["nuts"]
            settings.update(crit["fit"]["held"], **{key: nuts[key] for key in ("warmup", "samples", "chains")})
        checks = [*crit["required_checks"], *spec.get("required_checks", [])]
        extra = ["--rival-peak"] if "rival_peak" in checks else []
        commands[arm] = [sys.executable, str(script), "--settings", json.dumps(settings), *extra]
    return commands


def faults(crit):
    return {name: functools.partial(e2e_simulate.plant, name, family=crit["family"]) for name in crit["faults"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["rehearse", "run", "resume", "abandon", "score"])
    parser.add_argument("criteria", type=pathlib.Path)
    parser.add_argument("--run-dir", type=pathlib.Path)
    parser.add_argument("--log", type=pathlib.Path)
    parser.add_argument("--run-id")
    parser.add_argument("--mode", choices=["trial", "scored"], default="trial")
    parser.add_argument("--trial-seed", type=int)
    parser.add_argument("--why")
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()
    needed = {"rehearse": ["trial_seed"], "run": ["run_dir", "log"], "resume": ["run_dir", "log", "run_id"],
              "abandon": ["log", "run_id", "why"], "score": ["run_dir", "log", "run_id"]}[args.action]
    missing = [name for name in needed if getattr(args, name) is None]
    if missing:
        parser.error(f"{args.action} needs " + ", ".join("--" + name.replace("_", "-") for name in missing))
    crit = yaml.safe_load(args.criteria.read_text())
    family = crit["family"]

    if args.action == "abandon":
        sealed.abandon(args.log, args.run_id, args.why)
    elif args.action == "run":
        print(sealed.run(args.criteria, simulator(family, args.mode == "scored"), fit_commands(crit), args.run_dir,
                         args.log, mode=args.mode, faults=faults(crit), suffix=SUFFIX))
    elif args.action == "resume":
        start = [e for e in sealed._read(args.log) if e["run_id"] == args.run_id and e["event"] == "start"]
        scored = bool(start) and start[0]["mode"] == "scored"
        sealed.resume(args.criteria, simulator(family, scored), args.run_dir, args.log, args.run_id)
    else:
        if args.action == "rehearse":
            summary = sealed.rehearse(args.criteria, simulator(family, False), args.trial_seed, faults=faults(crit),
                                      suffix=SUFFIX)
            if args.out:
                args.out.write_text(json.dumps(summary, indent=1) + "\n")
        else:
            summary = sealed.score(args.criteria, args.run_dir, args.log, args.run_id, faults=faults(crit),
                                   out=args.out)
        print(json.dumps({"passed": summary["passed"],
                          "arms": {arm: found["reasons"] for arm, found in summary["arms"].items()},
                          "faults_caught": {name: found["caught"] for name, found in summary["faults"].items()}}))


if __name__ == "__main__":
    main()
