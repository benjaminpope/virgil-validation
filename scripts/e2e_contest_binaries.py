#!/usr/bin/env python
"""Smoke test: virgil's ``BinaryPipeline`` at its defaults on the imaging contests' four test binaries (plan 3, P4).

    e2e_contest_binaries.py --out DIR [--data ~/data/imaging_contests] [--year 2004 ...]

Each file is fitted in its own process, which is given the data file and an output folder and nothing else: no
template, no setting, no starting point. ``tests/test_contest_binaries.py`` starts its fit at the published answer;
this does not. The published values (that module's ``BINARIES``) are read only afterwards, for the table.

Four files: a smoke test. No rate is claimed, nothing here is evidence for the trust graph, and no setting is changed
after a result. The pipeline's default template is two point sources, while the 2004, 2006 and 2008 files were
simulated with resolved disks, so a poor chi-squared or a biased flux ratio there is first a limit of this set-up.
"""

import argparse
import importlib.util
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def fit(path, output):
    """The child process: the pipeline as a user would first run it."""
    from virgil.oidata import OIData
    from virgil.pipeline import BinaryPipeline

    BinaryPipeline(OIData(path), output=output).run()


def published():
    """``BINARIES`` of the contest test: {year: (file, sep mas, PA deg, faint/bright flux, disk diameters)}."""
    spec = importlib.util.spec_from_file_location("contest_binaries", ROOT / "tests" / "test_contest_binaries.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BINARIES


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def collect(output, sep, pa, flux):
    """What the run folder says, beside the published values."""
    summary, run = read(output / "summary.json"), read(output / "run.json")
    found = summary.get("companion", {})
    record = {
        "status": run.get("status", "no run.json"),
        "error": (run.get("error") or {}).get("message"),
        "stage_seconds": {name: stage.get("seconds") for name, stage in run.get("stages", {}).items()},
        "x64": run.get("provenance", {}).get("x64"),
        "companion": found,
        "published": {"sep_mas": sep, "pa_deg": pa, "flux": flux},
        "search": summary.get("search", {}),
        "chi2": summary.get("chi2", {}),
        "posterior": summary.get("posterior", {}),
        "worst_check": summary.get("worst_check"),
        "checks": summary.get("checks", []),
        "warnings": [f"{w['stage']}: {w['category']}: {w['message']}" for w in summary.get("warnings", [])],
    }
    if found:
        record["minus_published"] = {
            "sep_mas": found["sep_mas"] - sep,
            "pa_deg": (found["pa_deg"] - pa + 180) % 360 - 180,
            "flux": found["flux"] - flux,
        }
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="~/data/imaging_contests")
    parser.add_argument("--out", required=True, help="a new folder for the run folders and e2e_contest_binaries.json")
    parser.add_argument("--year", nargs="+", help="only these contests (default: all four), for separate jobs")
    parser.add_argument("--fit", nargs=2, metavar=("PATH", "OUTPUT"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.fit:
        return fit(*args.fit)

    from evidence.meta import own_commit

    data, out = pathlib.Path(args.data).expanduser(), pathlib.Path(args.out)
    binaries = {year: row for year, row in published().items() if not args.year or year in args.year}
    missing = [name for name, *_ in binaries.values() if not (data / name).is_file()]
    if missing:
        raise SystemExit(f"missing under {data}: {missing}; run scripts/fetch_contests.py")
    out.mkdir(parents=True)  # a new folder: an earlier run is never resumed or overwritten
    result = {"harness_commit": own_commit(), "data": str(data), "files": {}}
    for year, (name, sep, pa, flux, _) in sorted(binaries.items()):
        output, start = out / year, time.time()
        done = subprocess.run(
            [sys.executable, __file__, "--out", str(out), "--fit", str(data / name), str(output)],
            capture_output=True,
            text=True,
        )
        record = collect(output, sep, pa, flux)
        record.update(file=name, seconds=time.time() - start, exit=done.returncode, stderr_tail=done.stderr[-1500:])
        result["files"][year] = record
        (out / "e2e_contest_binaries.json").write_text(json.dumps(result, indent=1) + "\n")
        print(f"{year}: exit {done.returncode}, {record['seconds']:.0f} s, worst check {record['worst_check']}", flush=True)
        for key in ("companion", "minus_published"):
            print(f"  {key}: {record.get(key)}", flush=True)


if __name__ == "__main__":
    main()
