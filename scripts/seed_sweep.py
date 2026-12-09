#!/usr/bin/env python
"""The seed sweep of the VR-1 validation release (package V05; rules in design/seed_sweep.yml, PLAN.md section 6).

    seed_sweep.py classify    [--tests tests] --out classification.json --args-out sweep_args.txt
    seed_sweep.py second-stage --classification C --results sweep-*.jsonl --out stage2.json --args-out stage2_args.txt
    seed_sweep.py analyse      --classification C --results sweep-*.jsonl --out sweep.json [--md sweep.md]

``classify`` reads the test files without running them. A test is swept if the code it runs (its body, its class, the
module-level names and fixtures it uses, conftest.py, and the helper modules of tests/ that it imports) constructs a
random generator or passes a ``seed=`` keyword. It is *locked* (not swept, counted) if that code reads a recorded
reference value, *statistical(alpha)* if its ``validates`` marker has ``alpha=``, otherwise *deterministic*.

``second-stage`` lists the tests with 1 or 2 failures in stage 1 and splits the 40 extra offsets into jobs. Nothing
here is decided by a person: the workflow runs it between the stages.

``analyse`` reads the ``--seed-sweep-out`` files (``src/evidence/seedsweep.py``), refuses when the collected id sets differ
between offsets or an offset is missing, and writes each swept test's pass fraction with its Clopper-Pearson interval
and whether it is flagged.
"""

import argparse
import ast
import json
import math
import pathlib
import re
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
DESIGN = ROOT / "design" / "seed_sweep.yml"


def load_design(path=DESIGN):
    return yaml.safe_load(pathlib.Path(path).read_text())


# ---------------------------------------------------------------------------------------------------- classification


class Module:
    """One parsed test file or conftest: its top-level names, fixtures and imports from other test modules."""

    def __init__(self, path, tree, stems):
        self.path, self.tree = path, tree
        self.defs = {}  # name -> list of ast nodes defining it at module level
        self.imports = {}  # local name -> (module stem, original name or None for `import X`)
        self.fixtures = {}  # name -> FunctionDef
        self.autouse = []
        self.pytestmark = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.defs.setdefault(node.name, []).append(node)
                if isinstance(node, ast.FunctionDef) and _fixture_call(node) is not None:
                    self.fixtures[node.name] = node
                    call = _fixture_call(node)
                    if isinstance(call, ast.Call) and any(
                        k.arg == "autouse" and isinstance(k.value, ast.Constant) and k.value.value is True
                        for k in call.keywords
                    ):
                        self.autouse.append(node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            self.defs.setdefault(n.id, []).append(node)
                    if isinstance(t, ast.Name) and t.id == "pytestmark":
                        self.pytestmark.append(node.value)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0 and node.module in stems:
                for a in node.names:
                    self.imports[a.asname or a.name] = (node.module, a.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in stems:
                        self.imports[a.asname or a.name] = (a.name, None)


def _fixture_call(fn):
    for d in fn.decorator_list:
        target = d.func if isinstance(d, ast.Call) else d
        name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None)
        if name == "fixture":
            return d
    return None


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _is_generator_call(node, generators):
    """A call that constructs a random generator, by its last two name segments (``np.random.default_rng``,
    ``jr.PRNGKey``, ``default_rng``). ``key`` is only taken as ``<something random-like>.key``."""
    if not isinstance(node, ast.Call):
        return False
    name = _dotted(node.func)
    last = name.rsplit(".", 1)[-1]
    short = {g.rsplit(".", 1)[-1] for g in generators}
    if last not in short:
        return False
    if last == "key":
        base = name.rsplit(".", 1)[0] if "." in name else ""
        return bool(re.search(r"(^|\.)(random|jr|jrandom|jrnd|jax_random)$", base)) or name == "key"
    return True


def _docstring_ids(tree):
    ids = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = getattr(n, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                ids.add(id(body[0].value))
    return ids


def _scan(nodes, design, docstrings):
    """What a set of nodes contains: seed sites, and the reasons it counts as reading a recorded reference."""
    seeds, locked = [], []
    needles = design["locked_markers"]["string_contains"]
    for top in nodes:
        for n in ast.walk(top):
            if _is_generator_call(n, design["generators"]):
                seeds.append(f"{_dotted(n.func)} line {n.lineno}")
            elif isinstance(n, ast.Call) and any(k.arg == design["seed_keyword"] for k in n.keywords):
                seeds.append(f"{design['seed_keyword']}= line {n.lineno}")
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docstrings:
                if any(s in n.value for s in needles):
                    locked.append(f"{n.value[:60]!r} line {n.lineno}")
            elif isinstance(n, (ast.Name, ast.Attribute)):
                ident = n.id if isinstance(n, ast.Name) else n.attr
                if any(s.strip("/") in ident.lower() for s in needles if s.strip("/").isidentifier()):
                    locked.append(f"name {ident} line {n.lineno}")
    return seeds, locked


def _loaded_names(nodes):
    names = set()
    for top in nodes:
        for n in ast.walk(top):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                names.add(n.id)
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
                names.add(f"{n.value.id}.{n.attr}")
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names |= {a.arg for a in top.args.args + top.args.kwonlyargs}
    return names


def _validates_calls(node):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and _dotted(n.func).endswith("validates")]


def _alpha_and_objects(test, cls, module):
    calls = []
    for d in test.decorator_list:
        calls += _validates_calls(d)
    if cls is not None:
        for d in cls.decorator_list:
            calls += _validates_calls(d)
    for mark in module.pytestmark:
        calls += _validates_calls(mark)
    alphas, objects, problems = [], [], []
    for c in calls:
        objects += [a.value for a in c.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        for k in c.keywords:
            if k.arg == "alpha":
                try:
                    v = ast.literal_eval(k.value)
                except ValueError:
                    v = None
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 1:
                    problems.append(f"alpha= must be a literal in (0, 1), line {k.value.lineno}")
                else:
                    alphas.append(float(v))
    if len(set(alphas)) > 1:
        problems.append(f"conflicting alpha values {sorted(set(alphas))}")
    return (alphas[0] if alphas else None), sorted(set(objects)), problems


def classify(tests_dir, design):
    tests_dir = pathlib.Path(tests_dir).resolve()
    root = tests_dir.parent  # test ids are relative to the directory that holds tests/
    files = sorted(tests_dir.glob("*.py"))
    stems = {p.stem for p in files}
    modules = {}
    docstrings = {}
    for p in files:
        tree = ast.parse(p.read_text(), filename=str(p))
        modules[p.stem] = Module(p, tree, stems)
        docstrings[p.stem] = _docstring_ids(tree)
    conftest = modules.get("conftest")

    def closure(module, roots):
        """Every node reachable by name from ``roots`` (module-level defs, fixtures, imported helpers), with the module
        each came from."""
        seen, out, queue = set(), [], [(module, r) for r in roots]
        if conftest is not None:
            queue += [(conftest, f) for f in conftest.autouse]
        queue += [(module, f) for f in module.autouse]
        while queue:
            mod, node = queue.pop()
            if (mod.path, id(node)) in seen:
                continue
            seen.add((mod.path, id(node)))
            out.append((mod, node))
            for name in _loaded_names([node]):
                targets = []
                if "." in name:
                    head, attr = name.split(".", 1)
                    if head in mod.imports and mod.imports[head][1] is None:
                        other = modules[mod.imports[head][0]]
                        targets += [(other, d) for d in other.defs.get(attr, [])]
                else:
                    targets += [(mod, d) for d in mod.defs.get(name, [])]
                    if name in mod.imports and mod.imports[name][1] is not None:
                        other = modules[mod.imports[name][0]]
                        targets += [(other, d) for d in other.defs.get(mod.imports[name][1], [])]
                    if name not in mod.fixtures and conftest is not None and name in conftest.fixtures:
                        targets.append((conftest, conftest.fixtures[name]))
                queue += targets
        return out

    result = {}
    for stem, module in modules.items():
        if not stem.startswith("test_"):
            continue
        rel = module.path.relative_to(root).as_posix()
        for node in module.tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test"):
                units = [(None, node, f"{rel}::{node.name}")]
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                units = [(node, f, f"{rel}::{node.name}::{f.name}") for f in node.body
                         if isinstance(f, ast.FunctionDef) and f.name.startswith("test")]
            else:
                continue
            for cls, fn, key in units:
                roots = [fn] + ([cls] if cls is not None else [])
                reached = closure(module, roots)
                seeds, locked = [], []
                for mod, n in reached:
                    s, lk = _scan([n], design, docstrings[mod.path.stem])
                    seeds += s
                    locked += lk
                alpha, objects, problems = _alpha_and_objects(fn, cls, module)
                if not seeds:
                    continue
                kind = "locked" if locked else ("statistical" if alpha is not None else "deterministic")
                result[key] = {"class": kind, "alpha": alpha, "objects": objects, "seed_sites": sorted(set(seeds))[:5],
                               "locked_reasons": sorted(set(locked))[:5], "problems": problems,
                               "swept": kind != "locked"}
    return result


# --------------------------------------------------------------------------------------------------------- statistics


def binom_sf(x, n, p):
    """P(X >= x) for X ~ Binomial(n, p), exact."""
    if x <= 0:
        return 1.0
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(x, n + 1))


def binom_cdf(x, n, p):
    return 1.0 - binom_sf(x + 1, n, p)


def clopper_pearson(x, n, level=0.95):
    """Two-sided exact interval for a proportion x / n."""
    a = 1 - level
    def bisect(f, target, increasing):
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2
            if (f(mid) < target) == increasing:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    low = 0.0 if x == 0 else bisect(lambda p: binom_sf(x, n, p), a / 2, True)
    high = 1.0 if x == n else bisect(lambda p: binom_cdf(x, n, p), a / 2, False)
    return low, high


def upper_one_sided(x, n, level=0.95):
    if x == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if binom_cdf(x, n, mid) > 1 - level:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------------------------------------------- reading results


def _function_key(test_id):
    return re.sub(r"\[.*\]$", "", test_id)


def read_results(paths):
    """``[(header, {id: record})]`` for each ``--seed-sweep-out`` file."""
    runs = []
    for p in paths:
        lines = pathlib.Path(p).read_text().splitlines()
        if not lines:
            raise SystemExit(f"{p}: empty sweep file")
        header = json.loads(lines[0])
        if header.get("seedsweep") != 1:
            raise SystemExit(f"{p}: not a seed-sweep file")
        runs.append((header, {r["id"]: r for r in map(json.loads, lines[1:])}, str(p)))
    return runs


def check_runs(runs, design):
    """Refuse (SystemExit with the reasons) on a mixed seed source, a repeated or missing stage-1 offset, or collected id
    sets that differ between offsets (within each stage: stage 2 runs a subset, and its own id sets must agree)."""
    problems = []
    if len({h["source"] for h, _, _ in runs}) > 1:
        problems.append("the files used different seed sources")
    offsets = [h["offset"] for h, _, _ in runs]
    if len(set(offsets)) != len(offsets):
        problems.append("an offset appears in more than one file")
    stage1 = [r for r in runs if r[0]["offset"] < design["offsets"]]
    missing = sorted(set(range(design["offsets"])) - {h["offset"] for h, _, _ in stage1})
    if missing:
        problems.append(f"stage 1 offsets missing: {missing}")
    for name, group in (("stage 1", stage1), ("stage 2", [r for r in runs if r[0]["offset"] >= design["offsets"]])):
        sets = [frozenset(h["ids"]) for h, _, _ in group]
        if len(set(sets)) > 1:
            first = sets[0]
            bad = [(g[0]["offset"], len(s ^ first)) for g, s in zip(group, sets) if s != first]
            problems.append(f"{name}: the collected id set differs between offsets (offset, ids that differ): {bad[:5]}")
    if problems:
        raise SystemExit("seed sweep refused:\n  " + "\n  ".join(problems))


def check_stage2(runs, stage2, design):
    """Refuse unless stage 2 ran completely: when ``stage2.json`` lists tests, every offset 20 .. 59 is present, and each
    stage-2 file ran every one of those tests."""
    if not stage2["tests"]:
        return
    first, last = design["offsets"], design["offsets"] + design["extra_offsets"]
    have = {h["offset"]: set(records) for h, records, _ in runs if h["offset"] >= first}
    problems = []
    missing = sorted(set(range(first, last)) - set(have))
    if missing:
        problems.append(f"stage 2 offsets missing: {missing}")
    wanted = set(stage2["tests"])
    for k, ids in sorted(have.items()):
        lacking = {t for t in wanted if not any(i == t or i.startswith(t + "[") for i in ids)}
        if lacking:
            problems.append(f"offset {k} did not run {sorted(lacking)[:3]}")
    if problems:
        raise SystemExit("seed sweep refused (stage 2 incomplete):\n  " + "\n  ".join(problems))


def tally(runs, design):
    """``{test id: {offset: outcome}}`` and ``{test id: replaced counts}``."""
    out, replaced, alpha = {}, {}, {}
    for header, records, _ in runs:
        for tid, rec in records.items():
            out.setdefault(tid, {})[header["offset"]] = rec["outcome"]
            replaced.setdefault(tid, []).append(rec["replaced"])
            if rec.get("alpha") is not None:
                alpha[tid] = rec["alpha"]
    return out, replaced, alpha


def judge(outcomes, kind, alpha, design):
    """One test's row. ``outcomes`` maps offset to passed / failed / skipped."""
    level = design["ci_level"]
    stage1 = [o for k, o in outcomes.items() if k < design["offsets"] and o != "skipped"]  # xfailed counts as run and not failed
    all_ = [o for o in outcomes.values() if o != "skipped"]
    x1, n1 = stage1.count("failed"), len(stage1)
    x, n = all_.count("failed"), len(all_)
    row = {"n": n, "failures": x, "stage1": {"n": n1, "failures": x1}}
    if n:
        lo, hi = clopper_pearson(n - x, n, level)
        row["pass_fraction"], row["ci"] = (n - x) / n, [lo, hi]
        row["failure_rate_upper_95"] = upper_one_sided(x, n, 0.95)
    else:
        row["pass_fraction"], row["ci"] = None, None
    reasons = []
    if kind == "deterministic" and x1 >= 1:
        reasons.append(f"deterministic: {x1} failure(s) in {n1} offsets")
    if kind == "statistical" and n1:
        p1 = binom_sf(x1, n1, alpha)
        row["tail_p_stage1"] = p1
        if p1 < design["flag_p"]:
            reasons.append(f"statistical(alpha={alpha}): P(X >= {x1} | {n1}) = {p1:.3g} < {design['flag_p']}")
        if n > n1:
            p = binom_sf(x, n, alpha)
            row["tail_p_all"] = p
            if p < design["flag_p"]:
                reasons.append(f"statistical(alpha={alpha}): P(X >= {x} | {n}) = {p:.3g} < {design['flag_p']}")
    row["flagged"], row["reasons"] = bool(reasons), reasons
    return row


# ------------------------------------------------------------------------------------------------------------ commands


def cmd_classify(args):
    design = load_design(args.design)
    cls = classify(args.tests, design)
    bad = {k: v["problems"] for k, v in cls.items() if v["problems"]}
    pathlib.Path(args.out).write_text(json.dumps({"design": design, "tests": cls}, indent=1, sort_keys=True))
    swept = sorted(k for k, v in cls.items() if v["swept"])
    pathlib.Path(args.args_out).write_text("\n".join(swept) + ("\n" if swept else ""))
    counts = {c: sum(v["class"] == c for v in cls.values()) for c in ("locked", "statistical", "deterministic")}
    print(f"seed sweep classification: {len(cls)} seeded tests, {counts}; {len(swept)} swept")
    if bad:
        print("problems:", json.dumps(bad, indent=1), file=sys.stderr)
        return 1
    return 0


def _classification(path):
    data = json.loads(pathlib.Path(path).read_text())
    return data["design"], data["tests"]


def cmd_second_stage(args):
    design, cls = _classification(args.classification)
    runs = read_results(args.results)
    stage1 = [r for r in runs if r[0]["offset"] < design["offsets"]]
    check_runs(stage1, design)
    outcomes, _, _ = tally(stage1, design)
    wanted = set()
    for tid, per in outcomes.items():
        key = _function_key(tid)
        if key in cls and cls[key]["swept"]:
            failures = list(per.values()).count("failed")
            if failures in design["extra_when_failures"]:
                wanted.add(key)
    first, last = design["offsets"], design["offsets"] + design["extra_offsets"]
    ks = list(range(first, last))
    jobs = design["extra_jobs"]
    chunks = [ks[i::jobs] for i in range(jobs)] if wanted else []
    matrix = [" ".join(map(str, c)) for c in chunks if c]
    pathlib.Path(args.args_out).write_text("\n".join(sorted(wanted)) + ("\n" if wanted else ""))
    pathlib.Path(args.out).write_text(json.dumps({"tests": sorted(wanted), "matrix": matrix}, indent=1))
    print(f"seed sweep stage 2: {len(wanted)} tests with {design['extra_when_failures']} failure(s) in {design['offsets']}; "
          f"{len(matrix)} jobs")
    if args.github_output:
        with open(args.github_output, "a") as fh:
            fh.write(f"any={'true' if wanted else 'false'}\nmatrix={json.dumps(matrix)}\n")
    return 0


def cmd_analyse(args):
    design, cls = _classification(args.classification)
    runs = read_results(args.results)
    check_runs(runs, design)
    if args.stage2:
        check_stage2(runs, json.loads(pathlib.Path(args.stage2).read_text()), design)
    outcomes, replaced, alpha_seen = tally(runs, design)
    rows, unclassified, unreached = [], [], []
    for tid in sorted(outcomes):
        key = _function_key(tid)
        meta = cls.get(key)
        if meta is None:
            unclassified.append(tid)
            continue
        if not meta["swept"]:
            continue  # locked: counted below, never judged
        kind = meta["class"]
        alpha = meta["alpha"]
        row = {"id": tid, "class": kind, "alpha": alpha, "objects": meta["objects"],
               "unreached": max(replaced[tid]) == 0}
        if kind == "statistical" and alpha is None:
            alpha = alpha_seen.get(tid)
        row.update(judge(outcomes[tid], kind, alpha, design))
        if row["unreached"]:
            unreached.append(row)  # its seed never changed at any offset: listed, not counted as swept
        else:
            rows.append(row)
    ran = [r for r in rows if r["n"]]
    locked = sorted(k for k, v in cls.items() if v["class"] == "locked")
    worst = min(ran, key=lambda r: r["pass_fraction"]) if ran else None
    summary = {
        "tests": len(ran), "locked": len(locked), "flagged": sum(r["flagged"] for r in ran),
        "worst_pass_fraction": worst["pass_fraction"] if worst else None, "ci": worst["ci"] if worst else None,
        "worst_test": worst["id"] if worst else None,
        "unreached": len(unreached), "all_skipped": sum(not r["n"] for r in rows),
        "stage2_tests": sum(r["n"] > r["stage1"]["n"] for r in ran), "unclassified": len(unclassified),
        "offsets": sorted(h["offset"] for h, _, _ in runs), "source": runs[0][0]["source"],
    }
    pathlib.Path(args.out).write_text(json.dumps({"summary": summary, "tests": rows, "locked": locked,
                                                  "unreached": unreached, "unclassified": unclassified}, indent=1, sort_keys=True))
    lines = [f"seed sweep: {summary['tests']} tests run, {summary['locked']} locked, {summary['flagged']} flagged, "
             f"worst pass fraction {summary['worst_pass_fraction']} (95% CI {summary['ci']}); "
             f"{summary['unreached']} more saw no seed replaced at any offset and are listed apart, not counted "
             f"(a seed built at import, or reached through a module- or session-scoped fixture whose seed was replaced "
             f"inside another test's run); {summary['all_skipped']} skipped throughout, "
             f"{summary['stage2_tests']} got stage 2"]
    lines += [f"FLAGGED {r['id']}: {'; '.join(r['reasons'])}" for r in ran if r["flagged"]][:40]
    text = "\n".join(lines)
    print(text)
    if args.md:
        pathlib.Path(args.md).write_text(text + "\n")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("classify")
    c.add_argument("--tests", default=str(ROOT / "tests"))
    c.add_argument("--design", default=str(DESIGN))
    c.add_argument("--out", required=True)
    c.add_argument("--args-out", required=True)
    s = sub.add_parser("second-stage")
    s.add_argument("--classification", required=True)
    s.add_argument("--results", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--args-out", required=True)
    s.add_argument("--github-output")
    a = sub.add_parser("analyse")
    a.add_argument("--classification", required=True)
    a.add_argument("--results", nargs="+", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--stage2", help="stage2.json of second-stage: its tests must have run at every offset 20 .. 59")
    a.add_argument("--md")
    args = ap.parse_args(argv)
    return {"classify": cmd_classify, "second-stage": cmd_second_stage, "analyse": cmd_analyse}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
