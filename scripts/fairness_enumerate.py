"""List tests whose `validates` marker declares an external root (V21).

Usage: python scripts/fairness_enumerate.py [BASE]  -> TSV: id, roots, file, line, digest (digest-sorted)

External = every root of trust/roots.yml with `class: other-peoples-code`, plus `golden:*` entries.
A `validates` call is found anywhere inside a decorator (including `pytest.param(..., marks=...)`),
`roots=` and `**NAME` are resolved against module-level literals; anything that cannot be resolved
is reported on stderr, never dropped silently. A marker inside `parametrize` counts for the whole
test function (one row per function).
"""
import ast, hashlib, pathlib, sys

import yaml

BASE = sys.argv[1] if len(sys.argv) > 1 else "35179e7facb5cf572ab0ba08581a30687738457a"
_doc = yaml.safe_load(open("trust/roots.yml"))
_roots = _doc.get("roots") or _doc.get("reference-code") or []
if isinstance(_roots, dict):
    _roots = [dict(v, id=k) for k, v in _roots.items()]
EXT = {r["id"].lower() for r in _roots if isinstance(r, dict) and r.get("class") == "other-peoples-code"}
if not EXT:  # roots.yml nests the list under a key we did not guess: search for it
    def _walk(o):
        if isinstance(o, dict):
            if o.get("class") == "other-peoples-code" and "id" in o:
                yield o["id"].lower()
            for v in o.values():
                yield from _walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from _walk(v)
    EXT = set(_walk(_doc))
assert EXT, "no other-peoples-code roots found in trust/roots.yml"


def literals(tree):
    env = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            v = n.value
            try:
                if isinstance(v, ast.Call) and getattr(v.func, "id", "") == "dict":
                    env[n.targets[0].id] = {k.arg: ast.literal_eval(k.value) for k in v.keywords if k.arg}
                else:
                    env[n.targets[0].id] = ast.literal_eval(v)
            except Exception:
                pass
    return env


def roots_of(call, env, where):
    out = []
    for kw in call.keywords:
        val = None
        if kw.arg == "roots":
            try:
                val = ast.literal_eval(kw.value)
            except Exception:
                val = env.get(getattr(kw.value, "id", None))
            if val is None:
                print(f"UNRESOLVED roots= at {where}", file=sys.stderr)
                continue
            out += [str(r) for r in val]
        elif kw.arg is None:
            d = env.get(getattr(kw.value, "id", None))
            if isinstance(d, dict):
                out += [str(r) for r in d.get("roots", [])]
            else:
                print(f"UNRESOLVED ** at {where}", file=sys.stderr)
    return out


def marks(node, env, where):
    rs = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and getattr(sub.func, "attr", "") == "validates":
            rs += roots_of(sub, env, where)
    return rs


def ext(rs):
    return sorted({r for r in rs if r.lower() in EXT or r.startswith("golden:")})


rows = []
for p in sorted(pathlib.Path("tests").rglob("*.py")):
    tree = ast.parse(p.read_text())
    env = literals(tree)
    mod = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "pytestmark" for t in n.targets):
            mod += marks(n.value, env, f"{p}:{n.lineno}")

    def visit(node, prefix, inherited):
        for c in node.body:
            if isinstance(c, ast.ClassDef):
                cr = list(inherited)
                for d in c.decorator_list:
                    cr += marks(d, env, f"{p}:{c.lineno}")
                visit(c, prefix + c.name + "::", cr)
            elif isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)) and c.name.startswith("test"):
                rs = list(inherited)
                for d in c.decorator_list:
                    rs += marks(d, env, f"{p}:{c.lineno}")
                e = ext(rs)
                if e:
                    tid = f"{p.as_posix()}::{prefix}{c.name}"
                    rows.append((tid, ",".join(e), p.as_posix(), c.lineno,
                                 hashlib.sha256(f"VR-1 fairness:{BASE}:{tid}".encode()).hexdigest()))

    visit(tree, "", mod)
for r in sorted(rows, key=lambda r: r[4]):
    print("\t".join(map(str, r)))
