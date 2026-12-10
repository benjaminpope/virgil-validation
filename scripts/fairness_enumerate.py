"""List tests whose `validates` marker declares an external root (V21).

Usage: python scripts/fairness_enumerate.py [BASE]  -> TSV: id, roots, file, line, digest
External = reference-code roots of trust/roots.yml (other people's code) and golden:* entries.
"""
import ast, hashlib, pathlib, sys

BASE = sys.argv[1] if len(sys.argv) > 1 else "35179e7facb5cf572ab0ba08581a30687738457a"
EXT = {"pmoired", "candid", "fouriever", "orbitize", "ehtim", "mpol", "casa", "frank",
       "frap", "visr", "oimodeler", "dlux"}


def roots_of(dec):
    if not (isinstance(dec, ast.Call) and getattr(dec.func, "attr", "") == "validates"):
        return None
    for kw in dec.keywords:
        if kw.arg == "roots":
            try:
                return [str(r) for r in ast.literal_eval(kw.value)]
            except Exception:
                return ["<non-literal>"]
    return []


def ext(rs):
    return [r for r in rs if r.lower() in EXT or r.startswith("golden:")]


rows = []
for p in sorted(pathlib.Path("tests").rglob("*.py")):
    tree = ast.parse(p.read_text())
    mod = []
    for n in tree.body:  # module-level pytestmark
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "pytestmark" for t in n.targets):
            for d in ast.walk(n.value):
                r = roots_of(d)
                if r is not None:
                    mod += r

    def visit(node, prefix, inherited):
        for c in node.body:
            if isinstance(c, ast.ClassDef):
                cr = list(inherited)
                for d in c.decorator_list:
                    cr += roots_of(d) or []
                visit(c, prefix + c.name + "::", cr)
            elif isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)) and c.name.startswith("test"):
                rs = list(inherited)
                for d in c.decorator_list:
                    rs += roots_of(d) or []
                e = ext(rs)
                if e:
                    tid = f"{p.as_posix()}::{prefix}{c.name}"
                    rows.append((tid, ",".join(sorted(set(e))), p.as_posix(), c.lineno,
                                 hashlib.sha256(f"VR-1 fairness:{BASE}:{tid}".encode()).hexdigest()))

    visit(tree, "", mod)
for r in sorted(rows, key=lambda r: r[4]):
    print("\t".join(map(str, r)))
