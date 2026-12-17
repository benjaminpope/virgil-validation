"""VR-1 V00: split a pytest junit.xml and --durations=0 log into first-look lists.

usage: vr1_first_look.py JUNIT PYTEST_LOG OUTDIR
Writes failed.txt, errored.txt, skipped.tsv, xfailed.tsv, durations.csv,
needs_newton_cg.tsv (failures/errors whose message or traceback names newton_cg;
other missing symbols are deliberately not matched).
"""
import csv, re, sys, xml.etree.ElementTree as ET
from pathlib import Path

junit, log, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
def node_id(classname, name):
    """junit (classname, name) -> pytest node id; collection errors have classname ''."""
    if not classname:
        return name.replace(".", "/") + ".py"
    parts = classname.split(".")
    k = next((i for i, x in enumerate(parts) if x.startswith("Test")), len(parts))
    return "/".join(parts[:k]) + ".py" + "".join("::" + x for x in parts[k:]) + "::" + name


NEWTON = re.compile(r"No module named 'virgil\.newton_cg'|cannot import name .* from 'virgil\.newton_cg'"
                    r"|\('virgil\.newton_cg', 'src/virgil/newton_cg\.py'\)")
fails, errs, skips, xfails, missing = [], [], [], [], []
for tc in ET.parse(junit).getroot().iter("testcase"):
    tid = node_id(tc.get("classname"), tc.get("name"))
    for ch in tc:
        msg = " ".join((ch.get("message") or "").split())
        if ch.tag in ("failure", "error"):
            (fails if ch.tag == "failure" else errs).append(tid)
            if NEWTON.search(msg + (ch.text or "")):
                missing.append((tid, ch.tag, msg))
        elif ch.tag == "skipped":
            (xfails if ch.get("type") == "pytest.xfail" else skips).append((tid, msg))
def w(name, lines):
    (out / name).write_text("".join(l + "\n" for l in lines))
w("failed.txt", sorted(fails)); w("errored.txt", sorted(errs))
w("skipped.tsv", [f"{t}\t{m}" for t, m in sorted(skips)])
w("xfailed.tsv", [f"{t}\t{m}" for t, m in sorted(xfails)])
w("needs_newton_cg.tsv", [f"{t}\t{k}\t{m}" for t, k, m in sorted(missing)])
rows, inblock = [], False
for l in open(log, errors="replace"):
    if "slowest durations" in l:
        inblock = True
        continue
    if inblock and l.lstrip(" \t0123456789-:TZ.").startswith("="):
        break
    m = inblock and re.match(r"^\s*(?:\d{4}-\S+\s+)?([\d.]+)s\s+(setup|call|teardown)\s+(\S.*?)\s*$", l)
    if m: rows.append((float(m[1]), m[3], m[2]))
rows.sort(key=lambda r: (-r[0], r[1], r[2]))
with open(out / "durations.csv", "w", newline="") as f:
    cw = csv.writer(f); cw.writerow(["test_id", "seconds", "phase"])
    cw.writerows((t, s, p) for s, t, p in rows)
print(len(fails), len(errs), len(skips), len(xfails), len(missing), len(rows))
