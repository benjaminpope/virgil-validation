import json,re
N="trust/audit/carbon_reaudit/"
cols=["compares","data","start","priors_objective","settings","controls","tolerance","lock"]
def norm(col,t):
    t=t.strip()
    m=re.match(r"(yes|partial|no|n/a)\b",t.lower())
    if m: return m.group(1)
    if col=="lock":
        tl=t.lower()
        # Debt 1: "version in the lock" is "no" for every package not in requirements-vr1.txt and for every casa row
        # (the worker's casatools differs from the lock's)
        if "not in lock" in tl or "not in requirements" in tl or " not in lock" in tl or tl.startswith("mpol not") or "casatools" in tl: return "no"
        return "yes"
    m=re.match(r"(yes|partial|no|n/a)\b",t.lower())
    return m.group(1) if m else "?"+t[:12]
ours={}
for l in open("trust/audit/external_fairness.md"):
    if l.startswith("| ★ `"):
        c=[x.strip() for x in l.strip().strip("|").split("|")]
        ours[c[0].replace("★","").strip().strip("`")]=[norm(k,x) for k,x in zip(cols,c[2:10])]
rows=[]
for b in range(1,5): rows+=json.load(open(N+f"batch{b}.json"))
out=[];tot=0;nd=0;mat=0
for i,r in enumerate(rows,1):
    o=ours[r["test_id"]]; cv=[norm(c,r[c]["verdict"]) if c!="lock" else norm("lock",r[c]["verdict"]+" ") for c in cols]
    # carbon lock verdict: yes/no/partial directly
    cv[7]=r["lock"]["verdict"].lower()
    for c,a,b in zip(cols,o,cv):
        tot+=1
        if a!=b:
            nd+=1
            hard = {a,b}=={"yes","no"} or (c in("compares","controls","data") and "n/a" not in (a,b))
            mat+=hard
            print(i,r["test_id"].split("::")[1][:40],c,"OURS",a,"CARBON",b,"HARD" if hard else "")
print("cells",tot,"diff",nd,"hard",mat)

# ---- table + stats
ab={"yes":"Y","partial":"P","no":"N","n/a":"–"}
lines=["| # | test | ours (compares/data/start/obj/settings/controls/tol/lock) | Carbon (same order) | cells differing | hard |","|---|---|---|---|---|---|"]
rowsdiff=0;rowshard=0;cmpdiff=0;ctrldiff=0
for i,r in enumerate(rows,1):
    o=ours[r["test_id"]]; cv=[norm(c,r[c]["verdict"]) for c in cols[:7]]+[r["lock"]["verdict"].lower()]
    d=[k for k in range(8) if o[k]!=cv[k]]
    h=[k for k in d if ({o[k],cv[k]}=={"yes","no"} or (cols[k] in("compares","controls","data") and "n/a" not in (o[k],cv[k])))]
    rowsdiff+=bool(d);rowshard+=bool(h);cmpdiff+=(0 in d);ctrldiff+=(5 in d)
    lines.append(f"| {i} | `{r['test_id'].split('/')[-1]}` | {' '.join(ab.get(x,x) for x in o)} | {' '.join(ab.get(x,x) for x in cv)} | {len(d)} | {len(h)} |")
print("rows with any diff",rowsdiff,"rows hard",rowshard,"compares diffs",cmpdiff,"controls diffs",ctrldiff)
print("\n".join(lines))
print("n/a-involved differing cells", sum(1 for r in rows for k,c in enumerate(cols) if (lambda o,cv:o!=cv and "n/a" in (o,cv))(ours[r["test_id"]][k], r[c]["verdict"].lower() if c=="lock" else norm(c,r[c]["verdict"]))))
