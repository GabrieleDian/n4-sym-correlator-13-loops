"""gpu_rewrite GR-12's judge (GR12_PREREG.md section 5). Reads a job's directory, writes verdict.json.

    python gr12_check.py l12  --dir=<O> --out=<json>
    python gr12_check.py l13  --dir=<O> --out=<json>

Each job writes <O>/steps.jsonl ({"step", "exit", "log"}) and the reports of gr12_export.py (<name>.export.json,
<name>.vA.json / .vB.json) and gr12_mma.py (F.json). Nothing is recomputed here: the judge reads the reports and
the step exits, and checks them against the pre-registered numbers.
"""
import json
import os
import sys

# the published nonzero rows and f-graphs (GR12_PREREG.md section 5)
PUB = {8: (729, 1060), 9: (5661, 10525), 10: (51263, 136433), 11: (489419, 2048262), 12: (4851100, 35503735)}
L13_FGRAPHS = 696_805_459


def steps(d):
    out = {}
    p = os.path.join(d, "steps.jsonl")
    if os.path.exists(p):
        for line in open(p):
            if line.strip():
                s = json.loads(line)
                out[s["step"]] = s
    return out


def load(d, name):
    p = os.path.join(d, name)
    return json.load(open(p)) if os.path.exists(p) else None


class Judge:
    def __init__(self, d):
        self.d = d
        self.st = steps(d)
        self.items = []

    def item(self, name, ok, detail=""):
        self.items.append({"item": name, "ok": bool(ok), "detail": detail})

    def step_ok(self, name):
        s = self.st.get(name)
        return s is not None and s["exit"] == 0

    def export(self, name, L, rows=None, fgraphs=None, d=None, st=None):
        e = load(d or self.d, f"{name}.export.json")
        s = (st or self.st).get(f"{name}.export")
        ok = s is not None and s["exit"] == 0 and e is not None
        if ok:
            ok = not e["meta"]["refusals"]
            if rows is not None:
                ok = ok and e["rows"] == rows
            if fgraphs is not None:
                ok = ok and e["meta"]["fgraphs"] == fgraphs
        self.item(f"{name}: export, refusals 0" + (f", rows {rows}" if rows else "") +
                  (f", f-graphs {fgraphs}" if fgraphs else ""), ok,
                  "" if e is None else f"rows {e['rows']}, f-graphs {e['meta']['fgraphs']}, refusals "
                                       f"{e['meta']['refusals']}, {e['bytes']} B, sha256 {e['sha256']}")
        return e

    def verify(self, name, kind, need):
        v = load(self.d, f"{name}.{kind}.json")
        ok = self.step_ok(f"{name}.{kind}") and v is not None and v["verdict"] == "PASS"
        if ok:
            ok = all(v["checks"].get(c) is True for c in need)
        self.item(f"{name}: verify {kind} ({', '.join(need)})", ok,
                  "" if v is None else f"{v['verdict']} {v['checks']} f-graphs {v.get('fgraphs')} "
                                       f"truth {v.get('truth_fgraphs')} A {v.get('A', {}).get('counts')}")
        return v

    def verdict(self, out, what):
        ok = all(i["ok"] for i in self.items)
        res = {"programme": "gpu_rewrite GR-12", "what": what, "verdict": "PASS" if ok else "FAIL",
               "failed": [i["item"] for i in self.items if not i["ok"]], "items": self.items}
        json.dump(res, open(out, "w"), indent=1)
        print(json.dumps({"verdict": res["verdict"], "failed": res["failed"]}))
        return 0 if ok else 1


def l12(d, out):
    j = Judge(d)
    rows, fg = PUB[12]
    e = j.export("L12", 12, rows, fg)
    v = j.verify("L12", "vB", ("A", "Aprime", "B", "footer_alphabet"))
    res = j.verdict(out, "the L = 12 scale test")
    r = json.load(open(out))
    if e and v:
        r["reported"] = {"bytes": e["bytes"], "anchor_bytes": 330_119_313, "sha256": e["sha256"],
                         "map_cpu_s_per_fgraph": e["map_cpu_s"] / fg, "reduce_cpu_s_per_fgraph": e["reduce_cpu_s"] / fg,
                         "verify_cpu_s_per_fgraph": v["verify_cpu_s"] / fg, "truth_cpu_s_per_fgraph": v["truth_cpu_s"] / fg,
                         "wall_s": e["wall_s"], "verify_wall_s": v["verify_wall_s"], "procs": e["procs"]}
    json.dump(r, open(out, "w"), indent=1)
    return res


def l13(d, out):
    j = Judge(d)
    j.item("the chain lock taken and released", j.step_ok("lock") and j.step_ok("unlock"))
    e = j.export("L13", 13, None, L13_FGRAPHS)
    v = j.verify("L13", "vA", ("A", "Aprime", "footer_alphabet", "famcheck", "dtless", "histogram"))
    if v:
        j.item("A: 696,805,459 f-graphs, no repeat, none missing", v["fgraphs"] == L13_FGRAPHS
               and v["truth_fgraphs"] == L13_FGRAPHS and v["A"]["counts"].get("ours") == L13_FGRAPHS,
               f"{v['fgraphs']} / {v['truth_fgraphs']}")
        fam = v.get("famcheck", {})
        j.item("E: famcheck 1,208,081 equal, 30,144 absent", fam.get("equal") == 1_208_081
               and fam.get("zero_absent") == 30_144, json.dumps(fam))
    f = load(d, "F/F.json")
    res = j.verdict(out, "the L = 13 export")
    r = json.load(open(out))
    if e:
        r["reported"] = {"rows": e["rows"], "bytes": e["bytes"], "sha256": e["sha256"], "wall_s": e["wall_s"],
                         "map_cpu_s": e["map_cpu_s"], "reduce_cpu_s": e["reduce_cpu_s"], "F": f,
                         "verify_wall_s": v and v["verify_wall_s"], "rows_with_q": v and v["rows_with_q"],
                         "fgraphs_extended_char": v and v["fgraphs_extended_char"]}
    json.dump(r, open(out, "w"), indent=1)
    return res


def main(argv):
    o = dict(a[2:].split("=", 1) for a in argv[1:] if a.startswith("--") and "=" in a)
    return {"l12": l12, "l13": l13}[argv[0]](o["dir"], o["out"])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
