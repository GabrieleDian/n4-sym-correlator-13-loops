"""gpu_rewrite GR-12's judge (GR12_PREREG.md section 5). Reads a job's directory, writes verdict.json.

    python gr12_check.py gate --dir=<O> --out=<json>
    python gr12_check.py g    --dir=<O> --out=<json>     (Amendment 1: G alone)
    python gr12_check.py l12  --dir=<O> --out=<json>
    python gr12_check.py l13  --dir=<O> --out=<json>
    python gr12_check.py l13v --dir=<O> --export-dir=<the L = 13 job's O> --out=<json>   (Amendment 3)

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
# GR12_PREREG.md Amendment 3: the L = 13 file and inputs the re-run is bound to (job 25366377)
L13_FILE_SHA = "e102bbe5898dcfba31761fff46869b3ba7cd5d1e8398fb9d14e0b384f8829b1b"
L13_EMIT_SHA = "4c5708ce0bde0d3ce2812ac828ba240f5c1d06620f13e909891fe77a15de9e0f"
L13_FAMILY_SHA = "87870df89d89d587082099715a9dbce01baba18084f113eb867d96c46caa8418"
L13_FAM_NUL = {"equal": 4695, "zero_absent": 127}
MUTANTS = ("coef", "drop", "move", "swap", "mirror", "ext", "meta")
GATE_LEGS = (("L8", 8), ("L9", 9), ("L10", 10), ("L11a", 11), ("L11b", 11))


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


def gate(d, out):
    j = Judge(d)
    j.item("tests", j.step_ok("tests"))
    for name, L in GATE_LEGS:
        rows, fg = PUB[L]
        j.export(name, L, rows, fg)
        j.verify(name, "vA", ("A", "Aprime", "footer_alphabet"))
        j.verify(name, "vB", ("A", "Aprime", "B", "footer_alphabet"))
    for m in MUTANTS:
        v = load(d, f"mut_{m}.vB.json")
        s = j.st.get(f"mut_{m}.vB")
        ok = j.step_ok(f"mut_{m}.make") and s is not None and s["exit"] == 1 and v is not None \
            and v["verdict"] == "FAIL"
        j.item(f"C: mutant {m} refused", ok, "" if v is None else f"fails {v['fails']}")
    a, b = load(d, "L9.export.json"), load(d, "L9g.export.json")
    j.item("G: L = 9 twice, at two process counts, the same bytes",
           a is not None and b is not None and a["sha256"] == b["sha256"] and a["procs"] != b["procs"],
           "" if a is None or b is None else f"{a['sha256']} ({a['procs']}) / {b['sha256']} ({b['procs']})")
    f = load(d, "F/F.json")
    res = j.verdict(out, "the gate")
    v = json.load(open(out))
    v["reported"] = {"F": f}
    json.dump(v, open(out, "w"), indent=1)
    return res


def g(d, out):
    """GR12_PREREG.md Amendment 1: G alone, the gate's item judged the same way."""
    j = Judge(d)
    a, b = load(d, "L9.export.json"), load(d, "L9g.export.json")
    j.item("G: L = 9 twice, at two process counts, the same bytes",
           j.step_ok("L9.export") and j.step_ok("L9g.export") and a is not None and b is not None
           and a["sha256"] == b["sha256"] and a["procs"] != b["procs"],
           "" if a is None or b is None else f"{a['sha256']} ({a['procs']}) / {b['sha256']} ({b['procs']})")
    return j.verdict(out, "G alone (Amendment 1)")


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


def sha_lines(p):
    """{path: sha256} from a sha256sum listing, or None"""
    if not os.path.exists(p):
        return None
    out = {}
    for line in open(p):
        if line.strip():
            h, f = line.split(None, 1)
            out[f.strip()] = h
    return out


def l13v(d, out, export_dir):
    """GR12_PREREG.md Amendment 3: the verification and F re-run on the L = 13 file job 25366377 wrote, unchanged.
    The export's items are that job's (its report and step); everything else is this run's."""
    j = Judge(d)
    j.item("famcheck's self-test", j.step_ok("famtest"))
    j.item("the chain lock taken and released", j.step_ok("lock") and j.step_ok("unlock"))
    e = j.export("L13", 13, None, L13_FGRAPHS, d=export_dir, st=steps(export_dir))
    fsha = sha_lines(os.path.join(d, "f_graph_13.sha256"))
    j.item("the file is the one exported (Amendment 3's sha)", e is not None and fsha is not None
           and list(fsha.values()) == [L13_FILE_SHA] and e["sha256"] == L13_FILE_SHA, json.dumps(fsha))
    a, b = sha_lines(os.path.join(export_dir, "inputs.sha256")), sha_lines(os.path.join(d, "inputs.sha256"))
    j.item("the inputs' hashes = the export's", a is not None and len(a) == 3 and a == b
           and e is not None and a.get(e["meta"]["source"]["dtless"]) == e["meta"]["source"]["dtless_sha256"]
           and a.get(os.path.join(e["meta"]["source"]["run"], "CORE_CERTIFIED.json"))
           == e["meta"]["source"]["core_certified_sha256"], f"{a} / {b}")
    v = j.verify("L13", "vA", ("A", "Aprime", "footer_alphabet", "famcheck", "dtless", "histogram"))
    if v:
        j.item("A: 696,805,459 f-graphs, no repeat, none missing", v["fgraphs"] == L13_FGRAPHS
               and v["truth_fgraphs"] == L13_FGRAPHS and v["A"]["counts"].get("ours") == L13_FGRAPHS,
               f"{v['fgraphs']} / {v['truth_fgraphs']}")
        fam = v.get("famcheck", {})
        j.item("E: famcheck 1,208,081 equal, 30,144 absent, nothing else",
               fam == {"equal": 1_208_081, "zero_absent": 30_144}, json.dumps(fam))
        j.item("E: the members whose digest ends in 0x00: 4,695 equal, 127 absent, nothing else",
               v.get("famcheck_nul") == L13_FAM_NUL, json.dumps(v.get("famcheck_nul")))
        src = (e or {}).get("meta", {}).get("source", {})
        j.item("the verification's inputs = the export's", v.get("emit_sha256") == L13_EMIT_SHA
               and v.get("family", {}).get("sha256") == L13_FAMILY_SHA
               and v.get("dtless_sha256") == src.get("dtless_sha256"),
               f"emit {v.get('emit_sha256')} family {v.get('family', {}).get('sha256')} dtless {v.get('dtless_sha256')}")
        j.item("the file verified = the file exported", e is not None and v.get("file_sha256") == e["sha256"]
               and v.get("file_bytes") == e["bytes"] and v.get("rows") == e["rows"]
               and v.get("footer", {}).get("fgraphs") == e["meta"]["fgraphs"]
               and v.get("footer", {}).get("writer_commit") == e["meta"]["writer_commit"],
               f"{v.get('file_sha256')} {v.get('file_bytes')} B {v.get('rows')} rows")
    f = load(d, "F/F.json")
    res = j.verdict(out, "the L = 13 verification, re-run (Amendment 3)")
    r = json.load(open(out))
    r["reported"] = {"F": f, "export_dir": export_dir, "verify_wall_s": v and v["verify_wall_s"],
                     "verifier_commit": v and v.get("verifier_commit")}
    json.dump(r, open(out, "w"), indent=1)
    return res


def main(argv):
    o = dict(a[2:].split("=", 1) for a in argv[1:] if a.startswith("--") and "=" in a)
    if argv[0] == "l13v":
        return l13v(o["dir"], o["out"], o["export-dir"])
    return {"gate": gate, "g": g, "l12": l12, "l13": l13}[argv[0]](o["dir"], o["out"])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
