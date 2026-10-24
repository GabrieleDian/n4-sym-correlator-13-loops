"""gpu_rewrite GR-4: the judge (GR4_PREREG.md G4-a ... G4-e) over the gate jobs' outputs.

    python gr4_check.py c4 <closure json> <L>                    one closure json against C-4's (G4-a.3); prints json
    python gr4_check.py inj <plrun outdir> <reference outdir>    the outputs with one inj barrier inserted (G4-b.5)
    python gr4_check.py judge --dir=<gate dir> --expected=<expected_gr4.json>   the verdict
"""
import hashlib
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECTED = f"{ROOT}/reference/gr4/expected_gr4.json"
EMIT = np.dtype([("idx", "<i8"), ("stat", "u1"), ("dropped", "u1"), ("known", "u1"), ("pad", "u1"), ("val", "<i4"),
                 ("born", "<i4"), ("valued", "<i4")])
C4_FIELDS = ("rank", "n_equations", "solved", "used_known_values", "control", "dtless_generated", "equations")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha(open(p, "rb").read())


def c4_compare(cj, L, exp=None):
    """G4-a.3: a closure json against C-4's at the same L -> {"ok": bool, "diffs": [...]}"""
    exp = exp or json.load(open(EXPECTED))
    ref_ent = exp["c4_reference"][str(L)]
    # the expectation names C-4's closure by its path in the development log; the same file (by its sha256) is in
    # reference/c4/
    ref_path = f"{ROOT}/reference/c4/{os.path.basename(ref_ent['json'])}"
    if sha_file(ref_path) != ref_ent["json_sha256"]:
        return {"ok": False, "diffs": [f"{ref_path} does not hash to the frozen reference"]}
    ref = json.load(open(ref_path))
    diffs = []
    for part in ("A", "B"):
        if cj["passes"][part] != ref["passes"][part]:
            diffs.append(f"passes.{part}: {cj['passes'][part]} vs {ref['passes'][part]}")
    if cj["passes"]["F1_images"] != ref["passes"]["F1_images"]:
        diffs.append(f"F1_images {cj['passes']['F1_images']} vs {ref['passes']['F1_images']}")
    for k in C4_FIELDS:
        if cj.get(k) != ref.get(k):
            if k == "equations" and isinstance(cj.get(k), list) and isinstance(ref.get(k), list):
                n = sum(1 for a, b in zip(cj[k], ref[k]) if a != b) + abs(len(cj[k]) - len(ref[k]))
                diffs.append(f"equations: {n} differ (of {len(ref[k])})")
            else:
                diffs.append(f"{k}: {json.dumps(cj.get(k))[:200]} vs {json.dumps(ref.get(k))[:200]}")
    ku = {h: {f: u.get(f) for f in ("kind", "truth", "value", "images")} for h, u in cj["unknowns"].items()}
    kr = {h: {f: u.get(f) for f in ("kind", "truth", "value", "images")} for h, u in ref["unknowns"].items()}
    if ku != kr:
        diffs.append(f"unknowns: {len(set(ku) ^ set(kr))} keys differ, "
                     f"{sum(1 for h in set(ku) & set(kr) if ku[h] != kr[h])} entries differ")
    return {"ok": not diffs, "diffs": diffs, "n_equations": cj.get("n_equations"), "unknowns": len(ku),
            "reference": ref_ent["json"]}


def barriers_nowall(lines):
    out = []
    for x in lines:
        x = dict(x)
        x.pop("wall", None)
        out.append(json.dumps(x, sort_keys=True))
    return "\n".join(out) + "\n"


def inj_compare(out, ref):
    """G4-b.5 / NI-3: <out> = <ref> with one `inj` barrier inserted -> {"ok", "b_inj", "checks"}"""
    rows = [json.loads(x) for x in open(f"{out}/barriers.jsonl")]
    inj = [r for r in rows if r.get("tag") == "inj"]
    checks = {}
    if len(inj) != 1:
        return {"ok": False, "checks": {"one inj barrier": f"{len(inj)} found"}}
    b = inj[0]["barrier"]
    checks["late"] = inj[0].get("late")
    lowered = []
    for r in rows:
        if r is inj[0]:
            continue
        r = dict(r)
        if "barrier" in r and r["barrier"] > b:
            r["barrier"] -= 1
        lowered.append(r)
    ref_rows = [json.loads(x) for x in open(f"{ref}/barriers.jsonl")]
    checks["barriers_nowall"] = barriers_nowall(lowered) == barriers_nowall(ref_rows)
    checks["records.bin"] = sha_file(f"{out}/records.bin") == sha_file(f"{ref}/records.bin")
    e = np.fromfile(f"{out}/emit.bin", dtype=EMIT).copy()
    checks["no born/valued at b_inj"] = bool(not ((e["born"] == b).any() or (e["valued"] == b).any()))
    for f in ("born", "valued"):
        m = e[f] > b
        e[f][m] -= 1
    checks["emit.bin (renumbered)"] = sha(e.tobytes()) == sha_file(f"{ref}/emit.bin")
    for name in ("nz.bin", "unknown.bin"):
        p, q = f"{out}/export/final/{name}", f"{ref}/export/final/{name}"
        if os.path.exists(q):
            checks[f"export/final/{name}"] = os.path.exists(p) and sha_file(p) == sha_file(q)
    return {"ok": all(v is True for k, v in checks.items() if k != "late"), "b_inj": b, "checks": checks}


def jsonl(p):
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def text(p):
    return open(p).read() if os.path.exists(p) else ""


def shas3(out):
    """emit.bin, records.bin, barriers without walls (GR-5's definition)"""
    try:
        return {"emit.bin": sha_file(f"{out}/emit.bin"), "records.bin": sha_file(f"{out}/records.bin"),
                "barriers_nowall": sha(barriers_nowall(jsonl(f"{out}/barriers.jsonl")).encode())}
    except FileNotFoundError:
        return None


def phase_d_counts(out):
    rows = jsonl(f"{out}/barriers.jsonl")
    d0 = next((r for r in rows if r.get("tag") == "d0"), {})
    r0 = next((r for r in rows if r.get("tag") == "r0"), {})
    e = next((r for r in rows if r.get("tag") == "phase_d_end"), {})
    return {"d0": [d0.get("records"), d0.get("new_inherit_nz")],
            "r0": [r0.get(k) for k in ("contributions", "items", "failed", "pulled", "via_row", "balanced")],
            "sweeps": [r["records"] for r in rows if re.fullmatch(r"s\d+", r.get("tag", ""))],
            "dend": [e.get(k) for k in ("undetermined", "nonzero", "registered", "opened")]}


def last_json_line(p):
    for ln in reversed(text(p).splitlines()):
        if ln.startswith("{"):
            try:
                return json.loads(ln)
            except ValueError:
                pass
    return None


def census_ok(c, L, exp):
    if not c:
        return False
    cp, pc = c.get("campaign", {}), c.get("positive_control", {})
    return bool(c.get("ok") and c.get("reproduces_published") and c.get("n_fgraphs") == exp["published_nonzero"][str(L)]
                and cp.get("dataset_nonzero_not_in_campaign") == 0 and cp.get("dataset_nonzero_not_in_campaign_dtless") == 0
                and cp.get("campaign_nonzero_not_in_dataset") == 0 and cp.get("emit_undetermined") == 0 and pc.get("detected"))


def values_ok(v, L, exp):
    return bool(v and v.get("equal") == exp["published_nonzero"][str(L)] and v.get("compared") == v.get("equal")
                and v.get("differ") == 0 and v.get("missing") == 0 and v.get("extra_nonzero") == 0)


def closure_core(cj, dtless):
    if not cj:
        return {"solved": False}
    dt = {h: u["value"] for h, u in cj["unknowns"].items() if u["kind"] == "dtless"}
    return {"solved": cj.get("solved") is True, "dtless": dt == dtless, "dtless_values": dt,
            "controls 50/50": cj.get("control") == {"n": 50, "mismatch": {}},
            "free": sum(1 for u in cj["unknowns"].values() if u["kind"] == "free")}


def judge(O, exp_path):
    exp = json.load(open(exp_path))
    st = {s["step"]: s for s in jsonl(f"{O}/steps.jsonl") + jsonl(f"{O}/steps_gpu.jsonl")}
    ex = lambda n: st.get(n, {}).get("exit")  # noqa: E731
    G = {}
    # ---- G4-a, G4-b, G4-d per L
    a_all, b_all, d_all = {}, {}, {}
    for L in (8, 9, 10, 11):
        d = f"{O}/L{L}"
        dtless = exp["dtless"][str(L)]
        a = {"final exit 0": ex(f"L{L}.final") == 0}
        al = text(f"{d}/adapt_final.log")
        aj = last_json_line(f"{d}/adapt_final.log") or {}
        a["adapter: input bound, digests distinct"] = (ex(f"L{L}.adapt_final") == 0 and "pairwise distinct" in al
                                                       and "= the packed file's nonzero rows" in str(aj.get("input", {}).get("binding")))
        cj = jload(f"{d}/clo_final.json")
        cc = closure_core(cj, dtless)
        a["closure exit 0, SOLVED"] = ex(f"L{L}.clo_final") == 0 and cc["solved"]
        a["DT-less as expected"] = cc.get("dtless", False)
        a["controls 50/50"] = cc.get("controls 50/50", False)
        cmp4 = c4_compare(cj, L, exp) if cj else {"ok": False, "diffs": ["no closure json"]}
        a["json = C-4's"] = cmp4["ok"]
        a["inject file = C-4's"] = (os.path.exists(f"{d}/inj_final.tsv")
                                    and sha_file(f"{d}/inj_final.tsv") == exp["c4_reference"][str(L)]["inject_sha256"])
        a["census"] = ex(f"L{L}.census_final") == 0 and census_ok(jload(f"{d}/census_final.json"), L, exp)
        a["emit_vs_published"] = ex(f"L{L}.values_final") == 0 and values_ok(jload(f"{d}/values_final.json"), L, exp)
        a_all[str(L)] = {"pass": all(a.values()), "checks": a, "dtless": cc.get("dtless_values"), "c4_diffs": cmp4["diffs"]}
        # G4-b
        b = {"stop S: exit 0, 0 undetermined": ex(f"L{L}.stopS") == 0 and "STOPPED after S: 0 undetermined" in text(f"{d}/cpu_S.log")}
        eS, eF = jload(f"{d}/cpu_S/export/S/export.json"), jload(f"{d}/cpu_final/export/final/export.json")
        b["export/S: n_unknown 0, n_nonzero = final's"] = bool(eS and eF and eS["n_unknown"] == 0 and eS["n_nonzero"] == eF["n_nonzero"])
        cs = jload(f"{d}/clo_S.json")
        cS = closure_core(cs, dtless)
        b["stopped closure: exit 0, SOLVED, STOPPED, 0 free"] = (ex(f"L{L}.clo_S") == 0 and cS["solved"] and cs.get("run_kind") == "STOPPED"
                                                                 and cS.get("free") == 0)
        kv = lambda c: {h: (u["kind"], u["value"]) for h, u in c["unknowns"].items()} if c else None  # noqa: E731
        b["stopped closure's unknowns = the final's"] = kv(cs) is not None and kv(cs) == kv(cj)
        b["stopped inject file = the final's"] = (os.path.exists(f"{d}/inj_S.tsv") and os.path.exists(f"{d}/inj_final.tsv")
                                                  and open(f"{d}/inj_S.tsv", "rb").read() == open(f"{d}/inj_final.tsv", "rb").read())
        dr = exp["late_plumbing"]["dry_run"][str(L)]
        want = (f"late inject: dry run: {dr['pairs']} pairs, 0 to publish, 2 equal repeats, {dr['undiscovered']} undiscovered; "
                f"0 of ")
        rl = text(f"{d}/cpu_S.resume.log")
        b["resume: exit 0, the dry run line"] = ex(f"L{L}.resumeS") == 0 and want in rl and "every residual 0" in rl
        ic = jload(f"{d}/inj_check.json") or {}
        b["outputs = the finished leg's with one late inj barrier"] = bool(ic.get("ok") and ic.get("checks", {}).get("late") == 1)
        if L == 11:
            g = f"{d}/gpu_S"
            b["GPU: export/S = the CPU's"] = all(
                os.path.exists(f"{g}/export/S/{n}") and sha_file(f"{g}/export/S/{n}") == sha_file(f"{d}/cpu_S/export/S/{n}")
                for n in ("nz.bin", "unknown.bin"))
            b["GPU: resumed outputs = the CPU's"] = (ex(f"gpu.L{L}.resumeS") == 0 and shas3(g) is not None
                                                     and shas3(g) == shas3(f"{d}/cpu_S"))
        b_all[str(L)] = {"pass": all(b.values()), "checks": b, "inj_check": ic}
        # G4-d
        dd = {}
        want3 = exp["gr3_shas"][str(L)]
        for be in ("cpu", "gpu"):
            dd[f"{be} final = GR-3's shas"] = shas3(f"{d}/{be}_final") == want3
            ck = jload(f"{d}/check_{be}_final.json") or {}
            dd[f"{be} gr3_check G3-a..e PASS"] = ck.get("verdict") == "PASS"
        dd["exports CPU = GPU"] = all(
            os.path.exists(f"{d}/{be}_final/export/final/{n}") for be in ("cpu", "gpu") for n in ("nz.bin", "unknown.bin")) and all(
            sha_file(f"{d}/cpu_final/export/final/{n}") == sha_file(f"{d}/gpu_final/export/final/{n}") for n in ("nz.bin", "unknown.bin"))
        d_all[str(L)] = {"pass": all(dd.values()), "checks": dd}
    G["G4-a"] = {"pass": all(v["pass"] for v in a_all.values()), "per_L": a_all}
    G["G4-b"] = {"pass": all(v["pass"] for v in b_all.values()), "per_L": b_all}
    G["G4-d"] = {"pass": all(v["pass"] for v in d_all.values()), "per_L": d_all}
    # ---- G4-c
    e = exp["early"]
    d = f"{O}/L{e['L']}"
    c = {"stop D: exit 0, 49770 undetermined": ex(f"L{e['L']}.stopD") == 0
         and f"STOPPED after D: {e['undetermined_at_D']} undetermined" in text(f"{d}/cpu_D.log")}
    cl = last_json_line(f"{d}/control.log") or {}
    c["control file: k = 64"] = ex(f"L{e['L']}.control") == 0 and cl.get("k") == e["k"]
    G4c_nonzero_picks = cl.get("nonzero_picks")
    c["early run exit 0"] = ex(f"L{e['L']}.early") == 0
    inj = [r for r in jsonl(f"{d}/cpu_early/barriers.jsonl") if r.get("tag") == "inj"]
    c["one inj barrier, early, as expected"] = (len(inj) == 1 and inj[0].get("late") == 0
                                                and all(inj[0].get(k) == v for k, v in e["barrier"].items()))
    c["Phase D counts = GR-3's"] = phase_d_counts(f"{d}/cpu_early") == e["phase_d_counts_L11"]
    for be in ("cpu", "gpu"):
        ck = jload(f"{d}/check_{be}_early.json") or {}
        for gk in ("G3a", "G3c", "G3d", "G3e"):
            c[f"{be} {gk} PASS"] = list(ck.get(gk, {"?": 0}))[0] == "PASS"
    ce = closure_core(jload(f"{d}/clo_early.json"), exp["dtless"][str(e["L"])])
    c["closure: SOLVED, 034409be = -2, 50/50"] = (ex(f"L{e['L']}.clo_early") == 0 and ce["solved"] and ce.get("dtless")
                                                  and ce.get("controls 50/50"))
    c["census"] = ex(f"L{e['L']}.census_early") == 0 and census_ok(jload(f"{d}/census_early.json"), e["L"], exp)
    c["emit_vs_published"] = ex(f"L{e['L']}.values_early") == 0 and values_ok(jload(f"{d}/values_early.json"), e["L"], exp)
    c["GPU = CPU byte for byte"] = ex(f"gpu.L{e['L']}.early") == 0 and shas3(f"{d}/gpu_early") is not None and \
        shas3(f"{d}/gpu_early") == shas3(f"{d}/cpu_early")
    G["G4-c"] = {"pass": all(c.values()), "checks": c, "inj_barrier": inj[0] if inj else None,
                 "nonzero_picks (reported)": G4c_nonzero_picks,
                 "later_counts_reported": [{k: r.get(k) for k in ("tag", "records", "n_unknown", "n_nonzero", "n_registered", "n_opened")}
                                           for r in jsonl(f"{d}/cpu_early/barriers.jsonl") if r.get("barrier", -1) >= (inj[0]["barrier"] if inj else 1e9)]}
    # ---- G4-e
    c_ = f"{O}/ctl"
    n = {}
    n["NI-1 conflict refused"] = ex("NI-1.conflict") == 3 and "is valued" in text(f"{c_}/c10.conflict.log")
    n["NI-1 then the good file, stopped after P"] = ex("NI-1.then_good") == 0 and "STOPPED after P" in text(f"{c_}/c10.good.log")
    n["NI-3 another file refused"] = ex("NI-3.other") == 3 and "is not the file the run's late injection consumed" in text(f"{c_}/c10.other.log")
    n["NI-3 adopted: = G4-b's L=10 resumed outputs"] = ex("NI-3.adopt") == 0 and shas3(f"{c_}/c10") is not None and \
        shas3(f"{c_}/c10") == shas3(f"{O}/L10/cpu_S")
    n["NI-2 too late refused"] = ex("NI-2.too_late") == 3 and "comes before Phase P" in text(f"{c_}/c10b.late.log")
    n["NI-4 --inject-values on a run started without"] = ex("NI-4.early_on_resume") == 3 and "started without --inject-values" in text(f"{c_}/c10b.early.log")
    n["NI-4 --late-inject on a fresh run"] = ex("NI-4.late_fresh") == 3 and "comes on a --resume" in text(f"{c_}/c10c.log")
    n["NI-4 both injections"] = ex("NI-4.both") == 3 and "one injection per run" in text(f"{c_}/c10b.both.log")
    n["NI-4 early run stopped after S"] = ex("NI-4.e_stopS") == 0 and "STOPPED after S" in text(f"{c_}/e11s.log")
    n["NI-4 resume without its file refused"] = ex("NI-4.e_noflag") == 3 and "started with --inject-values" in text(f"{c_}/e11s.noflag.log")
    n["NI-4 resume with its file = G4-c's outputs"] = ex("NI-4.e_resume") == 0 and shas3(f"{c_}/e11s") is not None and \
        shas3(f"{c_}/e11s") == shas3(f"{O}/L11/cpu_early")
    g5 = jload(f"{c_}/ni5_gr3check.json") or {}
    n["NI-5 wrong value caught"] = ex("NI-5.run") not in (0, None) or list(g5.get("G3a", {"PASS": 0}))[0] != "PASS"
    m1 = jload(f"{c_}/ma1.json") or {}
    n["M-A1 control mismatch"] = ex("M-A1.closure") == 1 and bool((m1.get("control") or {}).get("mismatch"))
    m2 = jload(f"{c_}/ma2_census.json")
    n["M-A2 census fails"] = ex("M-A2.adapt") == 0 and (ex("M-A2.census") != 0 or not (m2 or {}).get("ok"))
    ct, ctg = text(f"{O}/ctest.log"), text(f"{O}/ctest_gpu.log")
    n["unit test_inject, both builds"] = bool(re.search(r"inject_rules \.+ +Passed", ct) and re.search(r"inject_rules \.+ +Passed", ctg))
    n["ctest all passed, both builds"] = "100% tests passed" in ct and "100% tests passed" in ctg
    G["G4-e"] = {"pass": all(n.values()), "checks": n,
                 "messages": {k: [ln for ln in text(p).splitlines() if "refusal" in ln][:1] for k, p in (
                     ("NI-1", f"{c_}/c10.conflict.log"), ("NI-3", f"{c_}/c10.other.log"), ("NI-2", f"{c_}/c10b.late.log"),
                     ("NI-4a", f"{c_}/c10b.early.log"), ("NI-4b", f"{c_}/c10c.log"), ("NI-4c", f"{c_}/c10b.both.log"),
                     ("NI-4d", f"{c_}/e11s.noflag.log"), ("NI-5", f"{c_}/ni5.log"))},
                 "NI-5": {"exit": ex("NI-5.run"), "G3a": list(g5.get("G3a", {"-": 0}))[0] if g5 else None}}
    # ---- G4-f reported
    def tm(p):
        t = text(p + ".time").strip().splitlines()
        return t[-1] if t else None
    rep = {}
    for L in (8, 9, 10, 11):
        d = f"{O}/L{L}"
        rep[str(L)] = {k: tm(f"{d}/{v}") for k, v in (
            ("plrun final cpu", "cpu_final.log"), ("plrun final gpu", "gpu_final.log"), ("stop S", "cpu_S.log"),
            ("resume late", "cpu_S.resume.log"), ("adapter final", "adapt_final.log"), ("closure final", "clo_final.log"),
            ("census", "census_final.log"), ("emit_vs_published", "values_final.log"))}
    rep["11"].update({k: tm(f"{O}/L11/{v}") for k, v in (("stop D", "cpu_D.log"), ("early cpu", "cpu_early.log"),
                                                         ("early gpu", "gpu_early.log"), ("gpu stop S", "gpu_S.log"),
                                                         ("gpu resume late", "gpu_S.resume.log"))})
    G["G4-f (reported)"] = rep
    gates = ("G4-a", "G4-b", "G4-c", "G4-d", "G4-e")
    G["verdict"] = "PASS" if all(G[k]["pass"] for k in gates) else "FAIL"
    G["gates"] = {k: G[k]["pass"] for k in gates}
    return G


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    if argv[0] == "c4":
        print(json.dumps(c4_compare(json.load(open(argv[1])), int(argv[2]))))
        return 0
    if argv[0] == "inj":
        print(json.dumps(inj_compare(argv[1], argv[2])))
        return 0
    if argv[0] == "judge":
        o = dict(a[2:].split("=", 1) for a in argv[1:])
        v = judge(o["dir"], o["expected"])
        print(json.dumps(v, indent=1, default=str))
        return 0 if v["verdict"] == "PASS" else 1
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
