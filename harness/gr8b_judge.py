"""gpu_rewrite GR-8b (GR8B_PREREG.md): the gate's judge, `python gr8b_check.py judge --dir=<O> --out=<json>`.

Reads the gate's output directory (jobs/gr8b_cpu.sh) and the frozen expectation reference/gr8b/expected_gr8b.json,
decides G8b-a .. G8b-g, computes G8b-h's memory and disk projections and bounds, and applies the verdict rule.
"""
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GR = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from gr4_check import barriers_nowall, jsonl, sha, sha_file  # noqa: E402
from gr8b_check import fv_outcome  # noqa: E402
from gr8b_cert import EMIT  # noqa: E402

GB = 1e9
GiB = 1024 ** 3
PTAG = re.compile(r"^p\d+(det\d+|elim|drain)?$")     # Phase P's barriers (p1, p1det1, ...), not phase_d_end / p1-close
NZDT = np.dtype([("h1", "<u8"), ("h2", "<u8"), ("V", "<i4"), ("slot", "<u4")])


def steps(o):
    out = {}
    for x in jsonl(os.path.join(o, "steps.jsonl")):
        out[x["step"]] = x
    return out


def ex(st, name):
    return st.get(name, {}).get("exit")


def shas3(d):
    return {"emit.bin": sha_file(f"{d}/emit.bin"), "records.bin": sha_file(f"{d}/records.bin"),
            "barriers_nowall": sha(barriers_nowall(jsonl(f"{d}/barriers.jsonl")).encode())}


def nzset(d):
    a = np.fromfile(f"{d}/export/final/nz.bin", dtype=NZDT)
    o = np.lexsort((a["h2"], a["h1"]))
    return a[["h1", "h2", "V"]][o]


def same_nz(a, b):
    x, y = nzset(a), nzset(b)
    return len(x) == len(y) and bool((x == y).all()), int(len(x))


def productive_p(d, after_inj=False):
    lines = jsonl(f"{d}/barriers.jsonl")
    start = 0
    if after_inj:
        idx = [i for i, x in enumerate(lines) if x.get("tag") == "inj"]
        if not idx:
            return 0, None
        start = idx[-1] + 1
    prod = [x for x in lines[start:] if PTAG.match(str(x.get("tag", ""))) and x.get("records", 0) > 0]
    inj = next((x for x in lines if x.get("tag") == "inj"), None)
    return len(prod), inj


def inj_entries(path):
    """a PLINJ001 file's entries as (production digest of the record's graph, V), in file order (Amendment 1: the
    stopped closure picks a DT-less graph's structure from the first of its sites to arrive, so the record's labelling
    may differ between runs; the graph and the value may not)"""
    import gr4_adapt as g4
    g4.setup("nauty")
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    from residue import nonmap_fg, rec_to_fg
    import struct
    raw = open(path, "rb").read()
    n = struct.unpack_from("<q", raw, 8)[0]
    out = []
    for i in range(n):
        r = raw[16 + i * 196:16 + i * 196 + 192]
        fg = nonmap_fg(r) if (r[0] == 0 and r[1] == 0xFE) else rec_to_fg(r)
        out.append((cert_digest(graph_key(fg)[0]).hex(), struct.unpack_from("<i", raw, 16 + i * 196 + 192)[0]))
    return out


def closure_fields(p):
    j = json.load(open(p))
    return {"unknowns": {h: {"kind": u.get("kind"), "value": u.get("value")} for h, u in sorted(j["unknowns"].items())},
            "rank": j.get("rank"), "n_equations": j.get("n_equations"), "solved": j.get("solved")}


def adapter_line(log):
    for ln in reversed(open(log).read().splitlines()):
        if ln.startswith('{"adapter": "run"'):
            return json.loads(ln)
    return None


def recheck_lines(log):
    return sorted(ln.split("] ", 1)[-1].strip() for ln in open(log) if "RECHECK" in ln)


def emit_indices_ok(d):
    em = np.memmap(f"{d}/emit.bin", dtype=EMIT, mode="r")
    idx = np.sort(np.asarray(em["idx"]))
    return bool(len(idx) and (idx == np.arange(-len(idx), 0)).all())


def pss(log):
    p = log + ".pss.json"
    if not os.path.exists(p):
        return None
    j = json.load(open(p))
    return {"anon_GB": j["peak_anon_shmem_GB"], "file_GB": j["peak_file_GB"], "wall_s": j["wall_s"],
            "processes": j["processes_peak"]}


def judge(argv):
    opts = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    o = opts["dir"]
    epath = os.path.join(GR, "reference", "gr8b", "expected_gr8b.json")
    exp = json.load(open(epath))
    e12, e11 = exp["L12_gr7"], exp["L11_gr4"]
    st = steps(o)
    g = {}

    # ---------------------------------------------------------------- G8b-a
    a = {}
    a["ctest"] = "100% tests passed" in open(f"{o}/ctest.log").read() if os.path.exists(f"{o}/ctest.log") else False
    for L in ("8", "9", "10", "11"):
        d = f"{o}/L{L}/full"
        a[f"L{L}"] = ex(st, f"L{L}.full") == 0 and os.path.exists(f"{d}/emit.bin") and shas3(d) == exp["gr3_shas"][L]
    a["L10.kill"] = ex(st, "L10.kill") == 137 and ex(st, "L10.kill_resume") == 0 and \
        shas3(f"{o}/L10/kill") == exp["gr3_shas"]["10"]
    d = f"{o}/L12/data"
    a["L12.data"] = ex(st, "L12.data.stopS") == 0 and ex(st, "L12.data.late") == 0 and \
        sha(barriers_nowall(jsonl(f"{d}/barriers.jsonl")).encode()) == e12["barriers_nowall_sha256"] and \
        sha_file(f"{d}/emit.bin") == e12["emit.bin"] and sha_file(f"{d}/records.bin") == e12["records.bin"]
    a["ctl.flips"] = all(ex(st, f"ctl.flip_{s}") == 3 and ex(st, f"ctl.flip_{s}_unchanged") == 0 for s in ("recs", "graphs"))
    a["ctl.junk"] = ex(st, "ctl.junk_resume") == 0 and shas3(f"{o}/ctl/junk") == exp["gr3_shas"]["10"]
    a["ctl.magic08"] = ex(st, "ctl.magic08") == 3 and "another format" in open(f"{o}/ctl/magic08.log").read()
    g["G8b-a"] = {"checks": a, "ok": all(a.values())}

    # ---------------------------------------------------------------- G8b-b
    b = {"NA.good": ex(st, "NA.good") == 0, "NB-4.good": ex(st, "NB-4.good") == 0,
         "NB-5.plrun": ex(st, "NB-5.plrun") == 0, "NB-5.cert_PASS": ex(st, "NB-5.cert") == 0}
    for k in ("NA-1", "NA-2", "NA-3", "NA-4", "NA-5", "NB-1", "NB-2", "NB-2a", "NB-3", "NB-4", "NB-5"):
        log = st.get(k, {}).get("log")
        b[k] = ex(st, k) == 2 and log is not None and os.path.exists(log) and "REFUSED" in open(log).read()
    g["G8b-b"] = {"checks": b, "ok": all(b.values())}

    # ---------------------------------------------------------------- G8b-c
    c = {}
    ls = adapter_line(f"{o}/eg12/adapt_S.log") if os.path.exists(f"{o}/eg12/adapt_S.log") else None
    lf = adapter_line(f"{o}/eg12/adapt_final.log") if os.path.exists(f"{o}/eg12/adapt_final.log") else None
    c["S_manifests"] = bool(ls) and ls["manifest_sha"] == e12["manifests_S"]
    c["final_manifests"] = bool(lf) and lf["manifest_sha"] == e12["manifests_final"]
    c["final_emit_tsv"] = bool(lf) and lf["emit_sha"] == e12["emit_tsv_sha256"]
    c["exits"] = ex(st, "eg.adaptS") == 0 and ex(st, "eg.adaptF") == 0
    g["G8b-c"] = {"checks": c, "ok": all(c.values())}

    # ---------------------------------------------------------------- G8b-d
    dd = {}
    try:
        j = json.load(open(f"{o}/cert/gr7_L12.json"))
        dd["gr7_L12"] = j["verdict"] == "PASS" and (j["records"], j["unbalanced"], j["unvalued_terms"]) == \
            (e12["cert"]["records"], e12["cert"]["unbalanced"], e12["cert"]["unvalued_terms"])
    except (OSError, ValueError, KeyError):
        dd["gr7_L12"] = False
    try:
        j = json.load(open(f"{o}/eg12/cert.json"))
        dd["eg12"] = j["verdict"] == "PASS" and j["records"] == e12["cert"]["records"] and j["tiling"] and \
            j["split"].startswith("records.idx")
    except (OSError, ValueError, KeyError):
        dd["eg12"] = False
    for t in ("val", "rhs", "unval", "short", "side"):
        dd[t] = ex(st, f"cert.{t}") in (1, 2)
    g["G8b-d"] = {"checks": dd, "ok": all(dd.values())}

    # ---------------------------------------------------------------- G8b-e
    e = {}
    try:
        got = {ln.split()[1].rsplit("/", 1)[-1]: ln.split()[0] for ln in open(f"{o}/in/g3none_L12.sha256")}
        e["prep_L12"] = got == exp["g3_L12_inputs"]
    except OSError:
        e["prep_L12"] = False
    for L, eg in (("12", f"{o}/eg12"), ("11", f"{o}/eg11")):
        p = f"{eg}/plrun"
        try:
            sm = json.load(open(f"{p}/summary.json"))
            e[f"L{L}.dataset_none"] = sm["dataset"] == "none" and emit_indices_ok(p)
        except (OSError, ValueError, KeyError):
            e[f"L{L}.dataset_none"] = False
    try:
        e["L12.barriers"] = sha(barriers_nowall(jsonl(f"{o}/eg12/plrun/barriers.jsonl")).encode()) == e12["barriers_nowall_sha256"]
        e["L12.closure_S"] = closure_fields(f"{o}/eg12/clo_S.json") == e12["closure_S"]
        e["L12.closure_final"] = closure_fields(f"{o}/eg12/clo_final.json") == e12["closure_final"]
        e["L12.inj_S.tsv"] = sha_file(f"{o}/eg12/inj_S.tsv") == e12["inj_S.tsv"]
        e["L12.late.bin_entries"] = inj_entries(f"{o}/eg12/late.bin") == inj_entries(os.path.join(GR, "reference", "gr7", "L12", "late_L12.bin"))
        e["L12.inj_final.tsv"] = sha_file(f"{o}/eg12/inj_final.tsv") == e12["inj_final.tsv"]
        e["L12.emit_completed"] = sha_file(f"{o}/eg12/emit_completed.tsv") == e12["emit_completed_sha256"]
        e["L12.fv_line"] = any(ln.strip() == e12["fv_line"] for ln in open(f"{o}/eg12/recheck.log"))
    except (OSError, ValueError, KeyError) as err:
        e["L12.error"] = False
        e["L12.error_text"] = str(err)
    try:
        # L = 11: the barriers through the stop = GR-3's before Phase P; the nonzero set = the dataset leg's
        stop = [x for x in jsonl(f"{o}/eg11/plrun/barriers.jsonl")]
        k = next(i for i, x in enumerate(stop) if x.get("tag") == "inj") if any(x.get("tag") == "inj" for x in stop) else len(stop)
        full = jsonl(f"{o}/L11/full/barriers.jsonl")
        kp = next(i for i, x in enumerate(full) if re.match(r"^p\d", str(x.get("tag", ""))))
        e["L11.barriers_to_S"] = barriers_nowall(stop[:k]) == barriers_nowall(full[:kp])
        e["L11.nonzero_set"] = same_nz(f"{o}/eg11/plrun", f"{o}/L11/full")[0]
        e["L11.closure_S"] = closure_fields(f"{o}/eg11/clo_S.json") == e11["closure_S"]
        e["L11.closure_final"] = closure_fields(f"{o}/eg11/clo_final.json") == e11["closure_final"]
        e["L11.inj_S.tsv"] = sha_file(f"{o}/eg11/inj_S.tsv") == e11["inj_S.tsv"]
        e["L11.inj_final.tsv"] = sha_file(f"{o}/eg11/inj_final.tsv") == e11["inj_final.tsv"]
        v = json.load(open(f"{o}/eg11/values.json"))
        e["L11.values"] = v["compared"] == v["equal"] and v["differ"] == 0 and v["missing"] == 0 and v["extra_nonzero"] == 0
    except (OSError, ValueError, KeyError, StopIteration) as err:
        e["L11.error"] = False
        e["L11.error_text"] = str(err)
    e["scripts"] = ex(st, "eg11.script") == 0 and ex(st, "eg12.script") == 0
    g["G8b-e"] = {"checks": e, "ok": all(v for k, v in e.items() if not k.endswith("_text"))}

    # ---------------------------------------------------------------- G8b-f
    f = {}
    try:
        f["fv"] = fv_outcome(f"{o}/eg12/recheck.log") == "PASS"
        f["nf1"] = fv_outcome(f"{o}/eg12/nf1.log") == "REFUSED"
        f["nf2_real"] = fv_outcome(f"{o}/eg12/nf2.log") == "MISMATCH" and recheck_lines(f"{o}/eg12/nf2.log") == e12["nf2_lines"]
        f["nf2_emulated"] = fv_outcome(f"{o}/eg12/nf2e.log") == "MISMATCH" and recheck_lines(f"{o}/eg12/nf2e.log") == e12["nf2_lines"]
        sw = json.loads(open(f"{o}/eg12/nf2e_swap.log").read().strip().splitlines()[-1])
        f["nf2_emulation_exact"] = sw["phase_p_zero_work_after_inject"] is True
        f["stage_check_catches"] = fv_outcome(f"{o}/eg12/nf1.log") != "PASS"
    except (OSError, ValueError, KeyError, IndexError) as err:
        f["error"] = False
        f["error_text"] = str(err)
    g["G8b-f"] = {"checks": f, "ok": all(v for k, v in f.items() if not k.endswith("_text"))}

    # ---------------------------------------------------------------- G8b-g
    gg = {}
    for L in ("10", "11"):
        d = f"{o}/samp/L{L}"
        try:
            n, _ = productive_p(d)
            same, cnt = same_nz(d, f"{o}/L{L}/full")
            cj = json.load(open(f"{d}.cert.json"))
            gg[f"L{L}"] = ex(st, f"samp.L{L}") == 0 and n >= 1 and same and cj["verdict"] == "PASS"
            gg[f"L{L}_productive_p_barriers"] = n
        except (OSError, ValueError, KeyError):
            gg[f"L{L}"] = False
    gg["refuse_without"] = ex(st, "samp.L10.resume_without") == 3 and \
        "sweep-sample" in open(f"{o}/samp/L10d.r1.log").read()
    gg["refuse_other"] = ex(st, "samp.L10.resume_other") == 3
    d = f"{o}/samp/L12"
    try:
        n, inj = productive_p(d, after_inj=True)
        same, cnt = same_nz(d, f"{o}/eg12/plrun")
        cj = json.load(open(f"{d}.cert.json"))
        gg["L12_late"] = ex(st, "samp.L12.stopS") == 0 and ex(st, "samp.L12.late") == 0 and inj is not None and \
            inj.get("published", 0) >= 1 and n >= 1 and same and cj["verdict"] == "PASS"
        gg["L12_published"] = inj.get("published") if inj else None
        gg["L12_productive_p_after_inj"] = n
    except (OSError, ValueError, KeyError):
        gg["L12_late"] = False
    g["G8b-g"] = {"checks": gg, "ok": all(v for k, v in gg.items() if isinstance(v, bool))}

    # ---------------------------------------------------------------- G8b-h
    h = {"steps": {}}
    names = {"adapt_S": "adapter S", "clo_S": "stopped closure", "cert": "certifier", "adapt_final": "adapter final",
             "clo_final": "final closure", "recheck": "FV", "nf2e": "NF-2 emulated", "values": "values"}
    bnd = exp["bounds"]
    ok_h = True
    for k in names:
        p11, p12 = pss(f"{o}/eg11/{k}.log"), pss(f"{o}/eg12/{k}.log")
        if not p12:
            continue
        growth = p12["anon_GB"] / p11["anon_GB"] if p11 and p11["anon_GB"] > 0 else None
        gmax = max(growth or 0, bnd["state_growth"])
        proj = p12["anon_GB"] * GB * gmax / GiB
        row = {"L11": p11, "L12": p12, "growth": round(growth, 2) if growth else None, "L13_GiB": round(proj, 1),
               "wall_growth": round(p12["wall_s"] / p11["wall_s"], 2) if p11 and p11["wall_s"] else None}
        if k in ("adapt_S", "adapt_final"):
            row["bound_L12"] = p12["anon_GB"] <= bnd["adapter_L12_GB"]
            row["bound_L13"] = proj <= bnd["L13_step_GiB"]
            ok_h &= row["bound_L12"] and row["bound_L13"]
        if k == "cert":
            row["bound_L12"] = p12["anon_GB"] <= bnd["certifier_L12_GB"]
            row["bound_L13"] = proj <= bnd["L13_step_GiB"]
            ok_h &= row["bound_L12"] and row["bound_L13"]
        h["steps"][names[k]] = row
    # disk: the end-game's schedule at L = 12 (the real NF-2's copies left out: L = 13 emulates it), x19
    try:
        rows = jsonl(f"{o}/eg12/disk.jsonl")
        sched = []
        for x in rows:
            items = {k: v for k, v in x["items"].items() if "/" not in k and not k.startswith(("plrun_swap", "run_swap"))
                     and k not in ("late_swapped.bin",)}
            sched.append((x["at"], sum(items.values())))
        peak = max(sched, key=lambda t: t[1]) if sched else ("", 0)
        h["disk"] = {"schedule_L12_GB": [(a, round(v / GB, 2)) for a, v in sched], "peak_L12_GB": round(peak[1] / GB, 2),
                     "peak_at": peak[0], "L13_peak_TB": round(peak[1] * bnd["state_growth"] / 1e12, 3)}
        h["disk"]["bound"] = h["disk"]["L13_peak_TB"] <= bnd["L13_disk_TB"]
        ok_h &= h["disk"]["bound"]
    except (OSError, ValueError, KeyError) as err:
        h["disk"] = {"error": str(err)}
        ok_h = False
    h["ok"] = bool(ok_h)
    g["G8b-h"] = h

    core = all(g[k]["ok"] for k in ("G8b-a", "G8b-b", "G8b-c", "G8b-d", "G8b-e", "G8b-f", "G8b-g"))
    verdict = "PASS" if core and h["ok"] else ("PARTIAL" if core else "FAIL")
    res = {"programme": "gpu_rewrite GR-8b judge", "dir": o, "expected": epath, "expected_sha256": sha_file(epath),
           "gates": g, "verdict": verdict}
    json.dump(res, open(opts["out"], "w"), indent=1, default=str)
    for k in ("G8b-a", "G8b-b", "G8b-c", "G8b-d", "G8b-e", "G8b-f", "G8b-g", "G8b-h"):
        print(f"{k}: {'PASS' if g[k]['ok'] else 'FAIL'}")
    print(f"VERDICT: {verdict}")
    return 0 if verdict == "PASS" else 1
