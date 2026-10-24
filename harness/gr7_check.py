"""gpu_rewrite GR-7: the judge (GR7_PREREG.md G7-a ... G7-j) over the gate jobs' outputs.

    python gr7_check.py same <cpu outdir> <gpu outdir>                     G7-f: the outputs and exports byte for byte
    python gr7_check.py judge --dir=<gate dir> [--expected=<expected_gr7.json>] [--out=<verdict.json>] [--cpu-only]
--cpu-only (the owner, 2026-10-13: the GPU leg is not run -- GPU development paused, kept as plan B): G7-f is NOT RUN,
and the GPU sub-checks of G7-g (gpu_full, gpu_chunk) and G7-i (ctest_gpu) are reported as not run and left out.
"""
NOT_RUN = "not run (owner, 2026-10-13: the GPU leg is not run; GPU development paused as plan B)"
import hashlib
import json
import mmap
import os
import re
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from gr4_check import EMIT, barriers_nowall, c4_compare, jload, jsonl, sha, sha_file, shas3, text  # noqa: E402

EXPECTED = f"{ROOT}/reference/gr7/expected_gr7.json"
EVREL = "reference/gr7"
CNT = ("records", "n_opened", "n_registered", "n_nonzero", "n_unknown", "n_dropped", "n_blocked", "new_nz")
G3 = os.path.join(os.environ.get("N4_WORK", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")), "g3")


def b2_exports(out):
    r = {}
    for kind in ("S", "final"):
        p = f"{out}/export/{kind}/export.json"
        if os.path.exists(p):
            e = json.load(open(p))
            r[kind] = {f: e["files"][f]["blake2b256"] for f in ("nz.bin", "unknown.bin", "zero.bin") if f in e["files"]}
            r[kind]["counts"] = [e["n_nonzero"], e["n_unknown"], e["n_registered"], e["n_discovered"], e["barriers"]]
    return r


def same(a, b):
    """G7-f: emit.bin, records.bin, barriers.jsonl without walls, and the S / final exports' BLAKE2b"""
    sa, sb = shas3(a), shas3(b)
    ea, eb = b2_exports(a), b2_exports(b)
    checks = {k: bool(sa and sb and sa[k] == sb[k]) for k in ("emit.bin", "records.bin", "barriers_nowall")}
    for kind in ("S", "final"):
        checks[f"export {kind}"] = kind in ea and ea.get(kind) == eb.get(kind)
    return {"ok": all(checks.values()), "checks": checks, "cpu": {"shas": sa, "exports": ea}, "gpu": {"shas": sb, "exports": eb}}


def steps(path):
    return {r["step"]: r for r in jsonl(path)}


def our_rows(out):
    """plrun's barriers.jsonl -> [(tag, row with the cumulative n_dropped)]"""
    rows, dropped = [], 0
    for r in jsonl(f"{out}/barriers.jsonl"):
        r = dict(r)
        if "n_opened" in r:
            dropped += r.get("new_dropped", 0)
            r["n_dropped"] = dropped
        rows.append(r)
    return rows


def g7a(out, exp, stop_log):
    rows = our_rows(out)
    tags = [r.get("tag") for r in rows]
    want = [e["tag"] for e in exp["per_barrier"]]
    want = [("elim" if t == "elim_trigger" else t) for t in want]
    want.insert(want.index("det1"), "phase_d_end")
    diffs = []
    if tags != want:
        diffs.append(f"tag sequence {tags} != {want}")
    by = {r.get("tag"): r for r in rows}
    for e in exp["per_barrier"]:
        t = "elim" if e["tag"] == "elim_trigger" else e["tag"]
        r = by.get(t)
        if r is None:
            diffs.append(f"{t}: absent")
            continue
        if "counters" in e:
            got = {k: r.get(k) for k in CNT}
            if got != e["counters"]:
                diffs.append(f"{t}: counters {got} != {e['counters']}")
        for k in ("d0_pairs", "d0_parents", "drivers", "contributions", "items", "failed", "pulled", "via_row",
                  "balanced", "undetermined", "triples"):
            if k in e and t not in ("audit", "elim"):
                if r.get(k) != e[k]:
                    diffs.append(f"{t}.{k}: {r.get(k)} != {e[k]}")
    el = by.get("elim", {})
    for k, v in exp["elim"].items():
        if el.get(k) != v:
            diffs.append(f"elim.{k}: {el.get(k)} != {v}")
    ij = by.get("inj", {})
    li = exp["late_inject"]
    for k in ("pairs", "published", "equal_repeats", "undiscovered", "parked", "parked_closed", "undetermined_before"):
        if ij.get(k) != li[k]:
            diffs.append(f"inj.{k}: {ij.get(k)} != {li[k]}")
    if ij.get("late") != 1:
        diffs.append("inj: not late")
    au = by.get("audit", {})
    for k, v in exp["audit"].items():
        if au.get(k) != v:
            diffs.append(f"audit.{k}: {au.get(k)} != {v}")
    pe = by.get("phase_d_end", {})
    if {k: pe.get(k) for k in exp["phase_d_end"]} != exp["phase_d_end"]:
        diffs.append(f"phase_d_end {pe} != {exp['phase_d_end']}")
    s = jload(f"{out}/summary.json") or {}
    fin = exp["final"]
    got_fin = {"opened": s.get("opened"), "records": s.get("records"), "discovered": s.get("discovered"),
               "nonzero": s.get("nonzero"), "registered": s.get("registered")}
    if got_fin != fin:
        diffs.append(f"final {got_fin} != {fin}")
    line = f"P(L) STOPPED after S: {exp['stopped']['undetermined']} undetermined"
    if line not in text(stop_log):
        diffs.append(f"no '{line}' in {stop_log}")
    return {"PASS" if not diffs else "FAIL": {"diffs": diffs, "barriers": len(rows), "final": got_fin}}


def nz_digests(rows_wanted):
    """the NZ file's digests at the given rows"""
    path = f"{ROOT}/data/packed_loops_nz/loop_12.pkl0"
    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    sizes = struct.unpack_from("<6Q", mm, 24)
    off = 72 + sizes[0] + sizes[1] + sizes[2]
    return {int(r): mm[off + 16 * int(r):off + 16 * int(r) + 16].hex() for r in rows_wanted}


def g7b(out, exp):
    em = np.fromfile(f"{out}/emit.bin", dtype=EMIT)
    cidx = np.fromfile(f"{G3}/L12/cur.idx", dtype=np.int64)
    cval = np.fromfile(f"{G3}/L12/cur.val", dtype=np.int32)
    n = len(cidx)
    vat = np.zeros(n, dtype=np.int64)
    vat[cidx] = cval
    idx, val = em["idx"], em["val"].astype(np.int64)
    nz = val != 0
    a = {"discovered": int(len(em)), "nonzero": int(nz.sum()), "indices_distinct": bool(len(np.unique(idx)) == len(idx)),
         "unvalued": int((em["known"] == 0).sum()), "nonzero_outside_dataset": int((nz & (idx < 0)).sum())}
    inn = nz & (idx >= 0)
    a["nonzero_value_differs"] = int((val[inn] != vat[idx[inn]]).sum())
    a["zero_with_dataset_index"] = int(((~nz) & (idx >= 0)).sum())
    neg = idx[idx < 0]
    a["zero_outside_dataset"] = int(len(neg))
    a["negative_indices_dense"] = bool(len(neg) == 0 or (np.sort(neg) == -np.arange(len(neg), 0, -1)).all())
    seen = np.zeros(n, dtype=bool)
    seen[idx[idx >= 0]] = True
    miss_rows = np.flatnonzero(~seen)
    a["dataset_not_emitted_count"] = int(len(miss_rows))
    miss = sorted(nz_digests(miss_rows[:1000]).values()) if len(miss_rows) <= 1000 else None
    a["dataset_not_emitted"] = miss if miss is not None else f"{len(miss_rows)} rows (not listed)"
    want_miss = sorted(exp["dtless"])
    ok = (a["indices_distinct"] and a["unvalued"] == 0 and a["nonzero_outside_dataset"] == 0
          and a["nonzero_value_differs"] == 0 and a["zero_with_dataset_index"] == 0 and miss == want_miss
          and a["nonzero"] == exp["final"]["nonzero"] and a["discovered"] == exp["final"]["discovered"]
          and a["zero_outside_dataset"] == exp["final"]["discovered"] - exp["final"]["nonzero"] and a["negative_indices_dense"])
    return {"PASS" if ok else "FAIL": a}


def g7c(d, exp):
    c = jload(f"{d}/cert.json") or {}
    files = c.get("sha256", {})
    same_files = all(os.path.exists(f"{d}/cpu/{f}") and sha_file(f"{d}/cpu/{f}") == files.get(f)
                     for f in ("emit.bin", "records.bin"))
    r = {k: c.get(k) for k in ("verdict", "records", "unbalanced", "unvalued_terms", "wall_s", "procs")}
    r["files_are_the_certified"] = same_files
    ok = c.get("verdict") == "PASS" and c.get("records") == exp["final"]["records"] and same_files
    return {"PASS" if ok else "FAIL": r}


def g7d(out, exp, logs):
    s = jload(f"{out}/summary.json") or {}
    r = {"errors": int(sum(s.get("errors", [1]))), "hash_collisions": s.get("hash_collisions"),
         "audit_failed": s.get("audit_failed"), "graphs_not_in_dataset": s.get("graphs_not_in_dataset"),
         "dataset": s.get("dataset"), "zero_graphs_outside_dataset": s.get("zero_graphs_outside_dataset"),
         "residue_pass": s.get("residue_pass"), "refusals_in_logs": [l for l in logs if "refusal" in text(l)]}
    ok = (r["errors"] == 0 and r["hash_collisions"] == 0 and r["audit_failed"] == 0 and r["graphs_not_in_dataset"] == 0
          and r["dataset"] == "nonzero" and r["zero_graphs_outside_dataset"] == exp["final"]["discovered"] - exp["final"]["nonzero"]
          and not r["refusals_in_logs"])
    return {"PASS" if ok else "FAIL": r}


def closure_cmp(cj_path, ref_key, exp):
    cj = jload(cj_path)
    if cj is None:
        return {"ok": False, "diffs": [f"{cj_path} absent"]}
    src = exp["sources"][ref_key]
    fake = {"c4_reference": {"12": {"json": f"{EVREL}/{src['copy']}", "json_sha256": src["sha256"]}}}
    return c4_compare(cj, 12, fake)


def g7e(d, exp, st):
    r, ok = {}, True
    ident = open(f"{d}/run_S/ident.bin", "rb").read() if os.path.exists(f"{d}/run_S/ident.bin") else b""
    unk = sorted(ident[o:o + 16].hex() for o in range(0, len(ident), 33) if ident[o + 32] == 1)
    r["stopped_unknowns"] = unk
    ok &= unk == sorted(exp["stopped"]["digests"])
    cs = closure_cmp(f"{d}/clo_S.json", "closure_stopped", exp)
    r["closure_stopped_vs_LI"] = cs
    ok &= cs["ok"]
    cj = jload(f"{d}/clo_S.json") or {"unknowns": {}}
    vals = {h: u.get("value") for h, u in cj["unknowns"].items()}
    want = dict(exp["free_pair"], **exp["dtless"])
    r["stopped_values"] = vals
    ok &= vals == want
    inj = sha_file(f"{d}/inj_S.tsv") if os.path.exists(f"{d}/inj_S.tsv") else None
    r["inject_file_sha256"] = inj
    ok &= inj == exp["inject_file"]["sha256"]
    cc = jload(f"{d}/run/CORE_CERTIFIED.json") or {}
    cert = cc.get("adapter", {}).get("certification", {})
    r["core_certified_binds"] = {"sha256": cert.get("sha256"), "cert.json": sha_file(f"{d}/cert.json") if os.path.exists(f"{d}/cert.json") else None}
    ok &= bool(cert) and cert.get("sha256") == r["core_certified_binds"]["cert.json"]
    r["adapter_rechecks"] = ["registry re-read" in text(f"{d}/adapt_S.log"), "registry re-read" in text(f"{d}/adapt_final.log")]
    ok &= all(r["adapter_rechecks"])
    cf = closure_cmp(f"{d}/clo_final.json", "closure_final", exp)
    r["closure_final_vs_LI"] = cf
    ok &= cf["ok"]
    fj = jload(f"{d}/clo_final.json") or {}
    r["final_control"] = fj.get("control")
    ok &= fj.get("control", {}).get("n") == 50 and not fj.get("control", {}).get("mismatch")
    if "inject_file_final" in exp:
        fi = sha_file(f"{d}/inj_final.tsv") if os.path.exists(f"{d}/inj_final.tsv") else None
        r["inject_file_final_sha256"] = fi
        ok &= fi == exp["inject_file_final"]["sha256"]
    rc = text(f"{d}/recheck.log")
    r["recheck_pass_line"] = exp["recheck"]["pass_line"] in rc
    ok &= r["recheck_pass_line"] and st.get("L12.recheck", {}).get("exit") == 0
    cen = jload(f"{d}/census.json") or {}
    camp = cen.get("campaign", {})
    gc = {"ok": cen.get("ok"), "published_nonzero": cen.get("published_nonzero"),
          "missing": camp.get("dataset_nonzero_not_in_campaign_total"),
          "missing_dtless": camp.get("dataset_nonzero_not_in_campaign_dtless"),
          "extra": camp.get("campaign_nonzero_not_in_dataset"),
          "positive_control_detected": cen.get("positive_control", {}).get("detected")}
    r["census"] = gc
    ok &= gc == exp["census_completed"]
    v = jload(f"{d}/values.json") or {}
    gv = {"compared": v.get("compared"), "equal": v.get("equal"), "differ": v.get("differ"),
          "differ_digests": [x[0] for x in v.get("differ_list", [])], "missing": v.get("missing"),
          "extra_nonzero": v.get("extra_nonzero")}
    r["values"] = gv
    r["erratum_row"] = v.get("differ_list")
    ok &= gv == exp["values_completed"]
    dl = v.get("differ_list") or [[None] * 5]
    ok &= dl[0][3] == exp["erratum"]["published"] and dl[0][4] == exp["erratum"]["triangle_rule"]
    return {"PASS" if ok else "FAIL": r}


def g7g(o, exp, st, stg, cpu_only=False):
    r, ok = {}, True
    for L in ("8", "9", "10", "11"):
        for leg in ("cpu_full", "gpu_full"):
            if cpu_only and leg.startswith("gpu"):
                r[f"L{L}.{leg}"] = NOT_RUN
                continue
            got = shas3(f"{o}/L{L}/{leg}")
            r[f"L{L}.{leg}"] = got == exp["gr3_shas"][L]
            ok &= r[f"L{L}.{leg}"]
    for leg in ("cpu_chunk", "gpu_chunk", "cpu_kill"):
        if cpu_only and leg.startswith("gpu"):
            r[f"L11.{leg}"] = NOT_RUN
            continue
        r[f"L11.{leg}"] = shas3(f"{o}/L11/{leg}") == exp["gr3_shas"]["11"]
        ok &= r[f"L11.{leg}"]
    r["L11.kill_exit"] = st.get("L11.kill", {}).get("exit")
    r["L11.kill_resume_exit"] = st.get("L11.kill_resume", {}).get("exit")
    ok &= r["L11.kill_exit"] not in (0, None) and r["L11.kill_resume_exit"] == 0
    r["L11.kill_resume_at_budget"] = "chunk budget 268435456 bytes" in text(f"{o}/L11/cpu_kill.resume.log")
    ok &= r["L11.kill_resume_at_budget"]
    li = jload(f"{o}/L11/late_inj_check.json") or {}
    r["L11.late_route_inj_check"] = li.get("ok")
    ok &= li.get("ok") is True
    ex = b2_exports(f"{o}/L11/cpu_late")
    r["L11.late_exports_vs_GR4"] = {k: {f: ex.get(k, {}).get(f) == exp["gr4_L11_exports"][k][f] for f in ("nz.bin", "unknown.bin")}
                                   for k in ("S", "final")}
    ok &= all(all(v.values()) for v in r["L11.late_exports_vs_GR4"].values())
    for L in ("10", "11"):
        full = np.fromfile(f"{o}/L{L}/cpu_full/emit.bin", dtype=EMIT) if os.path.exists(f"{o}/L{L}/cpu_full/emit.bin") else None
        nzm = np.fromfile(f"{o}/L{L}/cpu_nz/emit.bin", dtype=EMIT) if os.path.exists(f"{o}/L{L}/cpu_nz/emit.bin") else None
        s = jload(f"{o}/L{L}/cpu_nz/summary.json") or {}
        c = jload(f"{o}/L{L}/cert_nz.json") or {}
        eq = (full is not None and nzm is not None and np.array_equal(
            np.sort(full[full["val"] != 0][["idx", "val"]]), np.sort(nzm[nzm["val"] != 0][["idx", "val"]])))
        # the zero graphs: outside the reduced dataset (negative indices), or -- the non-map ones, which the residue pass
        # indexes by digest in the FULL index (PL_PACKED_DIR = packed_loops_c1 here) -- at their full-dataset index,
        # where the full run also has them at 0 (corrected after the L <= 11 legs ran; the pre-registered conditions
        # are the nonzero values, the certification and graphs_not_in_dataset)
        zin = nzm[(nzm["val"] == 0) & (nzm["idx"] >= 0)] if nzm is not None else None
        fz = {int(i) for i in full["idx"][full["val"] == 0]} if full is not None else set()
        nonmap = re.findall(r"emit: (\d+) non-map graphs", text(f"{o}/L{L}/cpu_nz.log"))
        r[f"L{L}.nzmode"] = {"nonzero_equal_full": bool(eq), "cert": c.get("verdict"), "dataset": s.get("dataset"),
                             "graphs_not_in_dataset": s.get("graphs_not_in_dataset"),
                             "zero_outside": s.get("zero_graphs_outside_dataset"),
                             "zero_with_full_index": None if zin is None else int(len(zin)),
                             "nonmap_indexed_by_digest": int(nonmap[0]) if nonmap else None,
                             "full_zero": int((full["val"] == 0).sum()) if full is not None else None}
        e = r[f"L{L}.nzmode"]
        ok &= bool(eq) and c.get("verdict") == "PASS" and s.get("dataset") == "nonzero" and s.get("graphs_not_in_dataset") == 0 \
            and zin is not None and e["zero_outside"] + e["zero_with_full_index"] == e["full_zero"] \
            and e["zero_with_full_index"] <= (e["nonmap_indexed_by_digest"] or 0) and all(int(x) in fz for x in zin["idx"])
    return {"PASS" if ok else "FAIL": r}


def g7h(o, exp, st):
    r, ok = {}, True
    e = exp["dryrun_L10"]
    line = (f"inject: dry run: {e['pairs']} pairs, {e['published']} to publish, 0 equal repeats, 0 undiscovered; "
            f"{e['parked_closed']} of {e['parked']} parked record(s) closed by it, every residual 0")
    r["L10.all_unknowns_line"] = line in text(f"{o}/L10/cpu_early_all.log")
    g = jload(f"{o}/L10/early_all_gr3check.json") or {}
    r["L10.all_unknowns_G3acd"] = {k: list(g.get(k, {}).keys()) for k in ("G3a", "G3c", "G3d")}
    ok &= r["L10.all_unknowns_line"] and all(v == ["PASS"] for v in r["L10.all_unknowns_G3acd"].values())
    r["L10.perturbed_exit"] = st.get("L10.early_all_perturbed", {}).get("exit")
    lg = text(f"{o}/L10/cpu_early_all_perturbed.log")
    r["L10.perturbed_refusal"] = next((l for l in lg.splitlines() if "refusal" in l), None)
    rows = jsonl(f"{o}/L10/cpu_early_all_perturbed/barriers.jsonl")
    r["L10.perturbed_last_line"] = rows[-1].get("tag") if rows else None
    ok &= r["L10.perturbed_exit"] == 3 and bool(r["L10.perturbed_refusal"]) and "parked record" in r["L10.perturbed_refusal"] \
        and r["L10.perturbed_last_line"] == "phase_d_end"
    d = f"{o}/L12"
    r["L12.perturbed_exit"] = st.get("L12.late_perturbed", {}).get("exit")
    lg = text(f"{d}/late_perturbed.log")
    r["L12.perturbed_refusal"] = next((l for l in lg.splitlines() if "refusal" in l), None)
    r["L12.perturbed_left_the_run_unchanged"] = os.path.exists(f"{d}/late_perturbed.before") and \
        text(f"{d}/late_perturbed.before") == text(f"{d}/late_perturbed.after")
    ok &= r["L12.perturbed_exit"] == 3 and bool(r["L12.perturbed_refusal"]) and "parked record" in r["L12.perturbed_refusal"] \
        and r["L12.perturbed_left_the_run_unchanged"]
    return {"PASS" if ok else "FAIL": r}


def g7i(o, exp, st, stg, cpu_only=False):
    r, ok = {}, True
    c = f"{o}/ctl"
    ns = {x["control"]: x for x in jsonl(f"{c}/ns.jsonl")}
    names = {1: "graphs.seg", 2: "opened.seg", 3: "records.seg", 4: "barriers.jsonl"}
    for i, f in names.items():
        lg = text(f"{c}/NS{i}.log")
        ref = next((l for l in lg.splitlines() if "refusal" in l), "")
        r[f"NS-{i}"] = {"exit": st.get(f"NS-{i}", {}).get("exit"), "refusal": ref,
                        "unchanged": ns.get(f"NS-{i}", {}).get("unchanged")}
        ok &= r[f"NS-{i}"]["exit"] == 3 and f in ref and "differ from the checkpoint" in ref and r[f"NS-{i}"]["unchanged"] is True
    lg = text(f"{c}/NZ1.log")
    r["NZ-1"] = {"exit": st.get("NZ-1", {}).get("exit"), "refusal": next((l for l in lg.splitlines() if "refusal" in l), "")}
    ok &= r["NZ-1"]["exit"] == 3 and "residue table" in r["NZ-1"]["refusal"]
    s = jload(f"{c}/nd/summary.json") or {}
    r["ND-1"] = {"exit": st.get("ND-1", {}).get("exit"), "graphs_not_in_dataset": s.get("graphs_not_in_dataset")}
    ok &= r["ND-1"]["exit"] == 1 and s.get("graphs_not_in_dataset") == 1
    want = {"NA.good": (0, "registry re-read"), "NA-1": (2, "needs --certified"), "NA-2": (2, "the certification says 'FAIL'"),
            "NA-3": (2, "certifies"), "NA-4": (2, "converted"), "NA-5": (2, "the registry values")}
    logs = {"NA.good": "na_good", "NA-1": "na1", "NA-2": "na2", "NA-3": "na3", "NA-4": "na4", "NA-5": "na5"}
    for k, (rc, s_) in want.items():
        lg = text(f"{c}/{logs[k]}.log")
        r[k] = {"exit": st.get(k, {}).get("exit"), "found": s_ in lg}
        ok &= r[k]["exit"] == rc and r[k]["found"]
    d = f"{o}/L12"
    r["NF-1"] = {"exit": st.get("NF-1", {}).get("exit"), "tail": text(f"{d}/nf1.log").strip().splitlines()[-1:]}
    ok &= r["NF-1"]["exit"] == 2 and "did not consume this closure's values" in text(f"{d}/nf1.log")
    # Amendment 3: NF-2 passes iff FV's re-check reports MISMATCH; the run's exit, the dataset's count and the
    # certification are reported
    rs = st.get("NF-2.resume", {}).get("exit")
    sj = jload(f"{d}/nf2_summary.json") or {}
    cj = jload(f"{d}/nf2_cert.json") or {}
    rc = st.get("NF-2.recheck", {}).get("exit")
    mm = rc == 1 and "MISMATCH" in text(f"{d}/nf2_recheck.log")
    r["NF-2"] = {"resume_exit": rs, "graphs_not_in_dataset": sj.get("graphs_not_in_dataset"),
                 "audit_failed": sj.get("audit_failed"), "cert": cj.get("verdict"), "adapter_exit": st.get("NF-2.adapt", {}).get("exit"),
                 "recheck_exit": rc, "recheck_mismatch": mm,
                 "recheck_tail": [l for l in text(f"{d}/nf2_recheck.log").splitlines() if "RECHECK" in l][-1:],
                 "resume_refusal": [l for l in text(f"{d}/nf2.resume.log").splitlines() if "refusal" in l][:1]}
    ok &= mm
    for name in ("ctest.log", "ctest_gpu.log"):
        if cpu_only and name == "ctest_gpu.log":
            r[name] = NOT_RUN
            continue
        t = text(f"{o}/{name}")
        r[name] = re.findall(r"\d+% tests passed(?:, \d+ tests failed)? out of \d+", t)
        ok &= bool(r[name]) and "100% tests passed" in t
    return {"PASS" if ok else "FAIL": r}


def tfile(p):
    t = text(p).strip().splitlines()
    m = re.match(r"([0-9.]+) s wall, (\d+) KB max RSS", t[-1]) if t else None
    return {"wall_s": float(m.group(1)), "max_rss_gb": round(int(m.group(2)) / 1e6, 2)} if m else None


def g7j(o, exp, st, stg):
    d = f"{o}/L12"
    r = {"cpu": {}, "gpu": {}, "tools": {}}
    for k, p in (("L11_full", f"{o}/L11/cpu_full.log.time"), ("L12_stopS", f"{d}/cpu.log.time"),
                 ("L12_resume", f"{d}/cpu.resume.log.time")):
        r["cpu"][k] = tfile(p)
    for k, p in (("L11_full", f"{o}/L11/gpu_full.log.time"), ("L12_stopS", f"{d}/gpu.log.time"),
                 ("L12_resume", f"{d}/gpu.resume.log.time")):
        r["gpu"][k] = tfile(p)
        dm = text(p.replace(".log.time", ".log.devmem")).strip()
        if r["gpu"][k] is not None and dm:
            r["gpu"][k]["device_used_mib"] = int(dm)
    for k in ("adapt_S", "clo_S", "cert", "adapt_final", "clo_final", "recheck", "census", "values"):
        r["tools"][k] = tfile(f"{d}/{k}.log.time")
    per = []
    for row in jsonl(f"{d}/cpu/chunks.jsonl"):
        if "wall" in row:
            per.append({"tag": row.get("tag"), "wall": row["wall"], "hwm_gb": round(row.get("hwm_kb", 0) / 1e6, 1),
                        "host_gb": round(sum(row.get("host_bytes", {}).values()) / 1e9, 1)})
    r["cpu_per_barrier"] = per
    r["disk"] = jsonl(f"{o}/disk.jsonl")
    r["gpu_du"] = text(f"{d}/gpu.du")
    rule = {}
    for leg in ("cpu", "gpu"):
        a, s_, z = r[leg].get("L11_full"), r[leg].get("L12_stopS"), r[leg].get("L12_resume")
        if a and s_ and z:
            w12 = s_["wall_s"] + z["wall_s"]
            m12 = max(s_["max_rss_gb"], z["max_rss_gb"])
            gw, gm = w12 / a["wall_s"], m12 / a["max_rss_gb"]
            rule[leg] = {"L11_wall_s": a["wall_s"], "L12_wall_s": round(w12, 1), "wall_growth": round(gw, 2),
                         "L11_rss_gb": a["max_rss_gb"], "L12_rss_gb": m12, "rss_growth": round(gm, 2),
                         "L13_projection": {"wall_h": round(w12 * gw / 3600, 1), "rss_gb": round(m12 * gm, 1)},
                         "rule": {"ram_768GB_node_ok": m12 * gm <= 0.8 * 768, "ram_1TB_node_ok": m12 * gm <= 0.8 * 1000,
                                  "wall_3_days_ok": w12 * gw <= 3 * 86400}}
    # Amendment 2: --test-passes=8 at L = 11 and L = 12 (the same route), its outputs against the P = 1 leg's
    p8 = {"L11_full": tfile(f"{o}/L11/cpu_p8.log.time"), "L12_stopS": tfile(f"{d}/cpu_p8.log.time"),
          "L12_resume": tfile(f"{d}/cpu_p8.resume.log.time"),
          "L11_shas_equal_gr3": shas3(f"{o}/L11/cpu_p8") == exp["gr3_shas"]["11"],
          "L12_same_as_P1": (jload(f"{d}/p8_vs_p1.json") or {}).get("checks")}
    r["cpu_test_passes_8"] = p8
    a, s_, z = p8["L11_full"], p8["L12_stopS"], p8["L12_resume"]
    if a and s_ and z:
        w12, m12 = s_["wall_s"] + z["wall_s"], max(s_["max_rss_gb"], z["max_rss_gb"])
        gw, gm = w12 / a["wall_s"], m12 / a["max_rss_gb"]
        rule["cpu_P8"] = {"L11_wall_s": a["wall_s"], "L12_wall_s": round(w12, 1), "wall_growth": round(gw, 2),
                          "L11_rss_gb": a["max_rss_gb"], "L12_rss_gb": m12, "rss_growth": round(gm, 2),
                          "L13_projection": {"wall_h": round(w12 * gw / 3600, 1), "rss_gb": round(m12 * gm, 1)},
                          "rule": {"ram_768GB_node_ok": m12 * gm <= 0.8 * 768, "ram_1TB_node_ok": m12 * gm <= 0.8 * 1000,
                                   "wall_3_days_ok": w12 * gw <= 3 * 86400}}
    r["reevaluation"] = rule
    return {"REPORTED": r}


def judge(o, exp_path, out_path, cpu_only=False):
    exp = json.load(open(exp_path))
    st, stg = steps(f"{o}/steps.jsonl"), steps(f"{o}/steps_gpu.jsonl")
    d = f"{o}/L12"
    res = {"programme": "gpu_rewrite GR-7 (GR7_PREREG.md)", "dir": o, "expected": exp_path, "expected_sha256": sha_file(exp_path)}
    res["G7a"] = g7a(f"{d}/cpu", exp, f"{d}/cpu.log")
    res["G7b"] = g7b(f"{d}/cpu", exp)
    res["G7c"] = g7c(d, exp)
    res["G7d"] = g7d(f"{d}/cpu", exp, [f"{d}/cpu.log", f"{d}/cpu.resume.log"])
    res["G7e"] = g7e(d, exp, st)
    g = jload(f"{d}/gpu_vs_cpu.json") or {"ok": False}
    gs = jload(f"{d}/gpu/summary.json") or {}
    gpu_clean = (int(sum(gs.get("errors", [1]))) == 0 and gs.get("hash_collisions") == 0 and gs.get("audit_failed") == 0
                 and gs.get("graphs_not_in_dataset") == 0)
    res["G7f"] = {"PASS" if g.get("ok") and gpu_clean else "FAIL": {"same": g.get("checks"), "gpu_counters_clean": gpu_clean,
                                                                    "gpu_steps": {k: v["exit"] for k, v in stg.items()}}}
    if cpu_only:
        res["G7f"] = {"NOT RUN": NOT_RUN}
    res["G7g"] = g7g(o, exp, st, stg, cpu_only)
    res["G7h"] = g7h(o, exp, st)
    res["G7i"] = g7i(o, exp, st, stg, cpu_only)
    res["G7j"] = g7j(o, exp, st, stg)
    gates = [k for k in res if re.fullmatch(r"G7[a-i]", k) and "NOT RUN" not in res[k]]
    res["not_run"] = [k for k in res if re.fullmatch(r"G7[a-i]", k) and "NOT RUN" in res[k]]
    res["verdict"] = "PASS" if all("PASS" in res[k] for k in gates) else "FAIL"
    if res["not_run"] and res["verdict"] == "PASS":
        res["verdict"] = "PASS on the CPU build; " + ", ".join(res["not_run"]) + " not run (owner decision)"
    res["failed"] = [k for k in gates if "PASS" not in res[k]]
    txt = json.dumps(res, indent=1, default=str)
    if out_path:
        open(out_path, "w").write(txt + "\n")
    print(txt)
    return 0 if res["verdict"].startswith("PASS") else 1


def main():
    cmd = sys.argv[1]
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    opt = dict(a[2:].split("=", 1) for a in sys.argv[2:] if a.startswith("--") and "=" in a)
    if cmd == "same":
        r = same(args[0], args[1])
        print(json.dumps(r, indent=1))
        sys.exit(0 if r.get("ok") else 1)
    elif cmd == "judge":
        sys.exit(judge(opt["dir"], opt.get("expected", EXPECTED), opt.get("out"), "--cpu-only" in sys.argv))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
