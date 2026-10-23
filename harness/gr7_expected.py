"""gpu_rewrite GR-7: build evidence/gr7/expected_gr7.json (and evidence/gr7/ref/) from production's records, before any
GR-7 code or run (GR7_PREREG.md). Reads only committed artifacts:

  B-9  scientific_log/barren_fibres/evidence/b9_l12/owner_L12_b9_25072238.json      the --presat L = 12 run (early)
  LI   l13-memory:scientific_log/l13_memory/evidence/li/gate/*                       the same line, the late route
  FV   l13-memory:scientific_log/l13_memory/evidence/fv/gate/l13_fv_L12_25173542.out the re-check's PASS line
  C-4  scientific_log/pipeline_completion/evidence/c4/inject_L12_c4_24896031.tsv     the closure's inject file
  GR-3 / GR-4  reference/gr4/expected_gr4.json (GR-3's shas), gr4/L11 (the exports)

    python gr7_expected.py <out dir>      (writes <out>/expected_gr7.json and <out>/ref/)

A development tool, kept as the record of how reference/gr7/ was made: it reads the development log and its
`l13-memory` branch, which are not part of this repository, and refuses to run without them. Its outputs are shipped:
reference/gr7/expected_gr7.json and reference/gr7/ref/.
"""
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = "l13-memory"
LIG = "scientific_log/l13_memory/evidence/li/gate"
FVG = "scientific_log/l13_memory/evidence/fv/gate"
B9 = "scientific_log/barren_fibres/evidence/b9_l12/owner_L12_b9_25072238.json"
C4INJ = "scientific_log/pipeline_completion/evidence/c4/inject_L12_c4_24896031.tsv"
CNT = ("records", "n_opened", "n_registered", "n_nonzero", "n_unknown", "n_dropped", "n_blocked", "new_nz")
if not os.path.isdir(os.path.join(ROOT, "scientific_log")):
    raise SystemExit("gr7_expected.py reads the development log (not shipped); its outputs are reference/gr7/")


def git_blob(path):
    raw = subprocess.run(["git", "-C", ROOT, "show", f"{LIB}:{path}"], check=True, capture_output=True).stdout
    blob = subprocess.run(["git", "-C", ROOT, "rev-parse", f"{LIB}:{path}"], check=True, capture_output=True,
                          text=True).stdout.strip()
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", LIB], check=True, capture_output=True, text=True).stdout.strip()
    return raw, {"source": f"{LIB}:{path}", "branch_head": commit, "blob": blob, "sha256": hashlib.sha256(raw).hexdigest()}


def local(path):
    raw = open(os.path.join(ROOT, path), "rb").read()
    return raw, {"source": path, "sha256": hashlib.sha256(raw).hexdigest()}


def main():
    out = sys.argv[1]
    os.makedirs(os.path.join(out, "ref"), exist_ok=True)
    src = {}
    li_raw, src["LI_owner"] = git_blob(f"{LIG}/owner_L12_li_L12.json")
    li = json.loads(li_raw)
    b9_raw, src["B9_owner"] = local(B9)
    b9 = json.loads(b9_raw)
    # ---- per barrier: production's tags -> plrun's (det -> det<r>, elim -> plrun's elim line + its drain barrier)
    rows = []
    for c in li["closed"]:
        t = c["tag"]
        k = c.get("counters", {})
        r = {"production": c["barrier"], "tag": t}
        if t == "det":
            r["tag"] = f"det{c['det_round']}"
        if t == "det" and c.get("zero_work"):   # plrun: a zero-triple round is the elimination's trigger, no barrier
            r.update(tag="elim_trigger", undetermined=c["drivers"], triples=c["triples"])
            rows.append(r)
            continue
        if t in ("p1", "audit"):
            r.update(drivers=c["drivers"], contributions=c["triples"], failed=c["keys_failed"], balanced=c["keys_balanced"])
            if t == "p1":
                r["tag"] = "p1-close"
            rows.append(r)
            continue
        r["counters"] = {x: k[x] for x in CNT}
        if t == "d0":
            r.update(d0_pairs=k["records"], d0_parents=k["n_registered"])
        elif t == "r0":
            b = next(x for x in b9["closed"] if x["tag"] == "r0")
            r.update(drivers=c["drivers"], contributions=c["triples"], items=b["r0items"], failed=c["keys_failed"],
                     pulled=b["r0_pulled"], via_row=b["opened_via_triple"], balanced=c["keys_balanced"])
        elif t.startswith("s"):
            r.update(drivers=c["drivers"], contributions=c["triples"], failed=c["keys_failed"], balanced=c["keys_balanced"])
        elif t == "det":
            r.update(undetermined=c["drivers"], triples=c["triples"])
        elif t == "elim":
            r["tag"] = "drain"
        rows.append(r)
    # B-9 and LI agree barrier by barrier through Phase D (both routes are identical before Phase S)
    b9d = {c["tag"]: c for c in b9["closed"] if c["tag"] in ("d0", "r0") or c["tag"].startswith("s")}
    for r in rows:
        if r["tag"] in b9d:
            assert {x: b9d[r["tag"]]["counters"][x] for x in CNT} == r["counters"], r["tag"]
    s8 = next(r for r in rows if r["tag"] == "s8")["counters"]
    aud = li["presat_audit"]
    exp = {
        "programme": "gpu_rewrite GR-7 (GR7_PREREG.md): L = 12 end-to-end on one node, the late route (stop after S -> "
                     "the closure -> --late-inject)",
        "sources": src,
        "per_barrier": rows,
        "phase_d_end": {"undetermined": s8["n_unknown"], "nonzero": s8["n_nonzero"], "registered": s8["n_registered"],
                        "opened": s8["n_opened"]},
        "elim": {"undetermined": 2, "published": 0, "inconsistent": 0},
        "stopped": {"undetermined": 2, "digests": ["0fef2355e24671be6cea38da4396691a", "6f2b1215190e190aeb61ec7e34bc4d9b"]},
        "late_inject": {"pairs": 4, "published": 2, "equal_repeats": 0, "undiscovered": 2, "parked": 1, "parked_closed": 1,
                        "undetermined_before": 2, "undetermined_after": 0},
        "audit": {"drivers": aud["drivers"], "contributions": aud["vrows"], "items": aud["r0items"],
                  "keys": aud["keys_offered"], "failed": aud["keys_failed"]},
        "final": {"opened": li["certified"]["counters"]["records"], "records": li["certified"]["counters"]["records"],
                  "discovered": li["certified"]["counters"]["emit_rows"], "nonzero": 35503733,
                  "registered": next(r for r in rows if r["tag"] == "drain")["counters"]["n_registered"]},
        "free_pair": {"6f2b1215190e190aeb61ec7e34bc4d9b": "-17/4", "0fef2355e24671be6cea38da4396691a": "0"},
        "dtless": {"5f51da708477c34e30c5a94156be7df9": "17/4", "1a4288ab6ca6491056e7cfa7bee30870": "25/8"},
        "erratum": {"digest": "1a4288ab6ca6491056e7cfa7bee30870", "published": "57/8", "triangle_rule": "25/8"},
        "published_nonzero": 35503735,
    }
    # the closures, the inject file, the re-check line, the completed vector's census and values (LI and C-4)
    for name, key in (("tc_stop_L12.json", "closure_stopped"), ("tc_final_L12.json", "closure_final"),
                      ("census_completed_L12.json", "census_completed"), ("values_L12.json", "values_completed")):
        raw, src[key] = git_blob(f"{LIG}/{name}")
        open(os.path.join(out, "ref", name), "wb").write(raw)
        src[key]["copy"] = f"ref/{name}"
    tcs, tcf = (json.load(open(os.path.join(out, "ref", n))) for n in ("tc_stop_L12.json", "tc_final_L12.json"))
    exp["closure_stopped"] = {"command": "triangle_closure.py 12 --run=<S> --free-from=<S> --inject-out --out",
                              "n_equations": tcs["n_equations"], "rank": tcs["rank"], "solved": tcs["solved"],
                              "control_n": tcs["control"]["n"], "reference": "ref/tc_stop_L12.json"}
    exp["closure_final"] = {"command": "triangle_closure.py 12 --run=<final> --as-unknown=50 --inject-out --emit-out --out",
                            "n_equations": tcf["n_equations"], "rank": tcf["rank"], "solved": tcf["solved"],
                            "control_n": tcf["control"]["n"], "reference": "ref/tc_final_L12.json"}
    inj_raw, src["inject_c4"] = local(C4INJ)
    open(os.path.join(out, "ref", "inject_L12_c4_24896031.tsv"), "wb").write(inj_raw)
    exp["inject_file"] = {"sha256": src["inject_c4"]["sha256"], "copy": "ref/inject_L12_c4_24896031.tsv"}
    # Amendment 1 (GR7_PREREG.md): the FINAL closure has no free unknown, and an FV-era closure's --inject-out carries
    # the dtless and free rows only -- so its file is LI's inj_final_L12.tsv (the DT-less pair), not C-4's
    fin_raw, src["inject_final_li"] = git_blob(f"{LIG}/inj_final_L12.tsv")
    open(os.path.join(out, "ref", "inj_final_L12.tsv"), "wb").write(fin_raw)
    src["inject_final_li"]["copy"] = "ref/inj_final_L12.tsv"
    exp["inject_file_final"] = {"sha256": src["inject_final_li"]["sha256"], "copy": "ref/inj_final_L12.tsv",
                                "rows": [ln.split("\t") for ln in fin_raw.decode().splitlines()], "amendment": 1}
    fv_raw, src["fv_log"] = git_blob(f"{FVG}/l13_fv_L12_25173542.out")
    line = next(x for x in fv_raw.decode().splitlines() if "-> PASS" in x and "RECHECK" in x)
    exp["recheck"] = {"pass_line": "RECHECK L=12: 2/2 injected free value(s) re-derived exactly -> PASS",
                      "seen_in_production": line.strip()}
    cen = json.load(open(os.path.join(out, "ref", "census_completed_L12.json")))
    val = json.load(open(os.path.join(out, "ref", "values_L12.json")))
    exp["census_completed"] = {"ok": cen["ok"], "published_nonzero": cen["published_nonzero"],
                               "missing": cen["campaign"]["dataset_nonzero_not_in_campaign_total"],
                               "missing_dtless": cen["campaign"]["dataset_nonzero_not_in_campaign_dtless"],
                               "extra": cen["campaign"]["campaign_nonzero_not_in_dataset"],
                               "positive_control_detected": cen["positive_control"]["detected"]}
    exp["values_completed"] = {"compared": val["compared"], "equal": val["equal"], "differ": val["differ"],
                               "differ_digests": [d[0] for d in val["differ_list"]], "missing": val["missing"],
                               "extra_nonzero": val["extra_nonzero"]}
    # no regression at L <= 11: GR-3's shas (as GR-4 recorded them) and GR-4's L = 11 exports
    g4_raw, src["expected_gr4"] = local("reference/gr4/expected_gr4.json")
    exp["gr3_shas"] = json.loads(g4_raw)["gr3_shas"]
    ex = {}
    for kind, path in (("S", "reference/gr4/L11/cpu_S/export_S.json"),
                       ("final", "reference/gr4/L11/cpu_final/export_final.json")):
        if os.path.exists(os.path.join(ROOT, path)):
            e = json.load(open(os.path.join(ROOT, path)))
            ex[kind] = {f: e["files"][f]["blake2b256"] for f in ("nz.bin", "unknown.bin")}
            src[f"gr4_L11_export_{kind}"] = local(path)[1]
    exp["gr4_L11_exports"] = ex
    exp["dryrun_L10"] = {"pairs": 1561, "published": 1561, "parked": 794, "parked_closed": 794,
                         "source": "the GR-4 review's probe (iii), evidence/review_gr4/REVIEW.md item 1"}
    exp["reevaluation_rule"] = {"source": "PLAN.md §9.4", "ram_fraction_of_node": 0.8, "wall_days": 3,
                                "growth": "measured L = 11 -> L = 12 on the same build and node, wall and peak host RAM"}
    json.dump(exp, open(os.path.join(out, "expected_gr7.json"), "w"), indent=1)
    print(f"wrote {out}/expected_gr7.json: {len(rows)} production barriers")


if __name__ == "__main__":
    main()
