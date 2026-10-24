"""gpu_rewrite GR-8i (GR8I_PREREG.md): the gate's judge.

    python gr8i_check.py judge --dir=<gate output dir> --out=<verdict json>

Reads jobs/gr8i_cpu.sh's output directory and the frozen expectations -- GR-3's shas (reference/gr7/expected_gr7.json),
the dry run's L = 11 chain (reference/gr8c/expected_gr8c.json), the offline Fraction reference of the L = 13 system
(reference/gr8i/ref/: exact_solve3.json and the values' sha256; the values in gpu_scratch/l13_elim_probe/) -- and
decides G8i-a..f, one try per check; PASS iff all pass.
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GR = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from gr4_check import barriers_nowall, jsonl, sha, sha_file  # noqa: E402
from gr8b_judge import closure_fields  # noqa: E402

REFV = os.path.join(os.environ.get("N4_WORK", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")), "l13_elim_probe")
L13 = {"rows": 19316127, "pivots": 1311621, "published": 73398, "empty": 18004506, "inconsistent": 0,
       "unknowns": 1311623, "components": 3, "route_c": [1, 73398], "route_c1": [2, 1238225], "route_d": [0, 0]}
ALLOWED = {"native/src/plsteps.h", "native/src/plrun.cu", "native/src/ckpt.h", "native/src/plelim.cu",
           "native/CMakeLists.txt", "native/tests/CMakeLists.txt", "native/tests/test_elim.cu"}
OLDSHA = "75af4b1c081f992660626f1b3228150b721abd50"


def check(c, name, fn):
    try:
        c[name] = bool(fn())
    except Exception as err:  # noqa: BLE001
        c[name] = False
        c[name + "_text"] = f"{type(err).__name__}: {err}"


def ok(c):
    return all(v for k, v in c.items() if not k.endswith("_text"))


def judge(argv):
    o = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    O = o["dir"]
    e7 = os.path.join(GR, "reference", "gr7", "expected_gr7.json")
    ec = os.path.join(GR, "reference", "gr8c", "expected_gr8c.json")
    gr3 = json.load(open(e7))["gr3_shas"]
    dr = json.load(open(ec))["dry_run"]
    st = {x["step"]: x for x in jsonl(f"{O}/steps.jsonl")}
    text = lambda p: open(p).read()  # noqa: E731
    flag = lambda p: text(p).strip() == "true"  # noqa: E731

    def shas_ok(L, d):
        got = {"emit.bin": sha_file(f"{d}/emit.bin"), "records.bin": sha_file(f"{d}/records.bin"),
               "barriers_nowall": sha(barriers_nowall(jsonl(f"{d}/barriers.jsonl")).encode())}
        return got == gr3[str(L)]

    def run_end(name, L):
        x = st[name]
        return x["exit"] == 0 and shas_ok(L, x["dir"]) and "P(L) RUN END" in text(x["log"])

    g = {}
    a = {}
    check(a, "ctest", lambda: "100% tests passed" in text(f"{O}/ctest.log"))
    check(a, "ctest_has_elim", lambda: all(re.search(rf"{t} \.+ +Passed", text(f"{O}/ctest.log")) for t in
                                           ("elim_vs_ref", "mutant_elim_order", "mutant_elim_fastall", "mutant_elim_nodetall")))
    for L in (8, 9, 10, 11):
        check(a, f"L{L}", lambda L=L: run_end(f"L{L}", L))
    g["G8i-a"] = {"checks": a, "ok": ok(a)}

    b = {}

    def te(v):
        t = text(f"{O}/test_elim{v}.out")
        m = re.search(r"systems (\d+) \(seed 1\): mismatches (\d+); routes c (\d+), c' (\d+), d (\d+); two routes (\d+)", t)
        return [int(x) for x in m.groups()], t
    def main_ok():
        (n, mis, rc, rc1, rd, two), t = te("")
        return st["test_elim"]["exit"] == 0 and n == 20000 and mis == 0 and min(rc, rc1, rd) >= 2000 and two >= 1000 \
            and t.rstrip().endswith("PASS") and t.count("ok   ") == 4 and "ok   the in-run path" in t
    check(b, "synthetic_equal_and_covered", main_ok)
    for v in ("_order", "_fastall", "_nodetall"):
        check(b, f"mutant{v}_caught", lambda v=v: st[f"test_elim{v}"]["exit"] != 0 and te(v)[0][1] > 0)
    g["G8i-b"] = {"checks": b, "ok": ok(b)}

    c = {}
    hides = [json.load(open(f"{O}/hide/L11_k{k}_s{s}.json")) for k in (50, 200, 1000, 3000) for s in (1, 2, 3)]
    check(c, "twelve_runs", lambda: len(hides) == 12 and all(st[f"hide_k{k}_s{s}"]["exit"] == 0
                                                          for k in (50, 200, 1000, 3000) for s in (1, 2, 3)))
    check(c, "equal_to_ref", lambda: all(h["equal_to_ref"] for h in hides))
    check(c, "truth", lambda: all(h["truth_mismatch"] == 0 and h["new"]["refusal"] == "" for h in hides))
    check(c, "hidden_k", lambda: all(h["hidden"] == h["k"] for h in hides))
    check(c, "each_route", lambda: all(sum(h["new"][r][0] for h in hides) >= 1 for r in ("route_c", "route_c1", "route_d")))
    g["G8i-c"] = {"checks": c, "ok": ok(c), "routes": {r: sum(h["new"][r][0] for h in hides) for r in ("route_c", "route_c1", "route_d")},
                  "published": [h["new"]["published"] for h in hides]}

    d = {}
    lj = json.load(open(f"{O}/l13/elim.json"))
    n13 = lj["new"]
    check(d, "exit", lambda: st["l13"]["exit"] == 0 and n13["refusal"] == "")
    for k, v in L13.items():
        check(d, k, lambda k=k, v=v: n13[k] == v)
    sums = dict(line.split()[::-1] for line in text(os.path.join(GR, "reference", "gr8i", "ref", "values.sha256")).splitlines())

    def values():
        if sha_file(f"{REFV}/det_unknown_gids.npy") != sums["det_unknown_gids.npy"] or \
                sha_file(f"{REFV}/det_values_V.npy") != sums["det_values_V.npy"]:
            raise ValueError("the reference values differ from their recorded sha256")
        gids, vals = np.load(f"{REFV}/det_unknown_gids.npy"), np.load(f"{REFV}/det_values_V.npy")
        pub = np.fromfile(f"{O}/l13/elim.pub", dtype=np.dtype([("g", "<i8"), ("v", "<i4")]))
        return len(pub) == len(gids) == 73398 and (pub["g"] == gids).all() and (pub["v"].astype(np.int64) == vals).all()
    check(d, "values_equal_reference", values)
    check(d, "elim_wall_le_600s", lambda: n13["wall_s"] <= 600)
    check(d, "tool_wall_le_3600s", lambda: lj["total_s"] <= 3600)
    check(d, "l13_unchanged", lambda: text(f"{O}/l13/listing_before.txt") == text(f"{O}/l13/listing_after.txt"))
    g["G8i-d"] = {"checks": d, "ok": ok(d), "plelim": lj}

    e = {}
    fs = lambda n: text(f"{O}/xb/{n}")  # noqa: E731
    check(e, "old_stopped_after_S", lambda: st["xb_old"]["exit"] == 0 and "P(L) STOPPED after S" in text(st["xb_old"]["log"])
          and f"build {OLDSHA}" in text(st["xb_old"]["log"]))
    check(e, "noflag_refused", lambda: st["xb_noflag"]["exit"] == 3 and f"ckpt.bin was written by build {OLDSHA}" in
          text(st["xb_noflag"]["log"]) and fs("fsum0") == fs("fsum1"))
    check(e, "other_sha_refused", lambda: st["xb_other"]["exit"] == 3 and ("names another build" in text(st["xb_other"]["log"])
          or "not in this build's resume list" in text(st["xb_other"]["log"])) and fs("fsum1") == fs("fsum2"))
    check(e, "forged_unlisted_refused", lambda: st["xb_forged"]["exit"] == 3 and "not in this build's resume list" in
          text(st["xb_forged"]["log"]) and fs("fsum_f0") == fs("fsum_f1"))
    check(e, "resumed_exact", lambda: run_end("xb_resume", 11) and f"RESUME ACROSS BUILDS: ckpt.bin was written by build {OLDSHA}"
          in text(st["xb_resume"]["log"]))
    g["G8i-e"] = {"checks": e, "ok": ok(e)}

    e2 = {}
    D = f"{O}/chain"
    check(e2, "A_go", lambda: st["chainA"]["exit"] == 0 and json.load(open(f"{D}/reprojection.json"))["decision"] == "GO")
    check(e2, "A_old_build", lambda: f"build {OLDSHA}" in text(f"{D}/attempts/" + os.listdir(f"{D}/attempts")[0] + "/plrun.log")
          if len(os.listdir(f"{D}/attempts")) >= 1 else False)
    check(e2, "B_completes", lambda: st["chainB"]["exit"] == 0)
    check(e2, "B_across_builds", lambda: f"RESUME ACROSS BUILDS: ckpt.bin was written by build {OLDSHA}" in text(f"{D}/plrun.resumeS.log"))

    def barriers_to_S():
        bl = jsonl(f"{D}/plrun/barriers.jsonl")
        k = next(i for i, x in enumerate(bl) if x.get("tag") == "inj")
        return sha(barriers_nowall(bl[:k]).encode()) == dr["barriers_to_P_sha256"]
    check(e2, "barriers_to_S", barriers_to_S)
    e11 = dr["L11_gr4"]
    check(e2, "closure_S", lambda: closure_fields(f"{D}/clo_S.json") == e11["closure_S"])
    check(e2, "closure_final", lambda: closure_fields(f"{D}/clo_final.json") == e11["closure_final"])
    check(e2, "inj_S.tsv", lambda: sha_file(f"{D}/inj_S.tsv") == e11["inj_S.tsv"])
    check(e2, "inj_final.tsv", lambda: sha_file(f"{D}/inj_final.tsv") == e11["inj_final.tsv"])

    def values11():
        v = json.load(open(f"{D}/values.json"))
        return v["compared"] == v["equal"] and v["differ"] == 0 and v["missing"] == 0 and v["extra_nonzero"] == 0
    check(e2, "values", values11)
    check(e2, "cert", lambda: json.load(open(f"{D}/cert.json"))["verdict"] == "PASS")
    check(e2, "no_lock_left", lambda: not flag(f"{O}/end.chain_lock") and not flag(f"{O}/end.plrun_lock"))
    g["G8i-e2"] = {"checks": e2, "ok": ok(e2)}

    f = {}
    names = [x for x in text(f"{O}/diffnames.txt").split() if x]
    check(f, "only_allowed_files", lambda: set(names) <= ALLOWED and "native/src/plsteps.h" in names)
    g["G8i-f"] = {"checks": f, "ok": ok(f), "files": names, "stat": text(f"{O}/diffstat.txt").strip().splitlines()[-1:]}

    verdict = "PASS" if all(x["ok"] for x in g.values()) else "FAIL"
    json.dump({"programme": "gpu_rewrite GR-8i gate judge", "dir": O,
               "expected": {p: sha_file(p) for p in (e7, ec, os.path.join(GR, "reference", "gr8i", "ref", "values.sha256"))},
               "gates": g, "verdict": verdict}, open(o["out"], "w"), indent=1)
    for k in g:
        print(f"{k}: {'PASS' if g[k]['ok'] else 'FAIL'}" + ("" if g[k]["ok"] else "  " + ", ".join(
            n for n, v in g[k]["checks"].items() if not n.endswith("_text") and not v)))
    print(f"VERDICT: {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "judge":
        raise SystemExit(__doc__)
    sys.exit(judge(sys.argv[2:]))
