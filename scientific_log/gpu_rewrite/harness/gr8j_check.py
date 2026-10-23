"""gpu_rewrite GR-8j (GR8J_PREREG.md): the gate's judge.

    python gr8j_check.py judge --dir=<the job's output dir> --out=<verdict json>

G8j-a (L = 11): the script equals production's closure on the same stopped run -- passes A / B (graphs, orbits, kept
terms, F1 images), the DT-less unknowns (034409be..., GR-4's), every equation's fields -- and the mmap worker equals
production's _scan_L (--worker=read) in every pass count, the F1 sites' and pass A's hits' sha256, the candidates and the
equations. G8j-b (L = 13): pass A scanned the export's 695,597,375 nonzero graphs and A' its 1,238,225 undetermined ones;
the 64 small-family digests are all undetermined graphs of the run; the script ended; $D/plrun and $D/run unchanged.
One try per check; PASS iff both. The L = 13 counts are reported, not judged.
"""
import json
import os
import sys

FIELDS = ("image", "unknown_terms", "known_lhs_terms", "known_lhs_sum", "rhs_terms", "rhs_sum")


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
    st = {}
    for ln in open(f"{O}/steps.jsonl"):
        x = json.loads(ln)
        st[x["step"]] = x
    text = lambda p: open(p).read()  # noqa: E731
    g = {}

    a = {}
    check(a, "L11_stopped_after_S", lambda: st["L11_stop"]["exit"] == 0 and "P(L) STOPPED after S" in text(st["L11_stop"]["log"]))
    check(a, "L11_adapted", lambda: st["L11_adapt"]["exit"] == 0)
    check(a, "L11_production_solved", lambda: st["L11_prod"]["exit"] == 0 and "-> SOLVED" in text(st["L11_prod"]["log"]))
    check(a, "L11_script_ran", lambda: st["L11_read"]["exit"] == 0 and st["L11_mmap"]["exit"] == 0)
    P = json.load(open(f"{O}/L11/prod.json"))
    Rd = json.load(open(f"{O}/L11/read.json"))
    Mm = json.load(open(f"{O}/L11/mmap.json"))

    def passes_eq():
        for t in ("A", "B"):
            for k in ("graphs", "orbits", "kept"):
                if P["passes"][t][k] != Rd["passes"][t][k]:
                    return False
        return P["passes"]["F1_images"] == Rd["passes"]["F1_images_AB"]
    check(a, "passes_equal_production", passes_eq)
    p_dtless = sorted(h for h, u in P["unknowns"].items() if u["kind"] == "dtless")
    check(a, "dtless_equal_production", lambda: sorted(Rd["unknowns"]) == p_dtless and len(p_dtless) == 1
          and p_dtless[0].startswith("034409be"))

    def eqs_equal():
        pe = {e["image"]: {k: e[k] for k in FIELDS} for e in P["equations"]}
        re_ = {e["image"]: {k: e[k] for k in FIELDS} for e in Rd["equations"]}
        return pe == re_ and len(pe) >= 1
    check(a, "equations_equal_production", eqs_equal)

    def mmap_eq():
        drop = ("wall_scan_s", "wall_C_s", "slowest_site_s")
        pr = {k: v for k, v in Rd["passes"].items() if k not in drop}
        pm = {k: v for k, v in Mm["passes"].items() if k not in drop}
        return pr == pm and Rd["dtless_generated"] == Mm["dtless_generated"] and Rd["equations"] == Mm["equations"]
    check(a, "mmap_worker_equals_scan_L", mmap_eq)
    g["G8j-a"] = {"checks": a, "ok": ok(a)}

    b = {}
    check(b, "L13_ran", lambda: st["L13_small"]["exit"] == 0 and st["L13"]["exit"] == 0)
    J = json.load(open(f"{O}/L13.json"))
    check(b, "A_scanned_all_nonzero", lambda: J["passes"]["A"]["graphs"] == 695597375)
    check(b, "A'_scanned_all_undetermined", lambda: J["passes"]["A'"]["graphs"] == 1238225)
    check(b, "small_family_64_found", lambda: J["small_family_given"] == 64 and J["small_family_found"] == 64)
    check(b, "plrun_unchanged", lambda: text(f"{O}/plrun_listing_before.txt") == text(f"{O}/plrun_listing_after.txt"))
    check(b, "run_unchanged", lambda: text(f"{O}/run_listing_before.txt") == text(f"{O}/run_listing_after.txt"))
    g["G8j-b"] = {"checks": b, "ok": ok(b)}

    report = {k: J[k] for k in ("n_candidates", "n_dtless_unknowns", "only_through_A'", "n_equations",
                                "equations_by_family", "system")}
    report["passes"] = J["passes"]
    verdict = "PASS" if all(x["ok"] for x in g.values()) else "FAIL"
    json.dump({"programme": "gpu_rewrite GR-8j gate judge", "dir": O, "gates": g, "L13_report": report, "verdict": verdict},
              open(o["out"], "w"), indent=1)
    for k in g:
        print(f"{k}: {'PASS' if g[k]['ok'] else 'FAIL'}" + ("" if g[k]["ok"] else "  " + ", ".join(
            n for n, v in g[k]["checks"].items() if not n.endswith("_text") and not v)))
    print(f"L = 13: {report['n_candidates']} DT-less candidates, {report['n_dtless_unknowns']} unknowns, "
          f"{report['n_equations']} equations, by family {report['equations_by_family']}, system {report['system']}")
    print(f"VERDICT: {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "judge":
        raise SystemExit(__doc__)
    sys.exit(judge(sys.argv[2:]))
