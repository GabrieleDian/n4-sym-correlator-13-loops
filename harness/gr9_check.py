"""gpu_rewrite GR-9 (GR9_PREREG.md + Amendments 1-2): the gate's judge.

    python gr9_check.py judge --dir=<the job's output dir> --gr8l=<evidence/gr8l/L13.json> --out=<verdict json>

G9-a  per leg (tri at loops 10, 11, 12; edge at loops 9, 10, 11): tritest's lines equal production's (gr9_ref.py
      sample), as sorted multisets of (record, image digest, aut, sym, F1), and the leg is not empty.
G9-b  L = 8..11: pltri's site-table sha256 equals gr9_ref.py table's, and the site counts agree.
G9-c  reported, not judged (it passes iff its legs ran): the violations at L = 8..11 and on the two L = 12 legs, against
      the predictions -- 0 everywhere except the published leg (57/8 at 1a4288ab...), whose violations must be exactly
      1a4288ab's triangle-image sites, each with A = (57/8 - 25/8) sum aut / sym over its orbits onto that site.
G9-d  L = 13: pltri's family-site table sha256 equals GR-8l's, at GR-8l's site count, over GR-8k's family file; the run's
      directories unchanged.
G9-e  reported (it passes iff it ran): the L = 13 certification's sites, classes and walls.
PASS iff G9-a, G9-b and G9-d pass and the G9-c and G9-e legs ran. One try per check.
"""
import gzip
import hashlib
import json
import os
import sys
from fractions import Fraction

ERR = "1a4288ab"


def check(c, name, fn):
    try:
        c[name] = bool(fn())
    except Exception as err:  # noqa: BLE001
        c[name] = False
        c[name + "_text"] = f"{type(err).__name__}: {err}"


def ok(c):
    return all(v for k, v in c.items() if not k.endswith("_text") and isinstance(v, bool))


def sha_lines(lines):
    h = hashlib.sha256()
    for ln in lines:
        h.update(ln.encode())
    return h.hexdigest()


def judge(argv):
    o = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    O = o["dir"]
    st = {}
    for ln in open(f"{O}/steps.jsonl"):
        x = json.loads(ln)
        st[x["step"]] = x
    ran = lambda *ks: all(k in st and st[k]["exit"] == 0 for k in ks)  # noqa: E731
    v = {"gates": {}, "report": {}}

    # ---- G9-a
    a, ra = {}, {}
    for leg in ("tri10", "tri11", "tri12", "edge9", "edge10", "edge11"):
        def leg_ok(leg=leg):
            if not ran(f"a_{leg}_native", f"a_{leg}_prod"):
                return False
            nat = sorted(open(f"{O}/a/{leg}.native").read().splitlines(True))
            prod = sorted(open(f"{O}/a/{leg}.prod").read().splitlines(True))
            ra[leg] = {"orbits": len(nat), "records": len({ln.split("\t")[0] for ln in nat}),
                       "f1": sum(ln.rstrip("\n").endswith("\t1") for ln in nat), "sha256_sorted": sha_lines(nat)}
            return len(nat) > 0 and nat == prod
        check(a, leg, leg_ok)
    v["gates"]["G9-a"] = {"pass": ok(a), "checks": a, "legs": ra}

    # ---- G9-b and G9-c at L = 8..11
    b, rc = {}, {}
    for L in (8, 9, 10, 11):
        def tab_ok(L=L):
            if not ran(f"b_L{L}_pltri", f"b_L{L}_ref"):
                return False
            p = json.load(open(f"{O}/b/L{L}.json"))
            r = json.loads(open(f"{O}/b/L{L}.ref.out").read().strip().splitlines()[-1])
            rc[f"L{L}"] = {"sites": p["sites"], "holds": p["holds"], "nontrivial": p["nontrivial"], "violations": p["violations"],
                           "ref_violations": r["violations"], "prediction": "0 violations", "prediction_met": p["violations"] == 0,
                           "orbits_L": p["orbits_L"], "orbits_Lm1": p["orbits_Lm1"], "wall_s": p["wall_s"], "ref_wall_s": r["wall_s"]}
            return p["table_sha256"] == r["table_sha256"] and p["sites"] == r["sites"] and p["violations"] == r["violations"]
        check(b, f"L{L}", tab_ok)
    v["gates"]["G9-b"] = {"pass": ok(b), "checks": b}

    # ---- G9-c at L = 12
    def l12():
        base = json.load(open(f"{O}/c/L12_base.json"))
        pub = json.load(open(f"{O}/c/L12_pub.json"))
        pv = json.load(open(f"{O}/c/published.json"))
        note = pub["override"]
        old, new = (x.strip() for x in note.split(":", 1)[1].split("->"))
        # (GR-9 review, finding 1) the weights from production's orbits, which must equal tritest's
        nat = sorted(open(f"{O}/c/err_orbits.native").read().splitlines())
        prod = sorted(open(f"{O}/c/err_orbits.prod").read().splitlines())
        if not prod or nat != prod:
            raise ValueError("1a4288ab's orbits: tritest differs from production")
        orbits = [ln.split("\t") for ln in prod]
        pred = {}
        for _rec, d, aut, sym, _f1 in orbits:
            pred[d] = pred.get(d, Fraction(0)) + Fraction(int(aut), int(sym))
        delta = Fraction(new) - Fraction(old)
        got = {x[0]: Fraction(x[1]) for x in pub["violation_list"]}
        exact = got == {d: delta * w for d, w in pred.items()}
        rc["L12"] = {
            "published": pv, "override": note, "base_value": old, "published_value": new,
            "published_matches_dataset": pv["digest"].startswith(ERR) and note.startswith(pv["digest"]) and Fraction(pv["value"]) == Fraction(new),
            "base": {k: base[k] for k in ("sites", "holds", "nontrivial", "violations", "seeing", "orbits_L", "orbits_Lm1", "wall_s")},
            "base_prediction": "0 violations", "base_prediction_met": base["violations"] == 0,
            "pub": {k: pub[k] for k in ("sites", "holds", "nontrivial", "violations", "seeing", "wall_s")},
            "err_orbits": len(orbits), "err_sites": len(pred),
            "pub_prediction": "violations exactly at 1a4288ab's triangle-image sites, A = (57/8 - 25/8) sum aut / sym",
            "pub_prediction_met": exact and pub["violations"] == len(pred),
            "pub_violations_outside": sorted(set(got) - set(pred))[:50], "pub_sites_without_violation": sorted(set(pred) - set(got))[:50]}
        return True
    c = {}
    check(c, "L8_11_ran", lambda: all(f"L{L}" in rc for L in (8, 9, 10, 11)))
    check(c, "L12_ran", lambda: ran("c_L12_base", "c_L12_pub", "c_published", "c_err_orbits", "c_err_orbits_prod") and l12())
    v["gates"]["G9-c"] = {"pass": ok(c), "checks": c, "note": "reported, not judged: the predictions are in the report"}
    v["report"]["G9-c"] = rc

    # ---- G9-d and G9-e at L = 13
    d, re_ = {}, {}
    g8 = json.load(open(o["gr8l"]))
    e = {}
    def l13_ran():
        return ran("e_prep", "e_pltri")
    check(e, "L13_ran", l13_ran)
    if e.get("L13_ran"):
        p = json.load(open(f"{O}/e/L13.json"))
        fam = json.load(open(f"{O}/e/family.bin.json"))
        re_.update({k: p[k] for k in ("loop_L_graphs", "family_members", "loop_Lm1_graphs", "orbits_L", "orbits_Lm1", "f1_images_L",
                                      "f1_images_Lm1", "contributions", "passes", "budget", "sites", "holds", "nontrivial", "violations",
                                      "seeing", "family_sites", "table_sha256", "family_table_sha256", "walls", "wall_s", "binding")})
        re_["violation_list"] = p["violation_list"][:200]
        re_["seeing_list"] = p["seeing_list"][:200]
        re_["coverage"] = "a loop-13 graph the run did not register is taken as zero (the run's vector); loop 12 complete"
        check(d, "family_file_is_gr8k", lambda: fam["family_npz_sha256"] == g8["family_sha256"])
        check(d, "members", lambda: p["family_members"] == [1238161, 64])
        check(d, "sites", lambda: p["family_sites"] == g8["n_sites"])
        check(d, "family_table_sha256", lambda: p["family_table_sha256"] == g8["table_sha256"])
        check(d, "run_unchanged", lambda: open(f"{O}/e/plrun_listing_before.txt").read() == open(f"{O}/e/plrun_listing_after.txt").read())
        if not d.get("family_table_sha256") and os.path.exists(g8["table"]):
            mine = open(f"{O}/e/L13.fam.tsv").read().splitlines()
            ref = gzip.open(g8["table"], "rt").read().splitlines()
            diff = [i for i, (x, y) in enumerate(zip(mine, ref)) if x != y]
            d["diff_text"] = f"{len(mine)} vs {len(ref)} lines; {len(diff)} differ; first {[(mine[i], ref[i]) for i in diff[:3]]}"
        bn = 0
        for ln in open(f"{O}/e/L13.fam.tsv"):
            dg, bl, bs, x0, kn, rh, _n = ln.rstrip("\n").split("\t")
            if bl == "0" and bs == "0" and Fraction(kn) + Fraction(x0) - Fraction(rh) == 0 and (x0 != "0" or kn != "0" or rh != "0"):
                bn += 1
        re_["family_sites_blind_nontrivial"] = bn
        re_["gr8l_blind_nontrivial"] = g8["blind_nontrivial"]
    v["gates"]["G9-d"] = {"pass": ok(d) and bool(d), "checks": d}
    v["gates"]["G9-e"] = {"pass": ok(e), "checks": e, "note": "reported, not judged"}
    v["report"]["G9-e"] = re_

    v["verdict"] = "PASS" if all(v["gates"][g]["pass"] for g in ("G9-a", "G9-b", "G9-c", "G9-d", "G9-e")) else "FAIL"
    json.dump(v, open(o["out"], "w"), indent=1)
    for g, x in v["gates"].items():
        print(f"{g}: {'PASS' if x['pass'] else 'FAIL'}  " + ", ".join(f"{k}={'ok' if y else 'NO'}" for k, y in x["checks"].items()
                                                                     if isinstance(y, bool)))
        for k, y in x["checks"].items():
            if k.endswith("_text"):
                print(f"    {k}: {y}")
    if "L12" in rc:
        r = rc["L12"]
        print(f"G9-c L12: base violations {r['base']['violations']} (prediction met {r['base_prediction_met']}); published leg "
              f"{r['pub']['violations']} violations at {r['err_sites']} predicted sites (met {r['pub_prediction_met']})")
    for L in (8, 9, 10, 11):
        if f"L{L}" in rc:
            print(f"G9-c L{L}: {rc[f'L{L}']['violations']} violations of {rc[f'L{L}']['sites']:,} sites")
    if re_:
        print(f"G9-e L13: {re_['sites']:,} sites, holds {re_['holds']:,} (non-trivial {re_['nontrivial']:,}), violations "
              f"{re_['violations']:,}, seeing {re_['seeing']:,}, wall {re_['wall_s']} s")
    print(f"VERDICT: {v['verdict']}")
    return 0 if v["verdict"] == "PASS" else 1


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "judge":
        raise SystemExit(__doc__)
    sys.exit(judge(sys.argv[2:]))
