"""gpu_rewrite GR-8k (GR8K_PREREG.md): the gate's judge.

    python gr8k_check.py judge --dir=<the job's output dir> --out=<verdict json>

G8k-a (L = 11): the scan in mode `unknowns` equals production's --as-unknown closure at every control image (unknown
terms, known count and sum, right-hand count and sum; production's other images are its DT-less graph's), solves to the
run's values, and meets every sample graph at its own images with its own coefficient. G8k-b (L = 11, the 20 moved to
undetermined): every image a seeing site, no contradiction, s = 0, A = 0 everywhere, the large family O1, and at every
image the co-member count and right-hand side equal G8k-a's. G8k-c (L = 13): the families' check on every row, two
families of 1,238,161 and 64, one free parameter each; the sample re-derived here from family.npz by the prereg's rule
and equal to the job's; the scan over 695,597,375 nonzero and 1,238,225 undetermined graphs, its self-check clean; the
run's directories unchanged. One try per check. PASS iff all three. The outcome is reported, not judged.
"""
import hashlib
import json
import sys
from fractions import Fraction

FL = ("image", "unknown_terms", "known_lhs_terms", "known_lhs_sum", "rhs_terms", "rhs_sum")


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
    O = o["dir"]; X = f"{O}/L11"
    st = {}
    for ln in open(f"{O}/steps.jsonl"):
        x = json.loads(ln); st[x["step"]] = x
    text = lambda p: open(p).read()  # noqa: E731
    g = {}

    a = {}
    check(a, "L11_steps", lambda: all(st[k]["exit"] == 0 for k in ("L11_stop", "L11_adapt", "L11_prod", "L11_prodsample", "L11_a")))
    check(a, "production_solved", lambda: "-> SOLVED" in text(st["L11_prod"]["log"]))
    P = json.load(open(f"{X}/prod.json")); Aj = json.load(open(f"{X}/a.json"))

    def eq_equal():
        pe = {e["image"]: {k: e[k] for k in FL} for e in P["equations"]}
        ae = {e["image"]: {k: e[k] for k in FL} for e in Aj["equations"]}
        dt_images = {i for h, u in P["unknowns"].items() if u["kind"] == "dtless" for i in u["images"]}
        return len(ae) >= 20 and all(pe.get(i) == v for i, v in ae.items()) and set(pe) - set(ae) <= dt_images
    check(a, "equations_equal_production", eq_equal)
    check(a, "values_equal_run", lambda: Aj["values_equal_run"] is True and Aj["rank"] == 20)
    check(a, "self_check", lambda: Aj["self_check_mismatch"] == 0)
    g["G8k-a"] = {"checks": a, "ok": ok(a)}

    b = {}
    check(b, "L11_ctl_steps", lambda: all(st[k]["exit"] == 0 for k in ("L11_ctlexport", "L11_adapt_ctl", "L11_ctlfamily", "L11_b")))
    Bj = json.load(open(f"{X}/b.json"))
    check(b, "A'_found_the_20", lambda: Bj["passes"]["A'"]["graphs"] == 20 and Bj["self_check_mismatch"] == 0)
    check(b, "all_seeing_no_contradiction", lambda: Bj["n_seeing"] == Bj["n_sites"] == len(Aj["equations"]) and Bj["n_contradiction"] == 0)
    check(b, "s_zero_O1", lambda: Bj["outcome"]["large"] == "O1" and Bj.get("s", {}).get("large") == "0")
    check(b, "A_zero_everywhere", lambda: all(Fraction(s["A"]) == 0 for s in Bj["sites"]))

    def same_sites():
        bm = {s["image"]: (s["known_terms"] + s["undetermined_terms"], s["rhs_terms"], s["rhs_sum"]) for s in Bj["sites"]}
        am = {e["image"]: (e["known_lhs_terms"] + len(e["unknown_terms"]), e["rhs_terms"], e["rhs_sum"]) for e in Aj["equations"]}
        return am == bm
    check(b, "sites_equal_G8k-a", same_sites)
    g["G8k-b"] = {"checks": b, "ok": ok(b)}

    c = {}
    check(c, "L13_steps", lambda: all(st[k]["exit"] == 0 for k in ("L13_family", "L13_sample", "L13_scan")))
    Fj = json.load(open(f"{O}/family.json"))
    check(c, "families_checked", lambda: Fj["bad_x0"] == 0 and Fj["bad_n"] == 0 and Fj["rows_checked"] == Fj["active_records"]
          and Fj["sizes"] == {"large": 1238161, "small": 64} and Fj["unknowns"] == 1238225 and Fj["rank"] == Fj["trees"] - 2)
    check(c, "npz_bound", lambda: hashlib.sha256(open(f"{O}/family.npz", "rb").read()).hexdigest() == Fj["npz_sha256"])

    def sample_rule():
        import numpy as np
        z = np.load(f"{O}/family.npz")
        dig = [bytes(r) for r in z["digest"]]
        fam, tree = z["fam"], z["tree"]
        nab = [abs(Fraction(int(p), int(q))) for p, q in zip(z["nn"], z["nd"])]
        pick = {i for i in range(len(dig)) if fam[i] == 1}
        trees = {}
        for i in range(len(dig)):
            if fam[i] == 0:
                trees.setdefault(int(tree[i]), []).append(i)
        for mem in trees.values():
            cnt = {}
            for i in mem:
                cnt[nab[i]] = cnt.get(nab[i], 0) + 1
            mode = max(cnt.items(), key=lambda x: (x[1], -x[0]))[0]
            pick.update(i for i in mem if nab[i] != mode)
            pick.update(sorted(mem, key=lambda i: hashlib.blake2b(dig[i], digest_size=8).digest())[:20])
        Sj = json.load(open(f"{O}/sample.json"))
        return sorted(dig[i].hex() for i in pick) == sorted(m["digest"] for m in Sj["members"]) and len(trees) == 12
    check(c, "sample_by_the_rule", sample_rule)
    J = json.load(open(f"{O}/L13.json"))
    check(c, "scan_counts", lambda: J["passes"]["A"]["graphs"] == 695597375 and J["passes"]["A'"]["graphs"] == 1238225)
    check(c, "scan_self_check", lambda: J["self_check_mismatch"] == 0)
    check(c, "plrun_unchanged", lambda: text(f"{O}/plrun_listing_before.txt") == text(f"{O}/plrun_listing_after.txt"))
    check(c, "run_unchanged", lambda: text(f"{O}/run_listing_before.txt") == text(f"{O}/run_listing_after.txt"))
    g["G8k-c"] = {"checks": c, "ok": ok(c)}

    rep = {k: J.get(k) for k in ("sample", "targets", "n_sites", "n_seeing", "seeing_by_family", "n_contradiction",
                                 "contradictions", "rank", "inconsistent", "single_family_s", "outcome", "s",
                                 "disagreement", "values_report")}
    rep["family"] = {k: Fj[k] for k in ("sizes", "x0_zeros", "free", "trees", "rank")}
    verdict = "PASS" if all(x["ok"] for x in g.values()) else "FAIL"
    json.dump({"programme": "gpu_rewrite GR-8k gate judge", "dir": O, "gates": g, "L13_outcome": rep, "verdict": verdict},
              open(o["out"], "w"), indent=1)
    for k in g:
        print(f"{k}: {'PASS' if g[k]['ok'] else 'FAIL'}" + ("" if g[k]["ok"] else "  " + ", ".join(
            n for n, v in g[k]["checks"].items() if not n.endswith("_text") and not v)))
    print(f"L = 13 outcome: {json.dumps(rep['outcome'])}; s {json.dumps(rep.get('s'))}; seeing {rep['n_seeing']} of "
          f"{rep['n_sites']} sites ({json.dumps(rep['seeing_by_family'])}), contradictions {rep['n_contradiction']}")
    print(f"VERDICT: {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "judge":
        raise SystemExit(__doc__)
    sys.exit(judge(sys.argv[2:]))
