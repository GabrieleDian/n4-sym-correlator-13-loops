"""gpu_rewrite GR-8l (GR8L_PREREG.md + Amendment 1): the gate's judge.

    python gr8l_check.py judge --dir=<the job's output dir> --family=<family.npz> --out=<verdict json>

G8l-a (L = 11): on the control (20 controls n = +/-1 plus ten partners balancing ten sites), gr8l_full.py's per-site
B_L, B_S, known, rhs and A equal gr8k_target.py's at every site, the site sets are equal, s = 0, no contradiction, and
>= 8 balanced blind sites have a nonzero known or X0 part. G8l-b (L = 13): the pass counts equal GR-8j's; GR-8k's 4,839
sites reproduced exactly; the family file is GR-8k's (sha256); the run's directories unchanged. One try per check; PASS
iff both. The L = 13 outcome is reported, not judged.
"""
import hashlib
import json
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
GR = os.path.dirname(HERE)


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
    check(a, "L11_steps", lambda: all(st[k]["exit"] == 0 for k in ("L11_stop", "L11_adapt", "L11_prod", "L11_prodsample", "L11_a",
                                                                     "L11_pairs", "L11_ctlexport", "L11_adapt_ctl", "L11_gr8k", "L11_gr8l")))
    Bk = json.load(open(f"{X}/b.json")); Ll = json.load(open(f"{X}/l.json")); SF = Ll["sites_full"]
    P = json.load(open(f"{X}/pairs_sample.json"))
    check(a, "ten_partners", lambda: len(P["partners"]) == 10 and len(P["members"]) == 30)
    check(a, "site_sets_equal", lambda: {s["image"] for s in Bk["sites"]} == set(SF))

    def per_site():
        for s in Bk["sites"]:
            x = SF[s["image"]]
            A = Fraction(x["known"]) + Fraction(x["X0"]) - Fraction(x["rhs"])
            if (x["B_large"], x["B_small"], x["known"], x["rhs"], str(A)) != (s["B_large"], s["B_small"], s["known_sum"], s["rhs_sum"], s["A"]):
                return False
        return True
    check(a, "per_site_equal", per_site)
    check(a, "s_zero", lambda: Ll["outcome"]["large"] == "O1" and Ll["s"].get("large") == "0" and Bk.get("s", {}).get("large") == "0")
    check(a, "no_contradiction", lambda: Ll["n_contradiction"] == 0 and Bk["n_contradiction"] == 0)
    check(a, "balanced_nontrivial_ge_8", lambda: sum(1 for x in SF.values() if Fraction(x["B_large"]) == 0 and Fraction(x["B_small"]) == 0
                                                     and (Fraction(x["known"]) != 0 or Fraction(x["X0"]) != 0)) >= 8)
    g["G8l-a"] = {"checks": a, "ok": ok(a),
                  "balanced_nontrivial": sum(1 for x in SF.values() if Fraction(x["B_large"]) == 0 and (Fraction(x["known"]) != 0 or Fraction(x["X0"]) != 0)),
                  "sites": len(SF)}

    b = {}
    check(b, "L13_ran", lambda: st["L13"]["exit"] == 0)
    J = json.load(open(f"{O}/L13.json"))
    want = {"A'": (1238225, 29993577), "A": (695597375, 16767350087), "B": (35503735, 1388488664)}
    check(b, "pass_counts_equal_GR-8j", lambda: all((J["passes"][k]["graphs"], J["passes"][k]["orbits"]) == v for k, v in want.items()))
    check(b, "gr8k_sites_reproduced", lambda: J["gr8k_sites"] == {"n": 4839, "missing": 0, "differ": 0})
    rec = text(os.path.join(GR, "reference", "gr8k", "family.npz.sha256")).split()[0]
    check(b, "family_file_is_gr8k", lambda: J["family_sha256"] == rec == hashlib.sha256(open(o["family"], "rb").read()).hexdigest())
    check(b, "plrun_unchanged", lambda: text(f"{O}/plrun_listing_before.txt") == text(f"{O}/plrun_listing_after.txt"))
    check(b, "run_unchanged", lambda: text(f"{O}/run_listing_before.txt") == text(f"{O}/run_listing_after.txt"))
    g["G8l-b"] = {"checks": b, "ok": ok(b)}

    rep = {k: J.get(k) for k in ("n_sites", "n_seeing", "n_contradiction", "blind_nontrivial", "rank", "inconsistent", "s",
                                 "outcome", "table_sha256", "passes")}
    rep["contradictions"] = J.get("contradictions", [])[:20]
    rep["seeing_sites"] = J.get("seeing_sites", [])[:20]
    verdict = "PASS" if all(x["ok"] for x in g.values()) else "FAIL"
    json.dump({"programme": "gpu_rewrite GR-8l gate judge", "dir": O, "gates": g, "L13_outcome": rep, "verdict": verdict},
              open(o["out"], "w"), indent=1)
    for k in g:
        print(f"{k}: {'PASS' if g[k]['ok'] else 'FAIL'}" + ("" if g[k]["ok"] else "  " + ", ".join(
            n for n, v in g[k]["checks"].items() if not n.endswith("_text") and not v)))
    print(f"L = 13: {rep['n_sites']:,} sites; seeing {rep['n_seeing']}; contradictions {rep['n_contradiction']}; "
          f"blind non-trivial {rep['blind_nontrivial']}; outcome {rep['outcome']}; s {rep['s']}")
    print(f"VERDICT: {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "judge":
        raise SystemExit(__doc__)
    sys.exit(judge(sys.argv[2:]))
