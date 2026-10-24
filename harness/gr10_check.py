"""gpu_rewrite GR-10 (GR10_PREREG.md + Amendment 1): the gate's judge.

    python gr10_check.py judge --dir=<the job's output dir> --family-sha=<GR-9's family.bin sha256> --out=<verdict json>

G10-a (L = 9, 10): no contradiction, no wrong value, >= 1 seed determined, on (A); (B) reported. G10-a' (L = 9): the
first determined seed's outcome changes under the mutant (O2, or a determined value other than the published one).
G10-b: the L = 13 bindings (l13.json's bind_pass, family.bin = GR-9's). G10-c: the L = 13 run reached one of its stops,
and the run's listing is unchanged; its outcome is reported, not judged. PASS iff G10-a, G10-a', G10-b pass and G10-c ran.
"""
import json
from fractions import Fraction
import sys


def check(c, name, fn):
    try:
        c[name] = bool(fn())
    except Exception as err:  # noqa: BLE001
        c[name] = False
        c[name + "_text"] = f"{type(err).__name__}: {err}"


def ok(c):
    return bool(c) and all(v for k, v in c.items() if not k.endswith("_text"))


def control_consistent(j, n=20):
    """A control report whose summary is its items': n items with n distinct seeds, and every counter recounted from
    them (a truncated, emptied or duplicated item list cannot pass on its summary alone)."""
    it = j.get("items") or []
    # every correctness flag recomputed from the returned value and the item's truth
    for x in it:
        for mode, flag in (("s_S", "correct"), ("s_S_B", "correct_B")):
            r = x[mode]
            if bool(x[flag]) != bool(r["determined"] and Fraction(r["value"]) == Fraction(x["truth"])):
                return False
    det = sum(bool(x["s_S"]["determined"]) for x in it)
    cor = sum(bool(x["correct"]) for x in it)
    det_b = sum(bool(x["s_S_B"]["determined"]) for x in it)
    cor_b = sum(bool(x["correct_B"]) for x in it)
    con = sum(len(x["contradictions"]) for x in it)
    return (len(it) == n == j["seeds"] and len({x["seed"] for x in it}) == n
            and (j["determined"], j["correct"], j["wrong"], j["determined_B"], j["wrong_B"], j["contradictions"])
            == (det, cor, det - cor, det_b, det_b - cor_b, con))


def mutation_caught(O, report=None):
    """G10-a': the nine-loop control's first determined seed, rerun with its target mutated (c9m.json), is caught: by a
    contradiction its run recorded (O2 with the contradiction results), or by a determined value that differs from the
    truth as a rational -- not by a label, nor by another spelling of the same value."""
    c = json.load(open(f"{O}/c9.json"))
    mm = json.load(open(f"{O}/c9m.json"))
    first = next(x for x in c["items"] if x["s_S"]["determined"])
    tgt = next(x for x in mm["items"] if x["seed"] == first["seed"])
    if report is not None:
        report["mutant9"] = {"seed": first["seed"], "target": mm["mutate"], "truth": first["truth"],
                             "before": first["s_S"], "after": tgt["s_S"], "after_outcome": tgt["outcome"]}
    contradicted = tgt["outcome"] == "O2" and bool(tgt.get("contradictions"))
    moved = bool(tgt["s_S"]["determined"]) and Fraction(tgt["s_S"]["value"]) != Fraction(first["truth"])
    return mm["mutate"] == first["mutant_target"] and (contradicted or moved)


def judge(argv):
    o = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    O = o["dir"]
    st = {}
    for ln in open(f"{O}/steps.jsonl"):
        x = json.loads(ln)
        st[x["step"]] = x
    ran = lambda *ks: all(k in st and st[k]["exit"] == 0 for k in ks)  # noqa: E731
    v = {"gates": {}, "report": {}}
    a = {}
    for L in (9, 10):
        def ctl(L=L):
            if not ran(f"control{L}"):
                return False
            j = json.load(open(f"{O}/c{L}.json"))
            v["report"][f"control{L}"] = {k: j[k] for k in ("seeds", "determined", "correct", "wrong", "contradictions",
                                                             "determined_B", "wrong_B", "wall_s")}
            return (control_consistent(j) and j["contradictions"] == 0 and j["wrong"] == 0 and j["determined"] >= 1
                    and j["seeds"] == 20)
        check(a, f"L{L}", ctl)
    v["gates"]["G10-a"] = {"pass": ok(a), "checks": a}
    m = {}

    def mut():
        return ran("mutant9") and mutation_caught(O, v["report"])
    check(m, "caught", mut)
    v["gates"]["G10-a'"] = {"pass": ok(m), "checks": m}
    b, c = {}, {}

    def l13():
        return json.load(open(f"{O}/l13.json"))
    check(b, "bind_pass", lambda: l13()["bind_pass"])
    check(b, "family_bin_is_gr9s", lambda: l13()["bind"]["family_bin_sha256"] == o["family-sha"])
    v["gates"]["G10-b"] = {"pass": ok(b), "checks": b}
    check(c, "ran", lambda: ran("l13") and l13().get("stop") is not None)
    check(c, "run_unchanged", lambda: open(f"{O}/plrun_listing_before.txt").read() == open(f"{O}/plrun_listing_after.txt").read())
    v["gates"]["G10-c"] = {"pass": ok(c), "checks": c, "note": "the outcome is reported, not judged"}
    try:
        j = l13()
        v["report"]["L13"] = {"outcome": j.get("outcome"), "stop": j.get("stop"), "s_S": j.get("result", {}).get("s_S"),
                              "s_L": j.get("result", {}).get("s_L"), "B": j.get("result_B", {}).get("s_S"),
                              "B_s_L": j.get("result_B", {}).get("s_L"), "determined_round": j.get("determined_round"),
                              "rounds": [{k: r[k] for k in ("round", "records", "total_graphs", "wall_s")} | {"A": r["solve"], "B": r["solve_B"]}
                                         for r in j.get("rounds", [])],
                              "contradictions": j.get("result", {}).get("contradictions"), "wall_s": j.get("wall_s")}
    except Exception as err:  # noqa: BLE001
        v["report"]["L13"] = {"error": str(err)}
    v["verdict"] = "PASS" if all(v["gates"][g]["pass"] for g in v["gates"]) else "FAIL"
    json.dump(v, open(o["out"], "w"), indent=1)
    for g, x in v["gates"].items():
        print(f"{g}: {'PASS' if x['pass'] else 'FAIL'}  " + ", ".join(f"{k}={'ok' if y else 'NO'}" for k, y in x["checks"].items()
                                                                     if not k.endswith("_text")))
        for k, y in x["checks"].items():
            if k.endswith("_text"):
                print(f"    {k}: {y}")
    print(json.dumps(v["report"], indent=1, default=str)[:4000])
    print(f"VERDICT: {v['verdict']}")
    return 0 if v["verdict"] == "PASS" else 1


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "judge":
        raise SystemExit(__doc__)
    sys.exit(judge(sys.argv[2:]))
