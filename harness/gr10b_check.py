"""gpu_rewrite GR-10b (GR10B_PREREG.md + Amendment 1): the gate's judge.

    python gr10b_check.py judge --dir=<the job's output dir> --gr10=<evidence/gr10 dir> --out=<verdict json>

G10b-a: the controls reproduce GR-10's (20 / 20 determined and correct at L = 9 and 10 in (A) and (B), the same values
per seed). G10b-b: (a) reproduces GR-10's L = 13 invariants per round (records; graphs registered / valued / unknown /
dropped) and per mode (rows, parameter equations + identities, rank, values, no contradiction). G10b-c / G10b-d are
reported: the second relation's support, and the large-family seeds' outcome against the prediction (consistent with
s_S = -7/4, s_L = -1/2). PASS iff G10b-a, G10b-b pass and both L = 13 runs ran to a stop.
"""
import gzip
import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gr10_check import control_consistent  # noqa: E402

S_S, S_L = Fraction(-7, 4), Fraction(-1, 2)


def check(c, name, fn):
    try:
        c[name] = bool(fn())
    except Exception as err:  # noqa: BLE001
        c[name] = False
        c[name + "_text"] = f"{type(err).__name__}: {err}"


def ok(c):
    return bool(c) and all(v for k, v in c.items() if not k.endswith("_text"))


def invariants(r):
    out = {"records": r["records"], "registered": r["registered"]}
    for m in ("solve", "solve_B"):
        s = r[m]
        out[m] = {"rows": s["rows"], "sum": s["param_equations"] + s["identities"], "rank": s["param_rank"],
                  "s_S": s["s_S"], "s_L": s["s_L"], "contradictions": s["contradictions"]}
    return out


def consistent(res):
    """does (S_S, S_L) satisfy a run's parameter result?"""
    for name, val in (("s_S", S_S), ("s_L", S_L)):
        x = res[name]
        if x.get("determined") and Fraction(x["value"]) != val:
            return False
        if "relation" in x:
            # "<name> + k * <other> = c"
            lhs, c = x["relation"].split(" = ")
            k = Fraction(lhs.split(" + ")[1].split(" * ")[0])
            other = S_L if name == "s_S" else S_S
            if val + k * other != Fraction(c):
                return False
    return not res.get("contradictions")


def judge(argv):
    o = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    O, G = o["dir"], o["gr10"]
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
            g = json.load(open(f"{G}/c{L}.json"))
            if not (control_consistent(j) and control_consistent(g)):
                return False
            same = all(x["seed"] == y["seed"] and x["s_S"] == y["s_S"] and x["s_S_B"] == y["s_S_B"]
                       for x, y in zip(j["items"], g["items"]))
            return (j["seeds"] == 20 and j["determined"] == 20 and j["correct"] == 20 and j["wrong"] == 0
                    and j["contradictions"] == 0 and j["determined_B"] == 20 and j["wrong_B"] == 0 and same)
        check(a, f"L{L}", ctl)
    v["gates"]["G10b-a"] = {"pass": ok(a), "checks": a}
    b = {}
    A = json.load(open(f"{O}/l13a.json")) if ran("l13a") else None
    g10 = json.loads(gzip.open(f"{G}/l13.json.gz", "rt").read())

    def repro():
        ia = [invariants(r) for r in A["rounds"]]
        ig = [invariants(r) for r in g10["rounds"]]
        v["report"]["invariants_diff"] = [(i, x, y) for i, (x, y) in enumerate(zip(ia, ig)) if x != y][:4]
        return len(ia) == len(ig) and ia == ig and A["result"]["s_S"] == g10["result"]["s_S"] \
            and A["result"]["s_L"] == g10["result"]["s_L"]
    check(b, "l13a_reproduces_gr10", repro)
    v["gates"]["G10b-b"] = {"pass": ok(b), "checks": b}
    c = {}
    check(c, "l13a_ran", lambda: A is not None and A.get("stop") is not None)
    check(c, "l13b_ran", lambda: ran("l13b") and json.load(open(f"{O}/l13b.json")).get("stop") is not None)
    check(c, "run_unchanged", lambda: open(f"{O}/plrun_listing_before.txt").read() == open(f"{O}/plrun_listing_after.txt").read())
    v["gates"]["runs"] = {"pass": ok(c), "checks": c}
    if A is not None:
        last = A["rounds"][-1]
        rep = {}
        for m in ("A", "B"):
            d = last["directions"][m]
            cl = d.get("closures", [])
            rep[m] = {"round": last["round"], "counts": d["counts"], "dominant": d.get("dominant"),
                      "minor_equations": d["minor_equations"], "minor_from_oracle": d.get("minor_from_oracle"),
                      "minor_originating_records": d.get("minor_originating_records"),
                      "closures": len(cl), "closure_sizes": sorted(x["closure_records"] for x in cl)[:5] + ["..."] +
                      sorted(x["closure_records"] for x in cl)[-5:] if cl else [],
                      "truncated": sum(1 for x in cl if x.get("truncated")),
                      "external_input_records": sorted(x["external_input_records"] for x in cl)[:3] if cl else [],
                      "closure_intersection_records": len(d.get("closure_intersection", [])),
                      "external_intersection": d.get("external_intersection", [])[:20],
                      "closure_union_records": d.get("closure_union_records")}
        v["report"]["G10b-c"] = rep
    try:
        B = json.load(open(f"{O}/l13b.json"))
        v["report"]["G10b-d"] = {"outcome": B.get("outcome"), "stop": B.get("stop"), "seeds": len(B.get("seeds", [])),
                                 "s_S": B["result"]["s_S"], "s_L": B["result"]["s_L"],
                                 "B_s_S": B["result_B"]["s_S"], "B_s_L": B["result_B"]["s_L"],
                                 "contradictions": B["result"]["contradictions"],
                                 "prediction": "consistent with s_S = -7/4, s_L = -1/2",
                                 "prediction_met_A": consistent(B["result"]), "prediction_met_B": consistent(B["result_B"]),
                                 "rounds": [{"round": r["round"], "records": r["records"], "A": {k: r["solve"][k] for k in ("param_equations", "param_rank", "s_S", "s_L", "contradictions")},
                                             "B": {k: r["solve_B"][k] for k in ("param_equations", "param_rank", "s_S", "s_L", "contradictions")}}
                                            for r in B["rounds"]]}
    except Exception as err:  # noqa: BLE001
        v["report"]["G10b-d"] = {"error": str(err)}
    v["verdict"] = "PASS" if all(x["pass"] for x in v["gates"].values()) else "FAIL"
    json.dump(v, open(o["out"], "w"), indent=1, default=str)
    for gname, x in v["gates"].items():
        print(f"{gname}: {'PASS' if x['pass'] else 'FAIL'}  " + ", ".join(f"{k}={'ok' if y else 'NO'}" for k, y in x["checks"].items()
                                                                         if not k.endswith("_text")))
        for k, y in x["checks"].items():
            if k.endswith("_text"):
                print(f"    {k}: {y}")
    print(json.dumps(v["report"], indent=1, default=str)[:6000])
    print(f"VERDICT: {v['verdict']}")
    return 0 if v["verdict"] == "PASS" else 1


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "judge":
        raise SystemExit(__doc__)
    sys.exit(judge(sys.argv[2:]))
