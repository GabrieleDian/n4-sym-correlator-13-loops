"""gpu_rewrite GR-9, after the gate (POST HOC, not part of the pre-registered verdict): the L = 13 certification's
violations against GR-8j's DT-less equations.

    python gr9_dtless.py --l13=<pltri L13.json> --gr8j=<evidence/gr8j/L13.json> --out=<json>

The stopped run (before the triangle closure) holds no DT-less graph: they are cusp-invisible, and GR-8j found 3 of them
nonzero, determined by 11 triangle equations at their images. Taken as zero, they should leave exactly those 11 sites
violated, with pltri's known / rhs / A equal to GR-8j's known_lhs_sum / rhs_sum / known_lhs_sum - rhs_sum (two
independent computations: GR-8j in production's Python over the adapted run, pltri natively over the export). With GR-8j's
determined values inserted, A + sum coef * c must vanish at every one of them, and at a site pltri finds balanced the
values must leave it balanced. Reported: the match, and every violation outside GR-8j's sites; the output records the
sha256 of both inputs, which gr11_check.py tri requires.
"""
import hashlib
import json
import sys
from fractions import Fraction


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main(argv):
    o = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    p = json.load(open(o["l13"]))
    g = json.load(open(o["gr8j"]))
    det = {d: Fraction(v) for d, v in g["system"]["determined_dtless"].items()}
    eqs = {e["image"]: e for e in g["equations"]}
    viol = {x[0]: x for x in p["violation_list"]}
    rows, ok = [], True
    for img, e in sorted(eqs.items()):
        kn, rh = Fraction(e["known_lhs_sum"]), Fraction(e["rhs_sum"])
        fill = sum(Fraction(c) * det[d] for d, c in e["unknown_terms"].items())
        v = viol.get(img)
        r = {"image": img, "gr8j_known": str(kn), "gr8j_rhs": str(rh), "gr8j_A": str(kn - rh), "dtless_fill": str(fill),
             "gr8j_known_terms": e["known_lhs_terms"], "gr8j_rhs_terms": e["rhs_terms"]}
        if v is None:
            r["pltri"] = "holds or absent"
            r["match"] = kn - rh == 0
            r["closed_by_dtless"] = kn - rh + fill == 0          # (the DT-less values must not break a balanced site)
            ok = ok and r["closed_by_dtless"]
        else:
            A, k, x0, rr, nL, nF, nLm1 = Fraction(v[1]), Fraction(v[2]), Fraction(v[3]), Fraction(v[4]), v[5], v[6], v[7]
            r.update(pltri_A=str(A), pltri_known=str(k), pltri_X0=str(x0), pltri_rhs=str(rr), pltri_nL=nL, pltri_nF=nF, pltri_nLm1=nLm1)
            r["match"] = (A == kn - rh and k == kn and rr == rh and x0 == 0 and nL == e["known_lhs_terms"] and nLm1 == e["rhs_terms"])
            r["closed_by_dtless"] = A + fill == 0
            ok = ok and r["closed_by_dtless"]
        ok = ok and r["match"]
        rows.append(r)
    outside = sorted(set(viol) - set(eqs))
    res = {"programme": "gpu_rewrite GR-9 post hoc: L = 13 violations vs GR-8j's DT-less equations",
           "inputs": {"l13_sha256": sha256_file(o["l13"]), "gr8j_sha256": sha256_file(o["gr8j"])},
           "pltri_violations": p["violations"], "pltri_violation_list_len": len(p["violation_list"]), "gr8j_equations": len(eqs),
           "gr8j_determined": {d: str(v) for d, v in det.items()}, "violations_at_gr8j_sites": len(set(viol) & set(eqs)),
           "violations_outside": len(outside), "outside_list": [viol[d] for d in outside[:200]],
           "all_match_and_close": ok and not outside and p["violations"] == len(viol), "sites": rows}
    json.dump(res, open(o["out"], "w"), indent=1)
    print(f"pltri violations {p['violations']}; GR-8j equations {len(eqs)}; violations at GR-8j's sites "
          f"{res['violations_at_gr8j_sites']}, outside {len(outside)}")
    for r in rows:
        print(f"  {r['image']}: GR-8j A {r['gr8j_A']}, pltri A {r.get('pltri_A', '-')}, fill {r['dtless_fill']}, match {r['match']}, "
              f"closed {r.get('closed_by_dtless', '-')}")
    print(f"ALL MATCH AND CLOSE: {res['all_match_and_close']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
