#!/usr/bin/env python
"""Re-derive the equations of a local-system certificate (scripts/fishnet_local_system.py --certificate) with the
REFERENCE generator `unpinch` (PROBE-ONLY), and re-verify the certificate on them.

The local system builds its fibres with the fast generators (the embedding split, the class walk). This script
regrows the same layers, and for every equation that appears in a certificate it recomputes the fibre by `unpinch`
(exhaustive inverse surgery on the built image) and compares members and weights, the image's kind and, for a
planar image, the published graph of its right-hand side. It then re-sums the certificate on
the `unpinch` equations, sum_i y_i row_i == e_target, and reports the value. It also writes, for each certificate,
the members' graphs, so the derivation can be read graph by graph.

    BOOTSTRAP_RULES_ENGINE=nauty python scripts/fishnet_certificate_check.py --seeds=<json> --report=<local system json>
        --layers=1 --out=<json>
"""
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from fishnet_local_system import FGraph, Published12, digest, fibre  # noqa: E402
from bootstrap_rules.highlights import highlight_orbits  # noqa: E402
from bootstrap_rules.pinch import pinch_double_triangle  # noqa: E402
from bootstrap_rules.unpinch import unpinch  # noqa: E402
from fishnet_paper_files import combination_sha256  # noqa: E402


def key_of(members):
    return frozenset((d, str(w)) for d, w in members.items())


def main(argv):
    o = dict(x[2:].split("=", 1) for x in argv if x.startswith("--") and "=" in x)
    seeds = {k: FGraph(max(max(a) for a, _ in v), {tuple(a): m for a, m in v})
             for k, v in json.load(open(o["seeds"])).items()}
    rep = json.load(open(o["report"]))
    certs = rep["certificates"]
    want = {}                                   # equation key -> [(target, index in its combination)]
    for name, c in certs.items():
        for j, e in enumerate(c["combination"]):
            want.setdefault(key_of(e["members"]), []).append((name, j))
    pub = Published12()
    graphs = {digest(fg): fg for fg in seeds.values()}
    frontier, expanded, seen = list(graphs), set(), set()
    found = {}                                  # equation key -> unpinch members {digest: weight}, rhs
    t0 = time.time()
    for layer in range(int(o.get("layers", 1)) + 1):
        nxt = set()
        for d in frontier:
            fg = graphs[d]
            _, orbs = highlight_orbits(fg, "double_triangle")
            for orb in orbs:
                img = pinch_double_triangle(fg, orb.rep)
                if img.cert in seen:
                    continue
                seen.add(img.cert)
                terms, _ = fibre(fg, orb, img)
                for m, (_, cfg) in terms.items():
                    graphs.setdefault(m, cfg)
                    nxt.add(m)
                k = key_of({m: w for m, (w, _) in terms.items()})
                if k in want and k not in found:
                    ref = {}
                    for cand, _, _, c in unpinch(img.fg, img.apex, img.wings):
                        dd = digest(cand)
                        ref[dd] = ref.get(dd, Fraction(0)) + c
                    # the image, classified as fishnet_local_system.equations_of does: its kind, and for a planar
                    # image the published graph that is its right-hand side
                    rhs_d = None
                    if img.double_pole or not img.connected:
                        kind, rhs = "zero-image", Fraction(0)
                    elif not img.planar:
                        kind, rhs = "non-planar", Fraction(0)
                    else:
                        kind = "planar"
                        rhs_d, rhs = pub.coeff(img.fg)
                    found[k] = (ref, rhs, kind, rhs_d)
                    print(f"  equation {len(found)}/{len(want)}: unpinch {'==' if key_of(ref) == k else '!='} "
                          f"fast generator, {time.time() - t0:.0f} s", flush=True)
            expanded.add(d)
        frontier = sorted(nxt - expanded)
    out = {}
    for name, c in certs.items():
        target = next(d for d, n in rep["seeds"].items() if n == name)
        acc, val, same, missing = {}, Fraction(0), 0, 0
        for e in c["combination"]:
            k = key_of(e["members"])
            if k not in found:
                missing += 1
                continue
            ref, rhs, kind, rhs_d = found[k]
            same += (key_of(ref) == k and str(rhs) == e["rhs"] and kind == e["kind"]
                     and (kind != "planar" or rhs_d == e.get("rhs_digest")))
            y = Fraction(e["y"])
            for m, w in ref.items():
                acc[m] = acc.get(m, 0) + y * w
            val += y * rhs
        acc = {m: x for m, x in acc.items() if x}
        members = sorted({m for e in c["combination"] for m in e["members"]})
        out[name] = {"combination_sha256": combination_sha256(c["combination"]),
                     "equations": len(c["combination"]), "found": len(c["combination"]) - missing,
                     "identical_under_unpinch": same, "certificate_sum_is_unit_vector": acc == {target: 1},
                     "value": str(val) if acc == {target: 1} else None,
                     "member_graphs": {m: sorted([list(k), v] for k, v in graphs[m].adj.items()) for m in members}}
        print(name, {k: v for k, v in out[name].items() if k != "member_graphs"}, flush=True)
    json.dump(out, open(o["out"], "w"), indent=1)
    bad = [n for n, r in out.items() if not certified(r)]
    if bad:
        print(f"FAIL: the certificate of {', '.join(bad)} is not re-derived in full by unpinch", flush=True)
    return 1 if bad else 0


def certified(r):
    """Every equation of the certificate found and identical under `unpinch`, and the re-summed combination the unit
    vector of its target."""
    return (r["found"] == r["identical_under_unpinch"] == r["equations"] > 0
            and r["certificate_sum_is_unit_vector"] and r["value"] is not None)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
