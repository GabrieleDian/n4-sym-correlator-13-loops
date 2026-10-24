#!/usr/bin/env python
"""The two fishnet files of the paper, from the outputs of the fishnet scripts (docs/REPRODUCE.md, step 6).

    python scripts/fishnet_paper_files.py seeds --fishnets=fishnets13.json --local=local_G.json --out=seeds_GAB.json
        the graphs G, A and B: G, the fishnet of `--local` (`fishnet_threading.py local --digest=60e77fd9`), as built
        in `--fishnets`; A and B, the members of G's smallest cusp equation other than G with a nonzero value in the
        13-loop file, in the order of their digests. -> reference/fishnets/seeds_GAB.json
    python scripts/fishnet_paper_files.py ancillary --report=local_system_GAB.json --check=certificate_check.json
            --published=published_values_check.json --out=fishnet_certificate.json
        the ancillary file of appendix B: the fifteen equations of G's certificate (`fishnet_local_system.py
        --certificate=1`), the member graphs as re-derived by `fishnet_certificate_check.py`, and the three published
        right-hand sides (`fishnet_published_check.py`). It refuses unless the second generator re-derived every
        equation of this very combination (by its sha256) and re-summed the combination to c(G) = 3, and every planar right-hand side is the published
        coefficient of the row that is that image's graph (a non-planar one is 0). The graphs are named G, A, B, Z (the other member of the first
        equation) and X1, X2, ... in order of first appearance (within an equation, by digest). The combination is re-summed exactly: it must give
        c(G) = 3. -> paper/anc/fishnet_certificate.json
"""
import hashlib
import json
import sys
from fractions import Fraction


def combination_sha256(combination):
    """The identity of a certificate's combination (its equations, members, weights, multipliers and right-hand
    sides), which fishnet_certificate_check.py records and the ancillary writer requires."""
    return hashlib.sha256(json.dumps(combination, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def rhs_digest(dial, numerator):
    """The digest of a published loop-12 row's f-graph (its Dial and numerator, the authors' labelling), as the
    packed files hold it."""
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.graph import fgraph_from_row
    from bootstrap_rules.symmetry import graph_key
    return cert_digest(graph_key(fgraph_from_row(dial, numerator))[0]).hex()


def opts(argv):
    return dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv if a.startswith("--"))


def cmd_seeds(o):
    loc = json.load(open(o["local"]))
    fish = json.load(open(o["fishnets"]))
    fish = fish.get("fgraphs", fish)
    eq = min(loc["equations"], key=lambda e: len(e["members"]))
    me = [m["digest"] for m in eq["members"] if m["self"]]
    if len(me) != 1:
        raise SystemExit("refusal: G is not a member of its smallest equation")
    other = sorted((m for m in eq["members"] if not m["self"] and Fraction(m["value"]) != 0),
                   key=lambda m: m["digest"])
    if len(other) != 2:
        raise SystemExit(f"refusal: G's smallest equation has {len(other)} nonzero co-members, not 2")
    out = {"G": fish[me[0]]["adj"], "A": other[0]["adj"], "B": other[1]["adj"]}
    json.dump(out, open(o["out"], "w"))
    print(f"G {me[0][:8]}, A {other[0]['digest'][:8]} ({other[0]['value']}), "
          f"B {other[1]['digest'][:8]} ({other[1]['value']}) -> {o['out']}")
    return 0


def cmd_ancillary(o):
    report = json.load(open(o["report"]))
    cert = report["certificates"]["G"]
    chk = json.load(open(o["check"]))["G"]
    mg = chk["member_graphs"]
    pub = json.load(open(o["published"]))
    eqs0 = cert["combination"]
    # the second generator must have re-derived every equation and re-summed the combination to c(G) = 3
    n = len(eqs0)
    if chk.get("combination_sha256") != combination_sha256(eqs0):
        raise SystemExit("refusal: the independent check was made for another combination than the report's")
    if not (chk["equations"] == chk["found"] == chk["identical_under_unpinch"] == n > 0
            and chk["certificate_sum_is_unit_vector"] and chk["value"] is not None and Fraction(chk["value"]) == 3):
        raise SystemExit(f"refusal: the independent check did not reproduce the certificate "
                         f"({ {k: v for k, v in chk.items() if k != 'member_graphs'} })")
    names, order = {}, []

    def name(d, nm):
        if d not in names:
            names[d] = nm
            order.append(nm)

    seeds = {nm: d for d, nm in report["seeds"].items()}
    if sorted(seeds) != ["A", "B", "G"]:
        raise SystemExit("refusal: the report does not name the seeds G, A, B")
    for nm in ("G", "A", "B"):
        name(seeds[nm], nm)
    for m in eqs0[0]["members"]:
        if m not in names:
            name(m, "Z")
    k = 0
    for eq in eqs0:
        for m in sorted(eq["members"]):
            if m not in names:
                k += 1
                name(m, f"X{k}")
    # each graph is the one its digest names: recomputed from its edges (the generator's digest, engine nauty)
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
    from fishnet_local_system import FGraph, digest
    for d, edges in mg.items():
        if digest(FGraph(max(max(e) for e, _ in edges), {tuple(e): m for e, m in edges})) != d:
            raise SystemExit(f"refusal: the member graph given for {d} is not the graph of that digest")
    graphs = {}
    for d, edges in mg.items():
        den = [e for e, m in edges if m > 0 for _ in range(m)]
        num = [e for e, m in edges if m < 0 for _ in range(-m)]
        deg = {}
        for a, b in den:
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        for a, b in num:
            deg[a] = deg.get(a, 0) - 1
            deg[b] = deg.get(b, 0) - 1
        if set(deg.values()) != {4} or len(deg) != 17:
            raise SystemExit(f"refusal: {d} is not a 17-point f-graph of conformal weight 4")
        graphs[names[d]] = dict(digest=d, vertices=17, denominator_edges=den, numerator_edges=num)
    if sorted(graphs) != sorted(order):
        raise SystemExit("refusal: the re-derived member graphs are not the certificate's members")
    eqs, tot, rhs = [], {}, Fraction(0)
    for i, eq in enumerate(eqs0, 1):
        for m, w in eq["members"].items():
            tot[names[m]] = tot.get(names[m], 0) + Fraction(eq["y"]) * Fraction(w)
        rhs += Fraction(eq["y"]) * Fraction(eq["rhs"])
        e = dict(equation=i, multiplier=eq["y"], members={names[m]: w for m, w in eq["members"].items()},
                 image=eq["kind"], rhs=eq["rhs"])
        if eq["kind"] == "planar":
            p = pub[eq["rhs_digest"]]
            if rhs_digest(p["dial"], p["numerator"]) != eq["rhs_digest"]:
                raise SystemExit(f"refusal: equation {i}'s published image (Dial {p['dial']}, numerator "
                                 f"{p['numerator']!r}) is not the graph {eq['rhs_digest']}")
            if p["published"] is None or Fraction(p["published"]) != Fraction(eq["rhs"]):
                raise SystemExit(f"refusal: equation {i}'s right-hand side {eq['rhs']} is not the published "
                                 f"coefficient {p['published']} of {eq['rhs_digest']}")
            e["image_published"] = dict(Dial=p["dial"], Numerator=p["numerator"], coefficient=p["published"])
        elif Fraction(eq["rhs"]) != 0:
            raise SystemExit(f"refusal: equation {i} has a {eq['kind']} image and right-hand side {eq['rhs']}, not 0")
        eqs.append(e)
    if {k: v for k, v in tot.items() if v} != {"G": Fraction(1)} or rhs != 3:
        raise SystemExit(f"refusal: the combination gives {tot} = {rhs}, not c(G) = 3")
    out = dict(description="The fifteen 13 -> 12 cusp equations whose combination with the multipliers gives c(G) = 3 "
               "(appendix B). Vertices are 1..17; every f-graph has conformal weight 4 at every vertex (denominator "
               "minus numerator degree). Each equation: sum over its members of weight * c = rhs; all weights are 1. A "
               "non-planar image has rhs 0; a planar image's rhs is its published 12-loop coefficient "
               "(arXiv:2503.15593), given with its Dial and Numerator in the authors' labelling. digest: the canonical "
               "digest used by the code that generated the equations.",
               graphs={k: graphs[k] for k in order}, equations=eqs,
               check=dict(sum_of_multiplier_times_lhs={"G": "1"}, sum_of_multiplier_times_rhs="3"))
    json.dump(out, open(o["out"], "w"), indent=1)
    print(f"{len(eqs)} equations, {len(graphs)} graphs: c(G) = {rhs} -> {o['out']}")
    return 0


def main(argv):
    return {"seeds": cmd_seeds, "ancillary": cmd_ancillary}[argv[0]](opts(argv[1:]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
