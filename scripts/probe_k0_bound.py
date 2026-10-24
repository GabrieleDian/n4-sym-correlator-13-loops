#!/usr/bin/env python
"""T1 gate: the split-candidate fibre bound and the k = 0 singleton law.

`scientific_log/algorithm_revision_and_ideas/` — increment D-17.

THE THEOREM UNDER TEST (T1, proof in notes.md D-17).  For a cusp
(u; w1, w2) on an image g, define the HOST

    H = g - (w1,w2)-chord   if net_g(w1,w2) = 1      (chord case)
    H = g                   if net_g(w1,w2) <= 0     (dataset case)

If H is planar and 3-connected, then with (ubig, lbig) the two bigfaces
at u cut by the wings in H's unique embedding, and

    k = |ubig| - 4,   N = |ubig| + |lbig| - 8,

the unpinch fibre of the cusp is EXACTLY the set of DT-highlighted
isomorphism classes of the C(N, k) embedding-split candidates.  In
particular

  (i)   |fibre| <= C(N, k);
  (ii)  N = |all_num|  (the weight identity);
  (iii) k = 0 or k = N  =>  the fibre is a SINGLETON, and the member is
        the closed-form split candidate (all numerator freedom on one
        side) — computable from the image alone, NO fibre open.

Tested against `unpinch` — the reference DEFINITION of the fibre (it
enumerates all signed splits and filters) — over EVERY cusp orbit of
EVERY dataset image at loop L-1, zero-coefficient images included.

Non-planar H would imply an empty fibre (H is a minor of every planar
pre-image); H not 3-connected is outside the theorem and recorded.

Read-only on shipped data; login node; one core.
"""
import json
import sys
import time
from collections import Counter
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__import__("os").environ.get("N4_WORK", ROOT / "work"))      # (docs/REPRODUCE.md, appendix D)


# the populations of eligible cusps (scripts/probe_split_equals_unpinch.py): the paper's, at seven-loop images, and the
# test's, at six-loop ones
EXPECTED = {7: 1108, 8: 14460}


def host_bigfaces(g, apex, w, faces_g):
    """(tag, ubig, lbig, host) per T1's host selection, or (reason, None...)."""
    from bootstrap_rules.embedding_cusp import (_bigfaces,
                                                image_is_3_connected,
                                                trace_faces)
    from bootstrap_rules.sideways_embed import chord_reduced, solid_rotation

    net = g.adj.get(w, 0)
    if net <= 0:
        if not image_is_3_connected(g):
            return ("g_not_3conn", None, None, None)
        ub, lb = _bigfaces(g, apex, w, faces=faces_g)
        return ("g", ub, lb, g)
    if net == 1:
        h0 = chord_reduced(g, w)
        rot = solid_rotation(h0)
        if rot is None:
            return ("h0_nonplanar", None, None, None)
        h0.rot = rot
        if not image_is_3_connected(h0):
            return ("h0_not_3conn", None, None, None)
        fh = trace_faces(h0.n, [e for e, m in h0.adj.items() if m > 0],
                         h0.rot)
        ub, lb = _bigfaces(h0, apex, w, faces=fh)
        return ("h0", ub, lb, h0)
    return ("chord_net_%d" % net, None, None, None)


def closed_form_candidate(host, chord_net, apex, w, ub, lb, side):
    """The k=0 (side='u') / k=N (side='l') split candidate, closed form.

    Apex keeps `keep` (= ub or lb), the co-vertex takes the other side and
    every numerator point.  Mirrors `_split_candidates` with S = {} resp.
    S = all; the chord numerator adjustment is applied iff the host is g
    itself (chord_net <= 0)."""
    from bootstrap_rules.graph import FGraph, check_weights

    keep, other = (ub, lb) if side == "u" else (lb, ub)
    v, new = apex, host.n + 1
    solid = [e for e, m in host.adj.items() if m > 0]
    vnbrs = {j for (i, j) in solid if i == v} | \
            {i for (i, j) in solid if j == v}
    all_num = [i for i in ub if i != v and i not in vnbrs] + \
              [i for i in lb if i != v and i not in vnbrs]
    for (i, j), m in host.adj.items():
        if m < 0 and v in (i, j):
            all_num.extend([j if i == v else i] * (-m))

    den = {}
    for e, m in host.adj.items():
        if m > 0 and v not in e:
            den[frozenset(e)] = den.get(frozenset(e), 0) + m
    for i in keep - {v}:
        den[frozenset({v, i})] = den.get(frozenset({v, i}), 0) + 1
    for i in other - {v}:
        den[frozenset({new, i})] = den.get(frozenset({new, i}), 0) + 1
    den[frozenset({v, new})] = den.get(frozenset({v, new}), 0) + 1

    num = {}
    for e, m in host.adj.items():
        if m < 0 and v not in e:
            num[frozenset(e)] = num.get(frozenset(e), 0) + (-m)
    if chord_net <= 0:  # host is g: the pinch chord steps down by 1
        num[frozenset(w)] = num.get(frozenset(w), 0) + 1
    for i in all_num:  # k = 0: every numerator point goes to `new`
        num[frozenset({new, i})] = num.get(frozenset({new, i}), 0) + 1

    adj = {}
    for pair in set(den) | set(num):
        m = den.get(pair, 0) - num.get(pair, 0)
        if m != 0:
            a, b = sorted(pair)
            adj[(a, b)] = m
    cand = FGraph(new, adj)
    check_weights(cand)
    return cand


def main(L):
    from bootstrap_rules.datasets import load_loop
    from bootstrap_rules.embedding_cusp import image_faces
    from bootstrap_rules.highlights import highlight_orbits
    from bootstrap_rules.symmetry import graph_key
    from bootstrap_rules.unpinch import unpinch

    t0 = time.time()
    d = load_loop(L - 1, keep_rotation=True)
    res = Counter()
    size_by_k = Counter()
    bad = []
    for gi, g in enumerate(d.fgraphs):
        sector = "nz" if d.coeffs[gi] != 0 else "z"
        faces_g = image_faces(g)
        _, orbits = highlight_orbits(g, "cusp")
        for o in orbits:
            apex, wings = o.rep
            w = tuple(sorted(wings))
            tag, ub, lb, host = host_bigfaces(g, apex, w, faces_g)
            if ub is None:
                res[("skip", tag)] += 1
                continue
            fib = unpinch(g, apex, w)
            ku, kl = len(ub) - 4, len(lb) - 4
            N = ku + kl
            # Lemma 2 (weight identity): N == |all_num| on the host
            solid = [e for e, m in host.adj.items() if m > 0]
            vn = {j for (i, j) in solid if i == apex} | \
                 {i for (i, j) in solid if j == apex}
            n_all = sum(1 for i in ub if i != apex and i not in vn) + \
                sum(1 for i in lb if i != apex and i not in vn) + \
                sum(-m for (i, j), m in host.adj.items()
                    if m < 0 and apex in (i, j))
            if n_all != N:
                res["IDENTITY_VIOLATED"] += 1
                bad.append(["identity", gi, apex, list(w), n_all, N])
            else:
                res["identity_ok"] += 1
            res[("host", tag, sector)] += 1
            size_by_k[(min(ku, kl), N, len(fib))] += 1
            if len(fib) > comb(N, ku):
                res["BOUND_VIOLATED"] += 1
                bad.append(["bound", gi, apex, list(w), len(fib), N, ku])
                continue
            res["bound_ok"] += 1
            if min(ku, kl) == 0:
                if len(fib) != 1:
                    res["K0_NOT_SINGLETON"] += 1
                    bad.append(["k0", gi, apex, list(w), len(fib)])
                    continue
                side = "u" if ku == 0 else "l"
                cand = closed_form_candidate(host, g.adj.get(w, 0),
                                             apex, w, ub, lb, side)
                if graph_key(cand)[0] != graph_key(fib[0][0])[0]:
                    res["K0_MEMBER_MISMATCH"] += 1
                    bad.append(["member", gi, apex, list(w)])
                else:
                    res["k0_member_match"] += 1
            elif len(fib) == 1:
                res["singleton_with_k_positive"] += 1
        if (gi + 1) % 200 == 0:
            print(f"  {gi + 1}/{len(d.fgraphs)} images, "
                  f"{sum(v for k, v in res.items() if k[0] == 'host' if isinstance(k, tuple))} cusps, "
                  f"{time.time() - t0:.0f}s", flush=True)

    covered = sum(v for k, v in res.items()
                  if isinstance(k, tuple) and k[0] == "host")
    k0 = res["k0_member_match"] + res["K0_NOT_SINGLETON"] + \
        res["K0_MEMBER_MISMATCH"]
    out = {
        "L": L,
        "images": len(d.fgraphs),
        "cusp_orbits_covered": covered,
        "cusp_orbits_skipped": {str(k[1]): v for k, v in res.items()
                                if isinstance(k, tuple) and k[0] == "skip"},
        "hosts": {f"{k[1]}_{k[2]}": v for k, v in res.items()
                  if isinstance(k, tuple) and k[0] == "host"},
        "bound_ok": res["bound_ok"],
        "BOUND_VIOLATED": res["BOUND_VIOLATED"],
        "identity_ok": res["identity_ok"],
        "IDENTITY_VIOLATED": res["IDENTITY_VIOLATED"],
        "k0_cusps": k0,
        "k0_singleton_and_member_match": res["k0_member_match"],
        "K0_NOT_SINGLETON": res["K0_NOT_SINGLETON"],
        "K0_MEMBER_MISMATCH": res["K0_MEMBER_MISMATCH"],
        "singleton_with_k_positive": res["singleton_with_k_positive"],
        "fibre_size_histogram_by_minK_N": {
            f"k{k}_N{n}_size{s}": c
            for (k, n, s), c in sorted(size_by_k.items())},
        "failures": bad[:50],
        "wall_s": round(time.time() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"k0_bound_L{L}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items()
                      if k != "fibre_size_histogram_by_minK_N"}, indent=1))
    print(f"wrote {path}")
    want = EXPECTED.get(L)
    if want is not None and covered != want:
        print(f"FAIL: {covered} cusps covered, the population is {want}")
    return 0 if (out["BOUND_VIOLATED"] == 0 and out["IDENTITY_VIOLATED"] == 0 and out["K0_NOT_SINGLETON"] == 0
                 and out["K0_MEMBER_MISMATCH"] == 0 and covered > 0 and (want is None or covered == want)) else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))
