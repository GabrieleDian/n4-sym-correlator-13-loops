"""Rung-parent pre-generation (PIPELINE.md v2, Phase D0) — standalone
construction + census.

A loop-L *rung-parent* of a loop-(L-1) dataset graph j: pick a solid
4-cycle p-r-q-s of j (r, s distinct common solid neighbours of p, q),
add a new apex z with simple solid edges to p, r, q, s, and decrement
the diagonals net(p,q) and net(r,s) by one — the exact inverse of the
square move, so apply_square(parent, z, (p,r,q,s)) returns j and the
parent inherits c(j) by the (exhaustively verified) rung rule. Weights
are preserved by construction; the candidate is kept iff its solid
skeleton is planar (connectivity and pole-freeness are automatic:
z is fresh and simple, decrements only lower multiplicities).

Claim tested here (the D0 completeness/soundness law): the parents of
the NONZERO loop-(L-1) sector are EXACTLY the non-seed nonzero loop-L
graphs —
  soundness: every parent is a dataset graph with c = c(j) != 0;
  completeness: a non-seed nonzero F has an admissible square move,
  whose image j is a dataset graph with c(j) = c(F) != 0, so F is a
  parent of a nonzero j.

Usage: python scripts/rung_parents.py <L> [--procs=P]
"""

import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

OUT = Path(os.environ.get("N4_WORK", Path(__file__).resolve().parents[1] / "work"))

_G = {}


def _e(a, b):
    return (a, b) if a < b else (b, a)


def rung_parents(G):
    """All rung-parents of G as FGraphs (planar-filtered, deduped by
    the caller via canonical certs)."""
    from bootstrap_rules.graph import FGraph

    n = G.n + 1
    z = n
    nbrs = {v: set() for v in range(1, G.n + 1)}
    for (a, b), m in G.adj.items():
        if m >= 1:
            nbrs[a].add(b)
            nbrs[b].add(a)
    out = []
    for p, q in combinations(range(1, G.n + 1), 2):
        common = nbrs[p] & nbrs[q]
        for r, s in combinations(sorted(common), 2):
            adj = dict(G.adj)
            for d1, d2 in ((p, q), (r, s)):
                key = _e(d1, d2)
                m = adj.get(key, 0) - 1
                if m == 0:
                    adj.pop(key, None)
                else:
                    adj[key] = m
            for w in (p, r, q, s):
                adj[_e(z, w)] = 1
            F = FGraph(n, adj)
            if F.is_solid_planar():
                out.append(F)
    return out


def _job(gi):
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key

    dlm1 = _G["dlm1"]
    G = dlm1.fgraphs[gi]
    seen = {}
    for F in rung_parents(G):
        cert, _aut = graph_key(F)
        d = cert_digest(cert)
        if d not in seen:
            seen[d] = str(dlm1.coeffs[gi])
    return list(seen.items())


def main(L, procs):
    from multiprocessing import Pool

    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.rules.square import square_faces
    from bootstrap_rules.symmetry import graph_key

    from bootstrap_rules.datasets import load_loop

    t0 = time.time()
    dlm1 = load_loop(L - 1)
    _G["dlm1"] = dlm1
    nz_prev = [i for i in range(len(dlm1)) if dlm1.coeffs[i] != 0]
    parents = {}
    with Pool(procs) as pool:
        for out in pool.imap_unordered(_job, nz_prev, chunksize=8):
            for d, v in out:
                old = parents.setdefault(d, v)
                assert old == v, "parent value conflict"
    gen_wall = time.time() - t0
    print(f"L={L}: {len(parents)} distinct rung-parents of the "
          f"{len(nz_prev)} nonzero loop-{L - 1} graphs "
          f"(generation {gen_wall:.1f}s x {procs} procs)")

    # census vs shipped: parents == non-seed nonzero exactly
    from fractions import Fraction

    dL = load_loop(L)
    n_match = n_value_bad = n_extra = 0
    truth = set()
    for i, fg in enumerate(dL.fgraphs):
        if dL.coeffs[i] == 0:
            continue
        if not square_faces(fg):
            continue                      # nonzero seed — not a parent
        truth.add(i)
    dig_of = {}
    for i, fg in enumerate(dL.fgraphs):
        dig_of[cert_digest(graph_key(fg)[0])] = i
    got = set()
    for d, v in parents.items():
        i = dig_of.get(d)
        if i is None or i not in truth:
            n_extra += 1
            continue
        got.add(i)
        n_match += 1
        if Fraction(v) != Fraction(dL.coeffs[i]):
            n_value_bad += 1
    missing = sorted(truth - got)
    print(f"  non-seed nonzero at L: {len(truth)}; parents matching "
          f"{n_match} (values wrong {n_value_bad}); extra parents "
          f"{n_extra}; MISSING {len(missing)} {missing[:10]}")
    ok = (n_value_bad == 0 and n_extra == 0 and not missing)
    print("D0 LAW " + ("HOLDS — parents == non-seed nonzero, values "
                       "exact" if ok else "FAILS"))
    OUT.mkdir(parents=True, exist_ok=True)
    OUT.joinpath(f"rung_parents_L{L}.json").write_text(json.dumps({
        "loop": L, "engine": "nauty", "procs": procs,
        "n_parents": len(parents),
        "n_nonseed_nonzero": len(truth),
        "values_wrong": n_value_bad, "extra": n_extra,
        "missing": len(missing),
        "gen_wall_s": round(gen_wall, 1),
        "verify_wall_s": round(time.time() - t0 - gen_wall, 1),
        "wall_s": round(time.time() - t0, 1)}, indent=1))
    return ok


if __name__ == "__main__":
    L = int(sys.argv[1])
    procs = next((int(a.split("=")[1]) for a in sys.argv
                  if a.startswith("--procs=")), 8)
    sys.exit(0 if main(L, procs) else 1)
