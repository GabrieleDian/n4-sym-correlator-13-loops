"""Locate the 2m-point anti-prism f-graph in the dataset and report its data.

Anti-prism on 2m vertices = C_{2m} squared: edges {i,i+1} and {i,i+2} (mod 2m).
It is 4-regular, so as an f-graph it carries no numerator (weight 4 everywhere).
Loop order is L = 2m - 4.

Usage: python scripts/antiprism_probe.py 4 5 6 7
"""

import sys
from fractions import Fraction

from bootstrap_rules.graph import FGraph
from bootstrap_rules.datasets import load_loop
from bootstrap_rules.symmetry import graph_key


def antiprism(m):
    n = 2 * m
    adj = {}
    for i in range(n):
        for d in (1, 2):
            a, b = i, (i + d) % n
            e = (min(a, b) + 1, max(a, b) + 1)
            adj[e] = adj.get(e, 0) + 1
    return FGraph(n, adj)


def n_triangles(fg):
    nbrs = fg.solid_neighbors()
    s = {e for e, mlt in fg.adj.items() if mlt > 0}
    tri = 0
    for (i, j) in sorted(s):
        for k in nbrs[i]:
            if k > j and (min(j, k), max(j, k)) in s:
                tri += 1
    return tri


def main(ms):
    for m in ms:
        ap = antiprism(m)
        L = 2 * m - 4
        w = set(ap.weights())
        cert, aut_order = graph_key(ap)
        print(f"--- m={m}  n={2*m}  L={L} ---")
        print(f"    weights={w}  |solid|={len(ap.solid_edges())}  "
              f"triangles={n_triangles(ap)}  |Aut|={aut_order}")
        try:
            ld = load_loop(L)
        except Exception as exc:  # noqa: BLE001
            print(f"    (loop {L} not loadable: {exc})")
            continue
        hit = None
        for i, fg in enumerate(ld.fgraphs):
            if fg.n != ap.n:
                continue
            c, _ = graph_key(fg)
            if c == cert:
                hit = i
                break
        if hit is None:
            print("    NOT FOUND in dataset")
        else:
            print(f"    dataset index {hit}  row={ld.row_of[hit]}  "
                  f"coefficient = {ld.coeffs[hit]}")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [3, 4, 5, 6])
