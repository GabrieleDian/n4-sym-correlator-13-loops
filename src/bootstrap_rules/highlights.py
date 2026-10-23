"""Enumerate highlight configurations on f-graphs.

Raw highlights (all labelled occurrences) are grouped into Aut-orbits by the
canonical form of the highlighted graph; each orbit is one inequivalent
highlighted f-graph f^{...}_{i,mu} with symmetry factor

    |f^{...}_{i,mu}| = |Aut(f_i)| / orbit_size        (orbit-stabilizer)

which equals the automorphism order of the highlighted graph.

Conventions (paper labels from arXiv:2410.09859 sec. 3):
- double-triangle (diamond): solid triangles (u v w1), (u v w2) sharing solid
  edge (u, v); paper's triangles {1,2,n}, {2,3,n} with shared edge (2,n).
  Raw form: (frozenset({u, v}), frozenset({w1, w2})).
- cusp (vee): solid edges (u, w1), (u, w2) meeting at apex u; paper's
  x_12^2 x_23^2 with apex 2. Raw form: (u, frozenset({w1, w2})).
- triangle: solid triangle {u, v, w} (triangle rule LHS).
- edge: single solid edge (triangle rule RHS).
"""

from fractions import Fraction
from itertools import combinations

from .symmetry import graph_key_auts, highlighted_key, tagged_set_key


def raw_double_triangles(fg):
    nbrs = fg.solid_neighbors()
    out = []
    for (u, v), m in fg.adj.items():
        if m <= 0:
            continue
        common = sorted(set(nbrs[u]) & set(nbrs[v]))
        for w1, w2 in combinations(common, 2):
            out.append((frozenset((u, v)), frozenset((w1, w2))))
    return out


def raw_cusps(fg):
    nbrs = fg.solid_neighbors()
    return [
        (u, frozenset((w1, w2)))
        for u in range(1, fg.n + 1)
        for w1, w2 in combinations(nbrs[u], 2)
    ]


def raw_triangles(fg):
    nbrs = fg.solid_neighbors()
    out = []
    for (u, v), m in fg.adj.items():
        if m <= 0:
            continue
        for w in set(nbrs[u]) & set(nbrs[v]):
            if w > v:  # u < v < w: each triangle once
                out.append(frozenset((u, v, w)))
    return out


def raw_edges(fg):
    return [e for e, m in fg.adj.items() if m > 0]


def highlight_edge_set(kind, raw):
    """The solid edges to tag for a raw highlight of the given kind."""
    if kind == "double_triangle":
        (u, v), (w1, w2) = sorted(raw[0]), sorted(raw[1])
        return [
            (u, v),
            *(tuple(sorted((a, b))) for a in (u, v) for b in (w1, w2)),
        ]
    if kind == "cusp":
        u, (w1, w2) = raw[0], sorted(raw[1])
        return [tuple(sorted((u, w1))), tuple(sorted((u, w2)))]
    if kind == "triangle":
        u, v, w = sorted(raw)
        return [(u, v), (u, w), (v, w)]
    if kind == "edge":
        return [raw]
    raise ValueError(f"unknown highlight kind {kind!r}")


class HighlightOrbit:
    """One inequivalent highlighted f-graph f^{...}_{i,mu}."""

    __slots__ = ("kind", "rep", "cert", "size", "sym")

    def __init__(self, kind, rep, cert, size, sym):
        self.kind = kind
        self.rep = rep  # one raw representative
        self.cert = cert  # canonical cert of the highlighted graph
        self.size = size  # orbit size under Aut(f)
        self.sym = sym  # symmetry factor |f^{...}| (Fraction-friendly int)


RAW_FNS = {
    "double_triangle": raw_double_triangles,
    "cusp": raw_cusps,
    "triangle": raw_triangles,
    "edge": raw_edges,
}


def highlight_orbits(fg, kind, check=False, base=None, raws=None):
    """Group raw highlights of ``kind`` into Aut-orbits.

    One individualization-refinement run per *graph* (WS-A): the base
    canonicalization also witnesses the Aut group, raw highlights are grouped
    by the canonical image of their tagged edge set under the group action,
    and the orbit's certificate is the (base cert, minimal tagged set) pair —
    a canonical form for highlighted graphs under a fixed engine (a raw
    highlight is recoverable from its tagged edge set, so raws correspond
    bijectively to edge sets and Aut-orbits of raws to Aut-orbits of sets).

    Returns (aut_order, [HighlightOrbit...]). ``base`` optionally supplies a
    precomputed ``graph_key_auts(fg)``; ``raws`` a precomputed raw-highlight
    list — raw highlights depend only on the solid skeleton, which the
    dataset shares across all numerators of a row (B8 per-row reuse). If
    ``check``, the orbit-stabilizer symmetry factor is verified against the
    directly computed automorphism order of the tag-colored highlighted
    graph (a full second I-R run; slow, used in tests).
    """
    cert, aut_order, canon_pos, auts = base if base else graph_key_auts(fg)
    groups = {}
    if raws is None:
        raws = RAW_FNS[kind](fg)
    for raw in raws:
        min_tagged, orbit_size = tagged_set_key(
            canon_pos, auts, highlight_edge_set(kind, raw))
        groups.setdefault(min_tagged, [raw, 0, orbit_size])[1] += 1
    orbits = []
    for min_tagged, (rep, n_members, orbit_size) in groups.items():
        if n_members != orbit_size:
            raise AssertionError(
                f"orbit enumeration violation: {n_members} raw highlights in "
                f"a group-action orbit of size {orbit_size}"
            )
        sym = Fraction(aut_order, n_members)
        if sym.denominator != 1:
            raise AssertionError(
                f"orbit-stabilizer violation: |Aut|={aut_order}, orbit={n_members}"
            )
        sym = int(sym)
        if check:
            _, h_aut = highlighted_key(fg, highlight_edge_set(kind, rep))
            if sym != h_aut:
                raise AssertionError(
                    f"symmetry factor mismatch: orbit-stabilizer {sym} != "
                    f"direct {h_aut}"
                )
        orbits.append(HighlightOrbit(kind, rep, (cert, min_tagged), n_members, sym))
    return aut_order, orbits
