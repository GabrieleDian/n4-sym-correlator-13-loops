"""pynauty-backed canonicalization engine (WS-B option 2).

f-graphs are encoded as vertex-colored simple graphs via the Phase-0 midpoint
gadget: solid multiplicity-1 edges map directly; any other net multiplicity m
(dashed, or solid double poles on pinch/shrink images) becomes a subdivision
vertex colored by m. Midpoint vertices are color-separated from real ones and
each is pinned by its two real endpoints, so Aut(gadget) restricted to real
vertices is exactly Aut(f-graph) and |Aut| transfers (verified on 5 220
graphs in Phase 0 and re-anchored in tests).

Certificate soundness: ``pynauty.certificate`` bytes encode only the
adjacency of the canonically labeled gadget, NOT the coloring, so two
differently colored gadgets can share certificate bytes. The engine cert is
therefore ``(n_gadget, cert_bytes, colors-in-canonical-order)`` — nauty's
canonical labeling respects the ordered initial partition, and we order color
classes by color value, so the color sequence is a canonical invariant.

Certificates are a different vocabulary from the pure-Python engine's; any
switch is validated under the system-level gate (PLAN.md §6.2).
"""

def _gadget(fg, vertex_colors):
    """(adjacency dict, ordered color classes, n_total, color_seq) encoding.

    Real vertex v (0-based) carries ('v', vertex_colors[v]); the midpoint of
    a pair with net multiplicity m != 1 carries ('e', m). Classes are ordered
    by sorted color key, real class kinds before edge kinds ('e' < 'v').
    """
    adj = {}
    colors = [("v", c) for c in vertex_colors]
    nxt = fg.n
    for (i, j), m in fg.adj.items():
        if m == 1:
            adj.setdefault(i - 1, []).append(j - 1)
        else:
            adj.setdefault(i - 1, []).append(nxt)
            adj.setdefault(j - 1, []).append(nxt)
            colors.append(("e", m))
            nxt += 1
    classes = {}
    for v, c in enumerate(colors):
        classes.setdefault(c, set()).add(v)
    ordered = [classes[c] for c in sorted(classes)]
    return adj, ordered, nxt, colors


_FAST_CONSTRUCT = None  # decided on first use by _self_check()


def _make_graph(n_tot, adj, ordered):
    """Build a pynauty.Graph, bypassing the wrapper's per-neighbour
    validation loops when safe (~10 % of engine time at 8->7).

    The fast path writes the private attributes the C layer reads
    (pynauty 2.8.8 semantics, including the single-part collapse); an
    import-time self-check compares both paths on a reference graph and
    permanently falls back to the official constructor on any drift.
    """
    import pynauty

    global _FAST_CONSTRUCT
    if _FAST_CONSTRUCT is None:
        _FAST_CONSTRUCT = _self_check()
    if _FAST_CONSTRUCT:
        g = object.__new__(pynauty.Graph)
        g.number_of_vertices = n_tot
        g.directed = False
        g._adjacency_dict = adj  # already duplicate-free
        g._vertex_coloring = ordered if len(ordered) > 1 else []
        return g
    return pynauty.Graph(n_tot, directed=False, adjacency_dict=adj,
                         vertex_coloring=ordered)


def _self_check():
    """True iff the fast construction path reproduces the official one."""
    import pynauty

    adj = {0: [1, 2], 1: [3], 4: [0, 3]}
    ordered = [{0, 1}, {2, 3}, {4}]
    try:
        g = object.__new__(pynauty.Graph)
        g.number_of_vertices = 5
        g.directed = False
        g._adjacency_dict = adj
        g._vertex_coloring = ordered
        ref = pynauty.Graph(5, directed=False, adjacency_dict=adj,
                            vertex_coloring=ordered)
        return (pynauty.certificate(g) == pynauty.certificate(ref)
                and pynauty.canon_label(g) == pynauty.canon_label(ref)
                and pynauty.autgrp(g) == pynauty.autgrp(ref))
    except Exception:
        return False


def _close_group(gens_real, n):
    """Full group closure of the generators restricted to real vertices.

    Faithful restriction: a gadget automorphism fixing every real vertex
    fixes each midpoint (it is pinned by its endpoints), so closing over the
    restricted permutations yields the whole group.
    """
    identity = tuple(range(n))
    group = {identity}
    frontier = [identity]
    gens = [tuple(g[:n]) for g in gens_real]
    while frontier:
        nxt = []
        for p in frontier:
            for g in gens:
                q = tuple(p[g[v]] for v in range(n))
                if q not in group:
                    group.add(q)
                    nxt.append(q)
        frontier = nxt
    return group


def graph_key_auts(fg, vertex_colors):
    """(cert, |Aut|, canon_pos, auts) — pynauty engine.

    Same contract as ``canonical_form(..., want_auts=True)`` restricted to
    f-graph use: ``canon_pos`` maps 0-based real vertices to canonical
    positions, ``auts`` is the full Aut group on real vertices.
    """
    import pynauty

    adj, ordered, n_tot, colors = _gadget(fg, vertex_colors)
    g = _make_graph(n_tot, adj, ordered)
    lab = pynauty.canon_label(g)  # lab[i] = vertex at canonical position i
    pos = [0] * n_tot
    for i, v in enumerate(lab):
        pos[v] = i
    # Certificate built from the canonical labeling directly (saves the
    # separate pynauty.certificate() nauty run): relabeled sorted edge list
    # plus the canonical color sequence.
    cedges = []
    for a, nbrs in adj.items():
        pa = pos[a]
        for b in nbrs:
            pb = pos[b]
            cedges.append((pa, pb) if pa < pb else (pb, pa))
    cedges.sort()
    color_seq = tuple(colors[v] for v in lab)
    cert = (n_tot, tuple(cedges), color_seq)
    gens, grpsize1, grpsize2, _, _ = pynauty.autgrp(g)
    auts = _close_group(gens, fg.n)
    aut_order = len(auts)
    expected = grpsize1 * 10 ** grpsize2
    if abs(aut_order - expected) > 1e-6 * expected:
        raise AssertionError(
            f"nauty |Aut| mismatch: closure {aut_order} vs grpsize {expected}"
        )
    return cert, aut_order, tuple(pos[: fg.n]), sorted(auts)


def graph_key(fg, vertex_colors):
    """(cert, |Aut|) — pynauty engine (plain graphs)."""
    cert, aut_order, _, _ = graph_key_auts(fg, vertex_colors)
    return cert, aut_order
