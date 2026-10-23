"""Canonical forms and automorphism-group orders for small colored multigraphs.

Pure-Python individualization-refinement canonical labeler, specialised for
f-graphs: n <= 16 vertices, edge colors encode signed net multiplicities and
optional highlight tags, vertex colors mark distinguished vertices.

Algorithm: classic 1-WL (equitable partition) refinement with edge colors,
then a full individualization-refinement search tree with no automorphism
pruning. Every leaf yields a labeling; the canonical form is the minimal leaf
certificate, and the number of leaves attaining it equals the order of the
automorphism group (the search tree is isomorphism-invariant, so leaves with
equal certificate are exactly one Aut-orbit of labelings).

This is feasible because f-graphs are small and their automorphism groups are
tiny at high loop order; the anchor cases (|Aut| = 120 for the n=5 f-graph,
48 at n=6, 20 at n=7) are exact.
"""


def canonical_form(n, edge_colors, vertex_colors=None, want_auts=False):
    """Canonicalize a colored (multi)graph.

    Parameters
    ----------
    n : vertex count; vertices are 1..n.
    edge_colors : {(i, j): color} with i < j; colors must be mutually
        orderable (use ints or tuples of ints consistently within one call).
    vertex_colors : optional length-n sequence (vertex 1 first).
    want_auts : also return the canonical relabeling and the full
        automorphism group (feasible because f-graph groups are tiny).

    Returns
    -------
    (cert, aut_order): ``cert`` is a hashable tuple
    ``(n, vertex-colors-in-canonical-order, ((a, b, edge-color), ...))``
    identical for isomorphic inputs, and ``aut_order`` is |Aut|.

    With ``want_auts``, returns (cert, aut_order, canon_pos, auts):
    ``canon_pos[v]`` is the canonical position (0-based) of 0-based vertex v
    under one fixed minimal leaf, and ``auts`` is the full automorphism group
    as 0-based tuples (``len(auts) == aut_order``; every labeling attaining
    the certificate is ``canon_pos ∘ sigma`` for exactly one ``sigma``).
    """
    if vertex_colors is None:
        vertex_colors = (0,) * n
    # Normalize colors to small ints (order-preserving, label-independent).
    vvals = sorted(set(vertex_colors))
    vmap = {c: i for i, c in enumerate(vvals)}
    vcols = [vmap[c] for c in vertex_colors]
    evals = sorted(set(edge_colors.values()))
    emap = {c: i for i, c in enumerate(evals)}
    adj = [[] for _ in range(n)]  # 0-based: adj[v] = list of (w, ecode)
    edges = []
    for (i, j), c in edge_colors.items():
        code = emap[c]
        adj[i - 1].append((j - 1, code))
        adj[j - 1].append((i - 1, code))
        edges.append((i - 1, j - 1, code))

    # Initial partition: cells ordered by vertex color.
    by_col = {}
    for v in range(n):
        by_col.setdefault(vcols[v], []).append(v)
    cells = [by_col[c] for c in sorted(by_col)]

    best = [None]  # best (minimal) leaf certificate
    count = [0]  # number of leaves attaining it
    min_leaves = []  # pos maps of the leaves attaining it (want_auts only)

    def leaf(cells):
        pos = [0] * n
        for p, cell in enumerate(cells):
            pos[cell[0]] = p
        cert = (
            tuple(vcols[v] for v in (cell[0] for cell in cells)),
            tuple(sorted(
                (pos[a], pos[b], c) if pos[a] < pos[b] else (pos[b], pos[a], c)
                for a, b, c in edges
            )),
        )
        if best[0] is None or cert < best[0]:
            best[0] = cert
            count[0] = 1
            if want_auts:
                min_leaves.clear()
                min_leaves.append(pos)
        elif cert == best[0]:
            count[0] += 1
            if want_auts:
                min_leaves.append(pos)

    def search(cells):
        cells = _refine(cells, adj)
        target = None
        for idx, cell in enumerate(cells):
            if len(cell) > 1:
                target = idx
                break
        if target is None:
            leaf(cells)
            return
        cell = cells[target]
        for v in cell:
            rest = [w for w in cell if w != v]
            search(cells[:target] + [[v], rest] + cells[target + 1:])

    search(cells)
    # Re-express certificate with the caller's original color values so that
    # certs are comparable across calls with the same color vocabulary.
    vseq, eseq = best[0]
    cert = (
        n,
        tuple(vvals[c] for c in vseq),
        tuple((a, b, evals[c]) for a, b, c in eseq),
    )
    if not want_auts:
        return cert, count[0]
    # Aut group from the minimal leaves: with reference labeling p_ref, every
    # other minimal leaf p yields the automorphism sigma = p^{-1} o p_ref
    # (relabeling by sigma then p reproduces p_ref's certificate), and the
    # leaves attaining the minimum are exactly one Aut-orbit of labelings.
    p_ref = min_leaves[0]
    canon_pos = tuple(p_ref)
    auts = []
    for p in min_leaves:
        inv = [0] * n
        for v, q in enumerate(p):
            inv[q] = v
        auts.append(tuple(inv[q] for q in p_ref))
    assert len(auts) == count[0]
    return cert, count[0], canon_pos, auts


def cert_digest(cert):
    """Compact 16-byte stable digest of a certificate tuple, for use as a
    dictionary key when millions of certs must be held in memory.

    Serialized with pickle (deterministic for nested tuples of small ints,
    ~2.3x faster than repr; WS-G). Digest values are engine/version-scoped:
    any change here or to certificate vocabulary moves validation to the
    system-level gate (PLAN.md §6.2)."""
    import hashlib
    import pickle

    return hashlib.blake2b(pickle.dumps(cert, 5), digest_size=16).digest()


def _refine(cells, adj):
    """Equitable-partition (1-WL) refinement with edge colors.

    Deterministic and label-independent: cells split by the sorted multiset of
    (edge-color, neighbour-cell) pairs, sub-cells ordered by signature value.
    """
    n = sum(len(c) for c in cells)
    cell_id = [0] * n
    while True:
        for ci, cell in enumerate(cells):
            for v in cell:
                cell_id[v] = ci
        new_cells = []
        changed = False
        for cell in cells:
            if len(cell) == 1:
                new_cells.append(cell)
                continue
            sig = {}
            for v in cell:
                key = tuple(sorted([(c, cell_id[w]) for w, c in adj[v]]))
                sig.setdefault(key, []).append(v)
            if len(sig) == 1:
                new_cells.append(cell)
            else:
                changed = True
                for key in sorted(sig):
                    new_cells.append(sig[key])
        if not changed:
            return cells
        cells = new_cells
