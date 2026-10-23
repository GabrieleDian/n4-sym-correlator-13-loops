"""WS-F: pull-model / local equation generation — the inverse pinch.

``unpinch`` enumerates all loop-L pre-images of one cusp-highlighted
loop-(L-1) object under the cusp-rule pinch P, by inverse surgery
(arXiv:2410.09859 §4's "pinch-unpinch method", reimplemented):

P consumed solid edges (u,v), (v,w1), (v,w2), merged v into u and added one
solid (w1,w2). Inverting on a labeled image (g, apex a, wings {w1, w2}):

- subtract 1 from the (w1, w2) net multiplicity;
- split a into u (= a) and a new vertex v, choosing for every other vertex x
  a decomposition g(a, x) = mu_x + mv_x of the merged net multiplicity;
- restore the five double-triangle edges (u,v), (u,w1), (u,w2), (v,w1),
  (v,w2) as simple solid edges.

Finiteness and pruning come from the dataset f-graph constraints: solid
edges are simple (mu, mv <= 1, so mu, mv range over [m-1, 1]) and conformal
weight 4 at u and v forces sum_x mv_x = 1 (and then sum_x mu_x = 1
automatically). Each surviving candidate must in addition be connected,
solid-planar (pre-images are dataset f-graphs; the K5 exception concerns
images at L-1 = 1, never pre-images), and — decisive, engine-exact — its
pinch must reproduce the image's cusp-highlighted certificate.

Pre-images are returned deduplicated by their double-triangle-highlighted
certificate: one entry per inequivalent (pre-image, orbit) pair, which is
exactly one LHS term of the cusp equation (coefficient |f^vee|/|f^diamond|).
"""

from fractions import Fraction

from .graph import FGraph, check_weights
from .pinch import pinch_double_triangle
from .symmetry import graph_key, highlighted_key_fast


def _splits(m):
    """All (mu, mv) with mu + mv = m and mu, mv <= 1 (solid edges simple)."""
    return [(mu, m - mu) for mu in range(m - 1, 2)]


def unpinch(image_fg, apex, wings):
    """All pre-images of the cusp-highlighted image under P.

    image_fg: any weight-4 image (dataset f-graph or a zero image —
    non-planar / double-pole / disconnected; stage-0 D2/D3 of
    scientific_log/inverse_cusp_rule/); apex, wings: a labeled cusp
    highlight (edges (apex, w) must be simple solid). Returns a list of
    (pre_image FGraph, dt_raw, dt_cert, coeff) — one per inequivalent
    pre-image orbit, where dt_raw is the double-triangle highlight
    (frozenset({u, v}), frozenset(wings)) on the returned labeling and
    ``coeff = |f^vee(image)| / |f^diamond(pre-image)|`` is the exact cusp
    equation coefficient of that orbit.
    """
    g = image_fg
    check_weights(g)  # domain guard: images are weight-4 everywhere
    # Connectivity invariant: for a connected image, contracting (u, v) recovers
    # it, so every pre-image candidate is connected — the per-candidate check
    # never fires and is pure waste. It is load-bearing only for a *disconnected*
    # image, where v attaches to a single component and candidates stay
    # disconnected yet still pinch back to the target. So test the image once.
    image_connected = g.is_solid_connected()
    u = apex
    w1, w2 = sorted(wings)
    for w in (w1, w2):
        e = (u, w) if u < w else (w, u)
        if g.adj.get(e, 0) != 1:
            raise ValueError(f"cusp edge {e} is not a simple solid edge")
    n = g.n
    v = n + 1
    others = [x for x in range(1, n + 1) if x not in (u, w1, w2)]
    m_list = [g.adj.get((min(u, x), max(u, x)), 0) for x in others]

    # target certificate: the image with its cusp highlighted
    cusp_edges = [tuple(sorted((u, w1))), tuple(sorted((u, w2)))]
    target_cert, target_aut = highlighted_key_fast(g, cusp_edges)

    # base adjacency: everything not incident to u, with (w1, w2) reduced
    base = {e: m for e, m in g.adj.items() if u not in e}
    t = (w1, w2)
    base[t] = base.get(t, 0) - 1
    if base[t] == 0:
        del base[t]

    # DFS over per-vertex splits with the weight-4 pruning bounds
    k = len(others)
    min_tail = [0] * (k + 1)  # min possible sum of remaining mv
    for i in range(k - 1, -1, -1):
        min_tail[i] = min_tail[i + 1] + (m_list[i] - 1)
    found = {}

    def dfs(i, sum_mv, mu_acc, mv_acc):
        if sum_mv + (k - i) < 1 or sum_mv + min_tail[i] > 1:
            return  # cannot reach sum_x mv_x == 1
        if i == k:
            if sum_mv != 1:
                return
            build(mu_acc, mv_acc)
            return
        for mu, mv in _splits(m_list[i]):
            dfs(i + 1, sum_mv + mv, mu_acc + [mu], mv_acc + [mv])

    def build(mu_acc, mv_acc):
        adj = dict(base)
        for e, m in (((u, v), 1),):
            adj[e] = m
        for w in (w1, w2):
            adj[(min(u, w), max(u, w))] = 1
            adj[(min(v, w), max(v, w))] = 1  # v = n+1 > w always
        for x, mu, mv in zip(others, mu_acc, mv_acc):
            if mu:
                adj[(min(u, x), max(u, x))] = mu
            if mv:
                adj[(x, v)] = mv
        cand = FGraph(v, adj)
        check_weights(cand)
        if cand.has_double_pole():
            return  # pre-images are simple f-graphs; a pole surviving off the
            # apex (possible only on hand-fed images — scanned zero images
            # carry poles only at the apex or the (w1,w2) chord) is invalid
        if not cand.is_solid_planar():
            return
        if not image_connected and not cand.is_solid_connected():
            return
        dt_raw = (frozenset((u, v)), frozenset((w1, w2)))
        img = pinch_double_triangle(cand, dt_raw)
        if img.cert != target_cert:
            return
        dt_cert, dt_aut = highlighted_key_fast(
            cand,
            [(min(a, b), max(a, b))
             for a in (u, v) for b in (w1, w2)] + [(u, v)],
        )
        if dt_cert not in found:
            found[dt_cert] = (cand, dt_raw, dt_cert,
                              Fraction(target_aut, dt_aut))

    dfs(0, 0, [], [])
    return list(found.values())


def local_cusp_equation(image_fg, apex, wings, cert_index_L=None):
    """The cusp equation of one image, generated locally.

    Returns (terms, target_cert): ``terms`` maps the pre-image's plain
    canonical cert (or its dataset index, when ``cert_index_L`` is given) to
    the summed rational coefficient — the equation reads
    ``sum(coeff * c^{(L)}) = c^{(L-1)}_{image}``.
    """
    terms = {}
    for cand, _, _, coeff in unpinch(image_fg, apex, wings):
        cert, _ = graph_key(cand)
        key = cert_index_L[cert] if cert_index_L is not None else cert
        terms[key] = terms.get(key, Fraction(0)) + coeff
    cusp_edges = [tuple(sorted((apex, w))) for w in wings]
    return terms, highlighted_key_fast(image_fg, cusp_edges)[0]
