"""The pull model for the TRIANGLE rule: inverting T and E.

`rules/triangle.py` generates the L -> L-1 system by *pushing*: shrink
every triangle of every loop-L f-graph and every edge of every
loop-(L-1) one, and bucket by image. That is complete by construction
but costs a full pass over both datasets. MEASURED at 12->11: the 2-image
reference is 14.13 core-h (`loop12_campaign/evidence/dtless_closure_L12.json`)
and the 35-image run this module was built for is **31.94 core-h**
(`missing_four/notes.md` M-4D) --- against which the pull costs **37.71**,
i.e. MORE. The pull is not the cheap route; it is the only route at
L = 13, where there is no dataset to pass over at all, and it generates
only the equations asked for instead of a whole system.

This module inverts the two shrinks instead, so a single equation can be
generated locally from its image --- the triangle-rule analogue of
`unpinch.py`, which does the same for the cusp rule:

    T (shrink_triangle)  delete a solid triangle's three edges and
                         identify its corners; weight 4+4+4 minus the six
                         consumed edge-ends leaves a weight-6 vertex.
    E (collapse_edge)    delete a simple solid edge and identify its
                         endpoints; 4+4 minus two consumed ends is again
                         weight 6.

Both land in the same space (multigraphs on L+2 vertices with one
weight-6 vertex), which is exactly why the rule relates them.

INVERTING THEM is a vertex split. Given the image's weight-6 vertex v,
distribute the net multiplicity of *every* other vertex x --- `adj(v, x)`,
which may be positive, negative or **zero** --- over the corners, subject
to:

  - each part <= 1, because dataset f-graphs have simple solid edges;
  - net external weight 2 per corner (T; the other 2 comes from the two
    triangle edges) or 3 per corner (E; the other 1 from the split edge).

Finiteness comes from the same place as in `unpinch`: with all three
parts <= 1 and summing to m, each part is >= m - 2, so the per-vertex
choice set is small and the DFS is bounded.

**WHY `scripts/triangle_shatter_probe.py:expansions()` CANNOT BE USED
HERE.** That function enumerates *pure* distributions --- "every nonzero
net v-edge is assigned wholly to one corner" --- and skips vertices with
`adj(v, x) == 0` entirely. Both restrictions are sound for its purpose
(hunting DT-less graphs, where the split sector never qualifies) and
**unsound for building an equation**, because they drop real pre-images:

  - a neighbour with `adj(v, x) == 2` in the image can only come from a
    1 + 1 split across two corners, since a single solid edge of
    multiplicity 2 is a double pole and not an f-graph; assigning the 2
    wholly to one corner produces nothing;
  - `adj(v, x) == 0` can come from +1 and -1 on two different corners.

Measured at L = 7 on the busiest image: **34 of its 34 (graph, triangle)
pre-images have a neighbour touching two or more corners.** So the pure
sector is not an approximation of the fibre, it is nearly disjoint from
it. This module enumerates the full distribution.

Every candidate is confirmed the same way `unpinch` confirms its own:
by applying the forward shrink and comparing certificates. (No digest
trap here --- `ShrinkImage.cert` *is* the plain graph key, unlike
`PinchImage.cert`; see the project notes.) Pre-images are returned deduplicated
by their triangle- (resp. edge-) highlighted certificate: one entry per
inequivalent (pre-image, orbit) pair, which is exactly one term of the
rule's equation, with coefficient |Aut(M)| / |f^tri| (resp.
|Aut(M)| / |f^edge|).

The RHS factor 2 of the triangle rule belongs to the *equation*, not to
the term, and is applied at assembly exactly as `rules/triangle.py` does.
"""

from fractions import Fraction
from itertools import combinations

from .graph import FGraph, check_weights
from .pinch import collapse_edge, shrink_triangle
from .symmetry import graph_key, highlighted_key_fast


def _splits(m, parts):
    """All ordered `parts`-tuples summing to m with every entry <= 1.

    Solid edges of a dataset f-graph are simple, so no part may exceed 1;
    with the others capped at 1 each part is also >= m - (parts - 1), which
    is what makes the enumeration finite (the `unpinch._splits` argument,
    one dimension up)."""
    if parts == 1:
        return [(m,)] if m <= 1 else []
    out = []
    for a in range(m - parts + 1, 2):
        for rest in _splits(m - a, parts - 1):
            out.append((a,) + rest)
    return out


def _unshrink(image_fg, v, parts, per_corner, forward, raw_of, edges_of,
              image_cert=None, image_aut=None, neg_slack=0, symmetry=True,
              max_positive=None, accept=None):
    """Shared engine for both inverses.

    parts       number of corners the weight-6 vertex splits into (3 / 2)
    per_corner  required net EXTERNAL weight at each corner (2 / 3)
    forward     the shrink to confirm with (shrink_triangle / collapse_edge)
    raw_of      corners -> the highlight raw the forward shrink takes
    edges_of    corners -> the solid edges the highlight tags

    neg_slack / symmetry are GATE-ONLY switches (`scripts/gate_unshrink_shadow.py`,
    review round 2's carried recommendation): they loosen the planarity
    budget by `neg_slack` and disable the corner-permutation break, so a
    shadow run can show the prunes are not the thing producing the answer.
    Production callers must leave them at their defaults; a nonzero slack
    only costs time, but it exists to be *measured*, not deployed.

    max_positive / accept restrict the search to a SUB-fibre
    (`unshrink_triangle_dtless`): at most `max_positive` corners may receive
    a positive (solid) part from any one site, and a candidate is kept only
    if `accept(cand)` holds. Both default to off, which is the full fibre.
    """
    g = image_fg
    check_weights(g, special=v, special_expected=6)
    if image_cert is None or image_aut is None:
        image_cert, image_aut = graph_key(g)
    n = g.n
    others = [x for x in range(1, n + 1) if x != v]
    # relabel V \ {v} to 1..n-1, corners take the top labels
    relab = {x: (x if x < v else x - 1) for x in others}
    corners = tuple(range(n, n + parts))

    base = {}
    for (a, b), m in g.adj.items():
        if v in (a, b):
            continue
        aa, bb = relab[a], relab[b]
        base[(min(aa, bb), max(aa, bb))] = m
    # the corner triangle / split edge: simple solid, consumed by the shrink
    for a, b in combinations(corners, 2):
        base[(a, b)] = 1

    # every other vertex is a distribution site, INCLUDING those with net 0
    xs = [relab[x] for x in others]
    ms = [g.adj.get((min(v, x), max(v, x)), 0) for x in others]
    opts = [_splits(m, parts) for m in ms]
    if max_positive is not None:
        opts = [[o for o in op if sum(1 for x in o if x > 0) <= max_positive]
                for op in opts]
        if any(not op for op in opts):
            return []  # a site no admissible split can realise: empty sub-fibre
    # Search order (leaf set unchanged).  MEASURED, not assumed: the binding
    # prune is the upper one, `sums[c] + min_tail[i] > per_corner`, and
    # min_tail is dominated by the sites that can go most negative (a net-0
    # site admits parts as low as -2).  Deferring those keeps min_tail deeply
    # negative and the prune never fires, so take them FIRST -- once they are
    # placed min_tail is near 0 and the bound bites on every later branch.
    # Ordering most-CONSTRAINED-first, the textbook default, is 1.55x SLOWER
    # here (L = 7: 123.5 s against 79.8 s); this direction is the one that wins.
    order = sorted(range(len(xs)), key=lambda i: min(min(o) for o in opts[i])
                   if opts[i] else 0)
    xs = [xs[i] for i in order]
    opts = [opts[i] for i in order]
    k = len(xs)

    # --- Pruning bound 1: how much the remaining sites can still add ------
    # `_splits` returns ALL ordered tuples, so its value set is
    # permutation-symmetric and one pair of bounds serves every corner.
    max_tail = [0] * (k + 1)
    min_tail = [0] * (k + 1)
    for i in range(k - 1, -1, -1):
        hi = max((max(o) for o in opts[i]), default=0)
        lo = min((min(o) for o in opts[i]), default=0)
        max_tail[i] = max_tail[i + 1] + hi
        min_tail[i] = min_tail[i + 1] + lo

    # --- Pruning bound 2: planarity caps the NEW dashed weight ------------
    # Summing the weight condition over vertices, S - D = 2 n_F where S is
    # the total solid multiplicity and D the total dashed magnitude.  A
    # dataset pre-image has simple solid edges and a planar denominator, so
    # S <= 3 n_F - 6 and hence D <= n_F - 6.  The dashed edges of the
    # pre-image are those of the image away from v (unchanged: the shrink
    # touches nothing else) plus whatever the split creates at the corners,
    # so the split's total negative magnitude is capped.  Without this the
    # DFS is dominated by cancelling assignments that no f-graph realises:
    # every net-0 site alone admits 10 three-way splits.
    n_pre = n + parts - 1
    d_away = sum(-m for (a, b), m in g.adj.items()
                 if v not in (a, b) and m < 0)
    neg_budget = (n_pre - 6) - d_away + neg_slack

    found = {}
    sums = [0] * parts
    chosen = [None] * k

    def dfs(i, neg):
        if neg > neg_budget:
            return
        for c in range(parts):
            if sums[c] + max_tail[i] < per_corner or sums[c] + min_tail[i] > per_corner:
                return
        if i == k:
            if all(s == per_corner for s in sums):
                _build(chosen)
            return
        for opt in opts[i]:
            # --- Pruning bound 3: the corners are interchangeable ---------
            # Permuting them relabels the pre-image, so keep only the
            # assignment whose per-corner columns are lexicographically
            # non-decreasing: one representative per corner-permutation
            # orbit (parts! fewer leaves, same set of iso-classes, which the
            # highlighted-cert dedup below would otherwise have to collapse).
            skip = False
            flipped = []
            for j in range(parts - 1) if symmetry else ():
                if rel[j] == 0:
                    if opt[j] > opt[j + 1]:
                        skip = True
                        break
                    if opt[j] < opt[j + 1]:
                        rel[j] = 1
                        flipped.append(j)
            if not skip:
                for c in range(parts):
                    sums[c] += opt[c]
                chosen[i] = opt
                dfs(i + 1, neg + sum(-x for x in opt if x < 0))
                for c in range(parts):
                    sums[c] -= opt[c]
            for j in flipped:
                rel[j] = 0
        chosen[i] = None

    rel = [0] * (parts - 1)

    def _build(choice):
        adj = dict(base)
        for x, opt in zip(xs, choice):
            for corner, mm in zip(corners, opt):
                if mm:
                    adj[(x, corner)] = mm  # x <= n-1 < corner always
        cand = FGraph(n + parts - 1, adj)
        check_weights(cand)  # every vertex weight 4, by construction
        if cand.has_double_pole():
            return
        if not cand.is_solid_planar():
            return
        if not cand.is_solid_connected():
            return
        if accept is not None and not accept(cand):
            return
        # decisive: the forward shrink must reproduce the image exactly
        raw = raw_of(corners)
        if forward(cand, raw).cert != image_cert:
            return
        cert, aut = highlighted_key_fast(cand, edges_of(corners))
        if cert not in found:
            found[cert] = (cand, raw, cert, Fraction(image_aut, aut))

    dfs(0, 0)
    return list(found.values())


def unshrink_triangle(image_fg, v, image_cert=None, image_aut=None,
                      neg_slack=0, symmetry=True):
    """All loop-L pre-images of a weight-6 image under T.

    image_fg: the shrink image (`ShrinkImage.fg`), weight 4 everywhere
    except weight 6 at `v`. Returns a list of
    (pre_image FGraph, triangle raw, triangle-highlighted cert, coeff),
    one per inequivalent (pre-image, triangle orbit) pair, where
    ``coeff = |Aut(M)| / |f^tri|`` is that orbit's term in the triangle
    rule's left-hand side.
    """
    return _unshrink(
        image_fg, v, parts=3, per_corner=2, forward=shrink_triangle,
        raw_of=lambda c: frozenset(c),
        edges_of=lambda c: [tuple(sorted(p)) for p in combinations(c, 2)],
        image_cert=image_cert, image_aut=image_aut,
        neg_slack=neg_slack, symmetry=symmetry)


def v_free_double_triangle(image_fg, v):
    """True iff the shrink image has a raw double triangle avoiding the
    weight-6 vertex `v` (`triangle_expansion/notes.md` Theorem A: such a DT
    survives into EVERY pre-image, so the fibre then holds no DT-less
    member). The complement is the F1 filter."""
    from .highlights import raw_double_triangles
    return any(v not in spine and v not in wings
               for spine, wings in raw_double_triangles(image_fg))


def unshrink_triangle_dtless(image_fg, v, image_cert=None, image_aut=None):
    """The DT-LESS loop-L pre-images of a weight-6 image under T
    (`pipeline_completion` C-4: the triangle rule generating the graphs the
    cusp rule cannot see).

    Sound restriction of `unshrink_triangle`, by `triangle_expansion/notes.md`:
      - Theorem A: an image with a v-free double triangle has no DT-less
        pre-image -- returned empty at once;
      - Theorem B case 1 / C condition (1): a vertex with positive (solid)
        edges to two corners is a doubled neighbour and makes a double
        triangle, so each site gives a positive part to at most ONE corner.
        Cancelling splits (+1 on one corner, -1 on another) are KEPT: they
        create no doubled neighbour, and the old pure search
        (`triangle_shatter_probe.expansions`) dropped them, which is why its
        completeness was an open item;
      - every surviving candidate is then tested directly: no raw double
        triangle anywhere (`accept`), on top of `_unshrink`'s own filters
        (simple solid, planar, connected, forward shrink reproduces the image).

    Same return contract as `unshrink_triangle` (one entry per inequivalent
    (pre-image, triangle orbit) pair with its LHS term); the returned cert is
    the TRIANGLE-HIGHLIGHTED one -- take `graph_key(fg)[0]` for the plain
    graph digest (the project notes, digest trap).
    """
    from .highlights import raw_double_triangles
    if v_free_double_triangle(image_fg, v):
        return []
    return _unshrink(
        image_fg, v, parts=3, per_corner=2, forward=shrink_triangle,
        raw_of=lambda c: frozenset(c),
        edges_of=lambda c: [tuple(sorted(p)) for p in combinations(c, 2)],
        image_cert=image_cert, image_aut=image_aut,
        max_positive=1, accept=lambda cand: not raw_double_triangles(cand))


def uncollapse_edge(image_fg, v, image_cert=None, image_aut=None,
                    neg_slack=0, symmetry=True):
    """All loop-(L-1) pre-images of a weight-6 image under E.

    Same contract as `unshrink_triangle`. ``coeff = |Aut(M)| / |f^edge|``;
    the triangle rule's factor 2 on the right-hand side is applied at
    assembly, not here.
    """
    return _unshrink(
        image_fg, v, parts=2, per_corner=3, forward=collapse_edge,
        raw_of=lambda c: tuple(sorted(c)),
        edges_of=lambda c: [tuple(sorted(c))],
        image_cert=image_cert, image_aut=image_aut,
        neg_slack=neg_slack, symmetry=symmetry)
