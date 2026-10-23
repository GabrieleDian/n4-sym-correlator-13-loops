"""Sideways embedding kernel — chord-removal inverse cusp for non-planar images.

W-1 of the walk-kernel programme (``scientific_log/walk_kernel/PLAN.md``).
A sideways (non-planar, connected, double-pole-free) cusp image carries its
non-planarity in exactly one edge: the solid (w1, w2) chord the pinch added
(P1 — net_image(w1, w2) = +1 on every measured sideways image, so
net_preimage(w1, w2) = 0 and the chord does not exist on the planar side at
all). Removing it leaves H0, a contraction minor of every planar pre-image:
always planar, and 3-connected for ~99 % of sideways fibres (founding probe,
``scientific_log/walk_kernel/notes.md``).

On 3-connected H0 the embedding is unique (Whitney), so the fibre is
enumerated by the same embedding vertex split as the dataset rule
(``embedding_cusp._split_candidates``, the ``verticalcusprule`` port) run on
H0 instead of the image, with one bookkeeping change: no (w1, w2) numerator
adjustment — the dataset rule adds one numerator point on the chord pair to
step net down from the image's chord to the pre-image's, and on H0 the chord
is already gone, so the pre-image's net 0 comes out by construction (the
wings' weight-4 also balances without it: they gain the u and v wheel edges
in place of the chord).

Domain (guarded, not assumed):

- image solid graph non-planar, connected, no double pole anywhere — OR
  (W-4b, ``planar_ok=True``) a PLANAR image at a **face-contained** cusp:
  there the wing path lies on a triangle face sealed by the very same
  (w1, w2) pinch chord, the image-embedding split cannot see the fibre
  members hiding behind it (that is *why* ``covers`` excludes the sector),
  and removing the chord opens the face — the identical mechanism as the
  sideways case, served by the identical H0 split. The caller must have
  established face-containment (via ``is_face_contained`` on the image);
  for non-face-contained planar cusps use the dataset embedding rule.
- net_image(w1, w2) == +1 (P1 as a runtime guard — a counterexample raises
  rather than mis-serving a fibre; in the face-contained planar sector the
  guard is a theorem: no-double-pole images are simple, and the triangle
  face needs the chord, so net is exactly 1);
- H0 3-connected (``covers_sideways``); otherwise return None and let the
  caller fall back to the class-walk, mirroring the embed/walk dispatch for
  dataset images. Face-contained sides cannot occur on H0 (they need a solid
  (w1, w2) triangle face and the chord is removed) — asserted, not skipped.

Correctness is gated fibre-identical against ``sideways_fiber_classes`` (the
proven class-walk, Lemma 0: fibre = the full split lattice P) by
``scripts/validate_sideways_embed.py``; do not extend the domain without
re-running that gate.
"""

from fractions import Fraction
from itertools import combinations

import os

from .embedding_cusp import bigface, faces_at, trace_faces, walk
from .graph import FGraph, check_weights
from .pinch import pinch_double_triangle
from .symmetry import highlighted_key_fast


def chord_reduced(img_fg, wings):
    """H0: the image with the (w1, w2) pinch chord's net reduced by 1.

    Guards P1 at runtime: in the sideways sector the chord net must be
    exactly +1, so the reduction removes the solid edge entirely.
    """
    w1, w2 = sorted(wings)
    net = img_fg.adj.get((w1, w2), 0)
    if net != 1:
        raise ValueError(
            f"P1 violation: sideways image with chord net {net} != 1"
        )
    adj = dict(img_fg.adj)
    del adj[(w1, w2)]
    return FGraph(img_fg.n, adj)


def _solid_rotation_nx(fg):
    """Reference implementation: networkx's pure-Python Left-Right
    planarity, walking the returned ``cw`` links. Kept as the permanent
    cross-checker; ``BOOTSTRAP_RULES_ROT=nx`` selects it at interpreter
    start (read once at import, like the pipeline's other switches, so
    forked workers inherit it)."""
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(range(1, fg.n + 1))
    G.add_edges_from(e for e, m in fg.adj.items() if m > 0)
    ok, emb = nx.check_planarity(G)
    if not ok:
        return None
    rot = []
    for v in range(1, fg.n + 1):
        nbrs = list(G.neighbors(v))
        if not nbrs:
            return None
        order = [nbrs[0]]
        first = nbrs[0]
        nxt = emb[v][first]["cw"]
        while nxt != first:
            order.append(nxt)
            nxt = emb[v][nxt]["cw"]
        rot.append(order)
    return rot


_ROT_NX = os.environ.get("BOOTSTRAP_RULES_ROT") == "nx"


def solid_rotation(fg):
    """Clockwise rotation system of a planar solid graph.

    Uses the C Boyer-Myrvold embedder (the ``planarity`` package this
    repo already depends on) rather than networkx's pure-Python
    Left-Right algorithm. P-1 measured 20.2x on the captured call
    population; ``graph.py`` already documented the same library as
    ~24x faster for the planarity *test*.

    WHY SUBSTITUTING THE EMBEDDER IS SAFE HERE. Two engines need not
    return the same embedding. What makes the swap sound is *where the
    rotation is consumed*, which is NOT where it is computed:
    ``_enumerate_h0_candidates`` calls this function, then checks
    ``covers_sideways(h0)`` (the 3-connectivity gate) and returns None
    if it fails — so a rotation computed on a non-3-connected H0 is
    **discarded**, and every rotation that reaches ``trace_faces`` and
    ``_h0_split_candidates`` is one of a 3-connected graph. There
    **Whitney** makes the embedding unique up to reflection.

    Measured on the captured pre-gate call population (1,869 calls):
    1,868 are 3-connected, i.e. consumed; 1 is not and is thrown away.
    On all of them the C rotation is either identical to the networkx
    one *as a cyclic sequence* (764) or its **global** mirror (1,105) —
    never a per-vertex mixture, which would have contradicted Whitney.

    Both differences are inert downstream: ``trace_faces`` indexes
    rotations modularly, so the starting neighbour cannot matter, and
    ``chord_embedding_unpinch`` unions ``flip in (False, True)`` into a
    dict keyed by canonical certificate, which is exactly the reflection
    orbit.

    One requirement is BROADER than Whitney and worth naming: the two
    engines must agree on **planarity** for every H0, gated or not,
    because ``h0.rot is None`` raises. They did on all 1,869 — and the
    failure mode there is a loud AssertionError, not a silent change of
    equations. The four shas at L = 8/9/10 gate the whole argument.

    ``gp_SortVertices`` IS MANDATORY: the suite embeds in DFS vertex
    order, and reading the rotation back without it yields a
    plausible-looking rotation over permuted indices — 0/300 corpus
    graphs pass a Euler V-E+F=2 check without it, 300/300 with it.

    Returns None if the graph is not planar, or if some vertex has no
    solid neighbour (the reference's contract, preserved).
    """
    if _ROT_NX:
        return _solid_rotation_nx(fg)
    import planarity
    from planarity import EMBEDFLAGS_PLANAR, OK

    n = fg.n
    edges = [e for e, m in fg.adj.items() if m > 0]
    if not edges:
        # gp_EnsureEdgeCapacity(0) raises, and the C path would never
        # reach the "vertex with no neighbour" test below. Reproduce the
        # reference exactly (review, 2026-08-11): [] on the empty graph,
        # None as soon as there is a vertex with nothing incident.
        return [] if n == 0 else None
    g = planarity.Graph(0)
    g.gp_EnsureVertexCapacity(n)
    g.gp_EnsureEdgeCapacity(len(edges))
    g.gp_ExtendWith_Planarity()
    for u, v in edges:
        g.gp_AddEdge(u, 0, v, 0)
    if g.gp_Embed(EMBEDFLAGS_PLANAR) != OK:
        return None
    g.gp_SortVertices()
    rot = []
    for v in range(1, n + 1):
        e = g.gp_GetFirstEdge(v)
        order = []
        while e:
            order.append(g.gp_GetNeighbor(e))
            e = g.gp_GetAdjacentEdge(e, 0)
        if not order:
            return None
        rot.append(order)
    return rot

def covers_sideways(h0):
    """Is H0 in the kernel's fast domain (unique embedding)?"""
    from .embedding_cusp import image_is_3_connected

    return image_is_3_connected(h0)


def _h0_split_candidates(h0, apex, wings, flip, faces):
    """Planar pre-image candidates from one arc orientation of the H0 split.

    ``embedding_cusp._split_candidates`` with two deltas: the rotation/faces
    are H0's (computed, not Dial), and there is NO (w1, w2) numerator
    adjustment (the chord is already absent from H0; see module docstring).
    A face-contained side is impossible on H0 and asserted.
    """
    v = apex
    v1, v2 = sorted(wings)
    if flip:
        v1, v2 = v2, v1
    n = h0.n
    new = n + 1
    solid = [e for e, m in h0.adj.items() if m > 0]
    vfaces = faces_at(v, faces)
    ubig = bigface(walk(vfaces, v1, v2), v, v1)
    lbig = bigface(walk(vfaces, v2, v1), v, v2)
    if len(ubig) < 4 or len(lbig) < 4:
        raise AssertionError(
            "face-contained side on H0 — impossible without the chord"
        )

    vnbrs = {j for (i, j) in solid if i == v} | {i for (i, j) in solid if j == v}
    new_num_upper = [i for i in ubig if i != v and i not in vnbrs]
    new_num_lower = [i for i in lbig if i != v and i not in vnbrs]
    existing_num_v = []
    for (i, j), m in h0.adj.items():
        if m < 0 and v in (i, j):
            other = j if i == v else i
            existing_num_v.extend([other] * (-m))
    all_num = new_num_upper + new_num_lower + existing_num_v

    den = {}
    for e, m in h0.adj.items():
        if m > 0 and v not in e:
            den[frozenset(e)] = den.get(frozenset(e), 0) + m
    for i in ubig - {v}:
        den[frozenset({v, i})] = den.get(frozenset({v, i}), 0) + 1
    for i in lbig - {v}:
        den[frozenset({new, i})] = den.get(frozenset({new, i}), 0) + 1
    den[frozenset({v, new})] = den.get(frozenset({v, new}), 0) + 1

    base_num = {}
    for e, m in h0.adj.items():
        if m < 0 and v not in e:
            base_num[frozenset(e)] = base_num.get(frozenset(e), 0) + (-m)
    # NB: no base_num[(v1, v2)] += 1 here — the chord is gone from H0.

    k = len(ubig) - 4
    idxs = list(range(len(all_num)))
    for S in combinations(idxs, k):
        Sset = set(S)
        num = dict(base_num)
        for pos in idxs:
            i = all_num[pos]
            key = frozenset({v, i}) if pos in Sset else frozenset({new, i})
            num[key] = num.get(key, 0) + 1
        adj = {}
        for pair in set(den) | set(num):
            net = den.get(pair, 0) - num.get(pair, 0)
            if net != 0:
                a, b = sorted(pair)
                adj[(a, b)] = net
        cand = FGraph(new, adj)
        try:
            check_weights(cand)
        except ValueError:
            continue
        yield cand


def _enumerate_h0_candidates(img_fg, apex, wings, h0=None, faces=None,
                             planar_ok=False):
    """Shared core: yields (cand, dt_cert, dt_aut) for every inequivalent
    H0-split candidate, or returns None if H0 is not 3-connected (caller
    falls back to the class-walk). Raises on domain violations (P1, double
    pole, disconnected, planar image) — those sectors must never reach
    here. ``planar_ok=True`` admits planar images, for the face-contained
    sector ONLY (W-4b, module docstring — the caller must have established
    face-containment; the guard here cannot recheck it without the image
    embedding). Both ``fiber_from_image`` (raw dt_aut, the W-1 gate
    contract) and ``chord_embedding_unpinch`` (coeff = img_aut/dt_aut, the
    pipeline contract) build on this so the enumeration is written once.
    """
    if img_fg.has_double_pole():
        raise ValueError("double-pole image is not in the sideways sector")
    if not img_fg.is_solid_connected():
        raise ValueError("disconnected image is not in the sideways sector")
    if not planar_ok and img_fg.is_solid_planar():
        raise ValueError("planar image: use the dataset embedding rule "
                         "(or planar_ok=True at a face-contained cusp)")
    u = apex
    w1, w2 = sorted(wings)
    for w in (w1, w2):
        e = (u, w) if u < w else (w, u)
        if img_fg.adj.get(e, 0) != 1:
            raise ValueError(f"cusp edge {e} is not a simple solid edge")

    if h0 is None:
        h0 = chord_reduced(img_fg, (w1, w2))
    if h0.rot is None:
        h0.rot = solid_rotation(h0)
    if h0.rot is None:
        raise AssertionError("H0 not planar — contraction-minor law violated")
    if not covers_sideways(h0):
        return None
    if faces is None:
        faces = trace_faces(h0.n, [e for e, m in h0.adj.items() if m > 0],
                            h0.rot)

    new = h0.n + 1
    dt_edges = ([(min(a, b), max(a, b)) for a in (u, new) for b in (w1, w2)]
                + [(u, new)])
    found = {}
    for flip in (False, True):
        for cand in _h0_split_candidates(h0, u, (w1, w2), flip, faces):
            dt_cert, dt_aut = highlighted_key_fast(cand, dt_edges)
            found.setdefault(dt_cert, (cand, dt_aut))
    return found


def fiber_from_image(img_fg, apex, wings, h0=None, faces=None,
                     planar_ok=False):
    """The sideways fibre {dt_cert: dt_aut} of a non-planar image, or None.

    Same contract as ``sideways_fiber_classes`` (one entry per inequivalent
    fibre member, keyed by the double-triangle-highlighted certificate with
    its |Aut|). Returns None when H0 is not 3-connected (caller falls back
    to the class-walk). ``planar_ok=True``: face-contained planar sector
    (W-4b, module docstring).
    """
    found = _enumerate_h0_candidates(img_fg, apex, wings, h0=h0, faces=faces,
                                     planar_ok=planar_ok)
    if found is None:
        return None
    return {cert: aut for cert, (_cand, aut) in found.items()}


def chord_embedding_unpinch(img_fg, apex, wings, img_aut, h0=None,
                            faces=None, planar_ok=False):
    """Pipeline (W-3) contract: same shape as
    ``embedding_cusp.embedding_unpinch`` — a list of
    ``(pre_image FGraph, dt_cert, coeff)`` with
    ``coeff = |f^vee(image)| / |f^diamond(pre-image)|`` — but for a
    **non-planar** (sideways) image via the H0 split. ``img_aut`` is the
    caller-supplied ``|f^vee(image)|`` (pipeline callers already have it:
    ``o.sym`` on the pull side, ``img.aut`` on the member side — matching
    ``_fibre_record_embed``'s convention, so no cusp-highlight
    recanonicalization of the image is needed here). Returns None when H0
    is not 3-connected (caller falls back to the class-walk).
    ``planar_ok=True``: face-contained planar sector (W-4b, module
    docstring).
    """
    found = _enumerate_h0_candidates(img_fg, apex, wings, h0=h0, faces=faces,
                                     planar_ok=planar_ok)
    if found is None:
        return None
    return [(cand, cert, Fraction(img_aut, aut))
            for cert, (cand, aut) in found.items()]


def sideways_fiber_embed(fg, u, v, wings):
    """Gate entry point: the fibre of pre-image ``fg``'s DT at (u,v | wings),
    computed via the image-side H0 split. Same signature and return value as
    ``sideways_fiber_classes`` — None when outside the fast domain."""
    w1, w2 = sorted(wings)
    img = pinch_double_triangle(fg, ((u, v), (w1, w2)))
    return fiber_from_image(img.fg, img.apex, tuple(sorted(img.wings)))
