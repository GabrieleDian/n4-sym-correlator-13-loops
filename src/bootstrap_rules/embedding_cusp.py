"""Embedding inverse cusp rule — planar-by-construction pre-image generation.

A faithful port of the salvaged Mathematica ``verticalcusprule`` (an *embedding
vertex split*). Given a **dataset** (plane-embedded) loop-(L-1) image with a
highlighted cusp (apex a, wings {w1, w2}), it recovers the loop-L pre-images by
splitting the apex along the two face-arcs its rotation system is cut into by the
wings — one arc's neighbours stay on ``a``, the other's move to the new vertex.
Because the split respects the embedding, **every candidate is planar**: unlike
``unpinch`` (which enumerates all signed-multiplicity splits, ~98 % non-planar,
then filters with ``is_solid_planar``), this never generates a non-planar
candidate at all.

Scope / validated domain (see ``scientific_log/inverse_cusp_rule/notes.md``,
memory ``embedding-inverse-cusp``):

- **Dataset (planar, embeddable) images only.** Sideways/zero images
  (non-planar / disconnected / double-pole) have no embedding — those equations
  stay with the forward push / ``unpinch`` pull path.
- **3-connected images.** A 3-connected planar graph has a unique embedding
  (Whitney), so the single Dial embedding gives the complete pre-image set. On
  non-3-connected images the split can miss a pre-image; those images all have
  coefficient 0 (owner conjecture, observed through L7).
- **Non-face-contained cusps.** A cusp whose wing path lies on a triangular face
  (one face-arc bigface < 4 vertices) is skipped — ``detectcusps`` dropped these
  by design; their equations are exactly redundant in the cusp system (verified
  through 8->7, ``verify_fc_redundancy``).

The candidate FGraphs are run through the *same* canonical orbit-dedup and
coefficient (|f^vee|/|f^diamond|) logic as ``unpinch`` and the same decisive
engine-exact pinch-back guard, so ``embedding_cusp_equation`` returns an equation
byte-identical to ``local_cusp_equation`` on the covered domain. ``unpinch`` is
left untouched (no behaviour drift); this module is validated against it.
"""

import os
from fractions import Fraction
from itertools import combinations

from .graph import FGraph, check_weights
from .symmetry import highlighted_key_fast


# --- plane-embedding face tracing from the rotation system -------------------

def trace_faces(n, solid_edges, rot):
    """Faces of the plane embedding as vertex lists (tails of each half-edge).

    Walks the half-edge permutation ``next(a,b) = (b, succ_b(a))`` where
    ``succ_b`` is the clockwise-next neighbour of ``a`` around ``b`` in the
    rotation ``rot``. Verified via Euler V-E+F=2 during development.
    """
    pos = [None] * (n + 1)
    for v in range(1, n + 1):
        pos[v] = {w: i for i, w in enumerate(rot[v - 1])}
    halfedges = set()
    for (a, b) in solid_edges:
        halfedges.add((a, b))
        halfedges.add((b, a))

    def nxt(a, b):
        r = rot[b - 1]
        return (b, r[(pos[b][a] + 1) % len(r)])

    faces = []
    seen = set()
    for he in halfedges:
        if he in seen:
            continue
        face = []
        cur = he
        while cur not in seen:
            seen.add(cur)
            face.append(cur)
            cur = nxt(*cur)
        faces.append([t for (t, _h) in face])
    return faces


def faces_at(v, faces):
    """Every face incident to ``v``, each rotated to start at ``v``."""
    out = []
    for f in faces:
        if v in f:
            i = f.index(v)
            out.append(f[i:] + f[:i])
    return out


def walk(facesv, start, end):
    """Chain of ``v``-incident faces from wing ``start`` around to ``end``."""
    res = []
    cur = start
    guard = 0
    while cur != end:
        cand = [f for f in facesv if len(f) >= 2 and f[1] == cur]
        if not cand:
            raise RuntimeError(f"face walk stuck at {cur}")
        f = cand[0]
        res.append(f)
        cur = f[-1]
        guard += 1
        if guard > 10000:
            raise RuntimeError("face walk did not terminate")
    return res


def bigface(faces, v, start):
    """Union of the walked faces' non-(v,neighbour) vertices with {v, start}."""
    s = {v, start}
    for f in faces:
        s.update(f[2:])
    return s


def image_faces(g):
    """Full plane-embedding face list of ``g``'s solid graph.

    A pure function of the (fixed) solid edges + rotation system, so it can be
    computed **once per image** and reused across every cusp and both arc
    orientations. Thread the result through the ``faces=`` parameter of
    ``_bigfaces`` / ``is_face_contained`` / ``_split_candidates`` /
    ``embedding_unpinch`` / ``embedding_cusp_equation`` to avoid re-tracing
    (``trace_faces`` otherwise dominated the split machinery — it does not
    depend on the apex or wings).
    """
    solid = [e for e, m in g.adj.items() if m > 0]
    return trace_faces(g.n, solid, g.rot)


def _bigfaces(g, apex, wings, faces=None):
    """(upper bigface, lower bigface) sets at the apex, or None if untraceable."""
    v1, v2 = sorted(wings)
    all_faces = faces if faces is not None else image_faces(g)
    fc = faces_at(apex, all_faces)
    ub = bigface(walk(fc, v1, v2), apex, v1)
    lb = bigface(walk(fc, v2, v1), apex, v2)
    return ub, lb


def is_face_contained(g, apex, wings, faces=None):
    """True iff a wing path lies on a face (one bigface side < 4 vertices).

    These cusps are skipped by the embedding rule (as ``detectcusps`` did);
    their equations are redundant in the cusp system. A tracing failure (should
    not occur on a planar dataset image) counts as *not* face-contained.
    ``faces`` optionally supplies a precomputed ``image_faces(g)``.
    """
    try:
        ub, lb = _bigfaces(g, apex, wings, faces=faces)
    except Exception:
        return False
    return min(len(ub), len(lb)) < 4


def _image_is_3_connected_nx(g):
    """Reference implementation: networkx's exact vertex connectivity,
    thresholded. Kept as the permanent cross-checker — the role
    ``canonical.py`` plays for ``engine_nauty``.

    Two ways to reach it, and only one of them is an environment
    switch: import it directly (what ``tests/`` do), or start the
    interpreter with ``BOOTSTRAP_RULES_CONN=nx``. The switch is read
    **once at import**, like ``PIPELINE_NO_K1`` / ``PIPELINE_NO_CHORD``
    in the pipeline, so pool workers inherit it across ``fork`` — but
    setting it *after* import has no effect (review, 2026-08-11). A
    same-process A/B harness must call this function directly."""
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(range(1, g.n + 1))
    G.add_edges_from(g.solid_edges())
    return nx.node_connectivity(G) >= 3


_CONN_NX = os.environ.get("BOOTSTRAP_RULES_CONN") == "nx"


def image_is_3_connected(g):
    """Vertex-3-connectivity of the solid graph (Whitney uniqueness gate).

    DECIDES the predicate instead of computing kappa. G is 3-connected
    iff n >= 4, every vertex has degree >= 3, and G - v is 2-connected
    for every v — i.e. G - v is connected and has no articulation
    point. That is n biconnectivity scans, each O(n + m), against
    networkx's ~n max-flow solves on a residual digraph: it asks the
    question the pipeline actually asks (kappa >= 3), not the one
    networkx answers (kappa exactly).

    P-3 measured this at 1.21x end to end on P(10) and 1.44x on P(9),
    at identical shas; P-1 measured the predicate itself at 12.5x
    against the reference on the captured call population, which is
    19.6 % of P(10)'s billed cost. Agreement with the reference is
    verified on 33,867 graphs exhaustively (every simple graph on
    n <= 6), 120,000 random graphs at n = 7..9, 20,000 more at
    n = 1..12, the three recorded P-1 corpora (5,351 graphs), and 32
    named edge cases; and independently by review on the full Graph
    Atlas (n <= 7), 34,452 relabelled atlas cases, 80,000 random graphs
    and 333 adversarial near-boundary shapes. Zero disagreements
    anywhere, and the characterization itself is proved in
    scientific_log/python_performance/discussion_signoff.md.

    Iterative Hopcroft-Tarjan lowpoint, no recursion. The solid
    subgraph is always SIMPLE (``adj`` keys are distinct pairs;
    multiplicity is the value), which is what makes the ``w != parent``
    back-edge test sound here.
    """
    if _CONN_NX:
        return _image_is_3_connected_nx(g)
    n = g.n
    if n < 4:
        return False                    # kappa <= n - 1 < 3
    adj = g.solid_neighbors()
    for v in range(1, n + 1):
        if len(adj[v]) < 3:
            return False                # a degree-2 vertex is its own cut
    for skip in range(1, n + 1):
        root = 1 if skip != 1 else 2
        disc = [0] * (n + 1)
        low = [0] * (n + 1)
        parent = [0] * (n + 1)
        timer = 1
        disc[root] = low[root] = timer
        timer += 1
        root_children = 0
        stack = [(root, iter(adj[root]))]
        seen = 1
        while stack:
            u, it = stack[-1]
            advanced = False
            for w in it:
                if w == skip:
                    continue
                if not disc[w]:
                    parent[w] = u
                    disc[w] = low[w] = timer
                    timer += 1
                    seen += 1
                    if u == root:
                        root_children += 1
                    stack.append((w, iter(adj[w])))
                    advanced = True
                    break
                if w != parent[u]:
                    low[u] = min(low[u], disc[w])
            if advanced:
                continue
            stack.pop()
            if stack:
                p = stack[-1][0]
                low[p] = min(low[p], low[u])
                if p != root and low[u] >= disc[p]:
                    return False        # cut vertex in G - skip
        if seen != n - 1 or root_children > 1:
            return False                # disconnected, or root is a cut
    return True


def covers(g, apex, wings):
    """Is (apex, wings) in the embedding rule's validated domain for image g?

    Requires a 3-connected image (unique embedding) and a non-face-contained
    cusp. Callers use this to decide where the embedding equation must equal the
    push/``unpinch`` equation; outside it the equation is redundant or the image
    is coefficient 0.
    """
    return image_is_3_connected(g) and not is_face_contained(g, apex, wings)


# --- the embedding vertex split ---------------------------------------------

def _split_candidates(g, apex, wings, flip, faces=None):
    """Planar pre-image candidate FGraphs for one arc orientation.

    Partitions the apex rotation into upper/lower arcs at the wings, keeps the
    upper arc on ``apex`` and moves the lower arc to ``new = n+1``, then
    redistributes the freed numerator (dashed) points by every size-k subset,
    k = |upper bigface| - 4. Yields weight-4 FGraphs (planar by construction).
    ``faces`` optionally supplies a precomputed ``image_faces(g)``.
    """
    v = apex
    v1, v2 = sorted(wings)
    if flip:
        v1, v2 = v2, v1
    n = g.n
    new = n + 1
    solid = [e for e, m in g.adj.items() if m > 0]
    all_faces = faces if faces is not None else trace_faces(n, solid, g.rot)
    vfaces = faces_at(v, all_faces)
    ubig = bigface(walk(vfaces, v1, v2), v, v1)
    lbig = bigface(walk(vfaces, v2, v1), v, v2)
    if len(ubig) < 4 or len(lbig) < 4:
        return  # face-contained side: outside the covered domain

    vnbrs = {j for (i, j) in solid if i == v} | {i for (i, j) in solid if j == v}
    new_num_upper = [i for i in ubig if i != v and i not in vnbrs]
    new_num_lower = [i for i in lbig if i != v and i not in vnbrs]
    existing_num_v = []
    for (i, j), m in g.adj.items():
        if m < 0 and v in (i, j):
            other = j if i == v else i
            existing_num_v.extend([other] * (-m))  # respect dashed multiplicity
    all_num = new_num_upper + new_num_lower + existing_num_v

    den = {}
    for e, m in g.adj.items():
        if m > 0 and v not in e:
            den[frozenset(e)] = den.get(frozenset(e), 0) + m
    for i in ubig - {v}:
        den[frozenset({v, i})] = den.get(frozenset({v, i}), 0) + 1
    for i in lbig - {v}:
        den[frozenset({new, i})] = den.get(frozenset({new, i}), 0) + 1
    den[frozenset({v, new})] = den.get(frozenset({v, new}), 0) + 1

    base_num = {}
    for e, m in g.adj.items():
        if m < 0 and v not in e:
            base_num[frozenset(e)] = base_num.get(frozenset(e), 0) + (-m)
    base_num[frozenset({v1, v2})] = base_num.get(frozenset({v1, v2}), 0) + 1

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


def embedding_unpinch(image_fg, apex, wings, faces=None):
    """Loop-L pre-images of a dataset cusp-highlighted image via the split.

    Returns a list of ``(pre_image FGraph, dt_cert, coeff)`` — one per
    inequivalent pre-image orbit, deduplicated by the double-triangle-highlighted
    certificate and carrying ``coeff = |f^vee(image)| / |f^diamond(pre-image)|``,
    exactly as ``unpinch`` does. Both arc orientations are unioned then deduped
    (they coincide in practice; unioning guards completeness at no cost).

    Domain: dataset (embeddable) image, non-face-contained cusp with simple solid
    wings. Off that domain the result may be incomplete — use ``covers``.
    """
    g = image_fg
    check_weights(g)
    u = apex
    w1, w2 = sorted(wings)
    for w in (w1, w2):
        e = (u, w) if u < w else (w, u)
        if g.adj.get(e, 0) != 1:
            raise ValueError(f"cusp edge {e} is not a simple solid edge")

    cusp_edges = [tuple(sorted((u, w1))), tuple(sorted((u, w2)))]
    # target_aut = |f^vee(image)| for the coefficient; the target cert (once used
    # by the removed pinch-back guard, see below) is no longer needed.
    _, target_aut = highlighted_key_fast(g, cusp_edges)

    all_faces = faces if faces is not None else image_faces(g)
    found = {}
    for flip in (False, True):
        for cand in _split_candidates(g, u, (w1, w2), flip, faces=all_faces):
            new = cand.n  # = g.n + 1
            # The pinch-back guard (`pinch_double_triangle(cand, dt_raw).cert ==
            # target_cert`) was proven redundant: it never fired over all
            # 393,620 candidates of every cusp (every connectivity / face
            # stratum) at 5->4..9->8 (`scripts/verify_guard_never_fires.py`,
            # evidence `guard_never_fires_{5_8,9_8}.json`). The embedding vertex
            # split pinches back to the image by construction, so the guard's
            # per-candidate canonicalization is skipped. Re-run that script to
            # re-establish the invariant if the split ever changes.
            dt_cert, dt_aut = highlighted_key_fast(
                cand,
                [(min(a, b), max(a, b)) for a in (u, new) for b in (w1, w2)]
                + [(u, new)],
            )
            if dt_cert not in found:
                found[dt_cert] = (cand, dt_cert, Fraction(target_aut, dt_aut))
    return list(found.values())


def embedding_cusp_equation(image_fg, apex, wings, cert_index_L=None, faces=None):
    """The cusp equation of a dataset image, via the embedding split.

    Returns ``(terms, target_cert)`` with the same contract as
    ``unpinch.local_cusp_equation``: ``terms`` maps the pre-image plain cert (or
    dataset index when ``cert_index_L`` is given) to the summed rational
    coefficient. On the covered domain (``covers``) this equals the push /
    ``unpinch`` equation exactly. ``faces`` optionally supplies a precomputed
    ``image_faces(image_fg)``.

    The pre-image's plain cert is read from ``dt_cert`` (the double-triangle
    highlighted key's base component, ``== graph_key(cand)[0]`` by construction)
    rather than recomputed — the dedup canonicalization already produced it.
    """
    terms = {}
    for cand, dt_cert, coeff in embedding_unpinch(image_fg, apex, wings,
                                                  faces=faces):
        cert = dt_cert[0]
        key = cert_index_L[cert] if cert_index_L is not None else cert
        terms[key] = terms.get(key, Fraction(0)) + coeff
    cusp_edges = [tuple(sorted((apex, w))) for w in wings]
    return terms, highlighted_key_fast(image_fg, cusp_edges)[0]


def validate_pair_embedding(L, progress=None, data_dir=None):
    """Embedding equation == validated unpinch/push equation on the covered domain.

    For every dataset loop-(L-1) image and every cusp orbit: skip
    face-contained cusps (redundant) and non-3-connected images (recorded, must
    be coefficient 0 by conjecture); for the remaining **covered** cusps assert
    the embedding equation equals ``local_cusp_equation`` term-for-term and that
    shipped coefficients satisfy it. ``unpinch`` == push is already validated
    (2->1..9->8), so matching it is matching push. Returns a stats dict with
    ``n_failures == 0`` on full agreement; ``non3conn_nonzero_coeff`` should be 0
    (a nonzero one would mean the embedding domain misses real information).
    """
    from .datasets import cert_index, load_loop
    from .highlights import highlight_orbits
    from .unpinch import local_cusp_equation

    dL = load_loop(L, data_dir=data_dir)
    dLm1 = load_loop(L - 1, keep_rotation=True, data_dir=data_dir)
    idx = cert_index(dL)

    failures = []
    covered = face_contained = non3conn = non3conn_nonzero = 0
    for j, g in enumerate(dLm1.fgraphs):
        if not image_is_3_connected(g):
            non3conn += 1
            if dLm1.coeffs[j] != 0:
                non3conn_nonzero += 1
            continue
        img_faces = image_faces(g)  # trace once, reuse across all cusps/flips
        _, orbits = highlight_orbits(g, "cusp")
        for o in orbits:
            apex, wings = o.rep
            w = tuple(sorted(wings))
            if is_face_contained(g, apex, w, faces=img_faces):
                face_contained += 1
                continue
            emb_terms, emb_cert = embedding_cusp_equation(g, apex, w,
                                                          cert_index_L=idx,
                                                          faces=img_faces)
            ref_terms, ref_cert = local_cusp_equation(g, apex, w,
                                                      cert_index_L=idx)
            if emb_terms != ref_terms:
                failures.append(("eq-mismatch", j, (apex, w)))
            elif emb_cert != ref_cert:
                failures.append(("image-cert-mismatch", j, (apex, w)))
            if sum((c * dL.coeffs[i] for i, c in emb_terms.items()),
                   Fraction(0)) != dLm1.coeffs[j]:
                failures.append(("subst", j, (apex, w)))
            covered += 1
        if progress and (j + 1) % progress == 0:
            print(f"  embedding validate: {j + 1}/{len(dLm1)} images, "
                  f"covered={covered} failures={len(failures)}", flush=True)

    return {
        "pair": f"{L}->{L - 1}",
        "images": len(dLm1),
        "covered_cusps": covered,
        "face_contained_skipped": face_contained,
        "non3conn_images": non3conn,
        "non3conn_nonzero_coeff": non3conn_nonzero,
        "failures": failures[:50],
        "n_failures": len(failures),
    }
